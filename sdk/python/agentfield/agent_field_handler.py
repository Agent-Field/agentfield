import asyncio
import os
import random
import signal
import threading
from datetime import datetime
from time import monotonic
from typing import Any, Dict, List, NamedTuple, Optional

import requests
from agentfield.types import AgentStatus, HeartbeatData
from agentfield.connection_manager import register_current_agent
from agentfield.exceptions import RegistrationError
from agentfield.logger import (
    log_heartbeat,
    log_debug,
    log_warn,
    log_error,
    log_success,
    log_setup,
    log_info,
)


async def report_instance_offline(agent) -> None:
    """Retire this boot after draining, without trying to register it again."""
    instance_id = getattr(agent, "agent_instance_id", "")
    if not instance_id or not getattr(agent, "agentfield_connected", False):
        return
    if getattr(agent, "_offline_reported", False):
        return
    agent._offline_reported = True
    # A late ready heartbeat must not race the terminal update.
    handler = getattr(agent, "agentfield_handler", None)
    pending = getattr(handler, "_heartbeat_inflight", None)
    if isinstance(pending, asyncio.Task) and not pending.done():
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
    data = HeartbeatData(
        status=AgentStatus.OFFLINE,
        timestamp=datetime.now().isoformat(),
        version=agent.version,
        instance_id=instance_id,
    )
    try:
        sent = await asyncio.wait_for(
            agent.client.send_enhanced_heartbeat(agent.node_id, data, on_conflict=None),
            timeout=5.0,
        )
        if not sent:
            log_warn("Could not report the instance offline during shutdown")
    except Exception as exc:
        log_warn(f"Failed to report instance offline: {type(exc).__name__}")


class TagRejection(NamedTuple):
    """What the control plane recorded when it rejected this node's tags."""

    reason: Optional[str]
    tags: List[str]


def tag_rejection_from_node(data: Optional[Dict[str, Any]]) -> TagRejection:
    """Read the optional ``tag_rejection_reason`` / ``rejected_tags`` fields of a
    ``GET /api/v1/nodes/:id`` response. Both are absent when the admin gave no
    reason or the control plane predates the fields."""
    data = data or {}
    reason = data.get("tag_rejection_reason")
    if not isinstance(reason, str):
        reason = None
    reason = reason.strip() or None
    raw_tags = data.get("rejected_tags")
    tags: List[str] = []
    if isinstance(raw_tags, list):
        tags = [t.strip() for t in raw_tags if isinstance(t, str) and t.strip()]
    return TagRejection(reason=reason, tags=tags)


def _reported(exc: RegistrationError) -> RegistrationError:
    """Mark ``exc`` as already explained to the user on the console, so the
    script entry point (``Agent.serve``) does not log the same line twice."""
    exc.reported = True  # type: ignore[attr-defined]
    return exc


def format_tag_rejection(node_id: str, rejection: Optional[TagRejection]) -> str:
    """One clear line for a rejected agent, naming the admin's reason and tags."""
    rejection = rejection or TagRejection(reason=None, tags=[])
    msg = (
        f"Agent '{node_id}' was rejected by the control plane: "
        f"{rejection.reason or '(no reason given)'}"
    )
    if rejection.tags:
        msg += f" (rejected tags: {', '.join(rejection.tags)})"
    return msg


class AgentFieldHandler:
    """
    AgentField Server Communication handler for Agent class.

    This class encapsulates all AgentField server communication functionality including:
    - Agent registration with AgentField server
    - Heartbeat management (both simple and enhanced)
    - Fast lifecycle management
    - Graceful shutdown notifications
    - Signal handling for fast shutdown
    """

    def __init__(self, agent_instance):
        """
        Initialize the AgentField handler with a reference to the agent instance.

        Args:
            agent_instance: The Agent instance this handler belongs to
        """
        self.agent = agent_instance
        self._heartbeat_inflight: Optional[asyncio.Task[bool]] = None
        self._reregister_not_before = 0.0
        self._retry_delay = 2.0
        self.registration_stopped = False

    async def register_with_agentfield_server(self, port: int):
        """Register this agent node with AgentField server"""
        # Import the callback URL resolution function
        from agentfield.agent import (
            _build_callback_candidates,
            _resolve_callback_url,
            _is_running_in_container,
        )

        # Enhanced debugging for callback URL resolution
        log_debug("Starting callback URL resolution")
        log_debug(f"Original callback_url parameter: {self.agent.callback_url}")
        log_debug(
            f"AGENT_CALLBACK_URL env var: {os.environ.get('AGENT_CALLBACK_URL', 'NOT_SET')}"
        )
        log_debug(f"Port: {port}")
        log_debug(f"Running in container: {_is_running_in_container()}")
        log_debug(
            f"All env vars containing 'AGENT': {[k for k in os.environ.keys() if 'AGENT' in k.upper()]}"
        )

        # 🔥 FIX: Only resolve callback URL if not already set
        # This prevents overwriting the URL resolved in Agent.__init__()
        if not self.agent.base_url:
            self.agent.callback_candidates = _build_callback_candidates(
                self.agent.callback_url, port
            )
            if self.agent.callback_candidates:
                self.agent.base_url = self.agent.callback_candidates[0]
                log_debug(
                    f"Resolved callback URL during registration: {self.agent.base_url}"
                )
            else:
                self.agent.base_url = _resolve_callback_url(
                    self.agent.callback_url, port
                )
                log_debug(
                    f"Resolved callback URL during registration: {self.agent.base_url}"
                )
        else:
            # Update port in existing base_url if needed, but preserve Railway internal URLs
            import urllib.parse

            parsed = urllib.parse.urlparse(self.agent.base_url)

            # Don't modify Railway internal URLs or other container-specific URLs
            if "railway.internal" in parsed.netloc or "internal" in parsed.netloc:
                log_debug(
                    f"Preserving container-specific callback URL: {self.agent.base_url}"
                )
            elif parsed.port != port:
                # Update the port in the existing URL
                self.agent.base_url = f"{parsed.scheme}://{parsed.hostname}:{port}"
                log_debug(
                    f"Updated port in existing callback URL: {self.agent.base_url}"
                )
            else:
                log_debug(f"Using existing callback URL: {self.agent.base_url}")

        if not self.agent.callback_candidates:
            self.agent.callback_candidates = _build_callback_candidates(
                self.agent.base_url, port
            )
        elif (
            self.agent.base_url
            and self.agent.callback_candidates[0] != self.agent.base_url
        ):
            # Keep resolved base URL at front for clarity
            if self.agent.base_url in self.agent.callback_candidates:
                self.agent.callback_candidates.remove(self.agent.base_url)
            self.agent.callback_candidates.insert(0, self.agent.base_url)

        # Always log the resolved callback URL for debugging
        log_info(f"Final callback URL: {self.agent.base_url}")

        if self.agent.dev_mode:
            log_debug(f"Final callback URL: {self.agent.base_url}")

        try:
            log_debug(
                f"Attempting to register with AgentField server at {self.agent.agentfield_server}"
            )
            discovery_payload = self.agent._build_callback_discovery_payload()

            success, payload = await self.agent.client.register_agent(
                node_id=self.agent.node_id,
                reasoners=self.agent.reasoners,
                skills=self.agent.skills,
                base_url=self.agent.base_url,
                discovery=discovery_payload,
                vc_metadata=self.agent._build_vc_metadata(),
                version=self.agent.version,
                agent_metadata=self.agent._build_agent_metadata(),
                tags=self.agent.agent_tags,
                instance_id=getattr(self.agent, "agent_instance_id", "") or "",
            )
            if success:
                if payload:
                    self.agent._apply_discovery_response(payload)

                # Check for pending_approval status
                if payload and payload.get("status") == "pending_approval":
                    pending_tags = payload.get("pending_tags", [])
                    log_info(
                        f"Node '{self.agent.node_id}' registered but awaiting tag approval "
                        f"(pending tags: {pending_tags})"
                    )
                    await self._wait_for_approval()
                    log_success(
                        f"Node '{self.agent.node_id}' tag approval granted"
                    )
                else:
                    log_success(
                        f"Registered node '{self.agent.node_id}' with AgentField server"
                    )
                self.agent.agentfield_connected = True
                self.agent._current_status = AgentStatus.READY

                # Attempt DID registration after successful AgentField registration
                if self.agent.did_manager:
                    did_success = self.agent._register_agent_with_did()
                    if not did_success and self.agent.dev_mode:
                        log_warn(
                            "DID registration failed, continuing without DID functionality"
                        )

                # Pooled registrations join with Ready=false on the control plane;
                # send an initial ready heartbeat now so immediate calls succeed.
                if getattr(self.agent, "agent_instance_id", ""):
                    await self.send_enhanced_heartbeat()
            else:
                if payload:
                    self.stop_on_terminal_conflict(payload.get("error", ""))
                log_error("Registration failed")
                self.agent.agentfield_connected = False

        except RegistrationError:
            self.agent.agentfield_connected = False
            self.registration_stopped = True
            raise
        except Exception as e:
            self.agent.agentfield_connected = False
            if self.agent.dev_mode:
                log_warn(f"AgentField server not available: {e}")
                log_setup("Running in development mode - agent will work standalone")
                log_info(
                    f"To connect to AgentField server, start it at {self.agent.agentfield_server}"
                )
            else:
                log_error(f"Failed to register with AgentField server: {e}")
                if (
                    isinstance(e, requests.exceptions.RequestException)
                    and e.response is not None
                ):
                    log_warn(f"Response status: {e.response.status_code}")
                    log_warn(f"Response text: {e.response.text}")
                raise

    async def _send_approval_wait_heartbeat(self) -> None:
        send_hb = getattr(self.agent.client, "send_enhanced_heartbeat", None)
        if not callable(send_hb):
            return
        hb_data = HeartbeatData(
            status=AgentStatus.STARTING,
            timestamp=datetime.now().isoformat(),
            version=getattr(self.agent, "version", "") or "",
            instance_id=getattr(self.agent, "agent_instance_id", "") or "",
        )
        try:
            await send_hb(
                self.agent.node_id,
                hb_data,
                on_conflict=self._record_conflict,
            )
        except Exception as e:
            log_debug(f"Approval-wait heartbeat failed: {e}")

    async def _wait_for_approval(
        self, timeout: int = 300, heartbeat_interval: float = 15.0
    ):
        """Poll the control plane until the agent is no longer in pending_approval status.

        Polls with backoff delays of 1s, 2s, then 5s thereafter while sending
        periodic ``starting`` heartbeats to keep pooled instance leases alive.
        Raises ``RegistrationError`` if the node transitions to ``offline`` (tag
        approval rejected) and ``TimeoutError`` if ``timeout`` seconds elapse.

        Args:
            timeout: Maximum seconds to wait for approval before raising an error.
                     Defaults to 300 (5 minutes).
            heartbeat_interval: Maximum seconds between ``starting`` heartbeats
                                sent while waiting. Defaults to 15.0.
        """
        backoff_schedule = (1, 2, 5)
        attempt = 0
        elapsed = 0
        last_heartbeat_elapsed: Optional[float] = None
        while elapsed < timeout:
            poll_interval = backoff_schedule[min(attempt, len(backoff_schedule) - 1)]
            attempt += 1
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval
            status = ""
            rejection: Optional[TagRejection] = None
            try:
                resp = await self.agent.client._async_request(
                    "GET",
                    f"{self.agent.client.api_base}/nodes/{self.agent.node_id}",
                    headers=self.agent.client._get_auth_headers(),
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    status = (data.get("lifecycle_status") or "").strip().lower()
                    if status == "offline":
                        rejection = tag_rejection_from_node(data)
            except Exception as e:
                log_debug(f"Polling for approval status failed: {e}")

            if status == "offline":
                msg = format_tag_rejection(self.agent.node_id, rejection)
                log_error(msg)
                self.registration_stopped = True
                raise _reported(RegistrationError(msg))

            if status and status != "pending_approval":
                return

            if (
                last_heartbeat_elapsed is None
                or (elapsed - last_heartbeat_elapsed) >= heartbeat_interval
            ):
                await self._send_approval_wait_heartbeat()
                last_heartbeat_elapsed = float(elapsed)
                if self.registration_stopped:
                    raise RegistrationError(
                        f"Agent '{self.agent.node_id}' instance registration stopped while waiting for approval"
                    )

            log_debug(f"Node '{self.agent.node_id}' still pending approval...")

        log_error(
            f"Node '{self.agent.node_id}' approval timed out after {timeout}s"
        )
        raise TimeoutError(
            f"Agent '{self.agent.node_id}' tag approval timed out after {timeout} seconds. "
            "Please approve the agent's tags in the control plane admin UI."
        )

    def send_heartbeat(self):
        """Send heartbeat to AgentField server"""
        if not self.agent.agentfield_connected:
            return  # Skip heartbeat if not connected to AgentField

        try:
            if getattr(self.agent, "agent_instance_id", ""):
                if self.registration_stopped or self.agent._shutdown_requested:
                    return
                self.agent.client.send_enhanced_heartbeat_sync(
                    self.agent.node_id, self._heartbeat_data()
                )
                return
            headers = {"Content-Type": "application/json"}
            if self.agent.api_key:
                headers["X-API-Key"] = self.agent.api_key
            response = requests.post(
                f"{self.agent.agentfield_server}/api/v1/nodes/{self.agent.node_id}/heartbeat",
                headers=headers,
                timeout=5,
            )
            if response.status_code == 200:
                log_heartbeat("Heartbeat sent successfully")
            else:
                log_warn(
                    f"Heartbeat failed with status {response.status_code}: {response.text}"
                )
        except Exception as e:
            log_error(f"Failed to send heartbeat: {e}")

    def heartbeat_worker(
        self, interval: int = 30
    ):  # pragma: no cover - long-running thread loop
        """Background worker that sends periodic heartbeats"""
        if not self.agent.agentfield_connected:
            log_heartbeat(
                "Heartbeat worker skipped - not connected to AgentField server"
            )
            return

        log_heartbeat(f"Starting heartbeat worker (interval: {interval}s)")
        while not self.agent._heartbeat_stop_event.wait(interval):
            self.send_heartbeat()
        log_heartbeat("Heartbeat worker stopped")

    def start_heartbeat(self, interval: int = 30):
        """Start the heartbeat background thread"""
        if not self.agent.agentfield_connected:
            return  # Skip heartbeat if not connected to AgentField

        if (
            self.agent._heartbeat_thread is None
            or not self.agent._heartbeat_thread.is_alive()
        ):
            self.agent._heartbeat_stop_event.clear()
            self.agent._heartbeat_thread = threading.Thread(
                target=self.heartbeat_worker, args=(interval,), daemon=True
            )
            self.agent._heartbeat_thread.start()

    def stop_heartbeat(self):
        """Stop the heartbeat background thread"""
        if self.agent._heartbeat_thread and self.agent._heartbeat_thread.is_alive():
            log_debug("Stopping heartbeat worker...")
            self.agent._heartbeat_stop_event.set()
            self.agent._heartbeat_thread.join(timeout=5)

    def _heartbeat_data(self) -> HeartbeatData:
        return HeartbeatData(
            status=self.agent._current_status,
            timestamp=datetime.now().isoformat(),
            version=getattr(self.agent, "version", "") or "",
            instance_id=getattr(self.agent, "agent_instance_id", "") or "",
        )

    @property
    def recovery_pending(self) -> bool:
        return self._reregister_not_before > 0

    def stop_on_terminal_conflict(self, message: str) -> bool:
        if (
            "node instance lost" not in message
            and "same version and capabilities" not in message
        ):
            return False
        if not self.registration_stopped:
            self.registration_stopped = True
            log_error(f"Instance for {self.agent.node_id} cannot register: {message}")
        return True

    async def _record_conflict(self, message: str) -> bool:
        self.stop_on_terminal_conflict(message)
        return False

    async def _reregister_instance(self, message: str) -> bool:
        if self.stop_on_terminal_conflict(message) or "not registered" not in message:
            return False
        if self.agent._shutdown_requested:
            return False
        recovered = False
        try:
            success, payload = await register_current_agent(self.agent)
            if not success:
                return False
            if payload:
                self.agent._apply_discovery_response(payload)
                if payload.get("status") == "pending_approval":
                    try:
                        await self._wait_for_approval()
                    except RegistrationError:
                        self.registration_stopped = True
                        return False
            if self.agent._shutdown_requested:
                return False
            # Registration alone does not mark the boot ready. Retry once.
            recovered = await self.agent.client.send_enhanced_heartbeat(
                self.agent.node_id,
                self._heartbeat_data(),
                on_conflict=self._record_conflict,
            )
            return recovered
        finally:
            if not recovered and not self.registration_stopped:
                # Equal jitter avoids lockstep retries and bounds the delay at 60s.
                self._reregister_not_before = monotonic() + random.uniform(
                    self._retry_delay / 2, self._retry_delay
                )
                self._retry_delay = min(60.0, self._retry_delay * 2)

    async def send_enhanced_heartbeat(self) -> bool:
        """Share one heartbeat and any registration it triggers across callers."""
        if (
            not self.agent.agentfield_connected
            or self.registration_stopped
            or getattr(self.agent, "_shutdown_requested", False)
        ):
            return False
        task = self._heartbeat_inflight
        if task is None or task.done():
            task = asyncio.create_task(self._send_heartbeat())
            self._heartbeat_inflight = task
        return await asyncio.shield(task)

    async def _send_heartbeat(self) -> bool:
        try:
            success = await self.agent.client.send_enhanced_heartbeat(
                self.agent.node_id,
                self._heartbeat_data(),
                on_conflict=self._reregister_instance
                if monotonic() >= self._reregister_not_before
                else self._record_conflict,
            )
            if success:
                self._reregister_not_before = 0.0
                self._retry_delay = 2.0
                log_heartbeat(
                    f"Enhanced heartbeat sent - Status: {self.agent._current_status.value}"
                )
            return success
        except Exception as e:
            if self.agent.dev_mode:
                log_error(f"Enhanced heartbeat failed: {e}")
            return False

    async def notify_shutdown(self) -> bool:
        """
        Notify AgentField server of graceful shutdown.

        Returns:
            True if notification was successful, False otherwise
        """
        if not self.agent.agentfield_connected:
            return False

        try:
            success = await self.agent.client.notify_graceful_shutdown(
                self.agent.node_id, instance_id=getattr(self.agent, "agent_instance_id", "")
            )
            if self.agent.dev_mode and success:
                log_success("Graceful shutdown notification sent")
            return success
        except Exception as e:
            if self.agent.dev_mode:
                log_error(f"Shutdown notification failed: {e}")
            return False

    def setup_fast_lifecycle_signal_handlers(
        self,
    ) -> None:  # pragma: no cover - requires OS signal integration
        """
        Setup signal handler for fast lifecycle status while allowing uvicorn to perform graceful shutdown.

        - Only intercepts SIGTERM to mark the agent offline and notify AgentField immediately.
        - Leaves SIGINT (Ctrl+C) to uvicorn so its shutdown hooks run and resources are cleaned up.
        """

        def signal_handler(signum: int, frame) -> None:
            """Handle SIGTERM: mark offline, notify AgentField, then re-emit the signal for default handling."""
            signal_name = "SIGTERM" if signum == signal.SIGTERM else "SIGINT"

            if self.agent.dev_mode:
                log_warn(
                    f"{signal_name} received - initiating graceful shutdown via uvicorn"
                )

            if not self.agent._shutdown_requested:
                self.agent._shutdown_requested = True
                self.agent._current_status = AgentStatus.OFFLINE

                # Best-effort immediate notification to AgentField
                try:
                    success = self.agent.client.notify_graceful_shutdown_sync(
                        self.agent.node_id, instance_id=getattr(self.agent, "agent_instance_id", "")
                    )
                    if self.agent.dev_mode:
                        state = "sent" if success else "failed"
                        log_info(f"Shutdown notification {state}")
                except Exception as e:
                    if self.agent.dev_mode:
                        log_error(f"Shutdown notification error: {e}")

            # IMPORTANT: Do not perform heavy cleanup here. Let FastAPI/uvicorn shutdown events handle it.
            # Re-install default handler and re-emit the same signal so uvicorn orchestrates cleanup.
            try:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
            except Exception:
                # Fallback: polite exit (still allows finally blocks/atexit to run)
                import sys

                sys.exit(0)

        try:
            # Only register for SIGTERM; leave SIGINT (Ctrl+C) to uvicorn
            signal.signal(signal.SIGTERM, signal_handler)

            if self.agent.dev_mode:
                log_debug("Fast lifecycle signal handler registered (SIGTERM only)")
        except Exception as e:
            if self.agent.dev_mode:
                log_error(f"Failed to setup signal handlers: {e}")

    async def register_with_fast_lifecycle(
        self, port: int
    ) -> bool:  # pragma: no cover - fast-path relies on external coordination
        """
        Register agent with immediate status reporting for fast lifecycle.

        Args:
            port: The port the agent is running on

        Returns:
            True if registration was successful, False otherwise
        """
        from agentfield.agent import _build_callback_candidates, _resolve_callback_url

        if not self.agent.base_url:
            self.agent.callback_candidates = _build_callback_candidates(
                self.agent.callback_url, port
            )
            if self.agent.callback_candidates:
                self.agent.base_url = self.agent.callback_candidates[0]
                log_debug(
                    f"Fast lifecycle - Resolved callback URL during registration: {self.agent.base_url}"
                )
            else:
                self.agent.base_url = _resolve_callback_url(
                    self.agent.callback_url, port
                )
                log_debug(
                    f"Fast lifecycle - Resolved callback URL during registration: {self.agent.base_url}"
                )
        else:
            import urllib.parse

            parsed = urllib.parse.urlparse(self.agent.base_url)
            if parsed.port != port:
                self.agent.base_url = f"{parsed.scheme}://{parsed.hostname}:{port}"
                log_debug(
                    f"Fast lifecycle - Updated port in existing callback URL: {self.agent.base_url}"
                )
            else:
                log_debug(
                    f"Fast lifecycle - Using existing callback URL: {self.agent.base_url}"
                )

        if not self.agent.callback_candidates:
            self.agent.callback_candidates = _build_callback_candidates(
                self.agent.base_url, port
            )
        elif (
            self.agent.base_url
            and self.agent.callback_candidates
            and self.agent.callback_candidates[0] != self.agent.base_url
        ):
            if self.agent.base_url in self.agent.callback_candidates:
                self.agent.callback_candidates.remove(self.agent.base_url)
            self.agent.callback_candidates.insert(0, self.agent.base_url)

        log_debug(f"Fast lifecycle - Final callback URL: {self.agent.base_url}")
        log_debug(
            f"Fast lifecycle - Original callback_url parameter: {self.agent.callback_url}"
        )
        log_debug(
            f"Fast lifecycle - AGENT_CALLBACK_URL env var: {os.environ.get('AGENT_CALLBACK_URL', 'NOT_SET')}"
        )
        log_debug(f"Fast lifecycle - Port: {port}")

        try:
            if self.agent.dev_mode:
                log_info(
                    f"Fast registration with AgentField server at {self.agent.agentfield_server}"
                )
                log_info(f"Using callback URL: {self.agent.base_url}")

            # Register with STARTING status for immediate visibility
            discovery_payload = self.agent._build_callback_discovery_payload()

            success, payload = await self.agent.client.register_agent_with_status(
                node_id=self.agent.node_id,
                reasoners=self.agent.reasoners,
                skills=self.agent.skills,
                base_url=self.agent.base_url,
                status=AgentStatus.STARTING,
                discovery=discovery_payload,
                vc_metadata=self.agent._build_vc_metadata(),
                version=self.agent.version,
                agent_metadata=self.agent._build_agent_metadata(),
                tags=self.agent.agent_tags,
                instance_id=getattr(self.agent, "agent_instance_id", "") or "",
            )

            if success:
                if payload:
                    self.agent._apply_discovery_response(payload)
                if self.agent.dev_mode:
                    log_success(
                        f"Fast registration successful - Status: {AgentStatus.STARTING.value}"
                    )
                self.agent.agentfield_connected = True

                # Attempt DID registration after successful AgentField registration
                if self.agent.did_manager:
                    did_success = self.agent._register_agent_with_did()
                    if not did_success and self.agent.dev_mode:
                        log_warn(
                            "DID registration failed, continuing without DID functionality"
                        )

                return True
            else:
                if self.agent.dev_mode:
                    log_error("Fast registration failed")
                self.agent.agentfield_connected = False
                return False

        except Exception as e:
            self.agent.agentfield_connected = False
            if self.agent.dev_mode:
                log_warn(f"Fast registration error: {e}")
            return False

    async def enhanced_heartbeat_loop(self, interval: int) -> None:
        """
        Background loop for sending enhanced heartbeats with status information.

        Args:
            interval: Heartbeat interval in seconds
        """
        if self.agent.dev_mode:
            log_debug(f"Enhanced heartbeat loop started (interval: {interval}s)")

        while not self.agent._shutdown_requested:
            try:
                # Send enhanced heartbeat
                success = await self.send_enhanced_heartbeat()

                if self.registration_stopped:
                    break
                if not success and self.agent.dev_mode:
                    log_warn("Enhanced heartbeat failed - retrying next cycle")

                # Wait for next heartbeat interval
                await asyncio.sleep(interval)

            except asyncio.CancelledError:
                if self.agent.dev_mode:
                    log_debug("Enhanced heartbeat loop cancelled")
                break
            except Exception as e:
                if self.agent.dev_mode:
                    log_error(f"Enhanced heartbeat loop error: {e}")
                # Continue loop even on errors
                await asyncio.sleep(interval)

        if self.agent.dev_mode:
            log_debug("Enhanced heartbeat loop stopped")
