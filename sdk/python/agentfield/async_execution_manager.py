"""
Async Execution Manager for the AgentField SDK.

This module provides the central orchestrator for managing hundreds of concurrent
async executions with intelligent polling, resource management, and comprehensive
monitoring capabilities.
"""

import asyncio
import contextvars
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urljoin

import aiohttp

from .async_config import AsyncConfig
from .async_lifecycle import (
    cancel_and_await_if_same_loop,
    current_running_loop,
)
from .execution_state import (
    ExecuteError,
    ExecutionPriority,
    ExecutionState,
    ExecutionStatus,
    is_permanent_refusal,
)
from .exceptions import (
    AgentFieldClientError,
    ExecutionCancelledError,
    ExecutionFailedError,
    ExecutionTimeoutError,
)
from .http_connection_manager import ConnectionManager
from .logger import get_logger
from .result_cache import ResultCache
from .status import normalize_status
from .types import WebhookConfig

logger = get_logger(__name__)


def _create_background_task(coro: Any) -> asyncio.Task:
    """Create manager-owned work without inheriting a caller's run context."""
    return contextvars.Context().run(asyncio.create_task, coro)


def _log_without_execution_context(method: Any, message: str) -> None:
    """Keep lifecycle records out of execution-scoped log streams."""
    contextvars.Context().run(method, message)


async def _safe_pause_callback(callback: Any, name: str, timeout: float = 2.0) -> None:
    """Run a pause-transition callback, swallowing any exception.

    The on_child_waiting / on_child_running hooks fire HTTP calls to the
    control plane (for multi-hop pause propagation). A transient blip there
    must not break the wait loop or leave the local pause_clock stuck.
    Bounded by ``timeout`` so a hung control plane can't stall the wait
    loop — propagation is best-effort, and a missed update just falls back
    to one-hop pause-clock semantics (the prior behavior).
    """
    try:
        await asyncio.wait_for(callback(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.debug(f"{name} callback timed out after {timeout}s (swallowed)")
    except Exception as exc:
        logger.debug(f"{name} callback raised (swallowed): {exc}")


class LazyAsyncLock:
    """Deferred asyncio.Lock that instantiates once the event loop is running."""

    def __init__(self):
        self._lock: Optional[asyncio.Lock] = None

    def _lock_obj(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def __aenter__(self):
        return await self._lock_obj().__aenter__()

    async def __aexit__(self, exc_type, exc, tb):
        return await self._lock_obj().__aexit__(exc_type, exc, tb)


class LazySemaphore:
    """Deferred asyncio.Semaphore that instantiates within the active loop."""

    def __init__(self, size_factory):
        self._size_factory = size_factory
        self._sem: Optional[asyncio.Semaphore] = None

    def _sem_obj(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(max(1, int(self._size_factory())))
        return self._sem

    async def acquire(self):
        return await self._sem_obj().acquire()

    def release(self):
        self._sem_obj().release()

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.release()


@dataclass
class PollingMetrics:
    """Metrics for polling performance monitoring."""

    total_polls: int = 0
    successful_polls: int = 0
    failed_polls: int = 0
    timeout_polls: int = 0
    batch_polls: int = 0
    average_poll_duration: float = 0.0
    last_poll_time: float = field(default_factory=time.time)

    @property
    def success_rate(self) -> float:
        """Calculate polling success rate as a percentage."""
        if self.total_polls == 0:
            return 0.0
        return (self.successful_polls / self.total_polls) * 100

    def record_poll(
        self, success: bool, duration: float, timeout: bool = False
    ) -> None:
        """Record a polling operation."""
        self.total_polls += 1
        self.last_poll_time = time.time()

        if success:
            self.successful_polls += 1
        else:
            self.failed_polls += 1
            if timeout:
                self.timeout_polls += 1

        # Update average duration using exponential moving average
        alpha = 0.1  # Smoothing factor
        self.average_poll_duration = (
            alpha * duration + (1 - alpha) * self.average_poll_duration
        )


@dataclass
class ExecutionManagerMetrics:
    """Comprehensive metrics for the execution manager."""

    # Execution counts
    total_executions: int = 0
    active_executions: int = 0
    completed_executions: int = 0
    failed_executions: int = 0
    cancelled_executions: int = 0
    timeout_executions: int = 0

    # Performance metrics
    average_execution_time: float = 0.0
    average_queue_time: float = 0.0
    peak_concurrent_executions: int = 0

    # Resource metrics
    memory_usage_mb: float = 0.0
    cleanup_operations: int = 0

    # Polling metrics
    polling_metrics: PollingMetrics = field(default_factory=PollingMetrics)

    # Timestamps
    created_at: float = field(default_factory=time.time)
    last_cleanup: float = field(default_factory=time.time)

    @property
    def uptime(self) -> float:
        """Get manager uptime in seconds."""
        return time.time() - self.created_at

    @property
    def success_rate(self) -> float:
        """Calculate execution success rate as a percentage."""
        total_completed = (
            self.completed_executions
            + self.failed_executions
            + self.cancelled_executions
            + self.timeout_executions
        )
        if total_completed == 0:
            return 0.0
        return (self.completed_executions / total_completed) * 100


class AsyncExecutionManager:
    """
    Central orchestrator for managing hundreds of concurrent async executions.

    This class provides:
    - Concurrent execution tracking with ExecutionState objects
    - Intelligent polling with adaptive intervals based on execution age
    - Resource management with cleanup of completed executions
    - Background polling task coordination using asyncio
    - Thread-safe operations for concurrent access
    - Comprehensive metrics and monitoring
    - Integration with ConnectionManager and ResultCache
    """

    def __init__(
        self,
        base_url: str,
        config: Optional[AsyncConfig] = None,
        connection_manager: Optional[ConnectionManager] = None,
        result_cache: Optional[ResultCache] = None,
        auth_headers: Optional[Dict[str, str]] = None,
        did_authenticator: Optional[Any] = None,
    ):
        """
        Initialize the async execution manager.

        Args:
            base_url: Base URL for the af server
            config: AsyncConfig instance for configuration parameters
            connection_manager: Optional ConnectionManager instance
            result_cache: Optional ResultCache instance
            auth_headers: Optional auth headers (e.g. X-API-Key) included in
                every polling request to the control plane
            did_authenticator: Optional DIDAuthenticator for signing requests
        """
        self.base_url = base_url.rstrip("/")
        self.config = config or AsyncConfig()
        self._auth_headers: Dict[str, str] = dict(auth_headers) if auth_headers else {}

        # Validate configuration
        self.config.validate()

        # Initialize components
        self.connection_manager = connection_manager or ConnectionManager(self.config)
        self.result_cache = result_cache or ResultCache(self.config)
        self._did_authenticator = did_authenticator

        # Execution tracking
        self._executions: Dict[str, ExecutionState] = {}
        self._execution_lock = LazyAsyncLock()
        self._capacity_semaphore = LazySemaphore(
            lambda: self.config.max_concurrent_executions
        )

        # Event stream configuration
        self._event_stream_headers: Dict[str, str] = {}

        # Polling coordination
        self._polling_task: Optional[asyncio.Task] = None
        self._polling_semaphore = LazySemaphore(lambda: self.config.max_active_polls)
        self._shutdown_event: Optional[asyncio.Event] = None

        # Metrics and monitoring
        self.metrics = ExecutionManagerMetrics()

        # Background tasks
        self._cleanup_task: Optional[asyncio.Task] = None
        self._metrics_task: Optional[asyncio.Task] = None
        self._event_stream_task: Optional[asyncio.Task] = None
        # The event loop the background tasks are bound to. Recorded at
        # start() so stop() can tell whether it's safe to await them or must
        # cancel cross-loop (mixing threads/asyncio, #620/#623).
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Circuit breaker state
        self._circuit_breaker_failures = 0
        self._circuit_breaker_last_failure = 0.0
        self._circuit_breaker_open = False

        logger.debug(f"AsyncExecutionManager initialized with base_url={base_url}")

    def set_event_stream_headers(self, headers: Optional[Dict[str, str]]) -> None:
        """Configure headers forwarded to the SSE event stream."""

        if headers is None:
            self._event_stream_headers = {}
            return

        self._event_stream_headers = {
            key: value for key, value in headers.items() if value is not None
        }

    async def __aenter__(self):
        """Async context manager entry."""
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.stop()

    async def start(self) -> None:
        """
        Start the execution manager and all background tasks.

        Raises:
            AgentFieldClientError: If manager is already started
        """
        if self._polling_task is not None:
            raise AgentFieldClientError("AsyncExecutionManager is already started")

        # Start components
        await self.connection_manager.start()
        await self.result_cache.start()

        if self._shutdown_event is None:
            self._shutdown_event = asyncio.Event()
        self._shutdown_event.clear()

        # Record the loop these background tasks are bound to so stop() can
        # tell whether it's safe to await them (same loop) or must cancel
        # them cross-loop without awaiting (#620/#623).
        self._loop = current_running_loop()

        # Start background tasks
        self._polling_task = _create_background_task(self._polling_loop())
        self._cleanup_task = _create_background_task(self._cleanup_loop())

        if self.config.enable_performance_logging:
            self._metrics_task = _create_background_task(self._metrics_loop())

        if self.config.enable_event_stream:
            self._event_stream_task = _create_background_task(self._event_stream_loop())

        _log_without_execution_context(
            logger.info,
            f"AsyncExecutionManager started with max_concurrent={self.config.max_concurrent_executions}",
        )

    async def stop(self) -> None:
        """
        Stop the execution manager and cleanup all resources.

        Loop-aware: background tasks are only awaited when stop() runs on the
        loop they were created on. When called from a different loop (the
        sync/async mixing case in #620/#623), they are cancelled on their
        owning loop without awaiting to avoid the ``got Future attached to a
        different loop`` RuntimeError. Downstream component teardown
        (connection_manager, result_cache) is likewise loop-aware.
        """
        _log_without_execution_context(logger.info, "Stopping AsyncExecutionManager...")

        current_loop = current_running_loop()
        owning_loop = self._loop

        # Signal shutdown only when we're on the owning loop — asyncio.Event
        # is not safe to set from a foreign loop, and the loop-aware cancel
        # below tears the tasks down regardless.
        if self._shutdown_event is not None and owning_loop is current_loop:
            self._shutdown_event.set()

        # Cancel background tasks, awaiting only when safe (same loop).
        tasks_to_cancel = [
            self._polling_task,
            self._cleanup_task,
            self._metrics_task,
            self._event_stream_task,
        ]

        # First failure seen while tearing things down. Teardown continues
        # past it and it is re-raised once everything has been attempted, so
        # one stubborn task or execution cannot strand the rest.
        first_error: Optional[BaseException] = None

        try:
            for task in tasks_to_cancel:
                try:
                    await cancel_and_await_if_same_loop(task, owning_loop)
                except BaseException as exc:  # noqa: BLE001 - re-raised below
                    # Keep sweeping. The finally below drops the last
                    # reference to every task in this list, so a task that
                    # refuses to die must not leave the ones behind it
                    # pending and unreachable. BaseException rather than
                    # Exception on purpose: narrowing it would let a
                    # CancelledError skip the cleanup, the #909 regression
                    # this finally-based structure exists to prevent.
                    if first_error is None:
                        first_error = exc
        finally:
            self._polling_task = None
            self._cleanup_task = None
            self._metrics_task = None
            self._event_stream_task = None
            self._loop = None

            try:
                # Cancel all active executions. The _execution_lock is an
                # asyncio.Lock bound to the owning loop — taking it from a
                # foreign loop would raise. On a cross-loop stop, schedule
                # cancellation on the owning loop instead.
                if owning_loop is current_loop:
                    async with self._execution_lock:
                        cancel_error = self._cancel_active_executions(
                            "Manager shutdown"
                        )
                    if first_error is None:
                        first_error = cancel_error
                elif owning_loop is not None and not owning_loop.is_closed():

                    def _cancel_on_owner():
                        async def _do_cancel():
                            async with self._execution_lock:
                                error = self._cancel_active_executions(
                                    "Manager shutdown (cross-loop)"
                                )
                            if error is not None:
                                # Nobody is waiting on this task, so the
                                # failure is reported here rather than lost.
                                logger.debug(
                                    f"Cross-loop execution cancel failed: {error!r}"
                                )

                        owning_loop.create_task(_do_cancel())

                    try:
                        owning_loop.call_soon_threadsafe(_cancel_on_owner)
                    except Exception:
                        logger.debug(
                            "Could not schedule cross-loop execution cancel",
                            exc_info=True,
                        )
            finally:
                try:
                    await self.connection_manager.close()
                finally:
                    await self.result_cache.stop()

        if first_error is not None:
            _log_without_execution_context(
                logger.warning,
                f"AsyncExecutionManager stopped, but teardown reported {first_error!r}",
            )
            raise first_error

        _log_without_execution_context(logger.info, "AsyncExecutionManager stopped")

    def _cancel_active_executions(self, reason: str) -> Optional[BaseException]:
        """Cancel every active execution, returning the first failure.

        Each execution gets its own try/except so a cancel that raises cannot
        leave the executions behind it QUEUED forever with their capacity
        slots held. The failure is returned rather than swallowed; the caller
        decides whether to re-raise it.

        Callers must already hold ``_execution_lock``.
        """
        first_error: Optional[BaseException] = None
        for execution in list(self._executions.values()):
            if not execution.is_active:
                continue
            try:
                execution.cancel(reason)
                self._release_capacity_for_execution(execution)
            except BaseException as exc:  # noqa: BLE001 - returned to caller
                if first_error is None:
                    first_error = exc
        return first_error

    async def submit_execution(
        self,
        target: str,
        input_data: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        priority: ExecutionPriority = ExecutionPriority.NORMAL,
        webhook: Optional[Union[WebhookConfig, Dict[str, Any]]] = None,
    ) -> str:
        """
        Submit an async execution and return execution_id.

        Args:
            target: Target endpoint for execution
            input_data: Input data for the execution
            headers: Optional HTTP headers
            timeout: Optional execution timeout (uses config default if None)
            priority: Execution priority for queue management

        Returns:
            str: Execution ID for tracking the execution

        Raises:
            AgentFieldClientError: If manager is not started or circuit breaker is open
            aiohttp.ClientError: For HTTP-related errors
        """
        if self._polling_task is None:
            raise AgentFieldClientError("AsyncExecutionManager is not started")

        # Check circuit breaker
        if self._is_circuit_breaker_open():
            raise AgentFieldClientError(
                "Circuit breaker is open - too many recent failures"
            )

        # Reserve capacity slot; released once terminal
        await self._capacity_semaphore.acquire()

        # Prepare request
        url = self._build_url(f"/api/v1/execute/async/{target}")
        request_headers = {"Content-Type": "application/json", **(headers or {})}
        payload: Dict[str, Any] = {
            "input": input_data,
        }

        if webhook:
            if isinstance(webhook, WebhookConfig):
                payload["webhook"] = webhook.to_payload()
            elif isinstance(webhook, dict):
                payload["webhook"] = webhook
            else:
                raise TypeError("webhook must be a WebhookConfig or dict")

        # Serialize with compact separators so the signed bytes match what gets sent.
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

        # Add DID authentication headers if configured
        if (
            self._did_authenticator is not None
            and self._did_authenticator.is_configured
        ):
            did_headers = self._did_authenticator.sign_headers(body_bytes)
            request_headers.update(did_headers)

        # Set timeout
        execution_timeout = timeout or self.config.default_execution_timeout

        try:
            # Submit execution
            start_time = time.time()
            async with self.connection_manager.get_session() as session:
                response = await session.post(
                    url,
                    data=body_bytes,
                    headers=request_headers,
                    timeout=self.config.polling_timeout,
                )
                if response.status >= 400:
                    try:
                        error_body = await response.json()
                    except Exception:
                        error_body = None
                    body_msg = ""
                    if isinstance(error_body, dict):
                        body_msg = (
                            error_body.get("message") or error_body.get("error") or ""
                        )
                    msg = (
                        f"{response.status}, {body_msg}"
                        if body_msg
                        else str(response.status)
                    )
                    raise ExecuteError(response.status, msg, error_body)
                result = await response.json()

            execution_id = result.get("execution_id")
            if not execution_id:
                raise ValueError("Server did not return execution_id")

            workflow_id = result.get("workflow_id") or result.get("run_id")
            status = self._map_execution_status(result.get("status"))
            raw_reason = result.get("status_reason")
            status_reason = (
                raw_reason.strip() or None if isinstance(raw_reason, str) else None
            )
            created_at = self._parse_timestamp(result.get("created_at"))
            webhook_registered = bool(result.get("webhook_registered"))
            webhook_error = result.get("webhook_error")

            if webhook and not webhook_registered and webhook_error:
                logger.warning(
                    "Webhook registration rejected for %s: %s",
                    target,
                    webhook_error,
                )

            # Create execution state
            execution_state = ExecutionState(
                execution_id=execution_id,
                target=target,
                input_data=input_data,
                status=status,
                status_reason=status_reason,
                priority=priority,
                timeout=execution_timeout,
                workflow_id=workflow_id,
                created_at=created_at or datetime.now(timezone.utc),
                updated_at=created_at or datetime.now(timezone.utc),
                webhook_registered=webhook_registered,
                webhook_error=webhook_error,
            )

            # Store execution
            async with self._execution_lock:
                self._executions[execution_id] = execution_state
                self.metrics.total_executions += 1
                self.metrics.active_executions += 1

                # Update peak concurrent executions
                if (
                    self.metrics.active_executions
                    > self.metrics.peak_concurrent_executions
                ):
                    self.metrics.peak_concurrent_executions = (
                        self.metrics.active_executions
                    )

            if execution_state.is_terminal:
                await self._poll_single_execution(execution_state)

            # Reset circuit breaker on success
            self._circuit_breaker_failures = 0

            duration = time.time() - start_time
            logger.debug(
                f"Submitted execution {execution_id[:8]}... for target {target} in {duration:.3f}s"
            )

            return execution_id

        except Exception as e:
            self._capacity_semaphore.release()
            if not is_permanent_refusal(e):
                self._record_circuit_breaker_failure()
            logger.error(f"Failed to submit execution for target {target}: {e}")
            raise

    def _map_execution_status(self, status: Optional[str]) -> ExecutionStatus:
        if not status:
            return ExecutionStatus.QUEUED
        normalized = status.lower()
        if normalized in ExecutionStatus._value2member_map_:
            return ExecutionStatus._value2member_map_[normalized]
        return ExecutionStatus.QUEUED

    @staticmethod
    def _parse_timestamp(value: Optional[str]) -> Optional[datetime]:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    async def wait_for_result(
        self,
        execution_id: str,
        timeout: Optional[float] = None,
        pause_clock: Optional[Any] = None,
        on_child_waiting: Optional[Any] = None,
        on_child_running: Optional[Any] = None,
    ) -> Any:
        """
        Wait for execution result with intelligent polling.

        Args:
            execution_id: Execution ID to wait for
            timeout: Optional timeout override
            pause_clock: Optional ``PauseClock`` whose accumulated paused
                seconds are subtracted from elapsed wall-clock when checking
                ``timeout``. Supplied by ``Agent.call()`` so the wait
                doesn't time out while the awaited child is parked on a
                human approval — the active-time semantics here match the
                reasoner watchdog in ``_execute_async_with_callback``.
            on_child_waiting: Optional async callable fired (best-effort,
                fire-and-forget) when the awaited child transitions into
                WAITING. ``Agent.call`` wires this to push the AWAITER's own
                execution status to WAITING so any further ancestor sees
                WAITING transitively — without this, the parent's pause-clock
                only pauses for immediate-child waits, not for grandchild or
                deeper waits, and the great-grandparent times out at
                wallclock on multi-hop call chains.
            on_child_running: Mirror of ``on_child_waiting`` fired when the
                child exits WAITING, used to push the awaiter back to
                RUNNING. Exceptions from either callback are swallowed so a
                transient control-plane blip can't break the wait loop.

        Returns:
            Any: Execution result

        Raises:
            KeyError: If execution_id is not found
            ExecutionTimeoutError: If execution times out
            ExecutionFailedError: If the reasoner ran and returned a failed status
            ExecutionCancelledError: If the execution was cancelled (user intent)
            AgentFieldClientError: For other transport / submission failures
        """
        # Check cache first
        cached_result = self.result_cache.get_execution_result(execution_id)
        if cached_result is not None:
            logger.debug(f"Retrieved cached result for execution {execution_id[:8]}...")
            return cached_result

        # Get execution state
        async with self._execution_lock:
            execution = self._executions.get(execution_id)
            if execution is None:
                raise KeyError(f"Execution {execution_id} not found")

        # Set timeout
        wait_timeout = (
            timeout or execution.timeout or self.config.default_execution_timeout
        )
        start_time = time.time()

        def _active_elapsed() -> float:
            elapsed = time.time() - start_time
            if pause_clock is not None:
                try:
                    elapsed -= pause_clock.total_paused()
                except Exception:
                    pass
            return elapsed

        # Tracks whether we currently have ``pause_clock`` paused on behalf of
        # the awaited child. Toggled below as we observe the child entering
        # and leaving ``WAITING`` via the polling task's status updates.
        # Polling is unconditional, so this works whether or not the SSE
        # event stream is enabled.
        child_pause_active = False
        # Attach the pause-clock to the execution state so the polling task's
        # ``is_overdue`` check is also pause-aware. Without this, the polling
        # loop's wallclock-based overdue check pre-empts the pause-aware loop
        # below: it marks the execution TIMEOUT at exactly ``timeout`` seconds
        # of wallclock — even when most of that wallclock was spent in the
        # child's ``waiting`` state — and we surface that as a spurious
        # ExecutionTimeoutError. Snapshot the previous value so we restore it
        # in the finally block (concurrent waiters on the same execution_id
        # are unusual but supported by the manager API).
        previous_pause_clock = None
        attached_pause_clock = False
        if pause_clock is not None:
            async with self._execution_lock:
                execution = self._executions.get(execution_id)
                if execution is not None:
                    previous_pause_clock = getattr(execution, "_pause_clock", None)
                    execution._pause_clock = pause_clock
                    attached_pause_clock = True
        try:
            # Wait for completion
            while _active_elapsed() < wait_timeout:
                async with self._execution_lock:
                    execution = self._executions.get(execution_id)
                    if execution is None:
                        raise KeyError(f"Execution {execution_id} was removed")

                    is_waiting = execution.status == ExecutionStatus.WAITING

                    if execution.is_terminal:
                        if execution.status == ExecutionStatus.SUCCEEDED:
                            # Cache successful result
                            if execution.result is not None:
                                self.result_cache.set_execution_result(
                                    execution_id, execution.result
                                )
                            return execution.result
                        elif execution.status == ExecutionStatus.FAILED:
                            # The reasoner ran and explicitly returned a failed
                            # result. Surface as ExecutionFailedError (a subclass
                            # of AgentFieldClientError, kept for backward compat)
                            # so Agent.call can skip the sync fallback path: the
                            # reasoner's already done its work, retrying with the
                            # same input would burn the same budget for the same
                            # outcome. Transient transport / submission errors
                            # still surface as plain AgentFieldClientError and
                            # remain retry-eligible.
                            reason_suffix = (
                                f" ({execution.status_reason})"
                                if execution.status_reason
                                else ""
                            )
                            raise ExecutionFailedError(
                                f"Execution failed: {execution.error_message}{reason_suffix}"
                            )
                        elif execution.status == ExecutionStatus.CANCELLED:
                            # Surface as ExecutionCancelledError (NOT a subclass
                            # of AgentFieldClientError) so Agent.call's
                            # sync-fallback path skips it: cancellation is
                            # explicit user intent, never retry-eligible.
                            raise ExecutionCancelledError(
                                f"Execution was cancelled: {execution._cancellation_reason}"
                            )
                        elif execution.status == ExecutionStatus.TIMEOUT:
                            reason_suffix = (
                                f" ({execution.status_reason})"
                                if execution.status_reason
                                else ""
                            )
                            raise ExecutionTimeoutError(
                                f"Execution timed out after {execution.timeout} seconds{reason_suffix}"
                            )

                # Toggle the parent's pause-clock based on the child's status.
                # Doing this in the wait loop (rather than via the SSE event
                # listener) means cross-reasoner pause propagation works
                # whenever ``Agent.call`` is awaited, regardless of whether
                # ``enable_event_stream`` is on. Done outside the lock so the
                # ``time.time()`` reads in PauseClock don't pile up under it.
                #
                # The ``on_child_waiting`` / ``on_child_running`` callbacks
                # fire in lockstep — ``Agent.call`` uses them to push the
                # AWAITER's own status to the control plane so multi-hop
                # propagation works (one-hop pause-clock pause isn't enough
                # when the awaiter has its own parent watching).
                #
                # We ``await`` the callback rather than ``create_task`` so
                # the WAITING and RUNNING notifications can't race past each
                # other and leave the awaiter stuck in WAITING after the
                # child has already resumed. ``_safe_pause_callback`` enforces
                # a short timeout and swallows exceptions, so a slow / dead
                # control plane can't stall the wait loop indefinitely.
                if pause_clock is not None:
                    if is_waiting and not child_pause_active:
                        pause_clock.start_pause()
                        child_pause_active = True
                        # INFO-level — this is the moment cascade either works
                        # or doesn't. If we never see this log for a parent
                        # awaiting a paused child, the polling task isn't
                        # marking the local ExecutionState as WAITING and the
                        # rest of the cascade can't fire.
                        logger.info(
                            f"pause_cascade: start_pause child={execution_id[:8]}... "
                            f"pause_clock_id={id(pause_clock)} "
                            f"total_paused_so_far={pause_clock.total_paused():.2f}s"
                        )
                        if on_child_waiting is not None:
                            await _safe_pause_callback(
                                on_child_waiting, "on_child_waiting"
                            )
                    elif (not is_waiting) and child_pause_active:
                        pause_clock.end_pause()
                        child_pause_active = False
                        logger.info(
                            f"pause_cascade: end_pause child={execution_id[:8]}... "
                            f"pause_clock_id={id(pause_clock)} "
                            f"total_paused_so_far={pause_clock.total_paused():.2f}s"
                        )
                        if on_child_running is not None:
                            await _safe_pause_callback(
                                on_child_running, "on_child_running"
                            )

                # Wait before next check
                await asyncio.sleep(0.1)

            # Timeout reached
            last_status_reason: Optional[str] = None
            async with self._execution_lock:
                execution = self._executions.get(execution_id)
                if execution:
                    last_status_reason = execution.status_reason
                    if execution.is_active:
                        execution.timeout_execution()
                        self.metrics.timeout_executions += 1

            reason_suffix = f" ({last_status_reason})" if last_status_reason else ""
            raise ExecutionTimeoutError(
                f"Wait timeout reached after {wait_timeout} seconds{reason_suffix}"
            )
        finally:
            # Ensure we don't leave the parent's clock stuck in a paused state
            # if we exit via terminal / timeout / exception while the child
            # was last seen waiting.
            if child_pause_active and pause_clock is not None:
                try:
                    pause_clock.end_pause()
                except Exception:
                    pass
            # Restore the previous ``_pause_clock`` so future polling passes
            # don't keep subtracting paused time from a stale parent clock.
            if attached_pause_clock:
                async with self._execution_lock:
                    execution = self._executions.get(execution_id)
                    if execution is not None:
                        execution._pause_clock = previous_pause_clock

    async def cancel_execution(
        self, execution_id: str, reason: Optional[str] = None
    ) -> bool:
        """
        Cancel an active execution.

        Args:
            execution_id: Execution ID to cancel
            reason: Optional cancellation reason

        Returns:
            bool: True if execution was cancelled, False if not found or already terminal
        """
        async with self._execution_lock:
            execution = self._executions.get(execution_id)
            if execution is None or execution.is_terminal:
                return False

            execution.cancel(reason)
            self.metrics.cancelled_executions += 1
            self.metrics.active_executions -= 1

            logger.debug(
                f"Cancelled execution {execution_id[:8]}... - {reason or 'No reason provided'}"
            )
            return True

    async def get_execution_status(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """
        Get current status of an execution.

        Args:
            execution_id: Execution ID to check

        Returns:
            Optional[Dict]: Execution status dictionary or None if not found
        """
        async with self._execution_lock:
            execution = self._executions.get(execution_id)
            if execution is None:
                return None

            return execution.to_dict()

    async def list_executions(
        self,
        status_filter: Optional[ExecutionStatus] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        List executions with optional filtering.

        Args:
            status_filter: Optional status to filter by
            limit: Optional limit on number of results

        Returns:
            List[Dict]: List of execution status dictionaries
        """
        async with self._execution_lock:
            executions = list(self._executions.values())

            # Apply status filter
            if status_filter:
                executions = [e for e in executions if e.status == status_filter]

            # Sort by creation time (newest first)
            executions.sort(key=lambda e: e.created_at, reverse=True)

            # Apply limit
            if limit:
                executions = executions[:limit]

            return [execution.to_dict() for execution in executions]

    async def cleanup_completed_executions(self) -> int:
        """
        Clean up completed executions to manage memory.

        Returns:
            int: Number of executions cleaned up
        """
        cleanup_count = 0
        current_time = time.time()

        async with self._execution_lock:
            # Collect terminal executions for retention analysis
            completed_executions = {
                exec_id: execution
                for exec_id, execution in self._executions.items()
                if execution.is_terminal
            }

            if not completed_executions:
                return 0

            removal_candidates = set()

            # Time-based pruning to keep memory bounded during long-running sessions
            retention_seconds = self.config.completed_execution_retention_seconds
            if retention_seconds > 0:
                for exec_id, execution in completed_executions.items():
                    end_time = (
                        execution.metrics.end_time or execution.metrics.submit_time
                    )
                    if end_time and (current_time - end_time) > retention_seconds:
                        removal_candidates.add(exec_id)

            # Enforce cap on stored completions after time-based pruning
            remaining = [
                (exec_id, execution)
                for exec_id, execution in completed_executions.items()
                if exec_id not in removal_candidates
            ]

            if len(remaining) > self.config.max_completed_executions:
                # Remove the oldest executions first
                remaining.sort(key=lambda item: item[1].metrics.end_time or 0)
                overflow = len(remaining) - self.config.max_completed_executions
                for i in range(overflow):
                    removal_candidates.add(remaining[i][0])

            # Apply removals and cache results where applicable
            for exec_id in removal_candidates:
                execution = completed_executions.get(exec_id)
                if execution is None:
                    continue

                if execution.is_successful and execution.result is not None:
                    self.result_cache.set_execution_result(exec_id, execution.result)

                self._release_capacity_for_execution(execution)
                self._executions.pop(exec_id, None)
                cleanup_count += 1

        if cleanup_count > 0:
            self.metrics.cleanup_operations += 1
            self.metrics.last_cleanup = current_time
            logger.debug(f"Cleaned up {cleanup_count} completed executions")

        return cleanup_count

    async def _event_stream_loop(self) -> None:
        """Listen for execution events over SSE and nudge polling."""
        logger.debug("Starting event stream loop")

        url = self._build_url(self.config.event_stream_path)
        backoff = max(self.config.event_stream_retry_backoff, 0.5)

        while not self._shutdown_event.is_set():
            try:
                request_headers = {"Accept": "text/event-stream"}
                if self._event_stream_headers:
                    request_headers.update(self._event_stream_headers)

                async with self.connection_manager.get_session() as session:
                    timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
                    async with session.get(
                        url, headers=request_headers, timeout=timeout
                    ) as response:
                        if response.status != 200:
                            body = await response.text()
                            logger.warn(
                                f"Event stream returned {response.status} for {url}: {body[:256]}"
                            )
                            await asyncio.sleep(backoff)
                            continue

                        buffer = ""
                        async for chunk in response.content.iter_chunked(1024):
                            if self._shutdown_event.is_set():
                                break
                            if not chunk:
                                continue
                            try:
                                decoded = chunk.decode("utf-8", errors="ignore")
                            except Exception:
                                continue

                            buffer += decoded

                            # Prevent unbounded buffer growth (1MB limit)
                            if len(buffer) > 1024 * 1024:
                                logger.warn(
                                    "SSE buffer exceeded 1MB limit, clearing to prevent memory leak"
                                )
                                buffer = ""
                                continue

                            while "\n\n" in buffer:
                                raw_event, buffer = buffer.split("\n\n", 1)
                                data_lines = []
                                for line in raw_event.splitlines():
                                    if line.startswith(":"):
                                        continue
                                    if line.startswith("data:"):
                                        data_lines.append(line[5:].lstrip())

                                if not data_lines:
                                    continue

                                payload_str = "\n".join(data_lines).strip()
                                if not payload_str:
                                    continue

                                try:
                                    payload = json.loads(payload_str)
                                except json.JSONDecodeError:
                                    logger.debug(
                                        f"Failed to decode SSE payload: {payload_str[:120]}"
                                    )
                                    continue

                                await self._handle_event_stream_payload(payload)

            except asyncio.CancelledError:
                break
            except Exception as e:
                if self._shutdown_event.is_set():
                    break
                logger.warn(f"Event stream error: {e}")
                await asyncio.sleep(backoff)

        logger.debug("Event stream loop stopped")

    async def _handle_event_stream_payload(self, payload: Dict[str, Any]) -> None:
        """Process a single SSE payload."""
        execution_id = payload.get("execution_id") or payload.get("executionId")
        if not execution_id:
            return

        schedule_poll = False
        status_hint = normalize_status(payload.get("status"))
        event_type = str(payload.get("type", "")).lower()

        async with self._execution_lock:
            execution = self._executions.get(execution_id)
            if execution is None:
                return

            new_status: Optional[ExecutionStatus] = None
            if event_type == "execution_started" or status_hint == "running":
                new_status = ExecutionStatus.RUNNING
            elif status_hint == "queued":
                new_status = ExecutionStatus.QUEUED
            elif status_hint == "pending":
                new_status = ExecutionStatus.PENDING
            elif status_hint in {"waiting", "paused"}:
                new_status = ExecutionStatus.WAITING
            elif status_hint in {
                "succeeded",
                "failed",
                "cancelled",
                "timeout",
            } or event_type in {"execution_completed", "execution_failed"}:
                if status_hint == "failed":
                    new_status = ExecutionStatus.FAILED
                elif status_hint == "cancelled":
                    new_status = ExecutionStatus.CANCELLED
                elif status_hint == "timeout":
                    new_status = ExecutionStatus.TIMEOUT
                else:
                    new_status = ExecutionStatus.SUCCEEDED
                schedule_poll = True

            raw_reason = payload.get("status_reason")
            if isinstance(raw_reason, str) and raw_reason.strip():
                execution.status_reason = raw_reason.strip()

            if new_status is not None and new_status != execution.status:
                execution.update_status(new_status)

        if schedule_poll:
            asyncio.create_task(self._poll_execution_immediate(execution_id))

    async def _poll_execution_immediate(self, execution_id: str) -> None:
        """Trigger an immediate poll for the provided execution."""
        async with self._execution_lock:
            execution = self._executions.get(execution_id)

        if execution is None:
            return

        if execution.is_terminal and execution.result is not None:
            return

        try:
            await self._poll_single_execution(execution)
        except Exception as exc:
            logger.debug(f"Immediate poll for {execution_id[:8]}... failed: {exc}")

    async def start_polling_task(self) -> None:
        """
        Start the background polling task.

        Note: This is automatically called by start() and should not be called manually.
        """
        if self._polling_task is None or self._polling_task.done():
            self._polling_task = asyncio.create_task(self._polling_loop())
            logger.debug("Background polling task started")

    async def stop_polling_task(self) -> None:
        """
        Stop the background polling task.

        Note: This is automatically called by stop() and should not be called manually.
        """
        if self._polling_task:
            self._polling_task.cancel()
            try:
                await self._polling_task
            except asyncio.CancelledError:
                pass
            self._polling_task = None
            logger.debug("Background polling task stopped")

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get comprehensive execution manager metrics.

        Returns:
            Dict[str, Any]: Metrics dictionary
        """

        # Update current metrics
        async def _update_metrics():
            async with self._execution_lock:
                active_count = sum(1 for e in self._executions.values() if e.is_active)
                self.metrics.active_executions = active_count

        # Run the update if we're in an async context
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_update_metrics())
        except RuntimeError:
            pass  # Not in async context

        return {
            "total_executions": self.metrics.total_executions,
            "active_executions": self.metrics.active_executions,
            "completed_executions": self.metrics.completed_executions,
            "failed_executions": self.metrics.failed_executions,
            "cancelled_executions": self.metrics.cancelled_executions,
            "timeout_executions": self.metrics.timeout_executions,
            "success_rate": self.metrics.success_rate,
            "average_execution_time": self.metrics.average_execution_time,
            "average_queue_time": self.metrics.average_queue_time,
            "peak_concurrent_executions": self.metrics.peak_concurrent_executions,
            "memory_usage_mb": self.metrics.memory_usage_mb,
            "cleanup_operations": self.metrics.cleanup_operations,
            "uptime": self.metrics.uptime,
            "polling_metrics": {
                "total_polls": self.metrics.polling_metrics.total_polls,
                "successful_polls": self.metrics.polling_metrics.successful_polls,
                "failed_polls": self.metrics.polling_metrics.failed_polls,
                "success_rate": self.metrics.polling_metrics.success_rate,
                "average_poll_duration": self.metrics.polling_metrics.average_poll_duration,
                "batch_polls": self.metrics.polling_metrics.batch_polls,
            },
            "circuit_breaker": {
                "failures": self._circuit_breaker_failures,
                "is_open": self._circuit_breaker_open,
                "last_failure": self._circuit_breaker_last_failure,
            },
            "connection_manager": self.connection_manager.get_metrics().__dict__,
            "result_cache": self.result_cache.get_stats(),
        }

    async def _polling_loop(self) -> None:
        """Background task for intelligent polling of active executions."""
        logger.debug("Starting polling loop")

        while not self._shutdown_event.is_set():
            try:
                await self._poll_active_executions()
                await asyncio.sleep(self.config.batch_poll_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Polling loop error: {e}")
                await asyncio.sleep(1.0)  # Brief pause on error

        logger.debug("Polling loop stopped")

    async def _poll_active_executions(self) -> None:
        """Poll all active executions that are ready for polling."""
        # Get executions ready for polling
        executions_to_poll = []

        async with self._execution_lock:
            for execution in self._executions.values():
                if execution.should_poll:
                    # Check for timeout
                    if execution.is_overdue:
                        execution.timeout_execution()
                        self.metrics.timeout_executions += 1
                        self.metrics.active_executions -= 1
                        continue

                    executions_to_poll.append(execution)

        if not executions_to_poll:
            return

        # Use batch polling if enabled and beneficial
        if (
            self.config.enable_batch_polling and len(executions_to_poll) >= 3
        ):  # Batch threshold
            await self._batch_poll_executions(executions_to_poll)
        else:
            await self._individual_poll_executions(executions_to_poll)

    async def _batch_poll_executions(self, executions: List[ExecutionState]) -> None:
        """Poll multiple executions in batches for efficiency."""
        # Split into batches
        batch_size = min(self.config.batch_size, len(executions))

        for i in range(0, len(executions), batch_size):
            batch = executions[i : i + batch_size]

            # Create batch requests
            requests = []
            for execution in batch:
                req: Dict[str, Any] = {
                    "method": "GET",
                    "url": self._execution_status_url(execution.execution_id),
                    "timeout": self.config.polling_timeout,
                }
                if self._auth_headers:
                    req["headers"] = dict(self._auth_headers)
                requests.append(req)

            # Execute batch
            start_time = time.time()
            try:
                responses = await self.connection_manager.batch_request(requests)
                duration = time.time() - start_time

                # Process responses
                for execution, response in zip(batch, responses):
                    await self._process_poll_response(
                        execution, response, duration / len(batch)
                    )

                self.metrics.polling_metrics.batch_polls += 1

            except Exception as e:
                logger.error(f"Batch polling failed: {e}")
                # Fall back to individual polling
                await self._individual_poll_executions(batch)

    async def _individual_poll_executions(
        self, executions: List[ExecutionState]
    ) -> None:
        """Poll executions individually with concurrency control."""

        # Use semaphore to limit concurrent polls
        async def poll_single(execution: ExecutionState):
            async with self._polling_semaphore:
                await self._poll_single_execution(execution)

        # Create tasks for concurrent polling
        tasks = [poll_single(execution) for execution in executions]
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _poll_single_execution(self, execution: ExecutionState) -> None:
        """Poll a single execution for status updates."""
        url = self._execution_status_url(execution.execution_id)

        start_time = time.time()
        try:
            kwargs: Dict[str, Any] = {"timeout": self.config.polling_timeout}
            if self._auth_headers:
                kwargs["headers"] = dict(self._auth_headers)
            response = await self.connection_manager.request("GET", url, **kwargs)
            duration = time.time() - start_time

            await self._process_poll_response(execution, response, duration)

        except Exception as e:
            duration = time.time() - start_time
            await self._process_poll_response(execution, e, duration)

    async def _process_poll_response(
        self, execution: ExecutionState, response: Any, duration: float
    ) -> None:
        """Process the response from a polling operation."""
        success = False
        timeout_occurred = False

        try:
            if isinstance(response, Exception):
                # Handle error response
                if isinstance(response, asyncio.TimeoutError):
                    timeout_occurred = True

                execution.record_poll_attempt(False, duration)

                # Update poll interval based on failure
                new_interval = min(
                    execution.current_poll_interval * 1.5, self.config.max_poll_interval
                )
                execution.update_poll_interval(new_interval)

                logger.debug(
                    f"Poll failed for execution {execution.execution_id[:8]}...: {response}"
                )

            else:
                # Handle successful response
                response.raise_for_status()
                status_data = await response.json()

                # Update execution state
                await self._update_execution_from_status(execution, status_data)

                execution.record_poll_attempt(True, duration)
                success = True

                # Update poll interval based on execution age
                new_interval = self.config.get_poll_interval_for_age(execution.age)
                execution.update_poll_interval(new_interval)

        except Exception as e:
            execution.record_poll_attempt(False, duration)
            logger.error(
                f"Error processing poll response for {execution.execution_id[:8]}...: {e}"
            )

        finally:
            # Record metrics
            self.metrics.polling_metrics.record_poll(
                success, duration, timeout_occurred
            )

    def _build_url(self, path: str) -> str:
        """Join path onto base_url, keeping any path prefix base_url has."""
        return urljoin(f"{self.base_url}/", path.lstrip("/"))

    def _execution_status_url(self, execution_id: str) -> str:
        """Return the canonical status endpoint for an execution."""
        return self._build_url(f"/api/v1/executions/{execution_id}")

    async def _update_execution_from_status(
        self, execution: ExecutionState, status_data: Dict[str, Any]
    ) -> None:
        """Update execution state from status response."""
        raw_status = status_data.get("status")
        normalized = normalize_status(raw_status)

        try:
            new_status = ExecutionStatus(normalized)
        except ValueError:
            logger.warning(
                "Unknown status '%s' for execution %s",
                normalized,
                execution.execution_id[:8],
            )
            return

        old_status = execution.status

        raw_reason = status_data.get("status_reason")
        if isinstance(raw_reason, str) and raw_reason.strip():
            execution.status_reason = raw_reason.strip()
        elif "status_reason" in status_data or (
            new_status != old_status
            and new_status
            in (
                ExecutionStatus.RUNNING,
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.QUEUED,
            )
        ):
            execution.status_reason = None

        should_apply_terminal_payload = (
            new_status != old_status
            or (new_status == ExecutionStatus.SUCCEEDED and execution.result is None)
            or (new_status == ExecutionStatus.FAILED and not execution.error_message)
        )

        # Update status and terminal payloads. Replay-hit executions can be
        # submitted as already-succeeded, so the poll that fetches their result
        # may observe "succeeded -> succeeded"; still store the result.
        if new_status != old_status or should_apply_terminal_payload:
            if new_status == ExecutionStatus.SUCCEEDED:
                result = status_data.get("result")
                execution.set_result(result)

                if not getattr(execution, "_capacity_released", False):
                    async with self._execution_lock:
                        self.metrics.completed_executions += 1
                        self.metrics.active_executions -= 1
                self._release_capacity_for_execution(execution)

            elif new_status == ExecutionStatus.FAILED:
                error_msg = (
                    status_data.get("error_message")
                    or status_data.get("error")
                    or "Execution failed"
                )
                error_details = status_data.get("error_details")
                execution.set_error(error_msg, error_details)

                if not getattr(execution, "_capacity_released", False):
                    async with self._execution_lock:
                        self.metrics.failed_executions += 1
                        self.metrics.active_executions -= 1
                self._release_capacity_for_execution(execution)
            elif new_status == ExecutionStatus.CANCELLED:
                execution.update_status(new_status)

                if not getattr(execution, "_capacity_released", False):
                    async with self._execution_lock:
                        self.metrics.cancelled_executions += 1
                        self.metrics.active_executions -= 1
                self._release_capacity_for_execution(execution)

            elif new_status == ExecutionStatus.TIMEOUT:
                execution.update_status(new_status)

                if not getattr(execution, "_capacity_released", False):
                    async with self._execution_lock:
                        self.metrics.timeout_executions += 1
                        self.metrics.active_executions -= 1
                self._release_capacity_for_execution(execution)

            else:
                execution.update_status(new_status)

            old_repr = getattr(old_status, "value", old_status)
            new_repr = getattr(new_status, "value", new_status)
            logger.debug(
                f"Execution {execution.execution_id[:8]}... status: {old_repr} -> {new_repr}"
            )
            # INFO-level for the specific WAITING / RUNNING transitions a
            # cascading parent cares about — debug-only logs were silent in
            # the failing production run so we couldn't tell whether the
            # awaited child was ever observed entering WAITING. Other status
            # transitions (queued/running/succeeded/failed) stay at debug to
            # avoid log spam from healthy workflows.
            if new_status in (ExecutionStatus.WAITING, ExecutionStatus.RUNNING) and (
                old_status != new_status
            ):
                logger.info(
                    f"pause_cascade: poll_observed execution_id={execution.execution_id} "
                    f"status_transition={old_repr}->{new_repr}"
                )

    def _release_capacity_for_execution(self, execution: ExecutionState) -> None:
        if getattr(execution, "_capacity_released", False):
            return
        execution._capacity_released = True
        try:
            self._capacity_semaphore.release()
        except ValueError:
            # Semaphore already fully released (can occur during shutdown cleanup)
            pass

    async def _cleanup_loop(self) -> None:
        """Background task for periodic cleanup of completed executions."""
        logger.debug("Starting cleanup loop")

        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(self.config.cleanup_interval)
                await self.cleanup_completed_executions()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup loop error: {e}")

        logger.debug("Cleanup loop stopped")

    async def _metrics_loop(self) -> None:
        """Background task for periodic metrics logging."""
        logger.debug("Starting metrics loop")

        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(60.0)  # Log metrics every minute

                metrics = self.get_metrics()
                logger.debug(
                    f"Execution metrics: "
                    f"active={metrics['active_executions']}, "
                    f"total={metrics['total_executions']}, "
                    f"success_rate={metrics['success_rate']:.1f}%, "
                    f"poll_success_rate={metrics['polling_metrics']['success_rate']:.1f}%"
                )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Metrics loop error: {e}")

        logger.debug("Metrics loop stopped")

    def _is_circuit_breaker_open(self) -> bool:
        """Check if circuit breaker is open."""
        if not self._circuit_breaker_open:
            return False

        # Check if recovery timeout has passed
        if (
            time.time() - self._circuit_breaker_last_failure
            > self.config.circuit_breaker_recovery_timeout
        ):
            self._circuit_breaker_open = False
            self._circuit_breaker_failures = 0
            logger.info("Circuit breaker closed - attempting recovery")
            return False

        return True

    def _record_circuit_breaker_failure(self) -> None:
        """Record a failure for circuit breaker logic."""
        self._circuit_breaker_failures += 1
        self._circuit_breaker_last_failure = time.time()

        if (
            self._circuit_breaker_failures
            >= self.config.circuit_breaker_failure_threshold
        ):
            self._circuit_breaker_open = True
            logger.warn(
                f"Circuit breaker opened after {self._circuit_breaker_failures} failures"
            )

    def __repr__(self) -> str:
        """String representation of the execution manager."""
        return (
            f"AsyncExecutionManager("
            f"base_url='{self.base_url}', "
            f"active_executions={self.metrics.active_executions}, "
            f"total_executions={self.metrics.total_executions}, "
            f"success_rate={self.metrics.success_rate:.1f}%"
            f")"
        )
