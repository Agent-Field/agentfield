"""Tests for held calls, permanent refusals, waiting status_reason, and tag approval polling."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import responses as responses_lib

import agentfield.agent_field_handler as handler_module
import agentfield.client as client_module
import agentfield.log_writer as log_writer
from agentfield.agent import Agent, clear_current_agent, set_current_agent
from agentfield.agent_field_handler import AgentFieldHandler
from agentfield.async_config import AsyncConfig
from agentfield.async_execution_manager import AsyncExecutionManager
from agentfield.client import AgentFieldClient, _Submission
from agentfield.exceptions import (
    ExecutionFailedError,
    ExecutionTimeoutError,
    RegistrationError,
)
from agentfield.execution_state import (
    ExecuteError,
    ExecutionState,
    ExecutionStatus,
    is_permanent_refusal,
)
from tests.helpers import DummyAgentFieldClient, StubAgent


class _StubAiohttpResponse:
    def __init__(self, status: int, payload=None):
        self.status = status
        self._payload = payload

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    async def json(self):
        return self._payload


class _StubHttpxResponse:
    def __init__(self, status_code: int, payload=None):
        self.status_code = status_code
        self._payload = payload
        self.content = b"{}" if payload is not None else b""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _build_agent_with_stubbed_control_plane(post_handler, get_handler=None):
    """Wire a real Agent, AgentFieldClient, and AsyncExecutionManager against stubbed HTTP."""
    cfg = AsyncConfig(
        enable_async_execution=True,
        fallback_to_sync=True,
        enable_event_stream=False,
        enable_batch_polling=False,
        initial_poll_interval=0.01,
        batch_poll_interval=0.01,
        default_execution_timeout=5.0,
        max_execution_timeout=5.0,
    )
    client = AgentFieldClient(base_url="http://control-plane.test", async_config=cfg)
    manager = AsyncExecutionManager(base_url="http://control-plane.test", config=cfg)
    manager._polling_task = object()  # Mark started without spawning background loop

    recorded_requests = []

    class _StubSession:
        async def post(self, url, data=None, headers=None, timeout=None):
            recorded_requests.append(("POST", url, "async_manager"))
            return post_handler(url, data, headers)

    class _StubConnManager:
        @asynccontextmanager
        async def get_session(self):
            yield _StubSession()

        async def request(self, method, url, **kwargs):
            recorded_requests.append((method, url, "async_manager_poll"))
            if get_handler is None:
                raise AssertionError(f"Unexpected {method} {url}")
            return get_handler(url, kwargs)

        async def batch_request(self, reqs):
            return [await self.request(r["method"], r["url"]) for r in reqs]

    manager.connection_manager = _StubConnManager()
    client._async_execution_manager = manager

    async def fake_async_request(method, url, **kwargs):
        recorded_requests.append((method, url, "client_fallback"))
        if method == "POST":
            res = post_handler(url, kwargs.get("content"), kwargs.get("headers"))
            return _StubHttpxResponse(res.status, res._payload)
        if method == "GET" and get_handler is not None:
            res = get_handler(url, kwargs)
            return _StubHttpxResponse(res.status, res._payload)
        raise AssertionError(f"Unexpected {method} {url}")

    client._async_request = fake_async_request

    agent = object.__new__(Agent)
    agent.node_id = "caller-node"
    agent.agentfield_connected = True
    agent.dev_mode = False
    agent.async_config = cfg
    agent.client = client
    agent._async_execution_manager = manager
    agent._current_execution_context = None
    return agent, client, manager, recorded_requests


# ---------------------------------------------------------------------------
# 1. Permanent refusals send exactly 1 HTTP request and preserve status/body
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (503, {"error": "agent_pending_approval", "message": "agent awaits approval"}),
        (503, {"error": "agent_approval_queue_full", "message": "hold queue full"}),
        (503, {"error": "agent_suspended", "message": "agent is suspended"}),
        (403, {"error": "access_denied", "message": "policy denied"}),
        (404, {"error": "not_found", "message": "target not found"}),
        (400, {"error": "bad_request", "message": "invalid payload"}),
        (409, {"error": "conflict", "message": "conflicting state"}),
        (422, {"error": "validation_error", "message": "unprocessable entity"}),
    ],
)
async def test_permanent_refusal_sends_single_http_request(status_code, body):
    def handle_post(url, data, headers):
        return _StubAiohttpResponse(status_code, body)

    agent, _client, _manager, recorded = _build_agent_with_stubbed_control_plane(
        handle_post
    )

    set_current_agent(agent)
    try:
        with pytest.raises(ExecuteError) as exc_info:
            await agent.call("target.reasoner", value=1)
    finally:
        clear_current_agent()

    assert exc_info.value.status_code == status_code
    assert exc_info.value.status == status_code
    assert exc_info.value.error_details == body
    assert len(recorded) == 1, f"Expected exactly 1 HTTP request, got {recorded}"


# ---------------------------------------------------------------------------
# 2. Transport error and transient 503 still use the existing fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transport_error_still_uses_sync_fallback():
    def handle_post(url, data, headers):
        # First call comes from async manager (fail with transport error);
        # fallback calls go through client._async_request and succeed.
        if len(recorded) == 1:
            raise ConnectionError("connection reset by peer")
        return _StubAiohttpResponse(
            200,
            {"execution_id": "exec-fb-1", "run_id": "run-fb-1", "status": "queued"},
        )

    def handle_get(url, kwargs):
        return _StubAiohttpResponse(
            200,
            {"status": "succeeded", "result": {"ok": True}},
        )

    agent, _client, _manager, recorded = _build_agent_with_stubbed_control_plane(
        handle_post, handle_get
    )

    set_current_agent(agent)
    try:
        result = await agent.call("healthy.reasoner", value=1)
    finally:
        clear_current_agent()

    assert result == {"ok": True}
    post_sources = [src for method, _url, src in recorded if method == "POST"]
    assert "async_manager" in post_sources
    assert "client_fallback" in post_sources


@pytest.mark.asyncio
async def test_transient_503_still_falls_back():
    def handle_post(url, data, headers):
        if len(recorded) == 1:
            return _StubAiohttpResponse(
                503, {"error": "service_unavailable", "message": "try again"}
            )
        return _StubAiohttpResponse(
            200,
            {"execution_id": "exec-fb-2", "run_id": "run-fb-2", "status": "queued"},
        )

    def handle_get(url, kwargs):
        return _StubAiohttpResponse(
            200,
            {"status": "succeeded", "result": {"recovered": True}},
        )

    agent, _client, _manager, recorded = _build_agent_with_stubbed_control_plane(
        handle_post, handle_get
    )

    set_current_agent(agent)
    try:
        result = await agent.call("healthy.reasoner", value=2)
    finally:
        clear_current_agent()

    assert result == {"recovered": True}
    post_sources = [src for method, _url, src in recorded if method == "POST"]
    assert "async_manager" in post_sources
    assert "client_fallback" in post_sources


# ---------------------------------------------------------------------------
# 3. Per-target refusal does NOT open the circuit breaker for other targets
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_permanent_refusal_does_not_open_circuit_breaker_for_other_targets():
    cfg = AsyncConfig(
        enable_async_execution=True,
        circuit_breaker_failure_threshold=2,
        enable_event_stream=False,
    )
    manager = AsyncExecutionManager(base_url="http://control-plane.test", config=cfg)
    manager._polling_task = object()

    refusals = [
        (503, {"error": "agent_pending_approval"}),
        (503, {"error": "agent_approval_queue_full"}),
        (503, {"error": "agent_suspended"}),
        (403, {"error": "access_denied"}),
        (404, {"error": "not_found"}),
    ]

    class _StubSession:
        def __init__(self):
            self.idx = 0

        async def post(self, url, data=None, headers=None, timeout=None):
            if url.endswith("/pending.skill"):
                code, payload = refusals[self.idx % len(refusals)]
                self.idx += 1
                return _StubAiohttpResponse(code, payload)
            return _StubAiohttpResponse(
                200,
                {"execution_id": "exec-healthy-1", "status": "queued"},
            )

    session = _StubSession()

    class _StubConnManager:
        @asynccontextmanager
        async def get_session(self):
            yield session

    manager.connection_manager = _StubConnManager()

    for _ in range(len(refusals)):
        with pytest.raises(ExecuteError):
            await manager.submit_execution("pending.skill", {"x": 1})

    assert manager._circuit_breaker_failures == 0
    assert manager._circuit_breaker_open is False

    exec_id = await manager.submit_execution("healthy.skill", {"x": 2})
    assert exec_id == "exec-healthy-1"


@pytest.mark.asyncio
async def test_transient_failures_still_open_circuit_breaker():
    cfg = AsyncConfig(
        enable_async_execution=True,
        circuit_breaker_failure_threshold=2,
        enable_event_stream=False,
    )
    manager = AsyncExecutionManager(base_url="http://control-plane.test", config=cfg)
    manager._polling_task = object()

    class _StubSession:
        async def post(self, url, data=None, headers=None, timeout=None):
            return _StubAiohttpResponse(503, {"error": "upstream_unavailable"})

    class _StubConnManager:
        @asynccontextmanager
        async def get_session(self):
            yield _StubSession()

    manager.connection_manager = _StubConnManager()

    for _ in range(2):
        with pytest.raises(ExecuteError):
            await manager.submit_execution("broken.skill", {"x": 1})

    assert manager._circuit_breaker_failures == 2
    assert manager._circuit_breaker_open is True


# ---------------------------------------------------------------------------
# 4. Waiting status_reason preserved, returned on success, named on timeout/fail,
#    and logged once in client._await_execution_{sync,async}
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_manager_waiting_then_succeeded_preserves_and_clears_status_reason():
    cfg = AsyncConfig(
        enable_async_execution=True,
        enable_event_stream=False,
        enable_batch_polling=False,
        batch_poll_interval=0.01,
        initial_poll_interval=0.01,
    )
    manager = AsyncExecutionManager(base_url="http://control-plane.test", config=cfg)

    poll_responses = iter(
        [
            _StubAiohttpResponse(
                200,
                {
                    "status": "waiting",
                    "status_reason": "waiting_for_agent_approval",
                },
            ),
            _StubAiohttpResponse(
                200,
                {
                    "status": "succeeded",
                    "result": {"approved": True},
                },
            ),
        ]
    )

    state = ExecutionState(
        execution_id="exec-wait-1",
        target="pending.skill",
        input_data={"a": 1},
        status=ExecutionStatus.QUEUED,
        timeout=5.0,
    )
    manager._executions[state.execution_id] = state

    await manager._process_poll_response(state, next(poll_responses), 0.01)
    assert state.status == ExecutionStatus.WAITING
    assert state.status_reason == "waiting_for_agent_approval"
    assert state.to_dict()["status_reason"] == "waiting_for_agent_approval"

    await manager._process_poll_response(state, next(poll_responses), 0.01)
    assert state.status == ExecutionStatus.SUCCEEDED
    assert state.status_reason is None

    result = await manager.wait_for_result(state.execution_id, timeout=1.0)
    assert result == {"approved": True}


@pytest.mark.asyncio
async def test_async_manager_timeout_and_failure_include_status_reason():
    cfg = AsyncConfig(
        enable_async_execution=True,
        enable_event_stream=False,
        enable_batch_polling=False,
    )
    manager = AsyncExecutionManager(base_url="http://control-plane.test", config=cfg)

    # Local wait timeout while waiting_for_agent_approval
    waiting_state = ExecutionState(
        execution_id="exec-wait-timeout",
        target="pending.skill",
        input_data={},
        status=ExecutionStatus.WAITING,
        timeout=5.0,
    )
    await manager._update_execution_from_status(
        waiting_state,
        {"status": "waiting", "status_reason": "waiting_for_agent_approval"},
    )
    manager._executions[waiting_state.execution_id] = waiting_state

    with pytest.raises(ExecutionTimeoutError) as exc_info:
        await manager.wait_for_result(waiting_state.execution_id, timeout=0.05)
    assert "waiting_for_agent_approval" in str(exc_info.value)

    # Server-reported timeout with status_reason
    server_timeout_state = ExecutionState(
        execution_id="exec-server-timeout",
        target="pending.skill",
        input_data={},
        status=ExecutionStatus.WAITING,
        timeout=5.0,
    )
    await manager._update_execution_from_status(
        server_timeout_state,
        {"status": "timeout", "status_reason": "agent_approval_timeout"},
    )
    manager._executions[server_timeout_state.execution_id] = server_timeout_state

    with pytest.raises(ExecutionTimeoutError) as exc_info:
        await manager.wait_for_result(server_timeout_state.execution_id, timeout=1.0)
    assert "agent_approval_timeout" in str(exc_info.value)

    # Server-reported failure with status_reason
    failed_state = ExecutionState(
        execution_id="exec-server-fail",
        target="pending.skill",
        input_data={},
        status=ExecutionStatus.WAITING,
        timeout=5.0,
    )
    await manager._update_execution_from_status(
        failed_state,
        {
            "status": "failed",
            "status_reason": "agent_approval_rejected",
            "error": "target agent tag approval was rejected",
        },
    )
    manager._executions[failed_state.execution_id] = failed_state

    with pytest.raises(ExecutionFailedError) as exc_info:
        await manager.wait_for_result(failed_state.execution_id, timeout=1.0)
    assert "agent_approval_rejected" in str(exc_info.value)


@pytest.mark.asyncio
async def test_client_await_execution_async_waiting_logs_once_and_timeout_names_reason(
    monkeypatch,
):
    cfg = AsyncConfig(
        initial_poll_interval=0.01,
        max_poll_interval=0.02,
        max_execution_timeout=5.0,
    )
    client = AgentFieldClient(base_url="http://control-plane.test", async_config=cfg)
    submission = _Submission(
        execution_id="exec-async-wait",
        run_id="run-1",
        target="pending.skill",
        status="waiting",
    )

    responses_seq = iter(
        [
            _StubHttpxResponse(
                200,
                {"status": "waiting", "status_reason": "waiting_for_agent_approval"},
            ),
            _StubHttpxResponse(
                200,
                {"status": "waiting", "status_reason": "waiting_for_agent_approval"},
            ),
            _StubHttpxResponse(200, {"status": "succeeded", "result": {"ok": "async"}}),
        ]
    )

    async def fake_async_request(method, url, **kwargs):
        return next(responses_seq)

    client._async_request = fake_async_request

    info_logs = []
    monkeypatch.setattr(
        client_module.logger, "info", lambda msg, *a, **kw: info_logs.append(str(msg))
    )

    async def fast_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    payload = await client._await_execution_async(submission, {})
    assert payload["status"] == "succeeded"
    assert payload["result"] == {"ok": "async"}

    waiting_logs = [m for m in info_logs if "waiting_for_agent_approval" in m]
    assert len(waiting_logs) == 1, f"Expected 1 waiting log, got {info_logs}"

    # Timeout while waiting names the reason
    client.async_config.max_execution_timeout = -1.0

    async def always_waiting(method, url, **kwargs):
        return _StubHttpxResponse(
            200,
            {"status": "waiting", "status_reason": "waiting_for_agent_approval"},
        )

    client._async_request = always_waiting

    with pytest.raises(ExecutionTimeoutError) as exc_info:
        await client._await_execution_async(submission, {})
    assert "waiting_for_agent_approval" in str(exc_info.value)


@responses_lib.activate
def test_client_await_execution_sync_waiting_logs_once_and_timeout_names_reason(
    monkeypatch,
):
    cfg = AsyncConfig(
        initial_poll_interval=0.01,
        max_poll_interval=0.02,
        max_execution_timeout=5.0,
    )
    client = AgentFieldClient(base_url="http://control-plane.test", async_config=cfg)
    submission = _Submission(
        execution_id="exec-sync-wait",
        run_id="run-1",
        target="pending.skill",
        status="waiting",
    )

    url = f"{client.api_base}/executions/{submission.execution_id}"
    responses_lib.add(
        responses_lib.GET,
        url,
        json={"status": "waiting", "status_reason": "waiting_for_agent_approval"},
        status=200,
    )
    responses_lib.add(
        responses_lib.GET,
        url,
        json={"status": "waiting", "status_reason": "waiting_for_agent_approval"},
        status=200,
    )
    responses_lib.add(
        responses_lib.GET,
        url,
        json={"status": "succeeded", "result": {"ok": "sync"}},
        status=200,
    )

    info_logs = []
    monkeypatch.setattr(
        client_module.logger, "info", lambda msg, *a, **kw: info_logs.append(str(msg))
    )
    monkeypatch.setattr(client_module.time, "sleep", lambda _delay: None)

    payload = client._await_execution_sync(submission, {})
    assert payload["status"] == "succeeded"
    assert payload["result"] == {"ok": "sync"}

    waiting_logs = [m for m in info_logs if "waiting_for_agent_approval" in m]
    assert len(waiting_logs) == 1, f"Expected 1 waiting log, got {info_logs}"

    # Timeout while waiting names the reason
    client.async_config.max_execution_timeout = -1.0
    responses_lib.add(
        responses_lib.GET,
        url,
        json={"status": "waiting", "status_reason": "waiting_for_agent_approval"},
        status=200,
    )

    with pytest.raises(ExecutionTimeoutError) as exc_info:
        client._await_execution_sync(submission, {})
    assert "waiting_for_agent_approval" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 5. Agent-side approval wait: 1s, 2s, 5s backoff and offline refusal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wait_for_approval_backoff_schedule_and_approval(monkeypatch):
    agent = StubAgent(node_id="pending-node", base_url="http://agent:8000")
    statuses = iter(
        ["pending_approval", "pending_approval", "pending_approval", "starting"]
    )

    async def fake_async_request(method, url, **kwargs):
        assert method == "GET"
        assert url.endswith("/nodes/pending-node")
        return _StubHttpxResponse(200, {"lifecycle_status": next(statuses)})

    agent.client = SimpleNamespace(
        api_base="http://control-plane.test/api/v1",
        _async_request=fake_async_request,
        _get_auth_headers=lambda: {},
    )

    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    handler = AgentFieldHandler(agent)
    await handler._wait_for_approval(timeout=300)

    assert delays == [1, 2, 5, 5]


@pytest.mark.asyncio
async def test_wait_for_approval_offline_status_raises_and_does_not_log_granted(
    monkeypatch,
):
    agent = StubAgent(
        node_id="rejected-node", base_url="http://agent:8000", dev_mode=False
    )
    statuses = iter(["pending_approval", "offline"])

    async def fake_async_request(method, url, **kwargs):
        return _StubHttpxResponse(200, {"lifecycle_status": next(statuses)})

    client = DummyAgentFieldClient()
    client.api_base = "http://control-plane.test/api/v1"
    client._async_request = fake_async_request
    client._get_auth_headers = lambda: {}
    client.register_agent = AsyncMock(
        return_value=(
            True,
            {"status": "pending_approval", "pending_tags": ["payments"]},
        )
    )
    agent.client = client

    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(
        "agentfield.agent._build_callback_candidates",
        lambda value, port, include_defaults=True: [],
    )
    monkeypatch.setattr("agentfield.agent._is_running_in_container", lambda: False)

    success_logs = []
    monkeypatch.setattr(
        handler_module, "log_success", lambda msg: success_logs.append(str(msg))
    )

    handler = AgentFieldHandler(agent)
    with pytest.raises(RegistrationError) as exc_info:
        await handler.register_with_agentfield_server(port=8000)

    assert (
        "rejected" in str(exc_info.value).lower()
        or "offline" in str(exc_info.value).lower()
    )
    assert delays == [1, 2]
    assert not any("approval granted" in m.lower() for m in success_logs)
    assert agent.agentfield_connected is False


def test_is_permanent_refusal_helper_variants():
    assert is_permanent_refusal(ExecuteError(400, "bad request"))
    assert is_permanent_refusal(ExecuteError(401, "unauthorized"))
    assert is_permanent_refusal(ExecuteError(403, "forbidden"))
    assert is_permanent_refusal(ExecuteError(404, "not found"))
    assert is_permanent_refusal(ExecuteError(409, "conflict"))
    assert is_permanent_refusal(ExecuteError(422, "unprocessable"))
    assert is_permanent_refusal(
        ExecuteError(503, "pending", {"error": "agent_pending_approval"})
    )
    assert is_permanent_refusal(
        ExecuteError(503, "full", {"error": "agent_approval_queue_full"})
    )
    assert is_permanent_refusal(
        ExecuteError(503, "suspended", {"error": "agent_suspended"})
    )

    class _StatusOnlyError(Exception):
        def __init__(self, status):
            self.status = status

    class _ResponseError(Exception):
        def __init__(self, status_code):
            self.response = SimpleNamespace(status_code=status_code)

    assert is_permanent_refusal(_StatusOnlyError(403))
    assert is_permanent_refusal(_ResponseError(404))
    assert not is_permanent_refusal(_ResponseError(502))
    assert not is_permanent_refusal(ExecuteError(503, "down", {"error": "other"}))
    assert not is_permanent_refusal(ExecuteError(503, "down", None))
    assert not is_permanent_refusal(ExecuteError(429, "rate limited"))
    assert not is_permanent_refusal(ConnectionError("reset"))


@pytest.mark.asyncio
async def test_async_manager_submit_and_sse_preserve_status_reason():
    cfg = AsyncConfig(enable_async_execution=True, enable_event_stream=False)
    manager = AsyncExecutionManager(base_url="http://control-plane.test", config=cfg)
    manager._polling_task = object()

    class _StubSession:
        async def post(self, url, data=None, headers=None, timeout=None):
            return _StubAiohttpResponse(
                200,
                {
                    "execution_id": "exec-initial-wait",
                    "status": "waiting",
                    "status_reason": "waiting_for_agent_approval",
                },
            )

    class _StubConnManager:
        @asynccontextmanager
        async def get_session(self):
            yield _StubSession()

    manager.connection_manager = _StubConnManager()

    exec_id = await manager.submit_execution("pending.skill", {"x": 1})
    assert exec_id == "exec-initial-wait"
    state = manager._executions[exec_id]
    assert state.status == ExecutionStatus.WAITING
    assert state.status_reason == "waiting_for_agent_approval"

    await manager._handle_event_stream_payload(
        {
            "execution_id": exec_id,
            "status": "waiting",
            "status_reason": "waiting_for_approval",
        }
    )
    assert state.status_reason == "waiting_for_approval"


@pytest.mark.asyncio
async def test_execute_async_sync_fallback_reraises_permanent_refusal():
    cfg = AsyncConfig(
        enable_async_execution=True,
        fallback_to_sync=True,
        enable_event_stream=False,
    )
    client = AgentFieldClient(base_url="http://control-plane.test", async_config=cfg)
    client._get_async_execution_manager = AsyncMock(
        side_effect=ConnectionError("async manager down")
    )
    client.execute = AsyncMock(
        side_effect=ExecuteError(
            503,
            "503, agent_pending_approval",
            {"error": "agent_pending_approval"},
        )
    )

    with pytest.raises(ExecuteError) as exc_info:
        await client.execute_async("pending.skill", {"x": 1})

    assert exc_info.value.status_code == 503
    assert exc_info.value.error_details == {"error": "agent_pending_approval"}


@pytest.mark.asyncio
async def test_wait_for_approval_recovers_from_poll_error_and_times_out(monkeypatch):
    agent = StubAgent(node_id="flaky-node", base_url="http://agent:8000")
    attempts = 0

    async def flaky_request(method, url, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("transient blip")
        return _StubHttpxResponse(200, {"lifecycle_status": "pending_approval"})

    agent.client = SimpleNamespace(
        api_base="http://control-plane.test/api/v1",
        _async_request=flaky_request,
        _get_auth_headers=lambda: {},
    )

    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    handler = AgentFieldHandler(agent)
    with pytest.raises(TimeoutError, match="tag approval timed out"):
        await handler._wait_for_approval(timeout=8)

    assert delays == [1, 2, 5]


@pytest.mark.asyncio
async def test_wait_for_approval_sends_starting_heartbeats_with_instance_header(
    monkeypatch,
):
    agent = StubAgent(node_id="pending-pooled", base_url="http://agent:8000")
    agent.agent_instance_id = "py-boot-123"
    agent.version = "1.2.3"

    # 8 pending polls (elapsed: 1, 3, 8, 13, 18, 23, 28, 33) then approved ("starting")
    statuses = iter(["pending_approval"] * 8 + ["starting"])
    heartbeats = []

    client = AgentFieldClient(base_url="http://control-plane.test")

    async def fake_async_request(method, url, **kwargs):
        if method == "GET" and url.endswith("/nodes/pending-pooled"):
            return _StubHttpxResponse(200, {"lifecycle_status": next(statuses)})
        if method == "POST" and url.endswith("/nodes/pending-pooled/heartbeat"):
            heartbeats.append(
                {
                    "json": kwargs.get("json"),
                    "headers": kwargs.get("headers"),
                }
            )
            return _StubHttpxResponse(200, {"success": True})
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(client, "_async_request", fake_async_request)
    agent.client = client

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    handler = AgentFieldHandler(agent)
    await handler._wait_for_approval(timeout=300)

    assert len(heartbeats) >= 2, (
        f"expected starting heartbeats during approval wait, got {heartbeats}"
    )
    for hb in heartbeats:
        assert hb["json"]["status"] == "starting"
        assert hb["json"]["instance_id"] == "py-boot-123"
        assert hb["headers"]["X-Agent-Instance-ID"] == "py-boot-123"


@pytest.mark.asyncio
async def test_connection_manager_rejection_raises_and_does_not_enter_degraded_mode(
    monkeypatch,
):
    import agentfield.connection_manager as cm_module
    from agentfield.connection_manager import ConnectionManager, ConnectionState

    agent = StubAgent(
        node_id="rejected-cm-node", base_url="http://agent:8000", dev_mode=True
    )
    agent.agent_instance_id = "py-boot-rej"
    agent.agent_tags = ["payments"]
    agent.did_manager = None
    agent.did_enabled = False
    agent._build_callback_discovery_payload = lambda: None
    agent._build_vc_metadata = lambda: None
    agent._build_agent_metadata = lambda: {}
    agent._apply_discovery_response = lambda _p: None

    statuses = iter(["pending_approval", "offline"])
    client = AgentFieldClient(base_url="http://control-plane.test")

    async def fake_async_request(method, url, **kwargs):
        if method == "POST" and url.endswith("/nodes/register"):
            return _StubHttpxResponse(
                201,
                {"status": "pending_approval", "pending_tags": ["payments"]},
            )
        if method == "GET" and url.endswith("/nodes/rejected-cm-node"):
            return _StubHttpxResponse(200, {"lifecycle_status": next(statuses)})
        if method == "POST" and url.endswith("/nodes/rejected-cm-node/heartbeat"):
            return _StubHttpxResponse(200, {"success": True})
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(client, "_async_request", fake_async_request)
    agent.client = client
    agent.agentfield_handler = AgentFieldHandler(agent)

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    warn_logs = []
    monkeypatch.setattr(cm_module, "log_warn", lambda msg: warn_logs.append(str(msg)))

    disconnected_called = False

    def on_disconnected():
        nonlocal disconnected_called
        disconnected_called = True

    manager = ConnectionManager(agent)
    manager.on_disconnected = on_disconnected

    try:
        with pytest.raises(RegistrationError, match="rejected"):
            await manager.start()
    finally:
        await manager.stop()

    assert not manager.is_degraded()
    assert manager.state != ConnectionState.DEGRADED
    assert manager._reconnection_task is None
    assert not disconnected_called
    assert not any("degraded mode" in m.lower() for m in warn_logs)
    assert agent.agentfield_handler.registration_stopped is True


def test_agent_server_serve_surfaces_registration_error_on_rejection(monkeypatch):
    import uvicorn

    from agentfield.agent_server import AgentServer
    from agentfield.connection_manager import ConnectionManager

    agent = Agent(
        node_id="rejected-serve-node",
        agentfield_server="http://control-plane.test",
        dev_mode=True,
        auto_register=False,
    )

    async def rejected_start(self):
        raise RegistrationError(
            "Agent 'rejected-serve-node' tag approval was rejected "
            "(node lifecycle_status is 'offline')"
        )

    monkeypatch.setattr(ConnectionManager, "start", rejected_start)

    class FakeUvicornExitServer:
        """Simulates real uvicorn exiting via SystemExit(3) on lifespan startup failure."""

        def __init__(self, config):
            self.config = config
            self.should_exit = False

        def run(self):
            async def run_lifespan():
                try:
                    async with self.config.app.router.lifespan_context(
                        self.config.app
                    ):
                        pass
                except Exception:
                    self.should_exit = True
                    raise SystemExit(3)

            asyncio.run(run_lifespan())

    class FakeUvicornReturnServer:
        """Simulates uvicorn returning normally after catching lifespan startup failure."""

        def __init__(self, config):
            self.config = config
            self.should_exit = False

        def run(self):
            async def run_lifespan():
                try:
                    async with self.config.app.router.lifespan_context(
                        self.config.app
                    ):
                        pass
                except Exception:
                    self.should_exit = True

            asyncio.run(run_lifespan())

    for fake_cls in (FakeUvicornExitServer, FakeUvicornReturnServer):
        monkeypatch.setattr(uvicorn, "Server", fake_cls)
        server = AgentServer(agent)
        with pytest.raises(RegistrationError, match="tag approval was rejected"):
            server.serve(port=18999, host="127.0.0.1")


@pytest.mark.asyncio
async def test_wait_for_approval_stops_on_terminal_heartbeat_conflict_and_reconnect_rejection(
    monkeypatch,
):
    from agentfield.connection_manager import (
        ConnectionConfig,
        ConnectionManager,
        ConnectionState,
    )

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # 1. Heartbeat exception is swallowed; terminal 409 conflict stops approval wait.
    agent = StubAgent(node_id="conflict-node", base_url="http://agent:8000")
    agent.agent_instance_id = "py-boot-conflict"
    client = AgentFieldClient(base_url="http://control-plane.test")

    hb_attempts = 0
    orig_send_hb = client.send_enhanced_heartbeat

    async def flaky_send_hb(node_id, hb_data, *, on_conflict=None):
        nonlocal hb_attempts
        hb_attempts += 1
        if hb_attempts == 1:
            raise RuntimeError("transient hb error")
        return await orig_send_hb(node_id, hb_data, on_conflict=on_conflict)

    async def fake_async_request(method, url, **kwargs):
        if method == "GET" and url.endswith("/nodes/conflict-node"):
            return _StubHttpxResponse(200, {"lifecycle_status": "pending_approval"})
        if method == "POST" and url.endswith("/nodes/conflict-node/heartbeat"):
            return _StubHttpxResponse(409, {"error": "node instance lost"})
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(client, "_async_request", fake_async_request)
    monkeypatch.setattr(client, "send_enhanced_heartbeat", flaky_send_hb)
    agent.client = client
    handler = AgentFieldHandler(agent)

    with pytest.raises(RegistrationError, match="instance registration stopped"):
        await handler._wait_for_approval(timeout=60, heartbeat_interval=5.0)
    assert handler.registration_stopped is True

    # 2. _reregister_instance stops cleanly when re-registration is rejected.
    agent_rr = StubAgent(node_id="rereg-rej", base_url="http://agent:8000")
    agent_rr._apply_discovery_response = lambda _p: None
    handler_rr = AgentFieldHandler(agent_rr)
    monkeypatch.setattr(
        handler_module,
        "register_current_agent",
        AsyncMock(return_value=(True, {"status": "pending_approval"})),
    )
    monkeypatch.setattr(
        handler_rr,
        "_wait_for_approval",
        AsyncMock(side_effect=RegistrationError("tag approval was rejected")),
    )
    recovered = await handler_rr._reregister_instance("node instance is not registered")
    assert recovered is False
    assert handler_rr.registration_stopped is True

    # 3. _reconnection_loop stops cleanly without retrying on RegistrationError.
    agent2 = StubAgent(node_id="reconnect-rej", base_url="http://agent:8000")
    agent2.agentfield_handler = AgentFieldHandler(agent2)
    manager = ConnectionManager(
        agent2, ConnectionConfig(retry_interval=0.01, health_check_interval=1.0)
    )
    attempts = 0

    async def failing_connect():
        nonlocal attempts
        attempts += 1
        raise RegistrationError("tag approval was rejected")

    monkeypatch.setattr(manager, "_attempt_connection", failing_connect)
    await manager._reconnection_loop()
    assert attempts == 1
    assert manager.state == ConnectionState.DISCONNECTED
    assert agent2.agentfield_handler.registration_stopped is True


# 6. Rejected agent: the reason in the message, and one line with no tracebacks
# ---------------------------------------------------------------------------


def _approval_wait_agent(monkeypatch, *, node_payload, node_id="rejected-node"):
    """A handler whose approval poll returns ``node_payload`` (then ``offline``)."""
    agent = StubAgent(node_id=node_id, base_url="http://agent:8000", dev_mode=False)
    polls = {"n": 0}

    async def fake_async_request(method, url, **kwargs):
        assert method == "GET" and url.endswith(f"/nodes/{node_id}")
        polls["n"] += 1
        if polls["n"] == 1:
            return _StubHttpxResponse(200, {"lifecycle_status": "pending_approval"})
        return _StubHttpxResponse(200, node_payload)

    agent.client = SimpleNamespace(
        api_base="http://control-plane.test/api/v1",
        _async_request=fake_async_request,
        _get_auth_headers=lambda: {},
    )

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return AgentFieldHandler(agent)


async def test_wait_for_approval_rejection_message_names_reason_and_tags(monkeypatch):
    handler = _approval_wait_agent(
        monkeypatch,
        node_payload={
            "lifecycle_status": "offline",
            "tag_rejection_reason": "Tag 'root' is not allowed on this cluster",
            "rejected_tags": ["root", "payments"],
        },
    )

    with pytest.raises(RegistrationError) as exc_info:
        await handler._wait_for_approval(timeout=60)

    msg = str(exc_info.value)
    assert msg == (
        "Agent 'rejected-node' was rejected by the control plane: "
        "Tag 'root' is not allowed on this cluster (rejected tags: root, payments)"
    )
    assert "tag approval was rejected" not in msg
    assert "lifecycle_status" not in msg


async def test_wait_for_approval_rejection_message_without_reason(monkeypatch):
    handler = _approval_wait_agent(
        monkeypatch, node_payload={"lifecycle_status": "offline"}
    )

    error_logs = []
    monkeypatch.setattr(
        handler_module, "log_error", lambda m: error_logs.append(str(m))
    )

    with pytest.raises(RegistrationError) as exc_info:
        await handler._wait_for_approval(timeout=60)

    assert str(exc_info.value) == (
        "Agent 'rejected-node' was rejected by the control plane: (no reason given)"
    )
    assert error_logs == [str(exc_info.value)]
    assert handler.registration_stopped is True


async def test_wait_for_approval_rejection_message_names_tags_without_reason(monkeypatch):
    # The admin gave no reason, but the control plane still lists the tags.
    handler = _approval_wait_agent(
        monkeypatch,
        node_payload={"lifecycle_status": "offline", "rejected_tags": ["root"]},
    )

    with pytest.raises(RegistrationError) as exc_info:
        await handler._wait_for_approval(timeout=60)

    assert str(exc_info.value) == (
        "Agent 'rejected-node' was rejected by the control plane: "
        "(no reason given) (rejected tags: root)"
    )


def test_tag_rejection_from_node_tolerates_missing_and_non_string_reason():
    assert handler_module.tag_rejection_from_node({}) == handler_module.TagRejection(
        reason=None, tags=[]
    )
    assert handler_module.tag_rejection_from_node(None).reason is None
    assert (
        handler_module.tag_rejection_from_node(
            {"tag_rejection_reason": 7, "rejected_tags": ["a"]}
        ).tags
        == ["a"]
    )
    assert (
        handler_module.tag_rejection_from_node({"tag_rejection_reason": "  "}).reason
        is None
    )


class _FakeUvicornServerLoggingLifespanError:
    """Drives the real lifespan the way uvicorn does and, when it raises, logs
    the failure through the ``uvicorn.error`` logger exactly as uvicorn +
    starlette do on a startup error, then exits like ``uvicorn.Server.run``:

    * starlette's ``Router.lifespan`` sends the pre-formatted traceback as the
      ``lifespan.startup.failed`` message, which ``LifespanOn.receive`` logs
      as a plain string;
    * ``LifespanOn.main`` logs ``"Exception in 'lifespan' protocol"`` with
      ``exc_info`` for the re-raised exception.
    """

    def __init__(self, config):
        self.config = config
        self.should_exit = False

    def run(self):
        import traceback

        async def run_lifespan():
            try:
                async with self.config.app.router.lifespan_context(self.config.app):
                    pass
            except BaseException as exc:
                self.should_exit = True
                logging.getLogger("uvicorn.error").error(traceback.format_exc())
                logging.getLogger("uvicorn.error").error(
                    "Exception in 'lifespan' protocol\n", exc_info=exc
                )
                logging.getLogger("uvicorn.error").error(
                    "Application startup failed. Exiting."
                )
                raise SystemExit(3)

        asyncio.run(run_lifespan())


def _script_rejection_setup(monkeypatch):
    """Wire a real ``Agent`` so its lifespan hits a real tag rejection.

    Returns ``(agent, uvicorn_error_records, agentfield_messages, handlers)``.
    """
    import logging

    import uvicorn

    from agentfield.logger import get_logger

    # A script's first log call installs the SDK console handler on the
    # "agentfield" logger; make sure the test process has the same setup.
    get_logger()

    agent = Agent(
        node_id="rejected-script-node",
        agentfield_server="http://control-plane.test",
        dev_mode=False,
        auto_register=False,
    )

    async def fake_async_request(self, method, url, **kwargs):
        if method == "POST" and url.endswith("/nodes/register"):
            return _StubHttpxResponse(
                201, {"status": "pending_approval", "pending_tags": ["root"]}
            )
        if method == "GET" and url.endswith("/nodes/rejected-script-node"):
            return _StubHttpxResponse(
                200,
                {
                    "lifecycle_status": "offline",
                    "tag_rejection_reason": "Tag 'root' is not allowed on this cluster",
                    "rejected_tags": ["root"],
                },
            )
        return _StubHttpxResponse(200, {"success": True})

    monkeypatch.setattr(AgentFieldClient, "_async_request", fake_async_request)
    monkeypatch.setattr(
        "agentfield.agent._build_callback_candidates",
        lambda value, port, include_defaults=True: [],
    )
    monkeypatch.setattr("agentfield.agent._is_running_in_container", lambda: False)

    monkeypatch.setattr(uvicorn, "Server", _FakeUvicornServerLoggingLifespanError)

    uvicorn_records, agentfield_messages = [], []

    class _Capture(logging.Handler):
        def __init__(self, sink, get_message):
            super().__init__()
            self._sink, self._get_message = sink, get_message

        def emit(self, record):
            self._sink.append(self._get_message(record))

    uvicorn_error = logging.getLogger("uvicorn.error")
    uvicorn_error.setLevel(logging.ERROR)
    uvicorn_handler = _Capture(uvicorn_records, lambda r: r)
    af_handler = _Capture(agentfield_messages, lambda r: r.getMessage())
    uvicorn_error.addHandler(uvicorn_handler)
    logging.getLogger("agentfield").addHandler(af_handler)
    handlers = (uvicorn_error, uvicorn_handler, af_handler)
    return agent, uvicorn_records, agentfield_messages, handlers


def _release_capture(handlers):
    import logging

    uvicorn_error, uvicorn_handler, af_handler = handlers
    uvicorn_error.removeHandler(uvicorn_handler)
    logging.getLogger("agentfield").removeHandler(af_handler)


EXPECTED_REJECTION_LINE = (
    "❌ Agent 'rejected-script-node' was rejected by the control plane: "
    "Tag 'root' is not allowed on this cluster (rejected tags: root)"
)


def _assert_one_clear_line(uvicorn_records, agentfield_messages, out, err):
    # The one clear line, logged exactly once by the SDK and printed to stdout.
    assert agentfield_messages.count(EXPECTED_REJECTION_LINE) == 1
    assert [m for m in agentfield_messages if "was rejected" in m] == [
        EXPECTED_REJECTION_LINE
    ]
    assert out.count("was rejected by the control plane") == 1
    # uvicorn's lifespan logging must not carry the traceback...
    assert not [r for r in uvicorn_records if r.exc_info]
    assert not [r for r in uvicorn_records if "lifespan" in r.getMessage()]
    # ...and neither the stdout nor the stderr the script's user sees.
    assert "Traceback" not in out
    assert "Traceback" not in err
    assert "RegistrationError" not in out
    assert "RegistrationError" not in err


def test_agent_serve_exits_1_with_one_line_on_rejection(monkeypatch, capfd):
    agent, uvicorn_records, agentfield_messages, handlers = _script_rejection_setup(
        monkeypatch
    )
    try:
        with pytest.raises(SystemExit) as exc_info:
            agent.serve(port=18998, host="127.0.0.1")
    finally:
        _release_capture(handlers)

    assert exc_info.value.code == 1
    # Raised `from None`: nothing for the interpreter to print with the exit.
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    assert log_writer.flush(5.0) is True
    out, err = capfd.readouterr()
    _assert_one_clear_line(uvicorn_records, agentfield_messages, out, err)


def test_agent_run_exits_1_with_one_line_on_rejection(monkeypatch, capfd):
    agent, uvicorn_records, agentfield_messages, handlers = _script_rejection_setup(
        monkeypatch
    )
    monkeypatch.setattr("sys.argv", ["agent.py"])
    try:
        with pytest.raises(SystemExit) as exc_info:
            agent.run(port=18998, host="127.0.0.1")
    finally:
        _release_capture(handlers)

    assert exc_info.value.code == 1
    assert log_writer.flush(5.0) is True
    out, err = capfd.readouterr()
    _assert_one_clear_line(uvicorn_records, agentfield_messages, out, err)


def test_uvicorn_lifespan_traceback_filter_drops_only_registration_error():
    import traceback

    from agentfield.agent_server import _SilenceRegistrationTraceback

    filt = _SilenceRegistrationTraceback()

    def kept(msg, exc_info=None, level=logging.ERROR):
        record = logging.LogRecord("uvicorn.error", level, "x", 1, msg, None, exc_info)
        return filt.filter(record)

    try:
        raise RegistrationError("Agent 'a' was rejected by the control plane: x")
    except RegistrationError:
        rejection_traceback = traceback.format_exc()
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        other_traceback = traceback.format_exc()

    # Both forms uvicorn emits for a lifespan RegistrationError are dropped...
    assert kept(rejection_traceback) is False
    assert kept(
        "Exception in 'lifespan' protocol\n",
        (RegistrationError, RegistrationError("x"), None),
    ) is False
    # ...and everything else is kept.
    assert kept(other_traceback) is True
    assert kept(
        "Exception in 'lifespan' protocol\n", (RuntimeError, RuntimeError("x"), None)
    ) is True
    assert kept("Application startup failed. Exiting.") is True
    assert kept("Waiting for application startup.", level=logging.INFO) is True
    # A RegistrationError merely chained under another exception is not the
    # terminal exception, so that traceback is kept.
    assert (
        kept(
            "Traceback (most recent call last):\n"
            "agentfield.exceptions.RegistrationError: inner\n\n"
            "During handling of the above exception, another exception occurred:\n\n"
            "RuntimeError: outer"
        )
        is True
    )
