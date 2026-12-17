"""Tests for held calls, permanent refusals, waiting status_reason, and tag approval polling."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import responses as responses_lib

import agentfield.agent_field_handler as handler_module
import agentfield.client as client_module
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
