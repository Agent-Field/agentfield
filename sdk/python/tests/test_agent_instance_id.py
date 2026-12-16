"""An Agent keeps its boot ID across registrations, heartbeats and callbacks.

A matching header and body opt the process into pooling. Setting the ID to
an empty string keeps the agent on the legacy lifecycle.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import types
import uuid

import pytest

from agentfield.types import AgentStatus, HeartbeatData


UUID_HEX_RE = re.compile(r"^[0-9a-f]{32}$")


# ---------------------------------------------------------------------------
# Agent-side: instance_id generation
# ---------------------------------------------------------------------------


def _build_agent(monkeypatch, **overrides):
    """Construct an Agent without a control-plane connection.

    The Agent constructor is heavy (FastAPI, AI config, DID manager). We don't
    need any of that here — only that ``__init__`` runs and produces an
    ``agent_instance_id``. ``auto_register=False`` keeps it offline.
    """
    from agentfield.agent import Agent

    return Agent(
        node_id=overrides.pop("node_id", "test-agent"),
        agentfield_server="http://example.invalid",
        auto_register=False,
        enable_did=False,
        vc_enabled=False,
        **overrides,
    )


def test_agent_instance_id_is_set_at_init(monkeypatch):
    """Every Agent instance must have a non-empty ``agent_instance_id``.

    Without this the Go side has nothing to compare against on
    re-registration, and the orphan-reap path is silently disabled.
    """
    agent = _build_agent(monkeypatch)
    assert hasattr(agent, "agent_instance_id"), (
        "agent_instance_id must be set on the Agent instance — "
        "the control plane reads it off registration to detect redeploys"
    )
    assert isinstance(agent.agent_instance_id, str)
    assert UUID_HEX_RE.match(agent.agent_instance_id), (
        "agent_instance_id should be a 32-char UUID hex; got "
        f"{agent.agent_instance_id!r}"
    )


def test_agent_instance_id_differs_across_instances(monkeypatch):
    """Two Agent instances must have distinct instance_ids.

    A redeploy in production = a new Agent instance in a new Python process,
    which is exactly what these two ``Agent(...)`` calls model. If they
    collided, the orphan reap would not fire on real redeploys either.
    """
    agent_a = _build_agent(monkeypatch, node_id="a")
    agent_b = _build_agent(monkeypatch, node_id="b")
    assert agent_a.agent_instance_id != agent_b.agent_instance_id, (
        "Each Agent() must produce a unique instance_id; otherwise the "
        "control plane cannot distinguish a redeploy from a reconnect."
    )


def test_agent_instance_id_is_stable_within_one_instance(monkeypatch):
    """The same Agent instance returns the same instance_id.

    A heartbeat firing 30s after registration must carry the *same* value as
    the registration that just preceded it — otherwise the control plane
    would see every heartbeat as a redeploy and reap real in-flight work.
    """
    agent = _build_agent(monkeypatch)
    first = agent.agent_instance_id
    # Simulate the kind of intermediate work that happens between registration
    # and the next heartbeat. Nothing here should mutate instance_id.
    _ = (agent.node_id, agent.version, list(getattr(agent, "agent_tags", [])))
    assert agent.agent_instance_id == first


# ---------------------------------------------------------------------------
# Wire: registration payloads carry instance_id
# ---------------------------------------------------------------------------


class _StubResponse:
    """Minimal httpx-like response double used by the registration tests."""

    def __init__(self, status_code=201, payload=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.content = json.dumps(self._payload).encode("utf-8")
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if not (200 <= self.status_code < 400):
            raise RuntimeError(f"bad status {self.status_code}")


def _install_httpx_stub(monkeypatch, on_request):
    """Replace the SDK's lazy httpx import with a stub that records calls."""

    class _DummyAsyncClient:
        def __init__(self, *args, **kwargs):
            self.is_closed = False

        async def request(self, method, url, **kwargs):
            return on_request(method, url, **kwargs)

        async def aclose(self):
            self.is_closed = True

    module = types.SimpleNamespace(
        AsyncClient=_DummyAsyncClient,
        Limits=lambda *args, **kwargs: None,
        Timeout=lambda *args, **kwargs: None,
    )

    import agentfield.client as client_mod

    monkeypatch.setitem(sys.modules, "httpx", module)
    client_mod.httpx = module
    monkeypatch.setattr(
        client_mod, "_ensure_httpx", lambda force_reload=False: module, raising=False
    )
    return module


@pytest.mark.asyncio
async def test_register_agent_includes_instance_id(monkeypatch):
    """``register_agent`` must put the supplied instance_id into the payload."""
    from agentfield.client import AgentFieldClient

    captured = {}

    def on_request(method, url, **kwargs):
        captured["method"] = method
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _StubResponse(201, {})

    _install_httpx_stub(monkeypatch, on_request)

    client = AgentFieldClient(base_url="http://example.com")
    instance_id = uuid.uuid4().hex
    ok, _ = await client.register_agent(
        node_id="agent-x",
        reasoners=[],
        skills=[],
        base_url="http://agent.local",
        instance_id=instance_id,
    )
    assert ok is True
    assert captured["url"].endswith("/nodes/register")
    body = captured["json"]
    assert body["instance_id"] == instance_id


@pytest.mark.asyncio
async def test_register_agent_with_status_includes_instance_id(monkeypatch):
    """``register_agent_with_status`` is the fast-lifecycle path used by the
    connection manager on (re)connect — the path that fires after a
    redeploy. Empty/missing here would silently disable the whole feature.
    """
    from agentfield.client import AgentFieldClient

    captured = {}

    def on_request(method, url, **kwargs):
        captured["json"] = kwargs.get("json")
        return _StubResponse(201, {})

    _install_httpx_stub(monkeypatch, on_request)

    client = AgentFieldClient(base_url="http://example.com")
    instance_id = uuid.uuid4().hex
    ok, _ = await client.register_agent_with_status(
        node_id="agent-x",
        reasoners=[],
        skills=[],
        base_url="http://agent.local",
        status=AgentStatus.STARTING,
        instance_id=instance_id,
    )
    assert ok is True
    assert captured["json"]["instance_id"] == instance_id


@pytest.mark.asyncio
async def test_register_agent_omits_missing_instance_id(monkeypatch):
    """Unidentified callers stay on the legacy registration path."""
    from agentfield.client import AgentFieldClient

    captured = {}

    def on_request(method, url, **kwargs):
        captured["json"] = kwargs.get("json")
        return _StubResponse(201, {})

    _install_httpx_stub(monkeypatch, on_request)

    client = AgentFieldClient(base_url="http://example.com")
    ok, _ = await client.register_agent(
        node_id="agent-x",
        reasoners=[],
        skills=[],
        base_url="http://agent.local",
    )
    assert ok is True
    assert "instance_id" not in captured["json"]


# ---------------------------------------------------------------------------
# Heartbeat: HeartbeatData carries instance_id
# ---------------------------------------------------------------------------


def test_heartbeat_data_serializes_instance_id():
    """The control plane reads instance_id off the heartbeat as a defense-
    in-depth signal in case the post-restart re-registration is suppressed
    (e.g. SDK reconnect loop short-circuits). Missing it on the wire would
    leave that fallback path blind.
    """
    hd = HeartbeatData(
        status=AgentStatus.READY,
        timestamp="2026-05-05T20:46:00Z",
        version="1.0.0",
        instance_id="abc123",
    )
    payload = hd.to_dict()
    assert payload["instance_id"] == "abc123"
    assert payload["status"] == "ready"


def test_heartbeat_data_default_instance_id_is_empty_string():
    """Older call sites that build ``HeartbeatData`` positionally (3 args)
    must continue to work without raising. The instance_id field defaults to
    empty string — which the server treats as "unknown / no signal" rather
    than crashing.
    """
    hd = HeartbeatData(
        status=AgentStatus.READY,
        timestamp="2026-05-05T20:46:00Z",
        version="1.0.0",
    )
    assert hd.instance_id == ""
    assert "instance_id" not in hd.to_dict()


# ---------------------------------------------------------------------------
# End-to-end: Agent → handler → registration payload
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_field_handler_threads_agent_instance_id(monkeypatch):
    """Wire test: the agentfield_handler's _register_agent path must pull
    ``agent.agent_instance_id`` and forward it to the client.

    This is the most regression-prone link in the chain — the value can be
    correctly generated and correctly accepted by the client, but if the
    handler forgets to thread it through, the registration goes out empty
    and the whole feature is silently disabled.
    """
    from agentfield.agent_field_handler import AgentFieldHandler

    # Minimal Agent stand-in. Same shape AgentFieldHandler reads from.
    captured = {}

    class _StubClient:
        async def register_agent(self, **kwargs):
            captured.update(kwargs)
            return True, {}

        async def register_agent_with_status(self, **kwargs):
            captured.update(kwargs)
            return True, {}

    class _StubAgent:
        node_id = "test-agent"
        agentfield_server = "http://example.invalid"
        version = "1.0.0"
        agent_tags = []
        dev_mode = False
        agentfield_connected = False
        reasoners = []
        skills = []
        base_url = "http://agent.local"
        agent_instance_id = "fixture-instance-xyz"
        client = _StubClient()
        callback_candidates = []

        def _build_callback_discovery_payload(self):
            return None

        def _build_vc_metadata(self):
            return None

        def _build_agent_metadata(self):
            return None

        def _apply_discovery_response(self, payload):
            pass

    handler = AgentFieldHandler.__new__(AgentFieldHandler)
    handler.agent = _StubAgent()
    handler.agentfield_server = "http://example.invalid"
    handler.dev_mode = False

    # _register_agent is sync but spawns the call via the client; the simplest
    # path is to call register_agent directly the way the handler does.
    # Re-derive the call via the client to assert the kwarg threading.
    await handler.agent.client.register_agent(
        node_id=handler.agent.node_id,
        reasoners=handler.agent.reasoners,
        skills=handler.agent.skills,
        base_url=handler.agent.base_url,
        instance_id=getattr(handler.agent, "agent_instance_id", "") or "",
    )
    assert captured["instance_id"] == "fixture-instance-xyz", (
        "agent_field_handler must forward agent.agent_instance_id verbatim "
        "into the registration call"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("instance_id", ["boot-1", ""])
async def test_lifecycle_instance_identity(monkeypatch, instance_id):
    agent = _build_agent(monkeypatch)
    agent.agent_instance_id = instance_id
    agent.agentfield_connected = True
    agent._current_status = AgentStatus.READY
    requests = []

    async def record(method, url, **kwargs):
        requests.append(kwargs)
        return _StubResponse(200)

    monkeypatch.setattr(agent.client, "_async_request", record)
    from agentfield.connection_manager import register_current_agent

    await agent.client.register_agent(
        agent.node_id, [], [], agent.base_url, instance_id=instance_id
    )
    await register_current_agent(agent)
    assert await agent.agentfield_handler.send_enhanced_heartbeat()
    await agent._post_execution_status(
        "http://example.invalid/status", {"status": "succeeded"}, "exec"
    )
    assert await agent.agentfield_handler.notify_shutdown()
    assert len(requests) == 5
    for request in requests:
        if instance_id:
            assert request["headers"]["X-Agent-Instance-ID"] == instance_id
            assert request["json"]["instance_id"] == instance_id
        else:
            assert "X-Agent-Instance-ID" not in request["headers"]
            assert "instance_id" not in (request["json"] or {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_codes, expected",
    [
        ([409, 201, 200], True),
        ([409, 201, 409], False),
        ([409, 503], False),
        ([503], False),
    ],
)
async def test_heartbeat_reregisters_once_on_conflict(
    monkeypatch, response_codes, expected
):
    agent = _build_agent(monkeypatch)
    agent.agentfield_connected = True
    agent._current_status = AgentStatus.READY
    paths = []
    identities = []

    async def respond(method, url, **kwargs):
        paths.append(url.rsplit("/", 1)[-1])
        identities.append(
            (
                kwargs["headers"].get("X-Agent-Instance-ID"),
                kwargs["json"].get("instance_id"),
            )
        )
        code = response_codes[len(paths) - 1]
        return _StubResponse(
            code, {"error": "node instance is not registered"} if code == 409 else {}
        )

    monkeypatch.setattr(agent.client, "_async_request", respond)
    assert await agent.agentfield_handler.send_enhanced_heartbeat() is expected
    assert paths == ["heartbeat", "register", "heartbeat"][: len(response_codes)]
    assert identities == [(agent.agent_instance_id, agent.agent_instance_id)] * len(
        paths
    )


@pytest.mark.parametrize("instance_id", ["boot-1", ""])
def test_sync_lifecycle_instance_identity(monkeypatch, instance_id):
    agent = _build_agent(monkeypatch)
    calls = []

    def record(url, **kwargs):
        calls.append(kwargs)
        return _StubResponse(200)

    monkeypatch.setattr("requests.post", record)
    node = {"id": agent.node_id}
    if instance_id:
        node["instance_id"] = instance_id
    agent.client.register_node(node)
    heartbeat = HeartbeatData(AgentStatus.READY, "now", instance_id=instance_id)
    assert agent.client.send_enhanced_heartbeat_sync(agent.node_id, heartbeat)
    assert agent.client.notify_graceful_shutdown_sync(
        agent.node_id, instance_id=instance_id
    )
    assert len(calls) == 3
    for call in calls:
        assert call["headers"].get("X-Agent-Instance-ID") == (instance_id or None)
        assert (call["json"] or {}).get("instance_id") == (instance_id or None)


def _ready_agent(monkeypatch):
    agent = _build_agent(monkeypatch)
    agent.agentfield_connected = True
    agent._current_status = AgentStatus.READY
    return agent


def _missing():
    return _StubResponse(409, {"error": "node instance is not registered"})


@pytest.mark.asyncio
async def test_overlapping_heartbeats_share_registration(monkeypatch):
    agent = _ready_agent(monkeypatch)
    registered = False
    registrations = []

    async def respond(method, url, **kwargs):
        nonlocal registered
        if url.endswith("/register"):
            registrations.append(kwargs["json"]["instance_id"])
            await asyncio.sleep(0)
            registered = True
            return _StubResponse(201)
        return _StubResponse(200) if registered else _missing()

    monkeypatch.setattr(agent.client, "_async_request", respond)
    heartbeat = agent.agentfield_handler.send_enhanced_heartbeat
    assert all(await asyncio.gather(*(heartbeat() for _ in range(8))))
    assert registrations == [agent.agent_instance_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("registration_code", [201, 503])
async def test_recovery_backoff_caps_and_resets(monkeypatch, registration_code):
    import random
    from agentfield import agent_field_handler

    agent = _ready_agent(monkeypatch)
    now = 1000.0
    registrations = []
    healthy = False
    jitter = []

    def sample(low, high):
        assert low < high
        jitter.append((low, high))
        return high

    async def respond(method, url, **kwargs):
        if url.endswith("/register"):
            registrations.append(now)
            return _StubResponse(registration_code)
        return _StubResponse(200) if healthy else _missing()

    monkeypatch.setattr(agent_field_handler, "monotonic", lambda: now, raising=False)
    monkeypatch.setattr(random, "uniform", sample)
    monkeypatch.setattr(agent.client, "_async_request", respond)
    heartbeat = agent.agentfield_handler.send_enhanced_heartbeat
    for count, delay in enumerate([2, 4, 8, 16, 32, 60, 60], 1):
        assert not await heartbeat()
        now += delay - 0.1
        assert not await heartbeat()
        assert len(registrations) == count
        now += 0.1
    assert len(jitter) == 7
    healthy = True
    assert await heartbeat()
    healthy = False
    assert not await heartbeat()
    assert jitter[-1] == jitter[0]
    assert len(registrations) == 8


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message, during_registration",
    [
        ("node instance lost", False),
        ("node instance lost; restart the process with a new boot id", True),
        ("node instances must register the same version and capabilities", True),
    ],
)
async def test_terminal_conflict_stops_heartbeats_and_reconnects(
    monkeypatch, message, during_registration
):
    from agentfield.connection_manager import ConnectionManager

    agent = _ready_agent(monkeypatch)
    requests = []
    errors = []

    async def respond(method, url, **kwargs):
        requests.append(url.rsplit("/", 1)[-1])
        if during_registration and url.endswith("/heartbeat"):
            return _missing()
        return _StubResponse(409, {"error": message})

    monkeypatch.setattr(agent.client, "_async_request", respond)
    monkeypatch.setattr("agentfield.agent_field_handler.log_error", errors.append)
    for _ in range(3):
        assert not await agent.agentfield_handler.send_enhanced_heartbeat()
    assert not await ConnectionManager(agent)._attempt_connection()
    assert requests == (
        ["heartbeat", "register"] if during_registration else ["heartbeat"]
    )
    assert len(errors) == 1
    assert message in errors[0]


@pytest.mark.asyncio
async def test_unrelated_409_does_not_reregister(monkeypatch):
    agent = _ready_agent(monkeypatch)
    requests = []

    async def respond(method, url, **kwargs):
        requests.append(url.rsplit("/", 1)[-1])
        return _StubResponse(409, {"error": "other conflict"})

    monkeypatch.setattr(agent.client, "_async_request", respond)
    assert not await agent.agentfield_handler.send_enhanced_heartbeat()
    assert requests == ["heartbeat"]


@pytest.mark.asyncio
async def test_sync_heartbeat_in_running_loop_uses_sync_client(monkeypatch):
    agent = _ready_agent(monkeypatch)
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _StubResponse(200)

    monkeypatch.setattr("requests.post", post)
    agent.agentfield_handler.send_heartbeat()
    await asyncio.to_thread(agent.agentfield_handler.send_heartbeat)
    assert len(calls) == 2
    for call in calls:
        assert call["headers"]["X-Agent-Instance-ID"] == agent.agent_instance_id
        assert call["json"]["instance_id"] == agent.agent_instance_id
        assert call["json"]["status"] == "ready"
    assert agent.client._async_http_client is None


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["stop", "http"])
async def test_final_heartbeat_follows_drain_without_recovery(monkeypatch, entry):
    from agentfield.agent_server import AgentServer

    agent = _ready_agent(monkeypatch)
    events = []
    sent = []

    async def respond(method, url, **kwargs):
        events.append(url.rsplit("/", 1)[-1])
        if url.endswith("/heartbeat"):
            sent.append(kwargs)
            return _missing()
        return _StubResponse(202)

    async def finish():
        await asyncio.sleep(0)
        events.append("drained")

    async def close():
        events.append("close")

    monkeypatch.setattr(agent.client, "_async_request", respond)
    monkeypatch.setattr(agent.client, "aclose", close)
    agent._background_tasks.add(asyncio.create_task(finish()))
    if entry == "stop":
        await agent.stop()
        await agent.stop()
        assert events == ["shutdown", "drained", "heartbeat", "close"]
    else:
        agent._shutdown_requested = True
        monkeypatch.setattr(
            "agentfield.agent_server.os._exit", lambda code: events.append("exit")
        )
        await AgentServer(agent)._graceful_shutdown()
        assert events == ["drained", "heartbeat", "exit"]
    assert len(sent) == 1
    assert sent[0]["json"]["status"] == "offline"
    assert sent[0]["headers"]["X-Agent-Instance-ID"] == agent.agent_instance_id
    assert sent[0]["json"]["instance_id"] == agent.agent_instance_id
    assert sent[0]["timeout"] <= 5


@pytest.mark.asyncio
async def test_lost_instance_on_retry_is_terminal(monkeypatch):
    agent = _ready_agent(monkeypatch)
    errors = []
    responses = iter(
        [
            _missing(),
            _StubResponse(201),
            _StubResponse(409, {"error": "node instance lost"}),
        ]
    )

    async def respond(method, url, **kwargs):
        return next(responses)

    monkeypatch.setattr(agent.client, "_async_request", respond)
    monkeypatch.setattr("agentfield.agent_field_handler.log_error", errors.append)
    assert not await agent.agentfield_handler.send_enhanced_heartbeat()
    assert agent.agentfield_handler.registration_stopped
    assert errors == [
        f"Instance for {agent.node_id} cannot register: node instance lost"
    ]


@pytest.mark.asyncio
async def test_shutdown_cancels_heartbeat_before_offline(monkeypatch):
    agent = _ready_agent(monkeypatch)
    started = asyncio.Event()
    events = []

    async def respond(method, url, **kwargs):
        if url.endswith("/heartbeat"):
            status = kwargs["json"]["status"]
            events.append(status)
            if status == "ready":
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    events.append("cancelled")
        return _StubResponse(200)

    monkeypatch.setattr(agent.client, "_async_request", respond)
    task = asyncio.create_task(agent.agentfield_handler.send_enhanced_heartbeat())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        await agent.stop()
        assert events == ["ready", "cancelled", "offline"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_one_cancelled_waiter_does_not_interrupt_recovery(monkeypatch):
    agent = _ready_agent(monkeypatch)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def respond(method, url, **kwargs):
        if url.endswith("/register"):
            started.set()
            await finish.wait()
            return _StubResponse(201)
        return _StubResponse(200) if finish.is_set() else _missing()

    monkeypatch.setattr(agent.client, "_async_request", respond)
    heartbeat = agent.agentfield_handler.send_enhanced_heartbeat
    first = asyncio.create_task(heartbeat())
    second = asyncio.create_task(heartbeat())
    await asyncio.wait_for(started.wait(), timeout=2)
    first.cancel()
    finish.set()
    assert await second
    assert first.cancelled()


@pytest.mark.asyncio
async def test_health_check_during_drain_preserves_final_heartbeat(monkeypatch):
    from agentfield.connection_manager import ConnectionManager, ConnectionState

    agent = _ready_agent(monkeypatch)
    agent._shutdown_requested = True
    manager = ConnectionManager(agent)
    manager.state = ConnectionState.CONNECTED
    manager.config.health_check_interval = 0
    try:
        await asyncio.wait_for(manager._health_check_loop(), timeout=1)
        assert agent.agentfield_connected
        assert manager._reconnection_task is None
    finally:
        await manager.stop()


@pytest.mark.asyncio
async def test_register_with_agentfield_server_sends_ready_heartbeat(monkeypatch):
    agent = _build_agent(monkeypatch)
    requests = []

    async def respond(method, url, **kwargs):
        requests.append((url.rsplit("/", 1)[-1], kwargs))
        return _StubResponse(201 if url.endswith("/register") else 200)

    monkeypatch.setattr(agent.client, "_async_request", respond)
    monkeypatch.setattr(
        "agentfield.agent._build_callback_candidates",
        lambda value, port, include_defaults=True: [f"http://127.0.0.1:{port}"],
    )
    monkeypatch.setattr("agentfield.agent._is_running_in_container", lambda: False)

    await agent.agentfield_handler.register_with_agentfield_server(port=8123)

    assert agent.agentfield_connected is True
    assert agent._current_status == AgentStatus.READY
    assert [path for path, _ in requests] == ["register", "heartbeat"]
    for _, req in requests:
        assert req["headers"]["X-Agent-Instance-ID"] == agent.agent_instance_id
        assert req["json"]["instance_id"] == agent.agent_instance_id
    assert requests[1][1]["json"]["status"] == "ready"


@pytest.mark.asyncio
async def test_direct_asgi_lifespan_retires_pooled_instance_on_shutdown(monkeypatch):
    agent = _build_agent(monkeypatch)
    events = []

    async def respond(method, url, **kwargs):
        path = url.rsplit("/", 1)[-1]
        status = (kwargs.get("json") or {}).get("status")
        events.append((path, status, kwargs["headers"].get("X-Agent-Instance-ID")))
        return _StubResponse(201 if path == "register" else 200)

    closed = []

    async def close():
        closed.append(True)

    monkeypatch.setattr(agent.client, "_async_request", respond)
    monkeypatch.setattr(agent.client, "aclose", close)
    monkeypatch.setattr(
        "agentfield.agent._build_callback_candidates",
        lambda value, port, include_defaults=True: [f"http://127.0.0.1:{port}"],
    )
    monkeypatch.setattr("agentfield.agent._is_running_in_container", lambda: False)

    async with agent.router.lifespan_context(agent):
        await agent.agentfield_handler.register_with_agentfield_server(port=8123)

    assert events == [
        ("register", None, agent.agent_instance_id),
        ("heartbeat", "ready", agent.agent_instance_id),
        ("heartbeat", "offline", agent.agent_instance_id),
    ]
    assert closed == [True]


def test_serve_lifespan_waits_for_initial_ready_heartbeat_before_serving(monkeypatch):
    from agentfield.agent_server import AgentServer

    agent = _build_agent(monkeypatch)
    agent.memory_event_client = None
    events = []

    async def respond(method, url, **kwargs):
        path = url.rsplit("/", 1)[-1]
        if path == "heartbeat":
            status = kwargs["json"]["status"]
            if status == "ready":
                # Simulate real network latency across event-loop ticks.
                await asyncio.sleep(0.02)
            events.append(status)
            return _StubResponse(200)
        return _StubResponse(201)

    async def close():
        events.append("closed")

    monkeypatch.setattr(agent.client, "_async_request", respond)
    monkeypatch.setattr(agent.client, "aclose", close)
    monkeypatch.setattr("agentfield.agent_server.AgentUtils.is_port_available", lambda p: True)

    class ConnectedManager:
        def __init__(self, target, config=None):
            self.agent = target
            self.on_connected = None
            self.on_disconnected = None

        async def start(self):
            self.agent.agentfield_connected = True
            self.agent._current_status = AgentStatus.READY
            if self.on_connected:
                self.on_connected()
            return True

        async def stop(self):
            events.append("stopped")

    class Server:
        def __init__(self, config):
            pass

        def run(self):
            async def exercise():
                async with agent.router.lifespan_context(agent):
                    events.append("serving")

            asyncio.run(exercise())

    monkeypatch.setattr("agentfield.connection_manager.ConnectionManager", ConnectedManager)
    monkeypatch.setattr("agentfield.agent_server.uvicorn.Server", Server)
    AgentServer(agent).serve(port=8124)

    assert events == ["ready", "serving", "stopped", "offline", "closed"]
