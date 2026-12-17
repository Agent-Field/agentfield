"""The per-execution live relay (agentfield/_relay.py).

Mirrors sdk/go/agent/harness_live_test.go: entries are numbered from 1 per
execution, a control plane outage loses and doubles nothing, and an agent
flushes an execution's relay before its result goes back.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Dict, List
from unittest.mock import AsyncMock

import httpx
import pytest
import respx

import agentfield._relay as relay_mod
from agentfield._relay import (
    RELAY_ENDED,
    RELAY_LINE,
    RELAY_PERSON,
    RELAY_STARTED,
    ExecutionRelay,
    RelayEntry,
    RelayRefused,
    RelayRegistry,
    encode_entries,
)
from agentfield.agent import Agent
from agentfield.client import AgentFieldClient
from agentfield.exceptions import AgentFieldClientError


class FakeControlPlane:
    """Stores entries by (execution_id, seq) like the control plane's pipe."""

    def __init__(self) -> None:
        self.down = False
        self.held: Dict[str, Dict[int, RelayEntry]] = {}
        self.batches: List[List[int]] = []
        self.through_override = None

    async def deliver(self, execution_id: str, entries: List[RelayEntry]) -> int:
        await asyncio.sleep(0)
        if self.down:
            raise ConnectionError("connection refused")
        self.batches.append([e.seq for e in entries])
        held = self.held.setdefault(execution_id, {})
        for e in entries:
            held.setdefault(e.seq, e)
        if self.through_override is not None:
            return self.through_override
        return max(e.seq for e in entries)

    def seqs(self, execution_id: str) -> List[int]:
        return sorted(self.held.get(execution_id, {}))


@pytest.fixture
def no_wait(monkeypatch):
    """Record the relay's backoff instead of sleeping through it."""
    waits: List[float] = []

    async def fake_sleep(delay: float) -> None:
        waits.append(delay)
        await asyncio.sleep(0)

    monkeypatch.setattr(relay_mod, "_sleep", fake_sleep)
    return waits


async def test_entries_are_numbered_from_one_with_their_kinds():
    cp = FakeControlPlane()
    relay = ExecutionRelay("exec-1", cp.deliver)

    assert relay.send(RELAY_STARTED, {"harness": "codeaf", "steerable": True}) == 1
    assert relay.send(RELAY_LINE, '{"type":"text","text":"hi"}\n') == 2
    assert relay.send(RELAY_PERSON, {"text": "also add a test"}) == 3
    assert relay.send(RELAY_ENDED, {}) == 4
    assert await relay.flush(1.0)

    held = cp.held["exec-1"]
    assert [held[s].kind for s in (1, 2, 3, 4)] == [
        "started",
        "line",
        "person",
        "ended",
    ]
    # A transcript line goes verbatim; other data is serialised compactly.
    assert held[2].data == '{"type":"text","text":"hi"}'
    assert held[1].data == '{"harness":"codeaf","steerable":true}'
    assert held[4].data == "{}"


async def test_each_execution_counts_on_its_own():
    cp = FakeControlPlane()
    registry = RelayRegistry(cp.deliver)
    registry.relay_for("a").send(RELAY_LINE, {})
    registry.relay_for("a").send(RELAY_LINE, {})
    registry.relay_for("b").send(RELAY_LINE, {})
    assert await registry.close("a", 1.0)
    assert await registry.close("b", 1.0)
    assert cp.seqs("a") == [1, 2]
    assert cp.seqs("b") == [1]


def test_a_line_that_is_not_json_is_refused_at_send():
    relay = ExecutionRelay("exec-1", FakeControlPlane().deliver)
    with pytest.raises(ValueError, match="must be JSON text"):
        relay.send(RELAY_LINE, "not json")
    assert relay.pending() == 0


async def test_data_is_snapshotted_at_send():
    cp = FakeControlPlane()
    relay = ExecutionRelay("exec-1", cp.deliver)
    data = {"n": 1}
    relay.send(RELAY_LINE, data)
    data["n"] = 2
    assert await relay.flush(1.0)
    assert cp.held["exec-1"][1].data == '{"n":1}'


async def test_posts_carry_at_most_200_entries():
    cp = FakeControlPlane()
    relay = ExecutionRelay("exec-1", cp.deliver)
    cp.down = True
    for i in range(450):
        relay.send(RELAY_LINE, {"n": i})
    cp.down = False
    assert await relay.flush(2.0)
    assert [len(b) for b in cp.batches] == [200, 200, 50]
    assert cp.seqs("exec-1") == list(range(1, 451))


async def test_a_control_plane_outage_loses_and_doubles_nothing(no_wait):
    cp = FakeControlPlane()
    relay = ExecutionRelay("exec-1", cp.deliver)
    relay.send(RELAY_STARTED, {"harness": "codeaf", "steerable": False})
    assert await relay.flush(1.0)

    cp.down = True
    for i in range(50):
        relay.send(RELAY_LINE, {"n": i})
    for _ in range(8):
        await asyncio.sleep(0)
    assert relay.pending() == 50, "nothing is dropped while the control plane is down"

    cp.down = False
    assert await relay.flush(2.0)
    assert relay.pending() == 0
    assert cp.seqs("exec-1") == list(range(1, 52))
    # Every retry starts from the oldest unanswered entry.
    assert all(batch[0] == 2 for batch in cp.batches[1:])


async def test_backoff_doubles_up_to_five_seconds(no_wait):
    attempts = 0

    async def flaky(execution_id: str, entries: List[RelayEntry]) -> int:
        nonlocal attempts
        attempts += 1
        if attempts <= 9:
            raise ConnectionError("down")
        return entries[-1].seq

    relay = ExecutionRelay("exec-1", flaky)
    relay.send(RELAY_LINE, {})
    assert await relay.flush(2.0)
    assert no_wait == [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 5.0, 5.0, 5.0]


async def test_only_what_the_control_plane_holds_is_forgotten():
    cp = FakeControlPlane()
    relay = ExecutionRelay("exec-1", cp.deliver)
    cp.through_override = 2
    for i in range(4):
        relay.send(RELAY_LINE, {"n": i})
    await asyncio.sleep(0.05)
    cp.through_override = None
    assert await relay.flush(1.0)
    assert cp.batches[0] == [1, 2, 3, 4]
    assert cp.batches[1][0] == 3, "seqs past `through` are sent again"


async def test_an_older_control_plane_without_through_holds_the_batch():
    cp = FakeControlPlane()
    cp.through_override = 0
    relay = ExecutionRelay("exec-1", cp.deliver)
    relay.send(RELAY_LINE, {})
    relay.send(RELAY_LINE, {})
    assert await relay.flush(1.0)
    assert cp.batches == [[1, 2]]


async def test_a_refused_batch_is_let_go_and_later_entries_still_go():
    sent: List[List[int]] = []

    async def deliver(execution_id: str, entries: List[RelayEntry]) -> int:
        sent.append([e.seq for e in entries])
        if len(sent) == 1:
            raise RelayRefused("400: every entry has a seq from 1 and a kind")
        return entries[-1].seq

    relay = ExecutionRelay("exec-1", deliver)
    relay.send(RELAY_LINE, {})
    assert await relay.flush(1.0)
    relay.send(RELAY_LINE, {})
    assert await relay.flush(1.0)
    assert sent == [[1], [2]]


async def test_flush_times_out_and_the_sender_keeps_going(no_wait):
    cp = FakeControlPlane()
    cp.down = True
    relay = ExecutionRelay("exec-1", cp.deliver)
    relay.send(RELAY_LINE, {})
    assert await relay.flush(0.05) is False
    assert relay.pending() == 1
    cp.down = False
    for _ in range(50):
        if not relay.pending():
            break
        await asyncio.sleep(0.01)
    assert cp.seqs("exec-1") == [1]


async def test_send_from_another_thread():
    cp = FakeControlPlane()
    relay = ExecutionRelay("exec-1", cp.deliver)
    relay.send(RELAY_STARTED, {"harness": "custom", "steerable": False})

    worker = threading.Thread(
        target=lambda: [relay.send(RELAY_LINE, {"n": i}) for i in range(10)]
    )
    worker.start()
    worker.join()
    assert await relay.flush(1.0)
    assert cp.seqs("exec-1") == list(range(1, 12))


async def test_close_forgets_the_relay():
    cp = FakeControlPlane()
    registry = RelayRegistry(cp.deliver)
    registry.relay_for("exec-1").send(RELAY_ENDED, {})
    assert await registry.close("exec-1", 1.0)
    assert registry.get("exec-1") is None
    assert await registry.close("never-sent", 1.0)


def test_encode_entries_keeps_data_verbatim():
    body = encode_entries(
        [RelayEntry(1, "line", '{"b":1, "a":2}'), RelayEntry(2, "ended", "{}")]
    )
    assert body == (
        b'{"entries":[{"seq":1,"kind":"line","data":{"b":1, "a":2}},'
        b'{"seq":2,"kind":"ended","data":{}}]}'
    )
    assert json.loads(body)["entries"][1] == {"seq": 2, "kind": "ended", "data": {}}


async def test_client_posts_entries_and_reads_through(monkeypatch):
    client = AgentFieldClient(base_url="http://cp.test", api_key="k")
    router = respx.MockRouter(assert_all_called=True, assert_all_mocked=True)
    route = router.post("http://cp.test/api/v1/executions/exec%2F1/relay").mock(
        return_value=httpx.Response(200, json={"stored": 2, "through": 2})
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(router.async_handler)
    ) as http:
        monkeypatch.setattr(
            client, "get_async_http_client", AsyncMock(return_value=http)
        )
        through = await client.post_execution_relay(
            "exec/1", [RelayEntry(1, "line", '{"x":1}'), RelayEntry(2, "ended", "{}")]
        )
    assert through == 2
    request = route.calls.last.request
    assert request.headers["X-API-Key"] == "k"
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content)["entries"][0] == {
        "seq": 1,
        "kind": "line",
        "data": {"x": 1},
    }


@pytest.mark.parametrize(
    "status,error",
    [
        (400, RelayRefused),
        (404, RelayRefused),
        (408, AgentFieldClientError),
        (429, AgentFieldClientError),
        (503, AgentFieldClientError),
    ],
)
async def test_client_says_which_answers_are_worth_retrying(monkeypatch, status, error):
    client = AgentFieldClient(base_url="http://cp.test")
    router = respx.MockRouter(assert_all_called=True, assert_all_mocked=True)
    router.post("http://cp.test/api/v1/executions/exec-1/relay").mock(
        return_value=httpx.Response(status, json={"error": "no"})
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(router.async_handler)
    ) as http:
        monkeypatch.setattr(
            client, "get_async_http_client", AsyncMock(return_value=http)
        )
        with pytest.raises(error):
            await client.post_execution_relay("exec-1", [RelayEntry(1, "line", "{}")])


async def test_agent_flushes_the_relay_before_reporting_the_result(monkeypatch):
    agent = Agent(
        node_id="relay-node",
        agentfield_server="http://control",
        auto_register=False,
        enable_did=False,
    )
    events: List[str] = []

    async def slow_relay(execution_id: str, entries: List[RelayEntry]) -> int:
        await asyncio.sleep(0.05)
        events.extend(f"relay:{e.kind}" for e in entries)
        return entries[-1].seq

    monkeypatch.setattr(agent.client, "post_execution_relay", slow_relay)

    async def record_request(self, method, url, **kwargs):
        if url.endswith("/exec-live/status"):
            events.append("status")

        class Response:
            status_code = 200

        return Response()

    monkeypatch.setattr(AgentFieldClient, "_async_request", record_request)

    @agent.reasoner()
    async def live() -> dict:
        relay = agent._relays.relay_for("exec-live")
        relay.send(RELAY_STARTED, {"harness": "custom", "steerable": False})
        relay.send(RELAY_LINE, {"text": "working"})
        relay.send(RELAY_ENDED, {})
        return {"ok": True}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent), base_url="http://agent"
    ) as client:
        response = await client.post(
            "/reasoners/live",
            json={},
            headers={"X-Execution-ID": "exec-live", "X-Run-ID": "run-live"},
        )
    assert response.status_code == 202
    await asyncio.gather(*list(agent._background_tasks), return_exceptions=True)

    assert events == ["relay:started", "relay:line", "relay:ended", "status"]
    assert agent._relays.get("exec-live") is None
