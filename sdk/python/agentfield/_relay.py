"""Per-execution relay of a live run's entries to the control plane.

A watched execution streams its live transcript to the control plane, which
holds it for the run's owner (``docs/app-link-contract.md``, "Watch an
execution"). This is the Python side of ``sdk/go/agent/relay.go``.

Nothing is lost and nothing is doubled across a control plane outage:

- Each execution numbers its entries from 1. The control plane keys them by
  ``(execution_id, seq)``, so a batch it stored before failing to answer is
  stored once when it is sent again.
- ``send()`` never waits on the network. Every entry stays in memory until the
  control plane says it holds it (the ``through`` of its answer). A failed post
  is retried from the oldest unanswered entry, with exponential backoff capped
  at ``RELAY_MAX_BACKOFF``.
- ``flush()`` waits, for a bounded time, until everything sent so far is
  answered. The agent calls it before a reasoner's result goes back to the
  control plane. Entries still pending after the timeout keep being sent in
  the background.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Set

from .logger import log_warn

# Entry kinds (the contract's "Watch an execution" table).
RELAY_STARTED = "started"  # {"harness": str, "steerable": bool}
RELAY_LINE = "line"  # one transcript line, verbatim
RELAY_PERSON = "person"  # {"text": str}: a steer note this node accepted
RELAY_ENDED = "ended"  # {}

# The most entries one post carries.
RELAY_BATCH = 200
# The first and the longest wait after a failed post.
RELAY_MIN_BACKOFF = 0.1
RELAY_MAX_BACKOFF = 5.0
# How long the agent waits for a relay to drain before it reports the result.
RELAY_FLUSH_TIMEOUT = 30.0

# Indirection so tests can observe the backoff without waiting for it.
_sleep = asyncio.sleep

# asyncio keeps only weak references to tasks: a sender whose relay was
# already released by the agent would otherwise be collectable mid-run.
_SENDERS: Set["asyncio.Task[None]"] = set()


class RelayRefused(Exception):
    """The control plane will never store this batch.

    Raised by a deliver function for a 4xx answer other than 408 or 429. The
    relay logs it and moves past the batch: retrying it would hold every
    entry after it forever.
    """


@dataclass(frozen=True)
class RelayEntry:
    """One entry on the wire. ``data`` is JSON text, sent as is."""

    seq: int
    kind: str
    data: str

    def to_json(self) -> str:
        return '{"seq":%d,"kind":%s,"data":%s}' % (
            self.seq,
            json.dumps(self.kind),
            self.data,
        )


def encode_entries(entries: Sequence[RelayEntry]) -> bytes:
    """The ``{"entries": [...]}`` body, with each entry's data verbatim."""
    return ('{"entries":[' + ",".join(e.to_json() for e in entries) + "]}").encode(
        "utf-8"
    )


def _encode_data(kind: str, data: Any) -> str:
    """JSON text for an entry's data.

    ``str`` and ``bytes`` are taken as JSON text already (a transcript line is
    relayed verbatim) and must parse; anything else is serialised. Encoding at
    ``send()`` time also snapshots a dict the caller may change afterwards.
    """
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("utf-8")
    if isinstance(data, str):
        text = data.strip()
        try:
            json.loads(text)
        except ValueError as err:
            raise ValueError(f"relay {kind!r} data must be JSON text: {err}") from err
        return text
    return json.dumps(data, separators=(",", ":"))


DeliverFn = Callable[[str, List[RelayEntry]], Awaitable[int]]
"""Posts one batch and returns the last seq the control plane now holds.

Returns 0 when the control plane does not say (an older one), meaning it holds
the whole batch. Raises ``RelayRefused`` for a batch that can never be
stored; any other exception means "try again later".
"""


class ExecutionRelay:
    """The relay of one execution: its seq counter and its unanswered entries.

    ``send()`` may be called from the event loop thread or from any other
    thread; the sender itself runs as a task on the loop the relay first
    sent from.
    """

    def __init__(self, execution_id: str, deliver: DeliverFn) -> None:
        self.execution_id = execution_id
        self._deliver = deliver
        self._lock = threading.Lock()
        self._next = 0
        self._pending: List[RelayEntry] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._task: Optional["asyncio.Task[None]"] = None

    def send(self, kind: str, data: Any) -> int:
        """Queue one entry and wake the sender. Returns the entry's seq."""
        raw = _encode_data(kind, data)
        with self._lock:
            self._next += 1
            seq = self._next
            self._pending.append(RelayEntry(seq, kind, raw))
        self._wake()
        return seq

    def pending(self) -> int:
        """How many entries wait for the control plane."""
        with self._lock:
            return len(self._pending)

    async def flush(self, timeout: float = RELAY_FLUSH_TIMEOUT) -> bool:
        """Wait until every entry sent so far is answered, at most ``timeout``.

        Returns whether the relay drained. A timeout never cancels the sender.
        """
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        deadline = loop.time() + timeout
        while True:
            if not self.pending():
                return True
            self._start()
            remaining = deadline - loop.time()
            if remaining <= 0 or self._task is None:
                return False
            # asyncio.wait neither cancels the task on timeout nor raises if
            # the task was cancelled; the loop re-checks what is pending.
            await asyncio.wait({self._task}, timeout=remaining)

    def _wake(self) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if self._loop is None and running is not None:
            self._loop = running
        if self._loop is None:
            # No loop yet: the entry waits for the next send() or flush()
            # made on one.
            return
        if running is self._loop:
            self._start()
        elif not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._start)

    def _start(self) -> None:
        """Start the sender if it is not running. Runs on the relay's loop."""
        if self._task is not None and not self._task.done():
            return
        if not self.pending():
            return
        task = asyncio.get_running_loop().create_task(self._run())
        _SENDERS.add(task)
        task.add_done_callback(_SENDERS.discard)
        self._task = task

    async def _run(self) -> None:
        backoff = RELAY_MIN_BACKOFF
        waiting = False
        while True:
            with self._lock:
                batch = self._pending[:RELAY_BATCH]
            if not batch:
                return
            first, last = batch[0].seq, batch[-1].seq
            try:
                through = await self._deliver(self.execution_id, batch)
                if through and through < first:
                    raise RuntimeError(
                        f"the control plane answered through {through} for seqs {first}-{last}"
                    )
            except RelayRefused as err:
                log_warn(
                    f"relay for {self.execution_id}: the control plane refused "
                    f"seqs {first}-{last}: {err}"
                )
                through = last
            except Exception as err:
                if not waiting:
                    # Once per outage, not once per retry.
                    log_warn(
                        f"relay for {self.execution_id} waiting on the control plane: {err}"
                    )
                    waiting = True
                await _sleep(backoff)
                backoff = min(backoff * 2, RELAY_MAX_BACKOFF)
                continue
            backoff = RELAY_MIN_BACKOFF
            waiting = False
            # An older control plane that answers no "through" holds the
            # whole batch.
            if not through:
                through = last
            with self._lock:
                self._pending = [e for e in self._pending if e.seq > through]


class RelayRegistry:
    """The agent's relays, one per execution, made on first use."""

    def __init__(self, deliver: DeliverFn) -> None:
        self._deliver = deliver
        self._lock = threading.Lock()
        self._relays: Dict[str, ExecutionRelay] = {}

    def relay_for(self, execution_id: str) -> ExecutionRelay:
        with self._lock:
            relay = self._relays.get(execution_id)
            if relay is None:
                relay = ExecutionRelay(execution_id, self._deliver)
                self._relays[execution_id] = relay
            return relay

    def get(self, execution_id: str) -> Optional[ExecutionRelay]:
        with self._lock:
            return self._relays.get(execution_id)

    async def close(
        self, execution_id: str, timeout: float = RELAY_FLUSH_TIMEOUT
    ) -> bool:
        """Release an execution's relay once its reasoner is done.

        Flushes for at most ``timeout`` (0 only makes sure the sender runs)
        and forgets the relay, so a long-lived node does not keep one per
        execution it ever ran. Returns whether everything was delivered.
        """
        with self._lock:
            relay = self._relays.pop(execution_id, None)
        if relay is None:
            return True
        return await relay.flush(timeout)
