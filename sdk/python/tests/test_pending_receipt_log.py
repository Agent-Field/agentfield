"""A run whose receipt is still pending must not be logged as a generated VC.

POST /api/v1/execution/vc answers an empty ``vc_id`` while the run has not ended;
the control plane signs and persists the receipt when the run ends. The SDK logs
that case at debug ("receipt queued for control-plane issuance") instead of the
info line "Generated VC  for ...", and keeps the info line for a real vc_id.
"""

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import pytest

from agentfield.agent import Agent
from agentfield.logger import set_log_level
from agentfield.vc_generator import ExecutionVC

EXECUTION_ID = "exec-pending-log"


@pytest.fixture
def sdk_log_capture():
    """Capture the SDK's stdlib ``agentfield`` logger at DEBUG for one test.

    ``AgentFieldLogger`` sets ``propagate = False`` and its own level (default
    WARNING) on the underlying stdlib logger, so pytest's ``caplog`` root handler
    never sees the records. Attach a handler directly and restore state after.
    """
    set_log_level("DEBUG")
    std_logger = logging.getLogger("agentfield")
    saved_level, saved_propagate = std_logger.level, std_logger.propagate
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Capture(level=logging.DEBUG)
    std_logger.addHandler(handler)
    try:
        yield records
    finally:
        std_logger.removeHandler(handler)
        std_logger.setLevel(saved_level)
        std_logger.propagate = saved_propagate
        set_log_level("WARNING")


def _execution_vc(vc_id: str) -> ExecutionVC:
    now = datetime.now(timezone.utc)
    return ExecutionVC(
        vc_id=vc_id,
        execution_id=EXECUTION_ID,
        workflow_id="wf-pending",
        session_id="sess-pending",
        issuer_did="",
        target_did="",
        caller_did="",
        vc_document={},
        signature="",
        input_hash="",
        output_hash="",
        status="running",
        created_at=now,
    )


def _generate_vc(vc: Optional[ExecutionVC]) -> None:
    """Run Agent._generate_vc_async with a VC generator returning ``vc``."""
    vc_generator = Mock()
    vc_generator.is_enabled.return_value = True
    vc_generator.generate_execution_vc.return_value = vc
    # _generate_vc_async touches nothing else on self; a bare stub keeps the
    # test free of a live Agent (no server, no registration).
    did_execution_context = SimpleNamespace(execution_id=EXECUTION_ID)
    asyncio.run(
        Agent._generate_vc_async(
            object(),  # type: ignore[arg-type]
            vc_generator,
            did_execution_context,
            "work",
            {"in": 1},
            {"out": 2},
        )
    )


@pytest.mark.unit
def test_pending_receipt_logs_debug_not_info(sdk_log_capture):
    records = sdk_log_capture
    _generate_vc(_execution_vc(""))

    debug_messages = [r.getMessage() for r in records if r.levelno == logging.DEBUG]
    info_messages = [r.getMessage() for r in records if r.levelno == logging.INFO]

    assert any(
        "receipt queued for control-plane issuance" in m and EXECUTION_ID in m
        for m in debug_messages
    ), f"expected a debug line about the queued receipt, got {debug_messages!r}"
    assert not any("Generated VC" in m for m in info_messages), info_messages
    assert not any(
        "Generated VC" in m.getMessage() for m in records
    ), "an empty vc_id must not be logged as a generated VC"


@pytest.mark.unit
def test_generated_receipt_keeps_info_log(sdk_log_capture):
    records = sdk_log_capture
    _generate_vc(_execution_vc("vc-123"))

    messages = [r.getMessage() for r in records]
    assert any(
        r.levelno == logging.INFO and "Generated VC vc-123 for work" in r.getMessage()
        for r in records
    ), messages
    assert not any("receipt queued for control-plane issuance" in m for m in messages)
