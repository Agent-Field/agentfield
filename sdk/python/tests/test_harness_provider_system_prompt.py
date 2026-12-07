from __future__ import annotations

from typing import Any

import pytest

from agentfield.harness.providers.codex import CodexProvider
from agentfield.harness.providers.gemini import GeminiProvider

PROVIDERS = [("codex", CodexProvider), ("gemini", GeminiProvider)]


def _capture_cmd(monkeypatch: pytest.MonkeyPatch, module: str) -> list[str]:
    captured: list[str] = []

    async def fake_run_cli(cmd, *, env=None, cwd=None, timeout=None):
        captured[:] = cmd
        return "", "", 0

    monkeypatch.setattr(
        "agentfield.harness._availability.shutil.which", lambda path: path
    )
    monkeypatch.setattr(f"agentfield.harness.providers.{module}.run_cli", fake_run_cli)
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize(("module", "provider_cls"), PROVIDERS)
async def test_system_prompt_is_prepended_to_prompt(
    monkeypatch: pytest.MonkeyPatch, module: str, provider_cls: Any
):
    captured = _capture_cmd(monkeypatch, module)

    await provider_cls().execute("hello", {"system_prompt": "Be terse."})
    assert captured[-1] == "Be terse.\n\nTask:\nhello"

    await provider_cls().execute("hello", {"system_prompt": None})
    assert captured[-1] == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize(("module", "provider_cls"), PROVIDERS)
async def test_prompt_starting_with_dash_is_not_read_as_an_option(
    monkeypatch: pytest.MonkeyPatch, module: str, provider_cls: Any
):
    # codex and gemini reject an argument that starts with "-" ("unexpected
    # argument", "Not enough arguments following: p"), so a markdown-bullet
    # system prompt must still reach the CLI as a plain value.
    captured = _capture_cmd(monkeypatch, module)

    await provider_cls().execute("hello", {"system_prompt": "- Be terse."})
    assert not captured[-1].startswith("-")
    assert captured[-1].lstrip("\n") == "- Be terse.\n\nTask:\nhello"

    await provider_cls().execute("- fix the bug", {})
    assert not captured[-1].startswith("-")
    assert captured[-1].lstrip("\n") == "- fix the bug"
