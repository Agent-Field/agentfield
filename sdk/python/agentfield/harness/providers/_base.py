from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from agentfield.harness._result import RawResult


@runtime_checkable
class HarnessProvider(Protocol):
    async def execute(self, prompt: str, options: dict[str, object]) -> "RawResult": ...


def _argv_safe(text: str) -> str:
    """Keep a prompt passed as a CLI argument from being read as an option.

    codex, gemini and cursor all reject an argument that starts with ``-`` (a
    markdown bullet or ``---`` front matter in a system prompt, say). A leading
    newline keeps it a plain value and means nothing to the model.
    """
    return f"\n{text}" if text.startswith("-") else text


def _task_input(prompt: str, system_prompt: object) -> str:
    if isinstance(system_prompt, str) and system_prompt.strip():
        return f"{system_prompt.strip()}\n\nTask:\n{prompt}"
    return prompt
