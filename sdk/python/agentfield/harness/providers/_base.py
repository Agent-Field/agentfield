from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from agentfield.harness._result import RawResult


@runtime_checkable
class HarnessProvider(Protocol):
    async def execute(self, prompt: str, options: dict[str, object]) -> "RawResult": ...


def _task_input(prompt: str, system_prompt: object) -> str:
    if isinstance(system_prompt, str) and system_prompt.strip():
        return f"{system_prompt.strip()}\n\nTask:\n{prompt}"
    return prompt
