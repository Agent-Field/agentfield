"""Codex provider using CLI subprocess (codex exec --json)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from agentfield.harness._cli import (
    estimate_cli_cost,
    extract_final_text,
    extract_token_usage,
    parse_jsonl,
    resolve_model_and_variant,
    run_cli,
    strip_ansi,
)
from agentfield.harness._availability import ensure_cli_available, provider_unavailable
from agentfield.harness._result import FailureType, Metrics, RawResult
from agentfield.harness.providers._base import _argv_safe, _task_input


class CodexProvider:
    """Codex CLI provider. Invokes `codex exec --json` subprocess."""

    def __init__(self, bin_path: str = "codex"):
        self._bin = bin_path

    async def execute(self, prompt: str, options: dict[str, object]) -> RawResult:
        ensure_cli_available("codex", self._bin)
        # codex gets no system-prompt flag here, so prepend it to the task.
        prompt = _task_input(prompt, options.get("system_prompt"))
        # --skip-git-repo-check lets the harness run in arbitrary working dirs
        # (temp dirs, non-repo project roots); codex exec otherwise refuses to
        # start outside a git repo.
        cmd = [self._bin, "exec", "--json", "--skip-git-repo-check"]

        # Agent root: project_dir is the canonical field, fall back to cwd. -C is
        # codex's single working-root flag (agentfield#686).
        root = options.get("project_dir") or options.get("cwd")
        if isinstance(root, str):
            cmd.extend(["-C", root])

        # permission_mode → sandbox policy (agentfield#687). codex exec never
        # prompts (approval policy is always Never); the sandbox controls what it
        # may write. --full-auto is deprecated in favour of --sandbox.
        permission_mode = options.get("permission_mode")
        if permission_mode == "auto":
            cmd.extend(["--sandbox", "workspace-write"])
        elif permission_mode == "plan":
            cmd.extend(["--sandbox", "read-only"])

        # Model via -m; reasoning effort has no dedicated flag — it's the
        # model_reasoning_effort config key. The effort comes from a
        # "#variant" suffix on the model (or an explicit options["variant"]),
        # e.g. "gpt-5.3-codex#high".
        model_value, variant_value = resolve_model_and_variant(options)
        if model_value:
            cmd.extend(["-m", model_value])
        if variant_value:
            cmd.extend(["-c", f"model_reasoning_effort={variant_value}"])

        cmd.append(_argv_safe(prompt))

        env: Dict[str, str] = {}
        env_value = options.get("env")
        if isinstance(env_value, dict):
            env = {
                str(key): str(value)
                for key, value in env_value.items()
                if isinstance(key, str) and isinstance(value, str)
            }

        cwd: Optional[str] = root if isinstance(root, str) else None
        start_api = time.monotonic()

        try:
            stdout, stderr, returncode = await run_cli(cmd, env=env, cwd=cwd)
        except FileNotFoundError as exc:
            raise provider_unavailable("codex", self._bin) from exc
        except TimeoutError as exc:
            return RawResult(
                is_error=True,
                error_message=str(exc),
                failure_type=FailureType.TIMEOUT,
                metrics=Metrics(),
            )

        api_ms = int((time.monotonic() - start_api) * 1000)
        events = parse_jsonl(stdout)
        result_text = extract_final_text(events)

        num_turns = 0
        total_cost: Optional[float] = estimate_cli_cost(
            model=model_value or "",
            prompt=prompt,
            result_text=result_text,
        )
        session_id = ""
        messages: List[Dict[str, Any]] = events

        for event in events:
            if event.get("type") == "turn.completed":
                num_turns += 1
            elif event.get("type") == "thread.started":
                session_id = str(event.get("thread_id", ""))

        tokens = extract_token_usage(events)

        clean_stderr = strip_ansi(stderr.strip()) if stderr else ""

        if returncode < 0:
            failure_type = FailureType.CRASH
            is_error = True
            error_message: str | None = (
                f"Process killed by signal {-returncode}. stderr: {clean_stderr[:500]}"
                if clean_stderr
                else f"Process killed by signal {-returncode}."
            )
        elif returncode != 0 and result_text is None:
            failure_type = FailureType.CRASH
            is_error = True
            error_message = (
                clean_stderr[:1000]
                if clean_stderr
                else (f"Process exited with code {returncode} and produced no output.")
            )
        else:
            failure_type = FailureType.NONE
            is_error = False
            error_message = None

        return RawResult(
            result=result_text,
            messages=messages,
            metrics=Metrics(
                duration_api_ms=api_ms,
                num_turns=num_turns,
                total_cost_usd=total_cost,
                session_id=session_id,
                input_tokens=tokens["input_tokens"],
                output_tokens=tokens["output_tokens"],
                cache_read_tokens=tokens["cache_read_tokens"],
                cache_creation_tokens=tokens["cache_creation_tokens"],
                model=model_value,
            ),
            is_error=is_error,
            error_message=error_message,
            failure_type=failure_type,
            returncode=returncode,
        )
