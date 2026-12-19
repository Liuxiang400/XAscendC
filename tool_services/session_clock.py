"""Shared session-clock reader for MCP soft wrap-up warnings and smoke deadline clamping."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Mapping


MID_SESSION_ELAPSED_RATIO = 0.45
MID_SESSION_TOOL_CALL_THRESHOLD = 25
TERMINAL_SMOKE_STATUSES = frozenset({"passed", "failed"})
CHECKPOINT_GENERATION_MODES = frozenset({"initial", "debug"})


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _read_json_dict(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_session_clock(clock_path: Path | str | None) -> dict[str, Any] | None:
    """Read controller-owned session clock JSON outside the candidate workspace."""
    if not clock_path:
        return None
    return _read_json_dict(Path(clock_path))


def read_generation_mode(workspace: Path | str | None) -> str:
    """Read candidate generation_mode from workspace/candidate_inputs.json."""
    if not workspace:
        return ""
    data = _read_json_dict(Path(workspace) / "candidate_inputs.json")
    if not data:
        return ""
    mode = data.get("generation_mode")
    return mode.strip() if isinstance(mode, str) else ""


def has_terminal_smoke_result(workspace: Path | str | None) -> bool:
    """Return True when any .smoke_jobs/*/result.json reached passed or failed."""
    if not workspace:
        return False
    smoke_root = Path(workspace) / ".smoke_jobs"
    if not smoke_root.is_dir():
        return False
    for result_path in smoke_root.glob("*/result.json"):
        data = _read_json_dict(result_path)
        if data and data.get("status") in TERMINAL_SMOKE_STATUSES:
            return True
    return False


def session_remaining_seconds(
    clock_path: Path | str | None,
    *,
    now: float | None = None,
) -> float | None:
    """Return remaining seconds until hard_deadline_epoch, or None if no clock."""
    clock = load_session_clock(clock_path)
    if not clock:
        return None
    hard = clock.get("hard_deadline_epoch")
    if not isinstance(hard, (int, float)) or isinstance(hard, bool):
        return None
    cur = time.time() if now is None else float(now)
    return float(hard) - cur


def build_wrapup_warning(
    clock_path: Path | str | None,
    *,
    tool_calls_used: int = 0,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return a soft_wrapup or urgent_finalize warning payload if thresholds are reached."""
    clock = load_session_clock(clock_path)
    if not clock or not clock.get("soft_wrapup_enabled", True):
        return None
    start = clock.get("session_start_epoch")
    hard = clock.get("hard_deadline_epoch")
    soft = clock.get("soft_wrapup_epoch")
    urgent = clock.get("urgent_epoch")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (start, hard, soft, urgent)):
        return None
    cur = time.time() if now is None else float(now)
    elapsed = max(0.0, cur - float(start))
    remaining = max(0.0, float(hard) - cur)
    if cur >= float(urgent):
        return {
            "level": "urgent_finalize",
            "elapsed_seconds": round(elapsed, 1),
            "remaining_seconds": round(remaining, 1),
            "tool_calls_used": int(tool_calls_used),
            "instruction": (
                "URGENT WRAP-UP: Session deadline is imminent. Stop all new experiments and "
                "full smoke runs immediately. Keep your best compilable source, update "
                "change_intent.json, run check_candidate once, and output SUMMARY: now."
            ),
        }
    if cur >= float(soft):
        return {
            "level": "soft_wrapup",
            "elapsed_seconds": round(elapsed, 1),
            "remaining_seconds": round(remaining, 1),
            "tool_calls_used": int(tool_calls_used),
            "instruction": (
                "SOFT WRAP-UP: You have entered the wrap-up phase. Do not start "
                "multi-round exploration or large smoke batches. If your source already "
                "compiles and has zero smoke runs, run 1 fast targeted smoke case "
                "(smoke_evaluate) before wrapping up instead of skipping straight to "
                "check_candidate; otherwise perform only minimal targeted fixes and wrap up."
            ),
        }
    return None


def attach_wrapup_warning(
    payload: Mapping[str, Any],
    clock_path: Path | str | None,
    *,
    tool_calls_used: int = 0,
    now: float | None = None,
) -> dict[str, Any]:
    """Return payload with session_wrapup_warning attached when active."""
    out = dict(payload)
    warning = build_wrapup_warning(clock_path, tool_calls_used=tool_calls_used, now=now)
    if warning is not None:
        out["session_wrapup_warning"] = warning
    return out


def _session_timeout_seconds(clock: Mapping[str, Any]) -> float | None:
    explicit = clock.get("session_timeout_seconds")
    if _is_number(explicit) and float(explicit) > 0:
        return float(explicit)
    start = clock.get("session_start_epoch")
    hard = clock.get("hard_deadline_epoch")
    if _is_number(start) and _is_number(hard) and float(hard) > float(start):
        return float(hard) - float(start)
    return None


def build_verification_checkpoint(
    clock_path: Path | str | None,
    *,
    workspace: Path | str | None = None,
    tool_calls_used: int = 0,
    terminal_smoke_completed: bool = False,
    compile_completed: bool = False,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return a mid-session verification_checkpoint when initial/debug smoke is overdue."""
    generation_mode = read_generation_mode(workspace)
    if generation_mode not in CHECKPOINT_GENERATION_MODES:
        return None
    if terminal_smoke_completed or has_terminal_smoke_result(workspace):
        return None
    if build_wrapup_warning(clock_path, tool_calls_used=tool_calls_used, now=now) is not None:
        return None

    clock = load_session_clock(clock_path)
    elapsed: float | None = None
    timeout_seconds: float | None = None
    if clock:
        start = clock.get("session_start_epoch")
        if _is_number(start):
            cur = time.time() if now is None else float(now)
            elapsed = max(0.0, cur - float(start))
        timeout_seconds = _session_timeout_seconds(clock)

    time_due = (
        elapsed is not None
        and timeout_seconds is not None
        and elapsed >= MID_SESSION_ELAPSED_RATIO * timeout_seconds
    )
    calls_due = int(tool_calls_used) >= MID_SESSION_TOOL_CALL_THRESHOLD
    if not (time_due or calls_due):
        return None

    checkpoint: dict[str, Any] = {
        "level": "mid_session_smoke_required",
        "generation_mode": generation_mode,
        "tool_calls_used": int(tool_calls_used),
        "compile_completed": bool(compile_completed),
        "instruction": (
            "MID-SESSION CHECKPOINT: No terminal smoke run has completed yet. "
            "Stop adding secondary branches or fast-path specializations, stabilize a "
            "compact core working path, and immediately run compile_check plus 1 targeted "
            "smoke_evaluate case."
        ),
    }
    if elapsed is not None:
        checkpoint["elapsed_seconds"] = round(elapsed, 1)
    return checkpoint


def attach_verification_checkpoint(
    payload: Mapping[str, Any],
    clock_path: Path | str | None,
    *,
    workspace: Path | str | None = None,
    tool_calls_used: int = 0,
    terminal_smoke_completed: bool = False,
    compile_completed: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """Return payload with verification_checkpoint attached when active."""
    out = dict(payload)
    checkpoint = build_verification_checkpoint(
        clock_path,
        workspace=workspace,
        tool_calls_used=tool_calls_used,
        terminal_smoke_completed=terminal_smoke_completed,
        compile_completed=compile_completed,
        now=now,
    )
    if checkpoint is not None:
        out["verification_checkpoint"] = checkpoint
    return out
