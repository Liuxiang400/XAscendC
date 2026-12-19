"""Shared task identity and persistent deadline for Kernel-bench entrypoints."""

from __future__ import annotations

import fcntl
import json
import math
import time
from pathlib import Path

from cannbench_adapter.fsutil import atomic_write_json


def normalize_round(round_tag: str | None) -> str | None:
    tag = str(round_tag or "").strip()
    if not tag:
        return None
    if not all(character.isalnum() or character in ("_", "-", ".") for character in tag):
        raise ValueError(f"invalid --round tag: {round_tag!r}")
    return tag


def artifact_condition_dir(condition: str, round_tag: str | None) -> str:
    tag = normalize_round(round_tag)
    return f"{condition}__{tag}" if tag else condition


def budget_state_path(root: Path, condition: str, operator: str, round_tag: str | None) -> Path:
    return root / "artifacts/kernelbench_budgets" / artifact_condition_dir(condition, round_tag) / f"{operator}.json"


def read_budget_state(path: Path, identity: dict[str, str]) -> dict | None:
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"kernel-bench budget state is unreadable: {path}") from exc
    if (not isinstance(state, dict) or state.get("schema_version") != 1
            or any(state.get(key) != value for key, value in identity.items())):
        raise RuntimeError(f"kernel-bench budget state identity differs: {path}; use a new round")
    try:
        seconds, started = float(state["run_budget_seconds"]), float(state["started_unix"])
        deadline = state["deadline_unix"]
        expected = started + seconds if seconds > 0 else None
        if not math.isfinite(seconds) or seconds < 0 or not math.isfinite(started) or deadline != expected:
            raise ValueError("invalid deadline")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"kernel-bench budget state is invalid: {path}") from exc
    return state


def write_budget_state(path: Path, state: dict) -> None:
    atomic_write_json(path, state, durable=True)


def load_task_budget(
    root: Path, condition: str, operator: str, round_tag: str | None,
    budget_seconds: float, *, expected_deadline: float | None = None,
) -> tuple[Path, dict]:
    """Create once, then preserve this task's deadline, including terminal state.

    A batch passes its deadline only as an assertion against the same persisted
    state. New work uses a new round; neither missing results nor rerun flags
    grant another budget to an existing task.
    """
    budget_seconds = float(budget_seconds)
    if not math.isfinite(budget_seconds) or budget_seconds < 0:
        raise ValueError("run_budget_seconds must be finite and nonnegative")
    identity = {"condition": condition, "operator": operator, "round": normalize_round(round_tag) or ""}
    path = budget_state_path(root, condition, operator, round_tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = read_budget_state(path, identity)
        if state is None:
            result = root / "artifacts/results" / artifact_condition_dir(condition, round_tag) / f"{operator}.json"
            if result.exists() or expected_deadline is not None:
                raise RuntimeError("existing Kernel-bench task has no budget state; use a new round")
            started = time.time()
            state = {
                "schema_version": 1, **identity,
                "run_budget_seconds": float(budget_seconds), "started_unix": started,
                "deadline_unix": started + budget_seconds if budget_seconds > 0 else None,
                "status": "running",
            }
            write_budget_state(path, state)
        if float(state["run_budget_seconds"]) != float(budget_seconds):
            raise ValueError("cannot change run_budget_seconds for an existing Kernel-bench task; use a new round")
        if expected_deadline is not None and state["deadline_unix"] != float(expected_deadline):
            raise ValueError("caller deadline differs from the persisted Kernel-bench task deadline")
        return path, state
