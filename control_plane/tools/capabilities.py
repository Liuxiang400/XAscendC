"""Resolves session tool capabilities and allow-lists consistently across prompts and MCP configs."""
from __future__ import annotations

from control_plane.configuration import condition_config
from control_plane.memory.route import memory_tool_names

def source_query_enabled(config):
    enabled = (config.get("mcts") or {}).get("source_query_enabled", True)
    if type(enabled) is not bool:
        raise ValueError("mcts.source_query_enabled must be boolean")
    return enabled


def feedback_mechanisms(config):
    """Optional feedback artifacts; validated once and never default-reading."""
    cfg = config.get('mcts') or {}
    ledger = cfg.get('mechanism_ledger_enabled', False)
    if type(ledger) is not bool:
        raise ValueError('mcts.mechanism_ledger_enabled must be boolean')
    return {
        'mechanism_ledger_enabled': ledger,
    }


def has_evaluator(config: dict, condition: str) -> bool:
    return bool(condition_config(config, condition).get("interactive_evaluator"))


def auto_profile_enabled(config: dict, condition: str) -> bool:
    """Whether the controller collects a profile before optimization planning."""
    return bool(condition_config(config, condition).get("auto_profile"))


def tracks_performance(config: dict, condition: str) -> bool:
    return bool(condition_config(config, condition).get("track_performance"))


def has_memory(config: dict, condition: str) -> bool:
    return bool(condition_config(config, condition).get("memory"))


def allowed_tools(
    config: dict,
    condition: str,
    *,
    include_memory: bool = True,
    phase: str | None = None,
    role: str = "executor",
) -> list[str]:
    if role != "executor":
        raise ValueError(f"unsupported role {role!r}")
    allowed = ["Bash", "Read", "Write", "Edit", "Glob", "Grep"]
    if config["agent"].get("allow_subagents", False):
        allowed.append("Agent")
    if has_evaluator(config, condition):
        allowed.append("mcp__cannbench_evaluator__evaluate_cannbench_submission")
    if include_memory:
        allowed.extend(memory_tool_names(config, condition))
    return allowed
