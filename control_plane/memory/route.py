"""Select a memory route without knowing which evaluation stack is calling.

Evaluation stacks attach the returned MCP server and tool names, then pass a
formal result to the matching extract function. They do not import a store.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

EXPERIENCE_MCP_TOOL = "mcp__experience__recall_experience"
EXPERIENCE_SOURCE_MCP_TOOL = "mcp__experience__read_experience_source"
EXPERIENCE_MCP_TOOLS = (EXPERIENCE_MCP_TOOL, EXPERIENCE_SOURCE_MCP_TOOL)

_COMPILE_SUCCEEDED = frozenset({
    "SUCCESS",
    "CORRECT_PERF_PARTIAL",
    "INCORRECT",
    "RUNTIME_ERROR",
})


def memory_backend(config: Mapping[str, Any]) -> str:
    """Return the configured route. An omitted backend selects Skillbook."""
    backend = str((config.get("memory") or {}).get("backend") or "skillbook")
    if backend not in {"canonical", "skillbook"}:
        raise ValueError("memory.backend must be canonical or skillbook")
    return backend


def memory_enabled(config: Mapping[str, Any], condition: str) -> bool:
    return bool((config.get("conditions") or {}).get(condition, {}).get("memory"))


def memory_tool_names(config: Mapping[str, Any], condition: str) -> tuple[str, ...]:
    """Tool names for the selected route. Empty when the condition disables memory."""
    if not memory_enabled(config, condition):
        return ()
    if memory_backend(config) == "skillbook":
        raw = (config.get("memory") or {}).get("skillbook") or {}
        if isinstance(raw, Mapping):
            source_calls = int(raw.get("max_source_calls", 4))
            decoupled = bool(raw.get("decoupled_source_quotas", True))
            t1_calls = int(raw.get("tier1_max_source_calls", 1))
            t2_calls = int(raw.get("tier2_max_source_calls", 4))
            if source_calls <= 0 or (decoupled and (t1_calls + t2_calls) <= 0):
                return (EXPERIENCE_MCP_TOOL,)
        return (EXPERIENCE_MCP_TOOL, EXPERIENCE_SOURCE_MCP_TOOL)
    return ("mcp__memory__memory_read", "mcp__memory__memory_write")


def canonical_mcp_server(
    *,
    python: str,
    run_id: str,
    operator: str,
    category: str,
    config_path: str,
    memory_root: Path,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """MCP server table entry for the canonical read/write route."""
    return {
        "command": python,
        "args": [
            str(Path(__file__).resolve().parents[2] / "tool_services" / "memory_server.py"),
            "--run-id",
            run_id,
            "--op",
            operator,
            "--category",
            category,
            "--memory-root",
            str(memory_root),
            "--config",
            str(config_path),
        ],
        "env": dict(env),
        "required": True,
        "startup_timeout_sec": 30,
        "tool_timeout_sec": 60,
        "default_tools_approval_mode": "auto",
        "enabled_tools": ["memory_read", "memory_write"],
    }


def finalize_canonical(
    *,
    memory_root: Path,
    run_id: str,
    operator: str,
    category: str,
    config: Mapping[str, Any],
    commit: bool,
    reason: str,
) -> dict[str, Any]:
    """Commit or discard pending canonical writes. The only production finalize."""
    from tool_services.memory_store import MemoryStore

    store = MemoryStore(Path(memory_root), run_id, operator, category, dict(config))
    return store.finalize(bool(commit), reason)


def canonical_commit_from_nodes(nodes: list[Mapping[str, Any]]) -> bool:
    """True when any formal node compiled, which is the MCTS form of the compile gate."""
    for node in nodes:
        if node.get("compile_success") is True:
            return True
        raw = node.get("raw_result") or {}
        if isinstance(raw, Mapping) and raw.get("compile_success") is True:
            return True
        if str(node.get("status") or "") in _COMPILE_SUCCEEDED:
            return True
    return False
