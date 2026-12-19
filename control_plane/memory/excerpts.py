"""Planner-facing Search Memory excerpts."""
from __future__ import annotations

from control_plane.memory.search_memory import SearchMemory


def _planner_memory_excerpt(search_memory: SearchMemory, cap_chars: int = 4000) -> str:
    """Compact cross-run experience excerpt for the portfolio planner."""
    lines = []
    try:
        entries = search_memory.to_list() or []
    except Exception:
        return ""
    for entry in entries[:20]:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        kind = str(entry.get("kind") or "").strip()
        lines.append(f"- [{kind}] {text[:400]}")
    return "\n".join(lines)[:cap_chars]
