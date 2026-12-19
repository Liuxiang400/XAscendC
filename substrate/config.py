"""Agent backend selection shared by every evaluation stack."""
from __future__ import annotations

from typing import Any

SUPPORTED_AGENT_BACKENDS = {"claude_code", "codex"}


def agent_backend(config: dict[str, Any]) -> str:
    """Return the canonical agent backend selected by the experiment config."""
    raw = str(config.get("agent", {}).get("backend", "claude_code")).strip().lower()
    aliases = {
        "claude": "claude_code",
        "claude-code": "claude_code",
        "claude_code": "claude_code",
        "codex": "codex",
    }
    backend = aliases.get(raw)
    if backend not in SUPPORTED_AGENT_BACKENDS:
        choices = ", ".join(sorted(SUPPORTED_AGENT_BACKENDS))
        raise ValueError(f"unsupported agent backend {raw!r}; choose one of: {choices}")
    return backend


__all__ = ["SUPPORTED_AGENT_BACKENDS", "agent_backend"]
