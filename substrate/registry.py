"""Backend registry.

New backends register a factory here; controller, MCTS loop and roles never
import a concrete backend module directly.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from substrate.base import LLMBackend
from substrate.config import agent_backend

BackendFactory = Callable[[Dict[str, Any]], LLMBackend]


class BackendRegistry:
    def __init__(self) -> None:
        self._factories: Dict[str, BackendFactory] = {}

    def register(self, kind: str, factory: BackendFactory) -> None:
        kind = str(kind).strip().lower()
        if not kind:
            raise ValueError("backend kind must be non-empty")
        self._factories[kind] = factory

    def kinds(self) -> list:
        return sorted(self._factories)

    def create(self, kind: str, config: Dict[str, Any]) -> LLMBackend:
        kind = str(kind).strip().lower()
        factory = self._factories.get(kind)
        if factory is None:
            choices = ", ".join(self.kinds())
            raise KeyError(f"unknown backend kind {kind!r}; registered: {choices}")
        return factory(config)


def _build_default_registry() -> BackendRegistry:
    from substrate.claude_code import ClaudeCodeCliBackend
    from substrate.codex import CodexCliBackend

    registry = BackendRegistry()
    registry.register("claude_code", ClaudeCodeCliBackend)
    registry.register("codex", CodexCliBackend)
    return registry


default_registry = _build_default_registry()


def register_backend(kind: str, factory: BackendFactory) -> None:
    """Module-level convenience for extending the default registry."""
    default_registry.register(kind, factory)


BACKEND_KIND_ALIASES = {
    "claude_code_cli": "claude_code",
    "claude_code": "claude_code",
    "claude": "claude_code",
    "codex_cli": "codex",
    "codex": "codex",
}


def role_backend(config: Dict[str, Any], role: str):
    """Resolve (backend_kind, backend_config) for one role from config.

    Roles are plain references into the ``backends`` table; the unified
    planner and the programmer resolve through the same code path.
    """
    roles = config.get("roles") or {}
    backends = config.get("backends") or {}
    entry = roles.get(role) or {}
    backend_ref = entry.get("backend")
    spec = backends.get(str(backend_ref or "")) or {}
    raw_kind = spec.get("kind") or entry.get("kind") or agent_backend(config)
    kind = BACKEND_KIND_ALIASES.get(str(raw_kind).strip().lower())
    if kind is None:
        raise ValueError(f"unsupported backend kind {raw_kind!r} for role {role!r}")
    agent = dict(config["agent"])
    for key in ("model", "effort", "session_timeout_seconds", "permission_mode", "env"):
        if key in spec:
            agent[key] = spec[key]
    agent["backend"] = kind
    return kind, {"agent": agent, "experiment": dict(config.get("experiment") or {})}


__all__ = ["BACKEND_KIND_ALIASES", "BackendFactory", "BackendRegistry", "default_registry", "register_backend", "role_backend"]
