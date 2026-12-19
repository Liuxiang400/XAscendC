"""Cross-run experience backends and in-run search memory."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ExperiencePublisher": ("control_plane.memory.skillbook", "ExperiencePublisher"),
    "SearchMemory": ("control_plane.memory.search_memory", "SearchMemory"),
    "SkillbookConfig": ("control_plane.memory.skillbook", "SkillbookConfig"),
    "configured_skillbook": ("control_plane.memory.skillbook", "configured_skillbook"),
    "enable_skillbook": ("control_plane.memory.skillbook", "enable_skillbook"),
    "reject_memory_reme": ("control_plane.memory.skillbook", "reject_memory_reme"),
    "skillbook_configured": ("control_plane.memory.skillbook", "skillbook_configured"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
