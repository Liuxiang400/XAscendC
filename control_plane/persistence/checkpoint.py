"""Checkpoint serialization for crash-safe resume."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from cannbench_adapter.fsutil import atomic_write_json, read_json

import dataclasses
from typing import Any, Dict

if TYPE_CHECKING:  # pragma: no cover - avoid a persistence -> controllers import cycle
    from control_plane.controllers.mcts.tree import SearchNode


CHECKPOINT_SCHEMA_VERSION = 3


def node_to_dict(node: "SearchNode") -> Dict[str, Any]:
    return dataclasses.asdict(node)


def node_from_dict(payload: Dict[str, Any]) -> "SearchNode":
    from control_plane.controllers.mcts.tree import SearchNode

    # Checkpoints written before a node field was removed must still resume.
    fields = {field.name for field in dataclasses.fields(SearchNode)}
    return SearchNode(**{key: value for key, value in payload.items() if key in fields})


def apply_root_state(root: "SearchNode", payload: Dict[str, Any]) -> None:
    """Overwrite ROOT's fields from a checkpoint payload in place."""
    for key, value in payload.items():
        setattr(root, key, value)


dict_to_node = node_from_dict


@dataclass
class CheckpointStore:
    """Manages atomic save and load of run checkpoints."""

    checkpoint_dir: Path

    def __post_init__(self) -> None:
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_path(self, name: str = "latest.json") -> Path:
        return self.checkpoint_dir / name

    def save(self, payload: Dict[str, Any], name: str = "latest.json") -> Path:
        target = self.checkpoint_path(name)
        atomic_write_json(target, payload)
        return target

    def load(self, name: str = "latest.json") -> Optional[Dict[str, Any]]:
        target = self.checkpoint_path(name)
        if not target.is_file():
            return None
        return read_json(target)


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointStore",
    "apply_root_state",
    "dict_to_node",
    "node_from_dict",
    "node_to_dict",
]
