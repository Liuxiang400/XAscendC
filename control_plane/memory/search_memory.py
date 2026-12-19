"""Single-run, append-only Search Memory.

Distinct from the cross-run ``MemoryStore``: this store lives inside one
search, keeps five entry kinds, and never sees UCT scores, visits or other
branches' rewards.  Excerpts are branch-scoped -- a request expanding below
one node only sees entries recorded on that node's ancestor path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

MEMORY_KINDS = frozenset(
    {
        "search_findings",
        "errors_and_corrections",
        "successful_patterns",
        "key_files",
        "learnings",
    }
)

MAX_TEXT_CHARS = 1000
MAX_EXCERPT_ENTRIES = 24
MAX_EXCERPT_CHARS = 2000
ROOT_NODE_ID = "node-000000"


@dataclass(frozen=True)
class MemoryEntry:
    sequence: int
    iteration: int
    node_id: str
    kind: str
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sequence": self.sequence,
            "iteration": self.iteration,
            "node_id": self.node_id,
            "kind": self.kind,
            "text": self.text,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "MemoryEntry":
        return MemoryEntry(
            sequence=int(payload["sequence"]),
            iteration=int(payload["iteration"]),
            node_id=str(payload["node_id"]),
            kind=str(payload["kind"]),
            text=str(payload["text"]),
        )


class SearchMemory:
    """Append-only entry log with branch-scoped excerpts."""

    def __init__(self) -> None:
        self._entries: List[MemoryEntry] = []
        self._next_sequence = 1

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> List[MemoryEntry]:
        return list(self._entries)

    def add(
        self, iteration: int, node_id: str, kind: str, text: str
    ) -> Optional[MemoryEntry]:
        """Append one validated entry; invalid input is dropped silently."""
        kind = str(kind or "").strip()
        text = str(text or "").strip()
        if kind not in MEMORY_KINDS or not text:
            return None
        entry = MemoryEntry(
            sequence=self._next_sequence,
            iteration=int(iteration),
            node_id=str(node_id),
            kind=kind,
            text=text[:MAX_TEXT_CHARS],
        )
        self._entries.append(entry)
        self._next_sequence += 1
        return entry

    def add_root(self, text: str, kind: str = "learnings") -> Optional[MemoryEntry]:
        """Seed an advisory entry visible to every branch in this run."""
        return self.add(0, ROOT_NODE_ID, kind, text)

    def entries_for_branch(self, tree, node_id: str) -> List[MemoryEntry]:
        """Entries owned by the node's ancestor path, oldest first."""
        branch = set()
        current_id: Optional[str] = node_id
        while current_id is not None:
            branch.add(current_id)
            node = tree.get(current_id)
            current_id = node.parent_id
        return [entry for entry in self._entries if entry.node_id in branch]

    def excerpt(
        self,
        tree,
        node_id: str,
        max_entries: int = MAX_EXCERPT_ENTRIES,
        max_chars: int = MAX_EXCERPT_CHARS,
    ) -> str:
        """Branch-scoped excerpt; most recent entries win the budget."""
        if max_entries <= 0 or max_chars <= 0:
            return ""
        lines, size = [], 0
        for entry in reversed(self.entries_for_branch(tree, node_id)[-max_entries:]):
            line = f"- [{entry.kind}] {entry.text}"
            if size + len(line) + bool(lines) > max_chars:
                continue
            lines.append(line)
            size += len(line) + (len(lines) > 1)
        return "\n".join(reversed(lines))

    def to_list(self) -> List[Dict[str, Any]]:
        return [entry.to_dict() for entry in self._entries]

    def extend_from_list(self, payloads: List[Mapping[str, Any]]) -> None:
        """Restore entries (checkpoint/replay); keeps sequence monotonic."""
        for payload in payloads:
            entry = MemoryEntry.from_dict(payload)
            self._entries.append(entry)
            self._next_sequence = max(self._next_sequence, entry.sequence + 1)
