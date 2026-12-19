"""Memory route selection is independent of the evaluation stack."""
from __future__ import annotations

import unittest

from control_plane.memory.route import (
    canonical_commit_from_nodes,
    memory_backend,
    memory_tool_names,
)


class MemoryRouteTests(unittest.TestCase):
    def test_disabled_condition_attaches_nothing(self) -> None:
        config = {"conditions": {"baseline": {"memory": False}}, "memory": {}}
        self.assertEqual(memory_tool_names(config, "baseline"), ())

    def test_default_backend_is_skillbook(self) -> None:
        config = {"conditions": {"full": {"memory": True}}}
        self.assertEqual(memory_backend(config), "skillbook")
        self.assertEqual(
            memory_tool_names(config, "full"),
            ("mcp__experience__recall_experience", "mcp__experience__read_experience_source"),
        )

    def test_skillbook_backend_does_not_emit_canonical_tools(self) -> None:
        config = {
            "conditions": {"full": {"memory": True}},
            "memory": {"backend": "skillbook", "skillbook": {"max_source_calls": 0}},
        }
        names = memory_tool_names(config, "full")
        self.assertEqual(names, ("mcp__experience__recall_experience",))
        self.assertFalse(any("memory_read" in name or "memory_write" in name for name in names))

    def test_mcts_compile_gate_uses_formal_status(self) -> None:
        self.assertFalse(canonical_commit_from_nodes([{"status": "COMPILE_ERROR"}]))
        self.assertTrue(canonical_commit_from_nodes([{"status": "SUCCESS"}]))


if __name__ == "__main__":
    unittest.main()
