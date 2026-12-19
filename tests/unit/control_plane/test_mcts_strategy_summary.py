"""Strategy-summary hygiene tests.

The persistent cross-run store must only ever receive curated summaries,
never the agent's chain-of-thought narration (qwen3.8 ends sessions with
first-person editing narration that once leaked into canonical.jsonl).
"""

from __future__ import annotations

import unittest

from control_plane.services.memory import DeterministicMemoryAgent
from control_plane.context.candidate_prompts import extract_summary_section


FINAL_MESSAGE = (
    "I'll start by examining the task material.\n\n"
    "Now let me look at the plugin/launch side to confirm nothing else\n"
    "needs to change, then write the patch.\n\n"
    "SUMMARY:\n"
    "Row-block owned UB private bins with a single hardware atomic drain.\n"
    "int32 uses a direct-writer mode; int64 falls back to segment ownership."
)

NARRATION_ONLY = (
    "Now let me look at the plugin/launch side to confirm nothing else\n"
    "needs to change, then write the patch.\n\n"
    "Let me do a final verification pass over the two edited kernels."
)


class ExtractSummarySectionTest(unittest.TestCase):
    def test_extracts_only_the_summary_section(self):
        with self.subTest("returns_text_after_marker"):
            section = extract_summary_section(FINAL_MESSAGE)
            self.assertTrue(section.startswith("Row-block owned UB private bins"))
            self.assertNotIn("Now let me", section)
            self.assertNotIn("plugin/launch", section)

        with self.subTest("returns_empty_without_marker"):
            self.assertEqual(extract_summary_section(NARRATION_ONLY), "")
            self.assertEqual(extract_summary_section(""), "")
            self.assertEqual(extract_summary_section(None), "")

    def test_last_marker_wins(self):
        text = "SUMMARY: stale draft\n\nbody\n\nSUMMARY: final version"
        self.assertEqual(extract_summary_section(text), "final version")

    def test_cap(self):
        text = "SUMMARY: " + "x" * 5000
        self.assertEqual(len(extract_summary_section(text, cap=200)), 200)


class DeterministicMemoryAgentTest(unittest.TestCase):
    def setUp(self):
        self.agent = DeterministicMemoryAgent()

    def _kinds(self, node):
        items = self.agent.propose({"iteration": 3, "node": node, "analysis": None})
        return {item["kind"]: item["text"] for item in items}

    def test_partial_performance_does_not_infer_algorithmic_cause(self):
        text = self._kinds({
            "node_id": "node-000024", "status": "CORRECT_PERF_PARTIAL",
            "performance_status": "budget_exhausted", "source_sha256": "abc",
            "observed_cases": [{"case_number": 1, "elapsed_us": 10.0}],
        })["search_findings"]
        self.assertIn("formal correctness passed", text)
        self.assertIn("budget_exhausted", text)
        self.assertIn("case 1 at 10.0 us", text)
        self.assertIn("before drawing conclusions", text)
        self.assertNotIn("asymptotically", text)
        self.assertNotIn("replan rather than", text)

    def test_uses_strategy_summary_when_present(self):
        node = {
            "node_id": "node-000024",
            "status": "SUCCESS",
            "generation_mode": "optimize",
            "speedup": 0.805,
            "architecture_family": "family-B",
            "strategy_summary": "Row-block owned UB private bins.",
        }
        self.assertIn(
            "Row-block owned UB private bins.", self._kinds(node)["successful_patterns"]
        )
        self.assertIn("mechanism unverified", self._kinds(node)["successful_patterns"])

    def test_synthesizes_from_structured_fields_when_summary_missing(self):
        node = {
            "node_id": "node-000024",
            "status": "SUCCESS",
            "generation_mode": "optimize",
            "speedup": 0.805,
            "architecture_family": "family-B-row-owned-ub-bins",
            "strategy_summary": "",
        }
        text = self._kinds(node)["successful_patterns"]
        self.assertIn("optimize candidate node-000024 passed", text)
        self.assertIn("architecture family-B-row-owned-ub-bins", text)
        self.assertIn("speedup 0.805", text)
        self.assertIn("no SUMMARY paragraph", text)


if __name__ == "__main__":
    unittest.main()
