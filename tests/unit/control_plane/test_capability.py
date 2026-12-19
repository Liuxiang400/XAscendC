"""Capability descriptions remain advisory, bounded and source-bound."""
import json
from pathlib import Path
import tempfile
import unittest

from control_plane.memory.capability import (
    bind_capability,
    capability_cache_path,
    extract_capability,
    load_capability,
    normalize_capability,
    render_capability,
    save_capability,
)
from control_plane.memory.failure_notes import (
    failure_signature,
    negative_lessons,
    render_published_record,
)
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig


DESCRIPTION = {
    "capability": "Tiled matrix contraction with GM/ND operands",
    "applicability": "910b2; source implementation's dtype and layout contracts",
    "key_steps": ["Static tiling and tail handling", "Matmul lifecycle and host launch"],
}


class CapabilityTests(unittest.TestCase):
    def test_explicit_final_summary_required_and_values_are_bounded(self):
        summary = "Implemented source.\nCAPABILITY_JSON:\n" + json.dumps(DESCRIPTION)
        value = extract_capability(summary, "source-a")
        self.assertEqual(normalize_capability(value), DESCRIPTION)
        self.assertEqual(value["source_ref"], "source-a")
        self.assertIsNone(extract_capability("I intend to implement Cube", "source-a"))
        self.assertIsNone(extract_capability("CAPABILITY_JSON: {unfinished", "source-a"))
        self.assertIsNone(extract_capability(summary, ""))
        self.assertIsNone(normalize_capability({**DESCRIPTION, "key_steps": ["x" * 181]}))

    def test_cache_reuses_exact_input_and_rejects_other_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            value = bind_capability(DESCRIPTION, "source-a", input_text="frozen source/task")
            save_capability(root, value)
            path = capability_cache_path(root, "source-a")
            before = path.stat().st_mtime_ns
            save_capability(root, value)
            self.assertEqual(before, path.stat().st_mtime_ns)
            self.assertEqual(load_capability(root, "source-a"), value)
            path.write_text(json.dumps({**value, "source_ref": "different-source"}))
            self.assertIsNone(load_capability(root, "source-a"))

    def test_description_never_upgrades_failed_outcome_or_moves_between_sources(self):
        description = bind_capability(DESCRIPTION, "source-a")
        record = {"run_id": "run", "candidate_id": "node-1", "status": "COMPILE_ERROR",
                  "operator": "Matmul", "hardware": "910b2", "source_ref": "source-a",
                  "authority": "formal_evaluator", "compile_success": False,
                  "capability_description": description}
        text = render_published_record(record, budget=6000)
        self.assertIn("Attempted capability", text)
        self.assertIn("not establish full correctness", text)
        self.assertIn("agent description; unverified", text)
        self.assertIn("compile_success=False", text)
        self.assertEqual(render_capability({**record, "source_ref": "source-b"}), "")

    def test_claim_rendering_drops_duplicated_capability_json(self):
        claim = "Implemented final source.\nCAPABILITY_JSON:\n" + json.dumps(DESCRIPTION)
        description = bind_capability(DESCRIPTION, "source-a")
        base = {"run_id": "run", "candidate_id": "node-1", "operator": "Matmul",
                "hardware": "910b2", "source_ref": "source-a", "authority": "formal_evaluator",
                "agent_claim": claim, "capability_description": description,
                "correctness_passed_cases": 20, "correctness_total_cases": 20}
        success = render_published_record({**base, "status": "SUCCESS"}, budget=6000)
        self.assertIn("Implemented final source.", success)
        self.assertNotIn("CAPABILITY_JSON", success)
        self.assertEqual(success.count("Capability: Tiled matrix"), 1)
        failed = {**base, "status": "COMPILE_ERROR", "compile_success": False}
        lessons = negative_lessons(failed, failure_signature(failed))
        self.assertFalse(any("CAPABILITY_JSON" in lesson["text"] for lesson in lessons))

    def test_publication_tracks_result_updates_and_restart_without_bloating_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "library"
            shared.mkdir()
            settings = SkillbookConfig.parse({"memory_root": str(shared)})
            publisher = ExperiencePublisher(settings, root, "Matmul", "910b2")
            record = {"authority": "formal_evaluator", "status": "CORRECT_PERF_PARTIAL",
                      "source_ref": "source-a", "parent_id": "node-000000", "observed_step_ratio": None,
                      "operator": "Matmul", "hardware": "910b2",
                      "agent_claim": "Implemented final source.\nCAPABILITY_JSON:\n" + json.dumps(DESCRIPTION)}
            publisher._publish("node-000001", record)
            publisher._publish("node-000001", record)
            self.assertEqual(len(publisher.store._read_skills()), 1)
            resumed = ExperiencePublisher(settings, root, "Matmul", "910b2")
            resumed._publish("node-000001", {**record, "agent_claim": "",
                                               "status": "SUCCESS", "speedup_vs_official": 0.5})
            published = resumed.state["published"]["node-000001"]
            self.assertEqual(published["speedup_vs_official"], 0.5)
            self.assertEqual(published["status"], "SUCCESS")
            self.assertNotIn("source_excerpt", published)


if __name__ == "__main__":
    unittest.main()
