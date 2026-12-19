"""Posthoc facts remain separately attributable and cannot rewrite search state."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.source_archive import pack_source, archive_files, tree_digest
from control_plane.memory.failure_notes import render_published_record
from scripts.publish_posthoc import publish


class PublishPosthocTests(unittest.TestCase):
    def test_verified_measurement_is_separate_idempotent_and_source_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "softmax"
            post = root / "posthoc"
            memory_root = root / "skillbook"
            memory_root.mkdir()
            source = root / "source"
            source.mkdir()
            (source / "kernel.cpp").write_text("void kernel() {}")
            data = pack_source(source)
            digest = hashlib.sha256(data).hexdigest()
            (run / "sources").mkdir(parents=True)
            (run / "sources" / digest).write_bytes(data)
            tree = tree_digest(archive_files(data, digest))
            node = {
                "node_id": "node-000006",
                "status": "CORRECT_PERF_PARTIAL",
                "source_sha256": digest,
                "speedup": None,
            }
            cp = run / "checkpoints/latest.json"
            atomic_write_json(cp, {"nodes": [node]})
            oldmanifest = run / "old-manifest.json"
            atomic_write_json(oldmanifest, {"task_sha256": "task-v1"})
            atomic_write_json(
                run / "evaluations/reports" / digest[:16] / "adapter_result.json",
                {
                    "operator": "Softmax",
                    "total_cases": 1,
                    "evaluation_manifest": str(oldmanifest),
                },
            )
            original = {
                "run_id": "softmax",
                "candidate_id": "node-000006",
                "operator": "Softmax",
                "hardware": "910b2",
                "status": "CORRECT_PERF_PARTIAL",
                "authority": "formal_evaluator",
                "source_ref": digest,
            }
            journal = run / "experience_publication.json"
            atomic_write_json(
                journal,
                {
                    "published": {
                        "node-000006": original,
                        "trial-1": {"authority": "tool_observation_not_formal"},
                    },
                    "errors": {},
                },
            )
            post.mkdir()
            wheel = post / "fixture.whl"
            wheel.write_bytes(b"wheel")
            manifest = post / "evaluation_manifest.json"
            atomic_write_json(
                manifest,
                {
                    "task_sha256": "task-v1",
                    "source_tree_sha256": tree,
                    "wheel": "fixture.whl",
                    "wheel_sha256": hashlib.sha256(b"wheel").hexdigest(),
                },
            )
            final = post / "final.json"
            atomic_write_json(
                final,
                {
                    "total_cases": 1,
                    "passed_cases": 1,
                    "setup_info": {"environment": {"npu": "Ascend910B2 × 1"}},
                    "operators": [
                        {
                            "cases": [
                                {
                                    "case_id": "level2/softmax_1",
                                    "status": "success",
                                    "accuracy": {"passed": True},
                                    "baseline_perf_us": 10,
                                    "elapsed_us": 20,
                                }
                            ]
                        }
                    ],
                },
            )
            raw = {
                "operator": "Softmax",
                "correctness_passed": True,
                "performance_completed": True,
                "compile_success": True,
                "final_passed": True,
                "score_eligible": True,
                "total_cases": 1,
                "passed_cases": 1,
                "reports": {"final": str(final)},
                "evaluation_run_id": "test-evaluation",
                "evaluation_manifest": str(manifest),
            }
            result = post / "result.json"
            atomic_write_json(
                result,
                {
                    "kind": "posthoc_formal_evaluation",
                    "elapsed_seconds": 100,
                    "adapter_result": raw,
                },
            )
            atomic_write_json(
                post / "manifest.json",
                {
                    "kind": "posthoc_formal_evaluation",
                    "origin_run": str(run),
                    "node_id": "node-000006",
                    "source_archive_sha256": digest,
                    "source_tree_sha256": tree,
                },
            )
            config = root / "config.json"
            atomic_write_json(
                config,
                {
                    "cannbench": {"hardware": "910b2"},
                    "memory": {"skillbook": {"memory_root": str(memory_root)}},
                },
            )
            before = cp.read_bytes()
            first = publish(config, run, "node-000006", result, apply=True)
            self.assertEqual(first["record"]["speedup_vs_official"], 0.5)
            self.assertIn("measurement_kind=posthoc", render_published_record(first["record"]))
            publish(config, run, "node-000006", result, apply=True)
            self.assertEqual(cp.read_bytes(), before)
            self.assertEqual(
                json.loads(journal.read_text())["published"]["node-000006"], original
            )
            skills = json.loads((memory_root / "skills.json").read_text())["skills"]
            self.assertGreaterEqual(len(skills), 1)
            wheel.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "wheel digest"):
                publish(config, run, "node-000006", result, apply=True)


if __name__ == "__main__":
    unittest.main()
