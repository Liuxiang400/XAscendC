"""Maintenance shares run ownership and derives task identity from evidence."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.source_archive import pack_source
from control_plane.persistence.lifecycle import run_lifecycle
from control_plane.persistence.run_store import RunStore
from scripts.reconcile_reme_run import reconcile


class ReconcileRunTests(unittest.TestCase):
    def test_active_run_is_rejected_then_softmax_is_published_without_relabeling(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "softmax"
            memory_root = Path(tmp) / "skillbook"
            memory_root.mkdir()
            store = RunStore(run)
            source = Path(tmp) / "submission"
            source.mkdir()
            (source / "kernel.cpp").write_text("void softmax() {}\n")
            data = pack_source(source)
            digest = hashlib.sha256(data).hexdigest()
            store.save_source(data)
            store.write_checkpoint(
                {
                    "nodes": [
                        {
                            "node_id": "node-000001",
                            "parent_id": "node-000000",
                            "status": "SUCCESS",
                            "source_sha256": digest,
                            "speedup": 0.5,
                        }
                    ]
                }
            )
            report = run / "evaluations/reports" / digest[:16] / "adapter_result.json"
            atomic_write_json(report, {"operator": "Softmax", "compile_success": True})
            config = Path(tmp) / "config.json"
            atomic_write_json(
                config,
                {
                    "memory": {
                        "skillbook": {
                            "memory_root": str(memory_root),
                            "source_run_dirs": [],
                        }
                    },
                    "cannbench": {"hardware": "910b2"},
                },
            )
            before = store.checkpoint_path.read_bytes()
            with run_lifecycle(store):
                with self.assertRaisesRegex(RuntimeError, "active owner"):
                    reconcile(config, run, {"node-000001"}, apply=True)
            reconcile(config, run, {"node-000001"}, apply=True)
            payload = json.loads((memory_root / "skills.json").read_text())
            skills = payload["skills"]
            self.assertTrue(skills)
            for sid, entry in skills.items():
                self.assertEqual(entry.get("operator"), "Softmax")
                self.assertEqual(entry.get("compute_pattern"), "normalization")
            self.assertEqual(store.checkpoint_path.read_bytes(), before)
            atomic_write_json(run / "result.json", {"operator": "Conv2D", "hardware": "910b2"})
            with self.assertRaisesRegex(ValueError, "disagree"):
                reconcile(config, run, {"node-000001"}, apply=True)


if __name__ == "__main__":
    unittest.main()
