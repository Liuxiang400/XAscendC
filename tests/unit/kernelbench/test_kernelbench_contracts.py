"""Behavior contracts for the selected LLM4AscendC quick-mode tasks."""

import json
from pathlib import Path
import tempfile
import unittest

from kernelbench_eval.generate_eval_manifests import generate
from kernelbench_eval.eval_core.manifest import load_manifest
from kernelbench_eval.services.evaluator import summarize_result
from kernelbench_eval.submission_format import REQUIRED, validate_submission

ROOT = Path(__file__).resolve().parents[3]


class KernelbenchContractsTests(unittest.TestCase):
    def test_generated_manifests_match_the_selected_tasks(self):
        selected = json.loads(
            (ROOT / "kernelbench_eval/config/operators.json").read_text()
        )
        with tempfile.TemporaryDirectory() as temp:
            actual = {
                path.stem: load_manifest(path)["version"]
                for path in generate(Path(temp))
            }
            self.assertEqual(actual, {row["name"]: 1 for row in selected})

    def test_embedded_task_sources_match_their_recorded_hashes(self):
        import hashlib
        from unittest.mock import patch
        from kernelbench_eval import import_task_specs as importer

        row = {"id": 1, "name": "example", "type": "unit", "difficulty": "basic"}
        with tempfile.TemporaryDirectory() as temp, patch.object(importer, "OUT", Path(temp)):
            with self.assertRaisesRegex(RuntimeError, "user-supplied"):
                importer.verify_embedded([row])
            source = "fixture source"
            spec = {**row, "reference": {"python_source": source, "sha256": hashlib.sha256(source.encode()).hexdigest()}}
            (Path(temp) / "01_example.json").write_text(json.dumps(spec))
            self.assertEqual(importer.verify_embedded([row]), 0)
            spec["reference"]["python_source"] = "modified"
            (Path(temp) / "01_example.json").write_text(json.dumps(spec))
            with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
                importer.verify_embedded([row])

    def test_submission_format_gate_accepts_exactly_six_and_rejects_extra(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            valid = root / "valid.txt"
            valid.write_text(
                "\n".join(f"{name} = {('source for ' + name)!r}" for name in REQUIRED)
            )
            extra = root / "extra.txt"
            extra.write_text(
                "\n".join(f"{name} = 'source'" for name in REQUIRED)
                + "\nextra = 'source'\n"
            )
            with self.subTest("exactly six source assignments"):
                self.assertTrue(validate_submission(valid)["valid"])
            with self.subTest("extra assignment"):
                self.assertEqual(
                    validate_submission(extra)["message"],
                    "unexpected top-level assignment: extra",
                )

    def test_error_summary_selects_real_diagnostics(self):
        error = "/tmp/op.cpp:64:40: error: invalid AscendC member"
        with self.subTest("deduplicates repeated compiler errors"):
            self.assertEqual(
                summarize_result({"error": error + "\n" + error}).count(error), 1
            )
        errors = [
            "/tmp/op.cpp:64:40: error: invalid member",
            "IndexError: list index out of range",
            "mv: cannot stat 'binary'",
        ]
        with self.subTest("keeps compiler and runtime causes"):
            summary = summarize_result({"error": "\n".join(errors)})
            self.assertEqual([item for item in errors if item in summary], errors)

    def test_error_summary_obeys_the_character_limit(self):
        error = "\n".join(
            f"/tmp/op.cpp:{i}:1: error: diagnostic {i} " + "x" * 200 for i in range(40)
        )
        self.assertLessEqual(
            len(summarize_result({"error": error}, max_lines=5, max_chars=500)), 500
        )
