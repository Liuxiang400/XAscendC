from __future__ import annotations

import unittest
import subprocess
import sys
from pathlib import Path

from cannbench_adapter.correctness import (
    extract_correctness_evidence,
    render_correctness_feedback,
)


class CorrectnessEvidenceTest(unittest.TestCase):
    def test_exact_label_normalization_is_bounded_for_long_error_prose(self):
        from cannbench_adapter.correctness import _diagnostic_text

        self.assertEqual(
            _diagnostic_text("before|indices: ✅ (exact match);suffix exact match"),
            "before| elementwise result: see output checks;suffix raw elementwise label (see checks)",
        )
        self.assertEqual(
            _diagnostic_text("a✅ (exact match)b✅ (exact match)c"),
            " elementwise result: see output checks elementwise result: see output checksc",
        )
        root = Path(__file__).resolve().parents[3]
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                "import pathlib,sys; root=pathlib.Path(sys.argv[1]); sys.path.insert(0,str(root)); "
                "from cannbench_adapter.correctness import _diagnostic_text; "
                "assert pathlib.Path(_diagnostic_text.__code__.co_filename).resolve()==root/'cannbench_adapter/correctness.py'; "
                "text='failed indices '+ 'x'*200000; assert _diagnostic_text(text)==text",
                str(root),
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_executed_cummin_checks_do_not_turn_skipped_elementwise_into_pass(self):
        checks = {
            name: {"status": "passed"}
            for name in ("structure", "range", "gather", "prefix", "reference")
        }
        checks["elementwise"] = {"status": "skipped"}
        checks["reference"].update(mismatch_count=0, total_count=3)
        report = {
            "operators": [
                {
                    "cases": [
                        {
                            "case_id": 1,
                            "status": "success",
                            "accuracy": {
                                "output_results": [
                                    {
                                        "name": "indices",
                                        "passed": True,
                                        "checks": checks,
                                    }
                                ]
                            },
                        }
                    ]
                }
            ]
        }
        output = extract_correctness_evidence(report)["cases"][0]["outputs"][0]
        self.assertEqual(output["checks"], checks)
        self.assertNotIn("passed", output)

    def test_keeps_actionable_metrics_without_tensor_payloads(self):
        report = {
            "result_stage": "correctness",
            "total_cases": 2,
            "passed_cases": 1,
            "failed_cases": 1,
            "operators": [
                {
                    "operator": "Cummin",
                    "cases": [
                        {
                            "case_id": 7,
                            "status": "failed",
                            "failure_type": "precision_mismatch",
                            "error_msg": "NaN position mismatch",
                            "accuracy": {
                                "output_results": [
                                    {
                                        "name": "values",
                                        "dtype": "float16",
                                        "passed": False,
                                        "mismatch_count": 3,
                                        "total_count": 128,
                                        "max_abs_diff": 0.5,
                                        "threshold": 0.001,
                                        "expected": [1, 2, 3],
                                    }
                                ]
                            },
                            "shape": [4, 32],
                            "dim": 1,
                        },
                        {"case_id": 8, "status": "success"},
                    ],
                }
            ],
        }

        evidence = extract_correctness_evidence(report, failed_only=True)
        self.assertEqual(evidence["failed_cases"], 1)
        self.assertEqual(evidence["cases"][0]["case_id"], 7)
        self.assertEqual(evidence["cases"][0]["outputs"][0]["mismatch_count"], 3)
        self.assertNotIn("expected", evidence["cases"][0]["outputs"][0])
        feedback = render_correctness_feedback(evidence)
        self.assertIn("3/128", feedback)
        self.assertIn("NaN position mismatch", feedback)

    def test_actual_cummin_report_fixture_preserves_verdicts_and_skips(self):
        import json
        from pathlib import Path

        fixture = json.loads(
            (
                Path(__file__).resolve().parents[3]
                / "tests/fixtures/cummin_checks_20261004.json"
            ).read_text()
        )
        report = {
            "operators": [{"operator": "Cummin", "cases": [r["case"] for r in fixture]}]
        }
        evidence = extract_correctness_evidence(report)
        self.assertEqual([c["passed"] for c in evidence["cases"]], [False, True, False])
        for case in evidence["cases"]:
            indices = next(o for o in case["outputs"] if o["name"] == "indices")
            self.assertEqual(indices["checks"]["elementwise"]["status"], "skipped")
            self.assertEqual(indices["checks"]["gather"]["status"], "unknown")
            self.assertNotIn("passed", indices)
            self.assertNotIn("accuracy", case)
        values = next(
            o for o in evidence["cases"][0]["outputs"] if o["name"] == "values"
        )
        self.assertEqual(values["max_diff"], 1.9951171875)
        self.assertEqual(values["max_abs_diff"], 0)
        self.assertNotIn("exact match", str(evidence))

    def test_case_pass_does_not_prove_skipped_indices_or_missing_gather(self):
        report = {
            "operators": [
                {
                    "cases": [
                        {
                            "case_id": 1,
                            "status": "success",
                            "error_msg": "int64[indices]: ✅ (exact match)",
                            "accuracy": {
                                "output_results": [
                                    {
                                        "name": "indices",
                                        "dtype": "int64",
                                        "passed": True,
                                        "error_msg": "(跳过对比)",
                                        "max_diff": 0,
                                        "max_abs_diff": 0,
                                        "total_count": 0,
                                    }
                                ]
                            },
                        }
                    ]
                }
            ]
        }
        evidence = extract_correctness_evidence(report)
        case = evidence["cases"][0]
        output = case["outputs"][0]
        self.assertTrue(case["passed"])
        self.assertEqual(
            {k: v["status"] for k, v in output["checks"].items()},
            {"elementwise": "skipped", "gather": "unknown", "range": "unknown"},
        )
        for key in ("passed", "max_diff", "max_abs_diff", "total_count"):
            self.assertNotIn(key, output)
        self.assertNotIn("accuracy", case)
        report["operators"][0]["cases"][0]["runtime"] = {
            "stdout": "int64[indices]: ✅ (exact match)",
            "returncode": 0,
            "accuracy": {"passed": True},
            "message": "indices exact match",
        }
        refreshed = extract_correctness_evidence(report)["cases"][0]
        self.assertNotIn("stdout", refreshed["runtime"])
        self.assertNotIn("accuracy", refreshed["runtime"])
        self.assertEqual(refreshed["runtime"]["returncode"], 0)
        self.assertNotIn("exact match", str(refreshed))
        self.assertNotIn("exact match", str(evidence))
        case["status"] = "not_run"
        report["operators"][0]["cases"][0]["status"] = "not_run"
        report["operators"][0]["cases"][0]["accuracy"]["output_results"][0].pop(
            "error_msg"
        )
        checks = extract_correctness_evidence(report)["cases"][0]["outputs"][0][
            "checks"
        ]
        self.assertTrue(all(check["status"] == "not-run" for check in checks.values()))

    def test_explicit_gather_and_range_failures_remain_distinct(self):
        case = {
            "case_id": 1,
            "status": "failed",
            "accuracy": {
                "error_msg": "index_gather[indices]: 候选索引指向的元素与其值输出不一致",
                "output_results": [
                    {
                        "name": "indices",
                        "dtype": "int64",
                        "passed": True,
                        "error_msg": "(跳过对比)",
                    }
                ],
            },
        }
        report = {"operators": [{"cases": [case]}]}
        output = extract_correctness_evidence(report)["cases"][0]["outputs"][0]
        self.assertEqual(output["checks"]["gather"]["status"], "failed")
        self.assertEqual(output["checks"]["elementwise"]["status"], "skipped")
        case["accuracy"]["error_msg"] = "index_gather[indices]: 索引越界 [-1,2]"
        output = extract_correctness_evidence(report)["cases"][0]["outputs"][0]
        self.assertEqual(output["checks"]["range"]["status"], "failed")
        self.assertEqual(output["checks"]["gather"]["status"], "not-run")

    def test_runtime_evidence_is_preserved(self):
        report = {
            "total_cases": 1,
            "passed_cases": 0,
            "failed_cases": 1,
            "operators": [
                {
                    "operator": "Cummin",
                    "cases": [
                        {
                            "case_id": 1,
                            "status": "failed",
                            "failure_type": "runtime_error",
                            "runtime": {
                                "returncode": 507034,
                                "message": "stream failed",
                            },
                        }
                    ],
                }
            ],
        }
        evidence = extract_correctness_evidence(report, failed_only=True)
        self.assertEqual(evidence["cases"][0]["runtime"]["returncode"], 507034)
        self.assertIn("returncode=507034", render_correctness_feedback(evidence))


if __name__ == "__main__":
    unittest.main()
