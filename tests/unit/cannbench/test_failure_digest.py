"""P0 feedback-enrichment tests: the DEBUG repair agent must receive the
official correctness report's failed-case evidence instead of a bare
"correctness failed" line."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cannbench_adapter.evaluator import extract_failure_digest
from control_plane.adapters.cannbench_evidence import map_adapter_result


def _case(
    case_id,
    *,
    failed=True,
    dtype="float16",
    name="y",
    mismatch=123,
    total=1048576,
    max_abs=0.42,
    threshold=9.77e-4,
    failure_type="precision_mismatch",
    error_msg="精度不达标: NaN位置不匹配",
):
    outputs = [
        {
            "name": name,
            "dtype": dtype,
            "passed": not failed,
            "mismatch_count": mismatch,
            "total_count": total,
            "max_abs_diff": max_abs,
            "threshold": threshold,
        }
    ]
    return {
        "case_id": case_id,
        "status": "failed" if failed else "success",
        "failure_type": failure_type if failed else None,
        "error_msg": error_msg if failed else None,
        "accuracy": {"output_results": outputs},
    }


def _report(cases, total=None, passed=None):
    failed = sum(1 for c in cases if c["status"] == "failed")
    return {
        "total_cases": total if total is not None else len(cases),
        "passed_cases": passed if passed is not None else len(cases) - failed,
        "operators": [
            {
                "operator": "unsorted_segment_sum",
                "total_cases": len(cases),
                "passed_cases": len(cases) - failed,
                "failed_cases": failed,
                "cases": cases,
            }
        ],
    }


def _adapter_result(report_payload, tmp: Path):
    report_path = tmp / "correctness.json"
    report_path.write_text(json.dumps(report_payload), encoding="utf-8")
    return {
        "status": "evaluated",
        "correctness_passed": False,
        "compile_success": True,
        "reports": {"correctness": str(report_path)},
    }


class ExtractFailureDigestTest(unittest.TestCase):
    def test_renders_summary_and_case_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                _case("level2/unsorted_segment_sum_6"),
                _case(
                    "level2/unsorted_segment_sum_7", mismatch=9, total=4096, max_abs=1.5
                ),
                _case("case_ok", failed=False),
            ]
            digest = extract_failure_digest(_adapter_result(_report(cases), Path(tmp)))
        self.assertIn("Correctness evidence: 2/3 failed (passing 1)", digest)
        self.assertIn("Failure types: precision_mismatchx2", digest)
        self.assertIn("level2/unsorted_segment_sum_6 [precision_mismatch]", digest)
        self.assertIn("mismatch 123/1048576", digest)
        self.assertIn("max_abs_diff=0.42", digest)
        self.assertIn("NaN位置不匹配", digest)
        self.assertNotIn("case_ok", digest)

    def test_caps_cases_with_omission_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = [_case(f"case_{i}") for i in range(12)]
            digest = extract_failure_digest(_adapter_result(_report(cases), Path(tmp)))
        self.assertIn("case_7 [", digest)
        self.assertNotIn("case_8 [", digest)
        self.assertIn("4 more failed cases omitted", digest)

    def test_missing_or_malformed_report_yields_empty(self):
        with self.subTest(case="missing_report"):
            self.assertEqual(extract_failure_digest({"reports": {}}), "")
            self.assertEqual(extract_failure_digest({}), "")
        with self.subTest(case="malformed_report"):
            with tempfile.TemporaryDirectory() as tmp:
                report_path = Path(tmp) / "bad.json"
                report_path.write_text("{not json", encoding="utf-8")
                result = {"reports": {"correctness": str(report_path)}}
                self.assertEqual(extract_failure_digest(result), "")

    def test_all_passing_yields_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = [_case("case_ok", failed=False) for _ in range(3)]
            digest = extract_failure_digest(_adapter_result(_report(cases), Path(tmp)))
        self.assertEqual(digest, "")


class MapAdapterResultDigestTest(unittest.TestCase):
    def test_incorrect_message_carries_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = _adapter_result(_report([_case("level2/case_6")]), Path(tmp))
            # Must run inside the temp dir: the digest reads the report file.
            evaluation = map_adapter_result(result)
        self.assertEqual(evaluation.status, "INCORRECT")
        self.assertIn("correctness failed (evaluated)", evaluation.message)
        self.assertIn("Correctness evidence: 1/1 failed", evaluation.message)
        self.assertIn("level2/case_6 [precision_mismatch]", evaluation.message)
        self.assertEqual(
            evaluation.details["failure_digest"], evaluation.message.split("\n\n", 1)[1]
        )

    def test_non_incorrect_branches_unaffected(self):
        evaluation = map_adapter_result({"status": "runtime_unavailable"})
        self.assertEqual(evaluation.status, "INFRASTRUCTURE_ERROR")
        evaluation = map_adapter_result(
            {"status": "evaluated", "compile_success": False}
        )
        self.assertEqual(evaluation.status, "COMPILE_ERROR")
        self.assertNotIn("Failed cases", evaluation.message)


if __name__ == "__main__":
    unittest.main()
