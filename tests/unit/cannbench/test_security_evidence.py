import json
import tempfile
import unittest
from pathlib import Path

from cannbench_adapter.evaluator import parse_official_reports, MEASUREMENT_RETRYABLE_STATUSES
from control_plane.adapters.cannbench_evidence import map_adapter_result
from control_plane.contracts.evidence import CORRECT_PERF_PARTIAL, STATIC_INVALID, SUCCESS
from tests.support.cannbench_profiler import make_task, write_final


class SecurityEvidenceTests(unittest.TestCase):
    def test_measurements_and_score_survive_but_unreviewed_result_cannot_win(self):
        for status in ("review_required", "failed"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                task = make_task(root)
                report = write_final(root)
                payload = json.loads(report.read_text())
                payload["overall_score"] = 77.5
                payload["operators"][0].update(security_status=status, score_eligible=False)
                report.write_text(json.dumps(payload))
                result = parse_official_reports(root, task)
                self.assertTrue(result["correctness_passed"])
                self.assertTrue(result["timing_completed"])
                self.assertEqual(result["score"], 77.5)
                self.assertFalse(result["final_passed"])
                mapped = map_adapter_result(result)
                self.assertEqual(mapped.status, CORRECT_PERF_PARTIAL if status == "review_required" else STATIC_INVALID)
                self.assertIsNone(mapped.speedup)
                self.assertFalse(mapped.details["measurement_retryable"])
                self.assertNotIn(mapped.performance_status, MEASUREMENT_RETRYABLE_STATUSES)
                self.assertEqual(mapped.details["performance"]["comparable_cases"], 4)

    def test_review_is_identity_bound_and_cannot_override_confirmed_violation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task = make_task(root)
            report = write_final(root)
            payload = json.loads(report.read_text())
            payload["operators"][0].update(security_status="review_required", score_eligible=False)
            report.write_text(json.dumps(payload))
            identity = {"source_tree_sha256": "source", "wheel_sha256": "wheel",
                        "task_sha256": "task", "runtime_fingerprint": "runtime"}
            (root / "evaluation_manifest.json").write_text(json.dumps({
                **{k: v for k, v in identity.items() if k != "runtime_fingerprint"},
                "runtime": {"fingerprint": "runtime"}}))
            review = root / "review.json"
            audit = {"identity": {**identity, "source_tree_sha256": "stale"},
                     "decision": "passed", "reason": "reviewed H2D tiling uploads"}
            review.write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, "identity"):
                parse_official_reports(root, task, security_review=review)
            audit["identity"] = identity
            review.write_text(json.dumps(audit))
            result = parse_official_reports(root, task, security_review=review)
            self.assertTrue(result["final_passed"])
            self.assertEqual(map_adapter_result(result).status, SUCCESS)
            payload["operators"][0]["security_status"] = "failed"
            report.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "confirmed"):
                parse_official_reports(root, task, security_review=review)
