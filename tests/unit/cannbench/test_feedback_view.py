"""Model feedback keeps decision facts and leaves repetitive evidence on disk."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from cannbench_adapter.feedback_view import public_feedback


class FeedbackViewTests(unittest.TestCase):
    def project(self, root, tool, raw):
        return public_feedback(tool, raw, workspace=root / "workspace", report_root=root / "reports")

    def test_compile_keeps_source_bound_error_and_complete_disk_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = {"status": "compile_error", "phase": "import", "source_sha256": "source-a",
                   "wheel_sha256": "wheel-b", "returncode": 43,
                   "exception_chain": "ImportError: undefined symbol: conv_half\n" + "stack\n" * 4000,
                   "diagnostic_tail": "noise\n" * 4000 + "error: unknown identifier\n",
                   "stdout_tail": "noise\n" * 2000,
                   "runtime": {"fingerprint": "runtime-a", "environment": {"PATH": "paths" * 2000}}}
            original = copy.deepcopy(raw)
            view = self.project(root, "compile_check", raw)
            self.assertEqual(view["status"], "compile_error")
            self.assertEqual(view["source_sha256"], "source-a")
            self.assertEqual(view["wheel_sha256"], "wheel-b")
            self.assertIn("undefined symbol: conv_half", view["primary_errors"])
            self.assertLess(len(json.dumps(view)), 4000)
            self.assertEqual(view["runtime"], {"fingerprint": "runtime-a"})
            self.assertNotIn("diagnostic_tail", view)
            details = json.loads(Path(view["details_ref"]).read_text())
            self.assertEqual(details["exception_chain"], raw["exception_chain"])
            trusted = list((root / "reports/feedback-delivery/workspace").glob("*.json"))
            self.assertEqual(json.loads(trusted[0].read_text()), original)
            self.assertEqual(raw, original)

    def test_success_and_probe_keep_zero_values_coverage_and_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            compiled = self.project(root, "compile_check", {"status": "passed", "phase": "registration",
                "source_sha256": "a", "wheel_sha256": "b", "cached": False,
                "torch_registration": True, "stdout_tail": "build output\n" * 4000})
            self.assertTrue(compiled["torch_registration"])
            self.assertNotIn("stdout_tail", compiled)
            probe = {"status": "timeout", "metrics_valid": False, "candidate_validation": "passed",
                "sampling_plan": {"warmup": 0, "active": 1}, "source_matches_current": False,
                "completed_cases": [{"case_id": 1, "metrics_valid": True, "median_us": 0.5}],
                "slow_lower_bound": {"case_id": 2, "lower_bound_us": 1000000},
                "runtime": {"fingerprint": "runtime", "environment": {"KEY": "value"}}}
            view = self.project(root, "probe_perf", probe)
            for key in ("metrics_valid", "candidate_validation", "sampling_plan", "completed_cases",
                        "slow_lower_bound", "source_matches_current"):
                self.assertEqual(view[key], probe[key])
            self.assertNotIn("environment", view["runtime"])

    def test_running_and_cancelled_results_never_expose_control_pids_or_internal_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [{"case_id": "case-1", "status": "success", "passed": True,
                      "outputs": [{"name": "y", "max_diff": 0.0}]},
                     {"case_id": "case-2", "status": "failed", "passed": False,
                      "failure_type": "precision_mismatch",
                      "outputs": [{"name": "y", "max_diff": 9.5}]}]
            for status in ("running", "cancelled"):
                raw = {"status": status, "job_id": "a" * 32, "service_pid": 123,
                       "result_path": "/private/result.json", "source_sha256": "a",
                       "completed_case_ids": [1], "case_ids": [1, 2], "cases": cases,
                       "feedback": "Correctness evidence: 1/2 failed",
                       "cleanup": {"worker_pid": 456, "complete": True},
                       "next_action": "query this job"}
                view = self.project(root, "smoke_result", raw)
                self.assertEqual(view["completed_case_ids"], [1])
                self.assertEqual(view["feedback"], raw["feedback"])
                self.assertEqual(view["cases"], [
                    {"case_id": "case-1", "status": "success", "passed": True},
                    {"case_id": "case-2", "status": "failed", "passed": False,
                     "failure_type": "precision_mismatch"},
                ])
                text = json.dumps(view)
                self.assertNotIn("service_pid", text)
                self.assertNotIn("worker_pid", text)
                self.assertNotIn("/private/result.json", text)
                self.assertNotIn("outputs", text)
                details = json.loads(Path(view["details_ref"]).read_text())
                self.assertEqual(details["cases"], cases)

    def test_terminal_smoke_keeps_counts_and_bounds_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = {"status": "failed", "job_id": "b" * 32, "source_sha256": "src",
                   "case_ids": [1, 2], "completed_case_ids": [1, 2], "not_run_case_ids": [],
                   "total_cases": 2, "passed_cases": 1, "failed_cases": 1,
                   "skipped_cases": 0, "unknown_cases": 0, "cascade_cases": 0,
                   "not_run_cases": 0, "phase_timings": {"batch_seconds": 1.5},
                   "cases": [{"case_id": "case-1", "status": "success", "passed": True,
                              "outputs": [{"name": "y", "max_diff": 0.0}]}],
                   "feedback": "failure detail " * 1000,
                   "runtime": {"fingerprint": "runtime", "environment": {"PATH": "secret"}}}
            view = self.project(root, "smoke_result", raw)
            self.assertEqual(
                {key: view[key] for key in ("failed_cases", "passed_cases", "total_cases")},
                {"failed_cases": 1, "passed_cases": 1, "total_cases": 2},
            )
            self.assertEqual(view["phase_timings"], raw["phase_timings"])
            self.assertEqual(len(view["feedback"]), 2000)
            self.assertNotIn("environment", view["runtime"])
            self.assertLess(len(json.dumps(view)), 3000)

    def test_trusted_replies_are_kept_per_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = {"status": "passed", "phase": "registration", "source_sha256": "a"}
            for name in ("candidate-0001", "candidate-0002"):
                public_feedback("compile_check", raw,
                                workspace=root / "workspaces" / name,
                                report_root=root / "reports")
            first = list((root / "reports/feedback-delivery/candidate-0001").glob("*.json"))
            second = list((root / "reports/feedback-delivery/candidate-0002").glob("*.json"))
            self.assertEqual((len(first), len(second)), (1, 1))
            self.assertEqual(json.loads(first[0].read_text()), raw)
            self.assertEqual(json.loads(second[0].read_text()), raw)
            self.assertEqual(list((root / "reports/feedback-delivery").glob("*.json")), [])


if __name__ == "__main__":
    unittest.main()
