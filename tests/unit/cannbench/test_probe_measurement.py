from __future__ import annotations

from types import SimpleNamespace
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cannbench_adapter.probe_runtime import (
    TIMING_SCOPE, _performance_evidence, _sample_coverage,
)


class ProfilerProbeEvidenceTests(unittest.TestCase):
    @staticmethod
    def row(name, duration=1):
        return {"Type": name, "Name": name, "Duration(us)": str(duration), "Task ID": "same"}

    def coverage(self, rows, repeat=2):
        return _sample_coverage(rows, repeat, lambda kind, shape: kind == "cache-clear", {"cache-clear"})

    def test_counts_steps_not_launches_and_rejects_incomplete_capture(self):
        # Two launches of one kernel in every step are not four samples.
        step = [self.row("cache-clear"), self.row("target"), self.row("target")]
        result = self.coverage(step * 2)
        self.assertTrue(result["complete"])
        self.assertEqual(result["target_launches_per_step"], [2, 2])
        for rows in (step, step + [self.row("cache-clear")],
                     [self.row("target")] * 2, step + [self.row("cache-clear"), self.row("target", "nan")]):
            with self.subTest(rows=rows):
                self.assertFalse(self.coverage(rows)["complete"])

    def test_only_correct_complete_official_kernel_metric_is_valid(self):
        perf = SimpleNamespace(elapsed_us=47.02, error_msg=None,
            metadata={"elapsed_us_source": TIMING_SCOPE}, op_times={"device_kernels": {"target": 47.02}})
        verdict = SimpleNamespace(success=True, perf_result=perf)
        evidence = _performance_evidence(verdict, {"complete": True})
        self.assertTrue(evidence["metrics_valid"])
        self.assertEqual(evidence["elapsed_us"], 47.02)
        self.assertNotIn("median_us", evidence)
        for change in ("event_scope", "no_kernel", "incomplete", "incorrect", "security"):
            with self.subTest(change=change):
                candidate = SimpleNamespace(**vars(perf))
                candidate.metadata = dict(perf.metadata)
                case = SimpleNamespace(success=True, perf_result=candidate)
                coverage = {"complete": True}
                if change == "event_scope": candidate.metadata["elapsed_us_source"] = "npu_event_range"
                if change == "no_kernel": candidate.op_times = {}
                if change == "incomplete": coverage["complete"] = False
                if change == "incorrect": case.success = False
                if change == "security": candidate.metadata["security_status"] = "failed"
                result = _performance_evidence(case, coverage)
                self.assertFalse(result["metrics_valid"])
                self.assertIsNone(result["elapsed_us"])

    def test_six_probes_then_rejection_refunds_run_quota_and_ignores_old_event_estimate(self):
        from cannbench_adapter.structured_probe import run_probe
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, reports = root / "workspace", root / "evaluations"
            workspace.mkdir()
            reports.mkdir()
            for path, cap in ((root / "probe_budget.json", 48), (workspace / "probe_budget.json", 6)):
                path.write_text(json.dumps({"used": 0, "max_total": cap}))
            wheel = root / "checked.whl"
            wheel.write_bytes(b"checked wheel")
            runner = SimpleNamespace(profile=SimpleNamespace(host_mode=True, repository=root),
                workspace=workspace, report_root=reports, device=0, source_digest="source",
                task=SimpleNamespace(path=root), _root=lambda: reports,
                _static_result=lambda: {"static_validation": {"valid": True},
                                        "source_sha256": "source", "runtime": "runtime"},
                _select_cases=lambda ids: ids, _begin_trial=lambda *args: None,
                _mark_trial_execution=lambda *args: None, _smoke_command=lambda *args: ["probe"])
            runner.profile.lock_path = root / "lock.json"
            def snapshot(temp):
                runner.snapshot = temp / "submission"
                runner.snapshot.mkdir()
                return runner.snapshot
            runner._snapshot = snapshot
            legacy = reports / "probe-runs/legacy/probe-result.json"
            legacy.parent.mkdir(parents=True)
            legacy.write_text(json.dumps({"source_sha256": "source", "runtime": "runtime",
                "metrics_valid": True, "timing_scope": "npu_event_range", "measurement_version": 3,
                "cases": [{"case_id": "level2/x_1", "median_us": 1e12}]}))
            def execute(*args, **kwargs):
                request = json.loads((runner.snapshot / ".probe-request.json").read_text())
                result = {"status": "passed", "metrics_valid": True, "timing_scope": TIMING_SCOPE,
                          "measurement_version": 4, "cases": [{"case_id": "level2/x_1", "elapsed_us": 1.0}]}
                Path(request["reports_dir"], "probe-result.json").write_text(json.dumps(result))
                return SimpleNamespace(stdout="", stderr="", returncode=0)
            with patch("cannbench_adapter.structured_probe.reusable_wheel", return_value=wheel), \
                 patch("cannbench_adapter.structured_probe._device_lock", return_value=nullcontext(True)), \
                 patch("cannbench_adapter.structured_probe.guarded_command", return_value=(["probe"], {})), \
                 patch("cannbench_adapter.structured_probe.task_artifact_hash", return_value="task"), \
                 patch("cannbench_adapter.structured_probe.run_bounded", side_effect=execute) as calls:
                for number in range(1, 7):
                    result = run_probe(runner, [1], 300, 3, 5)
                    self.assertEqual(result["status"], "passed")
                    self.assertEqual(result["probe_budget"]["session"]["remaining"], 6 - number)
                    if number == 1:
                        self.assertEqual(result["sampling_plan"]["estimate_identity"]["kind"],
                                         "historical_parent_estimate")
                self.assertEqual(run_probe(runner, [1], 300, 3, 5)["status"], "budget_exhausted")
                self.assertEqual(calls.call_count, 6)
            for path in (root / "probe_budget.json", workspace / "probe_budget.json"):
                self.assertEqual(json.loads(path.read_text())["used"], 6)
