"""Controller-side profile collection: candidate report root, cache, budgets.

The official evaluator writes each candidate's formal run to
``<candidate report root>/runs/<run_id>``.  For the MCTS workspace the
collector is constructed with the run-level ``<run>/evaluations`` root, so the
collector must resolve the candidate root recorded in the raw formal result
(``<run>/evaluations/reports/<source-prefix>``) instead of guessing
``<run>/evaluations/runs/<run_id>``.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from cannbench_adapter.source_archive import pack_source
from control_plane.adapters.cannbench_profile import (
    CannBenchProfileCollector,
    ProfileCollection,
    collection_budget_used,
    resolve_candidate_report_root,
)
from tests.support.cannbench_profiler import make_task, write_final


SOURCE_PREFIX = "40e657e876159f5d"
RUN_ID = "20260101T000000Z-abcdef12"


def make_source(root: Path, name="kernel.cpp", data=b"kernel") -> bytes:
    submission = root / "submission"
    submission.mkdir(parents=True)
    (submission / name).write_bytes(data)
    return pack_source(submission)


def drop_case_timings(run_dir: Path) -> None:
    """Keep the report formally valid while removing every case latency."""
    for path in run_dir.glob("cann_final_eval_*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for operator in payload.get("operators") or []:
            for case in operator.get("cases") or []:
                case.pop("elapsed_us", None)
        path.write_text(json.dumps(payload), encoding="utf-8")


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.task = make_task(self.root, count=4)
        self.source = make_source(self.root / "source")
        self.source_sha = hashlib.sha256(self.source).hexdigest()
        self.evaluation_root = self.root / "run" / "evaluations"
        self.reports_dir = self.evaluation_root / "reports" / SOURCE_PREFIX
        self.run_dir = self.reports_dir / "runs" / RUN_ID
        self.run_budget = self.root / "run" / "profile_budget.json"
        self.planning_root = self.root / "run" / "planning_budgets"

    def tearDown(self):
        self._tmp.cleanup()

    def write_run(self, elapsed: list[float] | None = None) -> Path:
        write_final(self.run_dir, elapsed=elapsed)
        return self.run_dir

    def formal_result(
        self, run_dir: Path | None = None, run_id: str | None = None
    ) -> dict:
        run_dir = Path(run_dir) if run_dir is not None else self.run_dir
        return {
            "evaluation_run_id": run_id or run_dir.name,
            "evaluation_run_dir": str(run_dir),
            "reports": {"final": str(run_dir / "cann_final_eval_fixture.json")},
        }

    def collector(self, **overrides):
        values = dict(
            profile=object(),
            task=self.task,
            condition="auto",
            evaluation_root=self.evaluation_root,
            profile_root=self.root / "profiles",
            device=0,
            profiler_image="image",
            run_budget_path=self.run_budget,
            max_collections=4,
            planning_budget_root=self.planning_root,
            max_collections_per_planning=1,
        )
        values.update(overrides)
        return CannBenchProfileCollector(**values)

    def collect(self, collector, *, formal_result=None, result=None):
        formal_result = (
            self.formal_result() if formal_result is None else formal_result
        )
        adapter_result = (
            result
            if result is not None
            else {"status": "ok", "cases": [], "reports": {}}
        )
        with patch(
            "control_plane.adapters.cannbench_profile.collect_cannbench_profile",
            return_value=adapter_result,
        ) as fake:
            value = collector.collect(
                workspace=self.root / "scratch",
                source=self.source,
                source_sha256=self.source_sha,
                formal_result=formal_result,
                budget_key="node-000001",
            )
        return value, fake

    def test_deadline_expired_skips_collection_with_budget_status(self):
        collector = self.collector()
        value = collector.collect(
            workspace=self.root / "scratch",
            source=self.source,
            source_sha256=self.source_sha,
            formal_result=self.formal_result(),
            budget_key="node-000001",
            deadline_monotonic=time.monotonic() - 1.0,
        )
        self.assertEqual(value.status, "budget_exhausted")

    def test_candidate_report_root_comes_from_the_formal_result(self):
        self.write_run()
        root, reason = resolve_candidate_report_root(
            self.evaluation_root, self.formal_result()
        )
        self.assertEqual(reason, "")
        self.assertEqual(root, self.reports_dir)

        # A root equal to the caller's evaluation root is the same layout the
        # linear session records (report_dir/runs/<run_id>).
        linear_root = self.root / "linear" / "evaluations"
        write_final(linear_root / "runs" / RUN_ID)
        root, reason = resolve_candidate_report_root(
            linear_root, self.formal_result(linear_root / "runs" / RUN_ID)
        )
        self.assertEqual(reason, "")
        self.assertEqual(root, linear_root)

    def test_representative_case_and_fallback_share_the_real_report_run(self):
        self.write_run()
        collector = self.collector()
        value, fake = self.collect(collector)
        self.assertTrue(value.available)
        self.assertEqual(value.status, "collected")
        self.assertEqual(value.case_ids, (1,))
        call = fake.call_args.kwargs
        self.assertEqual(call["evaluation_root"], self.reports_dir)
        self.assertEqual(call["source_run_id"], RUN_ID)
        self.assertEqual(list(call["case_ids"]), [1])
        self.assertEqual(call["execute"], True)
        self.assertEqual(call["workspace"], self.root / "scratch")
        self.assertEqual(
            (self.root / "scratch" / "submission" / "kernel.cpp").read_bytes(),
            b"kernel",
        )
        # Both the representative case and the deterministic fallback targets
        # are resolved from the same real ``reports/<prefix>/runs/<run_id>``.
        self.assertEqual(
            collector.representative_target_cases(self.formal_result(), limit=3),
            (1, 2, 3),
        )

    def test_unusable_candidate_report_inputs_are_unavailable(self):
        self.write_run()
        outside_formal = self.formal_result(
            self.root
            / "other-run"
            / "evaluations"
            / "reports"
            / SOURCE_PREFIX
            / "runs"
            / RUN_ID
        )
        write_final(
            self.root
            / "other-run"
            / "evaluations"
            / "reports"
            / SOURCE_PREFIX
            / "runs"
            / RUN_ID
        )
        empty_run = (
            self.evaluation_root
            / "reports"
            / "abcdef1234567890"
            / "runs"
            / "20260103T000000Z-deadbeef"
        )
        empty_run.mkdir(parents=True)
        no_timings_run = (
            self.evaluation_root
            / "reports"
            / "0123456789abcdef"
            / "runs"
            / "20260104T000000Z-feedface"
        )
        write_final(no_timings_run)
        drop_case_timings(no_timings_run)
        cases = {
            "missing run directory": (
                self.formal_result(
                    self.reports_dir / "runs" / "20260102T000000Z-1234abcd",
                    "20260102T000000Z-1234abcd",
                ),
                "unavailable",
            ),
            "run id mismatch": (
                self.formal_result(self.run_dir, "20260102T000000Z-1234abcd"),
                "does not match",
            ),
            "outside evaluation root": (outside_formal, "outside"),
            "missing final report": (self.formal_result(empty_run), "official evaluation report"),
            "no formal case latency": (
                self.formal_result(no_timings_run),
                "formal latency",
            ),
        }
        for name, (formal_result, expected_reason) in cases.items():
            with self.subTest(name):
                collector = self.collector()
                value, fake = self.collect(collector, formal_result=formal_result)
                self.assertEqual(value.status, "unavailable")
                self.assertFalse(value.available)
                self.assertIn(expected_reason, value.error)
                self.assertEqual(collector.collections, 0)
                self.assertEqual(collector.representative_target_cases(formal_result), ())
                fake.assert_not_called()

        with self.subTest("missing evaluation identity"):
            value = self.collector().collect(
                workspace=self.root / "scratch",
                source=self.source,
                source_sha256=self.source_sha,
                formal_result={},
            )
            self.assertEqual(value.status, "unavailable")
            self.assertIn("evaluation run identity", value.error)

    def test_sampling_estimate_selects_a_case_or_reports_budget_insufficient(self):
        with self.subTest("every case exceeds the sampling estimate"):
            self.write_run([10_000_000_000.0] * 4)
            collector = self.collector()
            value, fake = self.collect(collector)
            self.assertEqual(value.status, "sampling_budget_insufficient")
            self.assertFalse(value.available)
            self.assertIn("sampling estimate", value.error)
            self.assertEqual(collector.collections, 0)
            fake.assert_not_called()
        with self.subTest("worst case does not fit so a smaller case is collected"):
            self.write_run([10_000_000_000.0, 50.0, 20.0, 40.0])
            value, fake = self.collect(self.collector())
            self.assertTrue(value.available)
            self.assertEqual(value.case_ids, (2,))
            self.assertEqual(list(fake.call_args.kwargs["case_ids"]), [2])

    def test_adapter_missing_formal_artifacts_map_to_unavailable(self):
        self.write_run()
        for status in ("run_not_found", "source_artifact_missing"):
            with self.subTest(status):
                value, fake = self.collect(
                    self.collector(),
                    result={"status": status, "error": f"{status} detail"},
                )
                self.assertEqual(value.status, "unavailable")
                self.assertFalse(value.available)
                self.assertEqual(value.case_ids, (1,))
                self.assertIn("detail", value.error)
                fake.assert_called_once()
                self.assertEqual(
                    fake.call_args.kwargs["evaluation_root"], self.reports_dir
                )

    def test_cached_result_does_not_charge_a_new_collection(self):
        self.write_run()
        collector = self.collector()
        value, _fake = self.collect(
            collector,
            result={
                "status": "already_collected",
                "cases": [],
                "reports": {"normalized_profile_summary_json": "/p.json"},
            },
        )
        self.assertEqual(value.status, "cached")
        self.assertTrue(value.cached)
        self.assertTrue(value.available)
        self.assertEqual(value.report_path, "/p.json")
        self.assertEqual(value.case_ids, (1,))
        self.assertEqual(collector.collections, 0)

    def test_failure_statuses_degrade_to_explicit_missing_profile(self):
        self.write_run()
        for status in (
            "budget_exhausted",
            "timeout",
            "failed",
            "device_busy",
            "source_mismatch",
        ):
            with self.subTest(status):
                value, _ = self.collect(
                    self.collector(), result={"status": status, "error": f"{status} reason"}
                )
                self.assertEqual(value.status, status)
                self.assertFalse(value.available)
                self.assertIn(status, value.error)
                self.assertEqual(value.case_ids, (1,))

    def test_partial_collection_is_usable_but_flagged(self):
        self.write_run()
        value, _ = self.collect(
            self.collector(), result={"status": "partial", "cases": [], "reports": {}}
        )
        self.assertEqual(value.status, "partial")
        self.assertTrue(value.available)

    def test_budget_paths_are_passed_for_run_and_planning(self):
        self.write_run()
        _value, fake = self.collect(self.collector())
        budgets = fake.call_args.kwargs["collection_budgets"]
        self.assertEqual([cap for _path, cap in budgets], [4, 1])
        planning_paths = [path for path, cap in budgets if cap == 1]
        self.assertEqual(planning_paths[0].parent, self.planning_root)

    def test_disabled_collector_never_starts_device_work(self):
        value = self.collector(execute=False).collect(
            workspace=self.root / "scratch",
            source=self.source,
            source_sha256=self.source_sha,
            formal_result={},
        )
        self.assertEqual(value.status, "disabled")
        self.assertFalse(value.available)

    def test_collector_exception_degrades_to_infrastructure_error(self):
        self.write_run()
        with patch(
            "control_plane.adapters.cannbench_profile.collect_cannbench_profile",
            side_effect=RuntimeError("device exploded"),
        ):
            value = self.collector().collect(
                workspace=self.root / "scratch",
                source=self.source,
                source_sha256=self.source_sha,
                formal_result=self.formal_result(),
                budget_key="node-000001",
            )
        self.assertEqual(value.status, "infrastructure_error")
        self.assertIn("device exploded", value.error)

    def test_collection_result_roundtrips_for_persistence(self):
        value = ProfileCollection(
            status="collected",
            case_ids=(3,),
            report={"status": "ok"},
            report_path="/p.json",
            cached=False,
            phase_timings={"total_seconds": 1.0},
        )
        restored = ProfileCollection.from_dict(value.to_dict())
        self.assertEqual(restored.status, "collected")
        self.assertEqual(restored.case_ids, (3,))
        self.assertEqual(restored.report, {"status": "ok"})

    def test_collection_budget_used_reads_persisted_record(self):
        path = self.root / "budget.json"
        path.write_text(json.dumps({"used": 3, "max_total": 4}))
        self.assertEqual(collection_budget_used(path), 3)
        self.assertEqual(collection_budget_used(self.root / "missing.json"), 0)


if __name__ == "__main__":
    unittest.main()
