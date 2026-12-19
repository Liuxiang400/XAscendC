from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from cannbench_adapter.performance_history import (
    PerformanceHistory,
    extract_official_performance,
)


def write_source(root: Path, value: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "kernel.cpp").write_text(value + "\n", encoding="utf-8")


def official_result(root: Path, name: str, speedup: float) -> dict:
    report = root / f"{name}.json"
    payload = {
        "result_stage": "final",
        "contains_performance": True,
        "operators": [
            {
                "operator": "FixtureOp",
                "cases": [
                    {
                        "case_id": "level1/fixture_1",
                        "status": "success",
                        "accuracy": {"passed": True},
                        "elapsed_us": 10.0 / speedup,
                        "baseline_perf_us": 10.0,
                        "speedup": speedup,
                        "perf_score": speedup * 10.0,
                    },
                    {
                        "case_id": "level1/fixture_2",
                        "status": "success",
                        "accuracy": {"passed": True},
                        "elapsed_us": 20.0 / speedup,
                        "baseline_perf_us": 20.0,
                        "speedup": speedup,
                        "perf_score": speedup * 10.0,
                    },
                ],
            }
        ],
    }
    report.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "status": "evaluated",
        "operator": "FixtureOp",
        "official_evaluation_completed": True,
        "compile_success": True,
        "correctness_passed": True,
        "final_passed": True,
        "score": speedup * 10.0,
        "evaluation_run_id": name,
        "evaluation_run_dir": str(root / name),
        "reports": {"final": str(report)},
    }


def make_history(root: Path) -> PerformanceHistory:
    return PerformanceHistory(
        root,
        operator="FixtureOp",
        function_name="fixture_op",
        condition="performance_evaluator",
        run_id="fixture-run",
        max_unique_candidates=12,
        min_correct_candidates=4,
        plateau_window=3,
        min_improvement_percent=1.0,
    )


class PerformanceHistoryTests(unittest.TestCase):
    def test_extracts_case_metrics_and_framework_records_relative_speedups(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "workspace" / "submission"
            reports = root / "reports"
            reports.mkdir()
            history = make_history(root / "history")

            write_source(source, "candidate one")
            first = history.evaluate(
                source,
                lambda: official_result(reports, "run-one", 2.0),
                trigger="agent_evaluator",
            )
            write_source(source, "candidate two")
            second = history.evaluate(
                source,
                lambda: official_result(reports, "run-two", 2.5),
                trigger="agent_evaluator",
            )

            self.assertAlmostEqual(
                first["performance_history"]["speedup_vs_official_baseline"], 2.0
            )
            self.assertAlmostEqual(
                second["performance_history"]["speedup_vs_official_baseline"], 2.5
            )
            self.assertAlmostEqual(
                second["performance_history"]["speedup_vs_first_correct"], 1.25
            )
            self.assertAlmostEqual(
                second["performance_history"]["speedup_vs_previous_correct_candidate"],
                1.25,
            )
            rows = [
                json.loads(line)
                for line in history.history_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(
                [row["candidate_id"] for row in rows],
                ["candidate-001", "candidate-002"],
            )
            self.assertEqual(rows[0]["comparable_cases"], 2)
            self.assertEqual(len(rows[0]["cases"]), 2)
            with history.csv_path.open(encoding="utf-8", newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual(csv_rows[1]["speedup_vs_first_correct"], "1.25")
            summary = json.loads(history.summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["best_candidate"]["candidate_id"], "candidate-002")
            self.assertTrue(Path(rows[0]["snapshot_path"]).is_dir())
            self.assertEqual(
                (Path(rows[0]["snapshot_path"]) / "kernel.cpp").read_text(
                    encoding="utf-8"
                ),
                "candidate one\n",
            )

    def test_duplicate_measurement_is_not_a_new_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "submission"
            reports = root / "reports"
            reports.mkdir()
            history = make_history(root / "history")
            write_source(source, "same")
            history.evaluate(
                source,
                lambda: official_result(reports, "one", 2.0),
                trigger="agent_evaluator",
            )
            history.evaluate(
                source,
                lambda: official_result(reports, "two", 2.1),
                trigger="controller_final",
            )
            rows = history._rows()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["candidate_id"], rows[1]["candidate_id"])
            self.assertFalse(rows[1]["is_new_candidate"])
            self.assertEqual(history.summary()["unique_candidates"], 1)

    def test_plateau_is_computed_from_unique_correct_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "submission"
            reports = root / "reports"
            reports.mkdir()
            history = make_history(root / "history")
            for index, speedup in enumerate((2.0, 2.005, 2.008, 2.01), 1):
                write_source(source, f"candidate {index}")
                history.evaluate(
                    source,
                    lambda index=index, speedup=speedup: official_result(
                        reports, f"run-{index}", speedup
                    ),
                    trigger="agent_evaluator",
                )
            summary = history.summary()
            self.assertTrue(summary["plateau"])
            self.assertTrue(summary["should_continue"])
            self.assertIsNone(summary["stop_reason"])
            self.assertEqual(summary["diagnostic_stop_reason"], "measured_plateau")
            self.assertLess(summary["recent_improvement_percent"], 1.0)

    def test_best_candidate_is_restored_and_superseded_source_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "workspace" / "submission"
            reports = root / "reports"
            reports.mkdir()
            history = make_history(root / "history")
            write_source(source, "best")
            history.evaluate(
                source,
                lambda: official_result(reports, "best", 3.0),
                trigger="agent_evaluator",
            )
            write_source(source, "regression")
            history.evaluate(
                source,
                lambda: official_result(reports, "bad", 1.5),
                trigger="controller_final",
            )

            restored = history.restore_best_submission(source)
            self.assertTrue(restored["restored"])
            self.assertEqual(
                (source / "kernel.cpp").read_text(encoding="utf-8"), "best\n"
            )
            preserved = (
                history.root
                / "superseded_at_finalize"
                / restored["superseded_source_sha256"]
                / "submission"
                / "kernel.cpp"
            )
            self.assertEqual(preserved.read_text(encoding="utf-8"), "regression\n")

    def test_failed_evaluation_and_adapter_exception_are_still_recorded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "submission"
            write_source(source, "broken")
            history = make_history(root / "history")
            failed = {
                "status": "static_invalid",
                "compile_success": False,
                "correctness_passed": False,
                "final_passed": False,
                "official_evaluation_completed": False,
                "score": None,
                "reports": {},
            }
            history.evaluate(source, lambda: failed, trigger="agent_evaluator")

            def raises() -> dict:
                raise RuntimeError("fixture failure")

            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                history.evaluate(source, raises, trigger="controller_final")
            rows = history._rows()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["status"], "static_invalid")
            self.assertEqual(rows[1]["status"], "adapter_error")
            self.assertIn("fixture failure", rows[1]["error"])
            self.assertEqual(history.summary()["correct_candidates"], 0)

    def test_extractor_does_not_invent_metrics_without_final_report(self):
        performance = extract_official_performance(
            {"operator": "FixtureOp", "score": None, "reports": {}}
        )
        self.assertEqual(performance["comparable_cases"], 0)
        self.assertIsNone(performance["speedup_vs_official_baseline"])


if __name__ == "__main__":
    unittest.main()
