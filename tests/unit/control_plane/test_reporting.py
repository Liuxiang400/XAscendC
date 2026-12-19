from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from cannbench_adapter.fsutil import atomic_write_json
from control_plane.contracts.run import RunResult
from control_plane.reporting import RunReporter
from scripts.summarize_session_timings import main as summarize_timings_main, summarize_run


def _write_jsonl(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )


def _mcp_completed(tool: str, payload: dict) -> dict:
    return {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "tool": tool,
            "status": "completed",
            "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
        },
    }


def _bash_completed(item_id: str, command: str) -> dict:
    return {
        "type": "item.completed",
        "item": {
            "id": item_id,
            "type": "command_execution",
            "command": command,
            "status": "completed",
        },
    }


def _set_mtime(path: Path, ts: float) -> None:
    os.utime(path, (ts, ts))


class RunReporterTests(unittest.TestCase):
    def test_summary_preserves_controller_lifecycle_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            atomic_write_json(
                run_dir / "run.json",
                {
                    "status": "completed",
                    "stop_reason": "iteration_budget",
                    "report": {"total_nodes": 1, "iterations_run": 1},
                },
            )
            result = RunResult(
                success=False,
                stop_reason="budget_exhausted",
                best_candidate_id="",
                best_speedup=None,
                iterations=1,
                candidate_count=1,
                wall_clock_seconds=12.5,
                exit_code=2,
                details={"final_status": "incorrect"},
            )

            RunReporter.write_summary_report(run_dir, result)

            payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual("completed", payload["status"])
            self.assertEqual("iteration_budget", payload["stop_reason"])
            self.assertEqual("budget_exhausted", payload["contract_stop_reason"])
            self.assertEqual(1, payload["iterations"])
            self.assertEqual(1, payload["candidate_count"])
            self.assertEqual({"total_nodes": 1, "iterations_run": 1}, payload["report"])
            self.assertEqual({"final_status": "incorrect"}, payload["details"])


class SessionTimingsSummaryTests(unittest.TestCase):
    def test_cached_compile_excluded_from_live_and_llm_bash(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run_cached"
            run_dir.mkdir()
            atomic_write_json(
                run_dir / "sessions" / "candidate-0001.json",
                {
                    "session_id": "candidate-0001",
                    "generation_mode": "optimize",
                    "status": "completed",
                    "delivery_status": "candidate_ready",
                    "started_at": "2026-11-23T00:00:00+00:00",
                    "completed_at": "2026-11-23T00:08:20+00:00",
                },
            )
            traces = run_dir / "workspaces" / "candidate-0001" / "traces"
            traces.mkdir(parents=True)
            prompt = traces / "programmer.prompt.md"
            prompt.write_text("prompt", encoding="utf-8")
            jsonl = traces / "programmer.jsonl"
            _write_jsonl(
                jsonl,
                [
                    _mcp_completed(
                        "compile_check",
                        {"cached": True, "status": "passed", "elapsed_seconds": 95.0},
                    ),
                    _mcp_completed(
                        "compile_check",
                        {"cached": False, "status": "passed", "elapsed_seconds": 80.0},
                    ),
                    _mcp_completed(
                        "smoke_evaluate",
                        {"job_id": "job-1", "status": "running"},
                    ),
                    _mcp_completed(
                        "smoke_result",
                        {"job_id": "job-1", "status": "running", "wait_expired": True},
                    ),
                    _mcp_completed(
                        "smoke_result",
                        {"job_id": "job-1", "status": "passed", "elapsed_seconds": 40.0},
                    ),
                    _mcp_completed(
                        "probe_perf",
                        {"status": "passed", "elapsed_seconds": 30.0},
                    ),
                ],
            )
            _set_mtime(prompt, 1000.0)
            _set_mtime(jsonl, 1500.0)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = summarize_timings_main(["--run-dir", str(run_dir), "--json"])
            self.assertEqual(0, rc)
            data = json.loads(stdout.getvalue())["runs"][0]
            cand = data["behavior"]["programmer_candidates"][0]

            self.assertEqual(1, cand["compile_cached_n"])
            self.assertEqual(1, cand["compile_n"])
            self.assertAlmostEqual(80.0, cand["compile_live_s"])
            self.assertEqual(1, cand["smoke_n"])
            self.assertAlmostEqual(40.0, cand["smoke_s"])
            self.assertEqual(1, cand["probe_n"])
            self.assertAlmostEqual(30.0, cand["probe_s"])
            self.assertAlmostEqual(500.0, cand["tot_s"])
            self.assertAlmostEqual(350.0, cand["llm_bash_s"])

    def test_continuation_sdk_reconn_salvaged_and_separated_formal_score(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run_full"
            eval_report = (
                run_dir
                / "evaluations"
                / "reports"
                / "abc"
                / "runs"
                / "r1"
                / "cann_final_eval.json"
            )
            atomic_write_json(
                eval_report,
                {"passed_cases": 19, "total_cases": 20, "overall_score": 77.5},
            )
            atomic_write_json(
                run_dir / "result.json",
                {
                    "operator": "Cummin",
                    "final_passed": True,
                    "score": 77.5,
                    "stop_reason": "target_reached",
                    "wall_time_seconds": 1234.5,
                    "mcts_report": {"total_nodes": 3, "best_speedup": 1.42},
                    "final_evaluation": {
                        "final_passed": True,
                        "passed_cases": 19,
                        "total_cases": 20,
                        "score": 77.5,
                        "reports": {
                            "final": "/remote/prefix/evaluations/reports/abc/runs/r1/cann_final_eval.json"
                        },
                    },
                    "planning_batches": {
                        "node-000001": {"plans": ["plan-2"], "fallback": True},
                    },
                },
            )

            pw1 = run_dir / "planning_workspaces" / "initial-0001"
            (pw1 / "traces").mkdir(parents=True)
            (pw1 / "traces" / "planner.prompt.md").write_text("p1", encoding="utf-8")
            (pw1 / "response.txt").write_text("ok", encoding="utf-8")
            _write_jsonl(
                pw1 / "traces" / "planner.jsonl",
                [
                    _bash_completed("c1", "ls"),
                    _bash_completed("c2", "ls /usr/local/Ascend/ascend-toolkit"),
                ],
            )
            _set_mtime(pw1 / "traces" / "planner.prompt.md", 1000.0)
            _set_mtime(pw1 / "response.txt", 1120.0)

            pw2 = run_dir / "planning_workspaces" / "optimize-0002"
            (pw2 / "traces").mkdir(parents=True)
            atomic_write_json(pw2 / "planning_request.json", {"parent_node_id": "node-000001"})
            (pw2 / "traces" / "planner.prompt.md").write_text("p2", encoding="utf-8")
            atomic_write_json(pw2 / "response-error.json", {"error": "timeout"})
            _write_jsonl(
                pw2 / "traces" / "planner.jsonl",
                [
                    {"type": "error", "message": "Reconnecting... 1/5"},
                    {"type": "error", "message": "Reconnecting... 2/5"},
                    _bash_completed("c3", "cat /usr/local/Ascend/include/x.h"),
                ],
            )
            _set_mtime(pw2 / "traces" / "planner.prompt.md", 2000.0)
            _set_mtime(pw2 / "response-error.json", 2900.0)

            atomic_write_json(
                run_dir / "sessions" / "candidate-0001.json",
                {
                    "session_id": "candidate-0001",
                    "generation_mode": "debug",
                    "status": "timed_out",
                    "delivery_status": "candidate_ready",
                    "salvaged_from_timeout": True,
                    "started_at": "2026-11-23T01:00:00+00:00",
                    "completed_at": "2026-11-23T01:10:00+00:00",
                },
            )
            ctrace = run_dir / "workspaces" / "candidate-0001" / "traces"
            ctrace.mkdir(parents=True)
            (ctrace / "programmer.prompt.md").write_text("m", encoding="utf-8")
            _write_jsonl(
                ctrace / "programmer.jsonl",
                [
                    {"type": "error", "message": "Reconnecting... 1/5"},
                    _bash_completed("b1", "rg foo"),
                    _bash_completed("b2", "ls /usr/local/Ascend/latest"),
                ],
            )
            _set_mtime(ctrace / "programmer.prompt.md", 3000.0)
            _set_mtime(ctrace / "programmer.jsonl", 3420.0)

            (ctrace / "programmer.continuation-01.prompt.md").write_text("c", encoding="utf-8")
            _write_jsonl(
                ctrace / "programmer.continuation-01.jsonl",
                [
                    {"type": "error", "message": "Reconnecting... 1/5"},
                    _bash_completed("b3", "cat /usr/local/Ascend/opp/x"),
                ],
            )
            _set_mtime(ctrace / "programmer.continuation-01.prompt.md", 3500.0)
            _set_mtime(ctrace / "programmer.continuation-01.jsonl", 3680.0)

            summary = summarize_run(run_dir)
            self.assertEqual({"run_name", "run_dir", "operator", "behavior", "formal_score"}, set(summary.keys()))

            planners = summary["behavior"]["planner_calls"]
            self.assertEqual(["OK", "ERR"], [p["status"] for p in planners])
            self.assertAlmostEqual(120.0, planners[0]["wall_s"])
            self.assertAlmostEqual(900.0, planners[1]["wall_s"])
            self.assertEqual([0, 2], [p["reconn"] for p in planners])
            self.assertEqual([False, True], [p["fallback"] for p in planners])

            cand = summary["behavior"]["programmer_candidates"][0]
            self.assertAlmostEqual(600.0, cand["tot_s"])
            self.assertAlmostEqual(420.0, cand["main_s"])
            self.assertAlmostEqual(180.0, cand["cont_s"])
            self.assertEqual(3, cand["cmds"])
            self.assertEqual(2, cand["sdk_cmds"])
            self.assertEqual(2, cand["reconn"])
            self.assertTrue(cand["salvaged"])

            agg = summary["behavior"]["aggregates"]
            self.assertEqual(2, agg["planner_call_count"])
            self.assertEqual(1, agg["planner_fail_count"])
            self.assertEqual(1, agg["planner_fallback_count"])
            self.assertAlmostEqual(180.0, agg["cont_total_s"])
            self.assertEqual(1, agg["timeout_count"])
            self.assertEqual(1, agg["salvaged_count"])
            self.assertEqual(3, agg["total_nodes"])

            formal = summary["formal_score"]
            self.assertTrue(formal["final_passed"])
            self.assertEqual(19, formal["passed_cases"])
            self.assertEqual(20, formal["total_cases"])
            self.assertAlmostEqual(1.42, formal["best_speedup"])
            self.assertAlmostEqual(77.5, formal["score"])
            self.assertEqual("target_reached", formal["stop_reason"])
            self.assertAlmostEqual(1234.5, formal["wall_time_seconds"])

    def test_runs_root_discovery_and_table_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("run_a", "run_b"):
                atomic_write_json(
                    root / name / "result.json",
                    {"operator": name, "final_passed": False, "stop_reason": "run_budget"},
                )
            (root / "not_a_run").mkdir()

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = summarize_timings_main(["--runs-root", str(root)])
            self.assertEqual(0, rc)
            out = stdout.getvalue()
            self.assertIn("=== Run: run_a (run_a) ===", out)
            self.assertIn("=== Run: run_b (run_b) ===", out)
            self.assertNotIn("not_a_run", out)
            self.assertIn("[Behavior / Timing Breakdown]", out)
            self.assertIn("[Formal Score Metrics]", out)
