"""Regression boundaries exposed by the merged Cummin optimizer run."""

import os
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cannbench_adapter.feedback_summary import workspace_feedback
from cannbench_adapter.report_contract import positive_correctness_problems
from cannbench_adapter.performance_history import comparable_performance_problem
from cannbench_adapter.sampling import plan_sampling
from control_plane.services.candidate import CandidateService
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts_bootstrap import build_mcts_controller
from control_plane.contracts.candidate import CandidateRequest
from control_plane.contracts.evidence import EvaluationResult, INCORRECT
try:
    from vendor.cannbench_profiler_runtime.kernel_eval.profiler.parser import (
        _infer_step_ids, parse_case_profile,
    )
except ModuleNotFoundError:
    _infer_step_ids = parse_case_profile = None


class CandidateDeliveryTests(unittest.TestCase):
    def test_probe_enablement_withdraws_mcp_capability_and_execution_flag(self):
        from control_plane.tools.mcp import build_programmer_feedback_mcp

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workspace = root / "candidate"
            workspace.mkdir()
            (root / "query_registries").mkdir()
            (root / "query_registries/candidate.json").write_text("{}")
            config = root / "config.json"
            for enabled in (False, True):
                config.write_text(json.dumps({"mcts": {"probe_enabled": enabled}}))
                factory = build_programmer_feedback_mcp(
                    config_path=config,
                    profile_path=config,
                    catalog=SimpleNamespace(lock_path=root / "lock"),
                    task=SimpleNamespace(name="Cummin", slug="cummin"),
                    physical_device=0,
                    run_dir=root,
                    command_timeout=900,
                )
                path = factory(
                    workspace, CandidateRequest("optimize", "parent", "SUCCESS")
                )
                server = json.loads(path.read_text())["mcpServers"][
                    "cannbench_feedback"
                ]
                self.assertEqual("probe_perf" in server["enabled_tools"], enabled)
                self.assertEqual("--allow-probe-perf" in server["args"], enabled)

    def test_positive_summary_cannot_cover_duplicate_or_missing_executed_cases(self):
        task = SimpleNamespace(
            name="Cummin", slug="cummin", function_name="cummin", case_count=2
        )
        checks = {
            name: {"status": "passed"}
            for name in ("structure", "range", "gather", "prefix", "reference")
        }

        def case(number):
            return {
                "case_id": f"level2/cummin_{number}",
                "status": "success",
                "accuracy": {
                    "passed": True,
                    "output_results": [
                        {"name": "values", "passed": True},
                        {"name": "indices", "passed": True, "checks": checks},
                    ],
                },
            }

        cases = [case(1), case(2)]
        payload = {"operators": [{"operator": "Cummin", "cases": cases}]}
        self.assertFalse(positive_correctness_problems(payload, task))
        cases[1]["case_id"] = cases[0]["case_id"]
        self.assertTrue(positive_correctness_problems(payload, task))
        cases[1]["case_id"] = "level2/cummin_2"
        checks["reference"]["status"] = "skipped"
        self.assertTrue(positive_correctness_problems(payload, task))
        checks["reference"]["status"] = "passed"
        cases[1]["accuracy"]["output_results"][0]["checks"] = {
            "elementwise": {"status": "skipped"}
        }
        self.assertTrue(positive_correctness_problems(payload, task))
        performance = {
            "case_count": 2,
            "comparable_cases": 2,
            "speedup_vs_official_baseline": 2,
            "cases": [{"case_id": "1"}, {"case_id": "level2/cummin_1"}],
        }
        self.assertIsNotNone(comparable_performance_problem(performance, 2))
        performance["cases"][1]["case_id"] = "level2/cummin_2"
        self.assertIsNone(comparable_performance_problem(performance, 2))

    def test_slow_diagnostics_fit_and_impossible_or_unknown_costs_are_explicit(self):
        plan = plan_sampling(
            [98e6],
            timeout=1800,
            warmup=1,
            active=3,
            passes=2,
            validation_calls=2,
            reserve_seconds=90,
        )
        self.assertTrue(plan["fits_estimate"])
        self.assertLess(plan["estimated_execution_seconds"], 1710)
        probe = plan_sampling([98e6, 5e5], timeout=120, warmup=10, active=10)
        self.assertEqual((probe["warmup"], probe["active"]), (0, 1))
        self.assertFalse(probe["fits_estimate"])
        unknown = plan_sampling([None], timeout=120, warmup=2, active=5)
        self.assertIsNone(unknown["fits_estimate"])
        self.assertFalse(unknown["estimate_complete"])

    @unittest.skipIf(parse_case_profile is None, "user-provided diagnostic profiler not present")
    def test_parser_uses_declared_active_count_for_multi_kernel_steps(self):
        rows = [
            {"name": name, "type": "AI_VECTOR_CORE", "step": None}
            for _ in range(3)
            for name in ("phase1", "phase2")
        ]
        self.assertEqual(_infer_step_ids(rows, 3), "repeated_kernel_sequence")
        self.assertEqual([row["step"] for row in rows], ["0", "0", "1", "1", "2", "2"])
        broken = [
            {"name": name, "step": None}
            for name in ("a", "b", "a", "b", "a", "different")
        ]
        self.assertIsNone(_infer_step_ids(broken, 3))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "kernel_details.csv").write_text(
                "Name,Duration(us),Start Time(us),Stream ID,Task ID\nkernel,10,0,0,1\n"
            )
            single = parse_case_profile(
                path, path, official_elapsed_us=10, active_steps=1
            )
            self.assertIsNone(single["max_kernel_cv_pct"])
            self.assertIsNone(single["unstable"])
            self.assertNotEqual(single["confidence"], "high")

    @unittest.skipIf(parse_case_profile is None, "user-provided diagnostic profiler not present")
    def test_profile_keeps_mac_activity_separate_from_core_occupancy(self):
        from cannbench_adapter.profiler_metrics import _runtime_kernel

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            pipe, memory = path / "pipe", path / "memory"
            pipe.mkdir()
            memory.mkdir()
            (pipe / "kernel_details.csv").write_text(
                "Name,Duration(us),Accelerator Core,Block Dim,Mix Block Dim,aic_mac_ratio,aic_scalar_ratio,cube_utilization(%)\n"
                + "main,100,AI_CORE,24,0,0,1,89.812\n" * 3
            )
            (memory / "kernel_details.csv").write_text(
                "Name,Duration(us),Accelerator Core,aic_read_main_memory_datas(KB)\n"
                + "main,100,AI_CORE,8\n" * 3
            )
            profile = parse_case_profile(pipe, memory, official_elapsed_us=100, active_steps=3)
            kernel = _runtime_kernel(profile["kernels"][0])
            metrics = kernel["hardware_metrics"]
            self.assertEqual(metrics["cube_active_pct"]["value"], 0)
            self.assertEqual(metrics["cube_core_utilization_pct"]["value"], 89.812)
            self.assertEqual(metrics["cube_active_pct"]["source_columns"], ["aic_mac_ratio"])
            self.assertEqual(metrics["cube_active_pct"]["collection_pass"], "pipe")
            self.assertEqual(metrics["cube_active_pct"]["sample_count"], 3)
            self.assertEqual(kernel["accelerator_cores"], ["AI_CORE"])
            self.assertEqual(kernel["block_dims"], [24])
            self.assertEqual(kernel["mix_block_dims"], [0])

    @unittest.skipIf(parse_case_profile is None, "user-provided diagnostic profiler not present")
    def test_core_occupancy_alone_does_not_supply_mac_activity(self):
        from cannbench_adapter.profiler_metrics import _canonical_metrics, _PIPE_METRICS, _runtime_kernel

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "kernel_details.csv").write_text(
                "Name,Duration(us),cube_utilization(%)\nmain,100,0.5\n"
            )
            profile = parse_case_profile(path, path, official_elapsed_us=100, active_steps=1)
            kernel = _runtime_kernel(profile["kernels"][0])
            self.assertFalse(kernel["hardware_metrics"]["cube_active_pct"]["available"])
            self.assertEqual(kernel["hardware_metrics"]["cube_core_utilization_pct"]["value"], 0.5)
        # A percent-labelled low occupancy must not be multiplied by 100.
        canonical = _canonical_metrics(
            [{"cube_utilization_pct": 0.5}], _PIPE_METRICS, source="fixture", unavailable_reason="missing"
        )
        self.assertEqual(canonical["cube_core_utilization_pct"]["value"], 0.5)
        self.assertFalse(canonical["cube_activity_pct"]["available"])
        # Previously emitted summaries may have put occupancy into this field.
        historical = _runtime_kernel({"metrics": {"cube_active_pct": {
            "available": True, "value": 89.812, "unit": "percent", "source_column": "cube_utilization(%)"
        }}})
        self.assertFalse(historical["hardware_metrics"]["cube_active_pct"]["available"])
        self.assertEqual(historical["hardware_metrics"]["cube_core_utilization_pct"]["value"], 89.812)

    def test_complete_matrix_is_bound_to_parent_not_latest_sibling(self):
        request = CandidateRequest(
            "optimize", "parent", "SUCCESS", parent_source_ref="archive"
        )
        objects = {
            "parent": {
                "source_tree_sha256": "tree",
                "result": {
                    "wheel_sha256": "wheel",
                    "cases": [
                        {"case_id": "cummin_1", "passed": True, "elapsed_us": 100}
                    ],
                },
            },
            "latest": {"result": {"cases": [{"case_id": "cummin_1", "elapsed_us": 1}]}},
        }
        public = [
            {"case_id": i, "input_shape": [[363, 367, 373]], "attrs": {"dim": 1}}
            for i in range(1, 21)
        ]
        view = workspace_feedback(request, objects, public)
        self.assertEqual(view["parent"]["node_id"], "parent")
        self.assertEqual(len(view["case_matrix"]), 20)
        self.assertEqual(view["case_matrix"][0]["elapsed_us"], 100)
        self.assertEqual(view["case_matrix"][1]["state"], "unknown")
        self.assertEqual(view["case_matrix"][0]["layout"]["outer"], 363)
        self.assertEqual(view["case_matrix"][0]["layout"]["inner"], 373)

    def test_single_turn_preserves_programmer_trace_and_state(self):
        script = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-delivery 1.0"; exit 0; fi
cat >/dev/null
printf changed >kernel.cpp
printf '{"type":"result","result":"SUMMARY: actual source and unresolved scope","is_error":false}\\n'
"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "fake-cli"
            binary.write_text(script)
            binary.chmod(0o755)

            def prepare(request, root=root):
                workspace = root / "candidate"
                workspace.mkdir()
                (workspace / "kernel.cpp").write_bytes(b"inherited")
                return workspace

            programmer = CandidateService(
                "claude_code",
                root / "workspaces",
                "kernel.cpp",
                config={
                    "agent": {
                        "backend": "claude_code",
                        "permission_mode": "acceptEdits",
                    }
                },
                prepare_workspace=prepare,
            )

            class Evaluator:
                calls = 0

                def evaluate(self, submission):
                    self.calls += 1
                    return EvaluationResult(status=INCORRECT)

            evaluator = Evaluator()
            controller = build_mcts_controller(
                MCTSConfig(max_search_steps=1),
                programmer,
                evaluator,
                run_dir=root / "run",
            )
            with patch.dict(os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(binary)}):
                report = controller.run_search()
            self.assertEqual(report.stop_reason, "run_budget")
            self.assertEqual(report.generation_attempts, 1)
            self.assertEqual(report.llm_sessions_used, 1)
            self.assertEqual(evaluator.calls, 1)
            traces = sorted((root / "candidate/traces").glob("*.jsonl"))
            self.assertEqual([p.name for p in traces], ["programmer.jsonl"])
            restored = CandidateService(
                "claude_code", root / "other", "kernel.cpp"
            )
            restored.restore_state(programmer.get_state())
            self.assertEqual(restored.calls, 1)

    def test_actual_cli_timeout_distinguishes_equal_task_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "cli"
            binary.write_text("""#!/bin/sh
if [ "$1" = "--version" ]; then echo fake; exit 0; fi
cat >/dev/null
touch invoked
sleep 2
""")
            binary.chmod(0o755)
            for index, (remaining, expected_budget_stop, prompt_delay) in enumerate(
                ((0.1, True, 0), (10.0, False, 0), (0.1, True, 0.15))
            ):
                with self.subTest(remaining=remaining, prompt_delay=prompt_delay):
                    workspace_root = root / str(index)
                    programmer = CandidateService(
                        "claude_code", workspace_root, "kernel.cpp",
                        config={"agent": {"permission_mode": "acceptEdits"}},
                        timeout_seconds=0.1,
                        prompt_builder=lambda *_, delay=prompt_delay: (time.sleep(delay) or "test"),
                    )
                    with patch.dict(os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(binary)}):
                        output = programmer.generate(CandidateRequest(
                            "initial", "ROOT", "ROOT",
                            extra={"remaining_wall_seconds": remaining},
                        ))
                    self.assertEqual(output.budget_exhausted, expected_budget_stop)
                    self.assertEqual(output.infrastructure, not expected_budget_stop)
                    self.assertEqual(output.failure_kind,
                                     "budget_deadline" if expected_budget_stop else "backend_unresponsive_timeout")
                    if prompt_delay:
                        self.assertFalse((workspace_root / "candidate-0001/invoked").exists())


if __name__ == "__main__":
    unittest.main()
