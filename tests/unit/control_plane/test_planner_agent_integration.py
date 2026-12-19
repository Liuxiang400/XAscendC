"""Planner role end-to-end with a fake CLI backend (no LLM, no device).

This is the entry-level check that the real ``PlanningService`` materials,
prompt, backend invocation, prompt/hash trace files and plan parsing work
together for both planning phases.  It complements the controller-level fakes:
here the planner workspace material is actually written and the backend-layer
prompt identity files are actually produced.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from cannbench_adapter.source_archive import pack_source
from control_plane.context.builder import ContextBuilder
from control_plane.context.workspace import WorkspaceManager
from substrate.registry import default_registry
from substrate.runner import SessionRunner
from control_plane.services.planning import PlanningService
from control_plane.contracts.planning import (
    INITIAL,
    OPTIMIZE,
    PlanningRequest,
    formal_case_report,
)
from tests.support.cannbench_profiler import write_final

REPORT_DIGEST = "40e657e876159f5d"
REPORT_RUN_ID = "20261017T164912Z-1e373c93"

PLANNER_SCRIPT = '''#!/usr/bin/env python3
import json
import sys

if "--version" in sys.argv[1:]:
    print("fake-planner 1.0")
    sys.exit(0)
prompt = sys.stdin.read()
open("prompt.txt", "w", encoding="utf-8").write(prompt)
if "kernel architect" in prompt:
    payload = {"families": [
        {
            "family_id": "vector-tiling", "name": "Vector tiling",
            "bottleneck": {"kind": "memory", "basis": "large contiguous input", "inference": True},
            "compute_unit": "vector", "work_partition": "output rows per core",
            "dataflow": "GM -> UB -> vector -> GM", "output_ownership": "exclusive rows",
            "sync_model": "none", "resource_limits": "two UB buffers",
            "applicable_shapes": "all cases", "target_cases": [1, 2],
            "change": "Implement a tiled vector kernel.",
            "source_locations": ["csrc/ops/op/op_kernel/kernel.cpp"],
            "validation_focus": "case 2 and one regression",
            "hardware_risk": "UB overflow on the largest case",
            "required_steps": [
                {"id": "stage-input", "kind": "data_movement",
                 "markers": ["ub_staging"], "applies_to_cases": [1, 2]},
                {"id": "vector-compute", "kind": "compute", "markers": ["vector_path"]},
            ],
            "complexity": {"input_reads": "one staged read per tile",
                           "scalar_ops_bound": "tail only", "work_growth": "linear",
                           "repeated_scan": False},
            "fallback": {"allowed": True, "scope_cases": [2],
                         "condition": "tail case only"},
            "falsifiers": [{"condition": "case 2 regresses", "action": "replan"}],
        },
        {
            "family_id": "cube-vector", "name": "Cube vector mix",
            "bottleneck": {"kind": "compute", "basis": "contraction heavy", "inference": True},
            "compute_unit": "mix", "work_partition": "cube blocks",
            "dataflow": "GM -> L1 -> L0 -> Cube -> UB -> GM", "output_ownership": "cube block",
            "sync_model": "pipeline barriers", "resource_limits": "L1/L0 tiles",
            "applicable_shapes": "matrix-like cases", "target_cases": [1],
            "change": "Use Cube for the dominant contraction.",
            "source_locations": ["csrc/ops/op/op_kernel/cube.cpp"],
            "validation_focus": "case 1 and dtype regression",
            "hardware_risk": "L1 capacity",
            "required_steps": [
                {"id": "cube-contraction", "markers": ["typed_atomic"]},
            ],
            "complexity": {"input_reads": "tiled contraction", "scalar_ops_bound": "epilogue only",
                           "work_growth": "cubic", "repeated_scan": False},
            "fallback": {"allowed": False, "condition": "no fallback"},
            "falsifiers": [{"condition": "L1 does not fit", "action": "replan"}],
        },
    ]}
elif "performance planner" in prompt:
    payload = {"plans": [
        {
            "title": "Double buffer the input DMA",
            "bottleneck": {"kind": "memory", "basis": "profile copy dominates", "inference": False},
            "target_cases": [1, 3],
            "change": "Double-buffer input tiles and overlap DMA with vector compute.",
            "source_locations": ["csrc/ops/op/op_kernel/kernel.cpp"],
            "work_partition": "keep output ownership",
            "resource_limits": "two UB input buffers",
            "validation_focus": "cases 1 and 3 plus case 2 regression",
            "hardware_risk": "queue depth on small tiles",
            "required_steps": [
                {"id": "double-buffer", "kind": "data_movement", "markers": ["ub_staging"]},
            ],
            "complexity": {"input_reads": "two staged reads", "scalar_ops_bound": "none",
                           "work_growth": "linear", "repeated_scan": False},
            "fallback": {"allowed": False, "condition": "none"},
            "falsifiers": [{"condition": "no overlap gain", "action": "replan"}],
        },
        {
            "title": "Increase the tile width",
            "bottleneck": {"kind": "memory", "basis": "profile memory access ratio", "inference": False},
            "target_cases": [4],
            "change": "Widen the contiguous tile while keeping the block count.",
            "source_locations": ["csrc/host/tiling.cpp"],
            "work_partition": "same block ownership",
            "resource_limits": "UB footprint unchanged",
            "validation_focus": "case 4 plus one regression",
            "hardware_risk": "tail handling",
            "required_steps": [
                {"id": "wider-tile", "kind": "data_movement", "markers": ["ub_staging", "vector_path"]},
            ],
            "complexity": {"input_reads": "same total", "scalar_ops_bound": "none",
                           "work_growth": "linear", "repeated_scan": False},
            "fallback": {"allowed": False, "condition": "none"},
            "falsifiers": [{"condition": "tail regression", "action": "revert tile width"}],
        },
    ]}
else:
    sys.exit(4)
print(json.dumps({
    "session_id": "planner",
    "type": "result",
    "result": json.dumps(payload),
    "is_error": False,
    "stop_reason": "end_turn",
}))
'''


def agent_config() -> dict:
    return {
        "agent": {
            "backend": "claude_code",
            "permission_mode": "acceptEdits",
            "session_timeout_seconds": 30,
        },
        "experiment": {},
    }


def build_planning_service(root: Path, config: dict, timeout: float) -> PlanningService:
    """Real planner service over the fake CLI backend."""
    return PlanningService(
        runner=SessionRunner(
            default_registry.create(config["agent"]["backend"], config)
        ),
        context_builder=ContextBuilder(
            task_name="Cummin",
            timeout_seconds=timeout,
            child_env=dict(config["agent"].get("env") or {}),
        ),
        workspace_manager=WorkspaceManager(),
        planning_dir=root,
        timeout_seconds=timeout,
    )


def write_task_material(root: Path) -> Path:
    task = root / "task"
    task.mkdir(parents=True)
    (task / "proto.yaml").write_text("operator: {name: Cummin}\n")
    (task / "cases.yaml").write_text("- case_id: 1\n")
    (task / "evidence_contract.md").write_text("# evidence material\n")
    return task


def write_submission(root: Path) -> tuple[Path, bytes, str]:
    submission = root / "source" / "submission"
    (submission / "csrc").mkdir(parents=True)
    (submission / "csrc" / "kernel.cpp").write_bytes(b"kernel")
    source = pack_source(submission)
    return submission, source, hashlib.sha256(source).hexdigest()


def write_candidate_reports(root: Path) -> dict:
    """Raw adapter summary + the official report files it references."""
    run_dir = root / "evaluations" / "reports" / REPORT_DIGEST / "runs" / REPORT_RUN_ID
    final = write_final(run_dir)
    performance = run_dir / "cann_performance_eval_fixture.json"
    performance.write_text(
        json.dumps({"result_stage": "performance", "contains_performance": True, "operators": []}),
        encoding="utf-8",
    )
    manifest = run_dir / "evaluation_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evaluation_run_id": REPORT_RUN_ID,
                "wheel_sha256": "c" * 64,
                "source_tree_sha256": "e" * 64,
                "task_sha256": "a" * 64,
                "device": "0",
                "runtime": {
                    "device": 0,
                    "environment": {"LD_LIBRARY_PATH": "x" * 4096},
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "schema_version": 1,
        "status": "evaluated",
        "operator": "Op00",
        "function_name": "op_00",
        "final_passed": True,
        "official_evaluation_completed": True,
        "reports": {"final": str(final), "performance": str(performance)},
        "evaluation_run_id": REPORT_RUN_ID,
        "evaluation_run_dir": str(run_dir),
        "evaluation_manifest": str(manifest),
    }


class PlannerAgentIntegrationTests(unittest.TestCase):
    def test_run_deadline_reaches_backend_and_expired_request_never_invokes(self):
        deadline = time.monotonic() + 30
        with mock.patch.object(self.planner.runner, 'run', wraps=self.planner.runner.run) as run:
            self.run_planner(PlanningRequest(phase=INITIAL, task_name='Cummin',
                task_material_dir=self.task_material, deadline_monotonic=deadline))
            self.assertEqual(run.call_args.args[0].context.deadline_monotonic, deadline)
            calls = self.planner.llm_calls
            with self.assertRaisesRegex(TimeoutError, 'deadline exhausted'):
                self.run_planner(PlanningRequest(phase=INITIAL, task_name='Cummin',
                    deadline_monotonic=time.monotonic() - 1))
            self.assertEqual(run.call_count, 1)
            self.assertEqual(self.planner.llm_calls, calls)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.binary = self.root / "fake-planner"
        self.binary.write_text(PLANNER_SCRIPT)
        self.binary.chmod(
            self.binary.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH
        )
        self.task_material = write_task_material(self.root)
        self.planner = build_planning_service(
            self.root / "planning_workspaces", agent_config(), 30
        )

    def tearDown(self):
        self._tmp.cleanup()

    def run_planner(self, request):
        with mock.patch.dict(
            os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(self.binary)}
        ):
            return self.planner.plan(request)

    def test_initial_planning_material_prompt_and_trace_identity(self):
        plans = self.run_planner(
            PlanningRequest(
                phase=INITIAL,
                task_name="Cummin",
                available_plans=2,
                task_material_dir=self.task_material,
                max_families=2,
            )
        )
        self.assertEqual(len(plans), 2)
        self.assertEqual([plan.family_id for plan in plans], ["vector-tiling", "cube-vector"])
        self.assertTrue(all(plan.phase == INITIAL for plan in plans))
        self.assertTrue(all(plan.bottleneck_is_inference for plan in plans))
        # The fake planner emits the four contract fields; they survive parsing.
        self.assertEqual(
            [step["id"] for step in plans[0].required_steps],
            ["stage-input", "vector-compute"],
        )
        self.assertNotIn("markers", plans[0].required_steps[0])
        self.assertEqual(plans[0].complexity["work_growth"], "linear")
        self.assertIs(plans[0].fallback["allowed"], True)
        self.assertEqual(plans[0].falsifiers[0]["action"], "replan")
        self.assertEqual(self.planner.calls, 1)

        workspace = self.root / "planning_workspaces" / "initial-0001"
        self.assertTrue((workspace / "submission").is_dir())
        self.assertTrue((workspace / "task" / "proto.yaml").is_file())
        reference = workspace / "task" / "evidence_contract.md"
        self.assertTrue(reference.is_file())
        request_payload = json.loads((workspace / "planning_request.json").read_text())
        self.assertEqual(request_payload["phase"], INITIAL)
        self.assertEqual(request_payload["available_plans"], 2)
        self.assertEqual(request_payload["plan_kind"], "")
        self.assertNotIn("parent_plan_execution", request_payload)
        prompt = (workspace / "prompt.txt").read_text()
        self.assertIn("kernel architect", prompt)
        self.assertNotIn("performance planner", prompt)
        self.assertNotIn("falsification protocol", prompt)
        for text in (
            "required_steps",
            "complexity",
            "fallback",
            "falsifiers",
            "falsifiable conditions",
        ):
            self.assertIn(text, prompt)
        # Prompt identity + evidence material hashes are written by the
        # backend process layer for every planner invocation.
        metadata = json.loads(
            (workspace / "traces" / "planner.prompt.json").read_text()
        )
        self.assertEqual(
            metadata["prompt_sha256"],
            hashlib.sha256(prompt.encode()).hexdigest(),
        )
        self.assertEqual(
            metadata["materials_sha256"]["task/evidence_contract.md"],
            hashlib.sha256(reference.read_bytes()).hexdigest(),
        )

    def test_optimization_planning_materials_report_and_profile_status(self):
        _submission, source, source_sha = write_submission(self.root)
        plans = self.run_planner(
            PlanningRequest(
                phase=OPTIMIZE,
                task_name="Cummin",
                available_plans=2,
                task_material_dir=self.task_material,
                family_id="vector-tiling",
                parent_node_id="node-000004",
                parent_status="SUCCESS",
                parent_source=source,
                parent_source_sha256=source_sha,
                parent_speedup=1.25,
                # A SUCCESS parent's formal performance is complete: this is a
                # tune request, not a partial-performance replan.
                parent_performance_status="complete",
                formal_report={
                    "status": "correctness_passed",
                    "final_passed": True,
                    "cases": [
                        {"case_id": 1, "status": "success", "elapsed_us": 10.0,
                         "baseline_perf_us": 5.0, "speedup": 0.5},
                        {"case_id": 2, "status": "success", "elapsed_us": 4.0,
                         "baseline_perf_us": 5.0, "speedup": 1.25},
                    ],
                },
                profile=None,
                profile_status="budget_exhausted",
                profile_error="diagnostic collection budget exhausted (60/60)",
                recent_candidates=({"node_id": "node-000003", "status": "INCORRECT"},),
                other_best_candidates=({"node_id": "node-000002", "status": "SUCCESS", "speedup": 1.1},),
                feedback="parent correctness passed; one earlier optimize regressed",
                memory_excerpt="Prior Unsorted lesson: stage IDs once and preserve exact int64 sums.",
            )
        )
        self.assertEqual(len(plans), 2)
        self.assertEqual([plan.family_id for plan in plans], ["vector-tiling", "vector-tiling"])
        self.assertEqual(plans[0].target_cases, (1, 3))
        self.assertEqual(plans[0].required_steps[0]["id"], "double-buffer")
        self.assertNotIn("markers", plans[1].required_steps[0])
        self.assertEqual(self.planner.calls, 1)

        workspace = self.root / "planning_workspaces" / "optimize-0001"
        self.assertTrue((workspace / "submission" / "csrc" / "kernel.cpp").is_file())
        report = json.loads((workspace / "reports" / "formal_result.json").read_text())
        self.assertEqual(len(report["cases"]), 2)
        profile = json.loads((workspace / "profile.json").read_text())
        self.assertEqual(profile["status"], "budget_exhausted")
        self.assertIn("budget exhausted", profile["error"])
        history = json.loads((workspace / "history.json").read_text())
        self.assertEqual(len(history["recent_candidates"]), 1)
        self.assertEqual(len(history["other_branch_best"]), 1)
        self.assertIn("earlier optimize regressed", (workspace / "feedback.txt").read_text())
        prompt = (workspace / "prompt.txt").read_text()
        self.assertIn("performance planner", prompt)
        self.assertIn("stage IDs once and preserve exact int64 sums", prompt)
        traced_prompt = (workspace / "traces" / "planner.prompt.md").read_text()
        self.assertEqual(prompt, traced_prompt)
        metadata = json.loads((workspace / "traces" / "planner.prompt.json").read_text())
        self.assertEqual(metadata["prompt_sha256"], hashlib.sha256(prompt.encode()).hexdigest())
        self.assertIn("profile", prompt.lower())
        self.assertIn("feedback.txt", prompt)
        self.assertNotIn("one implementation turn", prompt)
        self.assertIn("may be delivered in explicit implementation steps", prompt)
        for text in ("required_steps", "complexity", "fallback", "falsifiers"):
            self.assertIn(text, prompt)
        # A pure tune request carries no replan directive.
        self.assertNotIn("REPLAN REQUEST", prompt)

    def test_replan_request_carries_partial_evidence_and_inherited_contract(self):
        _submission, source, source_sha = write_submission(self.root)
        plans = self.run_planner(
            PlanningRequest(
                phase=OPTIMIZE,
                task_name="UnsortedSegmentSum",
                available_plans=1,
                task_material_dir=self.task_material,
                family_id="scalar-fallback",
                parent_node_id="node-000021",
                parent_status="CORRECT_PERF_PARTIAL",
                parent_source=source,
                parent_source_sha256=source_sha,
                plan_kind="replan",
                parent_performance_status="extremely_slow",
                parent_observed_cases=(
                    {"case_number": 2, "elapsed_us": 1007668.15, "reason": "gate_threshold"},
                    {"case_number": 3, "elapsed_us": None, "reason": "perf_timeout"},
                ),
                parent_deviations=(
                    {
                        "step_id": "stage-input",
                        "reason": "parent skipped UB staging and scanned GM per element",
                    },
                ),
            )
        )
        self.assertEqual(len(plans), 1)
        self.assertTrue(plans[0].required_steps)
        workspace = self.root / "planning_workspaces" / "optimize-0001"
        prompt = (workspace / "prompt.txt").read_text()
        self.assertIn("REPLAN REQUEST", prompt)
        self.assertIn("not a tile-tuning problem", prompt)
        self.assertIn("substantively different algorithm family", prompt)
        self.assertIn("case 2: 1007668.15 us", prompt)
        self.assertIn("case 3: no valid timing", prompt)
        self.assertIn("parent skipped UB staging", prompt)
        self.assertIn("carry them forward", prompt)
        request_payload = json.loads((workspace / "planning_request.json").read_text())
        self.assertEqual(request_payload["plan_kind"], "replan")
        self.assertEqual(request_payload["parent_performance_status"], "extremely_slow")
        self.assertEqual(
            [row["case_number"] for row in request_payload["parent_observed_cases"]],
            [2, 3],
        )
        self.assertNotIn("parent_plan_execution", request_payload)
        self.assertEqual(
            request_payload["parent_deviations"][0]["step_id"], "stage-input"
        )

    def test_unmeasured_partial_carries_measurement_note_not_algorithm_claim(self):
        _submission, source, source_sha = write_submission(self.root)
        plans = self.run_planner(
            PlanningRequest(
                phase=OPTIMIZE,
                task_name="UnsortedSegmentSum",
                available_plans=1,
                task_material_dir=self.task_material,
                family_id="scalar-fallback",
                parent_node_id="node-000021",
                parent_status="CORRECT_PERF_PARTIAL",
                parent_source=source,
                parent_source_sha256=source_sha,
                parent_performance_status="sampling_timeout",
                parent_observed_cases=(
                    {"case_number": 4, "elapsed_us": None, "reason": "gate_timeout"},
                ),
            )
        )
        self.assertEqual(len(plans), 1)
        workspace = self.root / "planning_workspaces" / "optimize-0001"
        prompt = (workspace / "prompt.txt").read_text()
        # Missing measurement must never become an algorithm-replacement order.
        self.assertNotIn("REPLAN REQUEST", prompt)
        self.assertNotIn("not a tile-tuning problem", prompt)
        self.assertNotIn("too slow for the target shapes", prompt)
        self.assertIn("MEASUREMENT-INCOMPLETE NOTE", prompt)
        self.assertIn("NOT evidence that the algorithm family is too slow", prompt)
        self.assertIn("performance_status=sampling_timeout", prompt)
        self.assertIn("no valid timing", prompt)
        request_payload = json.loads((workspace / "planning_request.json").read_text())
        self.assertEqual(request_payload["plan_kind"], "")
        self.assertEqual(request_payload["parent_performance_status"], "sampling_timeout")

    def test_optimization_material_carries_full_formal_cases_and_identity(self):
        _submission, source, source_sha = write_submission(self.root)
        raw = write_candidate_reports(self.root)
        formal_report = formal_case_report(raw, "SUCCESS")
        self.assertEqual(formal_report["report_status"], "available")

        plans = self.run_planner(
            PlanningRequest(
                phase=OPTIMIZE,
                task_name="Op00",
                available_plans=1,
                task_material_dir=self.task_material,
                family_id="vector-tiling",
                parent_node_id="node-000004",
                parent_status="SUCCESS",
                parent_source=source,
                parent_source_sha256=source_sha,
                parent_speedup=1.25,
                formal_report=formal_report,
                profile=None,
                profile_status="unavailable",
            )
        )
        self.assertEqual(len(plans), 1)

        workspace = self.root / "planning_workspaces" / "optimize-0001"
        text = (workspace / "reports" / "formal_result.json").read_text(encoding="utf-8")
        report = json.loads(text)
        self.assertEqual(report["report_status"], "available")
        self.assertEqual(report["performance_status"], "available")
        self.assertEqual(report["speedup"], 2.0)
        self.assertEqual(report["evaluation_run_id"], REPORT_RUN_ID)
        self.assertEqual(report["wheel_sha256"], "c" * 64)
        self.assertEqual(report["source_tree_sha256"], "e" * 64)
        self.assertEqual(report["task_sha256"], "a" * 64)
        self.assertEqual([case["case_number"] for case in report["cases"]], [1, 2, 3, 4])
        self.assertTrue(all(case["elapsed_us"] for case in report["cases"]))
        # The planner material is bounded: no local paths, runtime/environment
        # inventory or raw tensor payloads.
        self.assertNotIn(str(self.root), text)
        for leaked in ("environment", "LD_LIBRARY_PATH", "op_times", "outputs", "manifest"):
            self.assertNotIn(leaked, text)
        prompt = (workspace / "prompt.txt").read_text()
        self.assertIn("report_status", prompt)
        self.assertIn("performance_status", prompt)

    def test_missing_formal_report_material_is_explicitly_unavailable(self):
        _submission, source, source_sha = write_submission(self.root)
        formal_report = formal_case_report(
            {"status": "evaluated", "final_passed": True, "reports": {}}, "SUCCESS"
        )
        self.assertEqual(formal_report["report_status"], "unavailable")

        self.run_planner(
            PlanningRequest(
                phase=OPTIMIZE,
                task_name="Op00",
                available_plans=1,
                task_material_dir=self.task_material,
                family_id="vector-tiling",
                parent_node_id="node-000004",
                parent_status="SUCCESS",
                parent_source=source,
                parent_source_sha256=source_sha,
                formal_report=formal_report,
            )
        )

        workspace = self.root / "planning_workspaces" / "optimize-0001"
        report = json.loads((workspace / "reports" / "formal_result.json").read_text())
        self.assertEqual(report["report_status"], "unavailable")
        self.assertTrue(report["report_error"])
        self.assertEqual(report["cases"], [])
        self.assertIsNone(report["speedup"])
        self.assertIn("report_status", (workspace / "prompt.txt").read_text())

    def test_backend_failure_raises_instead_of_fabricating_plans(self):
        with mock.patch.dict(
            os.environ, {"ASCEND_EXP_CLAUDE_BIN": "/nonexistent-planner-binary"}
        ):
            with self.assertRaises(RuntimeError):
                self.planner.plan(
                    PlanningRequest(
                        phase=INITIAL,
                        task_name="Cummin",
                        available_plans=1,
                        task_material_dir=self.task_material,
                        max_families=1,
                    )
                )


if __name__ == "__main__":
    unittest.main()
