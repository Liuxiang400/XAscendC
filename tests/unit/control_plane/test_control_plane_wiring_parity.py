"""W0 parity harness for the production service wiring.

The legacy role classes remain in-tree as implementation references; these
tests pin the two identities that must not change when a session is wired
through ``assemble_services``:

* planner prompts and materialised workspaces are byte-identical;
* the assembled services can drive the controller through the same
  event/checkpoint/report path as direct test dependencies.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cannbench_adapter.source_archive import pack_source

from control_plane import assembly
from control_plane.configuration import ResolvedConfig, load_config
from control_plane.context.builder import ContextBuilder
from control_plane.context.workspace import WorkspaceManager
from control_plane.contracts.planning import (
    INITIAL,
    OPTIMIZE,
    PlanningRequest,
    fallback_initial_plans,
    fallback_optimization_plan,
)
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.controller import MctsController
from substrate.base import InvocationResult
from substrate.runner import SessionRunner
from control_plane.persistence.run_store import RunStore
from control_plane.services.planning import PlanningService
from substrate.registry import role_backend
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator


def _file_hashes(root: Path) -> dict:
    root = Path(root)
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


class _CapturingBackend:
    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    def invoke(self, request):
        self.requests.append(request)
        return InvocationResult(
            "completed",
            "parity-fixture",
            0,
            False,
            final_message=json.dumps(self.payload),
        )


class PlannerParityTests(unittest.TestCase):
    """PlanningService reproduces byte-identical prompts and materials."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = self.root / "task"
        self.task.mkdir()
        (self.task / "cases.yaml").write_text("cases: [{case_id: 1}]\n", encoding="utf-8")
        (self.task / "desc.md").write_text("fixture task\n", encoding="utf-8")
        parent = self.root / "parent" / "submission"
        parent.mkdir(parents=True)
        (parent / "kernel.cpp").write_text("void kernel() {}\n", encoding="utf-8")
        self.parent_source = pack_source(parent)
        self.parent_sha = hashlib.sha256(self.parent_source).hexdigest()

    def _run(self, request, payload, service_root: Path):
        backend = _CapturingBackend(payload)
        service = PlanningService(
            SessionRunner(backend),
            context_builder=ContextBuilder("Op", timeout_seconds=1200),
            workspace_manager=WorkspaceManager(),
            planning_dir=service_root,
        )
        return backend, service.plan(request)

    def test_planning_prompt_and_material_are_deterministic(self) -> None:
        with self.subTest("initial planning"):
            request = PlanningRequest(
                phase=INITIAL,
                task_name="Op",
                available_plans=2,
                max_families=2,
                task_material_dir=self.task,
                memory_excerpt="prior verified experience",
            )
            payload = {"families": [fallback_initial_plans(1)[0].to_dict()]}
            first_backend, first_plans = self._run(
                request, payload, self.root / "first-initial"
            )
            second_backend, second_plans = self._run(
                request, payload, self.root / "second-initial"
            )
            self.assertEqual(
                first_backend.requests[0].prompt, second_backend.requests[0].prompt
            )
            self.assertEqual(
                _file_hashes(self.root / "first-initial" / "initial-0001"),
                _file_hashes(self.root / "second-initial" / "initial-0001"),
            )
            self.assertEqual(
                [plan.to_dict() for plan in first_plans],
                [plan.to_dict() for plan in second_plans],
            )
        with self.subTest("optimization planning"):
            request = PlanningRequest(
                phase=OPTIMIZE,
                task_name="Op",
                available_plans=1,
                family_id="family-a",
                task_material_dir=self.task,
                parent_node_id="node-000001",
                parent_status="SUCCESS",
                parent_source=self.parent_source,
                parent_source_sha256=self.parent_sha,
                parent_speedup=1.25,
                feedback="repair the observed hot loop",
                formal_report={
                    "status": "success",
                    "final_passed": True,
                    "cases": [{"case_number": 1, "elapsed_us": 10, "baseline_perf_us": 20}],
                },
                profile={"status": "collected", "report": {"counters": {"a": 1}}},
                profile_status="collected",
                recent_candidates=({"node_id": "node-000001", "speedup": 1.25},),
                other_best_candidates=({"node_id": "node-000002", "speedup": 1.4},),
                plan_kind="replan",
                parent_performance_status="complete",
                parent_observed_cases=({"case_number": 1, "elapsed_us": 10},),
                parent_deviations=({"step_id": "step-1", "reason": "tail case"},),
            )
            payload = {
                "plans": [
                    fallback_optimization_plan(family_id="family-a", target_cases=(1,)).to_dict()
                ]
            }
            first_backend, first_plans = self._run(
                request, payload, self.root / "first-optimize"
            )
            second_backend, second_plans = self._run(
                request, payload, self.root / "second-optimize"
            )
            self.assertEqual(
                first_backend.requests[0].prompt, second_backend.requests[0].prompt
            )
            self.assertEqual(
                _file_hashes(self.root / "first-optimize" / "optimize-0001"),
                _file_hashes(self.root / "second-optimize" / "optimize-0001"),
            )
            self.assertEqual(
                [plan.to_dict() for plan in first_plans],
                [plan.to_dict() for plan in second_plans],
            )


class AssemblyParityTests(unittest.TestCase):
    """The assembled services are the production path the controller consumes."""

    def test_same_operator_parallel_runs_do_not_share_material_or_profile_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = load_config(Path("control_plane/config/experiment.json.example"))
            config["conditions"]["full"].update(
                auto_profile=False, track_performance=False, memory=False
            )
            config["memory"] = {"backend": "canonical"}
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config))
            task = SimpleNamespace(name="Softmax", slug="softmax", level="L2", function_name="softmax")
            catalog = SimpleNamespace(get=lambda _: task, lock_path=root / "lock.json")
            profile = SimpleNamespace(hardware="910b2", docker_image="image",
                                      lock_path=catalog.lock_path, expected_operators=1)
            # Identical basenames model A/B run trees; the full run path must
            # own the material and writable diagnostic output.
            runs = [root / arm / "softmax" for arm in ("empty", "memory")]
            barrier = threading.Barrier(2)

            def prepare_fixture(_profile, _catalog, _name, workspace, **_kwargs):
                barrier.wait(timeout=5)
                (workspace / "task").mkdir(parents=True)
                (workspace / "task/cases.yaml").write_text("cases: [{case_id: 1}]\n")

            def assemble(run):
                return assembly.assemble_services(
                    resolved_config=ResolvedConfig.resolve(config, "full", 0),
                    run_dir=run, operator=task.name, catalog=catalog, profile=profile,
                    task=task, config_path=config_path, profile_path=config_path,
                )

            with patch.object(assembly, "prepare_task_workspace", side_effect=prepare_fixture), \
                 patch.object(assembly, "ROOT", root / "project"), \
                 ThreadPoolExecutor(max_workers=2) as pool:
                services = list(pool.map(assemble, runs))

            for run, service in zip(runs, services):
                self.assertTrue(service.workspace.is_relative_to(run))
                self.assertTrue(service.task_material_dir.is_relative_to(run))
                profile_root = service.diagnostic_service.collector.profile_root
                self.assertTrue(profile_root.is_relative_to(run))
                profile_root.mkdir(parents=True)
                (profile_root / "same-source.json").write_text(run.parent.name)
            # Identically named cache artifacts cannot overwrite another arm.
            self.assertEqual([
                (service.diagnostic_service.collector.profile_root / "same-source.json").read_text()
                for service in services
            ], ["empty", "memory"])

    def test_assemble_services_builds_controller_ready_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = load_config(Path("control_plane/config/experiment.json.example"))
            config["controller"] = {"kind": "mcts"}
            config["conditions"]["full"].update(
                auto_profile=False, track_performance=False, memory=False
            )
            config["memory"] = {"backend": "canonical"}
            config["agent"].update(
                codex_binary=str(root / "fake-codex"),
                codex_home=str(root / "codex-home"),
            )
            config_path = root / "experiment.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            resolved = ResolvedConfig.resolve(config, "full", 0)

            task = SimpleNamespace(
                name="Op", slug="op", level="L1", function_name="op"
            )
            catalog = SimpleNamespace(get=lambda _: task, lock_path=root / "lock.json")
            profile = SimpleNamespace(
                hardware="910b2",
                docker_image="image",
                lock_path=root / "lock.json",
                expected_operators=1,
            )

            def prepare_fixture(_profile, _catalog, _name, workspace, **_kwargs):
                (workspace / "task").mkdir(parents=True, exist_ok=True)
                (workspace / "task" / "cases.yaml").write_text(
                    "cases: [{case_id: 1}]\n", encoding="utf-8"
                )

            run_dir = root / "run"
            with patch.object(
                assembly, "prepare_task_workspace", side_effect=prepare_fixture
            ), patch.object(assembly, "ROOT", root):
                services = assembly.assemble_services(
                    resolved_config=resolved,
                    run_dir=run_dir,
                    operator="Op",
                    catalog=catalog,
                    profile=profile,
                    task=task,
                    config_path=config_path,
                    profile_path=config_path,
                )

            self.assertIs(services.source_store, services.run_store.sources)
            self.assertTrue(callable(services.candidate_service.generate))
            self.assertTrue(callable(services.planning_service.plan))
            self.assertTrue(callable(services.diagnostic_service.collect))
            self.assertTrue(callable(services.evaluation_service.evaluate))
            self.assertTrue(callable(services.memory_service.record_proposal))
            self.assertEqual(services.programmer_kind, "codex")
            self.assertEqual(services.planner_kind, "codex")

            # Drive the assembled CandidateService through a device-free
            # backend that writes a submission tree.
            class _SourceBackend:
                def invoke(self, request):
                    return InvocationResult(
                        "completed", "fixture", 0, False,
                        final_message="SUMMARY: fixture source",
                    )

            class _Registry:
                def create(self, *args, **kwargs):
                    return _SourceBackend()

            def prepare_candidate(_request):
                workspace = run_dir / "workspaces" / "candidate-0001"
                (workspace / "submission").mkdir(parents=True, exist_ok=True)
                (workspace / "submission" / "kernel.cpp").write_text(
                    "void kernel() {}\n", encoding="utf-8"
                )
                return workspace

            services.candidate_service.registry = _Registry()
            services.candidate_service.prepare_workspace = prepare_candidate
            services.candidate_service.mcp_config_factory = None
            services.candidate_service.tool_policy_factory = None
            controller = MctsController(
                config=MCTSConfig(
                    max_search_steps=1,
                    candidates_per_iteration=1,
                    min_family_candidates=1,
                ),
                programmer=services.candidate_service,
                evaluator=FakeEvaluator(),
                store=RunStore(run_dir),
                planner=None,
                profile_collector=services.diagnostic_service,
                memory_service=services.memory_service,
            )
            report = controller.run_search()
            self.assertGreaterEqual(report.total_nodes, 1)
            self.assertTrue((run_dir / "events.jsonl").is_file())
            self.assertTrue((run_dir / "checkpoints" / "latest.json").is_file())

    def test_example_configs_wire_planner_medium_and_programmer_high_defaults(self) -> None:
        for rel_path in (
            "control_plane/config/experiment.json.example",
            "control_plane/config/experiment.slurm.example",
        ):
            with self.subTest(config=rel_path):
                config = load_config(Path(rel_path))
                resolved = ResolvedConfig.resolve(config, "full", 0)
                self.assertEqual(resolved.backend, "codex")
                self.assertEqual(config["agent"]["effort"], "high")
                self.assertEqual(config["agent"]["session_timeout_seconds"], 2400)
                prog_kind, prog_cfg = role_backend(config, "programmer")
                plan_kind, plan_cfg = role_backend(config, "planner")
                self.assertEqual(prog_kind, "codex")
                self.assertEqual(prog_cfg["agent"]["effort"], "high")
                self.assertEqual(prog_cfg["agent"]["session_timeout_seconds"], 2400)
                self.assertEqual(plan_kind, "codex")
                self.assertEqual(plan_cfg["agent"]["effort"], "medium")
                self.assertEqual(plan_cfg["agent"]["session_timeout_seconds"], 1200)


if __name__ == "__main__":
    unittest.main()
