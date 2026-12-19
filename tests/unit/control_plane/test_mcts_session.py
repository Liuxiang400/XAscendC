"""Session assembly and budget accounting for the unified planner contract.

Covers:

* LLM-session budget accounting: planner calls are charged like programmer
  generations;
* MCTS budget parsing exposes the unified planner/profile keys and no legacy
  ``max_profile_sessions``;
* the controller-side (internal) profile collector replaces the removed
  profiler MCP service and every collection failure degrades to a status;
* ``tools.capabilities`` condition matrix (``auto_profile``) and executor
  allow-list contain no profiler role/tools;
* per-role backend resolution for ``programmer`` and ``planner`` only;
* deterministic submission-tree packaging, candidate workspace materialization
  and the linear/MCTS dispatch.

Run from the repository root:

    .venv/bin/python -m unittest tests.unit.control_plane.test_mcts_session -v
"""

from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from control_plane.tools import capabilities as _capabilities
from control_plane.controllers.mcts.config import budgets_from_config
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.controller import MctsController
from control_plane.persistence.run_store import RunStore
from control_plane.contracts.planning import fallback_initial_plans
from control_plane.controllers.mcts.termination import (
    TerminationPolicy,
    TerminationSnapshot,
)
from control_plane.run_budget import formal_eval_envelope_seconds
from control_plane.contracts.candidate import (
    OPTIMIZE,
    CandidateOutput,
)
from control_plane.contracts.evidence import SUCCESS, EvaluationResult
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer
from control_plane.adapters.cannbench_profile import ProfileCollection

from tests.support.mcts_checkpoint import FakePlanner


SEED = 29


def session_config(**overrides) -> MCTSConfig:
    values = {"min_family_candidates": 1}
    values.update(overrides)
    return MCTSConfig(**values)


class AlwaysSuccessEvaluator:
    def evaluate(self, submission):
        return EvaluationResult(status=SUCCESS, speedup=1.2, message="ok")

    def load_raw_result(self, sha):
        return {}


class UnifiedBudgetContractTests(unittest.TestCase):
    def test_policy_only_stops_on_target(self) -> None:
        policy = TerminationPolicy(target_speedup=1.0)
        reached = TerminationSnapshot(
            iteration=5, elapsed_seconds=0.0, generated_candidates=3,
            best_speedup=1.2,
        )
        not_reached = TerminationSnapshot(
            iteration=5, elapsed_seconds=0.0, generated_candidates=3,
            best_speedup=0.8,
        )
        self.assertEqual(policy.check(reached), "target_reached")
        self.assertIsNone(policy.check(not_reached))

    def test_controller_runs_without_session_or_candidate_budget(self) -> None:
        config = session_config(
            max_search_steps=6, candidates_per_iteration=1
        )
        controller = MctsController(
            config=config,
            programmer=FakeProgrammer(seed=SEED),
            evaluator=FakeEvaluator(),
        )
        report = controller.run_search()
        self.assertGreater(report.generated_candidates, 0)
        self.assertLessEqual(report.iterations_run, config.max_search_steps)

    def test_formal_eval_envelope_includes_bounded_retries(self) -> None:
        config = {
            "cannbench": {"runtime": {"evaluation_timeout_seconds": 30}},
            "mcts": {"max_measurement_retries": 2},
        }
        self.assertEqual(formal_eval_envelope_seconds(config), 90.0)
        config["mcts"]["max_measurement_retries"] = 0
        self.assertEqual(formal_eval_envelope_seconds(config), 30.0)

    def test_budget_exhausted_generation_is_not_infrastructure_failure(self) -> None:
        class BudgetProgrammer:
            def generate(self, request):
                return CandidateOutput(
                    error="backend invocation timed out",
                    infrastructure=True,
                    budget_exhausted=True,
                    failure_kind="budget_deadline",
                )

        class NeverEvaluated:
            def evaluate(self, submission, budget_seconds=None):
                raise AssertionError("budget stop must not evaluate")

        controller = MctsController(
            config=session_config(run_budget_seconds=10.0),
            programmer=BudgetProgrammer(),
            evaluator=NeverEvaluated(),
        )
        report = controller.run_search()
        self.assertEqual(report.stop_reason, "run_budget")
        self.assertEqual(report.infrastructure_failures, 0)
        self.assertEqual(report.total_nodes, 0)

    def test_llm_session_accounting_includes_planner_calls(self) -> None:
        planner = FakePlanner()
        controller = MctsController(
            config=session_config(max_search_steps=6),
            programmer=FakeProgrammer(seed=SEED),
            evaluator=FakeEvaluator(),
            planner=planner,
        )
        report = controller.run_search()
        self.assertGreater(report.planner_calls, 0)
        self.assertEqual(
            report.llm_sessions_used,
            report.generation_attempts + report.planner_calls,
        )


class MctsBudgetTests(unittest.TestCase):
    def test_unified_budget_and_profile_keys(self) -> None:
        budgets = budgets_from_config({"run_budget_seconds": 3600, "mcts": {}})
        self.assertEqual(budgets["run_budget_seconds"], 3600)
        self.assertEqual(budgets["min_family_candidates"], 3)
        self.assertEqual(budgets["planner_max_families"], 3)
        self.assertEqual(budgets["max_profile_collections_per_planning"], 1)
        # The removed global count axes must not resurface.
        for removed in (
            "max_profile_sessions",
            "max_profile_collections",
            "max_candidates",
            "max_llm_sessions",
            "max_iterations",
            "max_wall_time_seconds",
        ):
            self.assertNotIn(removed, budgets)

        overridden = budgets_from_config(
            {
                "run_budget_seconds": 7200,
                "mcts": {
                    "min_family_candidates": 2,
                    "planner_max_families": 2,
                    "max_profile_collections_per_planning": 3,
                    "probe_enabled": False,
                },
            }
        )
        self.assertEqual(overridden["min_family_candidates"], 2)
        self.assertEqual(overridden["planner_max_families"], 2)
        self.assertEqual(overridden["max_profile_collections_per_planning"], 3)
        self.assertEqual(overridden["run_budget_seconds"], 7200)


class InternalProfileCollectionTests(unittest.TestCase):
    class RaisingCollector:
        def __init__(self) -> None:
            self.calls = 0
            self.collections = 0

        def collect(self, **kwargs):
            self.calls += 1
            raise RuntimeError("collector backend crashed")

    class BudgetedCollector:
        def __init__(self) -> None:
            self.calls = 0
            self.collections = 0

        def collect(self, **kwargs):
            self.calls += 1
            return ProfileCollection(
                status="budget_exhausted",
                error="diagnostic collection budget exhausted (4/4)",
            )

    def test_collector_failure_degrades_to_explicit_profile_status(self) -> None:
        collector = self.RaisingCollector()
        planner = FakePlanner(initial=fallback_initial_plans(1))
        with tempfile.TemporaryDirectory() as tmp:
            controller = MctsController(
                config=session_config(max_search_steps=2, candidates_per_iteration=1),
                programmer=FakeProgrammer(seed=SEED),
                evaluator=AlwaysSuccessEvaluator(),
                store=RunStore(Path(tmp) / "run"),
                planner=planner,
                profile_collector=collector,
            )
            report = controller.run_search()
            self.assertGreater(report.total_nodes, 0)
        self.assertEqual(collector.calls, 1)
        optimize_request = [r for r in planner.requests if r.phase == OPTIMIZE][0]
        self.assertIsNone(optimize_request.profile)
        self.assertEqual(optimize_request.profile_status, "infrastructure_error")
        batch = next(iter(controller.plan_batches.values()))
        self.assertEqual(batch["profile"]["status"], "infrastructure_error")


class BestSubtreeResumeTests(unittest.TestCase):
    def _build(self, run_dir):
        return MctsController(
            config=MCTSConfig(max_search_steps=6, min_family_candidates=1),
            programmer=FakeProgrammer(seed=SEED),
            evaluator=FakeEvaluator(),
            store=RunStore(run_dir),
        )

    @staticmethod
    def _best_map(controller):
        return {
            node.node_id: node.best_subtree_reward for node in controller.tree.nodes()
        }

    def test_best_subtree_reward_matches_across_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            reference = self._build(run_dir)
            reference.run_search()
            expected = self._best_map(reference)
            # Positive discoveries must have propagated to ROOT.
            self.assertGreater(expected["node-000000"], 0.0)

            with self.subTest("stored_field_roundtrips"):
                resumed = self._build(run_dir)
                resumed.run_search()
                self.assertEqual(expected, self._best_map(resumed))

            with self.subTest("legacy_checkpoint_without_the_field_recomputes"):
                # Strip the derived field from every node payload: a checkpoint
                # written before the field existed must resume to identical
                # values.
                store = RunStore(run_dir)
                checkpoint = store.load_checkpoint()
                for payload in checkpoint["nodes"]:
                    payload.pop("best_subtree_reward", None)
                store.write_checkpoint(checkpoint)

                legacy = self._build(run_dir)
                legacy.run_search()
                self.assertEqual(expected, self._best_map(legacy))


class RoleBackendTests(unittest.TestCase):
    def _config(self, **extra):
        base = {
            "agent": {"backend": "claude_code", "permission_mode": "default"},
            "conditions": {},
            "cannbench": {},
            "deployment": {},
        }
        base.update(extra)
        return base

    def test_defaults_to_experiment_agent_backend(self) -> None:
        from substrate.registry import role_backend

        for role in ("programmer", "planner"):
            kind, cfg = role_backend(self._config(), role)
            self.assertEqual(kind, "claude_code")
            self.assertEqual(cfg["agent"]["backend"], "claude_code")

    def test_roles_select_backends_by_reference(self) -> None:
        from substrate.registry import role_backend

        config = self._config(
            backends={
                "codex-main": {"kind": "codex_cli", "model": "gpt-x"},
                "claude-main": {"kind": "claude_code_cli"},
            },
            roles={
                "programmer": {"backend": "codex-main"},
                "planner": {"backend": "claude-main"},
            },
        )
        kind, cfg = role_backend(config, "programmer")
        self.assertEqual(kind, "codex")
        self.assertEqual(cfg["agent"]["model"], "gpt-x")
        kind, cfg = role_backend(config, "planner")
        self.assertEqual(kind, "claude_code")


class SessionSupportTests(unittest.TestCase):
    def _config(self, condition_flags, **agent):
        agent_config = {"backend": "claude_code"}
        agent_config.update(agent)
        return {
            "agent": agent_config,
            "conditions": {"auto": dict(condition_flags), "plain": {}},
        }

    def test_auto_profile_condition_matrix(self) -> None:
        config = self._config({"auto_profile": True, "track_performance": True})
        self.assertTrue(_capabilities.auto_profile_enabled(config, "auto"))
        self.assertFalse(_capabilities.auto_profile_enabled(config, "plain"))
        self.assertTrue(_capabilities.tracks_performance(config, "auto"))
        self.assertFalse(_capabilities.tracks_performance(config, "plain"))

        off = self._config({"auto_profile": False})
        self.assertFalse(_capabilities.auto_profile_enabled(off, "auto"))

    def test_executor_tools_contain_no_profiler_mcp_tools(self) -> None:
        config = self._config(
            {"interactive_evaluator": True, "memory": True},
            allow_subagents=True,
        )
        tools = _capabilities.allowed_tools(config, "auto")
        for base_tool in ("Bash", "Read", "Write", "Edit", "Glob", "Grep", "Agent"):
            self.assertIn(base_tool, tools)
        self.assertIn(
            "mcp__cannbench_evaluator__evaluate_cannbench_submission", tools
        )
        self.assertIn("mcp__experience__recall_experience", tools)
        self.assertEqual(
            [tool for tool in tools if "profiler" in tool.lower() or "profile" in tool.lower()],
            [],
        )
        with self.assertRaises(ValueError):
            _capabilities.allowed_tools(config, "auto", role="planner")


class SubmissionTreePackagingTests(unittest.TestCase):
    def test_pack_unpack_roundtrip_is_deterministic(self) -> None:
        from control_plane.context.workspace import (
            pack_submission_tree,
            unpack_submission_tree,
        )

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            submission = workspace / "submission"
            (submission / "cann_bench").mkdir(parents=True)
            (submission / "csrc" / "ops" / "exp").mkdir(parents=True)
            (submission / "build.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (submission / "cann_bench" / "__init__.py").write_text(
                "def exp(x):\n    ...\n", encoding="utf-8"
            )
            (submission / "csrc" / "ops" / "exp" / "kernel.cpp").write_text(
                "// kernel\n", encoding="utf-8"
            )
            first = pack_submission_tree(workspace)
            second = pack_submission_tree(workspace)
            self.assertIsNotNone(first)
            self.assertEqual(first, second)  # byte-identical content addressing

            destination = Path(tmp) / "restored"
            destination.mkdir()
            unpack_submission_tree(first, destination)
            self.assertEqual(
                (destination / "build.sh").read_text(encoding="utf-8"),
                "#!/bin/sh\n",
            )
            self.assertTrue(
                (destination / "csrc" / "ops" / "exp" / "kernel.cpp").is_file()
            )

            with self.subTest("missing_submission_is_none"):
                with tempfile.TemporaryDirectory() as empty_tmp:
                    self.assertIsNone(pack_submission_tree(Path(empty_tmp)))
                    (Path(empty_tmp) / "submission").mkdir()
                    self.assertIsNone(pack_submission_tree(Path(empty_tmp)))

    def test_unpack_rejects_path_traversal(self) -> None:
        from control_plane.context.workspace import unpack_submission_tree

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            info = tarfile.TarInfo(name="../evil.txt")
            data = b"malicious"
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                unpack_submission_tree(buffer.getvalue(), Path(tmp))

class MctsWorkspaceAndFeedbackTests(unittest.TestCase):
    def test_compile_excerpt_keeps_real_diagnostics_before_wrapper_tail(self) -> None:
        from control_plane.services.evaluation import EvaluationService

        with tempfile.TemporaryDirectory() as tmp:
            report_dir = Path(tmp) / "report"
            log = report_dir / "runs" / "run-1" / "build" / "_compile.log"
            log.parent.mkdir(parents=True)
            lines = [f"compile noise {index}" for index in range(240)]
            lines[87] = "kernel.cpp:19: error: no matching function for call to Muls"
            lines.extend(f"wrapper traceback {index}" for index in range(70))
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")

            evaluator = object.__new__(EvaluationService)
            excerpt = evaluator._compile_log_excerpt(
                report_dir, {"evaluation_run_id": "run-1"}
            )
            self.assertIn("no matching function for call to Muls", excerpt)
            self.assertIn("Build wrapper tail", excerpt)

    def test_parent_snapshot_replaces_scaffold_instead_of_overlaying_it(self) -> None:
        from control_plane.adapters.cannbench_workspace import WorkspaceFactory
        from control_plane.context.workspace import pack_submission_tree
        from control_plane.persistence.artifacts import ContentAddressedStore
        from control_plane.contracts.candidate import DEBUG

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            (parent / "submission").mkdir(parents=True)
            (parent / "submission" / "kept.cpp").write_text("parent", encoding="utf-8")
            source = pack_submission_tree(parent)
            store = ContentAddressedStore(root / "sources")
            digest = store.put(source)

            workspace = root / "candidate"
            (workspace / "submission").mkdir(parents=True)
            (workspace / "submission" / "stale_scaffold.cpp").write_text(
                "stale", encoding="utf-8"
            )
            factory = object.__new__(WorkspaceFactory)
            factory.sources = store
            request = SimpleNamespace(generation_mode=DEBUG, parent_source_ref=digest)
            factory._inherit_parent_submission(request, workspace)

            self.assertFalse((workspace / "submission" / "stale_scaffold.cpp").exists())
            self.assertEqual(
                (workspace / "submission" / "kept.cpp").read_text(encoding="utf-8"),
                "parent",
            )

    def test_workspace_counter_skips_existing_candidate_after_resume(self) -> None:
        from control_plane.adapters.cannbench_workspace import WorkspaceFactory
        from control_plane.contracts.candidate import INITIAL

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "candidate-0001").mkdir()
            factory = WorkspaceFactory(root, None, None, "Op")
            request = SimpleNamespace(
                generation_mode=INITIAL,
                parent_source_ref="",
                parent_node_id="ROOT",
                parent_status="ROOT",
                extra={},
            )
            from control_plane.adapters import cannbench_workspace as workspace_module

            def prepare_fixture(profile, catalog, operator, workspace, **kwargs):
                (workspace / "task").mkdir(parents=True)
                (workspace / "task/cases.yaml").write_text("cases: [{case_id: 1}]\n")

            with mock.patch.object(
                workspace_module, "prepare_task_workspace", side_effect=prepare_fixture
            ) as prepare:
                selected = factory(request)
            self.assertEqual(selected.name, "candidate-0002")
            prepare.assert_called_once()


class ControllerDispatchTests(unittest.TestCase):
    def test_controller_kind_defaults_to_mcts_and_rejects_linear(self) -> None:
        from control_plane.controllers.run_cannbench_session import (
            controller_kind,
        )

        self.assertEqual(controller_kind({}), "mcts")
        self.assertEqual(controller_kind({"controller": {"kind": "mcts"}}), "mcts")
        with self.assertRaisesRegex(ValueError, "linear was removed"):
            controller_kind({"controller": {"kind": "linear"}})
        with self.assertRaises(ValueError):
            controller_kind({"controller": {"kind": "ucts"}})


class M5TimeoutGovernanceTests(unittest.TestCase):
    def _make_fixed_planner(self):
        import dataclasses
        from control_plane.contracts.planning import Plan, PlanningRequest, fallback_initial_plans

        class _FixedPlanner:
            def __init__(self) -> None:
                self._seq = 0

            def plan(self, request: PlanningRequest) -> list[Plan]:
                plans: list[Plan] = []
                for tmpl in fallback_initial_plans(request.available_plans):
                    self._seq += 1
                    plans.append(
                        dataclasses.replace(
                            tmpl,
                            family_id=f"fam-{self._seq}",
                            title=f"Plan {self._seq}",
                            memory_policy=request.memory_policy,
                            is_fallback=False,
                        )
                    )
                return plans

        return _FixedPlanner()

    def _make_timeout_programmer(self, *, active_timeout: bool = True, fail_count: int = 99):
        from control_plane.contracts.candidate import CandidateOutput

        class _TimeoutFakeProgrammer:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, request) -> CandidateOutput:
                self.calls += 1
                if self.calls <= fail_count:
                    if active_timeout:
                        return CandidateOutput(
                            source=None,
                            error="agent session timed out after active progress",
                            infrastructure=False,
                            timed_out=True,
                            failure_kind="agent_session_timeout",
                            session_id=f"s-{self.calls}",
                        )
                    return CandidateOutput(
                        source=None,
                        error="backend hung with zero output",
                        infrastructure=True,
                        timed_out=True,
                        failure_kind="backend_unresponsive_timeout",
                        session_id=f"s-{self.calls}",
                    )
                return CandidateOutput(
                    source=f"candidate-source-{self.calls}".encode(),
                    strategy_summary="Recovered candidate",
                    session_id=f"s-{self.calls}",
                )

        return _TimeoutFakeProgrammer()

    def test_default_timeout_and_failure_kind_decoupling(self) -> None:
        import json
        from control_plane.services.candidate import DEFAULT_TIMEOUT_SECONDS, _invocation_failure_kind
        from substrate.session import AgentSessionResult

        self.assertEqual(DEFAULT_TIMEOUT_SECONDS, 1800.0)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            trace.write_text(json.dumps({"type": "item.completed", "item": {"type": "mcp_tool_call"}}) + "\n")

            active_res = AgentSessionResult(completed=False, timed_out=True, trace_path=trace)
            self.assertEqual(_invocation_failure_kind(active_res), "agent_session_timeout")

            hung_res = AgentSessionResult(completed=False, timed_out=True, final_message="", provider_metrics={})
            self.assertEqual(_invocation_failure_kind(hung_res), "backend_unresponsive_timeout")

    def test_agent_session_timeout_does_not_count_as_infra_and_stops_with_exit_2(self) -> None:
        from control_plane.contracts.run import StopReason
        from control_plane.controllers.mcts.config import MCTSConfig
        from control_plane.controllers.mcts.controller import MctsController
        from control_plane.controllers.mcts.report import (
            STOP_AGENT_TIMEOUT_LIMIT,
            STOP_INFRA_LIMIT,
            report_to_run_result,
        )
        from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator

        cfg = MCTSConfig(
            planner_max_families=3, max_search_steps=10,
            max_agent_session_timeouts=2, max_timeouts_per_parent=2, min_family_candidates=1,
        )
        ctrl = MctsController(
            config=cfg, programmer=self._make_timeout_programmer(active_timeout=True, fail_count=99),
            evaluator=FakeEvaluator(), planner=self._make_fixed_planner(), operator="RmsNorm",
        )
        report = ctrl.run_search()
        self.assertEqual(report.stop_reason, STOP_AGENT_TIMEOUT_LIMIT)
        self.assertEqual(report.infrastructure_failures, 0)
        self.assertEqual(report.agent_session_timeouts, 2)
        self.assertEqual(len(list(ctrl.tree.nodes())), 1)
        rr = report_to_run_result(report)
        self.assertEqual(rr.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertEqual(rr.exit_code, 2)

        cfg_infra = MCTSConfig(planner_max_families=2, max_search_steps=5, max_infra_failures=1, min_family_candidates=1)
        ctrl_infra = MctsController(
            config=cfg_infra, programmer=self._make_timeout_programmer(active_timeout=False, fail_count=99),
            evaluator=FakeEvaluator(), planner=self._make_fixed_planner(), operator="RmsNorm",
        )
        rep_infra = ctrl_infra.run_search()
        self.assertEqual(rep_infra.stop_reason, STOP_INFRA_LIMIT)
        self.assertEqual(rep_infra.infrastructure_failures, 1)
        self.assertEqual(rep_infra.agent_session_timeouts, 0)
        self.assertEqual(report_to_run_result(rep_infra).exit_code, 75)

    def test_root_slot_skip_and_crash_resume_replay_after_agent_session_timeout(self) -> None:
        from control_plane.controllers.mcts.config import MCTSConfig
        from control_plane.controllers.mcts.controller import MctsController
        from control_plane.persistence.run_store import RunStore
        from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator

        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "run_timeout_resume")
            cfg = MCTSConfig(
                planner_max_families=2, max_search_steps=4,
                max_agent_session_timeouts=4, max_timeouts_per_parent=2, min_family_candidates=1,
            )
            ctrl = MctsController(
                config=cfg, programmer=self._make_timeout_programmer(active_timeout=True, fail_count=2),
                evaluator=FakeEvaluator(), planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            report = ctrl.run_search()
            self.assertEqual(report.agent_session_timeouts, 2)
            self.assertEqual(report.infrastructure_failures, 0)
            self.assertGreaterEqual(ctrl.tree.root.skipped_initial_slots, 1)
            self.assertGreaterEqual(len(list(ctrl.tree.nodes())), 2)

            reloaded = MctsController(
                config=cfg, programmer=self._make_timeout_programmer(fail_count=0),
                evaluator=FakeEvaluator(), planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            reloaded._restore()
            self.assertEqual(reloaded._agent_session_timeouts, 2)
            self.assertEqual(reloaded._infra_failures, 0)
            self.assertEqual(reloaded.tree.root.skipped_initial_slots, ctrl.tree.root.skipped_initial_slots)

    def test_session_clock_permissions_outside_workspace_and_four_gate_fail_closed_salvage(self) -> None:
        import hashlib
        import json
        import stat
        from cannbench_adapter.agent_feedback import COMPILE_CHECK_VERSION, FEEDBACK_SCHEMA_VERSION
        from cannbench_adapter.packaging import source_hash
        from control_plane.persistence.artifacts import ContentAddressedStore
        from control_plane.services.candidate import CandidateService
        from substrate.session import AgentSessionResult

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_root = root / "candidates"
            ws = ws_root / "candidate-0001"
            sub = ws / "submission"
            sub.mkdir(parents=True)
            (sub / "kernel.cpp").write_text("void Kernel() {}\n", encoding="utf-8")
            mcp_dir = root / "mcp_configs"
            report_root = root / "reports"
            source_store = ContentAddressedStore(root / "sources")

            fake_profile = SimpleNamespace(
                runtime_root="/rt", harness_root="/h", cann_home="/cann",
                soc_version="Ascend910B2", python_executable="/usr/bin/python3",
            )
            fake_task = SimpleNamespace(operator="RmsNorm")
            svc = CandidateService(
                backend_kind="codex", workspace_root=ws_root, source_relpath="submission/kernel.cpp",
                config={},
                source_store=source_store, mcp_config_dir=mcp_dir,
                salvage_task=fake_task, salvage_profile=fake_profile, salvage_device=0, salvage_report_root=report_root,
            )

            fake_runtime = {"soc_version": "Ascend910B2", "device": "0", "launcher_sha256": "abc"}
            with mock.patch("control_plane.services.timeout_salvage.runtime_identity", return_value=fake_runtime):
                self.assertEqual(svc._soft_wrapup_settings(), (True, 0.80, 240.0))
                clock_path = svc._write_session_clock(ws, 1800.0)
                self.assertIsNotNone(clock_path)
                self.assertFalse(clock_path.resolve().is_relative_to(ws.resolve()))
                self.assertEqual(stat.S_IMODE(clock_path.stat().st_mode), 0o600)

                tree_sha = source_hash(sub)
                compile_path = report_root / "agent_feedback" / tree_sha[:16] / "compile.json"
                compile_path.parent.mkdir(parents=True)
                good_compile = {
                    "source_sha256": tree_sha,
                    "runtime": fake_runtime,
                    "schema_version": FEEDBACK_SCHEMA_VERSION,
                    "compile_check_version": COMPILE_CHECK_VERSION,
                    "status": "passed",
                }
                compile_path.write_text(json.dumps(good_compile), encoding="utf-8")
                req = SimpleNamespace(parent_source_ref="", extra={})
                res = AgentSessionResult(completed=False, timed_out=True, final_message="")

                with mock.patch("control_plane.services.timeout_salvage.validate_source", return_value={"valid": True}):
                    out = svc._try_timeout_salvage(ws, req, res, budget_exhausted=False)
                    self.assertIsNotNone(out)
                    self.assertTrue(out.salvaged_from_timeout)
                    self.assertTrue(out.timed_out)

                    self.assertIsNone(svc._try_timeout_salvage(ws, req, res, budget_exhausted=True))

                    smoke_status = ws / "task" / "smoke_jobs" / "job1" / "status.json"
                    smoke_status.parent.mkdir(parents=True)
                    smoke_status.write_text(json.dumps({"status": "running"}), encoding="utf-8")
                    self.assertIsNone(svc._try_timeout_salvage(ws, req, res, budget_exhausted=False))
                    smoke_status.write_text(json.dumps({"status": "completed"}), encoding="utf-8")

                    bad_compile = dict(good_compile, source_sha256="0" * 64)
                    compile_path.write_text(json.dumps(bad_compile), encoding="utf-8")
                    self.assertIsNone(svc._try_timeout_salvage(ws, req, res, budget_exhausted=False))
                    compile_path.write_text(json.dumps(good_compile), encoding="utf-8")

                    same_sha = hashlib.sha256((sub / "kernel.cpp").read_bytes()).hexdigest()
                    self.assertIsNone(
                        svc._try_timeout_salvage(ws, SimpleNamespace(parent_source_ref=same_sha, extra={}), res, budget_exhausted=False)
                    )

                with mock.patch("control_plane.services.timeout_salvage.validate_source", return_value={"valid": False}):
                    self.assertIsNone(svc._try_timeout_salvage(ws, req, res, budget_exhausted=False))

    def test_timeout_salvage_runs_unconditionally_in_generate(self) -> None:
        import json
        from cannbench_adapter.agent_feedback import COMPILE_CHECK_VERSION, FEEDBACK_SCHEMA_VERSION
        from cannbench_adapter.packaging import source_hash
        from control_plane.context.workspace import pack_submission_tree
        from control_plane.contracts.candidate import CandidateRequest
        from control_plane.persistence.artifacts import ContentAddressedStore
        from control_plane.services.candidate import CandidateService
        from substrate import BackendRegistry, InvocationResult

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspaces" / "candidate-0001"
            sub = ws / "submission"
            sub.mkdir(parents=True)
            (sub / "kernel.cpp").write_text("void Kernel() {}\n", encoding="utf-8")
            report_root = root / "reports"
            source_store = ContentAddressedStore(root / "sources")
            tree_sha = source_hash(sub)
            fake_runtime = {"soc_version": "Ascend910B2", "device": "0", "launcher_sha256": "abc"}
            compile_path = report_root / "agent_feedback" / tree_sha[:16] / "compile.json"
            compile_path.parent.mkdir(parents=True)
            compile_path.write_text(json.dumps({
                "source_sha256": tree_sha,
                "runtime": fake_runtime,
                "schema_version": FEEDBACK_SCHEMA_VERSION,
                "compile_check_version": COMPILE_CHECK_VERSION,
                "status": "passed",
            }), encoding="utf-8")

            class TimeoutBackend:
                def invoke(self, inv_req):
                    if inv_req.trace_path is not None:
                        inv_req.trace_path.write_text(
                            json.dumps({"type": "item.completed", "item": {"type": "mcp_tool_call"}}) + "\n",
                            encoding="utf-8",
                        )
                    return InvocationResult(
                        status="failed", provider="fixture", returncode=-1, timed_out=True,
                        trace_path=inv_req.trace_path,
                    )

            reg = BackendRegistry()
            reg.register("fixture", lambda _cfg: TimeoutBackend())
            svc = CandidateService(
                backend_kind="fixture",
                workspace_root=root / "workspaces",
                source_relpath="submission",
                config={},
                registry=reg,
                prepare_workspace=lambda _req: ws,
                read_source=pack_submission_tree,
                prompt_builder=lambda _req, _op: "prompt",
                source_store=source_store,
                salvage_task=SimpleNamespace(operator="RmsNorm"),
                salvage_profile=SimpleNamespace(
                    runtime_root="/rt", harness_root="/h", cann_home="/cann",
                    soc_version="Ascend910B2", python_executable="/usr/bin/python3",
                ),
                salvage_device=0,
                salvage_report_root=report_root,
            )
            with mock.patch("control_plane.services.timeout_salvage.runtime_identity", return_value=fake_runtime):
                with mock.patch("control_plane.services.timeout_salvage.validate_source", return_value={"valid": True}):
                    out = svc.generate(CandidateRequest(
                        "initial", "node-000000", "ROOT", extra={"plan_id": "plan-000001"}
                    ))
            self.assertTrue(out.ok)
            self.assertTrue(out.salvaged_from_timeout)
            self.assertTrue(out.timed_out)
            self.assertEqual(out.failure_kind, "agent_session_timeout")
            self.assertEqual(out.change_intent["plan_id"], "plan-000001")
            self.assertEqual(out.change_intent["source_locations"], ["kernel.cpp"])
            persisted = json.loads((ws / "change_intent.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["plan_id"], "plan-000001")
            self.assertEqual(persisted["source_locations"], ["kernel.cpp"])

    def test_change_intent_autofill_initial_and_parent_diff_in_normal_capture(self) -> None:
        import json
        from cannbench_adapter.source_archive import pack_source
        from control_plane.context.workspace import pack_submission_tree
        from control_plane.contracts.candidate import CandidateRequest
        from control_plane.persistence.artifacts import ContentAddressedStore
        from control_plane.services.candidate import CandidateService
        from substrate import BackendRegistry, InvocationResult

        class OkBackend:
            def invoke(self, inv_req):
                return InvocationResult(
                    status="completed", provider="fixture", returncode=0, timed_out=False,
                    final_message="SUMMARY: updated kernel",
                )

        reg = BackendRegistry()
        reg.register("fixture", lambda _cfg: OkBackend())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_store = ContentAddressedStore(root / "sources")

            # 1) INITIAL: missing plan_id and source_locations -> autofilled with all files
            ws_init = root / "workspaces" / "candidate-0001"
            (ws_init / "submission" / "csrc").mkdir(parents=True)
            (ws_init / "submission" / "build.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (ws_init / "submission" / "csrc" / "kernel.cpp").write_text("void K(){}\n", encoding="utf-8")
            (ws_init / "change_intent.json").write_text(
                json.dumps({"plan_id": "", "source_locations": [], "deviations": []}),
                encoding="utf-8",
            )
            svc = CandidateService(
                backend_kind="fixture",
                workspace_root=root / "workspaces",
                source_relpath="submission",
                registry=reg,
                prepare_workspace=lambda _req: ws_init,
                read_source=pack_submission_tree,
                prompt_builder=lambda _req, _op: "prompt",
                source_store=source_store,
            )
            out_init = svc.generate(CandidateRequest(
                "initial", "node-000000", "ROOT", extra={"plan_id": "plan-000001"},
            ))
            self.assertTrue(out_init.ok)
            self.assertEqual(out_init.change_intent["plan_id"], "plan-000001")
            self.assertEqual(out_init.change_intent["source_locations"], ["build.sh", "csrc/kernel.cpp"])
            disk_init = json.loads((ws_init / "change_intent.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_init["plan_id"], "plan-000001")
            self.assertEqual(disk_init["source_locations"], ["build.sh", "csrc/kernel.cpp"])

            # 2) DEBUG/OPTIMIZE: diff against parent_source_ref in source_store
            parent_dir = root / "parent_sub"
            (parent_dir / "csrc").mkdir(parents=True)
            (parent_dir / "build.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (parent_dir / "csrc" / "kernel.cpp").write_text("void K(){}\n", encoding="utf-8")
            parent_sha = source_store.put(pack_source(parent_dir))

            ws_opt = root / "workspaces" / "candidate-0002"
            (ws_opt / "submission" / "csrc").mkdir(parents=True)
            (ws_opt / "submission" / "build.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (ws_opt / "submission" / "csrc" / "kernel.cpp").write_text("void K(){ /* v2 */ }\n", encoding="utf-8")
            (ws_opt / "change_intent.json").write_text(
                json.dumps({
                    "plan_id": "",
                    "family_id": "fam-1",
                    "source_locations": [],
                    "deviations": [{"reason": "kept build.sh"}],
                }),
                encoding="utf-8",
            )
            svc.prepare_workspace = lambda _req: ws_opt
            out_opt = svc.generate(CandidateRequest(
                "optimize", "node-000001", "SUCCESS",
                parent_source_ref=parent_sha,
                extra={"plan_id": "plan-000002"},
            ))
            self.assertTrue(out_opt.ok)
            self.assertEqual(out_opt.change_intent["plan_id"], "plan-000002")
            self.assertEqual(out_opt.change_intent["source_locations"], ["csrc/kernel.cpp"])
            self.assertEqual(out_opt.change_intent["deviations"], [{"reason": "kept build.sh"}])
            disk_opt = json.loads((ws_opt / "change_intent.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_opt["family_id"], "fam-1")
            self.assertEqual(disk_opt["source_locations"], ["csrc/kernel.cpp"])

    def test_backend_unresponsive_timeout_counts_parent_attempts_and_terminates_or_skips(self) -> None:
        from control_plane.contracts.candidate import CandidateOutput
        from control_plane.contracts.evidence import INCORRECT, EvaluationResult
        from control_plane.controllers.mcts.config import MCTSConfig
        from control_plane.controllers.mcts.controller import MctsController
        from control_plane.persistence.run_store import RunStore
        from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator

        # 1) ROOT slot-skip & crash-resume replay on backend_unresponsive_timeout
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "run_root_unresponsive")
            cfg = MCTSConfig(
                planner_max_families=2, max_search_steps=4,
                max_infra_failures=5, max_timeouts_per_parent=2, min_family_candidates=1,
            )
            ctrl = MctsController(
                config=cfg, programmer=self._make_timeout_programmer(active_timeout=False, fail_count=2),
                evaluator=FakeEvaluator(), planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            report = ctrl.run_search()
            self.assertEqual(report.infrastructure_failures, 2)
            self.assertEqual(report.agent_session_timeouts, 0)
            self.assertEqual(ctrl.tree.root.skipped_initial_slots, 1)
            self.assertEqual(ctrl.tree.root.timeout_attempts, 0)
            self.assertGreaterEqual(len(list(ctrl.tree.nodes())), 2)

            reloaded = MctsController(
                config=cfg, programmer=self._make_timeout_programmer(fail_count=0),
                evaluator=FakeEvaluator(), planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            reloaded._restore()
            self.assertEqual(reloaded._infra_failures, 2)
            self.assertEqual(reloaded._agent_session_timeouts, 0)
            self.assertEqual(reloaded.tree.root.skipped_initial_slots, 1)

        # 2) Non-ROOT parent terminates after max_timeouts_per_parent and switches to sibling
        class BranchTimeoutProgrammer:
            def __init__(self) -> None:
                self.parents_seen: list[str] = []
                self.calls = 0

            def generate(self, request) -> CandidateOutput:
                self.calls += 1
                self.parents_seen.append(request.parent_node_id)
                if request.parent_node_id == "node-000001":
                    return CandidateOutput(
                        source=None,
                        error="backend hung with zero output",
                        infrastructure=True,
                        timed_out=True,
                        failure_kind="backend_unresponsive_timeout",
                        session_id=f"s-{self.calls}",
                    )
                return CandidateOutput(
                    source=f"src-{self.calls}".encode(),
                    strategy_summary="ok",
                    session_id=f"s-{self.calls}",
                )

        class BranchEvaluator:
            def __init__(self) -> None:
                self._inner = FakeEvaluator()

            def evaluate(self, submission):
                if submission.parent_node_id == "node-000000":
                    return self._inner.evaluate(submission)
                return EvaluationResult(status=INCORRECT, message="fake mismatch")

        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp) / "run_child_unresponsive")
            prog = BranchTimeoutProgrammer()
            cfg = MCTSConfig(
                planner_max_families=2, max_search_steps=5,
                max_infra_failures=5, max_timeouts_per_parent=2, min_family_candidates=1,
            )
            ctrl = MctsController(
                config=cfg, programmer=prog,
                evaluator=BranchEvaluator(), planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            report = ctrl.run_search()
            self.assertEqual(report.infrastructure_failures, 2)
            self.assertEqual(report.agent_session_timeouts, 0)
            self.assertEqual(prog.parents_seen.count("node-000001"), 2)
            node1 = ctrl.tree.get("node-000001")
            self.assertTrue(node1.terminal)
            self.assertEqual(node1.terminal_reason, "parent_timeout_limit")
            self.assertEqual(node1.timeout_attempts, 2)
            self.assertIn("node-000002", prog.parents_seen)

            reloaded = MctsController(
                config=cfg, programmer=BranchTimeoutProgrammer(),
                evaluator=BranchEvaluator(), planner=self._make_fixed_planner(), store=store, operator="RmsNorm",
            )
            reloaded._restore()
            self.assertTrue(reloaded.tree.get("node-000001").terminal)
            self.assertEqual(reloaded.tree.get("node-000001").terminal_reason, "parent_timeout_limit")
            self.assertEqual(reloaded.tree.get("node-000001").timeout_attempts, 2)


if __name__ == "__main__":
    unittest.main()
