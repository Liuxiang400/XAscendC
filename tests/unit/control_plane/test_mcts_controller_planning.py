"""Controller planning integration: plan assignment, quota, fallbacks, recovery.

These tests use only deterministic fakes (no device, no backend process).
They cover the behaviours the unified planner contract must guarantee:

1. one planned architecture per ROOT INITIAL slot;
2. two optimization plans assigned to two distinct children of the correct
   parent, both inheriting the fixed parent source;
3. the minimum architecture exploration quota is served round-robin, one
   candidate per allocation, and infrastructure failures consume no quota;
4. planner/profile failures degrade to explicitly inferred fallback plans.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts_bootstrap import build_mcts_controller
from control_plane.contracts.planning import (
    INITIAL,
    OPTIMIZE,
    Plan,
    fallback_initial_plans,
    fallback_optimization_plan,
)
from control_plane.contracts.candidate import CandidateOutput, CandidateRequest
from control_plane.contracts.evidence import (
    INCORRECT,
    SUCCESS,
    EvaluationResult,
)
from control_plane.adapters.cannbench_profile import ProfileCollection


class RecordingProgrammer:
    def __init__(self) -> None:
        self.requests: list[CandidateRequest] = []
        self.calls = 0

    def generate(self, request: CandidateRequest) -> CandidateOutput:
        self.requests.append(request)
        self.calls += 1
        return CandidateOutput(
            source=f"source-{self.calls}".encode(),
            strategy_summary=f"candidate {self.calls}",
        )

    def get_state(self):
        return {"calls": self.calls}


class ScriptedPlanner:
    """Initial plans from a factory; optimization plans for the requested slots."""

    def __init__(self, initial=None, optimize_factory=None) -> None:
        self._initial = initial
        self._optimize_factory = optimize_factory
        self.requests = []
        self.calls = 0

    @property
    def llm_calls(self):
        return self.calls

    def plan(self, request):
        self.calls += 1
        self.requests.append(request)
        if request.phase == INITIAL:
            source = self._initial or [plan.to_dict() for plan in fallback_initial_plans(request.max_families)]
            return [Plan.from_dict(dict(item, plan_id="")) for item in source]
        factory = self._optimize_factory or (
            lambda plan_request, index: fallback_optimization_plan(
                family_id=plan_request.family_id, target_cases=(1,)
            )
        )
        return [factory(request, index) for index in range(request.available_plans)]

    def get_state(self):
        return {"calls": self.calls}

    def restore_state(self, state):
        self.calls = int(state.get("calls", 0))


class SequenceEvaluator:
    def __init__(self, verdicts) -> None:
        self.verdicts = list(verdicts)
        self.calls = 0

    def evaluate(self, submission):
        self.calls += 1
        verdict = self.verdicts[min(self.calls - 1, len(self.verdicts) - 1)]
        if callable(verdict):
            return verdict(submission)
        return verdict

    def load_raw_result(self, sha):
        return {}


def success(speedup=1.0):
    return EvaluationResult(status=SUCCESS, message="ok", speedup=speedup)


def incorrect():
    return EvaluationResult(status=INCORRECT, message="case 1 failed")


class AlwaysSuccessEvaluator:
    def evaluate(self, submission):
        return success()

    def load_raw_result(self, sha):
        return {}


class RecordingCollector:
    def __init__(self, result=None) -> None:
        self.calls = 0
        self.result = result or ProfileCollection(status="collected", case_ids=(2,))
        self.collections = 0
        self.budget_keys = []

    def collect(self, **kwargs):
        self.calls += 1
        self.collections += 1
        self.budget_keys.append(kwargs.get("budget_key"))
        self.last = kwargs
        return self.result

    def representative_target_cases(self, formal_result, limit=3):
        return (2,)


def config(**overrides):
    base = dict(
        max_search_steps=10,
        candidates_per_iteration=2,
        min_family_candidates=1,
        planner_max_families=3,
        max_children_per_node=6,
        max_depth=5,
    )
    base.update(overrides)
    return MCTSConfig(**base)


def base_initial_payloads(count=3):
    plans = fallback_initial_plans(count)
    return [plan.to_dict() for plan in plans]


class InitialPlanSlotTests(unittest.TestCase):
    def test_one_planned_architecture_per_initial_slot(self):
        planner = ScriptedPlanner(initial=base_initial_payloads(3))
        programmer = RecordingProgrammer()
        evaluator = AlwaysSuccessEvaluator()
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=3, min_family_candidates=1),
                programmer,
                evaluator,
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            )
            controller.run_search()
            initial_nodes = [
                node for node in controller.tree.children_of(controller.tree.root)
            ]
            self.assertEqual(len(initial_nodes), 3)
            self.assertEqual(
                [node.architecture_family for node in initial_nodes],
                ["fallback-vector-tiling", "fallback-cube-vector", "fallback-staged-pipeline"],
            )
            plans = [request.extra["plan"] for request in programmer.requests[:3]]
            self.assertEqual(len({plan["plan_id"] for plan in plans}), 3)
            self.assertTrue(all(plan["phase"] == INITIAL for plan in plans))
            self.assertEqual(planner.calls, 1)
            self.assertEqual(controller.planner_calls, 1)


class InitialSlotPriorityTests(unittest.TestCase):
    """ROOT's planned INITIAL slots always fill before any other expansion."""

    def test_initial_slots_precede_coverage_and_uct(self):
        planner = ScriptedPlanner(initial=base_initial_payloads(3))
        programmer = RecordingProgrammer()
        # The first architecture fails, so coverage/repair candidates compete
        # with the remaining ROOT slots. ROOT must still fill all three slots
        # first, one per iteration, even with the uct virtual-child policy on
        # and a hard child cap below the planned slot count.
        evaluator = SequenceEvaluator(
            [incorrect(), success(0.5), success(0.6), success(0.7)] * 5
        )
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(
                    max_search_steps=8,
                    candidates_per_iteration=2,
                    min_family_candidates=3,
                    max_children_per_node=1,
                    virtual_child_enabled=True,
                    virtual_child_policy="uct",
                ),
                programmer,
                evaluator,
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            )
            controller.run_search()
            root = controller.tree.root
            first_three = programmer.requests[:3]
            self.assertEqual([request.parent_node_id for request in first_three], [root.node_id] * 3)
            self.assertEqual([request.generation_mode for request in first_three], [INITIAL] * 3)
            self.assertEqual(
                [request.extra["plan_id"] for request in first_three],
                ["plan-000001", "plan-000002", "plan-000003"],
            )
            # One ROOT slot per iteration, never a ROOT batch, and ROOT is
            # never selected again after its three planned slots are filled.
            self.assertEqual([request.attempt_index for request in first_three], [0, 0, 0])
            self.assertEqual(root.expansion_attempts, 3)
            self.assertEqual(len(controller.tree.children_of(root)), 3)
            # After ROOT is full, selection resumes with coverage: the failed
            # first architecture gets its DEBUG repair before UCT expansion.
            fourth = programmer.requests[3]
            self.assertEqual(fourth.generation_mode, "debug")
            self.assertEqual(
                fourth.parent_node_id,
                controller.tree.children_of(root)[0].node_id,
            )

    def test_infrastructure_failure_does_not_consume_an_initial_slot(self):
        class InfrastructureOnceProgrammer(RecordingProgrammer):
            def generate(self, request):
                if self.calls == 0:
                    self.requests.append(request)
                    self.calls += 1
                    return CandidateOutput(
                        error="backend crashed",
                        infrastructure=True,
                        failure_kind="backend_exception",
                    )
                return super().generate(request)

        programmer = InfrastructureOnceProgrammer()
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=4, candidates_per_iteration=1, min_family_candidates=1),
                programmer,
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=ScriptedPlanner(initial=base_initial_payloads(3)),
                operator="Op",
            )
            report = controller.run_search()
            self.assertEqual(report.infrastructure_failures, 1)
            # The void attempt creates no node: the same slot is retried, then
            # the remaining planned architectures fill in order.
            self.assertEqual(
                [request.extra["plan_id"] for request in programmer.requests],
                ["plan-000001", "plan-000001", "plan-000002", "plan-000003"],
            )
            root_children = controller.tree.children_of(controller.tree.root)
            self.assertEqual(len(root_children), 3)

    def test_resume_fills_remaining_initial_slots_without_replanning(self):
        class CrashOnThirdSlotProgrammer(RecordingProgrammer):
            def generate(self, request):
                if len(self.requests) == 2 and request.generation_mode == INITIAL:
                    self.requests.append(request)
                    self.calls += 1
                    raise RuntimeError("simulated process crash")
                return super().generate(request)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            planner = ScriptedPlanner(initial=base_initial_payloads(3))
            with self.assertRaises(RuntimeError):
                build_mcts_controller(
                    config(max_search_steps=4, candidates_per_iteration=1, min_family_candidates=1),
                    CrashOnThirdSlotProgrammer(),
                    AlwaysSuccessEvaluator(),
                    run_dir=run_dir,
                    planner=planner,
                    operator="Op",
                ).run_search()
            self.assertEqual(planner.calls, 1)

            resumed_planner = ScriptedPlanner(initial=base_initial_payloads(3))
            resumed_programmer = RecordingProgrammer()
            controller = build_mcts_controller(
                config(max_search_steps=3, candidates_per_iteration=1, min_family_candidates=1),
                resumed_programmer,
                AlwaysSuccessEvaluator(),
                run_dir=run_dir,
                planner=resumed_planner,
                operator="Op",
            )
            controller.run_search()
            # The persisted initial plans and the two attached ROOT children
            # resume the same run: no initial re-planning, only the third slot.
            self.assertEqual(resumed_planner.requests, [])
            self.assertEqual(resumed_planner.calls, 1)
            self.assertEqual(len(resumed_programmer.requests), 1)
            request = resumed_programmer.requests[0]
            self.assertEqual(request.generation_mode, INITIAL)
            self.assertEqual(request.extra["plan_id"], "plan-000003")
            self.assertEqual(request.parent_node_id, controller.tree.root.node_id)
            self.assertEqual(
                [node.plan_id for node in controller.tree.children_of(controller.tree.root)],
                ["plan-000001", "plan-000002", "plan-000003"],
            )


class BatchPlanAssignmentTests(unittest.TestCase):
    def test_batch_plans_reach_children_and_planner_sees_remaining_slots(self):
        with self.subTest("two_plans_reach_two_children_with_fixed_parent_source"):
            planner = ScriptedPlanner(initial=base_initial_payloads(1))
            programmer = RecordingProgrammer()
            evaluator = AlwaysSuccessEvaluator()
            with tempfile.TemporaryDirectory() as tmp:
                controller = build_mcts_controller(
                    config(max_search_steps=2, candidates_per_iteration=2, min_family_candidates=1),
                    programmer,
                    evaluator,
                    run_dir=Path(tmp) / "run",
                    planner=planner,
                    operator="Op",
                )
                controller.run_search()
                root_children = controller.tree.children_of(controller.tree.root)
                self.assertEqual(len(root_children), 1)
                parent = root_children[0]
                children = controller.tree.children_of(parent)
                self.assertEqual(len(children), 2)
                self.assertEqual({node.plan_id for node in children}, {"plan-000002", "plan-000003"})
                # Both candidates inherited the fixed parent source, not a sibling.
                optimize_requests = [
                    request for request in programmer.requests if request.generation_mode == "optimize"
                ]
                self.assertEqual(len(optimize_requests), 2)
                for request in optimize_requests:
                    self.assertEqual(request.parent_node_id, parent.node_id)
                    self.assertEqual(request.parent_source_ref, parent.source_sha256)
                    self.assertEqual(request.extra["plan"]["phase"], OPTIMIZE)
                    self.assertEqual(request.extra["plan_id"], request.extra["plan"]["plan_id"])
                plan_ids = [request.extra["plan_id"] for request in optimize_requests]
                self.assertEqual(len(set(plan_ids)), 2)

        with self.subTest("planner_sees_remaining_batch_slots_and_parent_identity"):
            planner = ScriptedPlanner(initial=base_initial_payloads(1))
            with tempfile.TemporaryDirectory() as tmp:
                build_mcts_controller(
                    config(max_search_steps=2, candidates_per_iteration=3, min_family_candidates=1),
                    RecordingProgrammer(),
                    AlwaysSuccessEvaluator(),
                    run_dir=Path(tmp) / "run",
                    planner=planner,
                    operator="Op",
                ).run_search()
                optimize_requests = [r for r in planner.requests if r.phase == OPTIMIZE]
                self.assertEqual(len(optimize_requests), 1)
                self.assertEqual(optimize_requests[0].available_plans, 3)
                self.assertEqual(optimize_requests[0].parent_node_id, "node-000001")
                self.assertTrue(optimize_requests[0].parent_source_sha256)
                self.assertEqual(optimize_requests[0].task_name, "Op")


class ExplorationQuotaTests(unittest.TestCase):
    def _run(self, verdicts, iterations=8, quota=3, candidates_per_iteration=1):
        planner = ScriptedPlanner(initial=base_initial_payloads(3))
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(
                    max_search_steps=iterations,
                    candidates_per_iteration=candidates_per_iteration,
                    min_family_candidates=quota,
                ),
                RecordingProgrammer(),
                SequenceEvaluator(verdicts),
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            )
            controller.run_search()
            return controller

    def test_slow_correct_branch_does_not_starve_other_architectures(self):
        families = ["fallback-vector-tiling", "fallback-cube-vector", "fallback-staged-pipeline"]

        # The first family is correct but deliberately slow; the others keep
        # improving. Coverage must still serve every family.
        controller = self._run([success(0.2), success(1.5), success(1.5)] * 10, iterations=9)
        counts = {}
        for node in controller.tree.nodes():
            if node.is_root:
                continue
            counts[node.architecture_family] = counts.get(node.architecture_family, 0) + 1
        for family in families:
            self.assertGreaterEqual(counts.get(family, 0), 3, counts)
        # One INITIAL + two coverage candidates per architecture before UCT.
        self.assertEqual(sorted(counts.values()), [3, 3, 3])

    def test_generation_failure_counts_but_infrastructure_failure_does_not(self):
        class MixedProgrammer(RecordingProgrammer):
            def generate(self, request):
                if request.extra["plan_family"] == "fallback-cube-vector" and self.calls == 1:
                    self.calls += 1
                    return CandidateOutput(error="backend crashed", infrastructure=True, failure_kind="backend_exception")
                return super().generate(request)

        planner = ScriptedPlanner(initial=base_initial_payloads(3))
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=9, candidates_per_iteration=1, min_family_candidates=3),
                MixedProgrammer(),
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            )
            report = controller.run_search()
            counts = {}
            for node in controller.tree.nodes():
                if not node.is_root:
                    counts[node.architecture_family] = counts.get(node.architecture_family, 0) + 1
            # The infrastructure failure created no node, so the family still
            # receives its full quota.
            self.assertEqual(counts.get("fallback-cube-vector", 0), 3)
            self.assertEqual(report.infrastructure_failures, 1)

    def test_quota_is_one_candidate_per_allocation(self):
        planner = ScriptedPlanner(initial=base_initial_payloads(2))
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=4, candidates_per_iteration=3, min_family_candidates=3),
                RecordingProgrammer(),
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            )
            controller.run_search()
            # After the two INITIAL slots, coverage adds exactly one candidate
            # per iteration; a batch never fills multiple families at once.
            nodes = [node for node in controller.tree.nodes() if not node.is_root]
            self.assertEqual(len(nodes), 4)
            self.assertEqual(
                sorted(node.depth for node in nodes), [1, 1, 2, 2]
            )

    def test_renamed_children_keep_their_initial_branch_quota(self):
        controller = build_mcts_controller(
            config(min_family_candidates=3),
            RecordingProgrammer(),
            AlwaysSuccessEvaluator(),
            planner=ScriptedPlanner(initial=base_initial_payloads(3)),
            operator="Op",
        )
        controller._initial_plans = fallback_initial_plans(3)
        root = controller.tree.root
        branch_a = controller.tree.add_node(
            parent_id=root.node_id, status=SUCCESS, generation_mode=INITIAL,
            source_sha256="a-root", speedup=0.2,
        )
        branch_b = controller.tree.add_node(
            parent_id=root.node_id, status=SUCCESS, generation_mode=INITIAL,
            source_sha256="b-root", speedup=0.3,
        )
        branch_c = controller.tree.add_node(
            parent_id=root.node_id, status=SUCCESS, generation_mode=INITIAL,
            source_sha256="c-root", speedup=0.4,
        )
        for index, plan in enumerate(controller._initial_plans):
            controller.tree.get(
                (branch_a, branch_b, branch_c)[index].node_id
            ).architecture_family = plan.family_id
        # Branch A already has its quota, but its children were renamed by
        # OPTIMIZE planning and no longer carry A's initial family.
        for index in range(2):
            child = controller.tree.add_node(
                parent_id=branch_a.node_id, status=SUCCESS,
                generation_mode=OPTIMIZE,
                source_sha256=f"a-renamed-{index}", speedup=0.5 + index,
            )
            child.architecture_family = f"renamed-after-optimize-{index}"
        parent = controller._coverage_parent()
        self.assertIsNotNone(parent)
        # The old family-based count would pick A again.  Branch counting
        # correctly sees A=3, B=1, C=1 and serves B first.
        self.assertEqual(parent.node_id, branch_b.node_id)

    def test_coverage_uses_best_correct_node_not_latest_node(self):
        controller = build_mcts_controller(
            config(min_family_candidates=4),
            RecordingProgrammer(),
            AlwaysSuccessEvaluator(),
            planner=ScriptedPlanner(initial=base_initial_payloads(3)),
            operator="Op",
        )
        controller._initial_plans = fallback_initial_plans(3)
        root = controller.tree.root
        branch_a = controller.tree.add_node(
            parent_id=root.node_id, status=SUCCESS, generation_mode=INITIAL,
            source_sha256="a-root", speedup=0.1,
        )
        best = controller.tree.add_node(
            parent_id=branch_a.node_id, status=SUCCESS, generation_mode=OPTIMIZE,
            source_sha256="a-best", speedup=0.9,
        )
        controller.tree.add_node(
            parent_id=branch_a.node_id, status="COMPILE_ERROR",
            generation_mode=OPTIMIZE, source_sha256="a-latest",
        )
        for index, name in enumerate(("b", "c")):
            branch = controller.tree.add_node(
                parent_id=root.node_id, status=SUCCESS, generation_mode=INITIAL,
                source_sha256=f"{name}-root", speedup=0.2 + index * 0.1,
            )
            for child in range(3):
                controller.tree.add_node(
                    parent_id=branch.node_id, status=SUCCESS,
                    generation_mode=OPTIMIZE,
                    source_sha256=f"{name}-child-{child}",
                    speedup=0.3 + child * 0.1,
                )
        parent = controller._coverage_parent()
        self.assertIsNotNone(parent)
        self.assertEqual(parent.node_id, best.node_id)


    def test_planner_inputs_are_bounded_history_summaries(self):
        planner = ScriptedPlanner(initial=base_initial_payloads(3))
        with tempfile.TemporaryDirectory() as tmp:
            build_mcts_controller(
                config(max_search_steps=9, candidates_per_iteration=1, min_family_candidates=3),
                RecordingProgrammer(),
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            ).run_search()
        optimize_requests = [request for request in planner.requests if request.phase == OPTIMIZE]
        self.assertTrue(optimize_requests)
        for request in optimize_requests:
            self.assertLessEqual(len(request.recent_candidates), 5)
            self.assertLessEqual(len(request.other_best_candidates), 2)
            self.assertTrue(request.parent_source_sha256)
            self.assertTrue(request.feedback)


class FallbackAndBudgetTests(unittest.TestCase):
    def test_later_planning_for_the_same_parent_has_a_new_profile_budget(self):
        collector = RecordingCollector(
            ProfileCollection(status="profile_incomplete", error="device initialization failed")
        )
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=3, candidates_per_iteration=1,
                       planner_max_families=1, min_family_candidates=1, max_depth=2),
                RecordingProgrammer(), AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=ScriptedPlanner(initial=base_initial_payloads(1)),
                profile_collector=collector, operator="Op",
            )
            controller.run_search()
            self.assertEqual(collector.calls, 2)
            self.assertEqual(len(controller.tree.get("node-000001").children_ids), 2)
            self.assertEqual(len(set(collector.budget_keys)), 2)

    def test_planner_failure_degrades_to_inferred_fallback_plan(self):
        class FailingOptimizePlanner(ScriptedPlanner):
            def plan(self, request):
                if request.phase == OPTIMIZE:
                    self.calls += 1
                    self.requests.append(request)
                    raise RuntimeError("planner down")
                return super().plan(request)

        planner = FailingOptimizePlanner(initial=base_initial_payloads(1))
        programmer = RecordingProgrammer()
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=2, candidates_per_iteration=1, min_family_candidates=1),
                programmer,
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            )
            report = controller.run_search()
            self.assertGreaterEqual(report.total_nodes, 1)
            optimize_request = [
                request for request in programmer.requests if request.generation_mode == "optimize"
            ][0]
            plan = optimize_request.extra["plan"]
            self.assertTrue(plan["is_fallback"])
            self.assertTrue(plan["bottleneck_is_inference"])
            self.assertEqual(plan["target_cases"], [1])
            batch = controller.plan_batches["node-000001"]
            self.assertTrue(batch["fallback"])
            self.assertIn("planner down", batch["planner_error"])
            # One retry plus the initial call stays charged.
            self.assertEqual(planner.calls, 3)

    def test_profile_failure_is_visible_to_planner_and_search_continues(self):
        collector = RecordingCollector(
            ProfileCollection(status="budget_exhausted", error="diagnostic collection budget exhausted (4/4)")
        )
        planner = ScriptedPlanner(initial=base_initial_payloads(1))
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=2, candidates_per_iteration=1, min_family_candidates=1),
                RecordingProgrammer(),
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                profile_collector=collector,
                operator="Op",
            )
            controller.run_search()
            optimize_request = [r for r in planner.requests if r.phase == OPTIMIZE][0]
            self.assertEqual(optimize_request.profile, None)
            self.assertEqual(optimize_request.profile_status, "budget_exhausted")
            self.assertIn("budget exhausted", optimize_request.profile_error)
            batch = controller.plan_batches["node-000001"]
            self.assertEqual(batch["profile"]["status"], "budget_exhausted")

    def test_profile_report_is_passed_to_optimization_planning(self):
        report = {"status": "ok", "cases": [{"case_number": 1}]}
        collector = RecordingCollector(ProfileCollection(status="collected", case_ids=(1,), report=report))
        planner = ScriptedPlanner(initial=base_initial_payloads(1))
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=2, candidates_per_iteration=1, min_family_candidates=1),
                RecordingProgrammer(),
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                profile_collector=collector,
                operator="Op",
            )
            controller.run_search()
            self.assertEqual(collector.calls, 1)
            request = [r for r in planner.requests if r.phase == OPTIMIZE][0]
            self.assertEqual(request.profile, report)
            self.assertEqual(controller.profile_collection_count(), 1)

    def test_missing_profile_forces_inference_on_planner_plans(self):
        def measured_claim(request, index):
            plan = fallback_optimization_plan(
                family_id=request.family_id, target_cases=(1,)
            )
            return Plan.from_dict(
                {**plan.to_dict(), "bottleneck_is_inference": False}
            )

        planner = ScriptedPlanner(
            initial=base_initial_payloads(1), optimize_factory=measured_claim
        )
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                config(max_search_steps=2, candidates_per_iteration=1, min_family_candidates=1),
                RecordingProgrammer(),
                AlwaysSuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
            )
            controller.run_search()
            batch = controller.plan_batches["node-000001"]
            self.assertEqual(batch["profile"]["status"], "disabled")
            self.assertTrue(batch["plans"][0]["bottleneck_is_inference"])
            self.assertTrue(controller.plan_registry[batch["plans"][0]["plan_id"]].bottleneck_is_inference)


if __name__ == "__main__":
    unittest.main()
