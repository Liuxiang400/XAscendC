"""CORRECT_PERF_PARTIAL: status routing, reward ordering, evaluator mapping.

A correct candidate whose formal performance pass stopped early is a known-
correct search result, not an infrastructure failure.  These tests pin the
contract without a device: status wiring, widening, reward ordering and the
adapter-to-MCTS mapping.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts_bootstrap import build_mcts_controller
from control_plane.contracts.planning import (
    OPTIMIZE,
    Plan,
    fallback_initial_plans,
)
from control_plane.adapters.cannbench_evidence import map_adapter_result
from control_plane.contracts.candidate import CandidateOutput, CandidateRequest
from control_plane.contracts.evidence import (
    CORRECT_PERF_PARTIAL,
    INCORRECT,
    PARTIAL_STATUSES,
    SUCCESS,
    EvaluationResult,
    is_failed,
)
from control_plane.controllers.mcts.tree import generation_mode_for
from control_plane.controllers.mcts.widening import widening_coefficient
from control_plane.controllers.mcts.reward import node_reward
from control_plane.controllers.mcts.tree import SearchNode
from control_plane.adapters.cannbench_profile import ProfileCollection


def partial(**overrides):
    values = dict(
        status=CORRECT_PERF_PARTIAL,
        message="correct candidate without complete comparable performance",
        performance_status="extremely_slow",
        observed_cases=(
            {"case_number": 4, "case_id": "level2/op_4", "elapsed_us": 132_448_814.77},
        ),
        details={
            "correctness_evidence": {"passed_cases": 20, "total_cases": 20},
            "partial_evidence": {"gate_case": 4, "gate_threshold_us": 1_000_000},
        },
    )
    values.update(overrides)
    return EvaluationResult(**values)


def success(speedup=1.0):
    return EvaluationResult(status=SUCCESS, message="ok", speedup=speedup)


def incorrect():
    return EvaluationResult(status=INCORRECT, message="case 1 failed",
                            details={"correctness_evidence": {"passed_cases": 3, "total_cases": 20}})


class PartialStatusTests(unittest.TestCase):
    def test_partial_is_engineering_status_but_not_failed(self):
        self.assertIn(CORRECT_PERF_PARTIAL, PARTIAL_STATUSES)
        self.assertFalse(is_failed(CORRECT_PERF_PARTIAL))

    def test_partial_routes_to_optimize(self):
        self.assertEqual(generation_mode_for(CORRECT_PERF_PARTIAL), OPTIMIZE)

    def test_partial_widens_like_success(self):
        node = SearchNode(node_id="node-1", parent_id=None, depth=1,
                          status=CORRECT_PERF_PARTIAL, generation_mode=OPTIMIZE)
        config = MCTSConfig()
        self.assertEqual(widening_coefficient(node, config), config.c_pw_success)

    def test_partial_reward_sits_strictly_between_incorrect_and_correct(self):
        config = MCTSConfig()
        # INCORRECT reward increases with the official pass fraction.
        incorrect_max = max(
            node_reward(INCORRECT, None, config,
                        correctness_evidence={"passed_cases": passed, "total_cases": 20})
            for passed in range(0, 21)
        )
        # SUCCESS reward is lowest when the measured speedup is tiny and an
        # incumbent exists (the incumbent term adds resolution, not a floor).
        min_correct = min(
            node_reward(SUCCESS, speedup, config, incumbent_speedup=100.0)
            for speedup in (1e-12, 1e-6, 1e-3, 0.045)
        )
        reward = node_reward(CORRECT_PERF_PARTIAL, None, config)
        self.assertGreater(reward, incorrect_max)
        self.assertLess(reward, min_correct)

    def test_partial_reward_tracks_reward_constants(self):
        # A different lambda must not invert the ordering: partial is derived
        # from the same floors.
        config = MCTSConfig(
            reward_correct_lambda=0.8,
            reward_incumbent_lambda=0.3,
            reward_partial_margin=0.02,
        )
        reward = node_reward(CORRECT_PERF_PARTIAL, None, config)
        incorrect_max = max(
            node_reward(INCORRECT, None, config,
                        correctness_evidence={"passed_cases": passed, "total_cases": 20})
            for passed in range(0, 21)
        )
        self.assertGreater(reward, incorrect_max)
        self.assertLess(reward, 1.0 - 0.8 - 0.3)

    def test_paper_log_partial_falls_back_to_incorrect_reward(self):
        config = MCTSConfig(reward_mode="paper_log")
        self.assertEqual(
            node_reward(CORRECT_PERF_PARTIAL, None, config),
            config.reward_incorrect,
        )

    def test_partial_must_not_carry_speedup(self):
        with self.assertRaises(ValueError):
            partial(speedup=0.5)


class AdapterMappingTests(unittest.TestCase):
    def test_partial_adapter_result_maps_to_partial_status(self):
        result = map_adapter_result(
            {
                "status": "correct_perf_partial",
                "correctness_passed": True,
                "passed_cases": 20,
                "total_cases": 20,
                "performance_completed": False,
                "performance_status": "extremely_slow",
                "observed_cases": [
                    {"case_number": 4, "case_id": "level2/op_4", "elapsed_us": 132_448_814.77}
                ],
                "reports": {"correctness": "/tmp/correctness.json"},
                "partial_evidence": {"gate_case": 4, "gate_threshold_us": 1_000_000},
            }
        )
        self.assertEqual(result.status, CORRECT_PERF_PARTIAL)
        self.assertIsNone(result.speedup)
        self.assertEqual(result.performance_status, "extremely_slow")
        self.assertEqual(len(result.observed_cases), 1)
        self.assertIn("132448814.77", result.message)

    def test_partial_without_correctness_is_infrastructure(self):
        result = map_adapter_result(
            {
                "status": "correct_perf_partial",
                "correctness_passed": None,
                "performance_completed": False,
                "observed_cases": [],
            }
        )
        self.assertTrue(result.infrastructure)
        self.assertEqual(result.status, "INFRASTRUCTURE_ERROR")

    def test_complete_correctness_without_performance_is_still_partial_semantics(self):
        # Complete official correctness with an absent/incomplete performance
        # result is the CORRECT_PERF_PARTIAL contract: no fabricated speedup,
        # and the cause is retryable rather than a candidate failure.
        result = map_adapter_result(
            {
                "status": "runtime_ready",
                "correctness_passed": True,
                "passed_cases": 20,
                "total_cases": 20,
                "performance_completed": False,
                "reports": {"correctness": "/tmp/correctness.json"},
                "performance_status": "performance_incomplete",
            }
        )
        self.assertEqual(result.status, CORRECT_PERF_PARTIAL)
        self.assertFalse(result.infrastructure)
        self.assertIsNone(result.speedup)
        self.assertEqual(result.performance_status, "performance_incomplete")
        self.assertIs(result.details["measurement_retryable"], True)

    def test_sampling_timeout_without_timing_is_retryable_partial(self):
        result = map_adapter_result(
            {
                "status": "correct_perf_partial",
                "correctness_passed": True,
                "passed_cases": 20,
                "total_cases": 20,
                "performance_completed": False,
                "performance_status": "sampling_timeout",
                "timeout_stage": "performance",
                "observed_cases": [{"case_number": 4, "elapsed_us": None}],
                "reports": {"correctness": "/tmp/correctness.json"},
            }
        )
        self.assertEqual(result.status, CORRECT_PERF_PARTIAL)
        self.assertEqual(result.performance_status, "sampling_timeout")
        self.assertIs(result.details["measurement_retryable"], True)
        self.assertEqual(result.details["timeout_stage"], "performance")
        self.assertIsNone(result.speedup)
        # No valid timing must not render as a measured timeout.
        self.assertIn("no valid timing", result.message)

    def test_measured_extremely_slow_is_final_not_measurement_retryable(self):
        result = map_adapter_result(
            {
                "status": "correct_perf_partial",
                "correctness_passed": True,
                "passed_cases": 20,
                "total_cases": 20,
                "performance_completed": False,
                "performance_status": "extremely_slow",
                "observed_cases": [
                    {"case_number": 4, "elapsed_us": 47_689_801.64, "reason": "gate_threshold"}
                ],
                "reports": {"correctness": "/tmp/correctness.json"},
            }
        )
        self.assertEqual(result.status, CORRECT_PERF_PARTIAL)
        self.assertEqual(result.performance_status, "extremely_slow")
        self.assertIs(result.details["measurement_retryable"], False)

    def test_correctness_timeout_is_measurement_retryable_infrastructure(self):
        result = map_adapter_result(
            {
                "status": "official_report_incomplete",
                "correctness_passed": None,
                "retryable": True,
                "failure_kind": "correctness_timeout",
                "reports": {},
            }
        )
        self.assertTrue(result.infrastructure)
        self.assertIs(result.details["retryable"], True)
        self.assertEqual(result.details["failure_kind"], "correctness_timeout")


class _RecordingProgrammer:
    def __init__(self) -> None:
        self.requests: list[CandidateRequest] = []
        self.calls = 0

    def generate(self, request: CandidateRequest) -> CandidateOutput:
        self.requests.append(request)
        self.calls += 1
        return CandidateOutput(source=f"source-{self.calls}".encode(), strategy_summary="x")

    def get_state(self):
        return {"calls": self.calls}


class _ScriptedPlanner:
    def __init__(self) -> None:
        self.requests = []
        self.calls = 0

    @property
    def llm_calls(self):
        return self.calls

    def plan(self, request):
        self.calls += 1
        self.requests.append(request)
        source = [plan.to_dict() for plan in fallback_initial_plans(request.max_families)]
        return [Plan.from_dict(dict(item, plan_id="")) for item in source]


class _PartialEvaluator:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, submission):
        self.calls += 1
        return partial()

    def load_raw_result(self, sha):
        return {"correctness_passed": True}


class _Collector:
    def __init__(self):
        self.collections = 0

    def collect(self, **kwargs):
        self.collections += 1
        return ProfileCollection(status="collected", case_ids=(2,))

    def representative_target_cases(self, formal_result, limit=3):
        return (2,)


class PartialControllerTests(unittest.TestCase):
    def test_partial_parent_triggers_optimize_expansion(self):
        planner = _ScriptedPlanner()
        programmer = _RecordingProgrammer()
        evaluator = _PartialEvaluator()
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                MCTSConfig(
                    max_search_steps=6,
                    candidates_per_iteration=1,
                    min_family_candidates=1,
                    planner_max_families=2,
                    max_children_per_node=6,
                    max_depth=5,
                    exploit_best_fraction=0.0,
                    repair_best_fraction=0.0,
                ),
                programmer,
                evaluator,
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
                profile_collector=_Collector(),
            )
            report = controller.run_search()
            partial_nodes = [n for n in controller.tree.nodes()
                             if n.status == CORRECT_PERF_PARTIAL]
            self.assertTrue(partial_nodes)
            self.assertEqual(report.correct_partial_nodes, len(partial_nodes))
            self.assertTrue(report.best_partial_node_id)
            self.assertIsNone(report.best_speedup)
            # At least one candidate was generated under OPTIMIZE from a
            # partial parent; its plan carries the replan hint.
            optimize_requests = [r for r in programmer.requests
                                 if r.generation_mode == "optimize"]
            self.assertTrue(optimize_requests)
            self.assertEqual(optimize_requests[0].parent_status, CORRECT_PERF_PARTIAL)
            optimize_planner_requests = [r for r in planner.requests if r.phase == OPTIMIZE]
            self.assertTrue(optimize_planner_requests)
            self.assertEqual(optimize_planner_requests[0].plan_kind, "replan")
            self.assertEqual(
                optimize_planner_requests[0].parent_performance_status,
                "extremely_slow",
            )
            # The partial parent profile must not be collected on the device.
            self.assertEqual(controller.profile_collection_count(), 0)

    def test_unmeasured_partial_does_not_request_replan_and_collects_profile(self):
        class _UnknownPartialEvaluator:
            def evaluate(self, submission):
                return partial(
                    performance_status="sampling_timeout",
                    observed_cases=(),
                    details={
                        "correctness_evidence": {"passed_cases": 20, "total_cases": 20},
                        "measurement_retryable": True,
                    },
                )

            def load_raw_result(self, sha):
                return {"correctness_passed": True}

        planner = _ScriptedPlanner()
        programmer = _RecordingProgrammer()
        collector = _Collector()
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                MCTSConfig(
                    max_search_steps=3,
                    candidates_per_iteration=1,
                    min_family_candidates=1,
                    planner_max_families=1,
                    max_depth=5,
                    exploit_best_fraction=0.0,
                    repair_best_fraction=0.0,
                ),
                programmer,
                _UnknownPartialEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                operator="Op",
                profile_collector=collector,
            )
            controller.run_search()
            optimize_planner_requests = [r for r in planner.requests if r.phase == OPTIMIZE]
            self.assertTrue(optimize_planner_requests)
            # Missing measurement must not be turned into an algorithm verdict.
            self.assertEqual(optimize_planner_requests[0].plan_kind, "")
            self.assertEqual(
                optimize_planner_requests[0].parent_performance_status,
                "sampling_timeout",
            )
            optimize_programmer_requests = [
                r for r in programmer.requests if r.generation_mode == "optimize"
            ]
            self.assertTrue(optimize_programmer_requests)
            feedback = optimize_programmer_requests[0].feedback
            self.assertIn("performance not measured", feedback)
            self.assertIn("sampling_timeout", feedback)
            self.assertNotIn("not a tile-tuning problem", feedback)
            self.assertNotIn("assigned algorithm is too slow", feedback)
            self.assertIn("NOT evidence", feedback)
            # Unknown measurement is not a blanket profile skip.
            self.assertGreaterEqual(controller.profile_collection_count(), 1)


if __name__ == "__main__":
    unittest.main()


class RecallWiringTests(unittest.TestCase):
    def test_planner_and_programmer_receive_current_run_facts(self):
        class _OnePlanPlanner:
            def __init__(self):
                self.requests = []
                self.calls = 0

            @property
            def llm_calls(self):
                return self.calls

            def plan(self, request):
                self.calls += 1
                self.requests.append(request)
                source = [plan.to_dict() for plan in fallback_initial_plans(request.max_families)]
                return [Plan.from_dict(dict(item, plan_id="")) for item in source]

        class _SuccessEvaluator:
            def evaluate(self, submission):
                return success(0.5)

            def load_raw_result(self, sha):
                return {}

        class _Programmer(_RecordingProgrammer):
            pass

        planner = _OnePlanPlanner()
        programmer = _Programmer()
        from control_plane.memory.search_memory import SearchMemory
        from control_plane.services.memory import MemoryService
        memory = SearchMemory()
        memory.add_root("current-run fact: case 3 requires distinct output owners")
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                MCTSConfig(max_search_steps=2, candidates_per_iteration=1,
                           min_family_candidates=1, planner_max_families=1),
                programmer,
                _SuccessEvaluator(),
                run_dir=Path(tmp) / "run",
                planner=planner,
                memory_service=MemoryService(search_memory=memory),
                operator="UnsortedSegmentSum",
                hardware="910b2",
            )
            controller.run_search()
        self.assertTrue(planner.requests)
        self.assertIn("current-run fact", planner.requests[0].memory_excerpt)
        self.assertEqual(planner.requests[0].memory_excerpt.count("current-run fact"), 1)
        self.assertEqual(
            planner.requests[0].memory_recall["text"],
            planner.requests[0].memory_excerpt,
        )
        self.assertTrue(programmer.requests)
        self.assertIn("current-run fact", programmer.requests[0].memory_excerpt)
        self.assertEqual(
            programmer.requests[0].memory_recall["text"],
            programmer.requests[0].memory_excerpt,
        )
        for request in planner.requests + programmer.requests:
            self.assertEqual(request.memory_recall.get("source"), "search_memory")
            self.assertEqual(request.memory_recall.get("records"), [])
            self.assertNotIn("reme", request.memory_recall)


if __name__ == "__main__":
    unittest.main()
