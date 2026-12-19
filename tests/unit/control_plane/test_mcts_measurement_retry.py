"""Batch 3: bounded same-source measurement retry, attempts and resume.

A measurement-unknown evaluation verdict (performance sampling timeout,
incomplete performance evidence, exhausted candidate budget, device busy) is
not candidate evidence: the controller re-evaluates the *same* generated
source before any selection or programmer call, persists the pending work in
the checkpoint and the ``evaluation_pending`` event, and attaches exactly one
final disposition (``CORRECT_PERF_PARTIAL`` when correctness is complete,
otherwise one infrastructure event) when the bounded retries are exhausted.

The evaluation service records one immutable attempt directory per invocation
and repoints the latest-result pointer; a controller-supplied wall-clock budget
caps the adapter's whole-candidate deadline (and skips a measurement that
cannot fit).

Run from the repository root:

    .venv/bin/python -m unittest tests.unit.control_plane.test_mcts_measurement_retry -v
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from cannbench_adapter.source_archive import pack_source
from control_plane.contracts.candidate import CandidateSubmission
from control_plane.contracts.evidence import (
    CORRECT_PERF_PARTIAL,
    INFRASTRUCTURE_ERROR,
    SUCCESS,
    EvaluationResult,
)
from control_plane.controllers.mcts.config import MCTSConfig, budgets_from_config
from control_plane.controllers.mcts.controller import (
    STOP_ROOT_EXHAUSTED,
    MctsController,
)
from control_plane.persistence import events as event_kinds
from control_plane.persistence.run_store import RunStore
from control_plane.services.evaluation import EvaluationService
from tests.support.mcts_checkpoint import (
    CrashingController,
    SimulatedCrash,
    tree_digest,
)
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer


RUN_SEED = 11


def retry_config(**overrides):
    """Minimal closed loop: one initial candidate, no further expansion.

    ``max_depth=1`` makes the first attached node terminal, so a run ends with
    ``STOP_ROOT_EXHAUSTED`` instead of evaluating extra candidates; pending
    retries happen before selection and are therefore easy to count exactly.
    """
    values = {
        "max_search_steps": 4,
        "min_family_candidates": 1,
        "planner_max_families": 1,
        "max_depth": 1,
    }
    values.update(overrides)
    return replace(MCTSConfig(), **values)


def retryable_partial(performance_status: str = "sampling_timeout"):
    return EvaluationResult(
        status=CORRECT_PERF_PARTIAL,
        message=f"correct candidate without complete performance: {performance_status}",
        performance_status=performance_status,
        observed_cases=(
            {"case_number": 1, "elapsed_us": None, "reason": "no valid timing"},
        ),
        details={
            "measurement_retryable": True,
            "performance_status": performance_status,
            "correctness_evidence": {"passed_cases": 20, "total_cases": 20},
        },
    )


def retryable_infra(failure_kind: str = "correctness_timeout"):
    return EvaluationResult.infra_error(
        f"evaluation did not start/complete: {failure_kind}",
        failure_kind=failure_kind,
        retryable=True,
        measurement_retryable=True,
    )


def success(speedup: float = 1.25):
    return EvaluationResult(status=SUCCESS, speedup=speedup, message="measured")


class StepClock:
    """Deterministic monotonic clock: one second per call."""

    def __init__(self, start: float = 0.0, step: float = 1.0) -> None:
        self.value = float(start)
        self.step = float(step)

    def __call__(self) -> float:
        now = self.value
        self.value += self.step
        return now


class SequenceEvaluator:
    """Scripted verdicts; every submission/budget is recorded."""

    def __init__(self, verdicts) -> None:
        self.verdicts = list(verdicts)
        self.calls = 0
        self.submissions = []
        self.budgets = []

    def evaluate(self, submission, budget_seconds=None):
        self.submissions.append(submission)
        self.budgets.append(budget_seconds)
        verdict = self.verdicts[min(self.calls, len(self.verdicts) - 1)]
        self.calls += 1
        return verdict


def build_controller(
    run_dir,
    evaluator,
    *,
    config=None,
    programmer=None,
    clock=None,
    budget_clock=None,
    crash_sequence=None,
    crash_mode="after",
):
    kwargs = dict(
        config=config or retry_config(),
        programmer=programmer or FakeProgrammer(seed=RUN_SEED),
        evaluator=evaluator,
        store=RunStore(run_dir),
    )
    if clock is not None:
        kwargs["clock"] = clock
    if budget_clock is not None:
        kwargs["budget_clock"] = budget_clock
    if crash_sequence is None:
        return MctsController(**kwargs)
    return CrashingController(
        crash_sequence=crash_sequence, crash_mode=crash_mode, **kwargs
    )


def event_kinds_for(run_dir):
    return [event["kind"] for event in RunStore(run_dir).load_events()]


def run_reference(run_dir, verdicts, config=None):
    evaluator = SequenceEvaluator(verdicts)
    controller = build_controller(
        run_dir,
        evaluator,
        programmer=FakeProgrammer(seed=RUN_SEED),
        config=config,
    )
    return controller, controller.run_search()


def pending_event_sequence(run_dir) -> int:
    return next(
        event["sequence"]
        for event in RunStore(run_dir).load_events()
        if event["kind"] == event_kinds.EVALUATION_PENDING
    )


class MeasurementRetryControllerTests(unittest.TestCase):
    def test_retry_success_attaches_once_without_new_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            evaluator = SequenceEvaluator([retryable_partial(), success(1.3)])
            programmer = FakeProgrammer(seed=RUN_SEED)
            controller = build_controller(
                run_dir, evaluator, programmer=programmer
            )
            report = controller.run_search()

            nodes = [node for node in controller.tree.nodes() if not node.is_root]
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].status, SUCCESS)
            self.assertAlmostEqual(nodes[0].speedup, 1.3)
            # The retry spends one evaluator call but no programmer call.
            self.assertEqual(evaluator.calls, 2)
            self.assertEqual(len(programmer.requests), 1)
            self.assertEqual(report.generation_attempts, 1)
            self.assertEqual(report.total_nodes, 1)
            self.assertEqual(report.infrastructure_failures, 0)
            self.assertEqual(report.stop_reason, STOP_ROOT_EXHAUSTED)
            # Exactly one pending event and one attach; no duplicate reward.
            kinds = event_kinds_for(run_dir)
            self.assertEqual(kinds.count(event_kinds.EVALUATION_PENDING), 1)
            self.assertEqual(kinds.count(event_kinds.NODE_ATTACHED), 1)
            self.assertNotIn(event_kinds.INFRASTRUCTURE_ERROR, kinds)
            self.assertEqual(nodes[0].visits, 1)
            self.assertEqual(controller.tree.root.visits, 1)
            # The final checkpoint has no outstanding retry.
            self.assertIsNone(
                RunStore(run_dir).load_checkpoint().get("pending_evaluation")
            )

    def test_retry_budget_boundary_attaches_one_correct_partial(self) -> None:
        with self.subTest("zero_retry_budget_attaches_final_partial_immediately"):
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "run"
                evaluator = SequenceEvaluator([retryable_partial()])
                controller = build_controller(
                    run_dir,
                    evaluator,
                    config=retry_config(max_measurement_retries=0),
                )
                report = controller.run_search()
                nodes = [node for node in controller.tree.nodes() if not node.is_root]
                self.assertEqual(len(nodes), 1)
                self.assertEqual(nodes[0].status, CORRECT_PERF_PARTIAL)
                # No retry happened: one evaluation for the one generation.
                self.assertEqual(evaluator.calls, 1)
                self.assertEqual(report.correct_partial_nodes, 1)
                self.assertEqual(
                    event_kinds_for(run_dir).count(event_kinds.EVALUATION_PENDING), 0
                )

        with self.subTest("retry_exhaustion_attaches_one_correct_partial"):
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "run"
                evaluator = SequenceEvaluator(
                    [
                        retryable_partial("sampling_timeout"),
                        retryable_partial("performance_incomplete"),
                        retryable_partial("evaluation_budget_exhausted"),
                    ]
                )
                controller = build_controller(
                    run_dir,
                    evaluator,
                    config=retry_config(max_measurement_retries=1),
                )
                report = controller.run_search()
                nodes = [node for node in controller.tree.nodes() if not node.is_root]
                self.assertEqual(len(nodes), 1)
                self.assertEqual(nodes[0].status, CORRECT_PERF_PARTIAL)
                self.assertIsNone(nodes[0].speedup)
                self.assertEqual(nodes[0].performance_status, "performance_incomplete")
                self.assertEqual(len(nodes[0].observed_cases), 1)
                # initial attempt + max_measurement_retries on the same source.
                self.assertEqual(evaluator.calls, 2)
                self.assertEqual(report.generation_attempts, 1)
                self.assertEqual(report.infrastructure_failures, 0)
                kinds = event_kinds_for(run_dir)
                self.assertEqual(kinds.count(event_kinds.EVALUATION_PENDING), 1)
                self.assertEqual(kinds.count(event_kinds.NODE_ATTACHED), 1)
                self.assertNotIn(event_kinds.INFRASTRUCTURE_ERROR, kinds)

    def test_retry_exhaustion_without_correctness_routes_infrastructure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            evaluator = SequenceEvaluator([retryable_infra("correctness_timeout")])
            controller = build_controller(
                run_dir,
                evaluator,
                config=retry_config(
                    max_measurement_retries=1, max_search_steps=2
                ),
            )
            report = controller.run_search()
            nodes = [node for node in controller.tree.nodes() if not node.is_root]
            self.assertEqual(nodes, [])
            self.assertEqual(report.total_nodes, 0)
            # Two evaluations of the first generated source (initial + retry).
            first_source = evaluator.submissions[0].source_sha256
            self.assertEqual(
                sum(1 for row in evaluator.submissions if row.source_sha256 == first_source),
                2,
            )
            infra = [
                event
                for event in RunStore(run_dir).load_events()
                if event["kind"] == event_kinds.INFRASTRUCTURE_ERROR
            ]
            self.assertTrue(infra)
            self.assertEqual(infra[0]["payload"]["failure_kind"], "correctness_timeout")
            self.assertGreaterEqual(report.infrastructure_failures, 1)
            self.assertIsNone(
                RunStore(run_dir).load_checkpoint().get("pending_evaluation")
            )

    def test_extremely_slow_partial_is_not_retried(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            measured = EvaluationResult(
                status=CORRECT_PERF_PARTIAL,
                message="correct candidate without complete performance: extremely_slow",
                performance_status="extremely_slow",
                observed_cases=({"case_number": 5, "elapsed_us": 218575.51},),
                details={
                    "measurement_retryable": False,
                    "correctness_evidence": {"passed_cases": 20, "total_cases": 20},
                },
            )
            evaluator = SequenceEvaluator([measured])
            controller = build_controller(run_dir, evaluator)
            controller.run_search()
            self.assertEqual(evaluator.calls, 1)
            nodes = [node for node in controller.tree.nodes() if not node.is_root]
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].status, CORRECT_PERF_PARTIAL)
            self.assertEqual(nodes[0].performance_status, "extremely_slow")
            self.assertEqual(
                event_kinds_for(run_dir).count(event_kinds.EVALUATION_PENDING), 0
            )

    def test_retryable_infrastructure_is_retried_then_succeeds(self) -> None:
        with self.subTest("budget_skip_is_retried_then_succeeds_single_node"):
            skip = EvaluationResult.infra_error(
                "insufficient remaining wall budget to start an evaluation",
                failure_kind="evaluation_budget_exhausted",
                retryable=True,
                measurement_retryable=True,
                effective_budget_seconds=170.0,
            )
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "run"
                evaluator = SequenceEvaluator([skip, success(1.15)])
                programmer = FakeProgrammer(seed=RUN_SEED)
                controller = build_controller(
                    run_dir, evaluator, programmer=programmer
                )
                report = controller.run_search()
                nodes = [node for node in controller.tree.nodes() if not node.is_root]
                self.assertEqual(len(nodes), 1)
                self.assertEqual(nodes[0].status, SUCCESS)
                self.assertEqual(len(programmer.requests), 1)
                self.assertEqual(evaluator.calls, 2)
                self.assertEqual(report.generation_attempts, 1)
                self.assertEqual(
                    event_kinds_for(run_dir).count(event_kinds.EVALUATION_PENDING), 1
                )
                self.assertEqual(
                    event_kinds_for(run_dir).count(event_kinds.NODE_ATTACHED), 1
                )

        with self.subTest("device_busy_is_retried_without_new_generation"):
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "run"
                evaluator = SequenceEvaluator(
                    [retryable_infra("device_busy"), success(1.1)]
                )
                programmer = FakeProgrammer(seed=RUN_SEED)
                controller = build_controller(
                    run_dir, evaluator, programmer=programmer
                )
                report = controller.run_search()
                nodes = [node for node in controller.tree.nodes() if not node.is_root]
                self.assertEqual(len(nodes), 1)
                self.assertEqual(nodes[0].status, SUCCESS)
                self.assertEqual(len(programmer.requests), 1)
                self.assertEqual(report.generation_attempts, 1)
                self.assertEqual(
                    event_kinds_for(run_dir).count(event_kinds.EVALUATION_PENDING), 1
                )

    def test_retry_can_end_with_measured_slow_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            measured_slow = EvaluationResult(
                status=CORRECT_PERF_PARTIAL,
                message="correct candidate without complete performance: extremely_slow",
                performance_status="extremely_slow",
                observed_cases=({"case_number": 5, "elapsed_us": 218575.51},),
                details={
                    "measurement_retryable": False,
                    "correctness_evidence": {"passed_cases": 20, "total_cases": 20},
                },
            )
            evaluator = SequenceEvaluator([retryable_partial(), measured_slow])
            controller = build_controller(run_dir, evaluator)
            report = controller.run_search()
            nodes = [node for node in controller.tree.nodes() if not node.is_root]
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].status, CORRECT_PERF_PARTIAL)
            self.assertEqual(nodes[0].performance_status, "extremely_slow")
            self.assertEqual(len(nodes[0].observed_cases), 1)
            self.assertEqual(evaluator.calls, 2)
            self.assertEqual(report.generation_attempts, 1)
            kinds = event_kinds_for(run_dir)
            self.assertEqual(kinds.count(event_kinds.EVALUATION_PENDING), 1)
            self.assertEqual(kinds.count(event_kinds.NODE_ATTACHED), 1)

    def test_pending_retry_counts_toward_llm_sessions_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            evaluator = SequenceEvaluator([retryable_partial(), success()])
            controller = build_controller(run_dir, evaluator)
            report = controller.run_search()
            self.assertEqual(evaluator.calls, 2)
            # One programmer generation, no planner: retries are not sessions.
            self.assertEqual(report.generation_attempts, 1)
            self.assertEqual(report.llm_sessions_used, 1)

    def test_resume_does_not_reset_the_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            config = retry_config(run_budget_seconds=100.0)
            first_clock = StepClock()
            controller = build_controller(
                run_dir,
                SequenceEvaluator([success()]),
                config=config,
                clock=first_clock,
                budget_clock=first_clock,
            )
            controller.run_search()
            saved = json.loads((run_dir / "run_budget.json").read_text())
            deadline = saved["deadline"]
            started_at = saved["started_at"]
            self.assertIsNotNone(deadline)

            resumed_clock = StepClock(start=10_000.0)
            resumed = build_controller(
                run_dir,
                SequenceEvaluator([success()]),
                config=config,
                clock=resumed_clock,
                budget_clock=resumed_clock,
            )
            report = resumed.run_search()
            # A new process clock starts far in the future; the persisted
            # absolute deadline is authoritative and is never renewed.
            self.assertEqual(resumed.budget.deadline, deadline)
            self.assertEqual(resumed.budget.started_at, started_at)
            self.assertIn(report.stop_reason, {"run_budget", "root_exhausted"})

    def test_evaluator_receives_per_candidate_timeout_not_remaining_wall(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            evaluator = SequenceEvaluator([retryable_partial(), success()])
            config = retry_config(
                run_budget_seconds=1000.0,
                evaluation_timeout_seconds=500.0,
                termination_reserve_seconds=15.0,
            )
            controller = build_controller(run_dir, evaluator, config=config)
            controller.run_search()
            # Each new normal attempt gets its own per-candidate timeout;
            # only a crash-resume of the same attempt keeps the old deadline.
            self.assertEqual(len(evaluator.budgets), 2)
            self.assertAlmostEqual(evaluator.budgets[0], 500.0, delta=0.1)
            self.assertLessEqual(evaluator.budgets[1], 500.0)
            self.assertAlmostEqual(evaluator.budgets[1], 500.0, delta=1.0)


class EvaluationCloseoutTests(unittest.TestCase):
    def test_delivered_source_without_started_evaluation_is_not_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [0.0]
            programmer = FakeProgrammer(seed=RUN_SEED)
            generate = programmer.generate
            def deliver(request):
                output = generate(request)
                now[0] = 105.0
                return output
            programmer.generate = deliver
            evaluator = SequenceEvaluator([success()])
            controller = build_controller(
                Path(tmp) / "run", evaluator,
                programmer=programmer,
                clock=lambda: now[0],
                budget_clock=lambda: now[0],
                config=retry_config(
                    run_budget_seconds=100.0, termination_reserve_seconds=0
                ),
            )
            report = controller.run_search()
            # Source was delivered after the deadline but formal evaluation
            # never started: no post-deadline measurement and no fabricated node.
            self.assertEqual(evaluator.calls, 0)
            self.assertEqual(report.generation_attempts, 1)
            self.assertEqual(report.unstarted_candidates, 1)
            self.assertTrue(report.unstarted_source_sha256)
            self.assertIsNone(report.best_speedup)
            self.assertEqual(report.stop_reason, "run_budget")

    def test_normal_retry_gets_new_timeout_after_training_deadline(self):
        for first_finished in (29.0, 31.0):
            with self.subTest(first_finished=first_finished), tempfile.TemporaryDirectory() as tmp:
                now = [0.0]
                evaluator = SequenceEvaluator([retryable_infra("evaluation_timeout"), success()])
                evaluate = evaluator.evaluate

                def measured(
                    submission,
                    budget_seconds=None,
                    evaluate=evaluate,
                    evaluator=evaluator,
                    now=now,
                    first_finished=first_finished,
                ):
                    result = evaluate(submission, budget_seconds)
                    if evaluator.calls == 1:
                        now[0] = first_finished
                    return result

                evaluator.evaluate = measured
                controller = build_controller(
                    Path(tmp) / "run", evaluator,
                    config=retry_config(run_budget_seconds=1, evaluation_timeout_seconds=30),
                    clock=lambda now=now: now[0], budget_clock=lambda now=now: now[0],
                )
                report = controller.run_search()
                self.assertEqual(evaluator.budgets, [30.0, 30.0])
                self.assertEqual(report.generation_attempts, 1)
                self.assertEqual(report.best_speedup, 1.25)
                transaction = controller.budget.last_formal_transaction
                self.assertEqual(transaction["started_at"], 0.0)
                self.assertEqual(transaction["attempt"], 2)
                self.assertEqual(transaction["attempt_deadline"], first_finished + 30)

    def test_retry_crash_boundaries_resume_the_reserved_attempt(self):
        for boundary in ("before_budget", "after_budget", "in_evaluator"):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "run"
                now = [0.0]
                config = retry_config(run_budget_seconds=1, evaluation_timeout_seconds=30)
                evaluator = SequenceEvaluator([retryable_infra("evaluation_timeout")])
                evaluate = evaluator.evaluate

                def measured(
                    submission,
                    budget_seconds=None,
                    evaluate=evaluate,
                    evaluator=evaluator,
                    now=now,
                ):
                    result = evaluate(submission, budget_seconds)
                    if evaluator.calls == 1:
                        now[0] = 29.0
                        return result
                    now[0] = 31.0
                    raise SimulatedCrash("retry was running")

                evaluator.evaluate = measured
                controller = build_controller(
                    run_dir, evaluator, config=config,
                    clock=lambda now=now: now[0], budget_clock=lambda now=now: now[0],
                )
                begin = controller.budget.begin_formal_transaction

                def crash_at_transition(boundary=boundary, begin=begin, **kwargs):
                    if kwargs["attempt"] == 2 and boundary == "before_budget":
                        raise SimulatedCrash("pending checkpoint already reserved retry")
                    value = begin(**kwargs)
                    if kwargs["attempt"] == 2 and boundary == "after_budget":
                        raise SimulatedCrash("budget reserved retry, not started")
                    return value

                with patch.object(controller.budget, "begin_formal_transaction", crash_at_transition):
                    with self.assertRaises(SimulatedCrash):
                        controller.run_search()
                pending = RunStore(run_dir).load_checkpoint()["pending_evaluation"]
                self.assertEqual((pending["attempts"], pending["attempt_state"]), (2, "running"))

                now[0] = 36.0
                resumed_eval = SequenceEvaluator([success(1.4)])
                resumed = build_controller(
                    run_dir, resumed_eval, config=config,
                    clock=lambda now=now: now[0], budget_clock=lambda now=now: now[0],
                )
                report = resumed.run_search()
                self.assertEqual(resumed_eval.budgets, [23.0 if boundary == "in_evaluator" else 30.0])
                self.assertEqual(report.generation_attempts, 1)
                self.assertEqual(report.best_speedup, 1.4)
                self.assertEqual(resumed.budget.last_formal_transaction["attempt"], 2)
                self.assertEqual(resumed.budget.last_formal_transaction["started_at"], 0.0)

    def test_started_formal_evaluation_resumes_after_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            now = [0.0]
            config = retry_config(
                run_budget_seconds=100.0,
                evaluation_timeout_seconds=500.0,
                termination_reserve_seconds=0,
            )
            evaluator = SequenceEvaluator([success()])
            def crash(submission, budget_seconds=None):
                raise SimulatedCrash("interrupted formal")
            evaluator.evaluate = crash
            controller = build_controller(
                run_dir, evaluator, config=config,
                clock=lambda: now[0], budget_clock=lambda: now[0],
            )
            with self.assertRaises(SimulatedCrash):
                controller.run_search()
            saved_source = controller._pending_evaluation["source_sha256"]
            saved_budget = json.loads((run_dir / "run_budget.json").read_text())
            self.assertTrue(
                saved_budget["active_formal_transaction"]["started"]
            )

            now[0] = 120.0
            resumed_eval = SequenceEvaluator([success(1.4)])
            resumed = build_controller(
                run_dir, resumed_eval, config=config,
                clock=lambda: now[0], budget_clock=lambda: now[0],
            )
            report = resumed.run_search()
            self.assertEqual(resumed_eval.submissions[0].source_sha256, saved_source)
            # The original attempt started near t=0 with a 500s attempt
            # deadline; resuming at t=120 gets only the remaining ~380s.
            self.assertEqual(len(resumed_eval.budgets), 1)
            self.assertAlmostEqual(resumed_eval.budgets[0], 380.0, delta=2.0)
            self.assertEqual(report.generation_attempts, 1)
            self.assertEqual(report.best_speedup, 1.4)


class MeasurementPendingResumeTests(unittest.TestCase):
    def _reference(self, run_dir: Path, verdicts):
        controller, report = run_reference(run_dir, verdicts)
        return controller, report, None, None

    def test_pending_replays_and_resumes_without_programmer_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reference_dir = Path(tmp) / "reference"
            reference, reference_report, _, _ = self._reference(
                reference_dir, [retryable_partial(), success(1.4)]
            )
            reference_events = (reference_dir / "events.jsonl").read_bytes()
            pending_sequence = pending_event_sequence(reference_dir)

            crash_dir = Path(tmp) / "crash"
            crashing_evaluator = SequenceEvaluator(
                [retryable_partial(), success(1.4)]
            )
            crashing_programmer = FakeProgrammer(seed=RUN_SEED)
            crashing = build_controller(
                crash_dir,
                crashing_evaluator,
                programmer=crashing_programmer,
                crash_sequence=pending_sequence,
                crash_mode="after",
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()

            checkpoint = RunStore(crash_dir).load_checkpoint()
            self.assertIsNotNone(checkpoint.get("pending_evaluation"))
            self.assertEqual(checkpoint["pending_evaluation"]["source_sha256"],
                             crashing._pending_evaluation["source_sha256"])

            resumed_evaluator = SequenceEvaluator([success(1.4)])
            resumed_programmer = FakeProgrammer(seed=RUN_SEED)
            resumed = build_controller(
                crash_dir, resumed_evaluator, programmer=resumed_programmer
            )
            resumed_report = resumed.run_search()

            # No new generation: the pending source is retried in place.
            self.assertEqual(resumed_programmer._calls, 1)
            self.assertEqual(resumed_report.generation_attempts, 1)
            self.assertEqual(len(resumed_evaluator.submissions), 1)
            self.assertEqual(
                resumed_evaluator.submissions[0].source_sha256,
                checkpoint["pending_evaluation"]["source_sha256"],
            )
            self.assertEqual(
                tree_digest(reference.tree), tree_digest(resumed.tree)
            )
            self.assertEqual(
                reference_report.total_nodes, resumed_report.total_nodes
            )
            self.assertEqual(
                reference_report.status_counts, resumed_report.status_counts
            )
            # Replay restored the pending event, it did not re-emit it.
            self.assertEqual(
                reference_events, (crash_dir / "events.jsonl").read_bytes()
            )
            self.assertIsNone(resumed._pending_evaluation)

    def test_resume_after_retry_attach_never_duplicates_node_or_reward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reference_dir = Path(tmp) / "reference"
            reference, _, _, _ = self._reference(
                reference_dir, [retryable_partial(), success(1.4)]
            )
            attach_sequence = next(
                event["sequence"]
                for event in RunStore(reference_dir).load_events()
                if event["kind"] == event_kinds.NODE_ATTACHED
            )

            crash_dir = Path(tmp) / "crash"
            crashing = build_controller(
                crash_dir,
                SequenceEvaluator([retryable_partial(), success(1.4)]),
                programmer=FakeProgrammer(seed=RUN_SEED),
                crash_sequence=attach_sequence,
                crash_mode="after",
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()

            resumed = build_controller(
                crash_dir, SequenceEvaluator([success(1.4)])
            )
            report = resumed.run_search()
            nodes = [node for node in resumed.tree.nodes() if not node.is_root]
            self.assertEqual(len(nodes), 1)
            self.assertEqual(tree_digest(reference.tree), tree_digest(resumed.tree))
            self.assertEqual(nodes[0].visits, 1)
            self.assertEqual(report.generation_attempts, 1)
            self.assertEqual(
                event_kinds_for(crash_dir).count(event_kinds.NODE_ATTACHED), 1
            )
            self.assertIsNone(resumed._pending_evaluation)

    def test_missing_pending_source_drops_to_single_infrastructure_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Discover the pending event sequence on a reference run.
            reference_dir = Path(tmp) / "reference"
            self._reference(reference_dir, [retryable_partial(), success()])
            pending_sequence = pending_event_sequence(reference_dir)
            run_dir = Path(tmp) / "run"
            crashing = build_controller(
                run_dir,
                SequenceEvaluator([retryable_partial()]),
                programmer=FakeProgrammer(seed=RUN_SEED),
                crash_sequence=pending_sequence,
                crash_mode="after",
                config=retry_config(max_search_steps=2),
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()
            checkpoint = RunStore(run_dir).load_checkpoint()
            previous = checkpoint["pending_evaluation"]
            self.assertIsNotNone(previous)
            source_sha256 = previous["source_sha256"]
            # Simulate a pruned/lost CAS blob for the pending source.
            (run_dir / "sources" / source_sha256).unlink()

            resumed = build_controller(
                run_dir,
                SequenceEvaluator([success(1.2)]),
                programmer=FakeProgrammer(seed=RUN_SEED),
                config=retry_config(max_search_steps=2),
            )
            report = resumed.run_search()
            infra = [
                event
                for event in RunStore(run_dir).load_events()
                if event["kind"] == event_kinds.INFRASTRUCTURE_ERROR
            ]
            self.assertEqual(len(infra), 1)
            self.assertEqual(
                infra[0]["payload"]["failure_kind"], "pending_source_missing"
            )
            # No node for the unrecoverable source; the search continues with a
            # normal generation in the released iteration.
            sources = [
                node.source_sha256
                for node in resumed.tree.nodes()
                if not node.is_root
            ]
            self.assertNotIn(source_sha256, sources)
            self.assertEqual(report.generation_attempts, 2)
            self.assertIsNone(resumed._pending_evaluation)


class EvaluationServiceAttemptTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="eval-attempts-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def submission(self, source: bytes = b"void kernel() {}") -> CandidateSubmission:
        root = self.tmp / "submission"
        (root / "csrc").mkdir(parents=True, exist_ok=True)
        (root / "csrc" / "kernel.cpp").write_bytes(source)
        archive = pack_source(root)
        return CandidateSubmission(
            source_sha256=hashlib.sha256(archive).hexdigest(),
            source=archive,
            generation_mode="initial",
            parent_node_id="ROOT",
        )

    def service(self) -> EvaluationService:
        return EvaluationService("Op", None, None, 0, self.tmp / "reports")

    def test_independent_attempt_dirs_and_latest_pointer(self) -> None:
        calls = []

        def fake_evaluate(profile, catalog, operator, source_root, report_dir,
                          *, execute, device, **kwargs):
            calls.append({"report_dir": Path(report_dir), **kwargs})
            return {
                "status": "evaluated",
                "compile_success": True,
                "correctness_passed": False,
                "reports": {},
            }

        submission = self.submission()
        evaluator = self.service()
        with patch(
            "control_plane.services.evaluation.evaluate_submission_staged",
            side_effect=fake_evaluate,
        ):
            first = evaluator.evaluate(submission)
            first_attempts = set((evaluator.report_dir(submission.source_sha256) / "attempts").iterdir())
            second = evaluator.evaluate(submission)

        self.assertEqual(first.status, second.status)
        report_dir = evaluator.report_dir(submission.source_sha256)
        attempts = sorted(
            (path for path in (report_dir / "attempts").iterdir() if path.is_dir()),
            key=lambda path: (path.stat().st_mtime_ns, path.name),
        )
        self.assertEqual(len(attempts), 2)
        for attempt in attempts:
            self.assertRegex(attempt.name, r"\d{8}T\d{6}Z-[0-9a-f]{8}$")
            self.assertTrue((attempt / "adapter_result.json").is_file())
        latest = json.loads((report_dir / "adapter_result.json").read_text())
        self.assertEqual(latest["evaluation_attempt"], 2)
        # Shared filesystems can give both attempt directories identical mtimes;
        # a random UUID suffix is not chronological. Identify the newly created
        # directory across the second invocation instead of guessing its order.
        new_attempts = set(attempts) - first_attempts
        self.assertEqual(len(new_attempts), 1)
        last_attempt = new_attempts.pop()
        self.assertEqual(latest["evaluation_attempt_id"], last_attempt.name)
        self.assertEqual(
            Path(latest["evaluation_attempt_dir"]).resolve(),
            last_attempt.resolve(),
        )
        self.assertEqual(
            evaluator.raw_results[submission.source_sha256]["evaluation_attempt"], 2
        )
        # The canonical latest pointer equals the newest attempt's verdict.
        newest = last_attempt / "adapter_result.json"
        self.assertEqual(json.loads(newest.read_text()), latest)
        # The adapter receives the stable per-source report dir, not the
        # attempt dir, so batch-2 reuse state stays visible across invocations.
        self.assertEqual({call["report_dir"] for call in calls}, {report_dir})

    def test_budget_is_forwarded_as_timeout_seconds(self) -> None:
        seen = []

        def fake_evaluate(profile, catalog, operator, source_root, report_dir,
                          *, execute, device, **kwargs):
            seen.append(kwargs)
            return {"status": "evaluated", "compile_success": False}

        evaluator = self.service()
        submission = self.submission()
        with patch(
            "control_plane.services.evaluation.evaluate_submission_staged",
            side_effect=fake_evaluate,
        ):
            evaluator.evaluate(submission, budget_seconds=1000.0)
            evaluator.evaluate(submission)

        # Defaults: profile cap 1800s, termination reserve 15s.
        self.assertEqual(seen[0], {"timeout_seconds": 985.0})
        # Omitting budget_seconds keeps the adapter default.
        self.assertEqual(seen[1], {})

    def test_insufficient_budget_skips_measurement_and_records_no_attempt(self) -> None:
        called = []

        def fake_evaluate(*args, **kwargs):
            called.append((args, kwargs))
            return {"status": "evaluated", "compile_success": True}

        evaluator = self.service()
        submission = self.submission()
        with patch(
            "control_plane.services.evaluation.evaluate_submission_staged",
            side_effect=fake_evaluate,
        ):
            result = evaluator.evaluate(submission, budget_seconds=100.0)

        self.assertEqual(called, [])
        self.assertEqual(result.status, INFRASTRUCTURE_ERROR)
        self.assertTrue(result.infrastructure)
        self.assertEqual(
            result.details["failure_kind"], "evaluation_budget_exhausted"
        )
        self.assertTrue(result.details["measurement_retryable"])
        self.assertEqual(result.details["effective_budget_seconds"], 85.0)
        report_dir = evaluator.report_dir(submission.source_sha256)
        self.assertFalse((report_dir / "adapter_result.json").exists())
        self.assertFalse((report_dir / "attempts").exists())


class MeasurementRetryConfigTests(unittest.TestCase):
    def test_budgets_from_config_reads_retry_and_evaluation_budget(self) -> None:
        with self.subTest("configured_values"):
            budgets = budgets_from_config(
                {
                    "mcts": {"max_measurement_retries": 4},
                    "cannbench": {
                        "runtime": {
                            "evaluation_timeout_seconds": 900,
                            "termination_reserve_seconds": 5,
                        }
                    },
                }
            )
            self.assertEqual(budgets["max_measurement_retries"], 4)
            self.assertEqual(budgets["evaluation_timeout_seconds"], 900.0)
            self.assertEqual(budgets["termination_reserve_seconds"], 5.0)

        with self.subTest("bounded_defaults"):
            budgets = budgets_from_config({"mcts": {}})
            self.assertEqual(budgets["max_measurement_retries"], 2)
            self.assertEqual(budgets["evaluation_timeout_seconds"], 1800.0)
            self.assertEqual(budgets["termination_reserve_seconds"], 15.0)


if __name__ == "__main__":
    unittest.main()
