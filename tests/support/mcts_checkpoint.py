"""Reusable mcts checkpoint fixtures.

``make_config`` pins ``min_family_candidates=1`` so search-policy tests are
not distorted by the architecture-coverage quota; tests that exercise the
quota pass their own value.  Without a planner the controller uses the
deterministic fallback plans, which keeps crash-resume runs device-free and
LLM-free.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, List, Mapping, Optional

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.controller import (
    SearchReport,
    MctsController,
)
from control_plane.persistence.run_store import RunStore
from control_plane.contracts.planning import (
    INITIAL,
    Plan,
    fallback_initial_plans,
    fallback_optimization_plan,
)
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer


ITERATIONS = 8

SEED = 5


def make_config(**overrides: Any) -> MCTSConfig:
    values = {"max_search_steps": ITERATIONS, "min_family_candidates": 1}
    values.update(overrides)
    return replace(MCTSConfig(), **values)


def build_mcts_controller(
    run_dir,
    programmer=None,
    evaluator=None,
    *,
    planner=None,
    profile_collector=None,
    memory_agent=None,
    search_memory=None,
    config: Optional[MCTSConfig] = None,
    clock=None,
):
    """Assemble a crash-safe controller for tests (fallback plans by default)."""
    kwargs = {}
    if clock is not None:
        kwargs["clock"] = clock
    return MctsController(
        config=config or make_config(),
        programmer=programmer or FakeProgrammer(seed=SEED),
        evaluator=evaluator or FakeEvaluator(),
        store=RunStore(run_dir),
        planner=planner,
        profile_collector=profile_collector,
        memory_agent=memory_agent,
        search_memory=search_memory,
        operator="",
        **kwargs,
    )


class FakePlanner:
    """Deterministic planner fixture: counts calls and records requests.

    By default it returns the exact fallback plan set, so attaching it to a
    controller does not change the search trajectory; tests can script the
    initial families or optimization plans and can emit ``planning_start``
    through the controller's invocation checkpoint hook.
    """

    def __init__(
        self,
        initial: Optional[List[Plan]] = None,
        optimize_factory=None,
        *,
        optimize_plan_count: Optional[int] = None,
        fail_optimize: bool = False,
        emit_planning_start: bool = False,
    ) -> None:
        self.initial = list(initial) if initial is not None else None
        self.optimize_factory = optimize_factory
        # ``None`` mirrors the controller's deterministic fallback (one plan),
        # so planner and no-planner runs stay trajectory-identical.
        self.optimize_plan_count = optimize_plan_count
        self.fail_optimize = fail_optimize
        self.emit_planning_start = emit_planning_start
        self.calls = 0
        self.requests: List[Any] = []
        self.invocation_checkpoint = None

    @property
    def llm_calls(self) -> int:
        return self.calls

    def plan(self, request):
        self.calls += 1
        self.requests.append(request)
        if self.emit_planning_start and callable(self.invocation_checkpoint):
            self.invocation_checkpoint(Path(f"{request.phase}-{self.calls:04d}"))
        if self.fail_optimize and request.phase != INITIAL:
            raise RuntimeError("planner unavailable")
        if request.phase == INITIAL:
            plans = (
                self.initial
                if self.initial is not None
                else fallback_initial_plans(request.max_families)
            )
            return [
                Plan.from_dict(dict(plan.to_dict(), plan_id=""))
                for plan in plans[: request.max_families]
            ]
        factory = self.optimize_factory or (
            lambda plan_request: fallback_optimization_plan(
                family_id=plan_request.family_id,
                target_cases=(1,),
            )
        )
        count = self.optimize_plan_count or 1
        return [factory(request) for _ in range(count)]

    def get_state(self) -> Mapping[str, Any]:
        return {"calls": self.calls}

    def restore_state(self, state: Mapping[str, Any]) -> None:
        self.calls = int(state.get("calls", 0))


def tree_digest(tree):
    return [
        (
            node.node_id,
            node.parent_id or "",
            node.status,
            node.source_sha256,
            node.generation_mode,
            node.visits,
            round(node.value_sum, 9),
            round(node.reward, 9),
            node.terminal,
            node.exhausted,
            tuple(node.children_ids),
        )
        for node in sorted(tree.nodes(), key=lambda item: item.node_id)
    ]


def report_tuple(report: SearchReport):
    return (
        report.stop_reason,
        report.iterations_run,
        report.total_nodes,
        tuple(sorted(report.status_counts.items())),
        report.generation_attempts,
        report.duplicate_attempts,
        report.infrastructure_failures,
        report.best_node_id,
        report.best_speedup,
        report.best_source_sha256,
    )


class SimulatedCrash(BaseException):
    """Injected process crash.

    Derived from ``BaseException`` so the controller's deliberate
    "an LLM/planner failure never stops the search" ``except Exception``
    handlers do not swallow the simulated crash.
    """


class CrashingController(MctsController):
    """Raises SimulatedCrash around the checkpoint write of one event."""

    def __init__(self, crash_sequence, crash_mode="before", **kwargs):
        super().__init__(**kwargs)
        self._crash_sequence = crash_sequence
        self._crash_mode = crash_mode

    def _checkpoint_now(self, sequence):
        if sequence == self._crash_sequence and self._crash_mode == "before":
            raise SimulatedCrash(f"crash before ckpt of event {sequence}")
        super()._checkpoint_now(sequence)
        if sequence == self._crash_sequence:
            raise SimulatedCrash(f"crash after ckpt of event {sequence}")
