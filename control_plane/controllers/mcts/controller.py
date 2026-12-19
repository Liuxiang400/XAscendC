"""MCTS Controller: the sole owner of search state.

One iteration:

    1. select the parent for the next candidate batch (initial plans, the
       initial-branch exploration quota, exploit reservation, then UCT)
    2. route ROOT -> initial, FAILED -> debug, SUCCESS -> optimize
    3. resolve this expansion's plan:
       * INITIAL consumes the next planned architecture;
       * DEBUG reuses its parent's plan (no extra planner call);
       * OPTIMIZE runs one planning batch: the controller collects/reuses a
         profile, asks the planner for independent plans and assigns one plan
         per child candidate in the batch;
    4. generate one candidate per plan slot, dedupe by source hash
    5. run the deterministic Evaluator, attach the node with its ``plan_id``
       and the advisory plan/source-location alignment record
    6. compute reward, backpropagate and refresh terminal/exhausted flags
    7. update global best (by measured speedup only)

Hard constraints enforced here:

    * infrastructure errors create no node and never backpropagate;
    * duplicate source is not re-evaluated;
    * a programmer never picks a plan out of several suggestions: each
      candidate is assigned exactly one plan;
    * reward and global best stay score-based, never plan-based;
    * planner and profile-collection calls are charged to the controller's
      own accounting; a planner or profile failure degrades to an explicit
      inferred fallback plan, never to a stopped search.

Crash safety
------------
With a :class:`RunStore` attached every state-mutating step follows
``apply state -> fsync-append one event -> atomic checkpoint``.  The
checkpoint stores the resume cursor, counters, the tree, the initial plans,
the assigned plan registry and every planning batch, so a restart reuses
completed planning/collection and keeps interrupted planner calls charged.
Measurement-unknown outcomes additionally persist a ``pending_evaluation``
record (source, parent, plan, attempt slot, retry count and last verdict) that
is replayed before selection; a restart re-evaluates the same source without
spending a programmer generation and the final disposition is attached once.
Checkpoints from the pre-planner protocol are rejected with an explicit
"new run directory required" error rather than migrated.
"""

from __future__ import annotations

from control_plane.persistence.controller_resume import ControllerResumeMixin

import dataclasses
import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from cannbench_adapter.fsutil import atomic_write_json, read_json


from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.planning import PlanningMixin
from control_plane.controllers.mcts.feedback import CandidateFeedbackMixin
from control_plane.controllers.mcts.v4_governance import V4GovernanceMixin
from control_plane.controllers.mcts.report import (
    STOP_AGENT_TIMEOUT_LIMIT,
    STOP_BUDGET,
    STOP_INFRA_LIMIT,
    STOP_ROOT_EXHAUSTED,
    SearchReport,
    report_to_run_result,
)
from control_plane.persistence.checkpoint import node_to_dict
from control_plane.persistence.events import EventLog
from control_plane.persistence.run_store import (
    STATUS_ABORTED,
    STATUS_COMPLETED,
    RunStore,
)
from control_plane.memory.search_memory import SearchMemory
from control_plane.services.memory import MemoryService
from control_plane.contracts.run import RunResult
from control_plane.contracts.planning import Plan
from control_plane.run_budget import BudgetExpired, RunBudget
from control_plane.controllers.mcts.termination import (
    TerminationPolicy,
    TerminationSnapshot,
)
from control_plane.persistence import events as event_kinds
from control_plane.contracts.candidate import (
    OPTIMIZE,
    CandidateOutput,
    CandidateRequest,
    CandidateSubmission,
)
from control_plane.contracts.evidence import (
    CORRECT_PERF_PARTIAL,
    GENERATION_ERROR,
    INFRASTRUCTURE_ERROR,
    INCORRECT,
    SUCCESS,
    EvaluationResult,
)
from control_plane.controllers.mcts.tree import SearchNode, generation_mode_for
from control_plane.controllers.mcts.widening import allows_expansion
from control_plane.controllers.mcts.pruning import mark_failed_terminal, refresh_exhaustion
from control_plane.controllers.mcts.reward import node_reward
from control_plane.controllers.mcts.selection import select_parent
from control_plane.controllers.mcts.tree import SearchTree


# Measurement-unknown performance causes: complete correctness but no complete
# formal performance.  The controller re-evaluates the same source before any
# new generation; only the final disposition attaches a CORRECT_PERF_PARTIAL.
MEASUREMENT_RETRYABLE_PERFORMANCE_STATUSES = frozenset(
    {
        "sampling_timeout",
        "performance_incomplete",
        "evaluation_budget_exhausted",
    }
)
# Infrastructure causes that did not produce candidate evidence; a bounded
# same-source retry is safe and must not consume a programmer generation.
# ``device_busy`` published by the adapter means no evaluation was started.
# ``evaluation_budget_exhausted`` is the service's skip marker for a wall clock
# too small to start a measurement; it participates in the same bounded retry
# contract (the next iteration receives a freshly computed remaining budget)
# and ends in one infrastructure disposition when the retries are exhausted.
MEASUREMENT_RETRYABLE_INFRA_KINDS = frozenset(
    {
        "initialization_timeout",
        "compile_timeout",
        "correctness_timeout",
        "evaluation_timeout",
        "device_busy",
        "evaluation_budget_exhausted",
    }
)
# A measured extremely-slow candidate is a final engineering result; retrying
# the same source would only repeat a measured slow pass.
FINAL_MEASUREMENT_PERFORMANCE_STATUSES = frozenset({"extremely_slow"})


def _evaluator_accepts_budget(evaluator: Any) -> bool:
    """Whether the evaluator's ``evaluate`` accepts ``budget_seconds=``."""
    evaluate = getattr(evaluator, "evaluate", None)
    if not callable(evaluate):
        return False
    try:
        parameters = inspect.signature(evaluate).parameters
    except (TypeError, ValueError):  # builtins/partials/test doubles
        return False
    return "budget_seconds" in parameters


def _result_failure_kind(result: EvaluationResult) -> str:
    return str((result.details or {}).get("failure_kind") or "")


def _json_safe(value: Any) -> Any:
    """Convert an evaluation payload to JSON-serializable primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


class ProgrammerAgent:
    """Interface the Controller expects from a Programmer implementation."""

    def generate(self, request: CandidateRequest) -> CandidateOutput:
        raise NotImplementedError


class Evaluator:
    """Interface the Controller expects from a runtime evaluator.

    ``budget_seconds`` is optional so evaluator fakes used by linear sessions
    and closed-loop tests keep the historical ``evaluate(submission)`` shape.
    """

    def evaluate(
        self,
        submission: CandidateSubmission,
        *,
        budget_seconds: float | None = None,
    ) -> EvaluationResult:
        raise NotImplementedError


@dataclass
class MctsController(PlanningMixin, CandidateFeedbackMixin, ControllerResumeMixin, V4GovernanceMixin):
    config: MCTSConfig
    programmer: ProgrammerAgent
    evaluator: Evaluator
    event_log: Optional[EventLog] = None
    store: Optional[RunStore] = None
    # Unified planner role: initial architecture plans and optimization plans.
    planner: Optional[Any] = None
    # Controller-side diagnostic collector; collection failures degrade to an
    # explicit missing-profile status for the planner.
    profile_collector: Optional[Any] = None
    memory_agent: Optional[Any] = None
    search_memory: Optional[SearchMemory] = None
    memory_service: Optional[MemoryService] = None
    operator: str = ""
    hardware: str = ""
    task_material_dir: Optional[Path] = None
    # Injectable clocks: ``clock`` measures search elapsed time; ``budget_clock``
    # is wall time so a restart cannot renew the deadline.
    clock: Callable[[], float] = time.monotonic
    budget_clock: Callable[[], float] = time.time
    budget: Optional[RunBudget] = None
    # Called only after the attached node and its source identity are durable.
    node_committed: Optional[Callable[[], None]] = None

    def __post_init__(self) -> None:
        if self.config.reward_mode not in {"bounded", "paper_log"} or self.config.virtual_child_policy not in {"mean", "uct"}:
            raise ValueError("unsupported reward_mode or virtual_child_policy")
        if not (
            self.config.select_beta >= 0.0
            and self.config.select_gamma >= 0.0
            and self.config.select_beta + self.config.select_gamma <= 1.0
        ):
            raise ValueError("select_beta/select_gamma must be >= 0 and sum to <= 1")
        if not 0.0 <= self.config.exploit_best_fraction <= 1.0:
            raise ValueError("exploit_best_fraction must be within [0, 1]")
        if self.config.min_family_candidates < 1:
            raise ValueError("min_family_candidates must be >= 1")
        if not 1 <= self.config.planner_max_families <= 3:
            raise ValueError("planner_max_families must be within 1..3")
        if self.config.max_profile_collections_per_planning < 0:
            raise ValueError("max_profile_collections_per_planning must be >= 0")
        if self.config.max_measurement_retries < 0:
            raise ValueError("max_measurement_retries must be >= 0")
        if self.config.termination_reserve_seconds < 0:
            raise ValueError("termination_reserve_seconds must be >= 0")
        if self.config.run_budget_seconds < 0:
            raise ValueError("run_budget_seconds must be >= 0")
        if self.config.max_search_steps < 1:
            raise ValueError("max_search_steps must be >= 1")
        run_dir = self.store.run_dir if self.store is not None else None
        if self.budget is None:
            if run_dir is not None:
                self.budget = RunBudget.load_or_create(
                    run_dir=run_dir,
                    run_id=run_dir.name,
                    budget_seconds=self.config.run_budget_seconds,
                    clock=self.budget_clock,
                )
            else:
                started = float(self.budget_clock())
                seconds = float(self.config.run_budget_seconds)
                self.budget = RunBudget(
                    run_id="in-memory",
                    budget_seconds=seconds,
                    started_at=started,
                    deadline=started + seconds if seconds > 0 else None,
                    clock=self.budget_clock,
                )
        if self.store is not None:
            existing = self.store.load_events()
            if self.event_log is None:
                self.event_log = EventLog(
                    self.store.events_path,
                    fsync=True,
                    start_sequence=len(existing),
                )
        if self.event_log is None:
            self.event_log = EventLog()
        self.tree = SearchTree()
        if hasattr(self.planner, "invocation_checkpoint"):
            self.planner.invocation_checkpoint = self._record_planning_session
        self._generation_attempts = 0
        self._infra_failures = 0
        self._agent_session_timeouts = 0
        self._timeout_salvaged_candidates = 0
        self._iterations_run = 0
        # Resume cursor: the next work item after the last persisted state.
        self._cursor_iteration = 1
        self._cursor_attempt = 0
        self._cursor_parent_id: Optional[str] = None
        self._suppress_iteration_start = False
        self._replayed_stop_reason: Optional[str] = None
        self._replayed_programmer_state: Optional[Any] = None
        self._replayed_planner_state: Optional[Any] = None
        # The batch shape fixed when this iteration started (coverage = 1,
        # ordinary OPTIMIZE = candidates_per_iteration).  Persisted so a
        # resumed mid-iteration run plans the same number of slots.
        self._current_batch_size = 1
        self._replayed_batch_size: Optional[int] = None
        self._finished_meta: Optional[Dict[str, Any]] = None
        self._compile_logs: Dict[str, str] = {}
        # Planning state.  Initial plans and every optimization batch are
        # restored from the checkpoint and reused instead of re-planned.
        self._initial_plans: List[Plan] = []
        self._initial_plan_error: str = ""
        self._plan_sequence = 0
        self._plans: Dict[str, Plan] = {}
        self._plan_batches: Dict[str, Dict[str, Any]] = {}
        self._sources: Dict[str, bytes] = {}
        # Measurement-unknown evaluation outcome awaiting a bounded same-source
        # retry.  Persisted in the checkpoint and restored through the
        # EVALUATION_PENDING event; it is never a node and never a generation.
        self._pending_evaluation: Optional[Dict[str, Any]] = None
        # Source delivered before the deadline but never started in the formal
        # evaluator.  Kept for the report, never re-evaluated after the deadline.
        self._unstarted_pending: Optional[Dict[str, Any]] = None
        self._generation_budget_exhausted = False
        self._evaluator_accepts_budget = _evaluator_accepts_budget(self.evaluator)
        self._clock_start = self.clock()
        self._termination_policy = TerminationPolicy(
            target_speedup=self.config.target_speedup,
        )
        if self.memory_service is None:
            self.memory_service = MemoryService(
                search_memory=self.search_memory,
                memory_agent=self.memory_agent,
            )
        else:
            self.search_memory = self.memory_service.search_memory
            self.memory_agent = self.memory_service.memory_agent
        if self.memory_agent is not None and self.search_memory is None:
            self.search_memory = SearchMemory()
            self.memory_service.search_memory = self.search_memory

    # public inspection (run session result JSON / tests)

    @property
    def planner_calls(self) -> int:
        return int(getattr(self.planner, "llm_calls", 0) or 0)

    @property
    def initial_plans(self) -> List[Plan]:
        return list(self._initial_plans)

    @property
    def plan_batches(self) -> Dict[str, Dict[str, Any]]:
        return self._plan_batches

    @property
    def plan_registry(self) -> Dict[str, Plan]:
        return self._plans

    def profile_collection_count(self) -> int:
        return int(getattr(self.profile_collector, "collections", 0) or 0)

    # main loop

    def run(self) -> RunResult:
        """Run the search and return the shared run contract (Controller protocol)."""
        return report_to_run_result(self.run_search())


    def run_search(self) -> SearchReport:
        from control_plane.persistence.lifecycle import run_lifecycle
        with run_lifecycle(self.store):
            return self._run_owned()

    def _run_owned(self) -> SearchReport:
        self._restore()
        # Resume rebuilds ``search_memory`` from the checkpoint; keep the
        # service pointing at the rebuilt store so replay entries land there.
        self.memory_service.search_memory = self.search_memory
        if self._finished_meta is not None:
            return SearchReport(**self._finished_meta["report"])

        # A delivered source that never started formal evaluation gets no
        # post-deadline extension.  Preserve it for the report and stop.
        if (
            self._pending_evaluation is not None
            and self.budget.expired()
            and not self.budget.has_started_formal_transaction()
        ):
            self._unstarted_pending = dict(self._pending_evaluation)
            self._pending_evaluation = None

        # Fix ROOT's INITIAL slot limit and reusable initial plans before the
        # loop consults them.
        if self.budget.expired() and self._pending_evaluation is None:
            return self._finalize(STOP_BUDGET, self.clock() - self._clock_start)
        self._ensure_initial_plans()

        config = self.config
        stop_reason = STOP_BUDGET
        iteration = self._cursor_iteration

        while iteration <= config.max_search_steps:
            self._iterations_run = iteration
            self._cursor_iteration = iteration

            if self._pending_evaluation is not None:
                if (
                    self.budget.expired()
                    and not self.budget.has_started_formal_transaction()
                ):
                    self._unstarted_pending = dict(self._pending_evaluation)
                    self._pending_evaluation = None
                    stop_reason = STOP_BUDGET
                    break
                # A measurement-unknown outcome is retried on the same source
                # before any selection or programmer call.  A still-pending
                # retry owns this iteration; a final disposition releases the
                # iteration for a normal expansion.
                disposition = self._continue_pending_evaluation(iteration)
                if disposition == "retry_pending":
                    iteration += 1
                    continue
                if disposition == "aborted":
                    stop_reason = STOP_INFRA_LIMIT
                    break
                self._suppress_iteration_start = False
                self._cursor_parent_id = None

            if self._suppress_iteration_start and self._cursor_parent_id:
                parent = self.tree.get(self._cursor_parent_id)
                self._suppress_iteration_start = False
                batch_size = (
                    self._replayed_batch_size
                    if self._replayed_batch_size is not None
                    else self._current_batch_size
                )
                self._replayed_batch_size = None
                self._current_batch_size = batch_size
            else:
                if not self.budget.can_start_work("generation"):
                    stop_reason = STOP_BUDGET
                    break
                selection = self._select_expansion(iteration)
                if selection is None:
                    stop_reason = STOP_ROOT_EXHAUSTED
                    break
                parent, batch_size = selection
                budget_stop = self._termination_policy.check(
                    self._termination_snapshot(iteration)
                )
                if budget_stop is not None:
                    stop_reason = budget_stop
                    break
                self._cursor_parent_id = parent.node_id
                self._cursor_attempt = 0
                self._current_batch_size = batch_size
                parent.expansion_attempts += 1
                self._emit(
                    event_kinds.ITERATION_START,
                    iteration,
                    node_id=parent.node_id,
                    batch_size=batch_size,
                    mode=generation_mode_for(parent.status),
                    expansion_attempts=parent.expansion_attempts,
                )

            mode = generation_mode_for(parent.status)
            start_attempt = self._cursor_attempt
            timeout_limit_hit = False
            if self._infra_failures >= config.max_infra_failures:
                aborted = True
            elif self._agent_session_timeouts >= config.max_agent_session_timeouts:
                aborted = False
                timeout_limit_hit = True
            else:
                aborted = False
                limit = batch_size
                if mode == OPTIMIZE and start_attempt < batch_size:
                    existing = self._plan_batches.get(parent.node_id)
                    reusable = (
                        existing is not None
                        and existing.get("created_iteration") == self._cursor_iteration
                        and existing.get("parent_source_sha256") == parent.source_sha256
                    )
                    if reusable and len(existing.get("plans") or []) <= start_attempt:
                        # A resumed run after the batch's last assigned slot
                        # must not plan again: the reference run does not.
                        limit = len(existing.get("plans") or [])
                    else:
                        available = max(1, batch_size - start_attempt)
                        batch = self._planning_batch_for(parent, available)
                        limit = min(batch_size, len(batch.get("plans") or []))
                for attempt in range(start_attempt, limit):
                    if config.virtual_child_policy == "uct":
                        # The uct virtual-child policy honors widening and
                        # budgets at each slot, including newly charged
                        # planner calls.
                        if not allows_expansion(parent, config) or self._termination_policy.check(self._termination_snapshot(iteration)) is not None:
                            break
                    self._cursor_attempt = attempt
                    aborted = self._one_candidate(parent, mode, iteration, attempt)
                    if self._agent_session_timeouts >= config.max_agent_session_timeouts:
                        timeout_limit_hit = True
                        break
                    if aborted:
                        break
                    if self._pending_evaluation is not None:
                        # A bounded same-source retry owns the next iteration;
                        # this interrupted batch must not spend another
                        # programmer generation.
                        break
                    if self._generation_budget_exhausted:
                        break
                    if parent.terminal or (parent.is_root and not allows_expansion(parent, config)):
                        break
            self._cursor_attempt = config.candidates_per_iteration

            if self._generation_budget_exhausted:
                stop_reason = STOP_BUDGET
                self._cursor_parent_id = None
                break

            if timeout_limit_hit:
                stop_reason = STOP_AGENT_TIMEOUT_LIMIT
                self._cursor_parent_id = None
                break

            if not aborted:
                if self._pending_evaluation is None:
                    # An outstanding same-source retry has not produced a
                    # search outcome yet; pruning it now would judge the parent
                    # without the candidate that is still being measured.
                    self._refresh_pruning(parent, iteration)
                self._cursor_parent_id = None
                batch_stop = self._termination_policy.check(
                    self._termination_snapshot(iteration)
                )
                if batch_stop is not None:
                    stop_reason = batch_stop
                    break
            else:
                stop_reason = STOP_INFRA_LIMIT
                break

            iteration += 1

        # Only an already-started formal evaluation transaction may continue
        # past the task deadline.  A bounded measurement retry of the same
        # immutable source stays inside that transaction.
        while (
            self._pending_evaluation is not None
            and self.budget.has_started_formal_transaction()
            and not self.budget.stop_reason
        ):
            disposition = self._continue_pending_evaluation(self._iterations_run)
            if disposition == "retry_pending":
                continue
            if disposition == "aborted":
                stop_reason = STOP_INFRA_LIMIT
            break

        if self._pending_evaluation is not None:
            if self.budget.has_started_formal_transaction():
                # A retry is still outstanding and the transaction is open.
                # Apply its single final disposition before reporting.
                pending = self._pending_evaluation
                self._pending_evaluation = None
                if self._finalize_measurement_pending(
                    pending, self._iterations_run, retry_context=True
                ):
                    stop_reason = STOP_INFRA_LIMIT
            else:
                self._unstarted_pending = dict(self._pending_evaluation)
                self._pending_evaluation = None

        self._cursor_iteration = iteration
        return self._finalize(stop_reason, self.clock() - self._clock_start)

    # parent selection: initial slots -> coverage quota -> UCT

    def _batch_size_for(self, parent: SearchNode) -> int:
        # ROOT fills exactly one planned INITIAL slot per iteration; only
        # descendants use the configured batch size.
        if parent.is_root:
            return 1
        return max(1, int(self.config.candidates_per_iteration))

    def _select_expansion(self, iteration: int):
        """Return ``(parent, batch_size)`` or ``None`` when the tree is exhausted.

        Selection priority is fixed:

        1. fill ROOT's planned INITIAL slots, one architecture per iteration,
           before any other expansion;
        2. satisfy the minimum initial-branch exploration quota, one candidate
           per allocation, so no single lineage can monopolise the batch;
        3. then the existing exploit reservation and UCT selection with the
           configured batch size.

        ROOT never re-expands after its planned slots are occupied: the
        INITIAL ``allows_expansion`` branch stops it.
        """
        if allows_expansion(self.tree.root, self.config):
            return self.tree.root, 1
        coverage_parent = self._coverage_parent()
        if coverage_parent is not None:
            return coverage_parent, 1
        parent = self._exploit_reservation(iteration)
        if parent is None:
            parent = select_parent(self.tree, self.config)
        if parent is None:
            return None
        return parent, self._batch_size_for(parent)

    def _coverage_parent(self) -> Optional[SearchNode]:
        """Next minimum-quota candidate's parent, or ``None`` when covered.

        Every ROOT child is one initial architecture branch and owns one
        INITIAL slot.  A branch then gets up to ``min_family_candidates - 1``
        further candidates in round-robin (least-covered branch first, ROOT
        child order on ties).  Branch membership follows the ancestor chain,
        not ``architecture_family``: an OPTIMIZE plan may rename its family,
        but the child still consumes the quota of the branch it grew from.
        Branches without an expandable node are skipped; infrastructure
        failures create no node and therefore never consume quota.
        """
        quota = self.config.min_family_candidates
        if quota <= 1 or not self._initial_plans:
            return None
        branches: Dict[str, List[SearchNode]] = {
            child.node_id: [] for child in self.tree.children_of(self.tree.root)
        }
        if not branches:
            return None
        for node in self.tree.nodes():
            if node.is_root:
                continue
            branch = self.tree.initial_branch_id(node)
            if branch in branches:
                branches[branch].append(node)
        for branch in sorted(branches, key=lambda item: (len(branches[item]), item)):
            if len(branches[branch]) >= quota:
                continue
            parent = self._best_branch_expansion(branches[branch])
            if parent is not None:
                return parent
        return None

    def _best_branch_expansion(
        self, nodes: List[SearchNode]
    ) -> Optional[SearchNode]:
        """Best expandable node within one initial branch.

        Formal complete successes rank by measured speedup; partial candidates
        by official correctness coverage; incorrect candidates by pass fraction
        and reward.  The latest expandable node is only the final fallback.
        """
        expandable = [
            node
            for node in nodes
            if not node.terminal
            and not node.exhausted
            and allows_expansion(node, self.config)
        ]
        if not expandable:
            return None
        successes = [
            node
            for node in expandable
            if node.status == SUCCESS and node.speedup is not None
        ]
        if successes:
            return max(successes, key=lambda node: (node.speedup, node.node_id))
        partials = [
            node for node in expandable if node.status == CORRECT_PERF_PARTIAL
        ]
        if partials:
            return max(
                partials,
                key=lambda node: (
                    node.correctness_passed_cases or 0,
                    -len(node.children_ids),
                    node.node_id,
                ),
            )
        incorrect = [
            node
            for node in expandable
            if node.status == INCORRECT
            and node.correctness_total_cases
            and node.correctness_passed_cases
        ]
        if incorrect:
            return max(
                incorrect,
                key=lambda node: (
                    node.correctness_passed_cases / node.correctness_total_cases,
                    node.reward,
                    -len(node.children_ids),
                    node.node_id,
                ),
            )
        return max(expandable, key=lambda node: node.node_id)

    # candidate handling

    def _one_candidate(
        self,
        parent: SearchNode,
        mode: str,
        iteration: int,
        attempt: int,
    ) -> bool:
        """Generate and evaluate one candidate.  True aborts the run."""
        if self._termination_policy.check(self._termination_snapshot(iteration)) is not None:
            return False
        if not self.budget.can_start_work("planning"):
            return False
        plan = self._plan_for(parent, mode, iteration, attempt)
        # Planning can consume the final seconds. Never start a programmer
        # invocation after the deadline.
        if not self.budget.can_start_work("generation"):
            return False
        family_id = plan.family_id
        plan_dict = plan.to_dict()
        self._generation_attempts += 1

        def facts(node):
            raw_loader = getattr(self.evaluator, "load_raw_result", None)
            raw = raw_loader(node.source_sha256) if callable(raw_loader) and node.source_sha256 else {}
            return {
                "node_id": node.node_id,
                "parent_id": node.parent_id,
                "status": node.status,
                "speedup": node.speedup,
                "source_sha256": node.source_sha256,
                "agent_claim": node.strategy_summary,
                "terminal": bool(getattr(node, "terminal", False)),
                "exhausted": bool(getattr(node, "exhausted", False)),
                "terminal_reason": getattr(node, "terminal_reason", ""),
                "plan_id": getattr(node, "plan_id", ""),
                "architecture_family": getattr(node, "architecture_family", ""),
                "plan_alignment": getattr(node, "plan_alignment", {}) or {},
                "performance_status": getattr(node, "performance_status", ""),
                "observed_cases": list(getattr(node, "observed_cases", []) or []),
                "plan_deviations": list(getattr(node, "plan_deviations", []) or []),
                "raw_result": raw or {},
            }

        tree_nodes = [facts(node) for node in self.tree.nodes() if not node.is_root]
        # Candidate workspaces see only their ancestor chain, never sibling attempts.
        prior_attempts = []
        effective_memory_policy = self._effective_memory_policy(parent, plan)
        memory_recall = {} if effective_memory_policy == "disabled" else self._memory_recall(parent)
        request = CandidateRequest(
            generation_mode=mode,
            parent_node_id=parent.node_id,
            parent_status=parent.status,
            parent_source_ref=parent.source_sha256,
            feedback=self._feedback_for(parent, mode),
            memory_excerpt="" if effective_memory_policy == "disabled" else str(memory_recall.get("text") or ""),
            memory_recall=memory_recall,
            attempt_index=attempt,
            extra={
                "plan": plan_dict,
                "plan_id": plan.plan_id,
                "plan_family": family_id,
                "memory_policy": effective_memory_policy,
                "plan_kind": self._plan_kind_for(parent),
                "parent_deviations": [dict(row) for row in (getattr(parent, "plan_deviations", []) or []) if isinstance(row, Mapping)],
                "parent_performance_status": getattr(parent, "performance_status", ""),
                "parent_observed_cases": [dict(row) for row in (getattr(parent, "observed_cases", []) or []) if isinstance(row, Mapping)],
                "prior_attempts": prior_attempts,
                "history_refs": self._history_refs(parent, tree_nodes),
                "tree_nodes": tree_nodes,
                # Internal session bound only; never rendered into the prompt
                # (the controller owns budget pressure).
                "remaining_wall_seconds": (
                    self.budget.remaining_seconds()
                    if self.budget is not None
                    else None
                ),
            },
        )
        output = self.programmer.generate(request)

        if not output.ok:
            if output.budget_exhausted:
                # The task deadline stopped the session; this is a normal
                # budget stop, never a candidate or infrastructure failure.
                self._generation_budget_exhausted = True
                return False
            if output.infrastructure:
                failure_kind = str(
                    getattr(output, "failure_kind", "")
                    or "programmer_infrastructure"
                )
                return self._handle_infra_error(
                    parent,
                    iteration,
                    attempt,
                    EvaluationResult.infra_error(
                        output.error or "programmer infrastructure failure",
                        failure_kind=failure_kind,
                    ),
                )
            if getattr(output, "timed_out", False) and str(getattr(output, "failure_kind", "")) == "agent_session_timeout":
                return self._handle_agent_session_timeout(parent, iteration, attempt, output)
            # Generation failure is a search outcome (reward -3), not infra.
            node = self.tree.add_node(
                parent_id=parent.node_id,
                status=GENERATION_ERROR,
                generation_mode=mode,
                reward=self.config.reward_failed,
                strategy_summary=output.error,
            )
            self._bind_session(output, node.node_id)
            node.evaluation_message = output.error
            node.architecture_family = family_id
            node.plan_id = plan.plan_id
            # No source exists to repair. Keep the original parent expandable
            # so a later attempt inherits the correct snapshot instead.
            node.terminal = True
            node.terminal_reason = "generation_failed_no_source"
            self._attach_and_backprop(node, iteration, attempt, plan)
            return False

        if self.tree.has_source(output.source_sha256):
            existing = next(n for n in self.tree.nodes() if n.source_sha256 == output.source_sha256)
            if parent.is_root:
                # Keep one explicit outcome for this plan without evaluating
                # identical source or assigning another INITIAL slot.
                message = (
                    f"INITIAL did not implement a distinct architecture: source "
                    f"{output.source_sha256} duplicates {existing.node_id}"
                )
                node = self.tree.add_node(
                    parent_id=parent.node_id,
                    status=GENERATION_ERROR,
                    generation_mode=mode,
                    reward=self.config.reward_failed,
                    strategy_summary=message,
                )
                node.architecture_family = family_id
                node.plan_id = plan.plan_id
                node.evaluation_message = message
                node.terminal = True
                node.terminal_reason = "initial_duplicate_source"
                parent.duplicate_attempts += 1
                self._bind_session(output, node.node_id)
                self._attach_and_backprop(node, iteration, attempt, plan)
                return False
            self._bind_session(output, existing.node_id)
            parent.duplicate_attempts += 1
            self._cursor_attempt = attempt + 1
            self._emit(
                event_kinds.CANDIDATE_DUPLICATE,
                iteration,
                node_id=parent.node_id,
                source_sha256=output.source_sha256,
                duplicate_count=parent.duplicate_attempts,
                generation_attempts=self._generation_attempts,
                next_attempt=attempt + 1,
                programmer_state=self._programmer_state(),
            )
            return False

        if self.store is not None:
            self.store.save_source(output.source)
        self._sources[output.source_sha256] = output.source

        submission = CandidateSubmission(
            source_sha256=output.source_sha256,
            source=output.source,
            generation_mode=mode,
            parent_node_id=parent.node_id,
            strategy_summary=output.strategy_summary,
            parent_source_sha256=parent.source_sha256,
        )
        # Archive and checkpoint the delivered source before starting formal
        # work.  The pending record is the same-source retry state and the
        # crash-resume anchor for budgeted training runs.  Unbounded in-memory
        # test controllers keep the historical synchronous evaluation shape.
        if self.budget.budget_seconds > 0:
            self._pending_evaluation = self._pending_payload(
                output=output, parent=parent, mode=mode, iteration=iteration,
                attempt=attempt, plan=plan, result=EvaluationResult.infra_error(
                    "formal evaluation interrupted before a durable verdict",
                    failure_kind="evaluation_interrupted"), attempt_state="running")
            self._emit(event_kinds.EVALUATION_PENDING, iteration,
                       node_id=parent.node_id, pending=dict(self._pending_evaluation),
                       generation_attempts=self._generation_attempts,
                       programmer_state=self._programmer_state())
        try:
            result = self._evaluate_candidate(submission, attempt=1)
        except BudgetExpired:
            if self._pending_evaluation is not None:
                self._unstarted_pending = dict(self._pending_evaluation)
            self._pending_evaluation = None
            return False
        if self._measurement_retryable(result):
            return self._handle_measurement_pending(
                parent,
                mode,
                iteration,
                attempt,
                output,
                submission,
                plan,
                result,
            )
        self._pending_evaluation = None
        self.budget.finish_formal_transaction(
            result.status,
            result_path=str(self._evaluation_result_path(output.source_sha256)),
        )
        if result.status == INFRASTRUCTURE_ERROR:
            return self._handle_infra_error(parent, iteration, attempt, result)

        self._attach_evaluation(parent, mode, iteration, attempt, output, submission, result, plan)
        return False

    # measurement-unknown outcomes: bounded same-source retries

    def _evaluate_candidate(
        self, submission: CandidateSubmission, *, attempt: int
    ) -> EvaluationResult:
        """Run one formal evaluation attempt with its persisted attempt deadline.

        A resume or crash does not renew the attempt: the remaining attempt time
        caps the evaluator.  Only a genuinely new normal retry gets a new
        attempt deadline.  The training deadline never truncates an evaluation
        transaction that already started.
        """
        timeout = self._evaluation_timeout_seconds()
        self.budget.begin_formal_transaction(
            source_sha256=submission.source_sha256,
            attempt=attempt,
            timeout_seconds=float(timeout or 0.0),
        )
        if self.budget.formal_attempt_expired():
            return EvaluationResult.infra_error(
                "formal evaluation attempt deadline expired",
                failure_kind="evaluation_timeout",
                retryable=True,
                measurement_retryable=True,
            )
        remaining = self.budget.formal_attempt_remaining_seconds()
        self.budget.mark_formal_transaction_started()
        budget = timeout
        if remaining is not None:
            budget = remaining if budget is None else min(float(budget), remaining)
        try:
            if not self._evaluator_accepts_budget:
                return self.evaluator.evaluate(submission)
            if budget is None:
                return self.evaluator.evaluate(submission)
            return self.evaluator.evaluate(submission, budget_seconds=budget)
        except BudgetExpired:
            raise
        except Exception as exc:  # evaluator crash is infrastructure, never a verdict
            return EvaluationResult.infra_error(
                f"evaluator crashed: {exc}", failure_kind="evaluator_exception"
            )

    def _evaluation_timeout_seconds(self) -> Optional[float]:
        limit = float(
            getattr(self.config, "evaluation_timeout_seconds", 0.0) or 0.0
        )
        return limit if limit > 0 else None

    def _evaluation_result_path(self, source_sha256: str) -> Path:
        report_dir = getattr(self.evaluator, "report_dir", None)
        if callable(report_dir):
            return Path(report_dir(source_sha256)) / "adapter_result.json"
        return Path(".")

    def _measurement_retry_limit(self) -> int:
        return max(0, int(getattr(self.config, "max_measurement_retries", 0) or 0))

    @staticmethod
    def _measurement_retryable(result: EvaluationResult) -> bool:
        """Whether this verdict is a measurement-unknown, retryable outcome.

        Final outcomes (measured extremely-slow, SUCCESS, INCORRECT,
        COMPILE_ERROR, non-measurement infrastructure) are never retried on the
        same source.
        """
        details = result.details or {}
        if result.status == CORRECT_PERF_PARTIAL:
            status = str(
                result.performance_status or details.get("performance_status") or ""
            )
            if status in MEASUREMENT_RETRYABLE_PERFORMANCE_STATUSES:
                return True
            # Adapter-mapped retryability is authoritative for causes named by
            # the batch-1/2 vocabulary (preparation timeout, stage timeouts).
            return (
                details.get("measurement_retryable") is True
                and status not in FINAL_MEASUREMENT_PERFORMANCE_STATUSES
            )
        if result.status == INFRASTRUCTURE_ERROR:
            failure_kind = str(details.get("failure_kind") or "")
            if failure_kind not in MEASUREMENT_RETRYABLE_INFRA_KINDS:
                return False
            return details.get("retryable", True) is not False
        return False

    def _pending_payload(
        self,
        *,
        output: CandidateOutput,
        parent: SearchNode,
        mode: str,
        iteration: int,
        attempt: int,
        plan: Optional[Plan],
        result: EvaluationResult,
        attempt_state: str = "completed",
    ) -> Dict[str, Any]:
        pending: Dict[str, Any] = {
            "schema_version": 1,
            "source_sha256": output.source_sha256,
            "parent_id": parent.node_id,
            "iteration": int(iteration),
            "attempt": int(attempt),
            "mode": str(mode),
            "plan_id": str(getattr(plan, "plan_id", "") or ""),
            "plan": plan.to_dict() if plan is not None else None,
            "strategy_summary": str(output.strategy_summary or ""),
            "session_id": str(getattr(output, "session_id", "") or ""),
            "attempts": 1,
            "attempt_state": attempt_state,
            "last_status": result.status,
            "last_failure_kind": str(_result_failure_kind(result)),
            "last_performance_status": str(
                result.performance_status
                or (result.details or {}).get("performance_status")
                or ""
            ),
            "last_result": self._evaluation_payload(result),
        }
        return pending

    @staticmethod
    def _evaluation_payload(result: EvaluationResult) -> Dict[str, Any]:
        """JSON-serializable snapshot of one verdict for checkpoint replay."""
        return {
            "status": result.status,
            "speedup": result.speedup,
            "message": result.message,
            "details": _json_safe(dict(result.details or {})),
            "performance_status": result.performance_status,
            "observed_cases": _json_safe(list(result.observed_cases or ())),
        }

    @staticmethod
    def _evaluation_from_payload(payload: Any) -> EvaluationResult:
        data = payload if isinstance(payload, Mapping) else {}
        status = str(data.get("status") or "")
        if not status:
            raise ValueError("pending evaluation payload has no status")
        details = data.get("details")
        return EvaluationResult(
            status=status,
            speedup=data.get("speedup"),
            message=str(data.get("message") or ""),
            details=details if isinstance(details, Mapping) else {},
            performance_status=str(data.get("performance_status") or ""),
            observed_cases=tuple(data.get("observed_cases") or ()),
        )

    def _pending_with_result(
        self, pending: Mapping[str, Any], result: EvaluationResult
    ) -> Dict[str, Any]:
        updated = dict(pending)
        # ``attempts`` is the current attempt's ordinal.  A new ordinal is
        # reserved before execution; receiving a result only completes it.
        updated["attempt_state"] = "completed"
        updated["last_status"] = result.status
        updated["last_failure_kind"] = str(_result_failure_kind(result))
        updated["last_performance_status"] = str(
            result.performance_status
            or (result.details or {}).get("performance_status")
            or ""
        )
        updated["last_result"] = self._evaluation_payload(result)
        return updated

    def _pending_output(self, pending: Mapping[str, Any]) -> Optional[CandidateOutput]:
        source = self._source_for(str(pending.get("source_sha256") or ""))
        if source is None:
            return None
        return CandidateOutput(
            source=source,
            strategy_summary=str(pending.get("strategy_summary") or ""),
            session_id=str(pending.get("session_id") or ""),
        )

    def _pending_submission(
        self, pending: Mapping[str, Any], parent: SearchNode
    ) -> Optional[CandidateSubmission]:
        output = self._pending_output(pending)
        if output is None:
            return None
        return CandidateSubmission(
            source_sha256=output.source_sha256,
            source=output.source,
            generation_mode=str(pending.get("mode") or ""),
            parent_node_id=str(pending.get("parent_id") or ""),
            strategy_summary=output.strategy_summary,
            parent_source_sha256=parent.source_sha256,
        )

    def _pending_plan(self, pending: Mapping[str, Any]) -> Optional[Plan]:
        plan_id = str(pending.get("plan_id") or "")
        plan = self._plans.get(plan_id) if plan_id else None
        if plan is not None:
            return plan
        payload = pending.get("plan")
        if isinstance(payload, Mapping):
            try:
                return Plan.from_dict(dict(payload))
            except (TypeError, ValueError):
                return None
        return None

    @staticmethod
    def _correctness_complete(result: EvaluationResult) -> bool:
        evidence = (result.details or {}).get("correctness_evidence") or {}
        if not isinstance(evidence, Mapping):
            return False
        passed = evidence.get("passed_cases")
        total = evidence.get("total_cases")
        if isinstance(passed, bool) or isinstance(total, bool):
            return False
        try:
            passed = int(passed)
            total = int(total)
        except (TypeError, ValueError):
            return False
        return total > 0 and passed == total

    def _handle_measurement_pending(
        self,
        parent: SearchNode,
        mode: str,
        iteration: int,
        attempt: int,
        output: CandidateOutput,
        submission: CandidateSubmission,
        plan: Optional[Plan],
        result: EvaluationResult,
    ) -> bool:
        """Record a pending same-source retry or apply the final disposition."""
        pending = self._pending_payload(
            output=output,
            parent=parent,
            mode=mode,
            iteration=iteration,
            attempt=attempt,
            plan=plan,
            result=result,
        )
        return (
            self._schedule_measurement_retry(
                pending,
                iteration,
                output=output,
                submission=submission,
                retry_context=False,
            )
            == "aborted"
        )

    def _schedule_measurement_retry(
        self,
        pending: Mapping[str, Any],
        iteration: int,
        *,
        output: Optional[CandidateOutput] = None,
        submission: Optional[CandidateSubmission] = None,
        retry_context: bool,
    ) -> str:
        """Retry the same source at the next iteration, or finalize once bounded.

        Returns ``"retry_pending"`` when the retry was persisted, ``"resolved"``
        when the single final disposition was applied, ``"aborted"`` when the
        infrastructure budget aborted the run.
        """
        attempts = int(pending.get("attempts") or 1)
        retry = (
            attempts <= self._measurement_retry_limit()
            and self.budget.has_started_formal_transaction()
        )
        if not retry:
            self._pending_evaluation = None
            self.budget.finish_formal_transaction(
                str(pending.get("last_status") or "measurement_exhausted")
            )
            aborted = self._finalize_measurement_pending(
                pending,
                iteration,
                output=output,
                submission=submission,
                retry_context=retry_context,
            )
            return "aborted" if aborted else "resolved"
        self._pending_evaluation = dict(pending)
        self._cursor_parent_id = None
        self._cursor_attempt = int(pending.get("attempt") or 0)
        # The retry owns the next iteration; advance the cursor before the
        # event so the checkpoint written with the event already points there
        # (a crash between the event append and the next loop pass resumes the
        # retry, never the interrupted batch).
        self._cursor_iteration = iteration + 1
        self._emit(
            event_kinds.EVALUATION_PENDING,
            iteration,
            node_id=str(pending.get("parent_id") or ""),
            pending=dict(pending),
            generation_attempts=self._generation_attempts,
            next_attempt=self._cursor_attempt,
            programmer_state=self._programmer_state(),
            planner_state=self._planner_state(),
        )
        return "retry_pending"

    def _continue_pending_evaluation(self, iteration: int) -> str:
        """One bounded re-evaluation of the pending source (start of iteration)."""
        pending = self._pending_evaluation
        if pending is None:
            return "resolved"
        source_sha256 = str(pending.get("source_sha256") or "")
        parent_id = str(pending.get("parent_id") or "")
        if source_sha256 and self.tree.has_source(source_sha256):
            # The attach already happened (crash between the attach event and
            # the checkpoint): never attach the same candidate twice.
            self._pending_evaluation = None
            self.budget.finish_formal_transaction("already_attached")
            return "resolved"
        parent = self.tree.get(parent_id) if parent_id in self.tree else None
        if parent is None:
            self._pending_evaluation = None
            self.budget.finish_formal_transaction("pending_parent_missing")
            self._emit_pending_dropped(
                iteration, parent_id, failure_kind="pending_parent_missing"
            )
            return "resolved"
        output = self._pending_output(pending)
        submission = self._pending_submission(pending, parent)
        if output is None or submission is None:
            # The pending source is no longer in the run archive: drop the
            # retry, record one infrastructure event and continue normally.
            self._pending_evaluation = None
            self.budget.finish_formal_transaction("pending_source_missing")
            self._emit_pending_dropped(
                iteration, parent_id, failure_kind="pending_source_missing"
            )
            return "resolved"
        if not self.budget.has_started_formal_transaction():
            self._pending_evaluation = None
            aborted = self._finalize_measurement_pending(
                pending,
                iteration,
                output=output,
                submission=submission,
                retry_context=True,
            )
            return "aborted" if aborted else "resolved"
        transaction = self.budget.active_formal_transaction or {}
        transaction_attempt = int(transaction.get("attempt") or 1)
        pending_attempt = int(pending.get("attempts") or 1)
        # A verdict already returned means a new normal retry; an interrupted
        # invocation instead resumes the same attempt and its original deadline.
        # The old interrupted-verdict marker identifies pre-fix pending records.
        state = pending.get("attempt_state") or (
            "running" if pending.get("last_failure_kind") == "evaluation_interrupted"
            else "completed"
        )
        if state == "completed":
            pending_attempt += 1
        elif state != "running":
            raise ValueError(f"invalid pending evaluation attempt state: {state!r}")
        # The budget file can be ahead of the last checkpoint after a crash.
        # Rejoining that attempt must never reset its already-started clock.
        pending_attempt = max(pending_attempt, transaction_attempt)
        pending = {**pending, "attempts": pending_attempt, "attempt_state": "running"}
        self._pending_evaluation = dict(pending)
        # Persist the reserved ordinal before begin_formal_transaction changes
        # its attempt clock.  Either side of this write/start boundary resumes
        # the same ordinal, rather than buying another retry or renewing time.
        self._checkpoint_now(self.event_log.next_sequence - 1)
        try:
            result = self._evaluate_candidate(submission, attempt=pending_attempt)
        except Exception as exc:  # evaluator crash is infrastructure
            result = EvaluationResult.infra_error(
                f"evaluator crashed: {type(exc).__name__}: {exc}",
                failure_kind="evaluator_exception",
            )
        pending = self._pending_with_result(pending, result)
        if self._measurement_retryable(result):
            return self._schedule_measurement_retry(
                pending,
                iteration,
                output=output,
                submission=submission,
                retry_context=True,
            )
        self._pending_evaluation = None
        self.budget.finish_formal_transaction(result.status)
        if result.status == INFRASTRUCTURE_ERROR:
            aborted = self._handle_infra_error(
                parent,
                iteration,
                int(pending.get("attempt") or 0),
                result,
                measurement_retry_exhausted=True,
            )
            return "aborted" if aborted else "resolved"
        plan = self._pending_plan(pending)
        if plan is None:
            aborted = self._handle_infra_error(
                parent,
                iteration,
                int(pending.get("attempt") or 0),
                EvaluationResult.infra_error(
                    "pending candidate plan is no longer available",
                    failure_kind="pending_plan_missing",
                    retryable=False,
                ),
                measurement_retry_exhausted=True,
            )
            return "aborted" if aborted else "resolved"
        self._attach_evaluation(
            parent,
            str(pending.get("mode") or ""),
            iteration,
            int(pending.get("attempt") or 0),
            output,
            submission,
            result,
            plan,
            measurement_retry_resolved=True,
        )
        return "resolved"

    def _finalize_measurement_pending(
        self,
        pending: Mapping[str, Any],
        iteration: int,
        *,
        output: Optional[CandidateOutput] = None,
        submission: Optional[CandidateSubmission] = None,
        retry_context: bool = False,
    ) -> bool:
        """Apply exactly one final disposition for an exhausted pending retry.

        Returns True when the infrastructure budget aborted the run.
        """
        self.budget.finish_formal_transaction(
            str(pending.get("last_status") or "measurement_pending_final")
        )
        parent_id = str(pending.get("parent_id") or "")
        parent = self.tree.get(parent_id) if parent_id in self.tree else None
        if parent is None:
            self._emit_pending_dropped(
                iteration, parent_id, failure_kind="pending_parent_missing"
            )
            return False
        source_sha256 = str(pending.get("source_sha256") or "")
        try:
            result = self._evaluation_from_payload(pending.get("last_result"))
        except ValueError:
            result = EvaluationResult.infra_error(
                "persisted pending measurement is unreadable",
                failure_kind="pending_state_invalid",
            )
        if not source_sha256 or self.tree.has_source(source_sha256):
            # Nothing to attach (already attached or no source identity).
            return False
        plan = self._pending_plan(pending)
        if (
            result.status == CORRECT_PERF_PARTIAL
            and self._correctness_complete(result)
            and plan is not None
        ):
            pending_output = output or self._pending_output(pending)
            pending_submission = submission
            if pending_submission is None and pending_output is not None:
                pending_submission = self._pending_submission(pending, parent)
            if pending_output is not None and pending_submission is not None:
                # Attach exactly one CORRECT_PERF_PARTIAL for the exhausted
                # retries; the existing partial reward/feedback path applies.
                self._attach_evaluation(
                    parent,
                    str(pending.get("mode") or ""),
                    iteration,
                    int(pending.get("attempt") or 0),
                    pending_output,
                    pending_submission,
                    result,
                    plan,
                    measurement_retry_resolved=retry_context,
                )
                return False
        failure_kind = str(
            pending.get("last_failure_kind") or "measurement_retries_exhausted"
        )
        return self._handle_infra_error(
            parent,
            iteration,
            int(pending.get("attempt") or 0),
            EvaluationResult.infra_error(
                "measurement retries exhausted: "
                + (str(result.message or "") or failure_kind),
                failure_kind=failure_kind,
                retryable=True,
                measurement_retryable=True,
                measurement_attempts=int(pending.get("attempts") or 1),
                last_performance_status=str(
                    pending.get("last_performance_status") or ""
                ),
            ),
            measurement_retry_exhausted=retry_context,
        )

    def _emit_pending_dropped(
        self, iteration: int, parent_id: str, *, failure_kind: str
    ) -> None:
        """Record one infrastructure event for an unrecoverable pending retry."""
        self._emit(
            event_kinds.INFRASTRUCTURE_ERROR,
            iteration,
            node_id=parent_id,
            message=f"pending measurement dropped: {failure_kind}",
            disposition="void",
            retryable=False,
            failure_kind=failure_kind,
            failure_count=self._infra_failures,
            generation_attempts=self._generation_attempts,
            next_attempt=self._cursor_attempt,
            programmer_state=self._programmer_state(),
            measurement_retry_exhausted=True,
        )

    def complete_pending_evaluation(self, output: CandidateOutput, result: EvaluationResult) -> None:
        """Complete an existing generated attempt after trusted report recovery.

        Maintenance-only: the caller supplies a validated evaluator verdict
        for source already in this run's CAS. No generation budget is spent;
        the existing cursor is completed through the normal attach/event path.
        """
        if self.store is None or self._cursor_parent_id is None:
            raise ValueError("no persisted pending candidate")
        if not output.ok or result.status == INFRASTRUCTURE_ERROR:
            raise ValueError("pending recovery needs source and a completed verdict")
        if self.tree.has_source(output.source_sha256):
            raise ValueError("pending source already attached")
        if self.store.load_source(output.source_sha256) != output.source:
            raise ValueError("pending source does not match run archive")
        parent = self.tree.get(self._cursor_parent_id)
        mode = generation_mode_for(parent.status)
        plan = self._plan_for(
            parent, mode, self._cursor_iteration, self._cursor_attempt, batch_size=1
        )
        submission = CandidateSubmission(
            source_sha256=output.source_sha256,
            source=output.source,
            generation_mode=mode,
            parent_node_id=parent.node_id,
            strategy_summary=output.strategy_summary,
            parent_source_sha256=parent.source_sha256,
        )
        self._attach_evaluation(
            parent,
            mode,
            self._cursor_iteration,
            self._cursor_attempt,
            output,
            submission,
            result,
            plan,
            recovered=True,
        )

    def _attach_evaluation(self, parent, mode, iteration, attempt, output, submission,
                           result, plan, *, recovered=False,
                           measurement_retry_resolved=False):
        incumbent = self.tree.best_success()
        incumbent_speedup = incumbent.speedup if incumbent is not None else None
        reward = node_reward(
            result.status,
            result.speedup,
            self.config,
            incumbent_speedup=incumbent_speedup,
            correctness_evidence=result.details.get("correctness_evidence"),
        )
        node = self.tree.add_node(
            parent_id=parent.node_id,
            status=result.status,
            generation_mode=mode,
            source_sha256=output.source_sha256,
            reward=reward,
            speedup=result.speedup,
            strategy_summary=output.strategy_summary,
        )
        self._bind_session(output, node.node_id)
        evidence = result.details.get("correctness_evidence") or {}
        node.correctness_passed_cases = evidence.get("passed_cases")
        node.correctness_total_cases = evidence.get("total_cases")
        raw_score = result.details.get("overall_score")
        node.overall_score = (
            float(raw_score)
            if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool)
            else None
        )
        raw_compile = result.details.get("compile_success")
        node.compile_success = raw_compile if isinstance(raw_compile, bool) else None
        node.evaluation_message = result.message
        node.architecture_family = plan.family_id
        node.plan_id = plan.plan_id
        node.plan_alignment = self._plan_alignment(parent, output.source, plan)
        node.plan_deviations = self._merged_deviations(parent, output)
        if result.status == SUCCESS:
            node.performance_status = "complete"
        elif result.status == CORRECT_PERF_PARTIAL:
            node.performance_status = result.performance_status or "performance_early_stop"
            node.observed_cases = [
                dict(row) for row in (result.observed_cases or ()) if isinstance(row, Mapping)
            ]
        compile_excerpt = result.details.get(
            "compile_log_excerpt"
        ) or result.details.get("compile_log_tail")
        if compile_excerpt:
            self._compile_logs[node.node_id] = str(compile_excerpt)
        self._apply_depth_limit(node)
        if self.store is not None:
            node.artifact_ref = self.store.source_ref(output.source_sha256)
        salvaged = bool(getattr(output, "salvaged_from_timeout", False))
        if salvaged:
            self._timeout_salvaged_candidates += 1
        self._attach_and_backprop(
            node,
            iteration,
            attempt,
            plan,
            recovered=recovered,
            measurement_retry_resolved=measurement_retry_resolved,
            salvaged_from_timeout=salvaged,
        )

    def _bind_session(self, output, node_id):
        session_id = getattr(output, "session_id", "")
        if self.store is None or not session_id:
            return
        path = self.store.run_dir / "sessions" / f"{session_id}.json"
        record = read_json(path)
        if record is not None:
            record["node_id"] = node_id
            record["node_archive_sha256"] = output.source_sha256 or None
            if getattr(output, "salvaged_from_timeout", False):
                record["salvaged_from_timeout"] = True
            atomic_write_json(path, record)

    # feedback and Search Memory

    def _attach_and_backprop(
        self,
        node: SearchNode,
        iteration: int,
        attempt: int,
        plan: Optional[Plan] = None,
        *,
        recovered: bool = False,
        measurement_retry_resolved: bool = False,
        salvaged_from_timeout: bool = False,
    ) -> None:
        snapshot = node_to_dict(node)
        path = self.tree.backpropagate(node.node_id, node.reward)
        # Recompute exhaustion from the new node itself: a depth-capped or
        # terminal leaf must flip its own flag before the parent is judged.
        refresh_exhaustion(self.tree, node.node_id, self.config)
        self._cursor_attempt = attempt + 1
        plan_payload = plan.to_dict() if plan is not None else None
        # Memory before the event so the checkpoint covers both together.
        self._record_memory(iteration, snapshot, plan_payload)
        self._emit(
            event_kinds.NODE_ATTACHED,
            iteration,
            node_id=node.node_id,
            node=snapshot,
            reward=node.reward,
            path=path,
            plan=plan_payload,
            plan_id=node.plan_id,
            plan_alignment=node.plan_alignment,
            plan_deviations=node.plan_deviations,
            performance_status=node.performance_status,
            observed_cases=list(node.observed_cases),
            recovered=recovered,
            measurement_retry_resolved=measurement_retry_resolved,
            salvaged_from_timeout=salvaged_from_timeout,
            timeout_salvaged_candidates=self._timeout_salvaged_candidates,
            generation_attempts=self._generation_attempts,
            next_attempt=attempt + 1,
            parent_duplicate_count=self.tree.get(node.parent_id).duplicate_attempts,
            programmer_state=self._programmer_state(),
            planner_state=self._planner_state(),
            compile_log_excerpt=self._compile_logs.get(node.node_id, ""),
        )
        if self.node_committed is not None:
            try:
                self.node_committed()
            except Exception as exc:
                # Advisory publication must never invalidate committed formal
                # evidence. The callback owns its durable pending/error record.
                print(f"[memory] committed-node publication pending: {type(exc).__name__}: {exc}", flush=True)

    def _handle_infra_error(
        self,
        parent: SearchNode,
        iteration: int,
        attempt: int,
        result: EvaluationResult,
        *,
        measurement_retry_exhausted: Optional[bool] = None,
    ) -> bool:
        """Infrastructure failure: no node, no reward, retry budget only.

        ``measurement_retry_exhausted`` marks the event as the final
        disposition of a pending same-source retry so replay resumes normal
        selection instead of the interrupted batch.  ``None`` infers the
        marker from the verdict's measurement-retryability.
        """
        self.budget.finish_formal_transaction(result.status)
        self._infra_failures += 1
        details = result.details or {}
        retry_exhausted = (
            bool(details.get("measurement_retryable"))
            if measurement_retry_exhausted is None
            else bool(measurement_retry_exhausted)
        )
        self._cursor_attempt = (
            attempt if parent.is_root and details.get("retryable") is False
            else attempt + 1
        )
        failure_kind = str(details.get("failure_kind") or "infrastructure")
        timeout_payload = (
            self._record_parent_timeout_attempt(parent)
            if failure_kind == "backend_unresponsive_timeout"
            else {}
        )
        self._emit(
            event_kinds.INFRASTRUCTURE_ERROR,
            iteration,
            node_id=parent.node_id,
            message=result.message or "infrastructure failure",
            disposition="void",
            retryable=details.get("retryable", True),
            failure_kind=failure_kind,
            failure_count=self._infra_failures,
            generation_attempts=self._generation_attempts,
            next_attempt=self._cursor_attempt,
            programmer_state=self._programmer_state(),
            measurement_retry_exhausted=retry_exhausted,
            **timeout_payload,
        )
        if details.get("retryable") is False:
            from cannbench_adapter.isolated_runtime import IsolatedRuntimeError

            # The infrastructure event has already checkpointed the cursor.
            # Lifecycle marks interrupted, so a repaired/admitted run can resume.
            raise IsolatedRuntimeError(result.message or "Evaluation environment blocked")
        return self._infra_failures >= self.config.max_infra_failures

    def _refresh_pruning(self, parent: SearchNode, iteration: int) -> None:
        terminal_now = []
        if mark_failed_terminal(
            parent, self.tree.children_of(parent), self.config
        ):
            terminal_now.append(
                {"node_id": parent.node_id, "reason": parent.terminal_reason}
            )
        flipped = refresh_exhaustion(self.tree, parent.node_id, self.config)
        if terminal_now or flipped is not None:
            self._emit(
                event_kinds.PRUNING_UPDATED,
                iteration,
                node_id=parent.node_id,
                terminal=terminal_now,
                flipped=flipped,
                next_attempt=self.config.candidates_per_iteration,
            )

    def _record_planning_session(self, workspace):
        self._emit(
            event_kinds.PLANNING_START,
            self._cursor_iteration,
            node_id=self._cursor_parent_id or "",
            session_id=workspace.name,
            planner_state=self._planner_state(),
            generation_attempts=self._generation_attempts,
            next_attempt=self._cursor_attempt,
            programmer_state=self._programmer_state(),
        )

    def _llm_budget_available(self) -> bool:
        return self.budget.can_start_work("planning")

    def _llm_sessions_used(self):
        return self._generation_attempts + self.planner_calls

    def _termination_snapshot(self, iteration: int) -> TerminationSnapshot:
        best = self.tree.best_success()
        return TerminationSnapshot(
            iteration=iteration,
            elapsed_seconds=self.clock() - self._clock_start,
            generated_candidates=self._generation_attempts,
            best_speedup=best.speedup if best is not None else None,
            llm_sessions_used=self._llm_sessions_used(),
        )

    # persistence

    def _emit(self, kind: str, iteration: int, node_id: str = "", **payload):
        event = self.event_log.append(kind, iteration, node_id, **payload)
        self._checkpoint_now(event.sequence)
        return event

    def _programmer_state(self):
        get_state = getattr(self.programmer, "get_state", None)
        return get_state() if callable(get_state) else None

    def _planner_state(self):
        if self.planner is None:
            return None
        get_state = getattr(self.planner, "get_state", None)
        return get_state() if callable(get_state) else None

    def _finalize(self, stop_reason: str, elapsed_seconds: float) -> SearchReport:
        if self._replayed_stop_reason is not None:
            stop_reason = self._replayed_stop_reason
        best = self.tree.best_success()
        best_score = self.tree.best_score_success()
        best_fallback = self.tree.best_fallback_candidate()
        partials = [node for node in self.tree.nodes() if node.status == CORRECT_PERF_PARTIAL]
        best_partial = max(
            partials,
            key=lambda node: (
                node.correctness_passed_cases or 0,
                len(node.observed_cases or []),
                node.node_id,
            ),
            default=None,
        )
        status_counts: Dict[str, int] = {}
        for node in self.tree.nodes():
            status_counts[node.status] = status_counts.get(node.status, 0) + 1
        formal_drain = 0.0
        if self.budget is not None and self.budget.budget_seconds > 0:
            formal_drain = max(0.0, elapsed_seconds - self.budget.budget_seconds)
        if self.budget is not None and not self.budget.stop_reason:
            self.budget.stop(stop_reason, finished=True)
        unstarted = self._unstarted_pending or {}
        report = SearchReport(
            stop_reason=stop_reason,
            iterations_run=self._iterations_run,
            total_nodes=len(self.tree) - 1,  # exclude ROOT
            status_counts=status_counts,
            generation_attempts=self._generation_attempts,
            duplicate_attempts=sum(
                node.duplicate_attempts for node in self.tree.nodes()
            ),
            infrastructure_failures=self._infra_failures,
            agent_session_timeouts=self._agent_session_timeouts,
            timeout_salvaged_candidates=self._timeout_salvaged_candidates,
            best_node_id=best.node_id if best else "",
            best_speedup=best.speedup if best else None,
            best_source_sha256=best.source_sha256 if best else "",
            elapsed_seconds=elapsed_seconds,
            run_budget_seconds=float(self.budget.budget_seconds if self.budget else 0.0),
            formal_drain_seconds=formal_drain,
            generated_candidates=self._generation_attempts,
            llm_sessions_used=self._llm_sessions_used(),
            planner_calls=self.planner_calls,
            correct_partial_nodes=len(partials),
            best_partial_node_id=best_partial.node_id if best_partial is not None else "",
            best_partial_source_sha256=best_partial.source_sha256 if best_partial is not None else "",
            best_score_node_id=best_score.node_id if best_score is not None else "",
            best_score_source_sha256=best_score.source_sha256 if best_score is not None else "",
            best_overall_score=best_score.overall_score if best_score is not None else None,
            best_fallback_node_id=best_fallback.node_id if best_fallback is not None else "",
            best_fallback_source_sha256=best_fallback.source_sha256 if best_fallback is not None else "",
            best_fallback_passed_cases=best_fallback.correctness_passed_cases if best_fallback is not None else None,
            best_fallback_compile_success=best_fallback.compile_success if best_fallback is not None else None,
            unstarted_candidates=1 if unstarted else 0,
            unstarted_source_sha256=str(unstarted.get("source_sha256") or ""),
        )
        if self._replayed_stop_reason is None:
            kind = (
                event_kinds.SEARCH_ABORTED
                if stop_reason == STOP_INFRA_LIMIT
                else event_kinds.SEARCH_COMPLETE
            )
            self._emit(
                kind,
                self._iterations_run,
                stop_reason=stop_reason,
                total_nodes=report.total_nodes,
            )
        if self.store is not None:
            self._checkpoint_now(self.event_log.next_sequence - 1)
            status = (
                STATUS_ABORTED
                if stop_reason == STOP_INFRA_LIMIT
                else STATUS_COMPLETED
            )
            self.store.finish_run(
                status, stop_reason, dataclasses.asdict(report)
            )
        return report

    # restore / replay


__all__ = [
    "Evaluator",
    "MctsController",
    "ProgrammerAgent",
    "STOP_AGENT_TIMEOUT_LIMIT",
    "STOP_BUDGET",
    "STOP_INFRA_LIMIT",
    "STOP_ROOT_EXHAUSTED",
    "SearchReport",
]
