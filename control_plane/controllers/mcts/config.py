"""MCTS controller configuration.

Parameters follow the MCTS control framework plan: alpha = 0.5,
C_pw = 2 for ROOT and FAILED nodes, C_pw = 3 for SUCCESS nodes,
C_uct = sqrt(2).  Rewards are piecewise: -2 for failures, -1 for
incorrect, and 1 + lambda * tanh(ln(speedup) / tau) for correct
candidates so a correct node always outranks a failing one.

Depth-search knobs: selection exploits a composite value (self quality,
best descendant quality, mean expansion outcome) instead of the pure
mean, correct rewards gain incumbent-relative resolution, a fixed
fraction of iterations is reserved for deepening the best SUCCESS node,
and the depth cap is measured per epoch from the nearest ROOT/SUCCESS
ancestor so a deep incumbent keeps repair headroom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class MCTSConfig:
    # Progressive widening.
    alpha: float = 0.5
    c_pw_root: float = 2.0
    c_pw_failed: float = 2.0
    c_pw_success: float = 3.0
    # A correct-but-perf-incomplete candidate is as promising as a measured
    # success for algorithm replacement, so widen it like one.
    c_pw_partial: float = 3.0

    # UCT exploration constant.
    c_uct: float = math.sqrt(2.0)

    # Rewards: failures -> -2, incorrect -> -1, correct ->
    # 1 + lambda * tanh(ln(speedup) / tau).  With lambda = 1 the correct
    # reward stays in (0, 2], always above both failure rewards.
    reward_failed: float = -2.0
    reward_incorrect: float = -1.0
    reward_incorrect_progress: float = 0.4
    reward_correct_lambda: float = 1.0
    reward_correct_tau: float = 1.0

    # Incumbent-relative resolution for correct candidates: an extra
    # lambda_imp * tanh(ln(speedup / incumbent) / tau) term using the best
    # measured speedup at attach time.  The tanh bound keeps every correct
    # reward above both failure rewards while giving sub-baseline correct
    # candidates enough spread to be told apart by selection.
    reward_incumbent_lambda: float = 0.5

    # CORRECT_PERF_PARTIAL reward: bounded between the worst incorrect reward
    # and the best possible success lower bound.  The margin is subtracted from
    # the correct lower bound at runtime so changing lambda never inverts the
    # ordering; paper_log mode maps partial to reward_incorrect explicitly.
    reward_partial_margin: float = 0.05

    # Composite exploitation value used by selection:
    #     beta * self_reward + gamma * best_subtree_reward
    #         + (1 - beta - gamma) * mean_reward.
    # Self quality keeps an incumbent attractive despite failing children;
    # the best-descendant term keeps the whole ancestor chain of a deep
    # success worth descending into; the residual mean still demotes
    # branches that only ever fail.  Requires beta, gamma >= 0 and
    # beta + gamma <= 1.
    select_beta: float = 0.4
    select_gamma: float = 0.4

    # Exploit reservation: every round(1 / fraction)-th iteration selects
    # the current best SUCCESS node directly (when it is expandable)
    # instead of running UCT, reserving this fraction of the budget for
    # deepening the incumbent.  0 disables the reservation.
    exploit_best_fraction: float = 0.0
    # Until a SUCCESS exists, reserve repair slots for the best official pass fraction.
    repair_best_fraction: float = 0.4

    # Epoch-relative depth cap: the max_depth limit applies to the depth
    # measured from the nearest ROOT/SUCCESS ancestor, so a deep correct
    # incumbent starts a fresh optimisation epoch with full repair
    # headroom instead of a single depth-capped child.  False restores the
    # absolute-depth behaviour.
    epoch_depth_enabled: bool = True

    # Pruning: a FAILED node becomes terminal once it has at least this many
    # repair children and every one of them failed.
    failed_terminal_min_repair_children: int = 3

    # Hard child-count cap per node (Stage 6).  Progressive widening with
    # C_pw >= 1 never saturates on a fully failing landscape, so this cap
    # guarantees subtree exhaustion can complete the search. ROOT instead
    # uses the accepted initial-plan count. 0 disables the descendant cap.
    max_children_per_node: int = 0

    # Depth cap (Stage 6): nodes at this depth become terminal on attach.
    # Together with the child cap this bounds the tree so dead-end
    # exhaustion can reach ROOT.  0 disables it.
    max_depth: int = 0

    # Backend/session failures are void attempts: they use this independent
    # retry budget, never become children, and never contribute a reward.
    # A run aborts once the budget is exhausted rather than poisoning MCTS
    # statistics with synthetic generation-error nodes.
    max_infra_failures: int = 5

    # Measurement-unknown evaluation outcomes (sampling/performance/budget
    # timeouts, device-busy waits) are retried on the *same* generated source
    # before any new programmer call: this bound is the number of retries after
    # the first evaluation attempt.  Once exhausted the controller attaches
    # exactly one CORRECT_PERF_PARTIAL (when correctness is complete) or routes
    # one infrastructure disposition, never a duplicate node/reward.
    max_measurement_retries: int = 2

    # Whole-candidate evaluation deadline (``cannbench.runtime.
    # evaluation_timeout_seconds``) and the evaluator's own process-drain
    # reserve.  A formal evaluation that started before the task deadline uses
    # this normal timeout unchanged; the training clock never truncates it.
    evaluation_timeout_seconds: float = 1800.0
    termination_reserve_seconds: float = 15.0

    # Loop shape. ROOT always generates one candidate per iteration, one
    # INITIAL outcome per family; this batch size only applies below ROOT.
    candidates_per_iteration: int = 2
    # Structural safety bound, not a configurable training budget.  The
    # effective task budget is the wall-clock deadline in RunBudget.
    max_search_steps: int = 1_000_000

    # Initial-architecture exploration quota. Every ROOT child (initial branch)
    # owns one INITIAL slot; each branch then gets up to
    # ``min_family_candidates - 1`` further candidates in round-robin coverage
    # (repair when failed, optimize when correct) before plain UCT resumes.
    # Branch identity follows ancestry, so a planner family rename does not
    # restart or escape the original branch's quota. 1 disables the extra
    # coverage phase.
    min_family_candidates: int = 3
    # Maximum number of competing architectures requested from the initial
    # planning call (1..3).
    planner_max_families: int = 3

    # Early stop when the best candidate reaches this speedup (optional).
    target_speedup: float = 0.0

    # One task-wide wall-clock budget.  0 disables the deadline for tests and
    # explicitly bounded maintenance helpers; training templates set 21600.
    run_budget_seconds: float = 0.0

    # Per-planning profile safety: one collection attempt per optimization
    # batch.  This is a planning-shape contract, not a global budget.
    max_profile_collections_per_planning: int = 1

    # Virtual-child selection (KernelPro-style); off keeps plain PW/UCT.
    virtual_child_enabled: bool = False
    virtual_child_bonus: float = 0.0
    virtual_child_policy: str = 'mean'
    reward_mode: str = 'bounded'

    # Anti-anchoring memory-free root branches (0 = disabled by default).
    memory_free_root_branches: int = 0
    memory_free_branch_scope: str = "root_only"

    # Decoupled candidate session timeout accounting (separate from infra failures).
    max_agent_session_timeouts: int = 6
    max_timeouts_per_parent: int = 2


def budgets_from_config(config: Dict[str, Any]) -> Dict[str, Any]:
    mcts_cfg = config.get("mcts") or {}
    runtime_cfg = (config.get("cannbench") or {}).get("runtime") or {}
    reward_mode = mcts_cfg.get('reward_mode', 'bounded')
    if reward_mode not in {'bounded', 'paper_log'}:
        raise ValueError('mcts.reward_mode must be bounded or paper_log')
    if reward_mode == 'paper_log':
        mcts_cfg = {**{'reward_failed': -3, 'reward_incorrect': -2}, **mcts_cfg}
    for name in ('virtual_child_enabled', 'epoch_depth_enabled'):
        if name in mcts_cfg and type(mcts_cfg[name]) is not bool:
            raise ValueError(f'mcts.{name} must be boolean')
    planner_max_families = int(mcts_cfg.get("planner_max_families", 3))
    mem_free_branches = int(mcts_cfg.get("memory_free_root_branches", 0))
    if type(mcts_cfg.get("memory_free_root_branches", 0)) is bool or mem_free_branches < 0 or (
        planner_max_families > 0 and mem_free_branches >= planner_max_families
    ):
        raise ValueError("mcts.memory_free_root_branches must satisfy 0 <= value < planner_max_families")
    mem_free_scope = str(mcts_cfg.get("memory_free_branch_scope", "root_only"))
    if mem_free_scope not in {"root_only", "branch_lineage"}:
        raise ValueError("mcts.memory_free_branch_scope must be 'root_only' or 'branch_lineage'")
    max_agent_timeouts = int(mcts_cfg.get("max_agent_session_timeouts", 6))
    max_timeouts_per_parent = int(mcts_cfg.get("max_timeouts_per_parent", 2))
    if max_agent_timeouts < 1 or max_timeouts_per_parent < 1:
        raise ValueError("mcts.max_agent_session_timeouts and max_timeouts_per_parent must be >= 1")
    return {
        'virtual_child_policy': mcts_cfg.get('virtual_child_policy', 'mean'),
        'reward_mode': reward_mode,
        "run_budget_seconds": float(config.get("run_budget_seconds", 21600.0)),
        "max_search_steps": 1_000_000,
        "candidates_per_iteration": int(mcts_cfg.get("candidates_per_iteration", 1)),
        "target_speedup": float(mcts_cfg.get("target_speedup", 0.0)),
        "max_children_per_node": int(mcts_cfg.get("max_children_per_node", 6)),
        "max_depth": int(mcts_cfg.get("max_depth", 4)),
        "failed_terminal_min_repair_children": int(
            mcts_cfg.get("failed_terminal_min_repair_children", 3)
        ),
        # Initial-branch coverage: every ROOT child owns one INITIAL slot, then
        # up to min_family_candidates - 1 further candidates on that lineage.
        "min_family_candidates": int(mcts_cfg.get("min_family_candidates", 3)),
        "planner_max_families": planner_max_families,
        "memory_free_root_branches": mem_free_branches,
        "memory_free_branch_scope": mem_free_scope,
        "max_agent_session_timeouts": max_agent_timeouts,
        "max_timeouts_per_parent": max_timeouts_per_parent,
        "virtual_child_enabled": bool(mcts_cfg.get("virtual_child_enabled", False)),
        "virtual_child_bonus": float(mcts_cfg.get("virtual_child_bonus", 0.0)),
        "max_profile_collections_per_planning": int(
            mcts_cfg.get("max_profile_collections_per_planning", 1)
        ),
        "max_infra_failures": int(
            mcts_cfg.get("max_infra_failures", 5)
        ),
        # Same-source measurement retries and the controller-owned evaluation
        # budget.  The runtime keys are the batch-2 budget contract; the MCTS
        # key only bounds how often a measurement-unknown verdict is retried.
        "max_measurement_retries": int(
            mcts_cfg.get("max_measurement_retries", 2)
        ),
        "evaluation_timeout_seconds": float(
            runtime_cfg.get("evaluation_timeout_seconds", 1800.0)
        ),
        "termination_reserve_seconds": float(
            runtime_cfg.get("termination_reserve_seconds", 15.0)
        ),
        # Piecewise reward: failures -> -2, incorrect -> -1, correct ->
        # 1 + lambda * tanh(ln(speedup) / tau).
        "reward_failed": float(mcts_cfg.get("reward_failed", -2.0)),
        "reward_incorrect": float(mcts_cfg.get("reward_incorrect", -1.0)),
        "reward_incorrect_progress": float(mcts_cfg.get("reward_incorrect_progress", 0.4)),
        "repair_best_fraction": float(mcts_cfg.get("repair_best_fraction", 0.4)),
        "reward_correct_lambda": float(
            mcts_cfg.get("reward_correct_lambda", 1.0)
        ),
        "reward_correct_tau": float(mcts_cfg.get("reward_correct_tau", 1.0)),
        # Depth-search knobs: incumbent-relative reward resolution,
        # composite selection value, exploit reservation for the best
        # SUCCESS node, and epoch-relative depth capping.
        "reward_incumbent_lambda": float(
            mcts_cfg.get("reward_incumbent_lambda", 0.5)
        ),
        # Correct-but-perf-incomplete candidates: widen like a success and
        # score between the best incorrect and the worst measured correct.
        "c_pw_partial": float(mcts_cfg.get("c_pw_partial", 3.0)),
        "reward_partial_margin": float(
            mcts_cfg.get("reward_partial_margin", 0.05)
        ),
        "select_beta": float(mcts_cfg.get("select_beta", 0.4)),
        "select_gamma": float(mcts_cfg.get("select_gamma", 0.4)),
        "exploit_best_fraction": float(
            mcts_cfg.get("exploit_best_fraction", 0.4)
        ),
        "epoch_depth_enabled": bool(mcts_cfg.get("epoch_depth_enabled", True)),
    }
