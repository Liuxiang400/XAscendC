"""Reward mapping.

Piecewise reward that keeps every correct candidate above any failing
one, even far below baseline:

    compile / runtime / generation failure -> -2
    incorrect                              -> -1 + bounded official pass-fraction signal
    correct but perf incomplete            -> correct_floor - reward_partial_margin
    correct                                -> 1 + lambda * tanh(ln(s) / tau)
                                            [+ lambda_imp *
                                               tanh(ln(s / s_inc) / tau)]

``s`` is the measured speedup.  The tanh term is bounded in (-1, 1), so
a correct node always scores at least ``1 - lambda`` -- with the default
lambda = 1 that stays strictly above the incorrect and failure rewards,
which prevents UCT from preferring broken branches over slow-but-correct
ones in sub-baseline regimes.

The optional incumbent term uses the best measured speedup at attach
time (``s_inc``); it adds resolution among correct candidates (improving
on the incumbent scores up, regressing scores down) while the tanh bound
keeps the hard gate intact: even the worst correct candidate still
outranks incorrect and failure rewards.  The incumbent is frozen into
the node at attach time, so a recorded reward never drifts later.
"""

from __future__ import annotations

import math
from typing import Optional

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.contracts.evidence import (
    CORRECT_PERF_PARTIAL,
    FAILED_STATUSES,
    INCORRECT,
    SUCCESS,
)


def _correct_floor(config: MCTSConfig) -> float:
    """Lower bound approached by every measured-correct reward.

    The incumbent term is included even when the current attach has no
    incumbent: a CORRECT_PERF_PARTIAL node may later be compared with a
    measured-success node that was attached against an incumbent.
    """
    return 1.0 - abs(config.reward_correct_lambda) - abs(config.reward_incumbent_lambda)


def node_reward(
    status: str,
    speedup: float | None,
    config: MCTSConfig,
    incumbent_speedup: Optional[float] = None,
    correctness_evidence: Optional[dict] = None,
) -> float:
    if status == SUCCESS:
        if speedup is None or speedup <= 0:
            raise ValueError("SUCCESS node requires a positive speedup")
        if config.reward_mode == 'paper_log':
            return math.log(speedup)
        reward = 1.0 + config.reward_correct_lambda * math.tanh(
            math.log(speedup) / config.reward_correct_tau
        )
        if incumbent_speedup is not None and incumbent_speedup > 0:
            reward += config.reward_incumbent_lambda * math.tanh(
                math.log(speedup / incumbent_speedup)
                / config.reward_correct_tau
            )
        return reward
    if status == CORRECT_PERF_PARTIAL:
        # A known-correct candidate without a complete formal performance
        # measurement is more promising than any failing candidate (including
        # the best partial-correctness repair) but less valuable than any
        # measured-correct candidate.  Both bounds are derived from the same
        # reward constants used below, so changing lambda/incumbent settings
        # cannot silently invert the ordering.
        if config.reward_mode == 'paper_log':
            # paper_log has no bounded lower bound for SUCCESS; partial has no
            # measured speedup, so it deliberately ranks with incorrect.
            return config.reward_incorrect
        incorrect_ceiling = (
            config.reward_incorrect
            + min(
                max(0.0, config.reward_incorrect_progress),
                max(0.0, _correct_floor(config) - config.reward_incorrect - 1e-6),
            )
        )
        partial = _correct_floor(config) - abs(config.reward_partial_margin)
        if not incorrect_ceiling < partial < _correct_floor(config):
            raise ValueError(
                "reward_partial_margin leaves CORRECT_PERF_PARTIAL outside "
                f"({incorrect_ceiling}, {_correct_floor(config)}): {partial}"
            )
        return partial
    if status == INCORRECT:
        if config.reward_mode == 'paper_log':
            return config.reward_incorrect
        evidence = correctness_evidence or {}
        total, passed = evidence.get("total_cases", 0), evidence.get("passed_cases", 0)
        fraction = min(1.0, max(0.0, passed / total)) if total else 0.0
        # All failing rewards stay below the lower bound for any correct reward.
        ceiling = _correct_floor(config)
        gain = min(max(0.0, config.reward_incorrect_progress),
                   max(0.0, ceiling - config.reward_incorrect - 1e-6))
        return config.reward_incorrect + gain * fraction
    if status in FAILED_STATUSES:
        return config.reward_failed
    raise ValueError(f"no reward defined for status {status!r}")
