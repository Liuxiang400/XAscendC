"""Progressive widening.

A node may receive a new child only while

    floor(C_pw * visits ** alpha) > current child count

ROOT instead has one fixed INITIAL slot per planned initial architecture:
it fills those slots first and never widens beyond them.  ROOT slots are not
gated by the generic progressive-widening formula or by
``max_children_per_node``.  Trees without an ``initial_plan_count`` (the
standalone search core) keep the generic behaviour.

C_pw is 2 for ROOT and FAILED nodes, 3 for SUCCESS and CORRECT_PERF_PARTIAL
nodes (alpha = 0.5).
A fresh node with zero visits is treated as having one effective visit so
that the very first expansion of ROOT / any new node stays possible.

The hard ``max_children_per_node`` cap bounds widening of descendant nodes
(Stage 6): with C_pw >= 1 the formula alone never saturates on a fully
failing landscape, so the cap is what makes subtree exhaustion a reachable
global completion condition.  0 disables the cap.
"""

from __future__ import annotations

import math

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.contracts.evidence import PARTIAL_STATUSES, SUCCESS, is_failed
from control_plane.controllers.mcts.tree import ROOT, SearchNode


def widening_coefficient(node: SearchNode, config: MCTSConfig) -> float:
    if node.status == ROOT:
        return config.c_pw_root
    if node.status == SUCCESS:
        return config.c_pw_success
    if node.status in PARTIAL_STATUSES:
        return config.c_pw_partial
    if is_failed(node.status):
        return config.c_pw_failed
    raise ValueError(f"unknown node status {node.status!r}")


def allowed_children(node: SearchNode, config: MCTSConfig) -> int:
    visits = max(node.visits, 1)
    return math.floor(widening_coefficient(node, config) * visits ** config.alpha)


def allows_expansion(node: SearchNode, config: MCTSConfig) -> bool:
    if node.is_root and node.initial_plan_count is not None:
        # Exactly one INITIAL outcome per planned architecture. ROOT's initial
        # slots fill first and are not gated by the generic formula or the
        # descendant child cap; visits, duplicate counters and generic caps
        # cannot open extra ROOT slots after them.
        return (len(node.children_ids) + int(getattr(node, "skipped_initial_slots", 0))) < node.initial_plan_count
    if config.max_children_per_node > 0 and (
        len(node.children_ids) >= config.max_children_per_node
    ):
        return False
    # Duplicate candidates never become nodes, but each one consumed a
    # programmer call on this parent; counting them as spent slots stops
    # the same parent from being re-selected into an endless duplicate
    # loop while its widening budget leaks away.
    consumed = len(node.children_ids) + node.duplicate_attempts
    return allowed_children(node, config) > consumed
