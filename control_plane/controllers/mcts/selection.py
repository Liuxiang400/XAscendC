"""Tree selection.

Selection returns the *parent* for the next batch of candidates, not the
final execution node.  Descent starts at ROOT: if the current node may still
be widened it is returned; otherwise the best non-exhausted child (by UCT)
is descended into.  Terminal nodes are never returned as parents, but their
subtrees may still be descended into (a terminal FAILED node can contain
deeper, still-live repair branches).  Returning None means ROOT's whole
subtree is exhausted.

Virtual child (Stage 6): when enabled, descent compares a hypothetical
virtual child against the best eligible child at every internal node; if the
virtual child wins, selection expands here instead of descending.  ROOT
expansion is fixed to the planned initial-plan slots: the virtual-child
policies never open additional ROOT children.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.tree import SearchNode
from control_plane.controllers.mcts.widening import allows_expansion
from control_plane.controllers.mcts.tree import SearchTree


def _expandable(node: SearchNode, config: MCTSConfig) -> bool:
    return (
        not node.terminal
        and not node.exhausted
        and allows_expansion(node, config)
    )


def select_parent(
    tree: SearchTree, config: MCTSConfig
) -> Optional[SearchNode]:
    policy: Optional[VirtualChildPolicy] = None
    if config.virtual_child_enabled:
        policy = VirtualChildPolicy(
            exploration_bonus=config.virtual_child_bonus,
            policy=config.virtual_child_policy, c_uct=config.c_uct,
        )
    node = tree.root
    while True:
        expandable = _expandable(node, config)
        if expandable and (policy is None or policy.policy == 'mean'):
            return node
        eligible = [
            child
            for child in tree.children_of(node)
            if not child.exhausted
        ]
        if not eligible:
            if expandable:
                return node
            # Selection is the first observer to see this subtree can
            # never expand again; refresh the flags up to ROOT so the
            # controller observes global completion.
            from .pruning import refresh_exhaustion

            refresh_exhaustion(tree, node.node_id, config)
            if node.parent_id is None:
                return None
            node = tree.get(node.parent_id)
            continue
        scored = [
            (child, uct_score(child, node.visits, config.c_uct, config))
            for child in eligible
        ]
        best_child, best_score = max(scored, key=lambda pair: pair[1])
        if expandable and policy is not None and policy.policy == 'uct' and policy.prefers_expansion(node, best_score):
            return node
        if (
            policy is not None
            and policy.policy == 'mean'
            and not (node.is_root and node.initial_plan_count is not None)
            and not node.terminal
            and not node.exhausted
            and policy.prefers_expansion(node, best_score)
        ):
            return node
        node = best_child


def uct_score(
    node: SearchNode,
    parent_visits: int,
    c_uct: float,
    config: Optional[MCTSConfig] = None,
) -> float:
    """Composite UCT score.  Unvisited children win immediately (inf)."""
    if node.visits == 0:
        return float("inf")
    exploration = c_uct * math.sqrt(
        math.log(max(parent_visits, 1)) / node.visits
    )
    if config is None:
        return node.value_sum / node.visits + exploration
    beta = config.select_beta
    gamma = config.select_gamma
    mean_weight = 1.0 - beta - gamma
    exploitation = (
        beta * node.reward
        + gamma * node.best_subtree_reward
        + mean_weight * (node.value_sum / node.visits)
    )
    return exploitation + exploration


@dataclass(frozen=True)
class VirtualChildPolicy:
    """Deterministic virtual-child UCT surrogate."""

    # Additive exploration credit for the hypothetical child.
    exploration_bonus: float = 0.0
    policy: str = 'mean'
    c_uct: float = 2 ** .5

    def virtual_score(self, parent: SearchNode) -> float:
        if self.policy == 'uct':
            # An explicit fair-share convention; the manuscript does not
            # specify a closed form. Keep this recorded and independently
            # ablatable rather than claiming author-identical arithmetic.
            visits = max(parent.visits, 1)
            virtual_visits = max(1, visits / (len(parent.children_ids) + 1))
            return parent.mean_reward + self.c_uct * math.sqrt(math.log(visits) / virtual_visits) + self.exploration_bonus
        return parent.mean_reward + self.exploration_bonus

    def prefers_expansion(
        self, parent: SearchNode, best_child_score: float
    ) -> bool:
        """True when the virtual child beats the best existing child.

        ``best_child_score`` is the UCT score of the best eligible child;
        an unvisited eligible child (score = inf) always wins, so the
        policy never starves a real candidate of its first evaluation.
        """
        return self.virtual_score(parent) > best_child_score
