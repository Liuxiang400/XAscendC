"""Terminal / exhaustion propagation.

A FAILED node becomes terminal once it has at least
``failed_terminal_min_repair_children`` repair (debug) children and every one
of them failed.  Because one expansion may produce two candidates, a terminal
node can end up with slightly more children than the threshold.

``exhausted`` means the whole subtree cannot yield a new expansion right
now:

    exhausted = (terminal OR progressive widening no longer allows a child)
                AND every child is exhausted

Visits only arrive via descendants, so ``refresh_exhaustion`` rechecks the
full path to ROOT after every attach; a subtree whose terminal flag is set
stays exhausted forever, while a widening-closed subtree re-opens the moment
its visit count crosses the next threshold.  ROOT exhaustion is the global
completion condition; ROOT itself is never terminal. In controller runs its
fixed initial-plan slots replace progressive widening at ROOT; exhausting those
slots still allows selection to descend into live repair/optimization branches.
"""

from __future__ import annotations

from typing import Optional

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.contracts.candidate import DEBUG
from control_plane.contracts.evidence import is_failed
from control_plane.controllers.mcts.tree import SearchNode
from control_plane.controllers.mcts.widening import allows_expansion


def mark_failed_terminal(
    node: SearchNode,
    children: list,
    config: MCTSConfig,
) -> bool:
    """Mark a FAILED node terminal when repair is hopeless.

    ``children`` are the node's resolved child objects.  Returns True when
    the flag changed.
    """
    if node.terminal or not is_failed(node.status):
        return False
    repair = [c for c in children if c.generation_mode == DEBUG]
    if len(repair) < config.failed_terminal_min_repair_children:
        return False
    if all(is_failed(c.status) for c in repair):
        node.terminal = True
        node.terminal_reason = "repair_children_all_failed"
        return True
    return False


def _node_exhausted(
    node: SearchNode,
    children: list,
    config: MCTSConfig,
) -> bool:
    if node.children_ids and not all(c.exhausted for c in children):
        return False
    if node.terminal:
        return True
    return not allows_expansion(node, config)


def refresh_exhaustion(
    tree,
    node_id: str,
    config: MCTSConfig,
) -> Optional[str]:
    """Recompute exhaustion from ``node_id`` up to ROOT.

    Returns the id of the highest node whose exhaustion flag flipped, or
    None.  ``tree`` must provide ``get(node_id)`` and ``children_of(node)``.
    """
    flipped: Optional[str] = None
    current: Optional[SearchNode] = tree.get(node_id)
    while current is not None:
        children = tree.children_of(current)
        new_state = _node_exhausted(current, children, config)
        if new_state != current.exhausted:
            current.exhausted = new_state
            flipped = current.node_id
        if current.parent_id is None:
            break
        current = tree.get(current.parent_id)
    return flipped
