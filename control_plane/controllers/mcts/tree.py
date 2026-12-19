"""Search tree node.

The node stores engineering status plus MCTS bookkeeping (visits, value_sum,
terminal/exhausted flags).  Once a node's snapshot has been evaluated its
source reference is immutable; the controller never mutates it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from control_plane.contracts.candidate import DEBUG, INITIAL, OPTIMIZE
from control_plane.contracts.evidence import (
    COMPILE_ERROR,
    CORRECT_PERF_PARTIAL,
    GENERATION_ERROR,
    INFRASTRUCTURE_ERROR,
    PARTIAL_STATUSES,
    SKIPPED,
    STATIC_INVALID,
    SUCCESS,
    is_failed,
)


ROOT = "ROOT"


def generation_mode_for(status: str) -> str:
    """Route a parent status to the expansion mode.

    ROOT -> initial, FAILED -> debug, SUCCESS -> optimize.
    CORRECT_PERF_PARTIAL is a known-correct candidate whose formal performance
    evidence is incomplete; it enters OPTIMIZE exactly like SUCCESS so the
    planner can replace the algorithm instead of repairing index bugs.
    """
    if status == ROOT:
        return INITIAL
    if status == SUCCESS or status in PARTIAL_STATUSES:
        return OPTIMIZE
    if is_failed(status):
        return DEBUG
    raise ValueError(f"cannot route generation mode for status {status!r}")


@dataclass
class SearchNode:
    node_id: str
    parent_id: Optional[str]
    depth: int
    status: str
    generation_mode: str

    # Provenance references (immutable after evaluation).
    source_sha256: str = ""
    artifact_ref: str = ""
    evaluation_ref: str = ""
    backend_trace_ref: str = ""
    strategy_summary: str = ""
    # Family label of the architecture plan this candidate descends from.
    # It records plan ownership for quota/lineage statistics; it is not
    # evidence that the implementation followed the plan.
    architecture_family: str = ""
    # Controller-assigned plan identity. DEBUG repairs inherit their parent's
    # plan; optimization batches assign one plan per child candidate.
    plan_id: str = ""
    # Advisory source-location omission check between the plan and the actual
    # child source change. Never a correctness or performance verdict.
    plan_alignment: Dict[str, Any] = field(default_factory=dict)
    # Evaluator verdict text; the debug feedback for child repairs.
    evaluation_message: str = ""

    # Official correctness counts; smoke never supplies search quality.
    correctness_passed_cases: Optional[int] = None
    correctness_total_cases: Optional[int] = None

    # MCTS bookkeeping.
    reward: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    # Best single-node reward seen anywhere in this node's subtree
    # (self included).  Maintained by backpropagation; recomputed after a
    # checkpoint rebuild so older payloads without the field stay valid.
    best_subtree_reward: float = 0.0

    # Pruning state.
    terminal: bool = False
    terminal_reason: str = ""
    exhausted: bool = False

    # Expansion bookkeeping.
    expansion_attempts: int = 0
    duplicate_attempts: int = 0
    timeout_attempts: int = 0
    skipped_initial_slots: int = 0
    # ROOT's fixed number of INITIAL slots, derived from the initial
    # architecture plans. None leaves standalone search-policy trees
    # unconstrained.
    initial_plan_count: Optional[int] = None

    # Measured performance for SUCCESS nodes (geometric-mean speedup).
    speedup: Optional[float] = None
    # Official benchmark overall score and compilation verdict forwarded from
    # the evaluator (None when absent in older checkpoints or mock runs).
    overall_score: Optional[float] = None
    compile_success: Optional[bool] = None
    # Partial-performance evidence for CORRECT_PERF_PARTIAL nodes.  The
    # aggregate speedup stays None; observed_cases carries the official
    # per-case rows that triggered the early stop, and performance_status
    # explains why the formal performance pass is incomplete.
    performance_status: str = ""
    observed_cases: List[Dict[str, Any]] = field(default_factory=list)
    # Declared deviations inherited from ancestors plus this candidate's own.
    plan_deviations: List[Dict[str, Any]] = field(default_factory=list)

    children_ids: List[str] = field(default_factory=list)

    @property
    def is_root(self) -> bool:
        return self.status == ROOT

    @property
    def is_success(self) -> bool:
        return self.status == SUCCESS

    @property
    def is_failed(self) -> bool:
        return is_failed(self.status)

    @property
    def is_partial(self) -> bool:
        return self.status in PARTIAL_STATUSES

    @property
    def mean_reward(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits


class SearchTree:
    def __init__(self) -> None:
        self.root = SearchNode(
            node_id="node-000000",
            parent_id=None,
            depth=0,
            status=ROOT,
            generation_mode="",
        )
        self._nodes: Dict[str, SearchNode] = {self.root.node_id: self.root}
        self._source_index: Dict[str, str] = {}
        self._counter = 0

    def get(self, node_id: str) -> SearchNode:
        return self._nodes[node_id]

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def nodes(self) -> Iterator[SearchNode]:
        return iter(self._nodes.values())

    def children_of(self, node: SearchNode) -> List[SearchNode]:
        return [self._nodes[child_id] for child_id in node.children_ids]

    def initial_branch_id(self, node: SearchNode | str) -> Optional[str]:
        """Return the ROOT child this node descends from, or None for ROOT.

        Branch identity is lineage, not the mutable ``architecture_family``
        label: a planner may rename the family of an optimization child, but
        the child still belongs to the initial architecture it grew from.
        """
        current = self._nodes[node] if isinstance(node, str) else node
        if current.is_root:
            return None
        while current.parent_id is not None:
            parent = self._nodes[current.parent_id]
            if parent.parent_id is None:
                return current.node_id
            current = parent
        return None

    def has_source(self, source_sha256: str) -> bool:
        return source_sha256 in self._source_index

    def node_for_source(self, source_sha256: str) -> Optional[SearchNode]:
        node_id = self._source_index.get(source_sha256)
        if node_id is None:
            return None
        return self._nodes[node_id]

    def add_node(
        self,
        *,
        parent_id: str,
        status: str,
        generation_mode: str,
        source_sha256: str = "",
        reward: float = 0.0,
        speedup: Optional[float] = None,
        strategy_summary: str = "",
    ) -> SearchNode:
        parent = self._nodes[parent_id]
        if source_sha256 and source_sha256 in self._source_index:
            raise ValueError(
                f"duplicate source {source_sha256} already attached as "
                f"{self._source_index[source_sha256]}"
            )
        self._counter += 1
        node = SearchNode(
            node_id=f"node-{self._counter:06d}",
            parent_id=parent_id,
            depth=parent.depth + 1,
            status=status,
            generation_mode=generation_mode,
            source_sha256=source_sha256,
            reward=reward,
            speedup=speedup,
            strategy_summary=strategy_summary,
        )
        self._nodes[node.node_id] = node
        parent.children_ids.append(node.node_id)
        if source_sha256:
            self._source_index[source_sha256] = node.node_id
        return node

    def restore_node(self, node: SearchNode) -> None:
        """Re-attach a node rebuilt from a checkpoint/event payload.

        Unlike ``add_node`` this trusts the caller's state (visits included)
        and links the node into its parent and the source index.
        """
        if node.node_id in self._nodes:
            raise ValueError(f"node {node.node_id} already restored")
        self._nodes[node.node_id] = node
        if node.parent_id is not None:
            parent = self._nodes[node.parent_id]
            if node.node_id not in parent.children_ids:
                parent.children_ids.append(node.node_id)
        if node.source_sha256:
            self._source_index[node.source_sha256] = node.node_id
        suffix = int(node.node_id.split("-", 1)[1])
        self._counter = max(self._counter, suffix)

    def backpropagate(self, node_id: str, reward: float) -> List[str]:
        """Increment visits and value_sum from the node up to ROOT.

        Every ancestor also learns the best single-node reward seen in its
        subtree, so selection can credit a branch for its best discovery
        instead of only its mean outcome.  Returns the visited path
        (child-first).  Idempotence across crash replay is enforced by the
        event log / checkpoint layer, not here.
        """
        path: List[str] = []
        current: Optional[SearchNode] = self._nodes[node_id]
        while current is not None:
            current.visits += 1
            current.value_sum += reward
            if reward > current.best_subtree_reward:
                current.best_subtree_reward = reward
            path.append(current.node_id)
            if current.parent_id is None:
                break
            current = self._nodes[current.parent_id]
        return path

    def recompute_best_subtree(self) -> None:
        """Rebuild ``best_subtree_reward`` bottom-up from stored rewards.

        Used after a checkpoint rebuild: older payloads lack the field and
        recomputation keeps resume identical to an uninterrupted run.  The
        zero floor mirrors the live semantics: backpropagation never lowers
        the initial 0.0, so the term only ever credits positive
        discoveries.
        """
        for node in sorted(
            self._nodes.values(), key=lambda n: n.depth, reverse=True
        ):
            best = max(0.0, node.reward)
            for child_id in node.children_ids:
                child = self._nodes[child_id]
                if child.best_subtree_reward > best:
                    best = child.best_subtree_reward
            node.best_subtree_reward = best

    def best_success(self) -> Optional[SearchNode]:
        """Best node by measured speedup (never by mean reward)."""
        best: Optional[SearchNode] = None
        for node in self._nodes.values():
            if node.status != SUCCESS or node.speedup is None:
                continue
            if (
                best is None
                or node.speedup > best.speedup
                or (
                    node.speedup == best.speedup
                    and node.node_id < best.node_id
                )
            ):
                best = node
        return best

    def best_score_success(self) -> Optional[SearchNode]:
        """Best SUCCESS node by overall_score, falling back to best_success()."""
        success_nodes = [
            node for node in self._nodes.values() if node.status == SUCCESS
        ]
        if not success_nodes:
            return None
        if all(node.overall_score is None for node in success_nodes):
            return self.best_success()
        return max(
            success_nodes,
            key=lambda node: (
                node.overall_score if node.overall_score is not None else -1.0,
                node.speedup or 0.0,
                node.node_id,
            ),
        )

    def best_fallback_candidate(self) -> Optional[SearchNode]:
        """Best non-SUCCESS compiled or partial-correct node for fallback inspection."""
        excluded = {
            ROOT,
            SUCCESS,
            STATIC_INVALID,
            COMPILE_ERROR,
            GENERATION_ERROR,
            SKIPPED,
            INFRASTRUCTURE_ERROR,
        }
        candidates = [
            node
            for node in self._nodes.values()
            if node.status not in excluded
            and (
                node.compile_success is True
                or node.status == CORRECT_PERF_PARTIAL
            )
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda node: (
                1 if node.status == CORRECT_PERF_PARTIAL else 0,
                node.correctness_passed_cases or 0,
                node.overall_score if node.overall_score is not None else -1.0,
                node.node_id,
            ),
        )
