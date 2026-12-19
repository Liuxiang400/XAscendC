"""Stage 6 tests: virtual child, standalone ROOT widening, exhaustion
propagation and the complete termination policy.

The MCTS controller always pins ROOT to the planner's initial-plan slots, so
production ROOT never widens beyond them.  A bare ``SearchTree`` without an
``initial_plan_count`` keeps the generic progressive-widening behaviour; those
standalone-policy checks live here.

Acceptance gate from the plan: Fake golden tests pin selection/termination
behaviour; crash resume stays bit-exact with the new selection policy.

Run from the repository root:

    python3 -m unittest tests.unit.control_plane.test_mcts_selection_recovery -v
"""

from __future__ import annotations

import unittest

from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.controller import (
    STOP_ROOT_EXHAUSTED,
    MctsController,
)
from control_plane.controllers.mcts.termination import (
    STOP_TARGET_REACHED,
    TerminationPolicy,
    TerminationSnapshot,
)
from control_plane.contracts.candidate import INITIAL
from control_plane.contracts.evidence import (
    COMPILE_ERROR,
    SUCCESS,
    EvaluationResult,
    is_failed,
)
from control_plane.controllers.mcts.pruning import refresh_exhaustion
from control_plane.controllers.mcts.selection import select_parent
from control_plane.controllers.mcts.tree import SearchTree
from control_plane.controllers.mcts.selection import VirtualChildPolicy
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer



SEED = 23


def vc_config(**overrides) -> MCTSConfig:
    base = dict(
        virtual_child_enabled=True,
        virtual_child_bonus=0.5,
        min_family_candidates=1,
    )
    base.update(overrides)
    return MCTSConfig(**base)


class FakeClock:
    """Deterministic monotonic clock: advances one step on every call."""

    def __init__(self, step: float = 1.0) -> None:
        self.step = step
        self.now = 0.0
        self.calls = 0

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        self.calls += 1
        return value


class AlwaysFailEvaluator:
    """Every candidate fails to compile; exercises dead-end pruning."""

    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, submission):
        self.calls += 1
        return EvaluationResult(status=COMPILE_ERROR, message="always fails")


class VirtualChildPolicyTests(unittest.TestCase):
    def _parent_with_mean(self, tree, visits, value_sum):
        parent = tree.add_node(
            parent_id=tree.root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="p",
        )
        parent.visits = visits
        parent.value_sum = value_sum
        return parent

    def test_virtual_child_policy_score_and_expansion_rule(self) -> None:
        with self.subTest("virtual_score_inherits_parent_mean_plus_bonus"):
            tree = SearchTree()
            parent = self._parent_with_mean(tree, visits=4, value_sum=-8.0)
            policy = VirtualChildPolicy(exploration_bonus=0.5)
            self.assertAlmostEqual(policy.virtual_score(parent), -1.5)

        with self.subTest("prefers_expansion_only_when_strictly_better"):
            tree = SearchTree()
            parent = self._parent_with_mean(tree, visits=2, value_sum=-2.0)
            policy = VirtualChildPolicy(exploration_bonus=0.0)
            # virtual == best child -> descend (tie goes to the real child).
            self.assertFalse(policy.prefers_expansion(parent, -1.0))
            self.assertTrue(policy.prefers_expansion(parent, -1.5))
            # An unvisited real child (score = inf) is never starved.
            self.assertFalse(policy.prefers_expansion(parent, float("inf")))


class VirtualChildSelectionGoldenTests(unittest.TestCase):
    def _blocked_root_with_one_live_child(self, tree):
        """ROOT widening blocked; one FAILED child, one SUCCESS child."""
        root = tree.root
        failed = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="f",
        )
        success = tree.add_node(
            parent_id=root.node_id,
            status=SUCCESS,
            generation_mode=INITIAL,
            source_sha256="s",
            speedup=1.3,
        )
        tree.backpropagate(failed.node_id, -3.0)
        tree.backpropagate(success.node_id, 0.2)
        root.visits = 2  # floor(2 * sqrt(2)) = 2 -> widening blocked
        return root, failed, success

    def test_virtual_child_expands_at_root_instead_of_descending(
        self,
    ) -> None:
        with self.subTest("without_virtual_child_selection_descends"):
            tree = SearchTree()
            self._blocked_root_with_one_live_child(tree)
            parent = select_parent(tree, MCTSConfig())
            # The SUCCESS child has the higher UCT score; plain PW/UCT descends.
            self.assertEqual(parent.status, SUCCESS)

        with self.subTest("virtual_child_expansion_at_root"):
            tree = SearchTree()
            root, failed, success = self._blocked_root_with_one_live_child(tree)
            best_child_score = max(
                uct for uct in (_uct(tree, failed, root), _uct(tree, success, root))
            )
            policy = VirtualChildPolicy(exploration_bonus=10.0)
            self.assertTrue(policy.prefers_expansion(root, best_child_score))
            config = vc_config(virtual_child_bonus=10.0)
            parent = select_parent(tree, config)
            self.assertIs(parent, root)

    def test_unvisited_child_beats_the_virtual_child(self) -> None:
        tree = SearchTree()
        root = tree.root
        visited = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="v",
        )
        fresh = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="u",
        )
        tree.backpropagate(visited.node_id, -3.0)
        root.visits = 2  # widening blocked at 2 children
        config = vc_config(virtual_child_bonus=100.0)
        parent = select_parent(tree, config)
        # The unvisited child scores +inf and must be evaluated first.
        self.assertIs(parent, fresh)

    def test_virtual_child_never_reopens_a_terminal_node(self) -> None:
        tree = SearchTree()
        root = tree.root
        failed = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="tf",
        )
        decoy = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="td",
        )
        tree.backpropagate(failed.node_id, -3.0)
        tree.backpropagate(decoy.node_id, -3.0)
        decoy.terminal = True
        decoy.exhausted = True
        repair = tree.add_node(
            parent_id=failed.node_id,
            status=COMPILE_ERROR,
            generation_mode="debug",
            source_sha256="tr",
        )
        tree.backpropagate(repair.node_id, -3.0)
        failed.terminal = True
        failed.terminal_reason = "repair_children_all_failed"
        root.exhausted = True  # pin ROOT closed so descent must continue
        config = MCTSConfig(
            virtual_child_enabled=True,
            virtual_child_bonus=100.0,
        )
        parent = select_parent(tree, config)
        # Expansion at the terminal node is forbidden; descent continues.
        self.assertIs(parent, repair)


def _uct(tree, child, parent):
    from control_plane.controllers.mcts.selection import uct_score

    return uct_score(child, parent.visits, MCTSConfig().c_uct)


class ExhaustionReopenTests(unittest.TestCase):
    def _widen_blocked_failed_node(self, tree):
        root = tree.root
        failed = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="wf",
        )
        tree.backpropagate(failed.node_id, -3.0)
        for index in range(2):
            leaf = tree.add_node(
                parent_id=failed.node_id,
                status=COMPILE_ERROR,
                generation_mode="debug",
                source_sha256=f"wl-{index}",
            )
            tree.backpropagate(leaf.node_id, -3.0)
            leaf.terminal = True
            refresh_exhaustion(tree, leaf.node_id, MCTSConfig())
        return root, failed

    def test_widening_closed_subtree_reopens_when_visits_grow(self) -> None:
        config = MCTSConfig()
        tree = SearchTree()
        root, failed = self._widen_blocked_failed_node(tree)
        failed.visits = 2  # floor(2 * sqrt(2)) = 2 -> closed with 2 leaves
        refresh_exhaustion(tree, failed.node_id, config)
        self.assertTrue(failed.exhausted)
        failed.visits = 3  # floor(2 * sqrt(3)) = 3 -> one more child allowed
        refresh_exhaustion(tree, failed.node_id, config)
        self.assertFalse(failed.exhausted)

    def test_terminal_subtree_stays_exhausted_despite_visits(self) -> None:
        config = MCTSConfig()
        tree = SearchTree()
        root, failed = self._widen_blocked_failed_node(tree)
        failed.terminal = True
        failed.terminal_reason = "repair_children_all_failed"
        failed.visits = 10_000
        refresh_exhaustion(tree, failed.node_id, config)
        self.assertTrue(failed.exhausted)

    def test_standalone_root_widens_after_visits_cross_threshold(self) -> None:
        config = MCTSConfig()
        tree = SearchTree()
        root = tree.root
        for index in range(2):
            child = tree.add_node(
                parent_id=root.node_id,
                status=COMPILE_ERROR,
                generation_mode=INITIAL,
                source_sha256=f"rx-{index}",
            )
            tree.backpropagate(child.node_id, -3.0)
            child.terminal = True
            child.exhausted = True
        root.visits = 2  # floor(2 * sqrt(2)) = 2 -> ROOT blocked, exhausted
        refresh_exhaustion(tree, root.node_id, config)
        self.assertTrue(root.exhausted)
        self.assertIsNone(select_parent(tree, config))
        root.visits = 9  # floor(2 * sqrt(9)) = 6 -> a bare tree widens again
        refresh_exhaustion(tree, root.node_id, config)
        self.assertFalse(root.exhausted)
        self.assertIs(select_parent(tree, config), root)


class TerminationPolicyUnitTests(unittest.TestCase):
    def test_target_completion_only(self) -> None:
        policy = TerminationPolicy(target_speedup=2.0)
        reached = TerminationSnapshot(
            iteration=5, elapsed_seconds=10.0, generated_candidates=10,
            best_speedup=2.5,
        )
        not_reached = TerminationSnapshot(
            iteration=5, elapsed_seconds=10.0, generated_candidates=10,
            best_speedup=1.5,
        )
        self.assertEqual(policy.check(reached), STOP_TARGET_REACHED)
        self.assertIsNone(policy.check(not_reached))


class TerminationIntegrationTests(unittest.TestCase):
    def test_target_speedup_completes_the_search(self) -> None:
        config = MCTSConfig(max_search_steps=30, target_speedup=1.0, min_family_candidates=1)
        controller = MctsController(
            config=config,
            programmer=FakeProgrammer(seed=SEED),
            evaluator=FakeEvaluator(),
        )
        report = controller.run_search()
        self.assertEqual(report.stop_reason, STOP_TARGET_REACHED)
        self.assertLess(report.iterations_run, config.max_search_steps)
        self.assertGreaterEqual(report.best_speedup, 1.0)

    def test_run_budget_stops_the_search(self) -> None:
        clock = FakeClock(step=1.0)
        config = MCTSConfig(
            run_budget_seconds=5.0, max_search_steps=500,
            min_family_candidates=1,
        )
        controller = MctsController(
            config=config,
            programmer=FakeProgrammer(seed=SEED),
            evaluator=FakeEvaluator(),
            clock=clock,
            budget_clock=clock,
        )
        report = controller.run_search()
        self.assertEqual(report.stop_reason, "run_budget")
        self.assertLess(report.iterations_run, config.max_search_steps)
        self.assertGreaterEqual(report.elapsed_seconds, 5.0)

    def test_root_exhaustion_completes_with_and_without_virtual_child(
        self,
    ) -> None:
        # With the paper's C_pw >= 1 widening a fully failing landscape
        # never saturates; the child-count and depth caps are the
        # engineering knobs that make ROOT exhaustion a reachable
        # completion condition.  One failed repair is enough to kill a
        # branch here so the dead-end propagates to ROOT quickly.
        scenarios = (
            (
                "without_virtual_child",
                MCTSConfig(
                    max_search_steps=200,
                    max_children_per_node=4,
                    max_depth=3,
                    failed_terminal_min_repair_children=1,
                    min_family_candidates=1,
                ),
            ),
            (
                "with_virtual_child",
                vc_config(
                    max_search_steps=200,
                    max_children_per_node=4,
                    max_depth=3,
                    failed_terminal_min_repair_children=1,
                ),
            ),
        )
        for label, config in scenarios:
            with self.subTest(label):
                controller = MctsController(
                    config=config,
                    programmer=FakeProgrammer(seed=SEED),
                    evaluator=AlwaysFailEvaluator(),
                )
                report = controller.run_search()
                self.assertEqual(report.stop_reason, STOP_ROOT_EXHAUSTED)
                self.assertLess(report.iterations_run, config.max_search_steps)
                if label == "without_virtual_child":
                    self.assertGreater(report.total_nodes, 0)
                    self.assertEqual(report.best_node_id, "")
                    for node in controller.tree.nodes():
                        if node.is_root:
                            continue
                        self.assertTrue(is_failed(node.status))
                        self.assertLessEqual(len(node.children_ids), 4)
                    self.assertTrue(controller.tree.root.exhausted)


class SimulatedCrash(RuntimeError):
    pass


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


if __name__ == "__main__":
    unittest.main()
