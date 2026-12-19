"""Stage 1 tests for the MCTS search core and the deterministic fake loop.

Run from the repository root:

    python3 -m unittest tests.unit.control_plane.test_mcts_search -v
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from control_plane.controllers.mcts.controller import (
    STOP_INFRA_LIMIT,
    MctsController,
)
from control_plane.contracts.candidate import (
    DEBUG,
    INITIAL,
    OPTIMIZE,
    CandidateOutput,
)
from control_plane.contracts.evidence import (
    COMPILE_ERROR,
    FAILED_STATUSES,
    INCORRECT,
    RUNTIME_ERROR,
    SUCCESS,
    EvaluationResult,
)
from control_plane.controllers.mcts.tree import generation_mode_for
from control_plane.controllers.mcts.widening import (
    allowed_children,
    allows_expansion,
)
from control_plane.controllers.mcts.pruning import (
    mark_failed_terminal,
    refresh_exhaustion,
)
from control_plane.controllers.mcts.reward import node_reward
from control_plane.controllers.mcts.selection import select_parent
from control_plane.controllers.mcts.selection import uct_score
from tests.support.mcts_fakes import (
    FakeEvaluator,
    FakeProgrammer,
    run_fake_search as _run_fake_search,
)

from tests.support.mcts_search import make_config as _base_make_config, quick_tree


def make_config(**overrides):
    """Search-policy config with the architecture-coverage quota disabled.

    These tests pin UCT/selection/reward behaviour; the coverage quota is
    exercised by the planning tests instead.
    """
    overrides.setdefault("min_family_candidates", 1)
    return _base_make_config(**overrides)


def run_fake_search(**overrides):
    overrides.setdefault("config", make_config())
    return _run_fake_search(**overrides)


class RewardTests(unittest.TestCase):
    def test_paper_reward_mapping(self) -> None:
        config = make_config()
        for status in FAILED_STATUSES - {INCORRECT}:
            self.assertEqual(node_reward(status, None, config), -2.0)
        self.assertEqual(node_reward(INCORRECT, None, config), -1.0)
        self.assertAlmostEqual(
            node_reward(SUCCESS, 1.5, config),
            1.0 + math.tanh(math.log(1.5)),
        )
        # Correct always outranks failing, even far below baseline.
        self.assertGreater(node_reward(SUCCESS, 0.05, config), -1.0)
        self.assertGreater(node_reward(SUCCESS, 100.0, config), -1.0)
        with self.subTest("incumbent term keeps the hard gate"):
            # The worst correct candidate against a strong incumbent still
            # outranks incorrect (-1) and failure (-2) rewards.
            self.assertGreater(
                node_reward(SUCCESS, 1e-6, config, incumbent_speedup=100.0),
                -1.0,
            )
            self.assertGreater(
                node_reward(SUCCESS, 1e-6, config, incumbent_speedup=100.0),
                node_reward(INCORRECT, None, config),
            )

    def test_success_requires_positive_speedup(self) -> None:
        config = make_config()
        with self.assertRaises(ValueError):
            node_reward(SUCCESS, 0.0, config)

    def test_incumbent_term_adds_resolution(self) -> None:
        config = make_config()
        base = 1.0 + math.tanh(math.log(0.1))
        improved = node_reward(SUCCESS, 0.1, config, incumbent_speedup=0.05)
        self.assertAlmostEqual(improved, base + 0.5 * math.tanh(math.log(2.0)))
        regressed = node_reward(SUCCESS, 0.1, config, incumbent_speedup=0.2)
        self.assertAlmostEqual(regressed, base + 0.5 * math.tanh(math.log(0.5)))
        self.assertGreater(improved, regressed)

class ProgressiveWideningTests(unittest.TestCase):
    def test_root_widening_thresholds(self) -> None:
        config = make_config()
        with self.subTest("fresh root is expandable"):
            tree = quick_tree()
            self.assertTrue(allows_expansion(tree.root, config))
        tree = quick_tree()
        root = tree.root
        tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="h1",
        )
        tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="h2",
        )
        root.visits = 2  # floor(2 * sqrt(2)) = 2 -> blocked with 2 children
        self.assertFalse(allows_expansion(root, config))
        root.visits = 3  # floor(2 * sqrt(3)) = 3 -> allowed again
        self.assertTrue(allows_expansion(root, config))

    def test_allowed_children_by_node_status(self) -> None:
        config = make_config()
        with self.subTest("success nodes widen faster"):
            tree = quick_tree()
            node = tree.add_node(
                parent_id=tree.root.node_id,
                status=SUCCESS,
                generation_mode=INITIAL,
                source_sha256="hs",
                speedup=1.4,
            )
            node.visits = 3
            self.assertEqual(allowed_children(node, config), 5)
        with self.subTest("failed node widening"):
            tree = quick_tree()
            node = tree.add_node(
                parent_id=tree.root.node_id,
                status=COMPILE_ERROR,
                generation_mode=INITIAL,
                source_sha256="hf",
            )
            node.visits = 1
            self.assertEqual(allowed_children(node, config), 2)

    def test_duplicates_consume_widening_slots(self) -> None:
        config = make_config()
        tree = quick_tree()
        root = tree.root
        tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="dup-slot",
        )
        root.visits = 3  # floor(2 * sqrt(3)) = 3 -> 2 free slots
        self.assertTrue(allows_expansion(root, config))
        # Duplicate candidates never mount, but they spend a slot each.
        root.duplicate_attempts = 2
        self.assertFalse(allows_expansion(root, config))
        root.duplicate_attempts = 0
        self.assertTrue(allows_expansion(root, config))

    def test_root_stops_at_planned_slot_count(self) -> None:
        with self.subTest("small descendant child cap"):
            # ROOT is capped by the planned initial-slot count, not by
            # max_children_per_node.
            config = make_config(max_children_per_node=1)
            tree = quick_tree()
            root = tree.root
            root.initial_plan_count = 3
            for index in range(3):
                self.assertTrue(allows_expansion(root, config))
                tree.add_node(
                    parent_id=root.node_id,
                    status=COMPILE_ERROR,
                    generation_mode=INITIAL,
                    source_sha256=f"slot-{index}",
                )
            self.assertFalse(allows_expansion(root, config))
        with self.subTest("wide widening"):
            config = make_config(max_children_per_node=100)
            tree = quick_tree()
            root = tree.root
            root.initial_plan_count = 3
            for index in range(3):
                tree.add_node(
                    parent_id=root.node_id,
                    status=COMPILE_ERROR,
                    generation_mode=INITIAL,
                    source_sha256=f"cap-{index}",
                )
            root.visits = 10_000  # generic widening would allow hundreds of slots
            self.assertFalse(allows_expansion(root, config))
            self.assertFalse(allows_expansion(root, make_config()))


class UCTTests(unittest.TestCase):
    def test_uct_score_unvisited_and_exploitation(self) -> None:
        with self.subTest("unvisited child wins"):
            tree = quick_tree()
            child = tree.add_node(
                parent_id=tree.root.node_id,
                status=SUCCESS,
                generation_mode=INITIAL,
                source_sha256="a",
                speedup=1.1,
            )
            self.assertEqual(uct_score(child, 10, math.sqrt(2)), float("inf"))
        with self.subTest("exploitation ordering"):
            tree = quick_tree()
            good = tree.add_node(
                parent_id=tree.root.node_id,
                status=SUCCESS,
                generation_mode=INITIAL,
                source_sha256="g",
                speedup=2.0,
            )
            bad = tree.add_node(
                parent_id=tree.root.node_id,
                status=COMPILE_ERROR,
                generation_mode=INITIAL,
                source_sha256="b",
            )
            good.visits, good.value_sum = 5, 5.0
            bad.visits, bad.value_sum = 5, -15.0
            self.assertGreater(
                uct_score(good, 10, math.sqrt(2)),
                uct_score(bad, 10, math.sqrt(2)),
            )

    def test_composite_q_survives_failing_children(self) -> None:
        # node24 scenario: a slow-but-correct incumbent collects two
        # failing children.  The pure mean flips the branch negative and
        # prefers repairing an incorrect sibling; the composite value must
        # keep deepening the incumbent.
        config = make_config()
        tree = quick_tree()
        best = tree.add_node(
            parent_id=tree.root.node_id,
            status=SUCCESS,
            generation_mode=INITIAL,
            source_sha256="best",
            reward=0.024921,
            speedup=0.112329,
        )
        tree.backpropagate(best.node_id, best.reward)
        # Three failed expansion attempts on the incumbent, mirroring the
        # real run (one incorrect, two compile failures).
        for index, (status, reward) in enumerate(
            (
                (INCORRECT, -1.0),
                (COMPILE_ERROR, -2.0),
                (INCORRECT, -1.0),
            )
        ):
            child = tree.add_node(
                parent_id=best.node_id,
                status=status,
                generation_mode=OPTIMIZE,
                source_sha256=f"bad-{index}",
            )
            tree.backpropagate(child.node_id, reward)
        sibling = tree.add_node(
            parent_id=tree.root.node_id,
            status=INCORRECT,
            generation_mode=INITIAL,
            source_sha256="sibling",
            reward=-1.0,
        )
        tree.backpropagate(sibling.node_id, sibling.reward)
        # A second repair attempt on the wrong sibling keeps its mean at
        # -1 while damping the raw exploration asymmetry.
        tree.backpropagate(sibling.node_id, sibling.reward)
        # The incumbent's mean collapsed to a deeply negative value while
        # the sibling sits at -1; the composite value must still keep
        # deepening the incumbent.
        self.assertLess(best.mean_reward, -0.7)
        self.assertGreater(best.mean_reward, sibling.mean_reward - 1.0)
        self.assertGreater(
            uct_score(best, tree.root.visits, config.c_uct, config),
            uct_score(sibling, tree.root.visits, config.c_uct, config),
        )
        # Pure mean_reward scoring without composite weighting would choose the sibling.
        self.assertLess(
            uct_score(best, tree.root.visits, config.c_uct),
            uct_score(sibling, tree.root.visits, config.c_uct),
        )

    def test_best_descendant_credits_the_ancestor_chain(self) -> None:
        config = make_config()
        tree = quick_tree()
        parent = tree.add_node(
            parent_id=tree.root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="anc",
        )
        tree.backpropagate(parent.node_id, -2.0)
        deep = tree.add_node(
            parent_id=parent.node_id,
            status=SUCCESS,
            generation_mode=DEBUG,
            source_sha256="deep",
            reward=1.5,
            speedup=3.0,
        )
        tree.backpropagate(deep.node_id, deep.reward)
        flop = tree.add_node(
            parent_id=parent.node_id,
            status=COMPILE_ERROR,
            generation_mode=DEBUG,
            source_sha256="flop",
        )
        tree.backpropagate(flop.node_id, -2.0)
        # Mean is negative (-2.5 / 3), yet the deep success keeps the
        # ancestor ahead of a uniformly failing peer.
        self.assertLess(parent.mean_reward, 0.0)
        self.assertAlmostEqual(parent.best_subtree_reward, 1.5)
        peer = tree.add_node(
            parent_id=tree.root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="peer",
        )
        for _ in range(3):
            tree.backpropagate(peer.node_id, -2.0)
        # The peer never saw a positive reward: its best-descendant credit
        # stays at the zero floor while the ancestor keeps the deep find.
        self.assertEqual(peer.best_subtree_reward, 0.0)
        self.assertGreater(
            uct_score(parent, tree.root.visits, config.c_uct, config),
            uct_score(peer, tree.root.visits, config.c_uct, config),
        )


class DepthSearchTests(unittest.TestCase):
    """Epoch-relative depth cap and the incumbent exploit reservation."""

    def _controller(self, **overrides) -> MctsController:
        return MctsController(
            config=make_config(**overrides),
            programmer=FakeProgrammer(),
            evaluator=FakeEvaluator(),
        )

    def test_epoch_depth_semantics(self) -> None:
        with self.subTest("resets below success incumbent"):
            controller = self._controller(max_depth=3)
            tree = controller.tree
            # A depth-3 SUCCESS incumbent: absolute depth is past the cap...
            failed = tree.add_node(
                parent_id=tree.root.node_id,
                status=COMPILE_ERROR,
                generation_mode=INITIAL,
                source_sha256="e1",
            )
            repaired = tree.add_node(
                parent_id=failed.node_id,
                status=SUCCESS,
                generation_mode=DEBUG,
                source_sha256="e2",
                speedup=0.5,
            )
            incumbent = tree.add_node(
                parent_id=repaired.node_id,
                status=SUCCESS,
                generation_mode=OPTIMIZE,
                source_sha256="e3",
                speedup=0.7,
            )
            self.assertEqual(incumbent.depth, 3)
            # ...yet its optimize child starts a fresh epoch and keeps the
            # full repair headroom instead of dying at depth_limit.
            child = tree.add_node(
                parent_id=incumbent.node_id,
                status=COMPILE_ERROR,
                generation_mode=OPTIMIZE,
                source_sha256="e4",
            )
            controller._apply_depth_limit(child)
            self.assertFalse(child.terminal)
            grandchild = tree.add_node(
                parent_id=child.node_id,
                status=COMPILE_ERROR,
                generation_mode=DEBUG,
                source_sha256="e5",
            )
            controller._apply_depth_limit(grandchild)
            self.assertFalse(grandchild.terminal)
        with self.subTest("still caps failed debug chains"):
            controller = self._controller(max_depth=3)
            tree = controller.tree
            failed = tree.add_node(
                parent_id=tree.root.node_id,
                status=COMPILE_ERROR,
                generation_mode=INITIAL,
                source_sha256="d1",
            )
            repair = tree.add_node(
                parent_id=failed.node_id,
                status=COMPILE_ERROR,
                generation_mode=DEBUG,
                source_sha256="d2",
            )
            controller._apply_depth_limit(repair)
            self.assertFalse(repair.terminal)  # relative depth 2 < limit 3
            deep = tree.add_node(
                parent_id=repair.node_id,
                status=COMPILE_ERROR,
                generation_mode=DEBUG,
                source_sha256="d3",
            )
            controller._apply_depth_limit(deep)
            # Debug chains anchor at ROOT: relative depth 3 hits the cap.
            self.assertTrue(deep.terminal)
            self.assertEqual(deep.terminal_reason, "depth_limit")
        with self.subTest("absolute depth restored when epoch disabled"):
            controller = self._controller(max_depth=2, epoch_depth_enabled=False)
            tree = controller.tree
            success = tree.add_node(
                parent_id=tree.root.node_id,
                status=SUCCESS,
                generation_mode=INITIAL,
                source_sha256="a1",
                speedup=1.0,
            )
            child = tree.add_node(
                parent_id=success.node_id,
                status=SUCCESS,
                generation_mode=OPTIMIZE,
                source_sha256="a2",
                speedup=1.1,
            )
            controller._apply_depth_limit(child)
            self.assertTrue(child.terminal)
            self.assertEqual(child.terminal_reason, "depth_limit")

    def test_exploit_reservation(self) -> None:
        with self.subTest("picks the best success"):
            controller = self._controller(exploit_best_fraction=0.5)
            tree = controller.tree
            weak = tree.add_node(
                parent_id=tree.root.node_id,
                status=SUCCESS,
                generation_mode=INITIAL,
                source_sha256="r1",
                speedup=1.0,
            )
            best = tree.add_node(
                parent_id=tree.root.node_id,
                status=SUCCESS,
                generation_mode=INITIAL,
                source_sha256="r2",
                speedup=1.5,
            )
            tree.backpropagate(weak.node_id, 1.0)
            tree.backpropagate(best.node_id, 1.2)
            # Period = round(1 / 0.5) = 2: only due iterations reserve.
            self.assertIsNone(controller._exploit_reservation(1))
            self.assertIs(controller._exploit_reservation(2), best)
            # A terminal or unexpandable incumbent falls back to UCT.
            best.terminal = True
            self.assertIsNone(controller._exploit_reservation(2))
            best.terminal = False
            best.exhausted = True
            self.assertIsNone(controller._exploit_reservation(2))
        with self.subTest("disabled by default"):
            controller = self._controller()
            tree = controller.tree
            best = tree.add_node(
                parent_id=tree.root.node_id,
                status=SUCCESS,
                generation_mode=INITIAL,
                source_sha256="r3",
                speedup=1.0,
            )
            tree.backpropagate(best.node_id, 1.0)
            self.assertIsNone(controller._exploit_reservation(1))
            self.assertIsNone(controller._exploit_reservation(2))

    def test_config_validation_rejects_bad_weights(self) -> None:
        with self.assertRaises(ValueError):
            self._controller(select_beta=0.7, select_gamma=0.5)
        with self.assertRaises(ValueError):
            self._controller(select_beta=-0.1)
        with self.assertRaises(ValueError):
            self._controller(exploit_best_fraction=1.5)


class SelectionRoutingTests(unittest.TestCase):
    def test_fresh_tree_selects_root_for_initial(self) -> None:
        tree = quick_tree()
        parent = select_parent(tree, make_config())
        self.assertIs(parent, tree.root)
        self.assertEqual(generation_mode_for(parent.status), INITIAL)

    def test_descent_prefers_higher_value_failed_branch(self) -> None:
        config = make_config()
        tree = quick_tree()
        root = tree.root
        worse = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="w",
        )
        better = tree.add_node(
            parent_id=root.node_id,
            status=RUNTIME_ERROR,
            generation_mode=INITIAL,
            source_sha256="b",
        )
        tree.backpropagate(worse.node_id, -3.0)
        tree.backpropagate(better.node_id, -3.0)
        tree.backpropagate(better.node_id, 1.0)
        root.visits = 2  # freeze widening at ROOT (2 children allowed)
        parent = select_parent(tree, config)
        self.assertIs(parent, better)
        self.assertEqual(generation_mode_for(parent.status), DEBUG)

    def test_descent_into_success_branch_uses_optimize(self) -> None:
        config = make_config()
        tree = quick_tree()
        root = tree.root
        dead = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="dead",
        )
        success = tree.add_node(
            parent_id=root.node_id,
            status=SUCCESS,
            generation_mode=INITIAL,
            source_sha256="good",
            speedup=1.7,
        )
        tree.backpropagate(dead.node_id, -3.0)
        tree.backpropagate(success.node_id, math.log(1.7))
        # Make the FAILED branch fully exhausted so only SUCCESS remains.
        dead.terminal = True
        dead.exhausted = True
        root.visits = 2  # blocked: floor(2*sqrt(2)) = 2 children
        parent = select_parent(tree, config)
        self.assertIs(parent, success)
        self.assertEqual(generation_mode_for(parent.status), OPTIMIZE)

    def test_virtual_child_cannot_open_extra_root_slots(self) -> None:
        # A huge virtual-child bonus must not override the fixed ROOT
        # initial-plan slots: selection descends instead of expanding ROOT.
        config = make_config(
            virtual_child_enabled=True,
            virtual_child_bonus=100.0,
            virtual_child_policy="mean",
        )
        tree = quick_tree()
        root = tree.root
        root.initial_plan_count = 1
        only = tree.add_node(
            parent_id=root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256="only",
        )
        tree.backpropagate(only.node_id, -3.0)
        parent = select_parent(tree, config)
        self.assertIs(parent, only)
        self.assertFalse(parent.is_root)


class PruningTests(unittest.TestCase):
    def _failed_with_repairs(self, tree, parent_hash, repair_hashes, repair_statuses):
        parent = tree.add_node(
            parent_id=tree.root.node_id,
            status=COMPILE_ERROR,
            generation_mode=INITIAL,
            source_sha256=parent_hash,
        )
        for index, (digest, status) in enumerate(zip(repair_hashes, repair_statuses)):
            child = tree.add_node(
                parent_id=parent.node_id,
                status=status,
                generation_mode=DEBUG,
                source_sha256=digest,
                speedup=1.2 if status == SUCCESS else None,
            )
            tree.backpropagate(child.node_id, -3.0)
        return parent

    def test_repair_terminality(self) -> None:
        config = make_config()
        with self.subTest("three failed repairs terminate the parent"):
            tree = quick_tree()
            parent = self._failed_with_repairs(
                tree,
                "p",
                ["r1", "r2", "r3"],
                [COMPILE_ERROR, RUNTIME_ERROR, COMPILE_ERROR],
            )
            changed = mark_failed_terminal(parent, tree.children_of(parent), config)
            self.assertTrue(changed)
            self.assertTrue(parent.terminal)
            self.assertEqual(parent.terminal_reason, "repair_children_all_failed")
        with self.subTest("successful repair prevents terminal"):
            tree = quick_tree()
            parent = self._failed_with_repairs(
                tree,
                "p2",
                ["r1", "r2", "r3", "r4"],
                [COMPILE_ERROR, RUNTIME_ERROR, COMPILE_ERROR, SUCCESS],
            )
            changed = mark_failed_terminal(parent, tree.children_of(parent), config)
            self.assertFalse(changed)
            self.assertFalse(parent.terminal)

    def test_exhaustion_propagates_to_root(self) -> None:
        config = make_config()
        tree = quick_tree()
        root = tree.root
        for branch in ("ba", "bb"):
            failed = tree.add_node(
                parent_id=root.node_id,
                status=COMPILE_ERROR,
                generation_mode=INITIAL,
                source_sha256=branch,
            )
            tree.backpropagate(failed.node_id, -3.0)
            for index in range(3):
                leaf = tree.add_node(
                    parent_id=failed.node_id,
                    status=COMPILE_ERROR,
                    generation_mode=DEBUG,
                    source_sha256=f"{branch}-{index}",
                )
                tree.backpropagate(leaf.node_id, -3.0)
                leaf.terminal = True
                refresh_exhaustion(tree, leaf.node_id, config)
            self.assertTrue(
                mark_failed_terminal(failed, tree.children_of(failed), config)
            )
            refresh_exhaustion(tree, failed.node_id, config)
            self.assertTrue(failed.exhausted)
        root.visits = 2  # freeze ROOT widening at 2 children
        refresh_exhaustion(tree, root.node_id, config)
        self.assertTrue(root.exhausted)
        self.assertIsNone(select_parent(tree, config))


class ControllerLoopTests(unittest.TestCase):
    def test_infra_failures_create_no_node_and_no_backprop(self) -> None:
        with self.subTest("programmer void failure"):
            class AlwaysUnavailable:
                def __init__(self) -> None:
                    self.calls = 0

                def generate(self, request):
                    self.calls += 1
                    return CandidateOutput(
                        error="model service returned HTTP 503",
                        infrastructure=True,
                        failure_kind="api_5xx",
                    )

            programmer = AlwaysUnavailable()
            config = make_config(max_search_steps=10, max_infra_failures=3)
            controller = MctsController(
                config=config,
                programmer=programmer,
                evaluator=FakeEvaluator(),
            )
            report = controller.run_search()

            self.assertEqual(report.stop_reason, STOP_INFRA_LIMIT)
            self.assertEqual(report.total_nodes, 0)
            self.assertEqual(report.infrastructure_failures, 3)
            self.assertEqual(controller.tree.root.visits, 0)
            void_events = [
                event
                for event in controller.event_log.events
                if event.kind == "infrastructure_error"
            ]
            self.assertEqual(len(void_events), 3)
            self.assertTrue(
                all(event.payload["disposition"] == "void" for event in void_events)
            )
            self.assertTrue(all(event.payload["retryable"] for event in void_events))
            self.assertTrue(
                all(event.payload["failure_kind"] == "api_5xx" for event in void_events)
            )
        with self.subTest("evaluator infrastructure error"):
            class AlwaysInfra:
                def evaluate(self, submission):
                    return EvaluationResult.infra_error("device lost")

            config = make_config(max_search_steps=10, max_infra_failures=3)
            controller = MctsController(
                config=config,
                programmer=FakeProgrammer(),
                evaluator=AlwaysInfra(),
            )
            report = controller.run_search()
            self.assertEqual(report.stop_reason, STOP_INFRA_LIMIT)
            self.assertEqual(report.total_nodes, 0)
            self.assertEqual(report.infrastructure_failures, 3)
            self.assertEqual(controller.tree.root.visits, 0)

    def test_duplicate_source_is_not_reevaluated(self) -> None:
        evaluator = FakeEvaluator()
        config = make_config(max_search_steps=6)
        controller = MctsController(
            config=config,
            programmer=FakeProgrammer(duplicate_every=2),
            evaluator=evaluator,
        )
        report = controller.run_search()
        self.assertGreater(report.duplicate_attempts, 0)
        self.assertEqual(
            evaluator.calls,
            report.generation_attempts - report.duplicate_attempts,
        )

    def test_generation_error_becomes_failed_node(self) -> None:
        config = make_config(max_search_steps=4)
        controller = MctsController(
            config=config,
            programmer=FakeProgrammer(fail_every=3),
            evaluator=FakeEvaluator(),
        )
        report = controller.run_search()
        generation_errors = [
            node
            for node in controller.tree.nodes()
            if node.status == "GENERATION_ERROR"
        ]
        self.assertTrue(generation_errors)
        for node in generation_errors:
            self.assertEqual(node.reward, -2.0)
            self.assertTrue(node.terminal)
            self.assertEqual(node.terminal_reason, "generation_failed_no_source")
            self.assertTrue(node.evaluation_message)
        self.assertGreaterEqual(report.status_counts.get("GENERATION_ERROR", 0), 1)

    def test_request_mode_matches_parent_status(self) -> None:
        programmer = FakeProgrammer()
        controller = MctsController(
            config=make_config(max_search_steps=30),
            programmer=programmer,
            evaluator=FakeEvaluator(),
        )
        controller.run_search()
        self.assertTrue(programmer.requests)
        for request in programmer.requests:
            parent = controller.tree.get(request.parent_node_id)
            self.assertEqual(
                request.generation_mode,
                generation_mode_for(parent.status),
            )
            self.assertEqual(request.parent_status, parent.status)
            # The Programmer never receives search-private state.
            self.assertNotIn("visits", request.extra)
            self.assertNotIn("uct", request.extra)

    def test_backprop_and_reward_invariants(self) -> None:
        controller, report = run_fake_search()
        tree = controller.tree
        total_reward = 0.0
        # Attachment order equals node-id order; replay it to recover each
        # SUCCESS node's incumbent at attach time.
        incumbent_speedup = None
        for node in sorted(tree.nodes(), key=lambda n: n.node_id):
            if node.is_root:
                continue
            if node.status == SUCCESS:
                expected = 1.0 + math.tanh(math.log(node.speedup))
                if incumbent_speedup is not None:
                    expected += 0.5 * math.tanh(
                        math.log(node.speedup / incumbent_speedup)
                    )
                self.assertAlmostEqual(node.reward, expected)
                if incumbent_speedup is None or node.speedup > incumbent_speedup:
                    incumbent_speedup = node.speedup
            elif node.status == INCORRECT:
                self.assertEqual(node.reward, -1.0)
            else:
                self.assertEqual(node.reward, -2.0)
            total_reward += node.reward
        self.assertEqual(tree.root.visits, report.total_nodes)
        self.assertAlmostEqual(tree.root.value_sum, total_reward)

    def test_best_selected_by_measured_speedup(self) -> None:
        controller, report = run_fake_search()
        successes = [node for node in controller.tree.nodes() if node.status == SUCCESS]
        self.assertTrue(successes)
        expected = max(node.speedup for node in successes)
        self.assertAlmostEqual(report.best_speedup, expected)
        best = controller.tree.get(report.best_node_id)
        self.assertEqual(best.speedup, expected)


class DeterministicFakeLoopTests(unittest.TestCase):
    def test_deterministic_30x2_run(self) -> None:
        first_controller, first = run_fake_search()
        second_controller, second = run_fake_search()
        self.assertEqual(first.stop_reason, second.stop_reason)
        self.assertEqual(first.iterations_run, second.iterations_run)
        self.assertEqual(first.total_nodes, second.total_nodes)
        self.assertEqual(dict(first.status_counts), dict(second.status_counts))
        self.assertEqual(first.best_node_id, second.best_node_id)
        self.assertEqual(first.best_speedup, second.best_speedup)
        self.assertEqual(first.best_source_sha256, second.best_source_sha256)
        self.assertEqual(first.iterations_run, 30)
        self.assertGreater(first.total_nodes, 0)
        # Every created node carries immutable provenance or is a
        # generation error; success nodes must carry a source hash.
        for node in first_controller.tree.nodes():
            if node.status == SUCCESS:
                self.assertTrue(node.source_sha256)

    def test_event_log_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            controller, report = run_fake_search(iterations=4, event_log_path=path)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), len(controller.event_log.events))
            self.assertGreater(len(lines), 0)


if __name__ == "__main__":
    unittest.main()
