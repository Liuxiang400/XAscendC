"""Planning gates, branch-scoped feedback, Search Memory and crash-resume.

The separate profiler role/service is gone.  The behaviours that must still
hold for the unified planner contract:

* DEBUG repairs inherit the parent plan and spend no planner session;
* OPTIMIZE without planner budget or after a planner failure uses an
  explicitly inferred fallback plan and the search keeps running;
* plan/memory output never changes reward, reward accounting or selection;
* Search Memory is append-only, branch-scoped and crash-safe: a run killed
  around any event resumes into a result identical to a clean run, memory
  included.

Run from the repository root:

    .venv/bin/python -m unittest tests.unit.control_plane.test_mcts_feedback_memory -v
"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from control_plane.services.memory import DeterministicMemoryAgent, MemoryService
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.controllers.mcts.controller import MctsController
from control_plane.persistence.run_store import RunStore
from control_plane.memory.query import RecallQuery
from control_plane.memory.search_memory import (
    MEMORY_KINDS,
    SearchMemory,
)
from control_plane.contracts.planning import (
    fallback_initial_plans,
    fallback_optimization_plan,
)
from control_plane.contracts.candidate import (
    DEBUG,
    INITIAL,
    OPTIMIZE,
)
from control_plane.contracts.evidence import (
    INCORRECT,
    SUCCESS,
    EvaluationResult,
)
from control_plane.controllers.mcts.tree import SearchTree
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer

from tests.support.mcts_checkpoint import (
    SEED,
    CrashingController,
    FakePlanner,
    SimulatedCrash,
    build_mcts_controller,
    report_tuple,
    tree_digest,
)


def local_config(**overrides):
    values = {"max_search_steps": 8, "min_family_candidates": 1}
    values.update(overrides)
    return replace(MCTSConfig(), **values)


def full_run(tmp: Path, name: str, **kwargs):
    run_dir = tmp / name
    controller = build_mcts_controller(run_dir, **kwargs)
    report = controller.run_search()
    return controller, report, run_dir


class AlwaysSuccessEvaluator:
    def evaluate(self, submission):
        return EvaluationResult(status=SUCCESS, speedup=1.2, message="ok")

    def load_raw_result(self, sha):
        return {}


class SequenceEvaluator:
    def __init__(self, verdicts) -> None:
        self.verdicts = list(verdicts)
        self.calls = 0

    def evaluate(self, submission):
        verdict = self.verdicts[min(self.calls, len(self.verdicts) - 1)]
        self.calls += 1
        return verdict

    def load_raw_result(self, sha):
        return {}


class SearchMemoryUnitTest(unittest.TestCase):
    def make_tree(self):
        tree = SearchTree()
        root_id = tree.root.node_id
        a = tree.add_node(parent_id=root_id, status=SUCCESS, generation_mode="initial")
        b = tree.add_node(
            parent_id=a.node_id, status=SUCCESS, generation_mode="optimize"
        )
        c = tree.add_node(parent_id=root_id, status=SUCCESS, generation_mode="initial")
        return tree, a, b, c

    def test_invalid_entries_dropped(self) -> None:
        memory = SearchMemory()
        self.assertIsNone(memory.add(1, "n", "bogus_kind", "text"))
        self.assertIsNone(memory.add(1, "n", "learnings", "   "))
        entry = memory.add(1, "n", "learnings", "real")
        self.assertEqual(len(memory), 1)
        self.assertEqual(entry.sequence, 1)
        self.assertEqual(len(MEMORY_KINDS), 5)

    def test_branch_scoped_excerpt_isolates_siblings(self) -> None:
        tree, a, b, c = self.make_tree()
        memory = SearchMemory()
        memory.add(1, a.node_id, "search_findings", "branch-A finding")
        memory.add(2, b.node_id, "successful_patterns", "branch-A-B pattern")
        memory.add(3, c.node_id, "search_findings", "branch-C finding")

        branch_b = memory.entries_for_branch(tree, b.node_id)
        self.assertEqual([entry.node_id for entry in branch_b], [a.node_id, b.node_id])

        excerpt_b = memory.excerpt(tree, b.node_id)
        self.assertIn("branch-A finding", excerpt_b)
        self.assertIn("branch-A-B pattern", excerpt_b)
        self.assertNotIn("branch-C finding", excerpt_b)

        excerpt_c = memory.excerpt(tree, c.node_id)
        self.assertIn("branch-C finding", excerpt_c)
        self.assertNotIn("branch-A finding", excerpt_c)


class SearchMemoryRootSeedTest(unittest.TestCase):
    def test_root_seed_is_visible_to_all_branches(self) -> None:
        memory = SearchMemory()
        memory.add_root("Prior-run memory: use a verified tiled transfer.")
        tree = SearchTree()
        child = tree.add_node(
            parent_id=tree.root.node_id,
            status=SUCCESS,
            generation_mode=INITIAL,
        )
        self.assertIn(
            "verified tiled transfer", memory.excerpt(tree, tree.root.node_id)
        )
        self.assertIn("verified tiled transfer", memory.excerpt(tree, child.node_id))

class PlanningGateTest(unittest.TestCase):
    def test_debug_repairs_inherit_the_parent_plan_without_a_planner_call(self):
        planner = FakePlanner(initial=fallback_initial_plans(1))
        programmer = FakeProgrammer(seed=SEED)
        evaluator = SequenceEvaluator(
            [
                EvaluationResult(status=INCORRECT, message="case 1 mismatch"),
                EvaluationResult(status=SUCCESS, speedup=1.0),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(
                Path(tmp) / "run",
                programmer=programmer,
                evaluator=evaluator,
                planner=planner,
                config=local_config(max_search_steps=2, candidates_per_iteration=1),
            )
            controller.run_search()
            initial = controller.tree.children_of(controller.tree.root)[0]
            repairs = controller.tree.children_of(initial)
            self.assertEqual(len(repairs), 1)
            self.assertEqual(repairs[0].generation_mode, DEBUG)
            self.assertEqual(repairs[0].plan_id, initial.plan_id)
            self.assertEqual(repairs[0].architecture_family, initial.architecture_family)
            request = programmer.requests[-1]
            self.assertEqual(request.generation_mode, DEBUG)
            self.assertEqual(request.extra["plan_id"], initial.plan_id)
            self.assertEqual(request.extra["plan"]["phase"], INITIAL)
            self.assertEqual(request.feedback, initial.evaluation_message)
            self.assertEqual(planner.calls, 1)  # initial planning only

    def test_expired_budget_uses_fallback_and_records_error(self):
        planner = FakePlanner()
        controller = MctsController(
            config=local_config(),
            programmer=FakeProgrammer(seed=SEED),
            evaluator=FakeEvaluator(),
            planner=planner,
        )
        parent = controller.tree.add_node(
            parent_id=controller.tree.root.node_id,
            status=SUCCESS,
            generation_mode=INITIAL,
            source_sha256="a" * 64,
            speedup=1.2,
        )
        controller._sources[parent.source_sha256] = b"parent source"
        controller.budget.stop("expired")
        batch = controller._planning_batch_for(parent, 1)
        self.assertTrue(batch["fallback"])
        self.assertIn(
            "task budget expired before optimization planning",
            batch["planner_error"],
        )
        self.assertEqual(len(batch["plans"]), 1)
        self.assertTrue(batch["plans"][0]["is_fallback"])
        self.assertTrue(batch["plans"][0]["bottleneck_is_inference"])
        self.assertEqual(planner.calls, 0)
        event = controller.event_log.events[-1]
        self.assertEqual(event.kind, "plan_batch_ready")
        self.assertTrue(event.payload["fallback"])
        self.assertIn("task budget expired", event.payload["planner_error"])


class LLMDeterminismTest(unittest.TestCase):
    """Planner output must never alter reward or selection."""

    def test_planner_and_memory_match_the_fallback_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            baseline, base_report, _ = full_run(tmp / "x", "base")
            full, full_report, _ = full_run(
                tmp / "y",
                "full",
                planner=FakePlanner(),
                memory_agent=DeterministicMemoryAgent(),
            )
            self.assertEqual(report_tuple(base_report), report_tuple(full_report))
            self.assertEqual(tree_digest(baseline.tree), tree_digest(full.tree))


class BranchScopedFeedbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mcts-fb-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_feedback_and_excerpt_are_branch_scoped(self) -> None:
        """Direct checks of the controller's request-curation helpers."""
        controller = MctsController(
            config=local_config(),
            programmer=FakeProgrammer(seed=SEED),
            evaluator=FakeEvaluator(),
            planner=None,
            memory_agent=DeterministicMemoryAgent(),
        )
        tree = controller.tree
        root_id = tree.root.node_id
        failed = tree.add_node(
            parent_id=root_id,
            status="COMPILE_ERROR",
            generation_mode=INITIAL,
        )
        failed.evaluation_message = "undefined symbol 'tiled_copy'"
        success = tree.add_node(
            parent_id=root_id,
            status=SUCCESS,
            generation_mode=INITIAL,
            source_sha256="f" * 64,
        )
        child = tree.add_node(
            parent_id=success.node_id,
            status=SUCCESS,
            generation_mode=OPTIMIZE,
            source_sha256="e" * 64,
        )
        sibling = tree.add_node(
            parent_id=root_id,
            status=SUCCESS,
            generation_mode=INITIAL,
            source_sha256="d" * 64,
        )

        # DEBUG feedback is the parent's evaluator verdict plus compiler
        # diagnostics; optimize feedback is empty (the assigned plan is passed
        # separately); initial mode carries no feedback.
        controller._compile_logs[failed.node_id] = "kernel.cpp:3: error: bad API"
        debug_feedback = controller._feedback_for(failed, DEBUG)
        self.assertIn("undefined symbol 'tiled_copy'", debug_feedback)
        self.assertIn("bad API", debug_feedback)
        self.assertEqual(controller._feedback_for(success, OPTIMIZE), "")
        self.assertEqual(controller._feedback_for(tree.root, INITIAL), "")

        optimizer_plan = fallback_optimization_plan(
            family_id=success.architecture_family or "family",
            target_cases=(1,),
        ).with_plan_id("plan-000009")
        initial_plan = fallback_initial_plans(1)[0].with_plan_id("plan-000001")

        # Memory entries on three branches; excerpts stay branch-local.
        controller._record_memory(
            1,
            {
                "node_id": success.node_id,
                "status": SUCCESS,
                "generation_mode": INITIAL,
                "speedup": 1.2,
                "strategy_summary": "baseline",
                "architecture_family": initial_plan.family_id,
                "source_sha256": success.source_sha256,
            },
            initial_plan.to_dict(),
        )
        controller._record_memory(
            2,
            {
                "node_id": child.node_id,
                "status": SUCCESS,
                "generation_mode": OPTIMIZE,
                "speedup": 1.4,
                "strategy_summary": "tiled",
                "architecture_family": optimizer_plan.family_id,
                "source_sha256": child.source_sha256,
            },
            optimizer_plan.to_dict(),
        )
        controller._record_memory(
            3,
            {
                "node_id": sibling.node_id,
                "status": SUCCESS,
                "generation_mode": INITIAL,
                "speedup": 1.1,
                "strategy_summary": "other-branch",
                "architecture_family": initial_plan.family_id,
                "source_sha256": sibling.source_sha256,
            },
            initial_plan.to_dict(),
        )
        excerpt = controller._memory_excerpt(child)
        self.assertIn("baseline", excerpt)
        self.assertIn("tiled", excerpt)
        self.assertNotIn("other-branch", excerpt)

    def test_requests_receive_plan_and_branch_scoped_context(self):
        programmer = FakeProgrammer(seed=SEED)
        controller, report, _ = full_run(
            self.tmp,
            "feedback",
            programmer=programmer,
            memory_agent=DeterministicMemoryAgent(),
            config=local_config(max_search_steps=8),
        )
        self.assertEqual(programmer.requests[0].generation_mode, "initial")
        self.assertEqual(programmer.requests[0].feedback, "")
        self.assertEqual(programmer.requests[0].memory_excerpt, "")
        for request in programmer.requests:
            # Every expansion carries exactly one assigned plan; the removed
            # parent-expansion-index / architecture-brief context is gone.
            self.assertIn("plan", request.extra)
            self.assertIn("plan_id", request.extra)
            self.assertEqual(
                request.extra["plan_id"], request.extra["plan"]["plan_id"]
            )
            self.assertNotIn("parent_expansion_index", request.extra)
            self.assertNotIn("architecture_brief", request.extra)

        # Debug feedback (whenever a failed parent gets expanded) is the
        # parent's evaluator verdict.
        for request in programmer.requests:
            if request.generation_mode != DEBUG:
                continue
            parent = controller.tree.get(request.parent_node_id)
            self.assertEqual(request.feedback, parent.evaluation_message)

        # Memory excerpts contain only entries from the parent's branch.
        entries_by_node = {}
        for entry in controller.search_memory.entries:
            entries_by_node.setdefault(entry.node_id, set()).add(entry.text)
        saw_excerpt = False
        for request in programmer.requests:
            if not request.memory_excerpt:
                continue
            saw_excerpt = True
            branch_ids = set()
            current = controller.tree.get(request.parent_node_id)
            while current is not None:
                branch_ids.add(current.node_id)
                current = (
                    controller.tree.get(current.parent_id)
                    if current.parent_id
                    else None
                )
            allowed = set()
            for node_id in branch_ids:
                allowed |= entries_by_node.get(node_id, set())
            for line in request.memory_excerpt.splitlines():
                text = line.split("] ", 1)[-1]
                self.assertIn(text, allowed)
        self.assertTrue(saw_excerpt)

        # Deterministic-agent entries cover the outcome-driven kinds.
        kinds = {entry.kind for entry in controller.search_memory.entries}
        self.assertIn("search_findings", kinds)
        self.assertIn("successful_patterns", kinds)
        self.assertIn("learnings", kinds)

    def test_failing_memory_agent_never_stops_search(self) -> None:
        class BrokenMemoryAgent:
            def propose(self, context):
                raise RuntimeError("memory store offline")

        controller, report, _ = full_run(
            self.tmp, "broken-memory", memory_agent=BrokenMemoryAgent()
        )
        self.assertEqual(len(controller.search_memory), 0)
        self.assertGreater(report.total_nodes, 0)


class MemoryCrashResumeTest(unittest.TestCase):
    ITERATIONS = 6

    def test_node_publication_observer_runs_after_durable_commit_and_is_advisory(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = build_mcts_controller(Path(tmp), config=local_config(max_search_steps=1))
            committed = []

            def publish():
                checkpoint = controller.store.load_checkpoint()
                committed.extend(n["node_id"] for n in checkpoint["nodes"] if n["status"] != "ROOT")
                raise OSError("memory endpoint unavailable")

            controller.node_committed = publish
            controller.run_search()
            self.assertEqual(committed, ["node-000001"])
            self.assertEqual(len(list(controller.tree.nodes())), 2)

    def _config(self):
        return local_config(max_search_steps=self.ITERATIONS)

    def test_crash_resume_with_fallback_plans_and_memory_is_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            reference_controller, reference, reference_dir = full_run(
                tmp,
                "ref",
                memory_agent=DeterministicMemoryAgent(),
                config=self._config(),
            )
            reference_events = (reference_dir / "events.jsonl").read_bytes()
            reference_memory = reference_controller.search_memory.to_list()
            self.assertTrue(reference_memory)
            event_count = len(reference_events.splitlines())
            self.assertGreater(event_count, 0)

            for sequence in range(1, event_count + 1):
                for mode in ("before", "after"):
                    crash_dir = tmp / f"crash-{sequence}-{mode}"
                    crashing = CrashingController(
                        crash_sequence=sequence,
                        crash_mode=mode,
                        config=self._config(),
                        programmer=FakeProgrammer(seed=SEED),
                        evaluator=FakeEvaluator(),
                        store=RunStore(crash_dir),
                        memory_agent=DeterministicMemoryAgent(),
                    )
                    with self.assertRaises(SimulatedCrash):
                        crashing.run_search()
                    resumed = build_mcts_controller(
                        crash_dir,
                        memory_agent=DeterministicMemoryAgent(),
                        config=self._config(),
                    )
                    resumed_report = resumed.run_search()
                    self.assertEqual(
                        report_tuple(reference),
                        report_tuple(resumed_report),
                        f"report mismatch at event {sequence} ({mode})",
                    )
                    self.assertEqual(
                        tree_digest(reference_controller.tree),
                        tree_digest(resumed.tree),
                        f"tree mismatch at event {sequence} ({mode})",
                    )
                    self.assertEqual(
                        reference_events,
                        (crash_dir / "events.jsonl").read_bytes(),
                        f"event log mismatch at event {sequence} ({mode})",
                    )
                    self.assertEqual(
                        reference_memory,
                        resumed.search_memory.to_list(),
                        f"search memory mismatch at event {sequence} ({mode})",
                    )

    def test_finished_run_restore_keeps_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            controller, report, run_dir = full_run(
                Path(tmp),
                "finished",
                memory_agent=DeterministicMemoryAgent(),
                config=self._config(),
            )
            checkpoint = RunStore(run_dir).load_checkpoint()
            self.assertEqual(checkpoint["memory"], controller.search_memory.to_list())
            # The removed profiler map is no longer persisted.
            self.assertNotIn("profiles", checkpoint)

            restored = build_mcts_controller(
                run_dir,
                memory_agent=DeterministicMemoryAgent(),
                config=self._config(),
            )
            second = restored.run_search()
            self.assertEqual(report_tuple(report), report_tuple(second))
            self.assertEqual(
                controller.search_memory.to_list(),
                restored.search_memory.to_list(),
            )


class RecallAuditUnitTest(unittest.TestCase):
    def test_programmer_recall_projects_only_ancestor_branch_memory(self):
        tree = SearchTree()
        root = tree.root
        parent = tree.add_node(
            parent_id=root.node_id, status=SUCCESS, generation_mode=INITIAL
        )
        child = tree.add_node(
            parent_id=parent.node_id, status=SUCCESS, generation_mode=OPTIMIZE
        )
        sibling = tree.add_node(
            parent_id=root.node_id, status=SUCCESS, generation_mode=INITIAL
        )
        memory = SearchMemory()
        memory.add(1, root.node_id, "learnings", "root lesson")
        memory.add(2, parent.node_id, "learnings", "parent lesson")
        memory.add(3, child.node_id, "search_findings", "branch finding")
        memory.add(4, sibling.node_id, "learnings", "sibling lesson")

        service = MemoryService(search_memory=memory)
        result = service.programmer_recall(
            RecallQuery(
                role="programmer",
                phase="optimize",
                operator="Op",
                hardware="910b2",
            ),
            tree,
            child.node_id,
        )
        excerpt = memory.excerpt(tree, child.node_id)
        self.assertEqual(result["text"], excerpt)
        self.assertEqual(result["source"], "search_memory")
        self.assertEqual(result["search_memory_excerpt"], excerpt)
        self.assertEqual(result["records"], [])
        self.assertEqual(
            result["text_sha256"],
            hashlib.sha256(result["text"].encode("utf-8")).hexdigest(),
        )
        self.assertIn("root lesson", result["text"])
        self.assertIn("parent lesson", result["text"])
        self.assertIn("branch finding", result["text"])
        self.assertNotIn("sibling lesson", result["text"])
        self.assertNotIn("reme", result)

    def test_absent_run_facts_do_not_invent_shared_recall(self):
        tree = SearchTree()
        child = tree.add_node(parent_id=tree.root.node_id, status=SUCCESS,
                              generation_mode="INITIAL")
        service = MemoryService(search_memory=SearchMemory())
        result = service.programmer_recall(
            RecallQuery(role="programmer", phase="debug", operator="Op",
                        hardware="910b2"),
            tree, child.node_id,
        )
        self.assertEqual(result, {})


if __name__ == "__main__":
    unittest.main()
