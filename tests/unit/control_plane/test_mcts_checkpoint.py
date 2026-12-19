"""Event log, checkpoint, CAS artifacts and crash resume for the unified planner.

Acceptance gates:

* a clean run persists the unified planner state (initial architecture plans,
  the assigned plan registry/sequence, optimization planning batches and the
  planner call counter) and restores it on resume;
* a completed planning batch is reused after resume instead of being planned
  again;
* a run killed right around *any* critical event resumes into a result
  bit-identical to a clean run (replayed assignment events apply exactly
  once); an interrupted planner invocation is the one deliberate exception:
  it is retried and stays charged;
* checkpoints from the pre-planner protocol are rejected with an explicit
  "new run directory" error;
* a torn trailing event line is repaired, and resuming twice is idempotent.

Run from the repository root:

    .venv/bin/python -m unittest tests.unit.control_plane.test_mcts_checkpoint -v
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from control_plane.controllers.mcts.controller import (
    STOP_INFRA_LIMIT,
    SearchReport,
    MctsController,
)
from control_plane.persistence.run_store import (
    STATUS_ABORTED,
    STATUS_COMPLETED,
    RunStore,
)
from control_plane.contracts.planning import fallback_initial_plans
from control_plane.persistence import events as event_kinds
from control_plane.contracts.evidence import EvaluationResult
from tests.support.mcts_fakes.fake_evaluator import FakeEvaluator
from tests.support.mcts_fakes.fake_programmer import FakeProgrammer

from tests.support.mcts_checkpoint import (
    SEED,
    CrashingController,
    FakePlanner,
    SimulatedCrash,
    build_mcts_controller,
    make_config,
    report_tuple,
    tree_digest,
)


class RunArtifactTests(unittest.TestCase):
    def test_clean_run_artifact_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-clean"
            controller = build_mcts_controller(run_dir)
            report = controller.run_search()
            store = RunStore(run_dir)
            self.assertTrue(store.meta_path.exists())
            self.assertTrue(store.events_path.exists())
            self.assertTrue(store.checkpoint_path.exists())
            meta = store.load_run_meta()
            self.assertEqual(meta["status"], STATUS_COMPLETED)
            self.assertEqual(
                report_tuple(report), report_tuple(SearchReport(**meta["report"]))
            )
            checkpoint = store.load_checkpoint()
            self.assertEqual(checkpoint["event_sequence"], len(store.load_events()))
            # CHECKPOINT_SCHEMA_VERSION = 2: the unified planner contract.
            self.assertEqual(checkpoint["schema_version"], 3)
            # CAS provenance: every sourced node round-trips through the store.
            sourced = [node for node in controller.tree.nodes() if node.source_sha256]
            self.assertTrue(sourced)
            for node in sourced:
                blob = store.load_source(node.source_sha256)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), node.source_sha256)
                self.assertEqual(
                    node.artifact_ref, store.source_ref(node.source_sha256)
                )

    def test_fresh_store_matches_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reference_dir = Path(tmp) / "ref"
            reference_controller = build_mcts_controller(reference_dir)
            reference = reference_controller.run_search()
            fresh_dir = Path(tmp) / "fresh"
            fresh_controller = build_mcts_controller(fresh_dir)
            fresh_report = fresh_controller.run_search()
            self.assertEqual(report_tuple(reference), report_tuple(fresh_report))
            self.assertEqual(
                tree_digest(reference_controller.tree),
                tree_digest(fresh_controller.tree),
            )
            self.assertEqual(
                (reference_dir / "events.jsonl").read_bytes(),
                (fresh_dir / "events.jsonl").read_bytes(),
            )


class PlannerStateCheckpointTests(unittest.TestCase):
    """The checkpoint is authoritative for the unified-planner state."""

    def _run(self, run_dir, planner, config=None):
        controller = build_mcts_controller(run_dir, planner=planner, config=config)
        report = controller.run_search()
        return controller, report

    def test_checkpoint_roundtrips_plans_batches_and_node_plan_fields(self) -> None:
        planner = FakePlanner(
            initial=fallback_initial_plans(1), optimize_plan_count=2
        )
        config = make_config(max_search_steps=3, candidates_per_iteration=2)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            controller, _ = self._run(run_dir, planner, config)
            self.assertEqual(planner.calls, 3)  # initial + two optimization batches

            checkpoint = RunStore(run_dir).load_checkpoint()
            self.assertEqual(checkpoint["schema_version"], 3)
            self.assertEqual(len(checkpoint["initial_plans"]), 1)
            self.assertEqual(checkpoint["initial_plans"][0]["plan_id"], "plan-000001")
            component = checkpoint["component_state"]["planner"]
            self.assertEqual(component, {"calls": 3})
            initial_visibility = [
                node
                for node in controller.tree.nodes()
                if node.parent_id == controller.tree.root.node_id
            ]
            self.assertEqual(controller.tree.root.initial_plan_count, 1)
            self.assertEqual(len(initial_visibility), 1)
            self.assertEqual(initial_visibility[0].plan_id, "plan-000001")
            # One optimization batch per planning iteration, two plans each.
            batches = checkpoint["plan_batches"]
            self.assertEqual(len(batches), 1)
            batch = next(iter(batches.values()))
            self.assertEqual(batch["available_plans"], 2)
            self.assertEqual(len(batch["plans"]), 2)
            self.assertEqual(batch["profile"]["status"], "disabled")
            self.assertEqual(batch["planner_error"], "")
            self.assertFalse(batch["fallback"])
            # Every evaluated node carries its assigned plan and the advisory
            # source-location alignment record; plan ids are unique per slot.
            optimized = [
                node
                for node in controller.tree.nodes()
                if not node.is_root and node.depth > 1
            ]
            self.assertEqual(len(optimized), 4)
            self.assertEqual(
                len({node.plan_id for node in optimized}), 4, "plan ids are unique"
            )
            registry_ids = set(checkpoint["plans"])
            for node in optimized:
                self.assertIn(node.plan_id, registry_ids)
                self.assertIsInstance(node.plan_alignment, dict)
                self.assertEqual(
                    checkpoint["plans"][node.plan_id]["plan_id"], node.plan_id
                )

            # Resume restores the identical planner state, including the
            # charged planner call counter, without another planner session.
            fresh_planner = FakePlanner(
                initial=fallback_initial_plans(1), optimize_plan_count=2
            )
            resumed = build_mcts_controller(run_dir, planner=fresh_planner, config=config)
            resumed._restore()
            self.assertEqual(fresh_planner.requests, [])
            self.assertEqual(fresh_planner.calls, 3)
            self.assertEqual(resumed.planner_calls, 3)
            self.assertEqual(
                [plan.plan_id for plan in resumed.initial_plans], ["plan-000001"]
            )
            self.assertEqual(set(resumed.plan_registry), registry_ids)
            self.assertEqual(
                {
                    parent_id: len(batch["plans"])
                    for parent_id, batch in resumed.plan_batches.items()
                },
                {parent_id: len(batch["plans"]) for parent_id, batch in batches.items()},
            )
            self.assertEqual(
                tree_digest(controller.tree), tree_digest(resumed.tree)
            )

    def test_completed_planning_batch_is_reused_without_replanning(self) -> None:
        """A crash mid-batch resumes into the same plans, not a new batch."""
        planner = FakePlanner(
            initial=fallback_initial_plans(1), optimize_plan_count=2
        )
        config = make_config(max_search_steps=3, candidates_per_iteration=2)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            reference_controller, reference = self._run(run_dir, planner, config)
            reference_events = (run_dir / "events.jsonl").read_bytes()
            self.assertEqual(planner.calls, 3)
            # Crash after the checkpoint of the first optimize candidate of the
            # first optimization batch: one batch slot remains.
            optimize_attached = [
                event
                for event in RunStore(run_dir).load_events()
                if event["kind"] == event_kinds.NODE_ATTACHED
                and event["payload"]["node"]["generation_mode"] == "optimize"
            ]
            self.assertEqual(len(optimize_attached), 4)
            crash_sequence = optimize_attached[0]["sequence"]

            crash_dir = Path(tmp) / "crash"
            resumed_planner = FakePlanner(
                initial=fallback_initial_plans(1), optimize_plan_count=2
            )
            crashing = CrashingController(
                crash_sequence=crash_sequence,
                crash_mode="after",
                config=config,
                programmer=FakeProgrammer(seed=SEED),
                evaluator=FakeEvaluator(),
                store=RunStore(crash_dir),
                planner=resumed_planner,
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()
            # The crashed run consumed initial planning and the first batch.
            self.assertEqual(resumed_planner.calls, 2)

            resumed = build_mcts_controller(crash_dir, planner=resumed_planner, config=config)
            resumed_report = resumed.run_search()
            self.assertEqual(report_tuple(reference), report_tuple(resumed_report))
            self.assertEqual(
                tree_digest(reference_controller.tree), tree_digest(resumed.tree)
            )
            self.assertEqual(
                reference_events, (crash_dir / "events.jsonl").read_bytes()
            )
            # Only the still-unplanned second batch spent a planner session;
            # the replayed batch plans were reused.
            self.assertEqual(resumed_planner.calls, 3)

    def test_interrupted_planner_invocation_stays_charged_on_resume(self) -> None:
        """A crash after planner accounting but before its event is retried."""
        config = make_config(max_search_steps=2, candidates_per_iteration=1)
        with tempfile.TemporaryDirectory() as tmp:
            reference_dir = Path(tmp) / "ref"
            reference_planner = FakePlanner(
                initial=fallback_initial_plans(1), emit_planning_start=True
            )
            build_mcts_controller(reference_dir, planner=reference_planner, config=config).run_search()
            planning_starts = [
                event
                for event in RunStore(reference_dir).load_events()
                if event["kind"] == event_kinds.PLANNING_START
            ]
            # Initial planning plus one optimization planning session.
            self.assertEqual(len(planning_starts), 2)
            reference_calls = reference_planner.calls
            crash_sequence = planning_starts[-1]["sequence"]

            run_dir = Path(tmp) / "run"
            crashing = CrashingController(
                crash_sequence=crash_sequence,
                crash_mode="before",
                config=config,
                programmer=FakeProgrammer(seed=SEED),
                evaluator=FakeEvaluator(),
                store=RunStore(run_dir),
                planner=FakePlanner(
                    initial=fallback_initial_plans(1), emit_planning_start=True
                ),
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()
            crashed_events = RunStore(run_dir).load_events()
            self.assertEqual(crashed_events[-1]["kind"], event_kinds.PLANNING_START)
            # The event carries the already-charged planner counter, so replay
            # restores it even though the process died before the checkpoint.
            self.assertEqual(
                crashed_events[-1]["payload"]["planner_state"], {"calls": 2}
            )

            resumed_planner = FakePlanner(
                initial=fallback_initial_plans(1), emit_planning_start=True
            )
            resumed = build_mcts_controller(run_dir, planner=resumed_planner, config=config)
            resumed._restore()
            self.assertEqual(resumed_planner.calls, 2)
            report = resumed.run_search()
            # Restored charge + one retried invocation; the search completes.
            self.assertEqual(resumed_planner.calls, 3)
            self.assertEqual(report.planner_calls, 3)
            self.assertGreater(report.total_nodes, 1)
            self.assertEqual(reference_calls, 2)

    def test_old_checkpoint_schema_is_rejected_with_new_run_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            (run_dir / "checkpoints").mkdir(parents=True)
            (run_dir / "checkpoints" / "latest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "event_sequence": 0,
                        "iteration": 1,
                        "next_attempt": 0,
                        "generation_attempts": 0,
                        "infrastructure_failures": 0,
                        "nodes": [],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "new run directory"):
                build_mcts_controller(run_dir).run_search()


class CrashResumeTests(unittest.TestCase):
    def test_compile_feedback_survives_event_checkpoint_crash_window(self) -> None:
        class CompileFailure:
            def evaluate(self, submission):
                return EvaluationResult(
                    status="COMPILE_ERROR",
                    message="official compilation failed",
                    details={"compile_log_excerpt": "kernel.cpp:7: error: bad API"},
                )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "compile-replay"
            config = replace(make_config(), max_search_steps=1)
            crashing = CrashingController(
                crash_sequence=3,  # plan_batch_ready, iteration_start, node_attached
                crash_mode="before",
                config=config,
                programmer=FakeProgrammer(seed=SEED),
                evaluator=CompileFailure(),
                store=RunStore(run_dir),
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()

            resumed = MctsController(
                config=config,
                programmer=FakeProgrammer(seed=SEED),
                evaluator=CompileFailure(),
                store=RunStore(run_dir),
            )
            resumed._restore()
            compile_nodes = [
                node for node in resumed.tree.nodes() if node.status == "COMPILE_ERROR"
            ]
            self.assertEqual(len(compile_nodes), 1)
            self.assertIn("bad API", resumed._compile_logs[compile_nodes[0].node_id])

    def _run_crash_scenarios(self, tmp, evaluator_factory=None, planner_factory=None):
        """Crash around every critical event and verify exact recovery."""
        reference_dir = Path(tmp) / "ref"
        reference_planner = planner_factory() if planner_factory else FakePlanner()
        reference_controller = build_mcts_controller(
            reference_dir,
            planner=reference_planner,
            evaluator=evaluator_factory() if evaluator_factory else None,
        )
        reference = reference_controller.run_search()
        reference_events = (reference_dir / "events.jsonl").read_bytes()
        reference_kinds = [
            event["kind"] for event in RunStore(reference_dir).load_events()
        ]
        reference_digest = tree_digest(reference_controller.tree)
        reference_planner_calls = reference_planner.calls
        event_count = len(reference_events.splitlines())
        self.assertGreater(event_count, 0)
        self.assertIn(event_kinds.PLAN_BATCH_READY, reference_kinds)
        if planner_factory is not None:
            self.assertIn(event_kinds.PLANNING_START, reference_kinds)

        for sequence in range(1, event_count + 1):
            kind = reference_kinds[sequence - 1]
            interrupted_planning = kind == event_kinds.PLANNING_START
            for mode in ("before", "after"):
                crash_dir = Path(tmp) / f"crash-{sequence}-{mode}"
                planner = planner_factory() if planner_factory else FakePlanner()
                crashing = CrashingController(
                    crash_sequence=sequence,
                    crash_mode=mode,
                    config=make_config(),
                    programmer=FakeProgrammer(seed=SEED),
                    evaluator=evaluator_factory()
                    if evaluator_factory
                    else FakeEvaluator(),
                    store=RunStore(crash_dir),
                    planner=planner,
                )
                with self.assertRaises(SimulatedCrash):
                    crashing.run_search()
                resumed_planner = planner_factory() if planner_factory else FakePlanner()
                resumed = build_mcts_controller(
                    crash_dir,
                    planner=resumed_planner,
                    evaluator=evaluator_factory() if evaluator_factory else None,
                )
                resumed_report = resumed.run_search()
                self.assertEqual(
                    report_tuple(reference),
                    report_tuple(resumed_report),
                    f"report mismatch at event {sequence} ({mode})",
                )
                self.assertEqual(
                    reference_digest,
                    tree_digest(resumed.tree),
                    f"tree mismatch at event {sequence} ({mode})",
                )
                if interrupted_planning:
                    # An interrupted planner invocation may be retried, which
                    # appends another planning_start; every other event must
                    # replay exactly once and the run must still complete.
                    continue
                self.assertEqual(
                    reference_events,
                    (crash_dir / "events.jsonl").read_bytes(),
                    f"event log mismatch at event {sequence} ({mode})",
                )
                self.assertEqual(
                    resumed_planner.calls,
                    reference_planner_calls,
                    f"planner accounting mismatch at event {sequence} ({mode})",
                )
                meta = RunStore(crash_dir).load_run_meta()
                self.assertIn(meta["status"], (STATUS_COMPLETED, STATUS_ABORTED))
        return reference

    def test_recovery_after_every_critical_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reference = self._run_crash_scenarios(
                tmp, planner_factory=lambda: FakePlanner(
                    emit_planning_start=True, optimize_plan_count=2
                )
            )
            # Planning batches and planner calls were actually exercised.
            self.assertGreater(reference.total_nodes, 0)

    def test_recovery_with_infrastructure_abort(self) -> None:
        class AlwaysInfra:
            def evaluate(self, submission):
                return EvaluationResult.infra_error("device lost")

        with tempfile.TemporaryDirectory() as tmp:
            reference = self._run_crash_scenarios(tmp, evaluator_factory=AlwaysInfra)
            self.assertEqual(reference.stop_reason, STOP_INFRA_LIMIT)
            self.assertEqual(reference.total_nodes, 0)

    def test_torn_trailing_event_line_is_repaired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reference_dir = Path(tmp) / "ref"
            reference_controller = build_mcts_controller(reference_dir)
            reference = reference_controller.run_search()
            crash_dir = Path(tmp) / "torn"
            crashing = CrashingController(
                crash_sequence=3,
                crash_mode="before",
                config=make_config(),
                programmer=FakeProgrammer(seed=SEED),
                evaluator=FakeEvaluator(),
                store=RunStore(crash_dir),
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()
            with (crash_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write('{"sequence": 4, "kind": "node_attache')
            resumed = build_mcts_controller(crash_dir)
            resumed_report = resumed.run_search()
            self.assertEqual(report_tuple(reference), report_tuple(resumed_report))
            self.assertEqual(
                (reference_dir / "events.jsonl").read_bytes(),
                (crash_dir / "events.jsonl").read_bytes(),
            )

    def test_resume_twice_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            crash_dir = Path(tmp) / "double"
            crashing = CrashingController(
                crash_sequence=4,
                crash_mode="before",
                config=make_config(),
                programmer=FakeProgrammer(seed=SEED),
                evaluator=FakeEvaluator(),
                store=RunStore(crash_dir),
            )
            with self.assertRaises(SimulatedCrash):
                crashing.run_search()
            first = build_mcts_controller(crash_dir).run_search()
            events_after_first = (crash_dir / "events.jsonl").read_bytes()
            second = build_mcts_controller(crash_dir).run_search()
            third = build_mcts_controller(crash_dir).run_search()
            self.assertEqual(report_tuple(first), report_tuple(second))
            self.assertEqual(report_tuple(first), report_tuple(third))
            self.assertEqual(events_after_first, (crash_dir / "events.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
