"""Targeted unit tests for the refactored control plane architecture.

Covers:
- Configuration resolution, defaults and hashing (FR-01)
- SourceStore CAS immutability and evidence identity (INV-02, INV-04)
- Workspace material identity and source packaging (INV-05)
- Contract semantics and status classification (INV-01, INV-03)
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from control_plane.configuration import (
    ResolvedConfig,
    load_and_resolve_config,
    load_config,
    run_budget_seconds,
)
from control_plane.contracts.candidate import (
    CandidateOutput,
    CandidateRequest,
    CandidateSubmission,
    INITIAL,
)
from control_plane.contracts.evidence import (
    CORRECT_PERF_PARTIAL,
    PARTIAL_STATUSES,
    EvaluationResult,
    SUCCESS,
    COMPILE_ERROR,
    INFRASTRUCTURE_ERROR,
    is_failed,
)
from control_plane.contracts.run import StopReason
from control_plane.persistence.source_store import SourceStore


class TestConfiguration(unittest.TestCase):
    def test_load_example_and_hash(self) -> None:
        example_path = Path("control_plane/config/experiment.json.example")
        with self.subTest("example config resolves with identity defaults"):
            self.assertTrue(example_path.exists())
            cfg = load_and_resolve_config(example_path, condition="full")
            self.assertIsInstance(cfg, ResolvedConfig)
            self.assertIsInstance(cfg.config_hash, str)
            self.assertEqual(len(cfg.config_hash), 64)
            self.assertEqual(cfg.controller_kind, "mcts")
            self.assertEqual(cfg.condition, "full")
            self.assertEqual(cfg.backend, "codex")
            self.assertIn("programmer", cfg.roles)
            self.assertEqual(cfg.roles["programmer"].get("backend"), "main")
        with self.subTest("config hash is deterministic"):
            cfg1 = load_and_resolve_config(example_path, condition="full")
            cfg2 = load_and_resolve_config(example_path, condition="full")
            self.assertEqual(cfg1.config_hash, cfg2.config_hash)

    def test_run_budget_default_is_the_canonical_six_hours(self) -> None:
        self.assertEqual(run_budget_seconds({}), 21600.0)
        self.assertEqual(run_budget_seconds({"run_budget_seconds": 0}), 0.0)

    def test_validation_error_on_invalid_controller(self) -> None:
        raw = load_config(Path("control_plane/config/experiment.json.example"))
        raw["controller"] = {"kind": "unsupported_controller"}
        with self.assertRaises(ValueError) as ctx:
            ResolvedConfig.resolve(raw, condition="full")
        self.assertIn("unsupported controller kind", str(ctx.exception))


class TestSourceStore(unittest.TestCase):
    def test_cas_put_get_and_immutability(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SourceStore(Path(tmpdir))
            data1 = b"void kernel_v1() {}"
            digest1 = store.put(data1)

            self.assertIsInstance(digest1, str)
            self.assertEqual(len(digest1), 64)
            self.assertTrue(store.contains(digest1))
            self.assertEqual(store.get(digest1), data1)

            # Different content produces distinct digest (INV-02)
            data2 = b"void kernel_v2() {}"
            digest2 = store.put(data2)
            self.assertNotEqual(digest1, digest2)
            self.assertEqual(store.get(digest2), data2)

            # Re-storing identical content is idempotent
            self.assertEqual(store.put(data1), digest1)


class TestContractsAndStatus(unittest.TestCase):
    def test_candidate_contracts(self) -> None:
        with self.subTest("request output and submission identity"):
            req = CandidateRequest(
                generation_mode=INITIAL,
                parent_node_id="ROOT",
                parent_status=SUCCESS,
            )
            self.assertEqual(req.generation_mode, INITIAL)

            out = CandidateOutput(
                source=b"kernel_bytes",
                strategy_summary="initial vector kernel",
                session_id="sess_123",
            )
            self.assertTrue(out.ok)
            self.assertEqual(len(out.source_sha256), 64)

            sub = CandidateSubmission(
                source_sha256=out.source_sha256,
                source=b"kernel_bytes",
                generation_mode=INITIAL,
                parent_node_id="ROOT",
            )
            self.assertEqual(sub.source_sha256, out.source_sha256)

        with self.subTest("delivery metadata is preserved"):
            output = CandidateOutput(
                source=b"kernel()",
                change_intent={"deviations": [{"reason": "tail case"}]},
                failure_kind="timeout",
                session_id="sess-1",
            )
            self.assertEqual(output.change_intent["deviations"][0]["reason"], "tail case")
            self.assertEqual(output.failure_kind, "timeout")
            self.assertEqual(output.session_id, "sess-1")

    def test_evidence_contracts_and_fault_classification(self) -> None:
        # INV-01, INV-03: classify status and fault correctly
        ev_success = EvaluationResult(
            status=SUCCESS,
            speedup=1.2,
        )
        self.assertFalse(is_failed(ev_success.status))

        ev_compile = EvaluationResult(
            status=COMPILE_ERROR,
            message="syntax error",
        )
        self.assertTrue(is_failed(ev_compile.status))
        self.assertFalse(ev_compile.infrastructure)

        ev_infra = EvaluationResult(
            status=COMPILE_ERROR,
            infrastructure=True,
            message="device reset",
        )
        self.assertEqual(ev_infra.status, INFRASTRUCTURE_ERROR)
        self.assertTrue(ev_infra.infrastructure)


class TestSingleSourceContracts(unittest.TestCase):
    """Guards for the contracts consolidation (INV-01/INV-03).

    These assert the develop-side capability (partial performance evidence) is
    represented by the shared contracts and not silently dropped by the
    merge/refactor.
    """

    def test_partial_performance_evidence_is_not_success_or_failure(self) -> None:
        partial = EvaluationResult(
            status=CORRECT_PERF_PARTIAL,
            performance_status="performance_early_stop",
            observed_cases=({"case_number": 1, "elapsed_us": 120},),
        )
        self.assertIn(partial.status, PARTIAL_STATUSES)
        self.assertFalse(partial.passed)
        self.assertFalse(is_failed(partial.status))
        self.assertIsNone(partial.speedup)
        self.assertEqual(partial.performance_status, "performance_early_stop")
        self.assertEqual(partial.observed_cases[0]["case_number"], 1)
        with self.assertRaises(ValueError):
            EvaluationResult(status=CORRECT_PERF_PARTIAL, speedup=1.1)


class TestAdapterAndMemoryMigration(unittest.TestCase):
    """Guards for the phased migration of evaluation/memory capabilities."""

    def test_evaluation_service_unpacks_submission_and_preserves_partial_verdict(self) -> None:
        from unittest.mock import patch

        from cannbench_adapter.source_archive import pack_source
        from control_plane.services.evaluation import EvaluationService

        captured: dict = {}

        def fake_evaluate(profile, catalog, operator, source_root, report_dir, *, execute, device):
            captured["files"] = sorted(p.name for p in Path(source_root).rglob("*") if p.is_file())
            captured["execute"] = execute
            return {
                "status": "correct_perf_partial",
                "correctness_passed": True,
                "passed_cases": 3,
                "total_cases": 3,
                "performance_status": "performance_early_stop",
                "observed_cases": [{"case_number": 1, "elapsed_us": 900000}],
                "reports": {"correctness": "corr.json"},
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            submission_dir = root / "submission"
            (submission_dir / "csrc").mkdir(parents=True)
            (submission_dir / "csrc" / "kernel.cpp").write_text("void op() {}")
            tar_bytes = pack_source(submission_dir)
            self.assertIsNotNone(tar_bytes)
            submission = CandidateSubmission(
                source_sha256="a" * 64,
                source=tar_bytes,
                generation_mode=INITIAL,
                parent_node_id="ROOT",
            )
            evaluator = EvaluationService(
                "Op", object(), object(), 0, root / "evaluations"
            )
            with patch(
                "control_plane.services.evaluation.evaluate_submission_staged",
                side_effect=fake_evaluate,
            ):
                result = evaluator.evaluate(submission)

            self.assertEqual(captured["files"], ["kernel.cpp"])
            self.assertTrue(captured["execute"])
            self.assertEqual(result.status, CORRECT_PERF_PARTIAL)
            self.assertIsNone(result.speedup)
            self.assertEqual(result.observed_cases[0]["case_number"], 1)
            # The raw adapter verdict is kept beside the official reports (INV-02).
            self.assertTrue(
                (evaluator.report_dir("a" * 64) / "adapter_result.json").is_file()
            )

    def test_memory_service_projects_run_facts_without_shared_recall(self) -> None:
        from control_plane.memory.query import RecallQuery
        from control_plane.memory.search_memory import SearchMemory
        from control_plane.services.memory import MemoryService

        memory = SearchMemory()
        memory.add_root("current-run lesson: check tail ownership")
        service = MemoryService(search_memory=memory)
        result = service.planner_recall(
            RecallQuery(role="planner", phase="initial", operator="Op",
                        hardware="910b2", target_cases=(1, 3),
                        failure_kind="incorrect"),
        )
        self.assertEqual(result["text"], "- [learnings] current-run lesson: check tail ownership")
        self.assertEqual(result["source"], "search_memory")
        self.assertEqual(result["records"], [])
        self.assertNotIn("reme", result)
        self.assertEqual(
            MemoryService().planner_recall(RecallQuery(
                role="planner", phase="initial", operator="Op", hardware="910b2")),
            {},
        )


class TestControllerProtocolWiring(unittest.TestCase):
    """The application drives both flows through the shared Controller contract."""

    @staticmethod
    def _report(stop_reason, *, speedup=None):
        from control_plane.controllers.mcts.controller import SearchReport

        return SearchReport(
            stop_reason=stop_reason,
            iterations_run=3,
            total_nodes=5,
            status_counts={},
            generation_attempts=5,
            duplicate_attempts=0,
            infrastructure_failures=0,
            best_speedup=speedup,
        )

    def test_report_mapping_covers_every_stop_reason(self) -> None:
        from control_plane.controllers.mcts.controller import report_to_run_result

        target = report_to_run_result(self._report("target_reached", speedup=1.42))
        self.assertEqual(target.stop_reason, StopReason.TARGET_REACHED)
        self.assertTrue(target.success)
        self.assertEqual(target.exit_code, 0)

        # Every budget axis maps onto the same contract reason instead of being
        # lost in the controller-specific vocabulary.
        for reason in (
            "iteration_budget",
            "budget_exhausted",
            "wall_time_budget",
            "candidate_budget",
            "llm_session_budget",
        ):
            with self.subTest(reason=reason):
                mapped = report_to_run_result(self._report(reason))
                self.assertEqual(mapped.stop_reason, StopReason.BUDGET_EXHAUSTED)
                self.assertFalse(mapped.success)
                self.assertEqual(mapped.exit_code, 2)

        exhausted = report_to_run_result(self._report("root_exhausted"))
        self.assertEqual(exhausted.stop_reason, StopReason.SEARCH_EXHAUSTED)

        infra = report_to_run_result(self._report("infrastructure_failure_limit", speedup=2.0))
        self.assertEqual(infra.stop_reason, StopReason.INFRASTRUCTURE_FAILURE)
        self.assertTrue(infra.infrastructure_failure)
        self.assertFalse(infra.success)
        self.assertEqual(infra.exit_code, 75)

        unknown = report_to_run_result(self._report("new_termination_reason"))
        self.assertEqual(unknown.stop_reason, "new_termination_reason")
        self.assertFalse(unknown.success)

    def test_application_selects_controller_by_configured_kind(self) -> None:
        from control_plane.application import RunApplication
        from control_plane.controllers.base import Controller

        app = RunApplication()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "experiment.json"
            config.write_text("{}")
            run_dir = root / "run"
            run_dir.mkdir()
            kwargs = dict(
                condition="full",
                operator="Op",
                device=0,
                config_path=config,
                profile_path=config,
                lock_path=None,
                run_dir=run_dir,
            )
            self.assertIsInstance(app._build_controller("mcts", **kwargs), Controller)
            for kind in ("linear", "unknown"):
                with self.subTest(kind=kind):
                    with self.assertRaises(ValueError):
                        app._build_controller(kind, **kwargs)


if __name__ == "__main__":
    unittest.main()
