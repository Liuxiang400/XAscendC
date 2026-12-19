"""Stage 4 acceptance tests: MCTS MVP with real Programmer wiring.

ROOT / FAILED / SUCCESS expansion paths must all generate and be evaluated:

* ROOT -> initial   (one per accepted portfolio family; the first fails)
* FAILED -> debug   (repair of the failed candidate succeeds)
* SUCCESS -> optimize (a correct candidate is optimized further)

The LLM is a fake CLI binary (as in the backend contract tests) so the
suite stays LLM/GPU-free, but the Programmer is the real ``CandidateService``
driving the real backend layer with isolated workspaces.
"""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from control_plane.services.candidate import CandidateService
from control_plane.controllers.mcts.config import MCTSConfig
from control_plane.contracts.planning import (
    INITIAL,
    fallback_initial_plans,
    fallback_optimization_plan,
)
from control_plane.controllers.mcts_bootstrap import build_mcts_controller
from control_plane.adapters.cannbench_evidence import map_adapter_result
from control_plane.services.evaluation import EvaluationService
from control_plane.contracts.candidate import CandidateRequest, CandidateSubmission
from cannbench_adapter.source_archive import pack_source
import hashlib
from control_plane.contracts.evidence import (
    COMPILE_ERROR,
    GENERATION_ERROR,
    INCORRECT,
    INFRASTRUCTURE_ERROR,
    STATIC_INVALID,
    SUCCESS,
    EvaluationResult,
)

INITIAL_SOURCE = b"kernel-initial-v%d"
DEBUG_SOURCE = b"kernel-debug-v1"
OPTIMIZE_SOURCE = b"kernel-opt-v%d"

CODEGEN_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-codegen 1.0"; exit 0; fi
prompt=$(cat)
printf '%s' "$prompt" > prompt.txt
n=$(wc -l < ../codegen.log 2>/dev/null || echo 0)
echo "call" >> ../codegen.log
case "$prompt" in
  *"Generation mode: initial"*)  printf 'kernel-initial-v%d' "$((n + 1))" > kernel.cpp ;;
  *"Generation mode: debug"*)    printf 'kernel-debug-v1' > kernel.cpp ;;
  *"Generation mode: optimize"*) printf 'kernel-opt-v%d' "$((n + 1))" > kernel.cpp ;;
  *) exit 4 ;;
esac
printf '{"session_id":"prog","type":"result","result":"generated one candidate","is_error":false,"stop_reason":"end_turn"}\\n'
"""

NO_SOURCE_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-empty 1.0"; exit 0; fi
cat > /dev/null
printf '{"session_id":"prog","type":"result","result":"did nothing","is_error":false,"stop_reason":"end_turn"}\\n'
"""

PROCESS_FAILURE_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-process-failure 1.0"; exit 0; fi
cat > /dev/null
exit 17
"""

TIMEOUT_SCRIPT = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "fake-timeout 1.0"; exit 0; fi
sleep 5
"""

FORBIDDEN_PROMPT_MARKERS = ("reward", "visits", "uct", "value_sum")


def agent_config() -> dict:
    return {
        "agent": {
            "backend": "claude_code",
            "permission_mode": "acceptEdits",
            "session_timeout_seconds": 30,
        },
        "infrastructure_failure_policy": {"terminal_reasons": [], "http_statuses": []},
    }


class FakePlanner:
    """Two competing initial architectures; one inferred plan per optimize batch."""

    def __init__(self) -> None:
        self.calls = 0
        self.requests = []

    @property
    def llm_calls(self):
        return self.calls

    def plan(self, request):
        self.calls += 1
        self.requests.append(request)
        if request.phase == INITIAL:
            return fallback_initial_plans(2)
        return [
            fallback_optimization_plan(
                family_id=request.family_id, target_cases=(1,)
            )
            for _index in range(request.available_plans)
        ]

    def get_state(self):
        return {"calls": self.calls}

    def restore_state(self, state):
        self.calls = int(state.get("calls", 0))


class ScriptedEvaluator:
    """Deterministic evaluator: source bytes -> scripted verdict."""

    def __init__(self, script: dict) -> None:
        self.script = script
        self.calls: list = []

    def evaluate(self, submission: CandidateSubmission) -> EvaluationResult:
        self.calls.append(submission)
        return self.script.get(
            submission.source,
            EvaluationResult(status=INCORRECT, message="unscripted source"),
        )


class MapAdapterResultTest(unittest.TestCase):
    def test_static_invalid(self) -> None:
        result = map_adapter_result(
            {
                "status": "static_invalid",
                "static_validation": {"reasons": ["missing kernel"]},
            }
        )
        self.assertEqual(result.status, STATIC_INVALID)
        self.assertIn("missing kernel", result.message)

    def test_compile_failed_carries_the_official_compilation_error(self) -> None:
        result = map_adapter_result(
            {
                "status": "official_compile_failed",
                "compile_success": False,
                "compilation_error": "undefined symbol: cummin_float",
            }
        )
        self.assertEqual(result.status, COMPILE_ERROR)
        self.assertIn("undefined symbol: cummin_float", result.message)

    def test_success_with_speedup(self) -> None:
        perf = {
            "speedup_vs_official_baseline": 2.25,
            "comparable_cases": 3,
            "case_count": 3,
        }
        result = map_adapter_result(
            {
                "status": "evaluated",
                "compile_success": True,
                "correctness_passed": True,
            },
            performance_fn=lambda payload: perf,
        )
        self.assertEqual(result.status, SUCCESS)
        self.assertEqual(result.speedup, 2.25)


class EvaluationServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mcts-evaluator-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def submission(self, source: bytes = b"void kernel() {}") -> CandidateSubmission:
        root = self.tmp / "submission"
        (root / "csrc").mkdir(parents=True, exist_ok=True)
        (root / "csrc" / "kernel.cpp").write_bytes(source)
        archive = pack_source(root)
        return CandidateSubmission(
            source_sha256=hashlib.sha256(archive).hexdigest(),
            source=archive,
            generation_mode="initial",
            parent_node_id="node-000000",
        )

    def evaluator(self, evaluate_fn):
        return EvaluationService(
            "Gather", None, None, 0, self.tmp, history_path=None
        ), evaluate_fn

    def test_evaluator_crash_is_infrastructure(self) -> None:
        def boom(*args, **kwargs):
            raise OSError("device vanished")

        evaluator, fake = self.evaluator(boom)
        with mock.patch(
            "control_plane.services.evaluation.evaluate_submission_staged",
            side_effect=fake,
        ):
            result = evaluator.evaluate(self.submission())
        self.assertEqual(result.status, INFRASTRUCTURE_ERROR)
        self.assertTrue(result.infrastructure)

    def test_non_dict_verdict_is_infrastructure(self) -> None:
        evaluator, fake = self.evaluator(lambda *args, **kwargs: None)
        with mock.patch(
            "control_plane.services.evaluation.evaluate_submission_staged",
            side_effect=fake,
        ):
            result = evaluator.evaluate(self.submission())
        self.assertEqual(result.status, INFRASTRUCTURE_ERROR)


class MCTSMVPTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mcts-mvp-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_script(self, name: str, body: str) -> Path:
        script = self.tmp / name
        script.write_text(body, encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        return script

    def build_programmer(self) -> CandidateService:
        return CandidateService(
            backend_kind="claude_code",
            workspace_root=self.tmp / "workspaces",
            source_relpath="kernel.cpp",
            config=agent_config(),
            operator="Gather",
            timeout_seconds=30,
        )

    def scripted_evaluator(self) -> ScriptedEvaluator:
        script = {
            INITIAL_SOURCE % 1: EvaluationResult(
                status=COMPILE_ERROR, message="undefined symbol"
            ),
            INITIAL_SOURCE % 2: EvaluationResult(
                status=SUCCESS, speedup=1.2, message="baseline correct"
            ),
            DEBUG_SOURCE: EvaluationResult(
                status=SUCCESS, speedup=1.5, message="repaired"
            ),
        }
        # First optimize variant improves; later variants regress to INCORRECT
        # so the success subtree eventually exhausts and selection is forced
        # back onto the failed branch (the FAILED -> debug path).
        for variant in range(3, 10):
            script[OPTIMIZE_SOURCE % variant] = EvaluationResult(
                status=INCORRECT, message=f"optimize variant {variant} regressed"
            )
        return ScriptedEvaluator(script)

    def test_backend_process_failure_is_a_void_infrastructure_output(self) -> None:
        binary = self.write_script("fake-process-failure", PROCESS_FAILURE_SCRIPT)
        programmer = self.build_programmer()
        request = CandidateRequest(
            generation_mode="initial",
            parent_node_id="node-000000",
            parent_status="ROOT",
        )
        with mock.patch.dict(os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(binary)}):
            output = programmer.generate(request)
        self.assertFalse(output.ok)
        self.assertTrue(output.infrastructure)
        self.assertEqual(output.failure_kind, "process_error")

    def test_backend_timeout_is_a_void_infrastructure_output(self) -> None:
        binary = self.write_script("fake-timeout", TIMEOUT_SCRIPT)
        programmer = self.build_programmer()
        programmer.config["agent"]["session_timeout_seconds"] = 0.1
        request = CandidateRequest(
            generation_mode="initial",
            parent_node_id="node-000000",
            parent_status="ROOT",
        )
        with mock.patch.dict(os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(binary)}):
            output = programmer.generate(request)
        self.assertFalse(output.ok)
        self.assertTrue(output.infrastructure)
        self.assertEqual(output.failure_kind, "backend_unresponsive_timeout")

    def test_three_expansion_paths_all_generate_and_evaluate(self) -> None:
        binary = self.write_script("fake-codegen", CODEGEN_SCRIPT)
        evaluator = self.scripted_evaluator()
        config = MCTSConfig(
            candidates_per_iteration=1,
            max_search_steps=40,
            min_family_candidates=1,
        )
        run_dir = self.tmp / "run"
        with mock.patch.dict(os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(binary)}):
            controller = build_mcts_controller(
                config,
                self.build_programmer(),
                evaluator,
                run_dir,
                planner=FakePlanner(),
                operator="Gather",
            )
            report = controller.run_search()
        self.assertEqual(report.stop_reason, "run_budget")

        counts = dict(report.status_counts)
        # ROOT -> initial: distinct candidates generated, first one fails.
        self.assertEqual(counts.get(COMPILE_ERROR, 0), 1)
        # FAILED -> debug and SUCCESS -> optimize both generated and evaluated.
        self.assertEqual(counts.get(SUCCESS, 0), 2)
        self.assertGreaterEqual(counts.get(INCORRECT, 0), 1)
        self.assertNotIn(INFRASTRUCTURE_ERROR, counts)
        self.assertNotIn(GENERATION_ERROR, counts)

        nodes = {node.node_id: node for node in controller.tree.nodes()}
        modes = {
            mode: [n for n in nodes.values() if n.generation_mode == mode]
            for mode in ("initial", "debug", "optimize")
        }
        self.assertEqual(len(modes["initial"]), len(controller.initial_plans))
        self.assertEqual(len(modes["debug"]), 1)
        self.assertGreaterEqual(len(modes["optimize"]), 1)

        # Path wiring: the debug child hangs off a failed node, optimize
        # children hang off a successful candidate.  The optimize parent
        # may itself be a repaired (debug-mode) success: selection now
        # deepens whichever SUCCESS node is best, not only the first one.
        failed_node = next(n for n in nodes.values() if n.status == COMPILE_ERROR)
        debug_node = modes["debug"][0]
        self.assertIn(
            debug_node.parent_id,
            {failed_node.node_id}
            | {n.node_id for n in nodes.values() if n.status == INCORRECT},
        )
        debug_parent = nodes[debug_node.parent_id]
        self.assertIn(debug_parent.status, {COMPILE_ERROR, INCORRECT})
        for optimize_node in modes["optimize"]:
            optimize_parent = nodes[optimize_node.parent_id]
            self.assertEqual(optimize_parent.status, SUCCESS)

        # Final best is chosen by measured speedup, not mean reward.
        best = controller.tree.best_success()
        self.assertEqual(best.node_id, debug_node.node_id)
        self.assertEqual(best.speedup, 1.5)

        # Candidate workspaces are fully isolated.
        workspaces = sorted((self.tmp / "workspaces").glob("candidate-*"))
        self.assertGreaterEqual(len(workspaces), 8)
        for workspace in workspaces:
            self.assertTrue((workspace / "kernel.cpp").is_file())
            self.assertTrue((workspace / "prompt.txt").is_file())

        # Search state never leaks into prompts.
        for workspace in workspaces:
            prompt = (workspace / "prompt.txt").read_text(encoding="utf-8")
            lowered = prompt.lower()
            for marker in FORBIDDEN_PROMPT_MARKERS:
                self.assertNotIn(marker, lowered)
        debug_prompt = next(
            (workspace / "prompt.txt").read_text(encoding="utf-8")
            for workspace in workspaces
            if "Generation mode: debug"
            in (workspace / "prompt.txt").read_text(encoding="utf-8")
        )
        self.assertIn("Failure feedback:", debug_prompt)

        # Crash-safe artifacts were persisted.
        self.assertTrue((run_dir / "run.json").is_file())
        self.assertTrue((run_dir / "events.jsonl").is_file())
        self.assertTrue((run_dir / "checkpoints" / "latest.json").is_file())

        # The evaluator saw every generated source exactly once; duplicate
        # repairs of the failed branch are never re-evaluated.
        evaluated_sources = [call.source for call in evaluator.calls]
        self.assertEqual(len(evaluated_sources), len(set(evaluated_sources)))
        self.assertEqual(len(evaluated_sources), report.total_nodes)

    def test_generation_error_becomes_failed_node(self) -> None:
        binary = self.write_script("fake-empty", NO_SOURCE_SCRIPT)
        evaluator = self.scripted_evaluator()
        config = MCTSConfig(candidates_per_iteration=1, max_search_steps=3)
        with mock.patch.dict(os.environ, {"ASCEND_EXP_CLAUDE_BIN": str(binary)}):
            controller = build_mcts_controller(
                config, self.build_programmer(), evaluator
            )
            report = controller.run_search()
        counts = dict(report.status_counts)
        self.assertGreaterEqual(counts.get(GENERATION_ERROR, 0), 2)
        self.assertNotIn(SUCCESS, counts)
        self.assertEqual(evaluator.calls, [])  # nothing generated -> nothing evaluated


class ScoreAndFallbackSelectionTests(unittest.TestCase):
    def test_map_adapter_result_forwards_overall_score_and_compile_success(self) -> None:
        perf = {
            "speedup_vs_official_baseline": 1.6,
            "comparable_cases": 2,
            "case_count": 2,
        }
        success = map_adapter_result(
            {
                "status": "evaluated",
                "compile_success": True,
                "correctness_passed": True,
                "overall_score": 88.5,
            },
            performance_fn=lambda payload: perf,
        )
        self.assertEqual(success.status, SUCCESS)
        self.assertEqual(success.details["overall_score"], 88.5)
        self.assertIs(success.details["compile_success"], True)

        compile_fail = map_adapter_result(
            {
                "status": "official_compile_failed",
                "compile_success": False,
                "compilation_error": "syntax error",
            }
        )
        self.assertEqual(compile_fail.status, COMPILE_ERROR)
        self.assertIs(compile_fail.details["compile_success"], False)
        self.assertIsNone(compile_fail.details["overall_score"])

        incorrect = map_adapter_result(
            {
                "status": "evaluated",
                "compile_success": True,
                "correctness_passed": False,
                "score": 12.0,
                "passed_cases": 5,
                "total_cases": 20,
                "reports": {},
            }
        )
        self.assertEqual(incorrect.status, INCORRECT)
        self.assertIs(incorrect.details["compile_success"], True)
        self.assertEqual(incorrect.details["overall_score"], 12.0)

    def test_tree_score_and_fallback_selection_and_checkpoint_replay(self) -> None:
        from control_plane.contracts.evidence import CORRECT_PERF_PARTIAL
        from control_plane.controllers.mcts.report import report_to_run_result
        from control_plane.controllers.mcts.tree import SearchTree
        from control_plane.persistence.checkpoint import node_from_dict, node_to_dict

        tree = SearchTree()
        n1 = tree.add_node(
            parent_id=tree.root.node_id,
            status=SUCCESS,
            generation_mode="initial",
            source_sha256="a" * 64,
            speedup=2.5,
        )
        n1.overall_score = 45.0
        n1.compile_success = True

        n2 = tree.add_node(
            parent_id=n1.node_id,
            status=SUCCESS,
            generation_mode="optimize",
            source_sha256="b" * 64,
            speedup=1.8,
        )
        n2.overall_score = 72.0
        n2.compile_success = True

        # best_success() stays speedup-based; best_score_success() picks overall_score.
        self.assertEqual(tree.best_success().node_id, n1.node_id)
        self.assertEqual(tree.best_score_success().node_id, n2.node_id)

        # Fallback ordering: CORRECT_PERF_PARTIAL > compiled INCORRECT > uncompiled.
        fb_tree = SearchTree()
        uncompiled = fb_tree.add_node(
            parent_id=fb_tree.root.node_id,
            status=COMPILE_ERROR,
            generation_mode="initial",
            source_sha256="c" * 64,
        )
        uncompiled.compile_success = False
        uncompiled.correctness_passed_cases = 0

        compiled_wrong = fb_tree.add_node(
            parent_id=fb_tree.root.node_id,
            status=INCORRECT,
            generation_mode="initial",
            source_sha256="d" * 64,
        )
        compiled_wrong.compile_success = True
        compiled_wrong.correctness_passed_cases = 12
        compiled_wrong.overall_score = 10.0
        self.assertEqual(fb_tree.best_fallback_candidate().node_id, compiled_wrong.node_id)

        partial = fb_tree.add_node(
            parent_id=fb_tree.root.node_id,
            status=CORRECT_PERF_PARTIAL,
            generation_mode="initial",
            source_sha256="e" * 64,
        )
        partial.correctness_passed_cases = 20
        self.assertEqual(fb_tree.best_fallback_candidate().node_id, partial.node_id)

        # Checkpoint roundtrip and legacy-payload replay compatibility.
        roundtrip = node_from_dict(node_to_dict(n2))
        self.assertEqual(roundtrip.overall_score, 72.0)
        self.assertIs(roundtrip.compile_success, True)
        legacy_payload = node_to_dict(n2)
        legacy_payload.pop("overall_score")
        legacy_payload.pop("compile_success")
        legacy_node = node_from_dict(legacy_payload)
        self.assertIsNone(legacy_node.overall_score)
        self.assertIsNone(legacy_node.compile_success)

        from control_plane.controllers.mcts.report import SearchReport

        rep = SearchReport(
            stop_reason="run_budget",
            iterations_run=1,
            total_nodes=2,
            status_counts={SUCCESS: 2},
            generation_attempts=2,
            duplicate_attempts=0,
            infrastructure_failures=0,
            best_node_id=n1.node_id,
            best_speedup=2.5,
            best_source_sha256=n1.source_sha256,
            best_score_node_id=n2.node_id,
            best_score_source_sha256=n2.source_sha256,
            best_overall_score=72.0,
            best_fallback_node_id=partial.node_id,
            best_fallback_source_sha256=partial.source_sha256,
            best_fallback_passed_cases=20,
            best_fallback_compile_success=None,
        )
        rr = report_to_run_result(rep)
        self.assertEqual(rr.best_speedup, 2.5)
        self.assertEqual(rr.details["best_score_node_id"], n2.node_id)
        self.assertEqual(rr.details["best_overall_score"], 72.0)
        self.assertEqual(rr.details["best_fallback_node_id"], partial.node_id)
        self.assertEqual(rr.details["best_fallback_passed_cases"], 20)


if __name__ == "__main__":
    unittest.main()
