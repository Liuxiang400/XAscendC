"""Tests for offline Skillbook replay CLI (scripts/curate_skillbook.py)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.source_archive import pack_source
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from scripts.curate_skillbook import (
    discover_run_dirs,
    load_run_bundles,
    main as curate_main,
    replay_runs_to_skillbook,
)


def _write_archive(run_dir: Path, files: dict[str, str]) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        src_root = Path(tmp) / "src"
        for rel, content in files.items():
            target = src_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        blob = pack_source(src_root)
        assert blob is not None
        digest = hashlib.sha256(blob).hexdigest()
        dest = run_dir / "sources" / digest
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        return digest


class CurateSkillbookReplayTests(unittest.TestCase):
    def test_offline_replay_recovers_diagnostics_feeds_diff_and_curates_handbook(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign_root = root / "campaign_root"
            runs_root = campaign_root / "campaign" / "runs"

            # 1) level2-cummin with placeholder error recovered from _compile.log + repair diff
            cummin_dir = runs_root / "level2-cummin"
            cummin_dir.mkdir(parents=True)
            atomic_write_json(cummin_dir / "memory_identity.json", {"schema_version": 1, "run_id": "run_cummin"})
            bad_sha = _write_archive(cummin_dir, {
                "op_kernel/k.cpp": "void Process() {\n  DataCopy(dst, src, len);\n}\n",
            })
            good_sha = _write_archive(cummin_dir, {
                "op_kernel/k.cpp": "void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n}\n",
            })
            rdir = cummin_dir / "evaluations" / "reports" / bad_sha[:16]
            (rdir / "runs" / "eval1" / "build").mkdir(parents=True)
            atomic_write_json(rdir / "adapter_result.json", {
                "compile_success": False,
                "evaluation_run_id": "eval1",
                "compilation_error": "(error detail not captured)",
            })
            (rdir / "runs" / "eval1" / "build" / "_compile.log").write_text(
                "noise\nerror: EZ9901 missing register/op_def_registry.h\n"
            )
            atomic_write_json(cummin_dir / "checkpoints" / "latest.json", {
                "operator": "Cummin",
                "hardware": "910b2",
                "nodes": [
                    {
                        "node_id": "node-000001", "parent_id": "node-000000", "status": "COMPILE_ERROR",
                        "source_sha256": bad_sha,
                        "raw_result": {"compile_success": False, "compilation_error": "(error detail not captured)"},
                    },
                    {
                        "node_id": "node-000002", "parent_id": "node-000001", "status": "SUCCESS",
                        "source_sha256": good_sha, "speedup": 1.35, "score_eligible": True,
                        "correctness_passed_cases": 20, "correctness_total_cases": 20,
                        "agent_claim": "Included op_def_registry.h and switched to DataCopyPad.",
                        "raw_result": {"compile_success": True, "performance_completed": True},
                    },
                ],
            })

            # 2) level2-arg_max with an excluded init node
            argmax_dir = runs_root / "level2-arg_max"
            argmax_dir.mkdir(parents=True)
            atomic_write_json(argmax_dir / "memory_identity.json", {"schema_version": 1, "run_id": "run_argmax"})
            arg_bad = _write_archive(argmax_dir, {"op_kernel/k.cpp": "int bad = 1;\n"})
            arg_good = _write_archive(argmax_dir, {"op_kernel/k.cpp": "void ArgMax() { WholeReduceMax(dst, src, 256); }\n"})
            atomic_write_json(argmax_dir / "checkpoints" / "latest.json", {
                "operator": "ArgMax",
                "hardware": "910b2",
                "nodes": [
                    {
                        "node_id": "node-000001", "parent_id": "node-000000", "status": "COMPILE_ERROR",
                        "source_sha256": arg_bad,
                        "raw_result": {"compile_success": False, "error": "init artifact"},
                    },
                    {
                        "node_id": "node-000002", "parent_id": "node-000001", "status": "SUCCESS",
                        "source_sha256": arg_good, "speedup": 1.15,
                        "correctness_passed_cases": 20, "correctness_total_cases": 20,
                        "raw_result": {"compile_success": True, "performance_completed": True},
                    },
                ],
            })

            run_dirs = discover_run_dirs(campaign_root)
            self.assertEqual([d.name for d in run_dirs], ["level2-arg_max", "level2-cummin"])
            bundles = load_run_bundles(run_dirs)

            prompts_seen: list[str] = []

            class MockClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        prompts_seen.append(messages[-1]["content"])
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "Replayed insight from evaluation",
                            "trigger_condition": "Cummin/ArgMax on 910B2",
                            "hardware_constraint": "32B alignment and vector reduction",
                            "strategy_rule": "Validate headers and use DataCopyPad for unaligned tails on 910B2.",
                            "code_snippet": "DataCopyPad(dst, src, extParams, padParams);",
                            "keywords": ["910b2", "datacopypad", "replay"],
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            out_dir = root / "handbook_out"
            summary = replay_runs_to_skillbook(
                bundles,
                out_dir,
                exclude_nodes=["level2-arg_max:node-000001"],
                llm_client=MockClient(),
            )
            self.assertEqual(summary["runs_processed"], 2)
            self.assertEqual(summary["engines_used"], ["llm_handbook_distiller"])
            self.assertEqual(summary["errors"], {})
            self.assertEqual(len(prompts_seen), 3)
            self.assertTrue(any("EZ9901 missing register/op_def_registry.h" in p for p in prompts_seen))
            self.assertTrue(any("+  DataCopyPad(dst, src, extParams, padParams);" in p for p in prompts_seen))
            self.assertFalse(any("init artifact" in p for p in prompts_seen))
            self.assertTrue((out_dir / "HANDBOOK.md").is_file())
            self.assertTrue((out_dir / "curation_report.json").is_file())

            # Verify CLI entrypoint runs cleanly with --no-llm and --benchmark-recall
            cli_out = root / "cli_handbook"
            report_path = root / "report.json"
            rc = curate_main([
                "--campaign-root", str(campaign_root),
                "--output", str(cli_out),
                "--report", str(report_path),
                "--exclude-node", "level2-arg_max:node-000001",
                "--no-llm",
                "--reset",
                "--benchmark-recall",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(report_path.read_text())
            self.assertEqual(rep["runs_processed"], 2)
            self.assertGreaterEqual(rep["active_skills"], 1)
            self.assertTrue((cli_out / "HANDBOOK.md").is_file())
            self.assertTrue((cli_out / "recall_benchmark.json").is_file())
            self.assertTrue((cli_out / "recall_benchmark.md").is_file())
            bench = json.loads((cli_out / "recall_benchmark.json").read_text())
            self.assertTrue(bench["cases"])

            cfg = SkillbookConfig.parse({"memory_root": str(out_dir)})
            asker = ExperiencePublisher(cfg, root / "new_run", "HardOperator", "910b2", allow_llm=False)
            recalled = asker.recall_payload(
                query_text="Cummin DataCopyPad 910b2",
                role="programmer",
                phase="initial",
            )
            self.assertIn("[Skillbook]", recalled["text"])
            self.assertIn("DataCopyPad", recalled["text"])

    def test_workspace_submission_fallback_when_sources_archive_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "level2-rms_norm"
            run_dir.mkdir(parents=True)
            atomic_write_json(run_dir / "memory_identity.json", {"schema_version": 1, "run_id": "run_rms"})
            sub = run_dir / "workspaces" / "candidate-0001" / "submission"
            (sub / "op_kernel").mkdir(parents=True)
            (sub / "op_kernel" / "rms_norm.cpp").write_text(
                '#include "kernel_operator.h"\nvoid RmsKernel() { ReduceSum(dst, src, work, 256); }\n'
            )
            missing_sha = "f" * 64
            atomic_write_json(run_dir / "sessions" / "candidate-0001.json", {
                "session_id": "candidate-0001",
                "node_id": "node-000001",
                "node_archive_sha256": missing_sha,
            })
            atomic_write_json(run_dir / "checkpoints" / "latest.json", {
                "operator": "RmsNorm",
                "hardware": "910b2",
                "nodes": [{
                    "node_id": "node-000001",
                    "parent_id": "node-000000",
                    "status": "INCORRECT",
                    "source_sha256": missing_sha,
                    "strategy_summary": "Welford vector pass",
                    "evaluation_message": "1/20 failed, Cascade: 15",
                    "raw_result": {"compile_success": True},
                }],
            })

            prompts: list[str] = []

            class MockClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        prompts.append(messages[-1]["content"])
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "RmsNorm ReduceSum scratchpad",
                            "trigger_condition": "1/20 failed",
                            "hardware_constraint": "Separate workLocal TBuf",
                            "strategy_rule": "Use ReduceSum fp32 scratchpad.",
                            "code_snippet": "ReduceSum(dst, src, work, 256);",
                            "keywords": ["rms_norm"],
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            bundles = load_run_bundles([run_dir])
            replay_runs_to_skillbook(bundles, root / "out", llm_client=MockClient())
            self.assertEqual(len(prompts), 1)
            self.assertIn("Welford vector pass", prompts[0])
            self.assertIn("1/20 failed, Cascade: 15", prompts[0])
            self.assertIn("ReduceSum(dst, src, work, 256);", prompts[0])

    def test_enriches_passed_total_and_dedupes_multicore_md_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "level2-cummin"
            run_dir.mkdir(parents=True)
            atomic_write_json(run_dir / "memory_identity.json", {"schema_version": 1, "run_id": "run_md"})
            sha = _write_archive(run_dir, {"op_kernel/cummin.cpp": "void Kernel() {}\n"})
            eval_reports = run_dir / "evaluations" / "reports" / sha[:16] / "runs" / "eval1" / "reports"
            eval_reports.mkdir(parents=True)
            repeated_cores = "\n".join(
                f"[ERROR] DRV(1000,python3):2026-11-16 09:20:36.000 [Core {i}] code=507035 MPU address access is invalid"
                for i in range(40)
            )
            (eval_reports / "cann_correctness_eval_eval1.md").write_text(
                "# Correctness Report\n"
                "Passed cases: 12/20\n"
                "| case_id | status | max_diff |\n"
                "|---|---|---|\n"
                "| cummin_13 | failed | 0.125 |\n"
                + repeated_cores
                + "\n",
                encoding="utf-8",
            )
            (eval_reports / "cann_performance_eval_eval1.md").write_text(
                "# Performance Summary\nMean speedup: 0.85x (official=100us, candidate=118us)\n",
                encoding="utf-8",
            )
            atomic_write_json(run_dir / "checkpoints" / "latest.json", {
                "operator": "Cummin",
                "hardware": "910b2",
                "nodes": [{
                    "node_id": "node-000001",
                    "parent_id": "node-000000",
                    "status": "RUNTIME_ERROR",
                    "source_sha256": sha,
                    "correctness_passed_cases": None,
                    "correctness_total_cases": None,
                    "raw_result": {"compile_success": True, "evaluation_run_id": "eval1"},
                }],
            })

            prompts: list[str] = []

            class MockClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        prompts.append(messages[-1]["content"])
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "Clamp UB copy length",
                            "trigger_condition": "507035 MPU invalid access",
                            "hardware_constraint": "Bounds check UB tail copy",
                            "strategy_rule": "Clamp UB tail length to avoid 507035 MPU address access is invalid.",
                            "code_snippet": "void Kernel() {}",
                            "keywords": ["507035"],
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            bundles = load_run_bundles([run_dir])
            replay_runs_to_skillbook(bundles, root / "out", llm_client=MockClient())
            self.assertEqual(len(prompts), 1)
            receipt = json.loads(prompts[0])["objective_receipt"]
            self.assertEqual(receipt["passed_cases"], 12)
            self.assertEqual(receipt["total_cases"], 20)
            self.assertIn("507035", receipt["diagnostic_summary"])
            self.assertIn("MPU address access is invalid [x40]", receipt["diagnostic_summary"])
            self.assertIn("Mean speedup: 0.85x", receipt["diagnostic_summary"])

    def test_champion_first_pre_filtering_limits_llm_calls_while_keeping_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "level2-cummin"
            run_dir.mkdir(parents=True)
            atomic_write_json(run_dir / "memory_identity.json", {"schema_version": 1, "run_id": "run_prefilter"})
            sha_k = _write_archive(run_dir, {"op_kernel/k.cpp": "void Kernel() { DataCopyPad(d, s, e, p); }\n"})
            atomic_write_json(run_dir / "checkpoints" / "latest.json", {
                "operator": "Cummin",
                "hardware": "910b2",
                "nodes": [
                    {
                        "node_id": "node-000001", "parent_id": "node-000000", "status": "COMPILE_ERROR",
                        "source_sha256": sha_k,
                        "raw_result": {"compile_success": False, "compilation_error": "error: err_alpha missing header A"},
                    },
                    {
                        "node_id": "node-000002", "parent_id": "node-000000", "status": "COMPILE_ERROR",
                        "source_sha256": sha_k,
                        "raw_result": {"compile_success": False, "compilation_error": "error: err_beta_longer_diagnostic " + ("x" * 120)},
                    },
                    {
                        "node_id": "node-000003", "parent_id": "node-000000", "status": "RUNTIME_ERROR",
                        "source_sha256": sha_k,
                        "raw_result": {"compile_success": True, "error": "code=507035 MPU invalid " + ("y" * 120)},
                    },
                    {
                        "node_id": "node-000004", "parent_id": "node-000000", "status": "SUCCESS",
                        "source_sha256": sha_k, "speedup": 0.80, "score_eligible": True,
                        "correctness_passed_cases": 20, "correctness_total_cases": 20,
                        "raw_result": {"compile_success": True, "performance_completed": True},
                    },
                    {
                        "node_id": "node-000005", "parent_id": "node-000004", "status": "SUCCESS",
                        "source_sha256": sha_k, "speedup": 1.60, "score_eligible": True,
                        "correctness_passed_cases": 20, "correctness_total_cases": 20,
                        "raw_result": {"compile_success": True, "performance_completed": True},
                    },
                    {
                        "node_id": "node-000006", "parent_id": "node-000003", "status": "SUCCESS",
                        "source_sha256": sha_k, "speedup": 0.40, "score_eligible": True,
                        "correctness_passed_cases": 20, "correctness_total_cases": 20,
                        "raw_result": {"compile_success": True, "performance_completed": True},
                    },
                ],
            })

            called_nodes: list[str] = []

            class MockClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        payload = json.loads(messages[-1]["content"])
                        called_nodes.append(str(payload["objective_receipt"]["node_id"]))
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "Curated Cummin card",
                            "trigger_condition": "Cummin on 910B2",
                            "hardware_constraint": "Use DataCopyPad and aligned UB",
                            "strategy_rule": "Use DataCopyPad for tail copies on 910B2.",
                            "code_snippet": "void Kernel() { DataCopyPad(d, s, e, p); }",
                            "keywords": ["cummin", "datacopypad"],
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            bundles = load_run_bundles([run_dir])
            out_dir = root / "out"
            summary = replay_runs_to_skillbook(bundles, out_dir, llm_client=MockClient())
            # Only 1 champion (node-000005) + 1 FAIL->SUCCESS repair (node-000006) + 2 top pitfalls = 4 LLM calls (out of 6)
            self.assertEqual(set(called_nodes), {"node-000002", "node-000003", "node-000005", "node-000006"})
            self.assertNotIn("node-000001", called_nodes)
            self.assertNotIn("node-000004", called_nodes)
            self.assertEqual(summary["errors"], {})
            cfg = SkillbookConfig.parse({"memory_root": str(out_dir)})
            from control_plane.memory.skillbook import SkillbookStore

            entries = SkillbookStore(cfg).load()
            self.assertEqual(entries["recipe:910b2:prefix_scan:cummin"]["speedup_vs_official"], 1.60)
            pitfalls = [e for e in entries.values() if e["subkind"] == "negative_pitfall"]
            self.assertEqual(len(pitfalls), 2)


if __name__ == "__main__":
    unittest.main()
