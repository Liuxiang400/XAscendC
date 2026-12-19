"""Skillbook (Structured Kernel Handbook) curation, distillation, invariants, and store boundaries."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.source_archive import pack_source
from control_plane.experiment_policy import prepare_experiment
from control_plane.memory.handbook_curation import (
    AscendHandbookDistiller,
    HARDWARE_RULE_SPECS,
    HandbookEntry,
    MAX_PITFALLS_PER_OP,
    MAX_TOTAL_PITFALLS,
    SCHEMA_VERSION,
    build_model_settings,
    classify_outcome_subkind,
    is_reasoning_model,
    maintain_handbook_invariants,
    make_entry_id,
    resolve_openai_env,
)
from control_plane.memory.patterns import (
    PATTERN_FAMILIES,
    computation_pattern,
    computation_pattern_family,
)
from control_plane.memory.search_memory import ROOT_NODE_ID, SearchMemory
from control_plane.adapters.cannbench_experience import finish_observed, sync_observed
from control_plane.memory.skillbook import (
    ExperiencePublisher,
    SkillbookConfig,
    SkillbookStore,
    enable_skillbook,
)


def _pack_files(root: Path, label: str, files: dict[str, str]) -> tuple[str, bytes]:
    src = root / f"src_{label}"
    for rel, content in files.items():
        target = src / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    blob = pack_source(src)
    assert blob is not None
    return hashlib.sha256(blob).hexdigest(), blob


def _make_entry(
    *,
    subkind: str = "positive_recipe",
    operator: str = "Matmul",
    norm_op: str = "matmul",
    pattern: str = "matrix_contraction",
    family: str = "tensor_core",
    hardware: str = "910b2",
    run_id: str = "run-1",
    node_id: str = "node-000001",
    status: str = "SUCCESS",
    speedup: float | None = 1.25,
    score_eligible: bool | None = True,
    source_ref: str = "",
    sig_hash: str = "",
    stage: str = "",
    diag: str = "",
    snippet: str = "void Kernel() { /* verified kernel body */ }",
    curation_mode: str = "curated",
    helpful: int = 0,
    harmful: int = 0,
) -> HandbookEntry:
    tier = "hardware_general" if subkind in {"hw_constraint_rule", "hw_verified_repair"} else "pattern_recipe"
    eid = make_entry_id(
        subkind=subkind,
        hardware=hardware,
        compute_pattern=pattern,
        norm_op=norm_op,
        sig_hash=sig_hash,
        stage=stage,
        run_id=run_id,
        node_id=node_id,
        curation_mode=curation_mode,
    )
    return HandbookEntry(
        id=eid,
        tier=tier,
        subkind=subkind,  # type: ignore[arg-type]
        title=f"{operator} {subkind}",
        trigger_condition=f"Trigger for {operator}",
        hardware_constraint="910B2 32B UB alignment",
        strategy_rule=f"Use tiled vector schedule for {operator}.",
        code_snippet=snippet,
        keywords=[hardware, norm_op, pattern, family],
        authority="formal_evaluator",
        hardware=hardware,
        operator=operator,
        normalized_operator=norm_op,
        compute_pattern=pattern,
        pattern_family=family,
        run_id=run_id,
        node_id=node_id,
        status=status,
        passed_cases=20 if status in {"SUCCESS", "CORRECT_PERF_PARTIAL"} else 0,
        total_cases=20,
        speedup_vs_official=speedup,
        score_eligible=score_eligible,
        source_ref=source_ref or ("a" * 64),
        stage=stage,
        failure_signature_hash=sig_hash,
        diagnostic_summary=diag,
        operators_observed=[norm_op],
        helpful_count=helpful,
        harmful_count=harmful,
    )


class SkillbookV3Tests(unittest.TestCase):
    def settings(self, root: Path, **extra) -> SkillbookConfig:
        memory_root = root / "shared"
        memory_root.mkdir(exist_ok=True)
        return SkillbookConfig.parse({
            "memory_root": str(memory_root),
            "timeout_seconds": 20,
            "recall_top_k": 3,
            **extra,
        })

    def test_enable_skillbook_rejects_reme_and_uses_xi_api_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = {
                "agent": {"backend": "codex"},
                "conditions": {"memory": {"memory": True}},
                "memory": {"backend": "skillbook", "reme": {}, "skillbook": {"memory_root": tmp}},
            }
            with self.assertRaisesRegex(ValueError, "memory.reme"):
                enable_skillbook(bad, "memory")

            good = {
                "agent": {"backend": "codex", "model": "qwen3.8-flash"},
                "conditions": {"memory": {"memory": True}},
                "memory": {"backend": "skillbook", "skillbook": {"memory_root": tmp}},
            }
            enabled = enable_skillbook(good, "memory")
            assert enabled is not None
            self.assertEqual(enabled.reflector_model, "gpt-5")
            self.assertEqual(enabled.curator_model, "gpt-5")
            self.assertEqual(enabled.openai_base_url, "https://api.openai.com/v1")
            self.assertEqual(enabled.reflector_reasoning_effort, "low")
            self.assertEqual(enabled.curator_reasoning_effort, "low")
            self.assertEqual(good["agent"]["skillbook"]["curator_model"], "gpt-5")

    def test_config_validation_and_reasoning_model_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mem"
            root.mkdir()
            default_cfg = SkillbookConfig.parse({"memory_root": str(root)})
            self.assertEqual(default_cfg.curator_model, "gpt-5")
            self.assertEqual(default_cfg.openai_base_url, "https://api.openai.com/v1")
            self.assertEqual(default_cfg.curator_reasoning_effort, "low")

            self.assertTrue(is_reasoning_model("gpt-5"))
            self.assertTrue(is_reasoning_model("o3-mini"))
            self.assertFalse(is_reasoning_model("qwen3.8-flash"))

            sol_settings = build_model_settings("gpt-5", temperature=0.0, reasoning_effort="low")
            self.assertEqual(sol_settings.get("reasoning_effort"), "low")
            self.assertNotIn("temperature", sol_settings)

            std_settings = build_model_settings("qwen3.8-flash", temperature=0.2, reasoning_effort="low")
            self.assertEqual(std_settings.get("temperature"), 0.2)
            self.assertNotIn("reasoning_effort", std_settings)

            cfg = SkillbookConfig.parse({
                "memory_root": str(root),
                "max_source_calls": 0,
                "reflector_model": "qwen3.8-flash",
                "curator_model": "gpt-4o-mini",
                "openai_base_url": "https://api.example.invalid/v1",
                "reflector_reasoning_effort": "medium",
                "curator_reasoning_effort": None,
                "reflector_temperature": 0.2,
                "curator_max_requests": 6,
            })
            self.assertNotIn("exclude_self_run", cfg.to_dict())
            self.assertEqual(cfg.max_source_calls, 0)
            self.assertEqual(cfg.curator_model, "gpt-4o-mini")
            self.assertIsNone(cfg.curator_reasoning_effort)
            for legacy_val in (True, False):
                with self.assertRaisesRegex(ValueError, "unknown memory.skillbook setting"):
                    SkillbookConfig.parse({"memory_root": str(root), "exclude_self_run": legacy_val})
            with self.assertRaisesRegex(ValueError, "max_source_calls"):
                SkillbookConfig.parse({"memory_root": str(root), "max_source_calls": -1})
            with self.assertRaisesRegex(ValueError, "curation_mode"):
                SkillbookConfig.parse({"memory_root": str(root), "curation_mode": "invalid"})
            with self.assertRaisesRegex(ValueError, "reflector_reasoning_effort"):
                SkillbookConfig.parse({"memory_root": str(root), "reflector_reasoning_effort": "invalid"})

            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-env", "OPENAI_BASE_URL": "https://env.invalid/v1"}, clear=False):
                env = resolve_openai_env(cfg)
                self.assertEqual(env["api_key"], "sk-env")
                self.assertEqual(env["base_url"], "https://api.example.invalid/v1")

    def test_pattern_family_grouping_connects_related_patterns(self):
        self.assertEqual(set(PATTERN_FAMILIES), {
            "aggregation_scan_select",
            "norm_quant_elem",
            "indexed_memory",
            "tensor_core",
        })
        self.assertEqual(computation_pattern_family("ForeachNorm"), "aggregation_scan_select")
        self.assertEqual(computation_pattern_family("Cummin"), "aggregation_scan_select")
        self.assertEqual(computation_pattern_family("level2/arg_max"), "aggregation_scan_select")
        self.assertEqual(computation_pattern_family("prefix_scan"), "aggregation_scan_select")
        self.assertEqual(computation_pattern_family("AddRmsNormDynamicQuant"), "norm_quant_elem")
        self.assertEqual(computation_pattern_family("SwiGlu"), "norm_quant_elem")
        self.assertEqual(computation_pattern_family("UnsortedSegmentSum"), "indexed_memory")
        self.assertEqual(computation_pattern_family("AdaptiveAvgPool3D"), "tensor_core")
        self.assertEqual(computation_pattern("UnknownCustomOp"), "operator:unknowncustomop")
        self.assertEqual(computation_pattern_family("UnknownCustomOp"), "family:operator:unknowncustomop")

    def test_3_tier_speedup_classification_and_sub_001x_pitfall(self):
        self.assertEqual(classify_outcome_subkind("SUCCESS", 0.10), "positive_recipe")
        self.assertEqual(classify_outcome_subkind("SUCCESS", 1.45), "positive_recipe")
        self.assertEqual(classify_outcome_subkind("SUCCESS", 0.05), "correct_slow_baseline")
        self.assertEqual(classify_outcome_subkind("SUCCESS", 0.01), "correct_slow_baseline")
        self.assertEqual(classify_outcome_subkind("CORRECT_PERF_PARTIAL", None), "correct_slow_baseline")
        self.assertEqual(classify_outcome_subkind("CORRECT_PERF_PARTIAL", 0.15), "positive_recipe")
        self.assertEqual(classify_outcome_subkind("SUCCESS", 0.005), "negative_pitfall")
        self.assertEqual(classify_outcome_subkind("SUCCESS", None), "negative_pitfall")
        self.assertEqual(classify_outcome_subkind("COMPILE_ERROR", None), "negative_pitfall")
        self.assertEqual(classify_outcome_subkind("RUNTIME_ERROR", 0.5), "negative_pitfall")

    def test_strict_z0_and_hw_rule_donor_matching_and_no_downgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings(root)
            store = SkillbookStore(settings)

            # Z0: empty store has NO pre-populated hw-rule:* entries
            self.assertEqual(store.load(), {})
            self.assertTrue(store.handbook_path.is_file())
            self.assertIn("No Tier 1 entries recorded yet", store.handbook_path.read_text(encoding="utf-8"))

            # Stub kernel without AscendC API keywords does NOT instantiate any hw-rule:*
            stub_sha, stub_blob = _pack_files(root, "stub", {"op_kernel/k.cpp": "void ok() {}\n"})
            pub = ExperiencePublisher(
                settings, root / "run_stub", "Softmax", "910b2",
                source_loader=lambda d: stub_blob if d == stub_sha else b"",
            )
            sync_observed(pub, [{
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": stub_sha, "speedup": 0.5,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }])
            entries_after_stub = store.load()
            self.assertFalse(any(eid.startswith("hw-rule:") for eid in entries_after_stub))

            # Fast real AscendC kernel matching multiple rules instantiates ONLY matching hw-rule:*
            fast_sha, fast_blob = _pack_files(root, "fast", {
                "op_kernel/rms_norm.cpp": (
                    "void Kernel() {\n"
                    "  LocalTensor<float> xFp32 = tmpBuf.Get<float>();\n"
                    "  Cast(xFp32, xLocal, RoundMode::CAST_NONE, tileLen);\n"
                    "  PipeBarrier<PIPE_V>();\n"
                    "  ReduceSum<float>(outBuf, xFp32, workBuf, tileLen);\n"
                    "  DataCopyPad(yGm, yLocal, extParams, padParams);\n"
                    "}\n"
                ),
            })
            pub_fast = ExperiencePublisher(
                settings, root / "run_rms", "RmsNorm", "910b2",
                source_loader=lambda d: fast_blob if d == fast_sha else b"",
            )
            sync_observed(pub_fast, [{
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": fast_sha, "speedup": 2.4, "score_eligible": True,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }])
            entries_fast = store.load()
            self.assertEqual(len(HARDWARE_RULE_SPECS), 7)
            self.assertIn("hw-rule:910b2:vector-fp32-promote-and-inplace", entries_fast)
            self.assertIn("hw-rule:910b2:ub-32byte-align-and-tiling", entries_fast)
            self.assertIn("hw-rule:910b2:pipe-barrier-and-scalar-vector-sync", entries_fast)
            self.assertNotIn("hw-rule:910b2:host-tiling-struct-and-abi", entries_fast)
            fp32_rule = entries_fast["hw-rule:910b2:vector-fp32-promote-and-inplace"]
            self.assertEqual(fp32_rule["source_ref"], fast_sha)
            self.assertEqual(fp32_rule["speedup_vs_official"], 2.4)
            self.assertTrue(fp32_rule["score_eligible"])

            # Slower donor must NOT downgrade faster donor on hw-rule, while merging operators_observed
            slow_sha, slow_blob = _pack_files(root, "slow", {
                "op_kernel/gelu.cpp": (
                    "void GeluKernel() {\n"
                    "  LocalTensor<float> xFp32 = tmpBuf.Get<float>();\n"
                    "  Cast(xFp32, xLocal, RoundMode::CAST_NONE, tileLen);\n"
                    "}\n"
                ),
            })
            pub_slow = ExperiencePublisher(
                settings, root / "run_gelu", "Gelu", "910b2",
                source_loader=lambda d: slow_blob if d == slow_sha else b"",
            )
            sync_observed(pub_slow, [{
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": slow_sha, "speedup": 0.4, "score_eligible": True,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }])
            entries_after_slow = store.load()
            fp32_after = entries_after_slow["hw-rule:910b2:vector-fp32-promote-and-inplace"]
            self.assertEqual(fp32_after["source_ref"], fast_sha)
            self.assertEqual(fp32_after["speedup_vs_official"], 2.4)
            self.assertIn("rms_norm", fp32_after["operators_observed"])
            self.assertIn("gelu", fp32_after["operators_observed"])

    def test_write_admission_gate_and_lean_metadata_no_40kb_bloat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings(root)
            run_dir = root / "run"
            (run_dir / "sessions").mkdir(parents=True)
            (run_dir / "trials" / "t1").mkdir(parents=True)
            (run_dir / "sessions" / "s1.json").write_text(json.dumps({
                "session_id": "s1", "status": "completed", "intent": "try tiling",
            }))
            (run_dir / "trials" / "t1" / "tr1.json").write_text(json.dumps({
                "trial_id": "tr1", "status": "completed", "tool": "compile_check",
                "result": {"status": "FAILED"},
            }))

            sha_ok, blob_ok = _pack_files(root, "ok", {
                "op_kernel/k.cpp": "// huge pad\n" + ("// filler\n" * 6000) + "void ok() {}\n",
            })
            nodes = [
                {"node_id": "node-000001", "parent_id": "node-000000", "status": "GENERATION_ERROR",
                 "raw_result": {"compile_success": False}},
                {"node_id": "node-000002", "parent_id": "node-000000", "status": "STATIC_INVALID",
                 "raw_result": {"compile_success": False}},
                {"node_id": "node-000003", "parent_id": "node-000000", "status": "SUCCESS",
                 "source_sha256": sha_ok, "speedup": 1.25,
                 "correctness_passed_cases": 20, "correctness_total_cases": 20,
                 "raw_result": {
                     "compile_success": True,
                     "performance_completed": True,
                     "runtime": {"huge": "x" * 50000},
                     "cases": [{"case_id": f"c{i}", "passed": True} for i in range(50)],
                 }},
            ]
            pub = ExperiencePublisher(
                settings, run_dir, "Matmul", "910b2",
                source_loader=lambda d: blob_ok if d == sha_ok else b"",
            )
            finish_observed(pub, nodes)

            raw_skills_text = (Path(settings.memory_root) / "skills.json").read_text(encoding="utf-8")
            payload = json.loads(raw_skills_text)
            self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
            self.assertEqual(len(payload["skills"]), 1)
            self.assertNotIn("source_excerpt", raw_skills_text)
            self.assertNotIn("runtime", raw_skills_text)
            self.assertLess(len(raw_skills_text), 4096)

            sid, entry = next(iter(payload["skills"].items()))
            self.assertEqual(sid, "recipe:910b2:matrix_contraction:matmul")
            self.assertEqual(entry["authority"], "formal_evaluator")
            self.assertEqual(entry["node_id"], "node-000003")
            self.assertEqual(entry["operator"], "Matmul")
            self.assertEqual(entry["compute_pattern"], "matrix_contraction")
            self.assertEqual(entry["pattern_family"], "tensor_core")
            self.assertEqual(entry["hardware"], "910b2")
            self.assertEqual(entry["status"], "SUCCESS")
            self.assertEqual(entry["speedup_vs_official"], 1.25)
            self.assertEqual(entry["source_ref"], sha_ok)

            handbook_text = (Path(settings.memory_root) / "HANDBOOK.md").read_text(encoding="utf-8")
            self.assertIn("recipe:910b2:matrix_contraction:matmul", handbook_text)
            self.assertIn("tensor_core", handbook_text)

            with self.assertRaisesRegex(ValueError, "formal_evaluator"):
                pub.store.upsert_and_maintain([
                    {**_make_entry().model_dump(), "authority": "session_observation"},
                ])

    def test_llm_distiller_closed_loop_with_objective_usage_and_tier1_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings(root)
            run_dir = root / "run_cummin"

            store = SkillbookStore(settings)
            seed_helpful = _make_entry(
                subkind="positive_recipe",
                operator="Softmax",
                norm_op="softmax",
                pattern="normalization",
                family="norm_quant_elem",
                run_id="seed_run",
                node_id="node-000001",
                speedup=1.1,
                source_ref="a" * 64,
                snippet="void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n}",
            )
            seed_bad_baseline = _make_entry(
                subkind="correct_slow_baseline",
                operator="ArgMax",
                norm_op="arg_max",
                pattern="sort_select",
                family="aggregation_scan_select",
                run_id="seed_run_2",
                node_id="node-000001",
                status="CORRECT_PERF_PARTIAL",
                speedup=0.04,
                score_eligible=None,
                source_ref="b" * 64,
            )
            store.upsert_and_maintain([seed_helpful, seed_bad_baseline], hardware="910b2")

            atomic_write_json(run_dir / "recall_sessions" / "programmer__candidate-0001.json", {
                "calls": [{"status": "completed", "result": {"records": [seed_helpful.id, seed_bad_baseline.id]}}],
                "source_calls": [{"status": "completed", "manifest_only": False, "record_id": seed_helpful.id}],
            })

            sha_parent, blob_parent = _pack_files(root, "parent", {
                "op_kernel/k.cpp": "void Process() {\n  DataCopy(dst, src, tailBytes);\n}\n",
            })
            sha_child, blob_child = _pack_files(root, "child", {
                "op_kernel/k.cpp": "void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n}\n",
            })
            blobs = {sha_parent: blob_parent, sha_child: blob_child}

            prompts_seen: list[str] = []

            class MockOpenAIClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        prompts_seen.append(messages[-1]["content"])
                        payload = json.loads(messages[-1]["content"])
                        target_sub = payload["target_subkind"]
                        if target_sub == "negative_pitfall":
                            content = json.dumps({
                                "skip": False,
                                "title": "Unaligned DataCopy triggers EZ8802 on 910B2",
                                "trigger_condition": "Cummin tail blocks not 32B-aligned",
                                "hardware_constraint": "910B2 MTE2 DataCopy requires 32B count alignment.",
                                "strategy_rule": "Replace DataCopy with DataCopyPad for non-32B tails.",
                                "code_snippet": "// file: op_kernel/k.cpp\nDataCopy(dst, src, tailBytes);",
                                "keywords": ["910b2", "datacopy", "ez8802"],
                                "tier1_card": None,
                            })
                        else:
                            content = json.dumps({
                                "skip": False,
                                "title": "Cummin DataCopyPad tail-safe kernel",
                                "trigger_condition": "Cummin prefix_scan on arbitrary tail lengths on 910B2",
                                "hardware_constraint": "910B2 DataCopy traps on non-32B tails; use DataCopyPad.",
                                "strategy_rule": "Replace unaligned DataCopy with DataCopyPad(dst, src, extParams, padParams).",
                                "code_snippet": "--- a/op_kernel/k.cpp\n+++ b/op_kernel/k.cpp\n-  DataCopy(dst, src, tailBytes);\n+  DataCopyPad(dst, src, extParams, padParams);",
                                "keywords": ["910b2", "datacopypad", "cummin", "prefix_scan"],
                                "tier1_card": {
                                    "subkind": "hw_verified_repair",
                                    "stage": "runtime",
                                    "title": "Fix EZ8802 unaligned DataCopy using DataCopyPad",
                                    "trigger_condition": "EZ8802 runtime error on non-32B tail transfers",
                                    "hardware_constraint": "910B2 MTE2 requires 32B alignment for regular DataCopy.",
                                    "strategy_rule": "Switch tail transfers from DataCopy to DataCopyPad with DataCopyExtParams.",
                                    "code_snippet": "-  DataCopy(dst, src, tailBytes);\n+  DataCopyPad(dst, src, extParams, padParams);",
                                    "keywords": ["ez8802", "datacopypad"],
                                },
                            })
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

                chat = SimpleNamespace(completions=_Completions())

            pub = ExperiencePublisher(
                settings, run_dir, "Cummin", "910b2",
                source_loader=blobs.__getitem__,
                llm_client=MockOpenAIClient(),
            )
            nodes = [
                {
                    "node_id": "node-000001", "parent_id": "node-000000", "status": "RUNTIME_ERROR",
                    "source_sha256": sha_parent,
                    "raw_result": {"compile_success": True, "error": "EZ8802 unaligned DataCopy"},
                },
                {
                    "node_id": "node-000002", "parent_id": "node-000001", "status": "SUCCESS",
                    "source_sha256": sha_child, "speedup": 1.42,
                    "correctness_passed_cases": 20, "correctness_total_cases": 20,
                    "agent_claim": "Replaced DataCopy with DataCopyPad.",
                    "raw_result": {"compile_success": True, "performance_completed": True},
                },
            ]
            sessions = [{"session_id": "candidate-0001", "node_id": "node-000002", "node_archive_sha256": sha_child}]
            sync_observed(pub, nodes, sessions)

            self.assertEqual(len(prompts_seen), 2)
            child_prompt = prompts_seen[1]
            self.assertIn("-  DataCopy(dst, src, tailBytes);", child_prompt)
            self.assertIn("+  DataCopyPad(dst, src, extParams, padParams);", child_prompt)
            self.assertIn(seed_helpful.id, child_prompt)

            entries = pub.store.load()
            self.assertIn("recipe:910b2:prefix_scan:cummin", entries)
            self.assertTrue(any(k.startswith("pitfall:910b2:prefix_scan:cummin:") for k in entries))
            self.assertTrue(any(k.startswith("hw-repair:910b2:runtime:") for k in entries))
            self.assertEqual(entries[seed_helpful.id]["recalled_count"], 1)
            self.assertEqual(entries[seed_helpful.id]["source_read_count"], 1)
            self.assertEqual(entries[seed_helpful.id]["helpful_count"], 1)
            self.assertEqual(entries[seed_bad_baseline.id]["recalled_count"], 1)
            # Un-adopted recalled card must NOT free-ride helpful_count
            self.assertEqual(entries[seed_bad_baseline.id]["helpful_count"], 0)
            self.assertEqual(entries[seed_bad_baseline.id]["ignored_noop_count"], 1)
            self.assertEqual(pub.state["published"]["node-000002"]["curation_engine"], "llm_handbook_distiller")

            # Idempotent re-sync does not double-count usage or duplicate entries
            before_count = len(entries)
            sync_observed(pub, nodes, sessions)
            after_entries = pub.store.load()
            self.assertEqual(len(after_entries), before_count)
            self.assertEqual(after_entries[seed_helpful.id]["recalled_count"], 1)
            self.assertEqual(after_entries[seed_helpful.id]["helpful_count"], 1)

    def test_custom_openai_style_client_and_error_recovery_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings(root)
            calls = {"count": 0}

            class MockOpenAIClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        calls["count"] += 1
                        if calls["count"] == 1:
                            raise RuntimeError("transient LLM gateway 503")
                        msg = SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "Include op_def_registry.h",
                            "trigger_condition": "Gelu compile failure",
                            "hardware_constraint": "CANN OpDef requires register/op_def_registry.h",
                            "strategy_rule": "Include <register/op_def_registry.h> in op_host.",
                            "code_snippet": "#include <register/op_def_registry.h>",
                            "keywords": ["op_def_registry", "compile"],
                        }))
                        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

                chat = SimpleNamespace(completions=_Completions())

            node = {
                "node_id": "node-000001", "parent_id": "node-000000", "status": "COMPILE_ERROR",
                "source_sha256": "b" * 64,
                "raw_result": {"compile_success": False, "error": "missing op_def_registry.h"},
            }
            pub = ExperiencePublisher(
                settings, root / "run", "Gelu", "910b2", llm_client=MockOpenAIClient(),
            )
            sync_observed(pub, [node])
            self.assertIn("node-000001", pub.state["errors"])
            self.assertNotIn("node-000001", pub.state["published"])

            resumed = ExperiencePublisher(
                settings, root / "run", "Gelu", "910b2", llm_client=MockOpenAIClient(),
            )
            sync_observed(resumed, [node])
            self.assertNotIn("node-000001", resumed.state["errors"])
            self.assertIn("node-000001", resumed.state["published"])

    def test_curated_invariants_champion_baseline_suppression_and_pitfall_caps(self):
        entries: dict[str, dict] = {}
        # Slow baseline + two positive recipes for Softmax -> keep ONLY champion positive_recipe
        slow_base = _make_entry(
            subkind="correct_slow_baseline",
            operator="Softmax", norm_op="softmax", pattern="normalization", family="norm_quant_elem",
            speedup=0.05, status="SUCCESS", score_eligible=True, curation_mode="raw", node_id="n1",
        )
        pos_mid = _make_entry(
            subkind="positive_recipe",
            operator="Softmax", norm_op="softmax", pattern="normalization", family="norm_quant_elem",
            speedup=0.8, status="SUCCESS", score_eligible=True, curation_mode="raw", node_id="n2",
        )
        pos_champ = _make_entry(
            subkind="positive_recipe",
            operator="Softmax", norm_op="softmax", pattern="normalization", family="norm_quant_elem",
            speedup=1.75, status="SUCCESS", score_eligible=True, curation_mode="raw", node_id="n3",
        )
        for e in (slow_base, pos_mid, pos_champ):
            entries[e.id] = e.model_dump()

        # 3 pitfalls for Cummin (should cap at MAX_PITFALLS_PER_OP=2) + 20 pitfalls across 12 ops (total <= 16)
        for i in range(3):
            p = _make_entry(
                subkind="negative_pitfall",
                operator="Cummin", norm_op="cummin", pattern="prefix_scan", family="aggregation_scan_select",
                status="RUNTIME_ERROR", speedup=None, sig_hash=f"sigcum{i}", stage="runtime",
                diag=f"error {i}", curation_mode="raw", node_id=f"nc{i}",
            )
            entries[p.id] = p.model_dump()
        for op_idx in range(12):
            for p_idx in range(2):
                p = _make_entry(
                    subkind="negative_pitfall",
                    operator=f"Op{op_idx}", norm_op=f"op_{op_idx}", pattern="elementwise", family="norm_quant_elem",
                    status="COMPILE_ERROR", speedup=None, sig_hash=f"sig_{op_idx}_{p_idx}", stage="compile",
                    diag=f"compile err {op_idx}", curation_mode="raw", node_id=f"no{op_idx}_{p_idx}",
                )
                entries[p.id] = p.model_dump()

        curated = maintain_handbook_invariants(entries, hardware="910b2")
        active_softmax = [
            e for e in curated.values()
            if e.get("tier") == "pattern_recipe"
            and e.get("normalized_operator") == "softmax"
            and e.get("active", True) is not False
        ]
        retired_softmax = [
            e for e in curated.values()
            if e.get("tier") == "pattern_recipe"
            and e.get("normalized_operator") == "softmax"
            and e.get("lifecycle_state") == "retired"
        ]
        self.assertEqual(len(active_softmax), 1)
        self.assertEqual(active_softmax[0]["subkind"], "positive_recipe")
        self.assertEqual(active_softmax[0]["speedup_vs_official"], 1.75)
        self.assertEqual(len(retired_softmax), 2)
        self.assertTrue(all(e.get("lifecycle_reason") == "superseded_same_op" for e in retired_softmax))

        cummin_pitfalls = [
            e for e in curated.values()
            if e.get("normalized_operator") == "cummin" and e.get("subkind") == "negative_pitfall"
        ]
        self.assertLessEqual(len(cummin_pitfalls), MAX_PITFALLS_PER_OP)
        all_pitfalls = [e for e in curated.values() if e.get("subkind") == "negative_pitfall"]
        self.assertLessEqual(len(all_pitfalls), MAX_TOTAL_PITFALLS)

    def test_concurrent_upsert_does_not_drop_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = self.settings(Path(tmp))
            store = SkillbookStore(settings)

            def worker(idx: int) -> list[str]:
                entry = _make_entry(
                    subkind="positive_recipe",
                    operator=f"WorkerOp{idx}",
                    norm_op=f"worker_op_{idx}",
                    pattern="elementwise",
                    family="norm_quant_elem",
                    run_id=f"run-{idx}",
                    node_id="node-000001",
                    speedup=1.1 + idx * 0.05,
                    source_ref=f"{idx:064d}",
                )
                _, touched = store.upsert_and_maintain([entry], hardware="910b2")
                return touched

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(worker, range(8)))

            all_ids = [sid for batch in results for sid in batch]
            self.assertEqual(len(all_ids), 8)
            self.assertEqual(len(set(all_ids)), 8)
            loaded = store.load()
            self.assertEqual(len(loaded), 8)

    def test_source_authorization_roundtrip_and_resume_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            values = {"memory_root": str(Path(tmp) / "lib"),
                      "source_run_dirs": [str(Path(tmp) / "donor")]}
            Path(values["memory_root"]).mkdir()
            Path(values["source_run_dirs"][0]).mkdir()
            settings = SkillbookConfig.parse(values)
            self.assertEqual(SkillbookConfig.parse(settings.to_dict()).source_run_dirs,
                             values["source_run_dirs"])
            with patch.dict(os.environ):
                config = {"agent": {"skillbook": settings.to_dict()}, "experiment": {
                    "evaluation_runtime_root": "/runtime", "evaluation_harness_root": "/harness",
                    "isolation_launcher": "/launcher"}}
                manifest = prepare_experiment(config, Path(tmp))
                self.assertEqual(manifest["memory_backend"]["source_run_dirs"], values["source_run_dirs"])
                config["agent"]["skillbook"]["source_run_dirs"] = []
                with self.assertRaisesRegex(ValueError, "changed on resume"):
                    prepare_experiment(config, Path(tmp))

    def test_context_keeps_latest_failure_as_a_whole_record(self):
        memory = SearchMemory()
        for i in range(5):
            memory.add_root(f"OLD_{i} " + "x" * 790)
        memory.add(1, "child", "errors_and_corrections", "LATEST_FAILURE: reassess the mechanism")
        nodes = {"child": SimpleNamespace(parent_id=ROOT_NODE_ID), ROOT_NODE_ID: SimpleNamespace(parent_id=None)}
        excerpt = memory.excerpt(SimpleNamespace(get=nodes.__getitem__), "child", max_chars=2000)
        self.assertIn("LATEST_FAILURE: reassess the mechanism", excerpt)
        self.assertNotIn("OLD_0", excerpt)

    def test_full_source_passed_under_45k_and_prioritized_over_45k(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings(root)
            run_dir = root / "run_full_src"
            kernel_code = "void KernelImpl() {\n" + ("  float tmp = 1.0f;\n" * 260) + "  // KERNEL_TAIL_MARKER\n}\n"
            host_code = "void TilingFunc() {\n" + ("  int tile = 64;\n" * 260) + "  // HOST_TAIL_MARKER\n}\n"
            header_code = "struct TilingData {\n  int n;\n};\n// HEADER_TAIL_MARKER\n"
            sha_small, blob_small = _pack_files(root, "under45k", {
                "op_host/tiling.h": header_code,
                "op_host/rms_norm.cpp": host_code,
                "op_kernel/rms_norm.cpp": kernel_code,
            })

            captured: list[str] = []

            class MockClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        captured.append(messages[-1]["content"])
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "RmsNorm fp32 kernel",
                            "trigger_condition": "RmsNorm on 910B2",
                            "hardware_constraint": "32B UB alignment",
                            "strategy_rule": "Use PipeBarrier<PIPE_V>() after ReduceSum.",
                            "code_snippet": "void KernelImpl() {}",
                            "keywords": ["rms_norm"],
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            pub = ExperiencePublisher(
                settings, run_dir, "RmsNorm", "910b2",
                source_loader=lambda d: blob_small if d == sha_small else b"",
                llm_client=MockClient(),
            )
            sync_observed(pub, [{
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": sha_small, "speedup": 1.1,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }])
            self.assertEqual(len(captured), 1)
            self.assertIn("KERNEL_TAIL_MARKER", captured[0])
            self.assertIn("HOST_TAIL_MARKER", captured[0])
            self.assertIn("HEADER_TAIL_MARKER", captured[0])

            huge_header = "struct Huge {\n" + ("  int pad;\n" * 3500) + "};\n"
            huge_host = "void Host() {\n" + ("  int h = 1;\n" * 3500) + "}\n"
            k_code = "void CoreKernel() {\n  PipeBarrier<PIPE_ALL>();\n}\n"
            sha_huge, blob_huge = _pack_files(root, "over45k", {
                "op_host/huge.h": huge_header,
                "op_host/huge.cpp": huge_host,
                "op_kernel/core.cpp": k_code,
            })
            pub_huge = ExperiencePublisher(
                settings, root / "run_huge_src", "RmsNorm", "910b2",
                source_loader=lambda d: blob_huge if d == sha_huge else b"",
                allow_llm=False,
            )
            diff_preview = pub_huge._source_diff_for_node(
                None, {"source_ref": sha_huge, "run_id": pub_huge.run_id}
            )
            self.assertIn("PipeBarrier<PIPE_ALL>();", diff_preview)
            self.assertLessEqual(len(diff_preview), 46000)

    def test_clean_cpp_snippets_comment_stripping_and_direct_launch_hw_rule(self):
        from control_plane.memory.handbook_curation import (
            HARDWARE_RULE_SPECS,
            build_hw_rule_entry,
            donor_matches_hw_rule,
        )

        spec_by_id = {s.record_id: s for s in HARDWARE_RULE_SPECS}
        red_spec = spec_by_id["hw-rule:910b2:reduction-scan-bitmask-and-nan"]
        abi_spec = spec_by_id["hw-rule:910b2:host-tiling-struct-and-abi"]

        # C/C++ comments mentioning WholeReduceMax must NOT falsely trigger reduction-scan rule
        donor_stub = {
            "status": "SUCCESS",
            "speedup_vs_official": 1.2,
            "source_ref": "c" * 64,
            "operator": "RmsNorm",
        }
        comment_only_files = {
            "op_kernel/rms_norm.cpp": (
                "// Do NOT use WholeReduceMax here; Compare( is unrelated\n"
                "/* Multi-line ReduceMax and Select( mention */\n"
                "void RmsKernel() { ACLRT_LAUNCH_KERNEL(rms)(1, 0, stream, ws); }\n"
            ),
            "op_plugin/direct.cpp": (
                "TORCH_LIBRARY_IMPL(npu_custom, PrivateUse1, m) {}\n"
                "auto ws = GetSysWorkSpacePtr(tiling);\n"
            ),
        }
        self.assertFalse(donor_matches_hw_rule(red_spec, donor_stub, comment_only_files))
        self.assertTrue(donor_matches_hw_rule(abi_spec, donor_stub, comment_only_files))

        # build_hw_rule_entry without donor_files must NOT copy a diff from donor_entry
        diff_donor = {
            **donor_stub,
            "code_snippet": "--- a/op_kernel/k.cpp\n+++ b/op_kernel/k.cpp\n@@ -1 +1 @@\n+ACLRT_LAUNCH_KERNEL(x);\n",
        }
        built_no_files = build_hw_rule_entry(abi_spec, hardware="910b2", donor_entry=diff_donor, donor_files=None)
        self.assertNotIn("--- a/", built_no_files.code_snippet)
        self.assertEqual(built_no_files.code_snippet, abi_spec.fallback_snippet)

        built_with_files = build_hw_rule_entry(
            abi_spec, hardware="910b2", donor_entry=diff_donor, donor_files=comment_only_files,
        )
        self.assertIn("ACLRT_LAUNCH_KERNEL", built_with_files.code_snippet)

        # Positive recipe prefers clean .cpp code over parent->child unified diff, and strips /data/ links
        with tempfile.TemporaryDirectory() as tmp:
            settings = self.settings(Path(tmp))
            seen_payloads: list[dict[str, object]] = []

            class MockDiffClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        seen_payloads.append(json.loads(messages[-1]["content"]))
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "RmsNorm direct-launch recipe",
                            "trigger_condition": "RmsNorm [log](/data/run/log.txt) on 910B2",
                            "hardware_constraint": "Use 32B aligned UB buffers",
                            "strategy_rule": "Use PipeBarrier<PIPE_V>() per [report](file:///tmp/r.md).",
                            # Deliberately return a unified diff from LLM to test clean .cpp guard
                            "code_snippet": "--- a/op_kernel/rms_norm.cpp\n+++ b/op_kernel/rms_norm.cpp\n@@ -1 +1 @@\n+foo;\n",
                            "keywords": ["rms_norm"],
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            parent_files = {"op_kernel/rms_norm.cpp": "void Process() {\n  int old = 0;\n}\n"}
            child_files = {
                "op_kernel/rms_norm.cpp": (
                    "void Process() {\n"
                    "  PipeBarrier<PIPE_V>();\n"
                    "  DataCopyPad(dst, src, extParams, padParams);\n"
                    "}\n"
                )
            }
            rec = {
                "authority": "formal_evaluator",
                "run_id": "run_clean",
                "candidate_id": "node-000002",
                "parent_id": "node-000001",
                "operator": "RmsNorm",
                "hardware": "910b2",
                "status": "SUCCESS",
                "speedup_vs_official": 1.35,
                "score_eligible": True,
                "correctness_passed_cases": 20,
                "correctness_total_cases": 20,
                "source_ref": "d" * 64,
                "diagnostic_excerpt": "See [compile](/data/ascend_exp/runs/c.log) for details",
            }
            det_only = AscendHandbookDistiller(settings, allow_llm=False)
            det_entries, _, _, _ = det_only.distill(
                record=rec,
                parent_record={"status": "COMPILE_ERROR", "source_ref": "e" * 64},
                child_files=child_files,
                parent_files=parent_files,
            )
            self.assertEqual(len(det_entries), 1)
            self.assertNotIn("--- a/", det_entries[0].code_snippet)
            self.assertIn("DataCopyPad", det_entries[0].code_snippet)
            self.assertNotIn("/data/", det_entries[0].diagnostic_summary)
            self.assertIn("`compile`", det_entries[0].diagnostic_summary)

            llm_distiller = AscendHandbookDistiller(settings, llm_client=MockDiffClient(), allow_llm=True)
            llm_entries, _, _, _ = llm_distiller.distill(
                record=rec,
                parent_record={"status": "COMPILE_ERROR", "source_ref": "e" * 64},
                child_files=child_files,
                parent_files=parent_files,
            )
            self.assertEqual(len(seen_payloads), 1)
            self.assertIn("DataCopyPad", str(seen_payloads[0]["source_or_diff"]))
            self.assertTrue(seen_payloads[0].get("source_manifest_index"))
            self.assertIn("+  DataCopyPad", str(seen_payloads[0]["parent_to_child_diff"]))
            self.assertNotIn("--- a/", llm_entries[0].code_snippet)
            self.assertIn("DataCopyPad", llm_entries[0].code_snippet)
            self.assertNotIn("/data/", llm_entries[0].trigger_condition)
            self.assertNotIn("file://", llm_entries[0].strategy_rule)

    def test_online_sync_backfills_usage_and_feedback_without_redistill_and_autoloads_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings(root)
            store = SkillbookStore(settings)
            seed_e = _make_entry(
                subkind="positive_recipe",
                operator="RmsNorm", norm_op="rms_norm", pattern="normalization", family="norm_quant_elem",
                run_id="donor_rms", node_id="node-000001", speedup=1.2, source_ref="a" * 64,
                snippet="void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n}",
            )
            store.upsert_and_maintain([seed_e], hardware="910b2")

            sha_child, blob_child = _pack_files(root, "child_usage", {
                "op_kernel/k.cpp": "void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n}\n",
            })

            llm_calls = {"count": 0}

            class CountingClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        llm_calls["count"] += 1
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": "Gelu vectorized kernel",
                            "trigger_condition": "Gelu on 910B2",
                            "hardware_constraint": "Use 32B alignment",
                            "strategy_rule": "Use DataCopyPad for tail copies.",
                            "code_snippet": "void Process() {}",
                            "keywords": ["gelu", "datacopypad"],
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            run_dir = root / "run_online"
            atomic_write_json(run_dir / "recall_sessions" / "programmer__candidate-0001.json", {
                "calls": [{"status": "completed", "result": {"records": [seed_e.id]}}],
                "source_calls": [{"status": "completed", "manifest_only": False, "record_id": seed_e.id}],
            })
            node = {
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": sha_child, "speedup": 1.4,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }
            pub = ExperiencePublisher(
                settings, run_dir, "Gelu", "910b2",
                source_loader=lambda d: blob_child if d == sha_child else b"",
                llm_client=CountingClient(),
            )
            # Simulate live online sync with missing sessions=()
            sync_observed(pub, [node], sessions=())
            self.assertEqual(llm_calls["count"], 1)
            mid_entries = store.load()
            self.assertEqual(mid_entries[seed_e.id]["recalled_count"], 0)
            self.assertEqual(mid_entries[seed_e.id]["source_read_count"], 0)
            self.assertEqual(mid_entries[seed_e.id]["helpful_count"], 0)

            # Now write session binding and invoke finish() -> backfills usage WITHOUT re-calling LLM
            atomic_write_json(run_dir / "sessions" / "candidate-0001.json", {
                "session_id": "candidate-0001", "node_id": "node-000001", "node_archive_sha256": sha_child,
            })
            finish_observed(pub, [node])
            self.assertEqual(llm_calls["count"], 1)
            after_finish = store.load()
            self.assertEqual(after_finish[seed_e.id]["recalled_count"], 1)
            self.assertEqual(after_finish[seed_e.id]["source_read_count"], 1)
            self.assertEqual(after_finish[seed_e.id]["helpful_count"], 1)

            # Verify omitted sessions (sessions=None) on sync(nodes) auto-loads sessions/*.json
            run_dir2 = root / "run_autoload"
            atomic_write_json(run_dir2 / "recall_sessions" / "programmer__candidate-0002.json", {
                "calls": [{"status": "completed", "result": {"records": [seed_e.id]}}],
                "source_calls": [{"status": "completed", "manifest_only": False, "record_id": seed_e.id}],
            })
            atomic_write_json(run_dir2 / "sessions" / "candidate-0002.json", {
                "session_id": "candidate-0002", "node_id": "node-000001", "node_archive_sha256": sha_child,
            })
            pub2 = ExperiencePublisher(
                settings, run_dir2, "Cummin", "910b2",
                source_loader=lambda d: blob_child if d == sha_child else b"",
                allow_llm=False,
            )
            sync_observed(pub2, [node])
            after_autoload = store.load()
            self.assertEqual(after_autoload[seed_e.id]["recalled_count"], 2)
            self.assertEqual(after_autoload[seed_e.id]["source_read_count"], 2)
            self.assertEqual(after_autoload[seed_e.id]["helpful_count"], 2)

    def test_slow_preferred_baseline_does_not_overwrite_positive_recipe_hw_rule_donor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self.settings(root)
            store = SkillbookStore(settings)

            softmax_sha, softmax_blob = _pack_files(root, "softmax", {
                "op_kernel/softmax.cpp": (
                    "void SoftmaxKernel() {\n"
                    "  WholeReduceMax(dst, src, work, 256);\n"
                    "}\n"
                ),
            })
            pub_soft = ExperiencePublisher(
                settings, root / "run_softmax", "Softmax", "910b2",
                source_loader=lambda d: softmax_blob if d == softmax_sha else b"",
                allow_llm=False,
            )
            sync_observed(pub_soft, [{
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": softmax_sha, "speedup": 0.58, "score_eligible": True,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }])
            rule_id = "hw-rule:910b2:reduction-scan-bitmask-and-nan"
            after_soft = store.load()
            self.assertEqual(after_soft[rule_id]["source_ref"], softmax_sha)
            self.assertEqual(after_soft[rule_id]["speedup_vs_official"], 0.58)

            # Preferred operator ArgMax with slow correctness baseline (0.056x) must NOT overwrite 0.58x positive_recipe
            argmax_slow_sha, argmax_slow_blob = _pack_files(root, "argmax_slow", {
                "op_kernel/argmax.cpp": (
                    "void ArgMaxSlow() {\n"
                    "  WholeReduceMax(dst, src, work, 256);\n"
                    "}\n"
                ),
            })
            pub_arg_slow = ExperiencePublisher(
                settings, root / "run_argmax_slow", "ArgMax", "910b2",
                source_loader=lambda d: argmax_slow_blob if d == argmax_slow_sha else b"",
                allow_llm=False,
            )
            sync_observed(pub_arg_slow, [{
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": argmax_slow_sha, "speedup": 0.056, "score_eligible": True,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }])
            after_slow = store.load()
            self.assertEqual(after_slow[rule_id]["source_ref"], softmax_sha)
            self.assertEqual(after_slow[rule_id]["speedup_vs_official"], 0.58)
            self.assertIn("arg_max", after_slow[rule_id]["operators_observed"])

            # A >=0.10x positive_recipe from preferred ArgMax cleanly upgrades the rule donor
            argmax_fast_sha, argmax_fast_blob = _pack_files(root, "argmax_fast", {
                "op_kernel/argmax.cpp": (
                    "void ArgMaxFast() {\n"
                    "  WholeReduceMax(dst, src, work, 512);\n"
                    "}\n"
                ),
            })
            pub_arg_fast = ExperiencePublisher(
                settings, root / "run_argmax_fast", "ArgMax", "910b2",
                source_loader=lambda d: argmax_fast_blob if d == argmax_fast_sha else b"",
                allow_llm=False,
            )
            sync_observed(pub_arg_fast, [{
                "node_id": "node-000001", "parent_id": "node-000000", "status": "SUCCESS",
                "source_sha256": argmax_fast_sha, "speedup": 1.35, "score_eligible": True,
                "correctness_passed_cases": 20, "correctness_total_cases": 20,
                "raw_result": {"compile_success": True, "performance_completed": True},
            }])
            after_fast = store.load()
            self.assertEqual(after_fast[rule_id]["source_ref"], argmax_fast_sha)
            self.assertEqual(after_fast[rule_id]["speedup_vs_official"], 1.35)

    def test_v4_m1_causal_attribution_hard_gates_and_anti_hallucination(self):
        from control_plane.memory.handbook_curation import (
            CardAttributionVerdict,
            verify_card_attributions,
        )

        # Two recalled cards: card_a introduces DataCopyPad + PipeBarrier; card_b mentions Mmad
        card_a = _make_entry(
            operator="RmsNorm", norm_op="rms_norm", pattern="normalization", family="norm_quant_elem",
            snippet="void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n  PipeBarrier<PIPE_V>();\n}",
        ).model_dump()
        card_b = _make_entry(
            operator="Matmul", norm_op="matmul", pattern="cube_matmul", family="cube_attention",
            snippet="void CubeLoop() {\n  Mmad(cLocal, aLocal, bLocal, mmadParams);\n}",
        ).model_dump()
        recalled_entries = [card_a, card_b]
        child_files = {
            "op_kernel/k.cpp": "void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n  PipeBarrier<PIPE_V>();\n}\n"
        }
        diff_text = (
            "--- a/op_kernel/k.cpp\n+++ b/op_kernel/k.cpp\n@@ -1,3 +1,4 @@\n"
            " void Process() {\n"
            "-  DataCopy(dst, src, 256);\n"
            "+  DataCopyPad(dst, src, extParams, padParams);\n"
            "+  PipeBarrier<PIPE_V>();\n"
            " }\n"
        )

        # 1. LLM claims BOTH are ADOPTED_HELPFUL on an improved child -> card_b MUST be downgraded to IGNORED_NOOP
        verdicts = verify_card_attributions(
            raw_verdicts=[
                CardAttributionVerdict(
                    card_id=card_a["id"], verdict="ADOPTED_HELPFUL",
                    evidence_summary="Added DataCopyPad and PipeBarrier<PIPE_V>",
                    matched_symbols=["DataCopyPad", "PipeBarrier"],
                ),
                CardAttributionVerdict(
                    card_id=card_b["id"], verdict="ADOPTED_HELPFUL",
                    evidence_summary="Hallucinated Mmad usage",
                    matched_symbols=["Mmad"],
                ),
            ],
            recalled_entries=recalled_entries,
            source_read_ids=[card_a["id"]],
            record={"operator": "Gelu", "status": "SUCCESS", "speedup_vs_official": 1.45},
            parent_record={"status": "SUCCESS", "speedup_vs_official": 1.10},
            parent_to_child_diff=diff_text,
            child_files=child_files,
        )
        by_id = {v.card_id: v for v in verdicts}
        self.assertEqual(by_id[card_a["id"]].verdict, "ADOPTED_HELPFUL")
        self.assertEqual(by_id[card_b["id"]].verdict, "IGNORED_NOOP")
        self.assertIn("no_code_diff_match", by_id[card_b["id"]].downgraded_reason)

        # 2. Failed child MUST NOT grant ADOPTED_HELPFUL even when symbols match; ADOPTED_HARMFUL is allowed
        fail_verdicts = verify_card_attributions(
            raw_verdicts=[
                CardAttributionVerdict(
                    card_id=card_a["id"], verdict="ADOPTED_HELPFUL",
                    evidence_summary="Used DataCopyPad", matched_symbols=["DataCopyPad"],
                ),
            ],
            recalled_entries=[card_a],
            source_read_ids=[card_a["id"]],
            record={"operator": "Gelu", "status": "RUNTIME_ERROR", "speedup_vs_official": None},
            parent_record={"status": "SUCCESS", "speedup_vs_official": 1.10},
            parent_to_child_diff=diff_text,
            child_files=child_files,
        )
        self.assertEqual(fail_verdicts[0].verdict, "IGNORED_NOOP")
        self.assertTrue(fail_verdicts[0].downgraded_reason)

        harm_verdicts = verify_card_attributions(
            raw_verdicts=[
                CardAttributionVerdict(
                    card_id=card_a["id"], verdict="ADOPTED_HARMFUL",
                    evidence_summary="DataCopyPad caused OOB", matched_symbols=["DataCopyPad"],
                ),
            ],
            recalled_entries=[card_a],
            source_read_ids=[card_a["id"]],
            record={"operator": "Gelu", "status": "RUNTIME_ERROR", "speedup_vs_official": None},
            parent_record={"status": "SUCCESS", "speedup_vs_official": 1.10},
            parent_to_child_diff=diff_text,
            child_files=child_files,
        )
        self.assertEqual(harm_verdicts[0].verdict, "ADOPTED_HARMFUL")

        # 3. Improved child MUST NOT assign ADOPTED_HARMFUL
        no_harm_on_gain = verify_card_attributions(
            raw_verdicts=[
                CardAttributionVerdict(
                    card_id=card_a["id"], verdict="ADOPTED_HARMFUL",
                    evidence_summary="Spurious harm", matched_symbols=["DataCopyPad"],
                ),
            ],
            recalled_entries=[card_a],
            source_read_ids=[card_a["id"]],
            record={"operator": "Gelu", "status": "SUCCESS", "speedup_vs_official": 1.60},
            parent_record={"status": "SUCCESS", "speedup_vs_official": 1.10},
            parent_to_child_diff=diff_text,
            child_files=child_files,
        )
        self.assertEqual(no_harm_on_gain[0].verdict, "IGNORED_NOOP")
        self.assertTrue(no_harm_on_gain[0].downgraded_reason)

    def test_v4_m1_lifecycle_state_machine_quarantine_retire_and_hw_rule_protection(self):
        from control_plane.memory.handbook_curation import apply_lifecycle_transitions

        # Card 1: high harmful ratio -> quarantine (b=2, ratio>=0.40) -> retired (b=4, ratio>=0.50)
        harmful = _make_entry(operator="BadOp", norm_op="bad_op").model_dump()
        harmful.update({"recalled_count": 5, "adopted_helpful_count": 1, "adopted_harmful_count": 2, "helpful_count": 1, "harmful_count": 2})

        # Card 2: high recall, zero adoption, low source reads -> quarantine (rec>=25) -> retired (rec>=45)
        noise = _make_entry(operator="NoiseOp", norm_op="noise_op").model_dump()
        noise.update({"recalled_count": 26, "adopted_helpful_count": 0, "adopted_harmful_count": 0, "source_read_count": 0})

        # Card 3: hw_constraint_rule with high recall & zero adoption -> protected from zero-adoption retirement
        hw_rule = _make_entry(
            subkind="hw_constraint_rule", operator="RmsNorm", norm_op="rms_norm",
            node_id="ub-32byte-align-and-tiling",
        ).model_dump()
        hw_rule.update({"recalled_count": 60, "adopted_helpful_count": 0, "adopted_harmful_count": 0, "source_read_count": 0})

        entries = {harmful["id"]: harmful, noise["id"]: noise, hw_rule["id"]: hw_rule}
        # First pass: harmful & noise enter quarantine
        step1 = apply_lifecycle_transitions(entries)
        self.assertEqual(step1[harmful["id"]]["lifecycle_state"], "quarantine")
        self.assertEqual(step1[noise["id"]]["lifecycle_state"], "quarantine")

        # Second pass: increase harmful / recall counters while quarantined -> promote to retired; hw_rule NOT retired
        step1[harmful["id"]]["adopted_harmful_count"] = 5
        step1[harmful["id"]]["harmful_count"] = 5
        step1[noise["id"]]["recalled_count"] = 48
        step1[hw_rule["id"]]["recalled_count"] = 80
        step2 = apply_lifecycle_transitions(step1)
        self.assertEqual(step2[harmful["id"]]["lifecycle_state"], "retired")
        self.assertFalse(step2[harmful["id"]]["active"])
        self.assertEqual(step2[noise["id"]]["lifecycle_state"], "retired")
        self.assertFalse(step2[noise["id"]]["active"])
        self.assertNotEqual(step2[hw_rule["id"]]["lifecycle_state"], "retired")
        self.assertTrue(step2[hw_rule["id"]]["active"])

    def test_v4_m2_llm_first_skeleton_validation_and_deterministic_fallback(self):
        from control_plane.memory.handbook_curation import (
            build_source_manifest_index,
            extract_semantic_code_skeleton,
            validate_semantic_code_skeleton,
        )

        files = {
            "op_kernel/rms_norm_kernel.cpp": (
                "#include \"kernel_operator.h\"\n"
                "using namespace AscendC;\n"
                "class KernelRmsNorm {\n"
                "public:\n"
                "  __aicore__ inline void Process() {\n"
                "    DataCopyPad(xLocal, xGm[offset], extParams, padParams);\n"
                "    Mul(sqLocal, xLocal, xLocal, tileLen);\n"
                "    ReduceSum(sumLocal, sqLocal, workLocal, tileLen);\n"
                "    PipeBarrier<PIPE_V>();\n"
                "    Rsqrt(invRms, sumLocal, 1);\n"
                "  }\n"
                "};\n"
            ),
            "op_kernel/rms_norm_launch.h": "void LaunchRmsNorm(void* stream) {}\n",
        }
        manifest = build_source_manifest_index(files)
        self.assertEqual(len(manifest), 2)
        self.assertEqual(manifest[0]["path"], "op_kernel/rms_norm_kernel.cpp")
        self.assertTrue(any("KernelRmsNorm" in s for s in manifest[0]["symbols"]))

        # Valid LLM skeleton passes grounding & brace balance
        good_llm = (
            "// op_kernel/rms_norm_kernel.cpp:5-11\n"
            "__aicore__ inline void Process() {\n"
            "  DataCopyPad(xLocal, xGm[offset], extParams, padParams);\n"
            "  ReduceSum(sumLocal, sqLocal, workLocal, tileLen);\n"
            "  PipeBarrier<PIPE_V>();\n"
            "}"
        )
        ok, reason = validate_semantic_code_skeleton(good_llm, files)
        self.assertTrue(ok, msg=reason)

        # Hallucinated / truncated / unbalanced LLM skeletons MUST fail validation
        bad_unbalanced = "void Process() {\n  DataCopyPad(xLocal, xGm);\n"
        self.assertFalse(validate_semantic_code_skeleton(bad_unbalanced, files)[0])
        bad_truncated = "void Process() {\n  DataCopyPad(xLocal, ...\n}"
        self.assertFalse(validate_semantic_code_skeleton(bad_truncated, files)[0])
        bad_hallucinated = "void HallucinatedKernel() {\n  FakeAscendApi(foo, bar);\n}"
        self.assertFalse(validate_semantic_code_skeleton(bad_hallucinated, files)[0])

        # Deterministic fallback produces brace-balanced, grounded skeleton
        det = extract_semantic_code_skeleton(files)
        self.assertIn("DataCopyPad", det)
        self.assertNotIn("...", det)
        self.assertEqual(det.count("{"), det.count("}"))

    def test_v4_m2_manifest_symbol_importance_ranking_and_prologue_folded_skeleton(self):
        from control_plane.memory.handbook_curation import (
            _DISTILLER_SYSTEM_PROMPT,
            build_source_manifest_index,
            validate_semantic_code_skeleton,
        )

        # Multi-function AscendC kernel with short utility helpers at the top and large core kernels below
        kernel_src = "\n".join([
            '#include "kernel_operator.h"',
            "using namespace AscendC;",
            "__aicore__ inline int32_t DeviceCeilDiv(int32_t a, int32_t b) { return (a + b - 1) / b; }",
            "__aicore__ inline int32_t DeviceAlign(int32_t a, int32_t b) { return DeviceCeilDiv(a, b) * b; }",
            "__aicore__ inline float ToScalar(int32_t x) {",
            "  return static_cast<float>(x);",
            "}",
            "__aicore__ inline void LoadTile(LocalTensor<float>& dst, GlobalTensor<float>& src, int32_t n) {",
            "  DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(n * 4), 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});",
            "}",
            "class BatchedRowEpilogue {",
            "public:",
            "  __aicore__ inline void Quantize(LocalTensor<int8_t>& out, LocalTensor<float>& work, int32_t rows) {",
            "    // setup prologue lines",
            *[f"    int32_t pad_{i} = {i};" for i in range(12)],
            "    PipeBarrier<PIPE_V>();",
            "    WholeReduceMax(stats, work, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);",
            "    Brcb(scaleBrcb, stats, rows, {1, 8});",
            "    Cast(out, work, RoundMode::CAST_RINT, rows * 64);",
            "  }",
            "};",
            "template <typename T>",
            "__global__ __aicore__ __vector__ void arg_max_columns(GM_ADDR x, GM_ADDR y, int64_t rows) {",
            "  TPipe pipe;",
            *[f"  int64_t step_{i} = {i};" for i in range(12)],
            "  PipeBarrier<PIPE_V>();",
            "  Compare(mask, vals, best, CMPMODE::GT, 64);",
            "  Select(best, mask, vals, best, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);",
            "}",
        ]) + "\n"

        manifest = build_source_manifest_index({"op_kernel/multi_kernel.cpp": kernel_src})
        self.assertEqual(len(manifest), 1)
        syms = manifest[0]["symbols"]
        # Core kernels MUST outrank top-of-file 1-4 line helpers
        self.assertTrue(any(s.startswith("BatchedRowEpilogue::Quantize@L") for s in syms), msg=syms)
        self.assertTrue(any(s.startswith("arg_max_columns@L") for s in syms), msg=syms)
        for trivial in ("DeviceCeilDiv@", "DeviceAlign@", "ToScalar@"):
            self.assertFalse(any(s.startswith(trivial) for s in syms), msg=f"Trivial helper leaked: {syms}")

        # LLM skeleton folding opening prologue with // ... (omitted N lines) MUST pass validator
        folded_llm_skel = (
            "// file: op_kernel/multi_kernel.cpp (L13-L30)\n"
            "__aicore__ inline void Quantize(LocalTensor<int8_t>& out, LocalTensor<float>& work, int32_t rows) {\n"
            "  // ... (omitted 13 lines)\n"
            "  PipeBarrier<PIPE_V>();\n"
            "  WholeReduceMax(stats, work, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);\n"
            "  Brcb(scaleBrcb, stats, rows, {1, 8});\n"
            "  Cast(out, work, RoundMode::CAST_RINT, rows * 64);\n"
            "}"
        )
        ok, reason = validate_semantic_code_skeleton(folded_llm_skel, {"op_kernel/multi_kernel.cpp": kernel_src})
        self.assertTrue(ok, msg=reason)

        # Prompt explicitly anchors on core compute primitives, prologue folding, and exact function line range
        self.assertIn("ANCHOR ON CORE COMPUTE/OPTIMIZATION PRIMITIVES", _DISTILLER_SYSTEM_PROMPT)
        self.assertIn("FOLD BOILERPLATE PROLOGUE", _DISTILLER_SYSTEM_PROMPT)
        self.assertIn("EXACT FUNCTION LINE RANGE", _DISTILLER_SYSTEM_PROMPT)

        # Regression: 1-line `// file:` header + 25 code lines (26 total) AND 28 code lines MUST pass
        # validator AND survive HandbookEntry serialization untouched; >30 code body lines MUST be rejected.
        def _build_closed_skeleton(body_statements: int, *, with_header: bool) -> str:
            lines: list[str] = []
            if with_header:
                lines.append("// file: op_kernel/multi_kernel.cpp (L13-L30)")
            lines.append("__aicore__ inline void Quantize(LocalTensor<int8_t>& out, LocalTensor<float>& work, int32_t rows) {")
            for idx in range(body_statements):
                if idx == 0:
                    lines.append("  PipeBarrier<PIPE_V>();")
                elif idx == 1:
                    lines.append("  WholeReduceMax(stats, work, 64, rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);")
                elif idx == 2:
                    lines.append("  Brcb(scaleBrcb, stats, rows, {1, 8});")
                else:
                    lines.append("  Cast(out, work, RoundMode::CAST_RINT, rows * 64);")
            lines.append("}")
            return "\n".join(lines)

        # 1 header + 25 body lines = 26 total lines
        skel_26 = _build_closed_skeleton(23, with_header=True)
        self.assertEqual(len(skel_26.splitlines()), 26)
        ok_26, reason_26 = validate_semantic_code_skeleton(skel_26, {"op_kernel/multi_kernel.cpp": kernel_src})
        self.assertTrue(ok_26, msg=reason_26)
        entry_26 = _make_entry(snippet=skel_26)
        self.assertEqual(entry_26.code_snippet, skel_26)

        # 28 body lines without header AND with header (29 total lines)
        for with_hdr in (False, True):
            skel_28 = _build_closed_skeleton(26, with_header=with_hdr)
            self.assertEqual(len(skel_28.splitlines()), 29 if with_hdr else 28)
            ok_28, reason_28 = validate_semantic_code_skeleton(skel_28, {"op_kernel/multi_kernel.cpp": kernel_src})
            self.assertTrue(ok_28, msg=reason_28)
            entry_28 = _make_entry(snippet=skel_28)
            self.assertEqual(entry_28.code_snippet, skel_28)

        # 31 body lines (>30) MUST still be rejected
        skel_31_body = _build_closed_skeleton(29, with_header=True)
        self.assertEqual(len(skel_31_body.splitlines()), 32)
        ok_31, reason_31 = validate_semantic_code_skeleton(skel_31_body, {"op_kernel/multi_kernel.cpp": kernel_src})
        self.assertFalse(ok_31)
        self.assertEqual(reason_31, "too_many_lines:31>30")

    def test_v4_m3_pure_emergent_mode_zero_template_leakage_and_multi_op_slot_clustering(self):
        from control_plane.memory.handbook_curation import compute_handbook_stats

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SkillbookConfig.parse({
                "memory_root": str(root / "mem"),
                "hw_rule_mode": "pure_emergent",
            })
            store = SkillbookStore(settings)

            class EmergentRuleClient:
                class _Completions:
                    @staticmethod
                    def create(model, messages):
                        payload = json.loads(messages[-1]["content"])
                        op = str(payload.get("operator") or "RmsNorm")
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                            "skip": False,
                            "title": f"{op} aligned vector kernel",
                            "trigger_condition": f"{op} on 910B2",
                            "hardware_constraint": "32B UB alignment with PipeBarrier<PIPE_V>",
                            "strategy_rule": "Use DataCopyPad + PipeBarrier<PIPE_V>() on 32B aligned buffers.",
                            "code_snippet": "void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n  PipeBarrier<PIPE_V>();\n}",
                            "keywords": ["910b2", "ub", "align", "pipebarrier"],
                            "tier1_card": {
                                "subkind": "hw_constraint_rule",
                                "slug": "ub-32byte-align-and-tiling",
                                "title": "Align UB buffers to 32B and synchronize vector stages",
                                "trigger_condition": "Any vector kernel copying non-32B tails on 910B2",
                                "hardware_constraint": "910B2 UB DMA requires 32B alignment; vector hazards need PipeBarrier<PIPE_V>",
                                "strategy_rule": "Pad UB copies with DataCopyPad and insert PipeBarrier<PIPE_V>().",
                                "code_snippet": "void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n  PipeBarrier<PIPE_V>();\n}",
                                "keywords": ["910b2", "ub", "32b", "datacopypad", "pipebarrier"],
                            },
                        })))])

                chat = SimpleNamespace(completions=_Completions())

            distiller = AscendHandbookDistiller(settings, llm_client=EmergentRuleClient(), allow_llm=True)
            files = {
                "op_kernel/k.cpp": "void Process() {\n  DataCopyPad(dst, src, extParams, padParams);\n  PipeBarrier<PIPE_V>();\n}\n"
            }
            all_entries = []
            for idx, (op_name, sp) in enumerate((("RmsNorm", 1.35), ("Softmax", 1.42)), start=1):
                rec = {
                    "authority": "formal_evaluator",
                    "run_id": f"run_em_{idx}",
                    "candidate_id": f"node-00000{idx}",
                    "parent_id": "node-000000",
                    "operator": op_name,
                    "hardware": "910b2",
                    "status": "SUCCESS",
                    "speedup_vs_official": sp,
                    "score_eligible": True,
                    "correctness_passed_cases": 20,
                    "correctness_total_cases": 20,
                    "source_ref": f"{idx}" * 64,
                }
                entries, _, _, _ = distiller.distill(
                    record=rec,
                    parent_record={"status": "COMPILE_ERROR", "source_ref": "0" * 64},
                    child_files=files,
                    hw_rule_mode="pure_emergent",
                )
                all_entries.extend(entries)

            # Also inject a stray template_anchored rule to confirm pure_emergent drops it
            stray_tpl = _make_entry(
                subkind="hw_constraint_rule", operator="RmsNorm", norm_op="rms_norm", node_id="stray-tpl",
            )
            stray_tpl.rule_origin = "template_anchored"
            all_entries.append(stray_tpl)

            store.upsert_and_maintain(all_entries, hardware="910b2", hw_rule_mode="pure_emergent")
            loaded = store.load()
            stats = compute_handbook_stats(loaded)

            # Zero template-anchored entries allowed in pure_emergent mode
            self.assertEqual(stats["by_rule_origin"].get("template_anchored", 0), 0)
            emergent_rules = [
                e for e in loaded.values()
                if e.get("subkind") == "hw_constraint_rule" and e.get("rule_origin") == "llm_emergent"
            ]
            self.assertEqual(len(emergent_rules), 1)
            self.assertEqual(emergent_rules[0]["id"], "hw-rule:910b2:ub-32byte-align-and-tiling")
            self.assertEqual(set(emergent_rules[0]["operators_observed"]), {"rms_norm", "softmax"})


if __name__ == "__main__":
    unittest.main()
