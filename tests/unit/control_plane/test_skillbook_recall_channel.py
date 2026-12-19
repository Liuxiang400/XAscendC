"""Skillbook dual-channel pattern-, family-, and speedup-aware MCP recall tests."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from control_plane.memory.handbook_curation import HandbookEntry, make_entry_id
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig


def _entry(
    *,
    subkind: str = "positive_recipe",
    operator: str = "Conv2D",
    norm_op: str = "conv_2d",
    pattern: str = "matrix_contraction",
    family: str = "tensor_core",
    hardware: str = "910b2",
    run_id: str = "donor_run",
    node_id: str = "node-000001",
    status: str = "SUCCESS",
    speedup: float | None = 1.25,
    source_ref: str = "a" * 64,
    slug: str = "",
    stage: str = "",
    sig_hash: str = "",
    title: str = "",
    strategy: str = "",
    keywords: list[str] | None = None,
    helpful: int = 0,
    harmful: int = 0,
    active: bool = True,
    curation_mode: str = "curated",
    obs_ops: list[str] | None = None,
) -> HandbookEntry:
    tier = "hardware_general" if subkind in {"hw_constraint_rule", "hw_verified_repair"} else "pattern_recipe"
    eid = make_entry_id(
        subkind=subkind,
        hardware=hardware,
        compute_pattern=pattern,
        norm_op=norm_op,
        slug=slug,
        stage=stage,
        sig_hash=sig_hash,
        run_id=run_id,
        node_id=node_id,
        curation_mode=curation_mode,
    )
    return HandbookEntry(
        id=eid,
        tier=tier,
        subkind=subkind,  # type: ignore[arg-type]
        title=title or f"{operator} {subkind}",
        trigger_condition=f"When running {operator} on {hardware}",
        hardware_constraint=f"910B2 32B UB alignment for {operator}",
        strategy_rule=strategy or f"Use AscendC vectorized TBuf/TQue for {operator}.",
        code_snippet=f"// {operator} snippet\nDataCopyPad(dst, src, ext, pad);",
        keywords=keywords or [hardware, norm_op, pattern, family],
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
        score_eligible=True if status == "SUCCESS" else None,
        source_ref=source_ref,
        stage=stage,
        failure_signature_hash=sig_hash,
        diagnostic_summary=f"{stage} failure in {operator}" if subkind in {"negative_pitfall", "hw_verified_repair"} else "",
        operators_observed=obs_ops or [norm_op],
        helpful_count=helpful,
        harmful_count=harmful,
        active=active,
    )


class SkillbookRecallChannelTests(unittest.TestCase):
    def test_recall_returns_compact_high_density_view_within_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            settings = SkillbookConfig.parse({"memory_root": str(shared), "recall_top_k": 3})
            pub = ExperiencePublisher(settings, root / "run", "Conv2D", "910b2", allow_llm=False)
            e = _entry(
                operator="Conv2D",
                norm_op="conv_2d",
                pattern="matrix_contraction",
                family="tensor_core",
                run_id="donor_conv2d",
                strategy="When accumulating fp16 Conv2D tiles on 910b2, accumulate in fp32 TBuf before Cast.",
                keywords=["910b2", "conv2d", "fp32_accumulate"],
            )
            pub.store.upsert_and_maintain([e], hardware="910b2", curation_mode="raw")

            payload = pub.recall_payload(
                query_text="Conv2D fp16 fp32 accumulate",
                role="programmer",
                phase="optimize",
                budget_chars=800,
            )
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["records"], [e.id])
            self.assertIn("[Skillbook]", payload["text"])
            self.assertIn("helpful=0 harmful=0 recalled=0 source_read=0", payload["text"])
            self.assertIn("read_experience_source", payload["text"])
            self.assertLessEqual(len(payload["text"]), 800)
            self.assertEqual(payload["source_options"][0]["record"]["source_ref"], "a" * 64)

    def test_dual_channel_tier1_knowledge_and_pattern_family_bridging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            settings = SkillbookConfig.parse({"memory_root": str(shared), "recall_top_k": 5, "curated_top_k": 4})
            pub = ExperiencePublisher(settings, root / "query_argmax", "ArgMax", "910b2", allow_llm=False)

            hw_rule = _entry(
                subkind="hw_constraint_rule",
                slug="reduction-scan-bitmask-and-nan",
                operator="Cummin", norm_op="cummin", pattern="prefix_scan", family="aggregation_scan_select",
                run_id="donor_cummin", source_ref="1" * 64,
                obs_ops=["cummin", "foreach_norm"],
                strategy="Use WholeReduceMax and Compare/Select uint8_t bitmask instead of scalar loops.",
                keywords=["910b2", "argmax", "cummin", "wholereduce", "bitmask"],
            )
            hw_repair = _entry(
                subkind="hw_verified_repair",
                stage="runtime", sig_hash="abcd1234",
                operator="Cummin", norm_op="cummin", pattern="prefix_scan", family="aggregation_scan_select",
                run_id="donor_cummin", source_ref="2" * 64,
                strategy="Fix EZ8802 unaligned DataCopy using DataCopyPad.",
                keywords=["910b2", "runtime", "ez8802", "datacopypad"],
            )
            same_family_pos = _entry(
                subkind="positive_recipe",
                operator="Cummin", norm_op="cummin", pattern="prefix_scan", family="aggregation_scan_select",
                run_id="donor_cummin", source_ref="3" * 64, speedup=1.35,
            )
            cross_family_pos = _entry(
                subkind="positive_recipe",
                operator="Matmul", norm_op="matmul", pattern="matrix_contraction", family="tensor_core",
                run_id="donor_matmul", source_ref="4" * 64, speedup=3.50,
            )
            cross_family_slow_base = _entry(
                subkind="correct_slow_baseline",
                operator="Conv2D", norm_op="conv_2d", pattern="matrix_contraction", family="tensor_core",
                run_id="donor_conv", source_ref="5" * 64, status="CORRECT_PERF_PARTIAL", speedup=0.03,
            )
            pub.store.upsert_and_maintain(
                [hw_rule, hw_repair, same_family_pos, cross_family_pos, cross_family_slow_base],
                hardware="910b2",
                curation_mode="raw",
            )

            # Query for ArgMax (sort_select, family aggregation_scan_select) in initial phase
            res = pub.recall_payload(
                query_text="ArgMax vector WholeReduceMax bitmask 910b2",
                role="programmer",
                phase="initial",
                top_k=3,
            )
            self.assertIn(hw_rule.id, res["audit"]["curated"]["records"])
            self.assertIn(hw_repair.id, res["audit"]["curated"]["records"])
            # Tier 1 sources registered under origin_channel="knowledge" with distinct record_ids
            knowledge_opts = [o for o in res["source_options"] if o["origin_channel"] == "knowledge"]
            self.assertEqual({o["record_id"] for o in knowledge_opts}, {hw_rule.id, hw_repair.id})

            # Tier 2: same-family Cummin ranks BEFORE cross-family Matmul despite lower speedup;
            # cross-family slow baseline Conv2D must NEVER be admitted as pattern_tier==1 fallback!
            t2_records = [rid for rid in res["records"] if rid not in set(res["audit"]["curated"]["records"])]
            self.assertEqual(t2_records[0], same_family_pos.id)
            self.assertIn(cross_family_pos.id, t2_records)
            self.assertNotIn(cross_family_slow_base.id, t2_records)
            self.assertTrue(res["audit"]["cross_pattern_fallback"])
            self.assertIn("[Cross-pattern fallback — adapt host/UB mechanics only]", res["text"])

            # In debug phase, hw_verified_repair gets debug boost
            dbg = pub.recall_payload(
                query_text="ArgMax runtime EZ8802 failure",
                role="programmer",
                phase="debug",
                failure_kind="RUNTIME_ERROR",
                top_k=2,
            )
            self.assertEqual(dbg["audit"]["curated"]["records"][0], hw_repair.id)

    def test_exclude_self_run_hard_filter_and_hardware_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            donor_cfg = SkillbookConfig.parse({"memory_root": str(shared), "curation_mode": "raw"})
            donor_pub = ExperiencePublisher(donor_cfg, root / "donor_run", "Gelu", "910b2", allow_llm=False)
            donor_e = _entry(
                operator="Gelu", norm_op="gelu", pattern="elementwise", family="norm_quant_elem",
                run_id=donor_pub.run_id, node_id="node-000002", source_ref="b" * 64,
                strategy="Promote fp16 Gelu inputs to float before Exp.",
                keywords=["910b2", "gelu", "fp32"],
                curation_mode="raw",
            )
            other_hw_e = _entry(
                operator="Gelu", norm_op="gelu", pattern="elementwise", family="norm_quant_elem",
                hardware="910b3", run_id="other_hw_run", node_id="node-000003", source_ref="c" * 64,
                strategy="Specific to 910b3 hardware.",
                keywords=["910b3", "gelu"],
                curation_mode="raw",
            )
            self_pub = ExperiencePublisher(
                SkillbookConfig.parse({"memory_root": str(shared), "curation_mode": "raw"}),
                root / "self_run",
                "Gelu",
                "910b2",
                allow_llm=False,
            )
            self_e = _entry(
                operator="Gelu", norm_op="gelu", pattern="elementwise", family="norm_quant_elem",
                run_id=self_pub.run_id, node_id="node-000004", source_ref="d" * 64,
                strategy="Self-run Gelu fp32 tiling note.",
                keywords=["910b2", "gelu", "fp32"],
                curation_mode="raw",
            )
            donor_pub.store.upsert_and_maintain([donor_e, other_hw_e, self_e], curation_mode="raw")

            excluded = self_pub.recall_payload(
                query_text="Gelu fp32", role="programmer", phase="initial", top_k=5,
            )
            self.assertTrue(excluded["audit"]["cross_run_only"])
            self.assertEqual(excluded["records"], [donor_e.id])
            self.assertNotIn(self_e.id, excluded["records"])
            self.assertNotIn(other_hw_e.id, excluded["records"])

            # Exact-ID match must NOT bypass cross-run-only exclusion for current-run Tier 2 entries
            exact_self = self_pub.recall_payload(
                query_text=f"Gelu {self_e.id} {self_e.run_id}:{self_e.node_id}",
                role="programmer",
                phase="initial",
                top_k=5,
            )
            self.assertNotIn(self_e.id, exact_self["records"])
            self.assertEqual(exact_self["records"], [donor_e.id])

    def test_ranking_prefers_helpful_over_harmful_and_drops_inactive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            cfg = SkillbookConfig.parse({"memory_root": str(shared), "recall_top_k": 5, "curation_mode": "raw"})
            pub = ExperiencePublisher(cfg, root / "run", "RmsNorm", "910b2", allow_llm=False)

            bad_e = _entry(
                operator="RmsNorm", norm_op="rms_norm", pattern="normalization", family="norm_quant_elem",
                run_id="donor_rms", node_id="node-000001", helpful=0, harmful=2,
                strategy="Strategy A for RmsNorm sync.", curation_mode="raw",
            )
            good_e = _entry(
                operator="RmsNorm", norm_op="rms_norm", pattern="normalization", family="norm_quant_elem",
                run_id="donor_rms", node_id="node-000002", helpful=3, harmful=0,
                strategy="Strategy B for RmsNorm sync.", curation_mode="raw",
            )
            inactive_e = _entry(
                operator="RmsNorm", norm_op="rms_norm", pattern="normalization", family="norm_quant_elem",
                run_id="donor_rms", node_id="node-000003", active=False,
                strategy="Obsolete Strategy C.", curation_mode="raw",
            )
            pub.store.upsert_and_maintain([bad_e, good_e, inactive_e], curation_mode="raw")

            payload = pub.recall_payload(
                query_text="RmsNorm sync strategy", role="programmer", phase="initial",
            )
            self.assertEqual(payload["records"], [good_e.id, bad_e.id])
            self.assertNotIn(inactive_e.id, payload["records"])

    def test_max_source_calls_zero_suppresses_source_options_and_hints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            cfg = SkillbookConfig.parse({"memory_root": str(shared), "max_source_calls": 0})
            pub = ExperiencePublisher(cfg, root / "run", "RmsNorm", "910b2", allow_llm=False)
            e = _entry(
                operator="RmsNorm", norm_op="rms_norm", pattern="normalization", family="norm_quant_elem",
                run_id="donor_rms", node_id="node-000004",
                strategy="Cast fp16 inputs to fp32 TBuf before ReduceSum.",
            )
            pub.store.upsert_and_maintain([e], hardware="910b2", curation_mode="raw")
            payload = pub.recall_payload(
                query_text="RmsNorm fp32", role="programmer", phase="initial",
            )
            self.assertEqual(payload["source_options"], [])
            self.assertNotIn("read_experience_source", payload["text"])
            self.assertIn("[Skillbook]", payload["text"])
            self.assertIn("Cast fp16 inputs to fp32 TBuf", payload["text"])

    def test_subword_tokenization_and_component_boost_for_fused_operator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            cfg = SkillbookConfig.parse({"memory_root": str(shared), "recall_top_k": 5})
            pub = ExperiencePublisher(cfg, root / "run_fused", "AddRmsNormDynamicQuant", "910b2", allow_llm=False)

            rms = _entry(
                operator="RmsNorm", norm_op="rms_norm", pattern="normalization", family="norm_quant_elem",
                run_id="r1", speedup=1.15, strategy="Vector fp32 variance accumulation for RmsNorm.",
                keywords=["910b2", "rms_norm", "normalization", "norm_quant_elem"],
            )
            dq = _entry(
                operator="DynamicQuant", norm_op="dynamic_quant", pattern="quantization", family="norm_quant_elem",
                run_id="r2", speedup=0.65, strategy="Per-token absmax reduction and int8 Cast for DynamicQuant.",
                keywords=["910b2", "dynamic_quant", "quantization", "norm_quant_elem"],
            )
            exp_e = _entry(
                operator="Exp", norm_op="exp", pattern="elementwise", family="norm_quant_elem",
                run_id="r3", speedup=2.80, strategy="Vector Exp pipeline.",
                keywords=["910b2", "exp", "elementwise", "norm_quant_elem"],
            )
            adam_e = _entry(
                operator="ApplyAdamW", norm_op="apply_adam_w", pattern="elementwise", family="norm_quant_elem",
                run_id="r4", speedup=2.40, strategy="Vector ApplyAdamW update.",
                keywords=["910b2", "apply_adam_w", "elementwise", "norm_quant_elem"],
            )
            pub.store.upsert_and_maintain([rms, dq, exp_e, adam_e], hardware="910b2")

            payload = pub.recall_payload(
                query_text="AddRmsNormDynamicQuant fused normalization dynamic quant kernel",
                role="programmer",
                phase="initial",
                top_k=5,
            )
            recs = payload["records"]
            self.assertIn(rms.id, recs)
            self.assertIn(dq.id, recs)
            self.assertLess(recs.index(rms.id), recs.index(exp_e.id))
            self.assertLess(recs.index(dq.id), recs.index(exp_e.id))
            self.assertLess(recs.index(dq.id), recs.index(adam_e.id))

    def test_cross_operator_correct_slow_baseline_suppressed_below_positive_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            cfg = SkillbookConfig.parse({"memory_root": str(shared), "recall_top_k": 5})

            slow_argmax = _entry(
                subkind="correct_slow_baseline",
                operator="ArgMax", norm_op="arg_max", pattern="sort_select", family="aggregation_scan_select",
                run_id="r_arg", speedup=0.012, strategy="Slow scalar baseline for ArgMax.",
                keywords=["910b2", "arg_max", "sort_select", "aggregation_scan_select"],
            )
            fast_topk = _entry(
                subkind="positive_recipe",
                operator="TopK", norm_op="top_k", pattern="sort_select", family="aggregation_scan_select",
                run_id="r_topk", speedup=1.20, strategy="Vectorized TopK recipe.",
                keywords=["910b2", "top_k", "sort_select", "aggregation_scan_select"],
            )
            fast_mm = _entry(
                subkind="positive_recipe",
                operator="Matmul", norm_op="matmul", pattern="matrix_contraction", family="tensor_core",
                run_id="r_mm", speedup=1.50, strategy="Cube Matmul recipe.",
                keywords=["910b2", "matmul", "matrix_contraction", "tensor_core"],
            )
            pub = ExperiencePublisher(cfg, root / "run_cummin", "Cummin", "910b2", allow_llm=False)
            pub.store.upsert_and_maintain([slow_argmax, fast_topk, fast_mm], hardware="910b2")

            cummin_payload = pub.recall_payload(
                query_text="Cummin prefix scan on 910b2", role="programmer", phase="initial", top_k=5,
            )
            crecs = cummin_payload["records"]
            self.assertIn(fast_topk.id, crecs)
            self.assertLess(crecs.index(fast_topk.id), crecs.index(slow_argmax.id))

            # Unrelated family (pattern_tier == 1) must NEVER backfill cross-operator correct_slow_baseline
            rms_pub = ExperiencePublisher(cfg, root / "run_rms", "RmsNorm", "910b2", allow_llm=False)
            rms_payload = rms_pub.recall_payload(
                query_text="RmsNorm 910b2", role="programmer", phase="initial", top_k=5,
            )
            self.assertNotIn(slow_argmax.id, rms_payload["records"])

            # Same-operator recall for ArgMax itself still finds its own baseline
            arg_pub = ExperiencePublisher(cfg, root / "run_arg", "ArgMax", "910b2", allow_llm=False)
            arg_payload = arg_pub.recall_payload(
                query_text="ArgMax 910b2", role="programmer", phase="initial", top_k=5,
            )
            self.assertIn(slow_argmax.id, arg_payload["records"])

    def test_exclude_self_run_hides_tier1_source_option_while_preserving_rule_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            self_run_dir = root / "self_run"

            cfg = SkillbookConfig.parse({"memory_root": str(shared)})
            self_pub = ExperiencePublisher(cfg, self_run_dir, "Cummin", "910b2", allow_llm=False)

            tier1_self = _entry(
                subkind="hw_constraint_rule",
                slug="vector-fp32-promote-and-inplace",
                operator="Cummin",
                norm_op="cummin",
                pattern="prefix_scan",
                family="aggregation_scan_select",
                run_id=self_pub.run_id,
                node_id="node-000001",
                source_ref="e" * 64,
                speedup=1.10,
                title="Promote fp16/bf16 inputs to fp32 TBuf",
                strategy="Cast fp16 inputs to fp32 TBuf before vector math.",
                keywords=["910b2", "cast", "fp32", "cummin"],
                obs_ops=["cummin"],
            )
            donor_t1 = _entry(
                subkind="hw_constraint_rule",
                slug="ub-32byte-align-and-tiling",
                operator="TopK",
                norm_op="top_k",
                pattern="sort_select",
                family="aggregation_scan_select",
                run_id="other_donor_run",
                node_id="node-000002",
                source_ref="1" * 64,
                speedup=1.40,
                title="Align UB buffers to 32B boundaries",
                strategy="Pad UB copies to 32-byte alignment.",
                keywords=["910b2", "ub", "cummin"],
                obs_ops=["top_k", "cummin"],
            )
            donor_t2 = _entry(
                operator="TopK",
                norm_op="top_k",
                pattern="sort_select",
                family="aggregation_scan_select",
                run_id="other_donor_run",
                node_id="node-000001",
                source_ref="f" * 64,
                speedup=1.30,
                strategy="Vectorized TopK recipe.",
                keywords=["910b2", "top_k", "sort_select"],
            )
            self_pub.store.upsert_and_maintain([tier1_self, donor_t1, donor_t2], hardware="910b2", curation_mode="raw")

            payload = self_pub.recall_payload(
                query_text="Cummin fp32 Cast ub 910b2", role="programmer", phase="initial", top_k=5,
            )
            self.assertIn(tier1_self.id, payload["records"])
            self.assertIn(tier1_self.id, payload["audit"]["curated"]["records"])
            self.assertIn("Promote fp16/bf16 inputs to fp32 TBuf", payload["text"])
            self.assertIn("Code Skeleton:", payload["text"])
            self.assertNotIn(f"read_experience_source(record_id={tier1_self.id!r})", payload["text"])

            option_ids = [opt["record_id"] for opt in payload["source_options"]]
            self.assertNotIn(tier1_self.id, option_ids)
            self.assertIn(donor_t1.id, option_ids)
            self.assertIn(donor_t2.id, option_ids)
            self.assertIn(f"read_experience_source(record_id={donor_t1.id!r})", payload["text"])

    def test_v4_m1_bounded_bayesian_eliminates_exp_matthew_effect_and_quarantine_backfill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pub = ExperiencePublisher(
                SkillbookConfig.parse({
                    "memory_root": str(root / "mem"),
                    "ranking_mode": "bounded_bayesian",
                    "phase_aware_quotas": True,
                }),
                root / "run_norm", "DynamicQuant", "910b2", allow_llm=False,
            )
            # Exp card with extreme free-riding stats (recalled 108, helpful 82, src 0)
            exp_hog = _entry(
                operator="Exp", norm_op="exp", pattern="elementwise", family="norm_quant_elem",
                run_id="donor_exp", node_id="node-000001", source_ref="1" * 64, speedup=1.775,
                title="Exp vectorized elementwise",
                strategy="Vectorized exp over contiguous fp32 tiles.",
                keywords=["910b2", "exp", "elementwise"],
            )
            exp_hog.recalled_count = 108
            exp_hog.helpful_count = 82
            exp_hog.adopted_helpful_count = 82
            exp_hog.source_read_count = 0

            # RmsNorm / Quant card with exact pattern/family relevance (fresh: helpful=0)
            quant_match = _entry(
                operator="Quant", norm_op="quant", pattern="quantization", family="norm_quant_elem",
                run_id="donor_quant", node_id="node-000002", source_ref="2" * 64, speedup=1.30,
                title="Dynamic per-token quantization kernel",
                strategy="Compute ReduceMax abs per row, scale fp32->int8 with Cast round.",
                keywords=["910b2", "dynamic_quant", "quantization", "reducemax", "cast", "int8"],
            )

            # Quarantined card that should only appear via backfill with explicit warning tag
            quarantined = _entry(
                operator="BadQuant", norm_op="bad_quant", pattern="quantization", family="norm_quant_elem",
                run_id="donor_bad", node_id="node-000003", source_ref="3" * 64, speedup=1.20,
                title="Unstable quant card",
                strategy="Risky cast without barrier.",
                keywords=["910b2", "dynamic_quant", "quantization"],
            )
            quarantined.lifecycle_state = "quarantine"
            quarantined.lifecycle_reason = "high_harmful_ratio"
            quarantined.harmful_count = 3
            quarantined.adopted_harmful_count = 3

            pub.store.upsert_and_maintain([exp_hog, quant_match, quarantined], hardware="910b2", curation_mode="raw")
            # Re-stamp quarantine directly in skills.json since raw upsert resets active
            import json
            raw_doc = json.loads(pub.store.skills_path.read_text(encoding="utf-8"))
            raw_doc["skills"][quarantined.id]["lifecycle_state"] = "quarantine"
            raw_doc["skills"][quarantined.id]["lifecycle_reason"] = "high_harmful_ratio"
            pub.store.skills_path.write_text(json.dumps(raw_doc), encoding="utf-8")

            payload = pub.recall_payload(
                query_text="DynamicQuant quantization ReduceMax Cast int8 910b2",
                role="programmer", phase="initial", top_k=6, budget_chars=12000,
            )
            t2_records = [rid for rid in payload["records"] if rid not in set(payload["audit"]["curated"]["records"])]
            self.assertEqual(t2_records[0], quant_match.id, msg=f"Expected quant_match #1, got {t2_records}")
            # Quarantined entry backfilled at the end with explicit warning tag
            self.assertIn(quarantined.id, t2_records)
            self.assertEqual(t2_records[-1], quarantined.id)
            self.assertIn("[Quarantined: high_harmful_ratio]", payload["text"])

    def test_v4_m2_inline_manifest_files_and_all_or_nothing_skeleton(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pub = ExperiencePublisher(
                SkillbookConfig.parse({"memory_root": str(root / "mem")}),
                root / "run_skel", "RmsNorm", "910b2", allow_llm=False,
            )
            e = _entry(
                operator="Softmax", norm_op="softmax", pattern="normalization", family="norm_quant_elem",
                run_id="donor_soft", node_id="node-000001", source_ref="4" * 64, speedup=1.45,
                title="Softmax normalization recipe",
                strategy="Use ReduceMax + Exp + ReduceSum in fp32 UB.",
                keywords=["910b2", "normalization", "rms_norm", "softmax"],
            )
            e.code_snippet = (
                "// op_kernel/softmax.cpp:10-22\n"
                "__aicore__ inline void Process() {\n"
                "  DataCopyPad(xLocal, xGm, extParams, padParams);\n"
                "  ReduceMax(maxLocal, xLocal, workLocal, tileLen);\n"
                "  PipeBarrier<PIPE_V>();\n"
                "  Sub(xLocal, xLocal, maxLocal, tileLen);\n"
                "  Exp(xLocal, xLocal, tileLen);\n"
                "  ReduceSum(sumLocal, xLocal, workLocal, tileLen);\n"
                "}"
            )
            e.source_manifest_index = [
                {"path": "op_kernel/softmax.cpp", "lines": 210, "symbols": ["KernelSoftmax", "Process"]},
                {"path": "op_kernel/softmax_launch.h", "lines": 20, "symbols": ["LaunchSoftmax"]},
            ]
            pub.store.upsert_and_maintain([e], hardware="910b2", curation_mode="raw")

            # Generous budget: includes Files manifest AND full untruncated Code Skeleton
            full = pub.recall_payload(
                query_text="RmsNorm normalization ReduceSum 910b2",
                role="programmer", phase="initial", top_k=4, budget_chars=8000,
            )
            self.assertIn("- op_kernel/softmax.cpp (210L)", full["text"])
            self.assertIn("Code Skeleton:", full["text"])
            self.assertIn("ReduceSum(sumLocal, xLocal, workLocal, tileLen);", full["text"])
            self.assertIn("files", full["source_options"][0])
            self.assertEqual(full["source_options"][0]["files"][0], "op_kernel/softmax.cpp")

            # Tight budget (enough for header + Files, not enough for skeleton): omits skeleton cleanly
            tight = pub.recall_payload(
                query_text="RmsNorm normalization ReduceSum 910b2",
                role="programmer", phase="initial", top_k=4, budget_chars=820,
            )
            self.assertIn("- op_kernel/softmax.cpp (210L)", tight["text"])
            self.assertNotIn("Code Skeleton:", tight["text"])
            self.assertNotIn("ReduceMax(maxLocal", tight["text"])
            self.assertNotIn("...", tight["text"].split("Files")[1])

    def test_v4_m4_phase_aware_quotas_initial_vs_debug(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pub = ExperiencePublisher(
                SkillbookConfig.parse({
                    "memory_root": str(root / "mem"),
                    "phase_aware_quotas": True,
                }),
                root / "run_phase", "RmsNorm", "910b2", allow_llm=False,
            )
            entries = []
            for i in range(5):
                entries.append(_entry(
                    subkind="hw_constraint_rule" if i < 3 else "hw_verified_repair",
                    slug=f"rule-{i}",
                    operator=f"OpT1_{i}", norm_op=f"op_t1_{i}",
                    pattern="normalization", family="norm_quant_elem",
                    run_id=f"donor_t1_{i}", node_id=f"node-00000{i+1}",
                    source_ref=f"{i+1}" * 64, speedup=1.2 + 0.05 * i,
                    title=f"HW rule {i}", strategy=f"Ensure PipeBarrier {i}",
                    keywords=["910b2", "rms_norm", "normalization", "compile"],
                ))
            for i in range(6):
                entries.append(_entry(
                    subkind="positive_recipe",
                    operator=f"OpT2_{i}", norm_op=f"op_t2_{i}",
                    pattern="normalization", family="norm_quant_elem",
                    run_id=f"donor_t2_{i}", node_id=f"node-00001{i}",
                    source_ref=f"{chr(ord('a') + i)}" * 64, speedup=1.1 + 0.1 * i,
                    title=f"Recipe {i}", strategy=f"Vector recipe {i}",
                    keywords=["910b2", "rms_norm", "normalization"],
                ))
            pub.store.upsert_and_maintain(entries, hardware="910b2", curation_mode="raw")

            init_payload = pub.recall_payload(
                query_text="RmsNorm normalization 910b2",
                role="programmer", phase="initial", top_k=6, curated_top_k=4, budget_chars=16000,
            )
            init_t1 = len(init_payload["audit"]["curated"]["records"])
            init_t2 = len(init_payload["records"]) - init_t1
            self.assertLessEqual(init_t1, 2)
            self.assertLessEqual(init_t2, 6)
            self.assertEqual(init_payload["audit"]["effective_quotas"]["tier1_top_k"], 2)
            self.assertEqual(init_payload["audit"]["effective_quotas"]["tier2_top_k"], 6)

            dbg_payload = pub.recall_payload(
                query_text="RmsNorm normalization compile error 910b2",
                role="programmer", phase="debug", top_k=6, curated_top_k=4, budget_chars=16000,
            )
            dbg_t1 = len(dbg_payload["audit"]["curated"]["records"])
            dbg_t2 = len(dbg_payload["records"]) - dbg_t1
            self.assertEqual(dbg_payload["audit"]["effective_quotas"]["tier1_top_k"], 4)
            self.assertEqual(dbg_payload["audit"]["effective_quotas"]["tier2_top_k"], 4)
            self.assertLessEqual(dbg_t1, 4)
            self.assertLessEqual(dbg_t2, 4)


if __name__ == "__main__":
    unittest.main()
