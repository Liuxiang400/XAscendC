"""Hardware rule slots, Ascend 910B2 donor-gated rule specs, and donor ranking/builder."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

from cannbench_adapter.fsutil import finite_float, utc_now
from control_plane.memory.handbook.code_utils import (
    _API_STRONG_TOKENS,
    _is_unified_diff,
    _strip_cpp_comments,
    extract_kernel_code_snippet,
)
from control_plane.memory.handbook.models import (
    FAST_RECIPE_MIN_SPEEDUP,
    LIFECYCLE_STATES,
    POSITIVE_STATUSES,
    SLOW_BASELINE_MIN_SPEEDUP,
    HandbookEntry,
    _first_int,
    make_entry_id,
    normalize_keywords,
    normalize_operator_name,
    resolve_score_eligible,
)
from control_plane.memory.handbook.skeleton import (
    build_source_manifest_index,
    extract_semantic_code_skeleton,
)
from control_plane.memory.patterns import computation_pattern, computation_pattern_family


@dataclass(frozen=True)
class HardwareRuleSlot:
    """Neutral clustering slot ID for pure_emergent Z0 mode (zero domain prose/APIs)."""

    slot_id: str
    topic_domain: str


CANONICAL_HW_RULE_SLOTS: tuple[HardwareRuleSlot, ...] = (
    HardwareRuleSlot("vector-fp32-promote-and-inplace", "numeric_precision_and_inplace_aliasing"),
    HardwareRuleSlot("ub-32byte-align-and-tiling", "memory_alignment_and_tiling"),
    HardwareRuleSlot("host-tiling-struct-and-abi", "host_device_abi_and_registration"),
    HardwareRuleSlot("broadcast-and-reduce-temp-buffer", "reduction_and_broadcast_scratchpad"),
    HardwareRuleSlot("safe-gm-indexing-and-bounds", "global_memory_bounds_and_atomics"),
    HardwareRuleSlot("pipe-barrier-and-scalar-vector-sync", "pipeline_synchronization"),
    HardwareRuleSlot("reduction-scan-bitmask-and-nan", "vectorized_scan_masking_and_edge_values"),
)


@dataclass(frozen=True)
class HardwareRuleSpec:
    record_id: str
    title: str
    keywords: tuple[str, ...]
    donor_preference: tuple[str, ...]
    operators_observed: tuple[str, ...]
    trigger_condition: str
    hardware_constraint: str
    strategy_rule: str
    fallback_snippet: str

    @property
    def slug(self) -> str:
        parts = self.record_id.split(":", 2)
        return parts[-1] if len(parts) == 3 else self.record_id


HARDWARE_RULE_SPECS: tuple[HardwareRuleSpec, ...] = (
    HardwareRuleSpec(
        record_id="hw-rule:910b2:vector-fp32-promote-and-inplace",
        title="Promote fp16/bf16 intermediates to fp32 in scratch TBuf",
        keywords=("Cast", "RoundMode", "Exp", "Rsqrt", "LocalTensor<float>"),
        donor_preference=("rms_norm", "gelu", "softmax", "swi_glu", "exp", "foreach_norm"),
        operators_observed=("exp", "gelu", "rms_norm", "softmax", "swi_glu", "foreach_norm"),
        trigger_condition=(
            "Ascend 910B2 vector kernels computing reductions, divisions, or transcendental "
            "ops (Exp/Sqrt/Rsqrt/Log/Div) on half or bfloat16 inputs"
        ),
        hardware_constraint=(
            "910B2 half/bfloat16 vector intermediates accumulate rounding drift and overflow in "
            "reductions/transcendentals, and aliasing src/dst in unary/binary vector ops risks corruption."
        ),
        strategy_rule=(
            "Promote half/bfloat16 inputs to float via Cast(..., RoundMode::CAST_NONE, count) "
            "into dedicated TBuf<TPosition::VECCALC> LocalTensor<float> scratch buffers before "
            "arithmetic or transcendental ops, then cast back on store with CAST_RINT/CAST_ROUND. "
            "Avoid aliasing src/dst in unary/binary vector calls unless ABI-verified in-place."
        ),
        fallback_snippet=(
            "// file: op_kernel/fp32_promote.cpp\n"
            "LocalTensor<float> xFp32 = tmpBuf.Get<float>();\n"
            "Cast(xFp32, xLocal, RoundMode::CAST_NONE, tileLen);\n"
            "PipeBarrier<PIPE_V>();\n"
            "Exp(xFp32, xFp32, tileLen);\n"
            "PipeBarrier<PIPE_V>();\n"
            "Cast(yLocal, xFp32, RoundMode::CAST_ROUND, tileLen);"
        ),
    ),
    HardwareRuleSpec(
        record_id="hw-rule:910b2:ub-32byte-align-and-tiling",
        title="32-byte UB alignment and DataCopyPad tail handling",
        keywords=("DataCopyPad", "DataCopyExtParams", "InitBuffer", "TQue", "AllocTensor"),
        donor_preference=("apply_adam_w", "foreach_norm", "dynamic_quant", "rms_norm", "gather"),
        operators_observed=("apply_adam_w", "foreach_norm", "dynamic_quant", "rms_norm", "gather"),
        trigger_condition=(
            "Variable shapes, non-32B-aligned tails, or multi-tensor UB allocations on 910B2"
        ),
        hardware_constraint=(
            "910B2 UB (~192KB per AI Core) requires 32-byte alignment on every InitBuffer allocation "
            "and regular DataCopy transfer; unaligned DataCopy triggers EZ8802 or MPU faults."
        ),
        strategy_rule=(
            "Align every UB buffer byte size and regular DataCopy transfer count to 32 bytes "
            "(blockAlign = 32 / sizeof(T)); split work across AI Core blocks in host tiling without "
            "exceeding ~192KB UB. For non-32B-aligned tensors or trailing tails, use "
            "DataCopyPad(dst, src, DataCopyExtParams{...}, DataCopyPadExtParams{...}) instead of unaligned DataCopy."
        ),
        fallback_snippet=(
            "// file: op_kernel/ub_align_tail.cpp\n"
            "constexpr uint32_t ALIGN_BYTES = 32;\n"
            "uint32_t alignedBytes = ((tileLen * sizeof(T) + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;\n"
            "DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};\n"
            "DataCopyPad(xLocal, xGm[offset], copyParams, DataCopyPadExtParams<T>{false, 0, 0, 0});\n"
            "PipeBarrier<PIPE_MTE2>();"
        ),
    ),
    HardwareRuleSpec(
        record_id="hw-rule:910b2:host-tiling-struct-and-abi",
        title="Host tiling struct ABI alignment and OpDef dtype registration",
        keywords=(
            "TILING_DATA_FIELD_DEF",
            "GET_TILING_DATA",
            "OpDef",
            "SetTilingData",
            "REGISTER_TILING_DATA_CLASS",
            "ACLRT_LAUNCH_KERNEL",
            "TORCH_LIBRARY",
            "TORCH_LIBRARY_IMPL",
            "GetSysWorkSpacePtr",
        ),
        donor_preference=("cummin", "dynamic_quant", "unsorted_segment_sum", "gather", "apply_adam_w"),
        operators_observed=("cummin", "dynamic_quant", "unsorted_segment_sum", "gather", "apply_adam_w", "arg_max"),
        trigger_condition=(
            "Compile or runtime ABI failures involving GET_TILING_DATA, OpDef shape/dtype, or "
            "missing AscendC platform/registry headers"
        ),
        hardware_constraint=(
            "CANN host-kernel tiling serialization requires exact POD field layout parity across "
            "op_host and op_kernel, plus explicit OpDef DataType/Format/Workspace declarations."
        ),
        strategy_rule=(
            "Define deterministic POD fields with TILING_DATA_FIELD_DEF in identical order across "
            "op_host tiling header and op_kernel; include <register/op_def_registry.h> and "
            "<tiling/platform/platform_ascendc.h> explicitly when querying core counts or UB size; "
            "register every required input/output DataType (fp32/fp16/bf16/int32/int64) and ND format "
            "on OpDef and set workspace size strictly via GetWorkspaceSizes."
        ),
        fallback_snippet=(
            "// file: op_host/tiling_abi.h\n"
            "BEGIN_TILING_DATA_DEF(OpTilingData)\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, totalLength);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, tileNum);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, tileLength);\n"
            "END_TILING_DATA_DEF;\n"
            "REGISTER_TILING_DATA_CLASS(CustomOp, OpTilingData)"
        ),
    ),
    HardwareRuleSpec(
        record_id="hw-rule:910b2:broadcast-and-reduce-temp-buffer",
        title="Scratchpad sizing and PipeBarrier ordering for reductions/broadcasts",
        keywords=("ReduceSum", "ReduceMax", "WholeReduce", "Brcb", "Duplicate"),
        donor_preference=("softmax", "cummin", "rms_norm", "dynamic_quant", "foreach_norm"),
        operators_observed=("softmax", "cummin", "rms_norm", "dynamic_quant", "foreach_norm"),
        trigger_condition=(
            "Axis reductions, prefix/scan, broadcast expansion, or softmax/norm passes showing "
            "accuracy corruption or vector API errors on 910B2"
        ),
        hardware_constraint=(
            "910B2 ReduceSum/ReduceMax/Brcb require non-overlapping workLocal TBuf scratchpad and "
            "explicit PIPE_V synchronization before reading reduced scalars or broadcast outputs."
        ),
        strategy_rule=(
            "Supply dedicated fp32 workLocal/sharedLocal TBuf scratchpad for ReduceSum/ReduceMax "
            "instead of overlapping src/dst buffers; initialize accumulators explicitly with "
            "Duplicate(acc, 0.0f, count); insert PipeBarrier<PIPE_V>() between reduction, "
            "broadcast/Brcb, and subsequent vector elementwise instructions, resetting vector mask "
            "cleanly after masked tail reductions."
        ),
        fallback_snippet=(
            "// file: op_kernel/reduce_stage.cpp\n"
            "Duplicate(accBuf, 0.0f, reduceLen);\n"
            "PipeBarrier<PIPE_V>();\n"
            "ReduceSum<float>(outBuf, inBuf, workBuf, reduceLen);\n"
            "PipeBarrier<PIPE_V>();\n"
            "Brcb(brcbBuf, outBuf, repeatTimes, brcbParams);"
        ),
    ),
    HardwareRuleSpec(
        record_id="hw-rule:910b2:safe-gm-indexing-and-bounds",
        title="Bounds-checked GM indexing and zero-init before atomic/scatter ops",
        keywords=("SetAtomicAdd", "GetValue", "SetValue", "InitOutput", "Gather", "Segment"),
        donor_preference=("gather", "unsorted_segment_sum", "cummin", "foreach_norm", "arg_max"),
        operators_observed=("gather", "unsorted_segment_sum", "cummin", "foreach_norm", "arg_max"),
        trigger_condition=(
            "Indexed, gather/scatter, or atomic accumulation kernels (Gather, UnsortedSegmentSum, "
            "Cummin, ArgMax) encountering out-of-bounds GM reads or uninitialized output segments"
        ),
        hardware_constraint=(
            "32-bit GM offset arithmetic overflows on large tensors, and SetAtomicAdd requires "
            "explicitly zeroed GM destinations and guarded index bounds to prevent 507035 MPU faults."
        ),
        strategy_rule=(
            "Zero-initialize global outputs cleanly (via InitOutput/Duplicate+CopyOut prior to "
            "SetAtomicAdd or across empty segments); validate/clamp negative or out-of-range segment "
            "or gather indices before computing GM offsets; handle 0-length inner slices and "
            "scalar-to-GM index offsets in int64_t to prevent 32-bit overflow on large shapes."
        ),
        fallback_snippet=(
            "// file: op_kernel/safe_indexing.cpp\n"
            "int64_t dstOffset = static_cast<int64_t>(segIdx) * innerLen;\n"
            "if (segIdx >= 0 && segIdx < numSegments && innerLen > 0) {\n"
            "  SetAtomicAdd<float>();\n"
            "  DataCopyPad(outGm[dstOffset], localBuf, extParams);\n"
            "  SetAtomicNone();\n"
            "}"
        ),
    ),
    HardwareRuleSpec(
        record_id="hw-rule:910b2:pipe-barrier-and-scalar-vector-sync",
        title="Explicit PipeBarrier and SetFlag/WaitFlag sync across Scalar/Vector/MTE",
        keywords=("PipeBarrier", "SetFlag", "WaitFlag", "PIPE_V", "PIPE_ALL", "PIPE_MTE2", "PIPE_MTE3", "PIPE_S"),
        donor_preference=("cummin", "arg_max", "rms_norm", "dynamic_quant", "unsorted_segment_sum"),
        operators_observed=("cummin", "arg_max", "rms_norm", "dynamic_quant", "unsorted_segment_sum", "softmax"),
        trigger_condition=(
            "Mixed scalar loops, Vector compute, and MTE2/MTE3 DMA transfers sharing UB buffers or "
            "showing race hazards / EZ7777 barrier errors on 910B2"
        ),
        hardware_constraint=(
            "Ascend 910B2 AI Core executes Scalar (S), Vector (V), MTE2, and MTE3 pipes asynchronously; "
            "reading scalar results from UB vector buffers or reusing UB without HardEvent/PipeBarrier causes stale reads."
        ),
        strategy_rule=(
            "Use TQue EnQue/DeQue for standard MTE2->V->MTE3 handoffs, and pair SetFlag<HardEvent::V_S>/"
            "WaitFlag<HardEvent::V_S> (or MTE2_V/S_MTE3) whenever scalar code reads or writes a LocalTensor; "
            "insert PipeBarrier<PIPE_V>() between dependent vector stages sharing TBuf and reserve PipeBarrier<PIPE_ALL>() "
            "only for coarse phase boundaries."
        ),
        fallback_snippet=(
            "// file: op_kernel/pipe_sync.cpp\n"
            "SetFlag<HardEvent::V_S>(EVENT_ID0);\n"
            "WaitFlag<HardEvent::V_S>(EVENT_ID0);\n"
            "float maxVal = maxLocal.GetValue(0);\n"
            "SetFlag<HardEvent::S_V>(EVENT_ID0);\n"
            "WaitFlag<HardEvent::S_V>(EVENT_ID0);\n"
            "PipeBarrier<PIPE_V>();"
        ),
    ),
    HardwareRuleSpec(
        record_id="hw-rule:910b2:reduction-scan-bitmask-and-nan",
        title="Vectorized reduction/scan index tracking with Compare/Select bitmasks and NaN guard",
        keywords=("WholeReduceMax", "WholeReduceMin", "ReduceMax", "ReduceMin", "Compare", "Select", "GatherMask"),
        donor_preference=("arg_max", "top_k", "cummin", "softmax", "foreach_norm"),
        operators_observed=("arg_max", "top_k", "cummin", "unique", "nms", "foreach_norm"),
        trigger_condition=(
            "ArgMax, Cummin, TopK, or index-tracking reductions/prefix scans on 910B2 needing high "
            "vector throughput and accurate NaN / negative-value handling"
        ),
        hardware_constraint=(
            "Scalar GetValue/SetValue loops across large axes drop throughput <0.01x on 910B2; "
            "Compare outputs uint8_t bitmasks requiring 32B/64-element alignment and explicit NaN guards."
        ),
        strategy_rule=(
            "Vectorize ArgMax/Cummin/TopK using WholeReduceMax/WholeReduceMin or two-pass Compare/Select "
            "with uint8_t bitmask TBuf and int32/float index tracking instead of per-element scalar loops; "
            "initialize running extremum identities explicitly and guard NaN or signed-float ties."
        ),
        fallback_snippet=(
            "// file: op_kernel/vector_argmax_scan.cpp\n"
            "LocalTensor<uint8_t> maskBuf = maskTBuf.Get<uint8_t>();\n"
            "Compare(maskBuf, curFp32, bestFp32, CMPMODE::LT, tileLen);\n"
            "PipeBarrier<PIPE_V>();\n"
            "Select(bestFp32, maskBuf, curFp32, bestFp32, SELMODE::VSEL_TENSOR_TENSOR_MODE, tileLen);\n"
            "Select(bestIdx, maskBuf, curIdx, bestIdx, SELMODE::VSEL_TENSOR_TENSOR_MODE, tileLen);"
        ),
    ),
)

HARDWARE_RULE_SPECS_BY_HW: dict[str, tuple[HardwareRuleSpec, ...]] = {
    "910b2": HARDWARE_RULE_SPECS,
}


def hardware_rule_specs_for(hardware: str) -> tuple[HardwareRuleSpec, ...]:
    """Return canonical Tier 1 hardware rule specs registered for the given hardware target."""
    hw = str(hardware or "").strip().lower()
    if not hw:
        return ()
    return HARDWARE_RULE_SPECS_BY_HW.get(hw, ())


def positive_recipe_rank_key(
    item: Mapping[str, Any],
    *,
    distinguish_missing_score_eligible: bool = True,
) -> tuple[Any, ...]:
    """Deterministic quality ranking key for positive_recipe / correct_slow_baseline entries."""
    status = str(item.get("status") or "")
    is_success = int(status == "SUCCESS")

    score_raw = item.get("score_eligible")
    if score_raw is False:
        score_tier = 0
    elif score_raw is True:
        score_tier = 2 if distinguish_missing_score_eligible else 1
    else:
        score_tier = 1

    speedup: float | None = None
    for candidate in (item.get("speedup_vs_official"), item.get("speedup")):
        speedup = finite_float(candidate)
        if speedup is not None:
            break
    has_speedup = int(speedup is not None)
    speedup_val = speedup if speedup is not None else 0.0

    passed = _first_int(item, key="passed_cases") or _first_int(item, key="correctness_passed_cases") or 0
    node_id = str(item.get("node_id") or item.get("candidate_id") or "")
    return (is_success, score_tier, has_speedup, speedup_val, passed, node_id)


def negative_pitfall_rank_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    """Deterministic informativeness ranking key for negative_pitfall entries."""
    helpful = int(item.get("helpful_count") or 0)
    diag = str(item.get("diagnostic_summary") or item.get("diagnostic_excerpt") or "")
    has_diag = int(bool(diag.strip()))
    snippet = str(item.get("code_snippet") or "").strip()
    has_snippet = int(bool(snippet))
    has_source = int(bool(str(item.get("source_ref") or "").strip()))
    updated = str(item.get("updated_at") or "")
    node_id = str(item.get("node_id") or item.get("candidate_id") or "")
    rec_id = str(item.get("id") or "")
    return (
        int(helpful > 0),
        helpful,
        has_diag,
        has_snippet,
        min(len(diag), 1200),
        has_source,
        updated,
        node_id,
        rec_id,
    )


def hw_rule_donor_priority(
    spec: HardwareRuleSpec,
    operator_name: str,
    item: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Compare donor quality for a HardwareRuleSpec without ever downgrading a better match."""
    source_ref = str(item.get("source_ref") or "").strip()
    run_id = str(item.get("run_id") or "").strip()
    snippet = str(item.get("code_snippet") or "").strip()
    is_real_donor = int(bool(source_ref and run_id != "curated"))
    has_real_snippet = int(bool(snippet and snippet != spec.fallback_snippet.strip()))
    sp = finite_float(
        item.get("speedup_vs_official")
        if item.get("speedup_vs_official") is not None
        else item.get("speedup")
    )
    is_positive_recipe = int(
        str(item.get("subkind") or "") == "positive_recipe"
        or (sp is not None and sp >= FAST_RECIPE_MIN_SPEEDUP)
    )
    norm_op = normalize_operator_name(operator_name)
    pref_ops = [normalize_operator_name(op) for op in spec.donor_preference]
    if is_real_donor and norm_op in pref_ops:
        tier = 2
        pref_score = -pref_ops.index(norm_op)
    elif is_real_donor and norm_op:
        tier = 1
        pref_score = -999
    else:
        tier = 0
        pref_score = -9999
    return (
        is_real_donor,
        is_positive_recipe,
        tier,
        pref_score,
        has_real_snippet,
        positive_recipe_rank_key(item, distinguish_missing_score_eligible=False),
    )


def donor_matches_hw_rule(
    spec: HardwareRuleSpec,
    donor: Mapping[str, Any],
    donor_files: Mapping[str, str] | None = None,
) -> bool:
    """Return True iff a formal positive/baseline donor provides concrete evidence for spec."""
    status = str(donor.get("status") or "").upper()
    if status not in POSITIVE_STATUSES:
        return False
    source_ref = str(donor.get("source_ref") or "").strip()
    if not source_ref:
        return False
    speedup = finite_float(donor.get("speedup_vs_official") if donor.get("speedup_vs_official") is not None else donor.get("speedup"))
    if status == "SUCCESS" and (speedup is None or speedup < SLOW_BASELINE_MIN_SPEEDUP):
        return False

    if donor_files:
        haystack = "\n".join(_strip_cpp_comments(v) for v in donor_files.values())
    else:
        haystack = "\n".join(
            _strip_cpp_comments(donor.get(k) or "") if k == "code_snippet" else str(donor.get(k) or "")
            for k in ("code_snippet", "strategy_rule", "hardware_constraint", "trigger_condition")
        )
        kw = donor.get("keywords")
        if kw:
            haystack += "\n" + " ".join(str(x) for x in kw)
    if not haystack.strip():
        return False

    strong_hits = sum(1 for tok in spec.keywords if tok in _API_STRONG_TOKENS and tok in haystack)
    if strong_hits >= 1:
        return True
    general_hits = sum(1 for tok in spec.keywords if re.search(rf"\b{re.escape(tok)}\b", haystack))
    return general_hits >= 2


def build_hw_rule_entry(
    spec: HardwareRuleSpec,
    *,
    hardware: str,
    donor_entry: Mapping[str, Any],
    donor_files: Mapping[str, str] | None = None,
    operators_observed: Sequence[str] = (),
    prior_entry: Mapping[str, Any] | None = None,
    semantic_skeleton_enabled: bool = True,
) -> HandbookEntry:
    """Build or upgrade a Tier 1 hw_constraint_rule HandbookEntry bound to its best donor."""
    donor_op = str(donor_entry.get("operator") or "").strip()
    norm_donor_op = normalize_operator_name(donor_op) or donor_op.lower()
    obs: list[str] = []
    for raw_op in [*operators_observed, *(donor_entry.get("operators_observed") or ()), norm_donor_op]:
        norm = normalize_operator_name(str(raw_op or "")) or str(raw_op or "").strip().lower()
        if norm and norm not in obs:
            obs.append(norm)

    prior = dict(prior_entry or {})
    donor_digest = str(donor_entry.get("source_ref") or "").strip()
    if donor_files:
        snippet = (
            extract_semantic_code_skeleton(donor_files, keywords=spec.keywords)
            if semantic_skeleton_enabled
            else extract_kernel_code_snippet(donor_files, keywords=spec.keywords)
        )
    else:
        snippet = ""
    if not snippet:
        prior_snip = str(prior.get("code_snippet") or "").strip()
        prior_ref = str(prior.get("source_ref") or "").strip()
        if prior_snip and not _is_unified_diff(prior_snip) and (not prior_ref or prior_ref == donor_digest):
            snippet = prior_snip
    if not snippet:
        existing_snip = str(donor_entry.get("code_snippet") or "").strip()
        if existing_snip and not _is_unified_diff(existing_snip):
            stripped_snip = _strip_cpp_comments(existing_snip)
            if any(tok in stripped_snip for tok in spec.keywords):
                snippet = existing_snip
    if not snippet:
        snippet = spec.fallback_snippet

    manifest_index = list(donor_entry.get("source_manifest_index") or ())
    if not manifest_index and donor_files:
        manifest_index = build_source_manifest_index(donor_files)
    if not manifest_index and prior.get("source_manifest_index"):
        manifest_index = list(prior.get("source_manifest_index") or ())

    donor_speedup = finite_float(
        donor_entry.get("speedup_vs_official")
        if donor_entry.get("speedup_vs_official") is not None
        else donor_entry.get("speedup")
    )
    status = str(donor_entry.get("status") or "SUCCESS")
    score_eligible = resolve_score_eligible(donor_entry, status=status, speedup=donor_speedup)
    passed = _first_int(donor_entry, key="passed_cases")
    if passed is None:
        passed = _first_int(donor_entry, key="correctness_passed_cases")
    total = _first_int(donor_entry, key="total_cases")
    if total is None:
        total = _first_int(donor_entry, key="correctness_total_cases")

    eff_op = donor_op or (obs[0] if obs else "")
    pattern = str(donor_entry.get("compute_pattern") or computation_pattern(eff_op))
    family = str(donor_entry.get("pattern_family") or computation_pattern_family(pattern))
    now = utc_now()
    prior_helpful = int(prior.get("adopted_helpful_count", prior.get("helpful_count") or 0))
    prior_harmful = int(prior.get("adopted_harmful_count", prior.get("harmful_count") or 0))
    prior_lifecycle = str(prior.get("lifecycle_state") or "active")
    if prior_lifecycle not in LIFECYCLE_STATES:
        prior_lifecycle = "active"

    return HandbookEntry(
        id=make_entry_id(subkind="hw_constraint_rule", hardware=hardware, slug=spec.slug),
        tier="hardware_general",
        subkind="hw_constraint_rule",
        title=spec.title,
        trigger_condition=spec.trigger_condition,
        hardware_constraint=spec.hardware_constraint,
        strategy_rule=spec.strategy_rule,
        code_snippet=snippet,
        source_manifest_index=manifest_index,
        keywords=normalize_keywords([hardware, *spec.keywords, *obs]),
        rule_origin="template_anchored",
        authority="formal_evaluator",
        hardware=hardware,
        operator=eff_op,
        normalized_operator=norm_donor_op,
        compute_pattern=pattern,
        pattern_family=family,
        run_id=str(donor_entry.get("run_id") or ""),
        node_id=str(donor_entry.get("node_id") or donor_entry.get("candidate_id") or ""),
        parent_id=str(donor_entry.get("parent_id") or ""),
        status=status,
        passed_cases=passed,
        total_cases=total,
        speedup_vs_official=donor_speedup,
        score_eligible=score_eligible,
        source_ref=donor_digest,
        stage="hardware_rule",
        verified_fix_count=max(len(obs), int(prior.get("verified_fix_count") or 0)),
        operators_observed=obs,
        recalled_count=int(prior.get("recalled_count") or 0),
        source_read_count=int(prior.get("source_read_count") or 0),
        helpful_count=prior_helpful,
        harmful_count=prior_harmful,
        adopted_helpful_count=prior_helpful,
        adopted_harmful_count=prior_harmful,
        ignored_noop_count=int(prior.get("ignored_noop_count") or 0),
        recalled_by_nodes=list(prior.get("recalled_by_nodes") or []),
        source_read_by_nodes=list(prior.get("source_read_by_nodes") or []),
        attributed_by_nodes=list(prior.get("attributed_by_nodes") or []),
        verified_transfers=list(prior.get("verified_transfers") or []),
        recent_attributions=list(prior.get("recent_attributions") or []),
        lifecycle_state=prior_lifecycle,  # type: ignore[arg-type]
        lifecycle_reason=str(prior.get("lifecycle_reason") or ""),
        lifecycle_changed_at=str(prior.get("lifecycle_changed_at") or ""),
        dominated_by=str(prior.get("dominated_by") or ""),
        active=prior_lifecycle != "retired",
        created_at=str(prior.get("created_at") or now),
        updated_at=now,
    )

