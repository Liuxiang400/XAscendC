"""AscendC-native Structured Kernel Handbook (Skillbook) distillation, curation, and facade."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from typing import Any, Mapping, Sequence

from openai import OpenAI

from cannbench_adapter.fsutil import finite_float, utc_now
from control_plane.memory.failure_notes import failure_signature
from control_plane.memory.handbook.attribution import (
    _merge_usage_counters,
    _set_lifecycle_state,
    apply_lifecycle_transitions,
    deterministic_card_attributions,
    verify_card_attributions,
)
from control_plane.memory.handbook.code_utils import (
    _is_unified_diff,
    _strip_markdown_file_links,
    compute_unified_cpp_diff,
    extract_kernel_code_snippet,
)
from control_plane.memory.handbook.hw_rules import (
    CANONICAL_HW_RULE_SLOTS,
    HARDWARE_RULE_SPECS,
    HARDWARE_RULE_SPECS_BY_HW,
    HardwareRuleSlot,
    HardwareRuleSpec,
    build_hw_rule_entry,
    donor_matches_hw_rule,
    hardware_rule_specs_for,
    hw_rule_donor_priority,
    negative_pitfall_rank_key,
    positive_recipe_rank_key,
)
from control_plane.memory.handbook.models import (
    ATTRIBUTION_MODES,
    CURATION_MODES,
    DEFAULT_CURATOR_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_REFLECTOR_MODEL,
    DEFAULT_REQUEST_TIMEOUT,
    FAST_RECIPE_MIN_SPEEDUP,
    HW_RULE_MODES,
    LIFECYCLE_STATES,
    MAX_EMERGENT_HW_RULES,
    MAX_PITFALLS_PER_OP,
    MAX_RECENT_ATTRIBUTIONS,
    MAX_TOTAL_PITFALLS,
    POSITIVE_STATUSES,
    PROVENANCE_FIELDS,
    RANKING_MODES,
    SCHEMA_VERSION,
    SLOW_BASELINE_MIN_SPEEDUP,
    VALID_REASONING_EFFORTS,
    CardAttributionVerdict,
    HandbookEntry,
    _HOLLOW_ADVICE_RE,
    _REASONING_MODEL_RE,
    _clip,
    make_entry_id,
    normalize_keywords,
    normalize_operator_name,
    resolve_score_eligible,
)
from control_plane.memory.handbook.render import (
    compute_handbook_stats,
    render_handbook_markdown,
)
from control_plane.memory.handbook.skeleton import (
    SKELETON_VALIDATOR_MAX_CHARS,
    SKELETON_VALIDATOR_MAX_LINES,
    _file_manifest_priority,
    _validate_untruncated_snippet,
    build_source_manifest_index,
    extract_semantic_code_skeleton,
    validate_semantic_code_skeleton,
)
from control_plane.memory.patterns import computation_pattern, computation_pattern_family


def _strip_model_prefix(model_name: str) -> str:
    name = str(model_name or "").strip()
    if ":" in name:
        prefix, rest = name.split(":", 1)
        if prefix in {"openai", "openai-chat", "openai-responses"}:
            return rest
    elif name.startswith("openai/"):
        return name.split("/", 1)[1]
    return name


def is_reasoning_model(model_spec: Any) -> bool:
    """Return True for OpenAI reasoning models where temperature is unsupported."""
    if isinstance(model_spec, str):
        name = _strip_model_prefix(model_spec)
    elif hasattr(model_spec, "model_name"):
        name = _strip_model_prefix(str(getattr(model_spec, "model_name") or ""))
    else:
        return False
    clean = name.rsplit("/", 1)[-1].strip().lower()
    return bool(_REASONING_MODEL_RE.match(clean))


def build_model_settings(
    model_spec: Any,
    *,
    temperature: float | None = 0.0,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> dict[str, Any]:
    """Build OpenAI chat completion parameter dict for reasoning vs standard chat models."""
    if is_reasoning_model(model_spec):
        if reasoning_effort is not None:
            effort = str(reasoning_effort).strip().lower()
            if effort:
                return {"reasoning_effort": effort}
        return {}
    if temperature is not None:
        return {"temperature": float(temperature)}
    return {}


def resolve_openai_env(settings: Any) -> dict[str, Any]:
    """Resolve OpenAI-compatible credentials, base URL, and model names."""
    api_key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("ACE_OPENAI_API_KEY")
        or ""
    ).strip()
    base_url = (
        getattr(settings, "openai_base_url", None)
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
        or DEFAULT_OPENAI_BASE_URL
    )
    reflector_model = (
        getattr(settings, "reflector_model", None)
        or os.environ.get("OPENAI_MODEL")
        or DEFAULT_REFLECTOR_MODEL
    )
    curator_model = (
        getattr(settings, "curator_model", None)
        or reflector_model
        or DEFAULT_CURATOR_MODEL
    )
    return {
        "api_key": api_key,
        "base_url": str(base_url).strip() if base_url else None,
        "reflector_model": str(reflector_model).strip() if reflector_model else None,
        "curator_model": str(curator_model).strip() if curator_model else None,
    }



def classify_outcome_subkind(status: str, speedup: Any) -> str:
    """Classify formal candidate outcome into 3-tier Skillbook subkind."""
    clean_status = str(status or "").strip().upper()
    sp = finite_float(speedup)
    if clean_status == "SUCCESS":
        if sp is not None and sp >= FAST_RECIPE_MIN_SPEEDUP:
            return "positive_recipe"
        if sp is not None and SLOW_BASELINE_MIN_SPEEDUP <= sp < FAST_RECIPE_MIN_SPEEDUP:
            return "correct_slow_baseline"
        return "negative_pitfall"
    if clean_status == "CORRECT_PERF_PARTIAL":
        if sp is not None and sp >= FAST_RECIPE_MIN_SPEEDUP:
            return "positive_recipe"
        return "correct_slow_baseline"
    return "negative_pitfall"


def failure_signature_hash(
    record: Mapping[str, Any],
    signature: Mapping[str, Any] | None = None,
    *,
    subkind: str = "",
) -> str:
    """Compute a deterministic 16-hex hash for a formal failure or slow-throughput signature."""
    sig = signature if signature is not None else failure_signature(record)
    failing = sig.get("failing_cases") or []
    first_failure_type = (
        str(failing[0].get("failure_type") or "")
        if failing and isinstance(failing[0], Mapping)
        else ""
    )
    status = str(record.get("status") or "")
    speedup = finite_float(record.get("speedup_vs_official") if record.get("speedup_vs_official") is not None else record.get("speedup"))
    stage = str(sig.get("stage") or "")
    if subkind == "negative_pitfall" and status == "SUCCESS":
        stage = "performance_sub_001x"
        first_err = "speedup_none" if speedup is None else "speedup_lt_0.01x"
    else:
        first_err = str(sig.get("first_error") or "")[:120]
    payload = {
        "stage": stage,
        "error_codes": list(sig.get("error_codes") or ()),
        "error_messages": list(sig.get("error_messages") or ())[:1],
        "first_error": first_err,
        "failure_type": first_failure_type,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_objective_receipt(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, objective evaluator receipt with zero 40KB+ raw payloads."""
    sig = failure_signature(record)
    coverage = record.get("coverage") or sig.get("coverage") or {}
    passed = record.get("correctness_passed_cases")
    if passed is None and isinstance(coverage, Mapping):
        passed = coverage.get("passed_cases")
    total = record.get("correctness_total_cases")
    if total is None and isinstance(coverage, Mapping):
        total = coverage.get("total_cases")
    diag_parts: list[str] = []
    if sig.get("error_codes"):
        diag_parts.append("codes=" + ", ".join(sig["error_codes"]))
    if sig.get("error_messages"):
        diag_parts.append("error=" + str(sig["error_messages"][0])[:400])
    elif sig.get("first_error"):
        diag_parts.append("first_error=" + str(sig["first_error"])[:400])
    for case in (sig.get("failing_cases") or ())[:4]:
        detail = f"case={case.get('case_id')} state={case.get('state')}"
        if case.get("reason"):
            detail += f" reason={str(case['reason'])[:240]}"
        diag_parts.append(detail)
    raw_diag = str(record.get("diagnostic_excerpt") or "").strip()
    if raw_diag and raw_diag not in " ".join(diag_parts):
        if not diag_parts:
            diag_parts.append(raw_diag[:3800])
        else:
            remaining = max(600, 3800 - len(" | ".join(diag_parts)))
            diag_parts.append(raw_diag[:remaining])

    op = str(record.get("operator") or "")
    norm_op = normalize_operator_name(op) or op.lower()
    pattern = str(record.get("compute_pattern") or computation_pattern(op))
    family = str(record.get("pattern_family") or computation_pattern_family(pattern))
    status = str(record.get("status") or "")
    speedup = finite_float(
        record.get("speedup_vs_official")
        if record.get("speedup_vs_official") is not None
        else record.get("speedup")
    )
    score_eligible = resolve_score_eligible(record, status=status, speedup=speedup)

    return {
        "authority": str(record.get("authority") or ""),
        "run_id": str(record.get("run_id") or ""),
        "node_id": str(record.get("candidate_id") or record.get("node_id") or ""),
        "parent_id": str(record.get("parent_id") or ""),
        "operator": op,
        "normalized_operator": norm_op,
        "compute_pattern": pattern,
        "pattern_family": family,
        "hardware": str(record.get("hardware") or ""),
        "status": status,
        "compile_success": record.get("compile_success"),
        "failure_kind": record.get("failure_kind"),
        "stage": sig.get("stage", "unknown"),
        "passed_cases": passed,
        "total_cases": total,
        "speedup_vs_official": speedup,
        "score_eligible": score_eligible,
        "source_ref": str(record.get("source_ref") or ""),
        "diagnostic_summary": " | ".join(diag_parts)[:4000],
    }


def lean_provenance(record: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only the lean objective provenance metadata stored per skill."""
    return {
        "authority": "formal_evaluator",
        "run_id": str(record.get("run_id") or ""),
        "node_id": str(record.get("candidate_id") or record.get("node_id") or ""),
        "operator": str(record.get("operator") or ""),
        "compute_pattern": str(record.get("compute_pattern") or ""),
        "hardware": str(record.get("hardware") or ""),
        "status": str(record.get("status") or ""),
        "speedup_vs_official": record.get("speedup_vs_official"),
        "source_ref": str(record.get("source_ref") or ""),
    }



def _strip_json_fences(raw_text: str) -> str:
    text = str(raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


def _is_hollow_text(text: str) -> bool:
    clean = str(text or "").strip()
    if not clean:
        return True
    if "NO_ACTIONABLE_EVIDENCE" in clean.upper():
        return True
    return bool(_HOLLOW_ADVICE_RE.search(clean) and len(clean) < 160)


def _deterministic_synthesis(
    *,
    receipt: Mapping[str, Any],
    subkind: str,
    sig_hash: str,
    source_diff: str,
    child_files: Mapping[str, str],
    agent_claim: str,
    curation_mode: str,
    semantic_skeleton_enabled: bool = True,
    manifest_files: Mapping[str, str] | None = None,
) -> HandbookEntry:
    op = str(receipt.get("operator") or "operator")
    norm_op = str(receipt.get("normalized_operator") or normalize_operator_name(op) or op.lower())
    hw = str(receipt.get("hardware") or "910b2")
    pattern = str(receipt.get("compute_pattern") or computation_pattern(op))
    family = str(receipt.get("pattern_family") or computation_pattern_family(pattern))
    status = str(receipt.get("status") or "UNKNOWN")
    speedup = finite_float(receipt.get("speedup_vs_official"))
    passed = receipt.get("passed_cases")
    total = receipt.get("total_cases")
    cov_str = f"{passed}/{total}" if passed is not None and total is not None else "unknown"
    diag = _strip_markdown_file_links(str(receipt.get("diagnostic_summary") or "").strip())
    claim = _strip_markdown_file_links(" ".join(str(agent_claim or "").split()))[:260]
    speed_str = f"{speedup:.3f}x" if speedup is not None else "n/a"

    def _extract_code(files_src: Mapping[str, str]) -> str:
        if semantic_skeleton_enabled:
            return extract_semantic_code_skeleton(files_src)
        return extract_kernel_code_snippet(files_src)

    snippet = ""
    if subkind in ("positive_recipe", "correct_slow_baseline"):
        if child_files:
            snippet = _extract_code(child_files)
        if not snippet and source_diff and not _is_unified_diff(source_diff):
            snippet = _validate_untruncated_snippet(source_diff) if semantic_skeleton_enabled else source_diff[:1600]
        if not snippet and source_diff:
            snippet = _validate_untruncated_snippet(source_diff) if semantic_skeleton_enabled else source_diff[:1600]
    else:
        if source_diff and _is_unified_diff(source_diff):
            snippet = _validate_untruncated_snippet(source_diff) if semantic_skeleton_enabled else source_diff[:1600]
        if not snippet and child_files:
            snippet = _extract_code(child_files)
        if not snippet and source_diff:
            snippet = _validate_untruncated_snippet(source_diff) if semantic_skeleton_enabled else source_diff[:1600]

    detected_apis = [
        tok for tok in (
            "DataCopyPad", "DataCopy", "Cast", "PipeBarrier", "SetFlag", "WaitFlag",
            "ReduceSum", "ReduceMax", "WholeReduceMax", "Compare", "Select",
            "TBuf", "TQue", "SetAtomicAdd", "TILING_DATA_FIELD_DEF", "Brcb",
            "ACLRT_LAUNCH_KERNEL", "TORCH_LIBRARY_IMPL", "GetSysWorkSpacePtr", "REGISTER_TILING_DATA_CLASS",
        )
        if tok in (snippet + "\n" + source_diff)
    ]
    api_note = f" (APIs: {', '.join(detected_apis[:6])})" if detected_apis else ""

    if subkind == "positive_recipe":
        title = f"{op} {hw} {speed_str} kernel recipe"
        trigger = f"{op} ({pattern}/{family}) on {hw}, cases={cov_str}, verified speedup={speed_str}"
        hw_constraint = (
            f"Ascend {hw} execution adhering to 32B UB alignment, explicit pipe sync, "
            f"and verified host tiling ABI{api_note}."
        )
        strategy = (
            (f"Verified {status} ({speed_str}): {claim}" if claim else f"Verified {status} kernel implementation for {op} achieving {speed_str}")
            + api_note
        )
    elif subkind == "correct_slow_baseline":
        title = f"{op} {hw} correctness baseline ({speed_str})"
        trigger = f"{op} ({pattern}/{family}) on {hw} passed correctness ({cov_str}) at {speed_str}; temporary fallback only"
        hw_constraint = (
            f"Meets functional correctness on {hw} but throughput ({speed_str}) is below 0.10x target; "
            "do NOT copy performance strategy cross-operator."
        )
        strategy = (
            (f"Correctness baseline ({speed_str}): {claim}" if claim else f"Correctness-passing {status} baseline ({cov_str}) for {op}")
            + api_note
        )
    elif status == "SUCCESS":
        title = f"{op} {hw} sub-0.01x bottleneck pitfall ({speed_str})"
        trigger = f"{op} ({pattern}) on {hw} passed correctness ({cov_str}) but throughput stalled at {speed_str} (<0.01x)"
        hw_constraint = (
            f"On {hw}, scalar elementwise GM/UB access, single-core dispatch, or unvectorized loops "
            "cause severe (<0.01x) throughput regression even when functionally correct."
        )
        strategy = (
            f"Avoid this <0.01x implementation pattern for {op}: replace scalar/single-core loops with "
            f"multi-core host tiling, 32B-aligned DataCopy/DataCopyPad, and vectorized TBuf compute."
        )
    else:
        stage = str(receipt.get("stage") or "unknown")
        title = f"{op} {hw} {status} ({stage}) pitfall"
        trigger = f"{op} ({pattern}) on {hw} failed with {status} at stage={stage}: {diag[:180] or 'formal failure'}"
        hw_constraint = f"CANN/{hw} {stage} constraint violation detected by formal_evaluator."
        strategy = (
            f"Avoid triggering {status} at {stage} for {op}: "
            + (diag[:420] if diag else "validate headers, OpDef dtypes, 32B UB alignment, and GM bounds before submission.")
        )

    entry_id = make_entry_id(
        subkind=subkind,
        hardware=hw,
        compute_pattern=pattern,
        norm_op=norm_op,
        sig_hash=sig_hash,
        run_id=str(receipt.get("run_id") or ""),
        node_id=str(receipt.get("node_id") or ""),
        curation_mode=curation_mode,
    )
    manifest_src = manifest_files if manifest_files else child_files
    manifest_index = build_source_manifest_index(manifest_src) if manifest_src else []
    now = utc_now()
    return HandbookEntry(
        id=entry_id,
        tier="pattern_recipe",
        subkind=subkind,  # type: ignore[arg-type]
        title=title,
        trigger_condition=trigger,
        hardware_constraint=hw_constraint,
        strategy_rule=strategy,
        code_snippet=snippet,
        source_manifest_index=manifest_index,
        keywords=normalize_keywords([hw, norm_op, pattern, family, status, *detected_apis]),
        rule_origin="none",
        authority="formal_evaluator",
        hardware=hw,
        operator=op,
        normalized_operator=norm_op,
        compute_pattern=pattern,
        pattern_family=family,
        run_id=str(receipt.get("run_id") or ""),
        node_id=str(receipt.get("node_id") or ""),
        parent_id=str(receipt.get("parent_id") or ""),
        status=status,
        passed_cases=passed,
        total_cases=total,
        speedup_vs_official=speedup,
        score_eligible=receipt.get("score_eligible"),
        source_ref=str(receipt.get("source_ref") or ""),
        stage=str(receipt.get("stage") or ""),
        failure_signature_hash=sig_hash if subkind == "negative_pitfall" else "",
        diagnostic_summary=diag[:1200],
        operators_observed=[norm_op] if norm_op else [],
        active=True,
        created_at=now,
        updated_at=now,
    )


_DISTILLER_SYSTEM_PROMPT = """You are an AscendC NPU kernel compiler & performance engineer distilling formal evaluation traces into a structured Kernel Handbook.

Hard engineering rules:
1. NEVER emit hollow meta-advice (e.g., 'retrieve logs', 'inspect archived source', 'check diagnostics', 'reproduce failure').
2. NEVER repeat the same prose across title, trigger_condition, hardware_constraint, and strategy_rule. Keep each field distinct, dense, and technical.
3. ALWAYS cite concrete AscendC APIs, Tiling fields, TBuf/TQue/TPosition::VECCALC allocations, 32B alignment/DataCopyPad rules, or PipeBarrier/SetFlag/WaitFlag sync primitives grounded in the supplied code/diff.
4. LLM-FIRST SEMANTIC CODE SKELETON (CRITICAL):
   - For `positive_recipe` or `correct_slow_baseline`, ALWAYS write a concise, syntactically complete, brace-balanced 10-25 line AscendC `code_snippet` grounded directly in the supplied `.cpp/.h` source (NEVER emit unified diff lines like `--- a/`, `+++ b/`, `@@`, and NEVER truncate mid-statement or leave unclosed `{`/`(`).
   - ANCHOR ON CORE COMPUTE/OPTIMIZATION PRIMITIVES: Your `code_snippet` MUST directly show the exact core compute, reduction, matrix, quantization, or synchronization primitives cited in your `title` and `strategy_rule` (e.g., `WholeReduceSum`/`Brcb`, `Compare`/`Select`, `Mmad`/`LoadData3D`/`Matmul`, `SetFlag`/`WaitFlag`, `Cast`/`Quant`, etc.). NEVER pick a short generic DMA/allocation helper (such as `LoadTile`, `CopyIn`, `AllocTensor`, or a `DataCopyPad`-only wrapper) and NEVER spend the 25-line budget copying only the opening DMA/setup prologue of a long function while omitting the actual compute/reduction/sync core.
   - FOLD BOILERPLATE PROLOGUE WHEN NEEDED: If the core kernel function exceeds 25 lines, fold generic prologue setup / repetitive DMA boilerplate / variable initialization using `  // ... (omitted N lines)` right after the function signature so the main body of the 10-25 lines showcases the key compute/reduction/matrix/sync primitives and their essential `TBuf`/`TQue`/`LocalTensor` declarations, and ALWAYS close every opened `{`.
   - EXACT FUNCTION LINE RANGE: Start with `// file: <relpath> (L<start>-L<end>)` citing the EXACT start and end line numbers of that target function/block (use the `Symbol@L<start>-L<end>` anchors in `source_manifest_index`); NEVER write the whole file range (e.g., `L1-L506`).
   - For `negative_pitfall` or `hw_verified_repair`, extract a clean <=25 line grounded snippet or focused `parent_to_child_diff` hunk. Never invent unseen APIs or symbols.
5. If target_subkind is `negative_pitfall` on a `SUCCESS` node with speedup < 0.01x (or None), DO NOT recommend it as a positive recipe; explain the exact throughput bottleneck (e.g., scalar loop, single AI Core, uncoalesced GM access) and show the problematic vs needed pattern.
6. Only emit `skip: true` if target_subkind is `negative_pitfall` AND diagnostic_summary AND source/diff provide zero actionable technical detail.
7. POST-EVAL CAUSAL ATTRIBUTION: For each card in `recalled_cards`, emit an object in `recalled_attributions` judging whether its technique ACTUALLY landed in `parent_to_child_diff`/child code and caused the formal outcome (`ADOPTED_HELPFUL`, `ADOPTED_HARMFUL`, or `IGNORED_NOOP`). Cite concrete `matched_symbols` from the diff/code and a concise `evidence_summary` (<=240 chars). If a recalled card was merely retrieved and NOT adopted in code, ALWAYS mark `IGNORED_NOOP`.
8. Optionally emit `tier1_card` ONLY if a formal parent->child FAIL->SUCCESS repair or Slow->Fast jump (or novel verified hardware constraint grounded in child code) establishes a generalizable cross-operator Ascend 910B2 constraint/repair (`hw_verified_repair` or `hw_constraint_rule`). When `canonical_hw_rule_slots` is supplied, prefer reusing a matching `slot_id` as `tier1_card.slug` if the constraint fits that topic domain; otherwise invent a concise kebab-case slug.

Return STRICT JSON with keys:
{
  "skip": false,
  "title": "<=120 chars specific technical title",
  "trigger_condition": "<=350 chars shape/dtype/op regime or error signature",
  "hardware_constraint": "<=450 chars exact 910B2/AscendC/CANN UB, alignment, sync, or ABI constraint",
  "strategy_rule": "<=900 chars actionable implementation/fix rule naming concrete AscendC APIs",
  "code_snippet": "10-25 line brace-balanced, untruncated, source-grounded .cpp/.h skeleton (<=2200 chars)",
  "keywords": ["kw1", "kw2", ...],
  "recalled_attributions": [
    {
      "card_id": "<recalled_id>",
      "verdict": "ADOPTED_HELPFUL | ADOPTED_HARMFUL | IGNORED_NOOP",
      "confidence": "high | medium | low",
      "matched_symbols": ["DataCopyPad", "WholeReduceMax"],
      "evidence_summary": "<=240 chars citing concrete diff/code lines and formal outcome delta"
    }
  ],
  "tier1_card": null | {
    "subkind": "hw_verified_repair" | "hw_constraint_rule",
    "slug": "short-kebab-slug (for hw_constraint_rule)",
    "stage": "compile|runtime|correctness|performance (for hw_verified_repair)",
    "title": "...",
    "trigger_condition": "...",
    "hardware_constraint": "...",
    "strategy_rule": "...",
    "code_snippet": "10-25 line brace-balanced source-grounded skeleton",
    "keywords": ["..."]
  }
}"""


class AscendHandbookDistiller:
    """Single-pass AscendC kernel distiller using OpenAI-compatible chat completions or deterministic fallback."""

    def __init__(
        self,
        settings: Any,
        *,
        llm_model: str | None = None,
        llm_client: Any = None,
        allow_llm: bool = True,
    ) -> None:
        self.settings = settings
        self._llm_model = llm_model
        self._llm_client = llm_client
        self._allow_llm = bool(allow_llm)

    def has_llm_backend(self) -> bool:
        if not self._allow_llm:
            return False
        if self._llm_client is not None or self._llm_model is not None:
            return True
        env = resolve_openai_env(self.settings)
        return bool(env["api_key"] and (env["curator_model"] or env["reflector_model"]))

    def _model_and_client(self) -> tuple[str, Any, dict[str, Any]]:
        env = resolve_openai_env(self.settings)
        model_name = (
            str(self._llm_model)
            if isinstance(self._llm_model, str) and self._llm_model.strip()
            else (env["curator_model"] or env["reflector_model"] or DEFAULT_CURATOR_MODEL)
        )
        effort = getattr(self.settings, "curator_reasoning_effort", DEFAULT_REASONING_EFFORT)
        temp = getattr(self.settings, "reflector_temperature", 0.0)
        model_settings = build_model_settings(model_name, temperature=temp, reasoning_effort=effort)
        if self._llm_client is not None:
            return model_name, self._llm_client, model_settings
        timeout = float(getattr(self.settings, "llm_timeout_seconds", DEFAULT_REQUEST_TIMEOUT) or DEFAULT_REQUEST_TIMEOUT)
        client = OpenAI(api_key=env["api_key"], base_url=env["base_url"], timeout=timeout)
        return model_name, client, model_settings

    def _invoke_chat(
        self,
        client: Any,
        model_name: str,
        messages: list[dict[str, str]],
        model_settings: dict[str, Any],
    ) -> str:
        if callable(client) and not hasattr(client, "chat"):
            res = client(messages)
            return res if isinstance(res, str) else json.dumps(res)

        create_fn = client.chat.completions.create
        try:
            sig = inspect.signature(create_fn)
            params = sig.parameters
            accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            accepts_varkw = True

        kwargs: dict[str, Any] = {"model": model_name, "messages": messages}
        extra_candidates: dict[str, Any] = {
            **model_settings,
            "response_format": {"type": "json_object"},
        }
        for key, val in extra_candidates.items():
            if accepts_varkw or key in params:
                kwargs[key] = val

        resp = None
        for _ in range(3):
            try:
                resp = create_fn(**kwargs)
                break
            except TypeError:
                if kwargs == {"model": model_name, "messages": messages}:
                    raise
                kwargs = {"model": model_name, "messages": messages}
            except Exception as exc:
                msg = str(exc).lower()
                if "reasoning_effort" in kwargs and "reasoning_effort" in msg:
                    kwargs.pop("reasoning_effort", None)
                elif "response_format" in kwargs and ("response_format" in msg or "json_object" in msg):
                    kwargs.pop("response_format", None)
                else:
                    raise
        if resp is None:
            resp = create_fn(model=model_name, messages=messages)

        choice = resp.choices[0].message
        return str(getattr(choice, "content", "") or "")

    def distill(
        self,
        *,
        record: Mapping[str, Any],
        parent_record: Mapping[str, Any] | None = None,
        source_diff: str = "",
        child_files: Mapping[str, str] | None = None,
        parent_files: Mapping[str, str] | None = None,
        manifest_files: Mapping[str, str] | None = None,
        recalled_entries: Sequence[Mapping[str, Any]] = (),
        source_read_ids: Sequence[str] = (),
        curation_mode: str = "curated",
        hw_rule_mode: str | None = None,
        semantic_skeleton_enabled: bool | None = None,
    ) -> tuple[list[HandbookEntry], list[CardAttributionVerdict], str, bool]:
        """Distill one formal evaluation record into structured HandbookEntry card(s) and verified attributions."""
        if str(record.get("authority") or "") != "formal_evaluator":
            raise ValueError("Handbook curation requires authority='formal_evaluator'")

        eff_hw_rule_mode = hw_rule_mode or getattr(self.settings, "hw_rule_mode", "schema_anchored")
        eff_skeleton = (
            bool(semantic_skeleton_enabled)
            if semantic_skeleton_enabled is not None
            else bool(getattr(self.settings, "semantic_skeleton_enabled", True))
        )

        receipt = build_objective_receipt(record)
        subkind_target = classify_outcome_subkind(receipt["status"], receipt["speedup_vs_official"])
        sig = failure_signature(record)
        sig_hash = failure_signature_hash(record, sig, subkind=subkind_target)
        agent_claim = str(record.get("agent_claim") or record.get("strategy_summary") or "").strip()[:800]
        files_map = dict(child_files or {})
        all_manifest_files = dict(manifest_files) if manifest_files else files_map
        manifest_index = build_source_manifest_index(all_manifest_files) if all_manifest_files else []

        parent_to_child_diff = source_diff[:24000] if source_diff and _is_unified_diff(source_diff) else ""
        if not parent_to_child_diff and parent_files and files_map:
            parent_to_child_diff = compute_unified_cpp_diff(parent_files, files_map, max_chars=24000)

        if not source_diff and files_map:
            if parent_to_child_diff:
                source_diff = parent_to_child_diff
            else:
                source_diff = "\n\n".join(
                    f"// file: {name}\n{files_map[name]}"
                    for name in sorted(files_map)
                )[:24000]

        det_entry = _deterministic_synthesis(
            receipt=receipt,
            subkind=subkind_target,
            sig_hash=sig_hash,
            source_diff=source_diff,
            child_files=files_map,
            agent_claim=agent_claim,
            curation_mode=curation_mode,
            semantic_skeleton_enabled=eff_skeleton,
            manifest_files=all_manifest_files,
        )

        if not self.has_llm_backend():
            det_attributions = deterministic_card_attributions(
                recalled_entries=recalled_entries,
                source_read_ids=source_read_ids,
                record=record,
                parent_record=parent_record,
                parent_to_child_diff=parent_to_child_diff,
                child_files=files_map,
            )
            return [det_entry], det_attributions, "deterministic_fallback", False

        model_name, client, model_settings = self._model_and_client()
        reads_set = {str(x) for x in source_read_ids if x}
        recalled_ctx = [
            {
                "id": str(e.get("id") or ""),
                "subkind": str(e.get("subkind") or ""),
                "title": str(e.get("title") or ""),
                "strategy_rule": str(e.get("strategy_rule") or "")[:320],
                "keywords": list(e.get("keywords") or ())[:10],
                "was_source_read": str(e.get("id") or "") in reads_set,
            }
            for e in recalled_entries
            if isinstance(e, Mapping) and e.get("id")
        ]
        # Provide full source to LLM first (LLM-First skeleton extraction), annotated with per-file key symbol line anchors.
        manifest_syms_by_path = {
            str(m.get("path") or ""): (int(m.get("lines") or 0), list(m.get("symbols") or ()))
            for m in manifest_index
        }
        source_chunks: list[str] = []
        for name in sorted(files_map, key=_file_manifest_priority):
            n_lines, syms = manifest_syms_by_path.get(name, (len(str(files_map[name]).splitlines()), []))
            sym_note = f"; key symbols: {', '.join(syms)}" if syms else ""
            source_chunks.append(f"// file: {name} ({n_lines}L{sym_note})\n{files_map[name]}")
        full_source_text = "\n\n".join(source_chunks)[:32000] if source_chunks else ""
        user_payload: dict[str, Any] = {
            "target_subkind": subkind_target,
            "objective_receipt": receipt,
            "parent_status": str((parent_record or {}).get("status") or ""),
            "parent_speedup": finite_float(
                (parent_record or {}).get("speedup_vs_official")
                if (parent_record or {}).get("speedup_vs_official") is not None
                else (parent_record or {}).get("speedup")
            ),
            "agent_claim_unverified": agent_claim,
            "recalled_cards": recalled_ctx,
            "source_manifest_index": manifest_index,
            "parent_to_child_diff": parent_to_child_diff,
            "source_or_diff": full_source_text or source_diff[:24000],
        }
        if eff_hw_rule_mode == "pure_emergent":
            user_payload["canonical_hw_rule_slots"] = [
                {"slot_id": slot.slot_id, "topic_domain": slot.topic_domain}
                for slot in CANONICAL_HW_RULE_SLOTS
            ]

        messages = [
            {"role": "system", "content": _DISTILLER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        raw_response = self._invoke_chat(client, model_name, messages, model_settings)
        parsed = _parse_json_payload(raw_response)

        # Parse structured recalled_attributions (with fallback support for legacy recalled_feedback map)
        raw_attr_list: list[dict[str, Any]] = []
        if isinstance(parsed.get("recalled_attributions"), list):
            for item in parsed["recalled_attributions"]:
                if isinstance(item, Mapping):
                    raw_attr_list.append(dict(item))
        elif isinstance(parsed.get("recalled_feedback"), Mapping):
            for k, v in parsed["recalled_feedback"].items():
                if isinstance(v, int) and not isinstance(v, bool) and v in (-1, 0, 1):
                    verdict_str = "ADOPTED_HELPFUL" if v == 1 else ("ADOPTED_HARMFUL" if v == -1 else "IGNORED_NOOP")
                    raw_attr_list.append({
                        "card_id": str(k),
                        "verdict": verdict_str,
                        "confidence": "medium",
                        "matched_symbols": [],
                        "evidence_summary": "",
                    })

        if raw_attr_list:
            verified_attributions = verify_card_attributions(
                raw_attr_list,
                recalled_entries=recalled_entries,
                source_read_ids=source_read_ids,
                record=record,
                parent_record=parent_record,
                parent_to_child_diff=parent_to_child_diff,
                child_files=files_map,
            )
        else:
            verified_attributions = deterministic_card_attributions(
                recalled_entries=recalled_entries,
                source_read_ids=source_read_ids,
                record=record,
                parent_record=parent_record,
                parent_to_child_diff=parent_to_child_diff,
                child_files=files_map,
            )

        if parsed.get("skip") is True and subkind_target == "negative_pitfall" and not receipt["diagnostic_summary"] and not source_diff:
            return [], verified_attributions, "llm_handbook_distiller", True

        title = _strip_markdown_file_links(str(parsed.get("title") or "").strip())
        trigger = _strip_markdown_file_links(str(parsed.get("trigger_condition") or "").strip())
        constraint = _strip_markdown_file_links(str(parsed.get("hardware_constraint") or "").strip())
        strategy = _strip_markdown_file_links(str(parsed.get("strategy_rule") or "").strip())
        llm_snippet = str(parsed.get("code_snippet") or "").strip()

        if _is_hollow_text(strategy):
            strategy = det_entry.strategy_rule
        if _is_hollow_text(constraint):
            constraint = det_entry.hardware_constraint
        if not trigger:
            trigger = det_entry.trigger_condition
        if not title:
            title = det_entry.title

        # LLM-First semantic skeleton verification -> deterministic fallback only on failure
        allow_diff_snip = subkind_target == "negative_pitfall"
        if eff_skeleton:
            ok_snip, _ = validate_semantic_code_skeleton(
                llm_snippet,
                files_map,
                source_diff=source_diff,
                allow_diff=allow_diff_snip,
                max_lines=SKELETON_VALIDATOR_MAX_LINES,
                max_chars=SKELETON_VALIDATOR_MAX_CHARS,
            )
            snippet = llm_snippet if ok_snip else det_entry.code_snippet
        else:
            if subkind_target in {"positive_recipe", "correct_slow_baseline"}:
                if not llm_snippet or (_is_unified_diff(llm_snippet) and det_entry.code_snippet and not _is_unified_diff(det_entry.code_snippet)):
                    snippet = det_entry.code_snippet
                else:
                    snippet = llm_snippet[:1600]
            else:
                snippet = (llm_snippet or det_entry.code_snippet)[:1600]

        keywords = normalize_keywords([
            *det_entry.keywords,
            *(parsed.get("keywords") if isinstance(parsed.get("keywords"), list) else []),
        ])

        primary = det_entry.model_copy(update={
            "title": _clip(title, 120),
            "trigger_condition": _clip(trigger, 350),
            "hardware_constraint": _clip(constraint, 450),
            "strategy_rule": _clip(strategy, 900),
            "code_snippet": (
                _validate_untruncated_snippet(
                    snippet, max_lines=SKELETON_VALIDATOR_MAX_LINES, max_chars=SKELETON_VALIDATOR_MAX_CHARS
                )
                if eff_skeleton
                else snippet[:1600]
            ),
            "source_manifest_index": manifest_index,
            "keywords": keywords,
        })

        entries: list[HandbookEntry] = [primary]

        tier1_raw = parsed.get("tier1_card")
        if isinstance(tier1_raw, Mapping):
            t1_subkind = str(tier1_raw.get("subkind") or "").strip()
            t1_strategy = str(tier1_raw.get("strategy_rule") or "").strip()
            t1_constraint = str(tier1_raw.get("hardware_constraint") or "").strip()
            parent_st = str((parent_record or {}).get("status") or "").strip().upper()
            parent_sp = finite_float(
                (parent_record or {}).get("speedup_vs_official")
                if (parent_record or {}).get("speedup_vs_official") is not None
                else (parent_record or {}).get("speedup")
            )
            child_sp = receipt["speedup_vs_official"]
            is_fail_to_success = bool(parent_st and parent_st not in POSITIVE_STATUSES and receipt["status"] in POSITIVE_STATUSES)
            is_slow_to_fast = bool(
                parent_sp is not None
                and child_sp is not None
                and (
                    (parent_sp < FAST_RECIPE_MIN_SPEEDUP and child_sp >= 0.20)
                    or (parent_sp > 0 and child_sp >= 2.0 * parent_sp)
                )
            )
            pure_emergent_gate = (
                eff_hw_rule_mode != "pure_emergent"
                or (
                    bool(files_map or parent_to_child_diff)
                    and (is_fail_to_success or is_slow_to_fast)
                )
            )
            if (
                t1_subkind in {"hw_verified_repair", "hw_constraint_rule"}
                and not _is_hollow_text(t1_strategy)
                and not _is_hollow_text(t1_constraint)
                and (subkind_target in {"positive_recipe", "correct_slow_baseline"})
                and pure_emergent_gate
            ):
                t1_stage = str(tier1_raw.get("stage") or sig.get("stage") or "unknown")
                t1_slug = str(tier1_raw.get("slug") or "")
                t1_sig_hash = failure_signature_hash(parent_record or record) if t1_subkind == "hw_verified_repair" else ""
                t1_id = make_entry_id(
                    subkind=t1_subkind,
                    hardware=receipt["hardware"],
                    slug=t1_slug or "learned-rule",
                    stage=t1_stage,
                    sig_hash=t1_sig_hash or sig_hash,
                )
                transition = f"{parent_st} -> {receipt['status']}" if parent_st else receipt["status"]
                raw_t1_snip = str(tier1_raw.get("code_snippet") or "").strip()
                if eff_skeleton:
                    t1_ok, _ = validate_semantic_code_skeleton(
                        raw_t1_snip,
                        files_map,
                        source_diff=parent_to_child_diff or source_diff,
                        allow_diff=(t1_subkind == "hw_verified_repair"),
                        max_lines=SKELETON_VALIDATOR_MAX_LINES,
                        max_chars=SKELETON_VALIDATOR_MAX_CHARS,
                    )
                    if t1_ok:
                        t1_snippet = raw_t1_snip
                    elif t1_subkind == "hw_verified_repair" and parent_to_child_diff:
                        t1_snippet = _validate_untruncated_snippet(
                            parent_to_child_diff,
                            max_lines=SKELETON_VALIDATOR_MAX_LINES,
                            max_chars=SKELETON_VALIDATOR_MAX_CHARS,
                        )
                    else:
                        t1_snippet = primary.code_snippet
                else:
                    t1_snippet = (
                        raw_t1_snip
                        or (parent_to_child_diff[:1600] if t1_subkind == "hw_verified_repair" and parent_to_child_diff else "")
                        or primary.code_snippet
                    )
                t1_entry = HandbookEntry(
                    id=t1_id,
                    tier="hardware_general",
                    subkind=t1_subkind,  # type: ignore[arg-type]
                    title=str(tier1_raw.get("title") or primary.title),
                    trigger_condition=str(tier1_raw.get("trigger_condition") or primary.trigger_condition),
                    hardware_constraint=t1_constraint,
                    strategy_rule=t1_strategy,
                    code_snippet=t1_snippet,
                    source_manifest_index=manifest_index,
                    keywords=normalize_keywords([
                        receipt["hardware"],
                        t1_subkind,
                        *(tier1_raw.get("keywords") if isinstance(tier1_raw.get("keywords"), list) else []),
                    ]),
                    rule_origin="llm_emergent",
                    authority="formal_evaluator",
                    hardware=receipt["hardware"],
                    operator=receipt["operator"],
                    normalized_operator=receipt["normalized_operator"],
                    compute_pattern=receipt["compute_pattern"],
                    pattern_family=receipt["pattern_family"],
                    run_id=receipt["run_id"],
                    node_id=receipt["node_id"],
                    parent_id=receipt["parent_id"],
                    status=receipt["status"],
                    passed_cases=receipt["passed_cases"],
                    total_cases=receipt["total_cases"],
                    speedup_vs_official=receipt["speedup_vs_official"],
                    score_eligible=receipt["score_eligible"],
                    source_ref=receipt["source_ref"],
                    stage=t1_stage,
                    failure_signature_hash=t1_sig_hash or sig_hash,
                    diagnostic_summary=receipt["diagnostic_summary"][:1200],
                    verified_fix_count=1,
                    example_transition=transition,
                    verified_transitions=[f"{receipt['run_id']}:{receipt['node_id']}"] if receipt["run_id"] and receipt["node_id"] else [],
                    operators_observed=[receipt["normalized_operator"]] if receipt["normalized_operator"] else [],
                    active=True,
                    created_at=primary.created_at,
                    updated_at=primary.updated_at,
                )
                entries.append(t1_entry)

        return entries, verified_attributions, "llm_handbook_distiller", False



def merge_entry_into_store(
    entries: dict[str, dict[str, Any]],
    raw_entry: Mapping[str, Any] | HandbookEntry,
) -> str:
    """Merge a HandbookEntry into an existing entries mapping without losing counters or champions."""
    entry_dict = raw_entry.model_dump() if isinstance(raw_entry, HandbookEntry) else dict(raw_entry)
    eid = str(entry_dict.get("id") or "")
    if not eid:
        raise ValueError("HandbookEntry requires a non-empty id")
    now = utc_now()
    entry_dict.setdefault("created_at", now)
    if not entry_dict["created_at"]:
        entry_dict["created_at"] = now
    entry_dict["updated_at"] = now

    prior = entries.get(eid)
    if not isinstance(prior, Mapping):
        entries[eid] = entry_dict
        return eid

    subkind = str(entry_dict.get("subkind") or prior.get("subkind") or "")
    if subkind in ("positive_recipe", "correct_slow_baseline"):
        same_node = (
            str(prior.get("run_id") or "") == str(entry_dict.get("run_id") or "")
            and bool(entry_dict.get("run_id"))
            and (
                str(prior.get("node_id") or "") == str(entry_dict.get("node_id") or "")
                or (
                    bool(entry_dict.get("original_candidate_id"))
                    and str(entry_dict.get("original_candidate_id")) == str(prior.get("node_id") or "")
                )
            )
        )
        if not same_node and positive_recipe_rank_key(prior) > positive_recipe_rank_key(entry_dict):
            merged = dict(prior)
            _merge_usage_counters(merged, entry_dict)
            entries[eid] = merged
            return eid
        merged = dict(entry_dict)
        _merge_usage_counters(merged, prior)
        # Donor upgrade restores a quarantined entry back to active
        if str(prior.get("lifecycle_state") or "") == "quarantine" and not same_node:
            _set_lifecycle_state(merged, "active", reason="upgraded_donor", now=now)
        entries[eid] = merged
        return eid

    if subkind == "hw_verified_repair":
        merged_ops = list(dict.fromkeys([
            *(prior.get("operators_observed") or ()),
            *(entry_dict.get("operators_observed") or ()),
        ]))
        prior_trans = list(prior.get("verified_transitions") or ())
        new_trans = list(entry_dict.get("verified_transitions") or ())
        merged_trans = list(dict.fromkeys([*prior_trans, *new_trans]))
        winner = dict(entry_dict)
        _merge_usage_counters(winner, prior)
        winner["operators_observed"] = [o for o in merged_ops if o]
        winner["verified_transitions"] = merged_trans
        winner["verified_fix_count"] = max(len(merged_trans), int(prior.get("verified_fix_count") or 1))
        if not winner.get("code_snippet"):
            winner["code_snippet"] = prior.get("code_snippet") or ""
        if not winner.get("example_transition"):
            winner["example_transition"] = prior.get("example_transition") or ""
        entries[eid] = winner
        return eid

    if subkind == "negative_pitfall":
        if negative_pitfall_rank_key(prior) > negative_pitfall_rank_key(entry_dict):
            merged = dict(prior)
            _merge_usage_counters(merged, entry_dict)
        else:
            merged = dict(entry_dict)
            _merge_usage_counters(merged, prior)
        entries[eid] = merged
        return eid

    # hw_constraint_rule or custom entry
    merged_ops = list(dict.fromkeys([
        *(prior.get("operators_observed") or ()),
        *(entry_dict.get("operators_observed") or ()),
    ]))
    merged_trans = list(dict.fromkeys([
        *(prior.get("verified_transitions") or ()),
        *(entry_dict.get("verified_transitions") or ()),
    ]))
    if positive_recipe_rank_key(prior) > positive_recipe_rank_key(entry_dict):
        winner = dict(prior)
        _merge_usage_counters(winner, entry_dict)
    else:
        winner = dict(entry_dict)
        _merge_usage_counters(winner, prior)
    winner["operators_observed"] = [o for o in merged_ops if o]
    winner["verified_transitions"] = merged_trans
    winner["verified_fix_count"] = max(
        len(merged_ops),
        len(merged_trans),
        int(prior.get("verified_fix_count") or 0),
        int(entry_dict.get("verified_fix_count") or 0),
    )
    if not winner.get("code_snippet"):
        winner["code_snippet"] = prior.get("code_snippet") or entry_dict.get("code_snippet") or ""
    entries[eid] = winner
    return eid


def maintain_handbook_invariants(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    hardware: str = "",
    donor_candidates: Sequence[Mapping[str, Any]] = (),
    donor_files_map: Mapping[str, Mapping[str, str]] | None = None,
    observed_operators: Sequence[str] = (),
    hw_rule_mode: str = "schema_anchored",
    lifecycle_enabled: bool = True,
    semantic_skeleton_enabled: bool = True,
) -> dict[str, dict[str, Any]]:
    """Enforce Skillbook curated invariants across Tier 1 and Tier 2 entries."""
    if hw_rule_mode not in HW_RULE_MODES:
        raise ValueError(f"Unsupported hw_rule_mode={hw_rule_mode!r}")

    preserved: dict[str, dict[str, Any]] = {}
    hw_rules: dict[str, dict[str, Any]] = {}
    hw_repairs: dict[str, dict[str, Any]] = {}
    positives_by_hw_op: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    baselines_by_hw_op: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    pitfalls_by_sig: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
    now = utc_now()

    for eid, raw_entry in entries.items():
        if not isinstance(raw_entry, Mapping):
            continue
        entry = dict(raw_entry)
        entry.setdefault("id", eid)
        if (
            entry.get("active", True) is False
            or entry.get("lifecycle_state") == "retired"
            or entry.get("authority") != "formal_evaluator"
        ):
            if entry.get("active", True) is False or entry.get("lifecycle_state") == "retired":
                entry["active"] = False
                entry.setdefault("lifecycle_state", "retired")
            preserved[eid] = entry
            continue

        tier = str(entry.get("tier") or "")
        subkind = str(entry.get("subkind") or "")
        ehw = str(entry.get("hardware") or hardware or "").strip().lower()
        op_raw = str(entry.get("operator") or "")
        norm_op = str(entry.get("normalized_operator") or normalize_operator_name(op_raw) or op_raw.lower())

        if tier == "hardware_general" or subkind in {"hw_constraint_rule", "hw_verified_repair"} or eid.startswith(("hw-rule:", "hw-repair:")):
            if subkind == "hw_verified_repair" or eid.startswith("hw-repair:"):
                prev = hw_repairs.get(eid)
                if prev is None:
                    hw_repairs[eid] = entry
                else:
                    merged_ops = list(dict.fromkeys([*(prev.get("operators_observed") or ()), *(entry.get("operators_observed") or ()), norm_op]))
                    merged_ops = [o for o in merged_ops if o]
                    winner = dict(entry) if positive_recipe_rank_key(entry) > positive_recipe_rank_key(prev) else dict(prev)
                    _merge_usage_counters(winner, prev if winner is not prev else entry)
                    winner["operators_observed"] = merged_ops
                    transitions = list(winner.get("verified_transitions") or ())
                    winner["verified_fix_count"] = max(
                        len(transitions),
                        int(prev.get("verified_fix_count") or 0) + int(entry.get("verified_fix_count") or 0)
                        if not transitions else len(transitions),
                    )
                    if not winner.get("code_snippet"):
                        winner["code_snippet"] = prev.get("code_snippet") or entry.get("code_snippet") or ""
                    if not winner.get("example_transition"):
                        winner["example_transition"] = prev.get("example_transition") or entry.get("example_transition") or ""
                    hw_repairs[eid] = winner
            else:
                prev_rule = hw_rules.get(eid)
                if prev_rule is None:
                    hw_rules[eid] = entry
                else:
                    merged_ops = list(dict.fromkeys([*(prev_rule.get("operators_observed") or ()), *(entry.get("operators_observed") or ()), norm_op]))
                    merged_ops = [o for o in merged_ops if o]
                    winner = dict(entry) if positive_recipe_rank_key(entry) > positive_recipe_rank_key(prev_rule) else dict(prev_rule)
                    _merge_usage_counters(winner, prev_rule if winner is not prev_rule else entry)
                    winner["operators_observed"] = merged_ops
                    winner["verified_fix_count"] = max(
                        len(merged_ops),
                        len(winner.get("verified_transitions") or ()),
                        int(prev_rule.get("verified_fix_count") or 0),
                        int(entry.get("verified_fix_count") or 0),
                    )
                    hw_rules[eid] = winner
            continue

        if subkind == "positive_recipe":
            positives_by_hw_op.setdefault((ehw, norm_op), []).append((eid, entry))
        elif subkind == "correct_slow_baseline":
            baselines_by_hw_op.setdefault((ehw, norm_op), []).append((eid, entry))
        else:
            sig_hash = str(entry.get("failure_signature_hash") or failure_signature_hash(entry, subkind="negative_pitfall"))
            key = (ehw, norm_op, sig_hash)
            prev_pair = pitfalls_by_sig.get(key)
            if prev_pair is None:
                pitfalls_by_sig[key] = (eid, entry)
            else:
                prev_id, prev_entry = prev_pair
                if negative_pitfall_rank_key(entry) > negative_pitfall_rank_key(prev_entry):
                    merged = dict(entry)
                    _merge_usage_counters(merged, prev_entry)
                    pitfalls_by_sig[key] = (eid, merged)
                else:
                    merged = dict(prev_entry)
                    _merge_usage_counters(merged, entry)
                    pitfalls_by_sig[key] = (prev_id, merged)

    # 1) Champion positive_recipe per (hardware, norm_op) + soft-retirement of superseded entries
    surviving_positives: list[dict[str, Any]] = []
    champion_id_by_hw_op: dict[tuple[str, str], str] = {}
    for hw_op, group in positives_by_hw_op.items():
        best_id, best_entry = max(group, key=lambda pair: positive_recipe_rank_key(pair[1]))
        champion_id_by_hw_op[hw_op] = best_id
        merged = dict(best_entry)
        for oid, other in group:
            if oid != best_id:
                _merge_usage_counters(merged, other)
                if lifecycle_enabled:
                    retired = dict(other)
                    _set_lifecycle_state(
                        retired, "retired", reason="superseded_same_op", dominated_by=best_id, now=now
                    )
                    preserved[oid] = retired
        preserved[best_id] = merged
        surviving_positives.append(merged)

    surviving_baselines: list[dict[str, Any]] = []
    for hw_op, group in baselines_by_hw_op.items():
        if hw_op in positives_by_hw_op:
            if lifecycle_enabled:
                winner_id = champion_id_by_hw_op[hw_op]
                for oid, other in group:
                    retired = dict(other)
                    _set_lifecycle_state(
                        retired, "retired", reason="superseded_same_op", dominated_by=winner_id, now=now
                    )
                    preserved[oid] = retired
            continue  # superseded by >=0.10x positive_recipe
        best_id, best_entry = max(group, key=lambda pair: positive_recipe_rank_key(pair[1]))
        merged = dict(best_entry)
        for oid, other in group:
            if oid != best_id:
                _merge_usage_counters(merged, other)
                if lifecycle_enabled:
                    retired = dict(other)
                    _set_lifecycle_state(
                        retired, "retired", reason="superseded_same_op", dominated_by=best_id, now=now
                    )
                    preserved[oid] = retired
        preserved[best_id] = merged
        surviving_baselines.append(merged)

    # 2) Bounded negative_pitfall curation
    pitfalls_by_hw_op: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    for eid, p_entry in pitfalls_by_sig.values():
        ehw = str(p_entry.get("hardware") or hardware or "").strip().lower()
        op_raw = str(p_entry.get("operator") or "")
        norm_op = str(p_entry.get("normalized_operator") or normalize_operator_name(op_raw) or op_raw.lower())
        pitfalls_by_hw_op.setdefault((ehw, norm_op), []).append((eid, p_entry))

    per_op_capped: list[tuple[str, dict[str, Any]]] = []
    for group in pitfalls_by_hw_op.values():
        ranked = sorted(group, key=lambda pair: negative_pitfall_rank_key(pair[1]), reverse=True)
        per_op_capped.extend(ranked[:MAX_PITFALLS_PER_OP])

    if len(per_op_capped) > MAX_TOTAL_PITFALLS:
        by_op_buckets: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for eid, p_entry in sorted(
            per_op_capped,
            key=lambda pair: negative_pitfall_rank_key(pair[1]),
            reverse=True,
        ):
            op_raw = str(p_entry.get("operator") or "")
            norm_op = str(p_entry.get("normalized_operator") or normalize_operator_name(op_raw) or op_raw.lower())
            by_op_buckets.setdefault(norm_op, []).append((eid, p_entry))

        selected_negs: list[tuple[str, dict[str, Any]]] = []
        op_order = sorted(
            by_op_buckets,
            key=lambda k: negative_pitfall_rank_key(by_op_buckets[k][0][1]),
            reverse=True,
        )
        idx = 0
        while len(selected_negs) < MAX_TOTAL_PITFALLS:
            added = False
            for op_key in op_order:
                bucket = by_op_buckets[op_key]
                if idx < len(bucket):
                    selected_negs.append(bucket[idx])
                    added = True
                    if len(selected_negs) >= MAX_TOTAL_PITFALLS:
                        break
            if not added:
                break
            idx += 1
        per_op_capped = selected_negs

    for eid, p_entry in per_op_capped:
        preserved[eid] = p_entry

    # 3) Tier 1 hw_verified_repair
    for eid, r_entry in hw_repairs.items():
        preserved[eid] = r_entry

    # 4) Tier 1 hw_constraint_rule
    if hw_rule_mode == "pure_emergent":
        # Pure Z0 mode: NEVER instantiate HARDWARE_RULE_SPECS templates; keep only emergent LLM rules.
        emergent_rules: list[tuple[str, dict[str, Any]]] = []
        for eid, rule in hw_rules.items():
            if rule.get("rule_origin") == "template_anchored":
                continue
            cleaned = dict(rule)
            if not cleaned.get("rule_origin") or cleaned.get("rule_origin") == "none":
                cleaned["rule_origin"] = "llm_emergent"
            emergent_rules.append((eid, cleaned))
        emergent_rules.sort(
            key=lambda pair: (
                len(pair[1].get("operators_observed") or ()),
                int(pair[1].get("adopted_helpful_count", pair[1].get("helpful_count") or 0))
                - int(pair[1].get("adopted_harmful_count", pair[1].get("harmful_count") or 0)),
                positive_recipe_rank_key(pair[1], distinguish_missing_score_eligible=False),
            ),
            reverse=True,
        )
        for rank_idx, (eid, rule) in enumerate(emergent_rules):
            if rank_idx >= MAX_EMERGENT_HW_RULES and lifecycle_enabled:
                _set_lifecycle_state(rule, "quarantine", reason="emergent_hw_rule_cap", now=now)
            preserved[eid] = rule
    else:
        # schema_anchored mode (strict Z0 donor-gated template activation)
        target_hardwares = {
            str(e.get("hardware") or "").strip().lower()
            for e in [*surviving_positives, *surviving_baselines, *hw_rules.values()]
            if e.get("hardware")
        }
        if hardware:
            target_hardwares.add(str(hardware).strip().lower())

        all_donors = [*surviving_positives, *surviving_baselines, *[dict(d) for d in donor_candidates if isinstance(d, Mapping)]]

        files_lookup = donor_files_map or {}
        known_spec_ids: set[str] = set()
        for hw_name in sorted(target_hardwares):
            specs = hardware_rule_specs_for(hw_name)
            if not specs:
                continue
            hw_donors = [
                d for d in all_donors
                if str(d.get("hardware") or hw_name).strip().lower() == hw_name
            ]
            for spec in specs:
                known_spec_ids.add(spec.record_id)
                prior = hw_rules.get(spec.record_id)
                matched: list[dict[str, Any]] = []
                obs_ops: list[str] = [str(op) for op in observed_operators if op]
                for d in hw_donors:
                    d_ref = str(d.get("source_ref") or "").strip().lower()
                    d_files = files_lookup.get(d_ref)
                    if donor_matches_hw_rule(spec, d, d_files):
                        matched.append(d)
                        d_norm = str(d.get("normalized_operator") or normalize_operator_name(str(d.get("operator") or "")))
                        if d_norm and d_norm not in obs_ops:
                            obs_ops.append(d_norm)

                if not matched and prior is None:
                    continue  # Strict Z0: never pre-seed hw-rule into an empty or unmatched store

                if matched:
                    best_donor = max(
                        matched,
                        key=lambda d: hw_rule_donor_priority(spec, str(d.get("operator") or ""), d),
                    )
                    best_prio = hw_rule_donor_priority(spec, str(best_donor.get("operator") or ""), best_donor)
                    if prior is not None:
                        prior_prio = hw_rule_donor_priority(spec, str(prior.get("operator") or ""), prior)
                        best_ref = str(best_donor.get("source_ref") or "").strip().lower()
                        best_has_files = bool(
                            files_lookup.get(best_ref)
                            or (best_donor.get("code_snippet") and not _is_unified_diff(str(best_donor.get("code_snippet") or "")))
                        )
                        if (
                            (prior_prio > best_prio or not best_has_files)
                            and not _is_unified_diff(str(prior.get("code_snippet") or ""))
                        ):
                            merged_prior = dict(prior)
                            merged_prior.setdefault("rule_origin", "template_anchored")
                            merged_ops = list(dict.fromkeys([
                                *(prior.get("operators_observed") or ()),
                                *(d.get("normalized_operator") or normalize_operator_name(str(d.get("operator") or "")) for d in matched),
                            ]))
                            merged_prior["operators_observed"] = [o for o in merged_ops if o]
                            merged_prior["verified_fix_count"] = max(
                                int(prior.get("verified_fix_count") or 0),
                                len(merged_prior["operators_observed"]),
                            )
                            if not merged_prior.get("source_manifest_index") and best_donor.get("source_manifest_index"):
                                merged_prior["source_manifest_index"] = list(best_donor["source_manifest_index"])
                            preserved[spec.record_id] = merged_prior
                            continue
                    best_ref = str(best_donor.get("source_ref") or "").strip().lower()
                    built = build_hw_rule_entry(
                        spec,
                        hardware=hw_name,
                        donor_entry=best_donor,
                        donor_files=files_lookup.get(best_ref),
                        operators_observed=[
                            *(prior.get("operators_observed") or () if prior else ()),
                            *(d.get("normalized_operator") or normalize_operator_name(str(d.get("operator") or "")) for d in matched),
                        ],
                        prior_entry=prior,
                        semantic_skeleton_enabled=semantic_skeleton_enabled,
                    )
                    preserved[spec.record_id] = built.model_dump()
                elif prior is not None:
                    merged_prior = dict(prior)
                    merged_prior.setdefault("rule_origin", "template_anchored")
                    preserved[spec.record_id] = merged_prior

        # Keep any LLM-emitted custom hw_constraint_rule entries not in HARDWARE_RULE_SPECS
        for eid, rule in hw_rules.items():
            if eid not in known_spec_ids and eid not in preserved:
                cleaned = dict(rule)
                if not cleaned.get("rule_origin") or cleaned.get("rule_origin") == "none":
                    cleaned["rule_origin"] = "llm_emergent"
                preserved[eid] = cleaned

    return apply_lifecycle_transitions(preserved, enabled=lifecycle_enabled)



__all__ = [
    "ATTRIBUTION_MODES",
    "AscendHandbookDistiller",
    "CANONICAL_HW_RULE_SLOTS",
    "CURATION_MODES",
    "CardAttributionVerdict",
    "DEFAULT_CURATOR_MODEL",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_REFLECTOR_MODEL",
    "DEFAULT_REQUEST_TIMEOUT",
    "FAST_RECIPE_MIN_SPEEDUP",
    "HARDWARE_RULE_SPECS",
    "HARDWARE_RULE_SPECS_BY_HW",
    "HW_RULE_MODES",
    "HandbookEntry",
    "HardwareRuleSlot",
    "HardwareRuleSpec",
    "LIFECYCLE_STATES",
    "MAX_EMERGENT_HW_RULES",
    "MAX_PITFALLS_PER_OP",
    "MAX_RECENT_ATTRIBUTIONS",
    "MAX_TOTAL_PITFALLS",
    "POSITIVE_STATUSES",
    "PROVENANCE_FIELDS",
    "RANKING_MODES",
    "SCHEMA_VERSION",
    "SLOW_BASELINE_MIN_SPEEDUP",
    "VALID_REASONING_EFFORTS",
    "apply_lifecycle_transitions",
    "build_hw_rule_entry",
    "build_model_settings",
    "build_objective_receipt",
    "build_source_manifest_index",
    "classify_outcome_subkind",
    "compute_handbook_stats",
    "compute_unified_cpp_diff",
    "deterministic_card_attributions",
    "donor_matches_hw_rule",
    "extract_kernel_code_snippet",
    "extract_semantic_code_skeleton",
    "failure_signature_hash",
    "hardware_rule_specs_for",
    "hw_rule_donor_priority",
    "is_reasoning_model",
    "lean_provenance",
    "maintain_handbook_invariants",
    "make_entry_id",
    "merge_entry_into_store",
    "negative_pitfall_rank_key",
    "normalize_keywords",
    "normalize_operator_name",
    "positive_recipe_rank_key",
    "render_handbook_markdown",
    "resolve_openai_env",
    "resolve_score_eligible",
    "validate_semantic_code_skeleton",
    "verify_card_attributions",
]
