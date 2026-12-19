"""Prompt rendering for one planner session."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, List, Mapping, Optional

from cannbench_adapter.evaluator import PERF_EXTREMELY_SLOW
from control_plane.contracts.planning import PlanningRequest
from control_plane.contracts.profile_metrics import (
    extract_profile_kernels,
    profile_is_available,
    profile_status,
)

DIGEST_MAX_BYTES = 3072

def _item_text(value: Any) -> str:
    return str(value).strip() if isinstance(value, str) else ""


def _observed_case_note(rows: Any) -> str:
    """Bounded rendering of the official observed rows that triggered early stop."""
    notes = []
    for row in list(rows or ())[:6]:
        if not isinstance(row, Mapping):
            continue
        case = row.get("case_number", row.get("case_id", "?"))
        elapsed = row.get("elapsed_us")
        notes.append(
            f"case {case}: "
            + (f"{elapsed} us" if elapsed is not None else "no valid timing")
        )
    return "; ".join(notes)


def _deviations_note(deviations: Any) -> str:
    """Compact inherited-deviation rendering; deviations are never discarded."""
    reasons: List[str] = []
    for item in list(deviations or ())[:4]:
        if not isinstance(item, Mapping):
            continue
        reason = ""
        for key in ("reason", "deviation", "explanation", "note"):
            reason = _item_text(item.get(key))
            if reason:
                break
        if not reason:
            continue
        step_id = _item_text(item.get("step_id"))
        reasons.append(f"{step_id}: {reason}" if step_id else reason)
    return "; ".join(reasons)


def _memory_note(request: PlanningRequest) -> str:
    return (
        "\n\nCurrent-run search lessons "
        "(verify applicability against formal evidence):\n"
        + request.memory_excerpt
        if request.memory_excerpt.strip()
        else ""
    )


def _read_json_mapping(path: Path) -> Optional[Mapping[str, Any]]:
    try:
        if not path.is_file():
            return None
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, Mapping) else None
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _finite_positive(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num > 0.0 else None


def _num_str(value: Any, *, digits: int = 4) -> str:
    if isinstance(value, bool) or value is None:
        return "n/a"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(num):
        return "n/a"
    rounded = round(num, digits)
    if rounded.is_integer() and (isinstance(value, int) or digits == 0):
        return str(int(rounded))
    return str(rounded)


def _bound_utf8(text: str, max_bytes: int = DIGEST_MAX_BYTES) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "\n... [truncated]"
    budget = max(0, max_bytes - len(suffix.encode("utf-8")))
    cut = encoded[:budget].decode("utf-8", errors="ignore").rstrip()
    return (cut + suffix) if cut else suffix[:max_bytes]


def _formal_digest_lines(
    request: PlanningRequest, workspace: Path
) -> List[str]:
    report = _read_json_mapping(workspace / "reports" / "formal_result.json")
    if report is None:
        report = request.formal_report if isinstance(request.formal_report, Mapping) else {}
    cases_raw = [c for c in (report.get("cases") or ()) if isinstance(c, Mapping)]
    report_status = str(report.get("report_status") or "").strip().lower()
    if not report_status:
        report_status = "available" if (cases_raw or report.get("speedup") is not None) else "unavailable"
    perf_status = str(report.get("performance_status") or "").strip().lower()
    if not perf_status:
        has_perf = report.get("speedup") is not None or any(
            c.get("elapsed_us") is not None or c.get("speedup") is not None
            for c in cases_raw
        )
        perf_status = "available" if (report_status == "available" and has_perf) else "unavailable"
    speedup_text = _num_str(report.get("speedup"))
    header = (
        f"Formal: report_status={report_status}, "
        f"performance_status={perf_status}, overall_speedup={speedup_text}"
    )
    run_id = str(report.get("evaluation_run_id") or "").strip()
    if run_id:
        header += f", run_id={run_id}"
    lines = [header]
    if report_status != "available":
        err = str(report.get("report_error") or "formal report unavailable").strip()[:160]
        lines.append(f"  Formal report unavailable ({err}); do not invent timings.")
        return lines
    if not cases_raw:
        lines.append("  Cases: none recorded.")
        return lines

    def _sort_key(case: Mapping[str, Any]) -> tuple[int, float, int]:
        try:
            elapsed = float(case.get("elapsed_us"))  # type: ignore[arg-type]
            valid = math.isfinite(elapsed)
        except (TypeError, ValueError):
            elapsed, valid = 0.0, False
        num = case.get("case_number")
        try:
            case_no = int(num) if num is not None else 0
        except (TypeError, ValueError):
            case_no = 0
        return (0 if valid else 1, -elapsed if valid else 0.0, case_no)

    slowest = sorted(cases_raw, key=_sort_key)[:5]
    lines.append("  Slowest cases (up to 5):")
    for case in slowest:
        cid = case.get("case_number", case.get("case_id", "?"))
        elapsed_raw = case.get("elapsed_us")
        base_raw = case.get("baseline_perf_us")
        elapsed = _num_str(elapsed_raw)
        base = _num_str(base_raw)
        sp = _num_str(case.get("speedup"))
        extras: List[str] = []
        elapsed_val = _finite_positive(elapsed_raw)
        base_val = _finite_positive(base_raw)
        if elapsed_val is not None and base_val is not None and elapsed_val > base_val:
            extras.append(f"{elapsed_val / base_val:.1f}x_slower")
        shape = case.get("shape") if case.get("shape") is not None else case.get("input_shape")
        if shape is not None:
            extras.append(f"shape={shape}")
        if case.get("dtype"):
            extras.append(f"dtype={case.get('dtype')}")
        suffix = (", " + ", ".join(extras)) if extras else ""
        lines.append(
            f"  - case {cid}: elapsed={elapsed} us, baseline={base} us, speedup={sp}{suffix}"
        )
    return lines


_CUBE_NAME_TOKENS = ("cube", "matmul", "gemm", "mmad")


def _kernel_bottleneck_flags(item: Mapping[str, Any]) -> List[str]:
    flags: List[str] = []
    scalar = item.get("aiv_scalar_ratio")
    if scalar is not None and scalar >= 45.0:
        flags.append("HIGH_SCALAR_STALL")
    launches = item.get("launch_count")
    if launches is not None and launches >= 3:
        flags.append("MULTI_LAUNCH")
    bdims = item.get("block_dims") or []
    p50 = item.get("p50_us")
    if bdims and max(bdims) < 40 and p50 is not None and p50 >= 100.0:
        flags.append("LOW_BLOCK_DIM")
    cores = {str(core).strip().upper() for core in (item.get("accelerator_cores") or ()) if core}
    mix_dims = item.get("mix_block_dims") or []
    name_lower = str(item.get("name") or "").lower()
    is_cube = any(token in name_lower for token in _CUBE_NAME_TOKENS)
    if not is_cube and ("MIX_AIC" in cores or (mix_dims and max(mix_dims) > 0)):
        flags.append("MIX_AIC_DISPATCH")
    return flags


def _profile_digest_lines(
    request: PlanningRequest, workspace: Path
) -> List[str]:
    profile = _read_json_mapping(workspace / "profile.json")
    if profile is None:
        if isinstance(request.profile, Mapping) and request.profile:
            profile = request.profile
        else:
            profile = {
                "status": request.profile_status or "unavailable",
                "error": request.profile_error or "",
            }
    status = profile_status(profile, request.profile_status) or "unavailable"
    if not profile_is_available(profile, request.profile_status):
        err = str(profile.get("error") or request.profile_error or "").strip()[:140]
        detail = f"; {err}" if err else ""
        return [
            f"Profile: unavailable (status={status}{detail}). "
            "Bottleneck statements must be marked inference=true with zero fabricated counters."
        ]
    kernels = extract_profile_kernels(profile)
    if not kernels:
        return [f"Profile: status={status} (no per-kernel rows recorded)."]
    ordered = sorted(
        kernels,
        key=lambda k: k["p50_us"] if k["p50_us"] is not None else -1.0,
        reverse=True,
    )[:6]
    lines = [f"Profile: status={status}, kernels (up to 6):"]
    for item in ordered:
        name = item["name"][:96]
        bdims = item["block_dims"] if item["block_dims"] else "n/a"
        launches = _num_str(item["launch_count"], digits=0)
        p50 = _num_str(item["p50_us"])
        vec = f"{_num_str(item['aiv_vec_ratio'])}%" if item["aiv_vec_ratio"] is not None else "n/a"
        scalar = f"{_num_str(item['aiv_scalar_ratio'])}%" if item["aiv_scalar_ratio"] is not None else "n/a"
        mte2 = f"{_num_str(item['aiv_mte2_ratio'])}%" if item["aiv_mte2_ratio"] is not None else "n/a"
        aic_parts = [
            f"{key}={_num_str(item[key])}%"
            for key in ("aic_mac_ratio", "aic_mte1_ratio", "aic_mte2_ratio", "aic_fixpipe_ratio")
            if item.get(key) is not None
        ]
        aic_suffix = (", " + ", ".join(aic_parts)) if aic_parts else ""
        flags = _kernel_bottleneck_flags(item)
        flag_suffix = f", flags=[{','.join(flags)}]" if flags else ""
        lines.append(
            f"  - case {item['case_number']} {name}: block_dims={bdims}, "
            f"launch_count={launches}, p50={p50} us, "
            f"aiv_vec_ratio={vec}, aiv_scalar_ratio={scalar}, aiv_mte2_ratio={mte2}"
            f"{aic_suffix}{flag_suffix}"
        )
    return lines


def _history_entry(item: Mapping[str, Any]) -> str:
    node_id = str(item.get("node_id") or "?")
    family = str(item.get("family_id") or item.get("architecture_family") or "?")
    status = str(item.get("status") or "?")
    speedup = _num_str(item.get("speedup"))
    plan_id = str(item.get("plan_id") or "?")
    return f"{node_id}(family={family},status={status},speedup={speedup},plan_id={plan_id})"


def _history_digest_lines(
    request: PlanningRequest, workspace: Path
) -> List[str]:
    history = _read_json_mapping(workspace / "history.json")
    if history is None:
        history = {
            "recent_candidates": request.recent_candidates,
            "other_branch_best": request.other_best_candidates,
        }
    recent = [
        _history_entry(item)
        for item in (history.get("recent_candidates") or ())[:5]
        if isinstance(item, Mapping)
    ]
    other_raw = history.get("other_branch_best")
    if other_raw is None:
        other_raw = history.get("other_best_candidates")
    other = [
        _history_entry(item)
        for item in (other_raw or ())[:3]
        if isinstance(item, Mapping)
    ]
    return [
        "History recent: " + ("; ".join(recent) if recent else "none"),
        "History other_branch_best: " + ("; ".join(other) if other else "none"),
    ]


def build_inline_evidence_digest(
    request: PlanningRequest, workspace: Path
) -> str:
    """Build a bounded (<= 3072 bytes) digest of formal, profile, and history files."""
    ws = Path(workspace)
    lines: List[str] = []
    lines.extend(_formal_digest_lines(request, ws))
    lines.extend(_profile_digest_lines(request, ws))
    lines.extend(_history_digest_lines(request, ws))
    return _bound_utf8("\n".join(lines), DIGEST_MAX_BYTES)


def build_initial_prompt(request: PlanningRequest, workspace: Path) -> str:
    del workspace
    return (
        "You are an Ascend CANN kernel architect. Propose up to "
        f"{request.max_families} COMPETING parallel architectures for the operator "
        f"`{request.task_name}`. Read the task contract under ../task/ first "
        "(proto.yaml, cases.yaml, golden.py, desc.md): the case shapes, dtypes, "
        "data volume, reduction/scan/matrix structure and data dependencies decide "
        "which hardware strategy is plausible. When shared experience retrieval "
        "is available, use your own capability query after reading these materials "
        "and before proposing architectures."
        f"{_memory_note(request)}\n\n"
        "The performance objective is formal correctness on the complete case set "
        "and a geometric-mean speedup greater than 1.0 against the locked task "
        "baseline. Use the supplied baseline metadata; there are no measured "
        "candidate timings yet. Any staged latency target is your planning "
        "hypothesis, not an evaluator acceptance threshold.\n\n"
        "For each architecture cover the concrete Ascend C execution plan:\n"
        "1. Bottleneck hypothesis: memory / compute / mixed / parallelism-latency / "
        "sync / unknown. Give the evidence you used (compute volume, data movement, "
        "arithmetic intensity, dependencies, target hardware). There are no measured "
        "profiles yet, so mark this as an inference.\n"
        "2. Compute unit: vector / cube / mix.\n"
        "3. Work partition across AI cores and physical output ownership.\n"
        "4. On-chip dataflow (GM -> L1/L0/UB) and double buffering.\n"
        "5. Synchronization model and resource needs (UB/L1/L0 footprint, scratch).\n"
        "6. Applicable shapes/cases and the validation focus.\n"
        "7. Short hardware risk: the concrete condition in which this plan would "
        "serialize or fail.\n"
        "8. A checkable implementation outline, not prose: 1-4 required steps with "
        "the operation each performs and the cases it applies to; an explicit "
        "complexity bound (input_reads, scalar_ops_bound, work_growth, "
        "repeated_scan); the only allowed fallback and its case scope; and "
        "falsifiable conditions that would force a replan. Do not rank the "
        "architectures.\n\n"
        "The architectures must be substantively different, not tiling variants of "
        "one design. Respond with a single JSON object and nothing else:\n"
        '{"families": [{"family_id": "unique-slug", "title": "...", '
        '"bottleneck": {"kind": "memory|compute|mixed|parallelism|sync|unknown", '
        '"basis": "...", "inference": true}, "compute_unit": "vector|cube|mix", '
        '"work_partition": "...", "dataflow": "...", "output_ownership": "...", '
        '"sync_model": "...", "resource_limits": "...", "applicable_shapes": "...", '
        '"target_cases": [1], "change": "...", '
        '"source_locations": ["csrc/ops/<op>/op_kernel/<kernel>.cpp (new module)"], '
        '"validation_focus": "...", "hardware_risk": "...", '
        '"required_steps": [{"id": "step-1", '
        '"kind": "data_movement|compute|reduction|output", "description": "...", '
        '"applies_to_cases": [1]}], '
        '"complexity": {"input_reads": "...", "scalar_ops_bound": "...", '
        '"work_growth": "...", "repeated_scan": false}, '
        '"fallback": {"allowed": true, "scope_cases": [1], "condition": "..."}, '
        '"falsifiers": [{"condition": "...", '
        '"action": "replan with a different algorithm family"}]}]}\n\n'
        "Your FINAL message must be exactly that one JSON object."
    )


def build_optimization_prompt(request: PlanningRequest, workspace: Path) -> str:
    digest = build_inline_evidence_digest(request, workspace)
    parent = (
        f"Parent candidate: node {request.parent_node_id or 'unknown'}, source "
        f"sha256 {request.parent_source_sha256[:16]}, formally CORRECT"
        + (
            f", measured speedup {request.parent_speedup:.3f}."
            if request.parent_speedup is not None
            else "."
        )
    )
    deviations_note = _deviations_note(request.parent_deviations)
    inherited = ""
    if deviations_note:
        inherited = "\n\nInherited plan state:\n"
        inherited += (
            "- Inherited deviations (carry them forward; never delete an inherited "
            f"deviation): {deviations_note}\n"
        )
        inherited += (
            "Required steps that are not implemented must be implemented now or "
            "explicitly replaced in the new plan."
        )
    replan = ""
    # Only a measured extremely-slow timing justifies asking for an algorithm
    # replacement.  A correct parent whose performance pass produced no valid
    # measurement is a measurement/cost problem: the planner must not infer
    # asymptotic slowness from missing data.
    parent_performance_status = str(request.parent_performance_status or "")
    partial_parent = request.parent_status == "CORRECT_PERF_PARTIAL"
    measured_slow = parent_performance_status == PERF_EXTREMELY_SLOW
    if partial_parent and measured_slow:
        observed = _observed_case_note(request.parent_observed_cases)
        replan = (
            "\n\nREPLAN REQUEST: the parent's official correctness passed, and a "
            "valid per-case timing measured it over the slow threshold"
            + (f": {observed}" if observed else "")
            + ". This is not a tile-tuning problem: the measured latency says the "
            "current algorithm family is too slow for the target shapes. Prefer a "
            "substantively different algorithm family (or a different asymptotic "
            "work partition) over another variant of the parent's design, state its "
            "complexity bound explicitly, and make the new required_steps say how "
            "they differ from the parent plan's steps."
        )
    elif partial_parent:
        observed = _observed_case_note(request.parent_observed_cases)
        replan = (
            "\n\nMEASUREMENT-INCOMPLETE NOTE: the parent's official correctness "
            "passed, but its formal performance was not measured "
            f"(performance_status={parent_performance_status or 'unknown'}"
            + (f"; observed: {observed}" if observed else "")
            + "). This is NOT evidence that the algorithm family is too slow: the "
            "run hit a sampling timeout, budget exhaustion, or incomplete case "
            "coverage. Do not claim an asymptotic bottleneck from missing data. "
            "Mark the bottleneck basis as inference, keep the correctness-verified "
            "structure, and propose one concrete improvement whose effect the "
            "formal measurement can substantiate; the controller may re-measure "
            "the same source before asking for an algorithm change."
        )
    elif request.plan_kind == "replan":
        replan = (
            "\n\nREPLAN REQUEST: the parent is formally correct but the previous "
            "plan was not fully implemented (see the inherited plan state above). "
            "You may reuse the family, but the new required_steps must implement the "
            "omitted/unfinished steps or explicitly replace them; do not merely retune "
            "around them."
        )
    return (
        "You are an Ascend CANN performance planner. The parent candidate under "
        "./submission is verified CORRECT by the official evaluator; the controller "
        "owns correctness and scoring.\n\n"
        f"{parent}"
        f"{inherited}"
        f"{replan}"
        f"{_memory_note(request)}\n\n"
        "Inline evidence digest (from `../reports/formal_result.json`, `../profile.json`, "
        "`../history.json`; use directly without running serial cat/jq commands on these "
        "files unless deeper detail such as extra cases or raw counters is needed):\n"
        f"{digest}\n\n"
        "Reading and evidence rules:\n"
        "1. Rely on the inline digest above for `report_status`, `performance_status`, "
        "slowest cases, profile metrics, and candidate history. Inspect "
        "`../reports/formal_result.json`, `../profile.json`, or `../history.json` only "
        "when you need remaining cases or raw counters not shown above.\n"
        "2. Read `./submission/` source, `../feedback.txt`, and only the needed files "
        "under `../task/` (e.g. `cases.yaml`, `proto.yaml`).\n"
        "3. Evidence discipline: if `report_status` is not `available`, do NOT invent "
        "timings or speedups; check `performance_status` before measured claims. If "
        "profile is unavailable, plan from formal timings and source only, mark "
        "bottlenecks `inference=true`, and use zero fabricated counters. Pipe activities "
        "overlap (not additive); case maxima are not operator averages; a reported zero "
        "does not prove no Cube instruction ran. Do not repeat a contradicted mechanism "
        "from history without stating new conditions or evidence.\n"
        "4. If the inline digest flags `HIGH_SCALAR_STALL`, `MULTI_LAUNCH`, "
        "`LOW_BLOCK_DIM`, or `MIX_AIC_DISPATCH`, consult `../task/knowledge/vector-perf.md` "
        "and fix that structural bottleneck instead of retuning tile sizes.\n\n"
        "When shared experience retrieval is available, query the implementation "
        "capability needed for the observed bottleneck before finalizing your plans. "
        "Identify the dominant cost for the target cases, then propose up to "
        f"{request.available_plans} independent change plan(s) for this batch. Each "
        "plan is assigned to a separate child candidate, so a plan must stand alone; "
        "do not put alternative options inside one plan, and do not rank the plans.\n\n"
        "The final performance objective is formal correctness on the complete "
        "case set and a geometric-mean speedup greater than 1.0 against the locked "
        "task baseline. In `validation_focus`, state the measured parent latency, "
        "baseline latency and their ratio for the target cases when available. "
        "If you propose a staged latency target, also state its remaining gap to "
        "baseline. Mark missing timings unknown. Improving over the parent or "
        "meeting a staged target is progress, not final performance success; "
        "per-case baselines are diagnostic references, not an added requirement "
        "that every case must individually beat baseline. Use counters to test "
        "your explanation, not a nonzero Cube counter as a performance goal.\n\n"
        "Every plan must include:\n"
        "- target cases (public case ids; preserve the complete intended scope, "
        "up to 64 distinct ids; larger scopes are rejected, never truncated);\n"
        "- bottleneck kind (memory|compute|mixed|parallelism|sync|unknown) and its "
        "basis (measured report metric, formal timing, or inference);\n"
        "- one concrete transformation: algorithm, work partition, dataflow or "
        "multi-phase structure -- not just tiling parameters;\n"
        "- source locations relative to `submission/` (existing symbol/file or the "
        "module to create);\n"
        "- work partition and resource limits (UB/L1/L0/scratch, block count logic);\n"
        "- validation focus: which cases and checks decide whether the change worked;\n"
        "- a short hardware risk note;\n"
        "- required_steps: 1-4 implementation steps, each with the operation it "
        "performs and the cases it applies to;\n"
        "- complexity: input_reads, scalar_ops_bound, work_growth and repeated_scan "
        "(your declared bound, not a measurement);\n"
        "- fallback: whether a fallback is allowed, its case scope and the condition "
        "under which it may be used; any departure still has to be a recorded deviation;\n"
        "- falsifiers: the condition under which the plan should be rejected or "
        "replanned and the action to take.\n\n"
        "A plan may be delivered in explicit implementation steps; keep each step "
        "executable and verifiable, and never replace a required step with an "
        "unplanned scalar version. Respond with a single JSON object and nothing else:\n"
        '{"plans": [{"family_id": "' + (request.family_id or "family") + '", '
        '"title": "...", "bottleneck": {"kind": "...", "basis": "...", '
        '"inference": false}, "target_cases": [1], "change": "...", '
        '"source_locations": ["csrc/ops/<op>/op_kernel/kernel.cpp"], '
        '"work_partition": "...", "resource_limits": "...", '
        '"validation_focus": "...", "hardware_risk": "...", '
        '"required_steps": [{"id": "step-1", '
        '"kind": "data_movement|compute|reduction|output", "description": "...", '
        '"applies_to_cases": [1]}], '
        '"complexity": {"input_reads": "...", "scalar_ops_bound": "...", '
        '"work_growth": "...", "repeated_scan": false}, '
        '"fallback": {"allowed": false, "scope_cases": [], "condition": "..."}, '
        '"falsifiers": [{"condition": "...", "action": "replan"}]}]}\n\n'
        "Your FINAL message must be exactly that one JSON object."
    )

__all__ = [
    "DIGEST_MAX_BYTES",
    "build_initial_prompt",
    "build_inline_evidence_digest",
    "build_optimization_prompt",
]
