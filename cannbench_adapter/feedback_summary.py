"""Slim evidence views; detailed current-run records remain queryable.

``workspace_feedback`` is the single default context entry point handed to a
candidate programmer:

* the fixed parent identity (node, archive/source-tree/wheel hashes, official
  evaluation run id, status and speedup when available);
* the complete controller-assigned plan (including its ``plan_id``);
* ``case_matrix``, one row per public case with the observed state and timing;
* ``failures``, the failed-case details a DEBUG repair needs;
* ``history_refs``, compact related-node references for on-demand queries.

Full search-tree and mechanism-ledger artifacts are
written as on-demand files instead of being required reading.  The
``compact_*`` helpers remain for the registered query tools.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .correctness import case_state
from .report_contract import case_number

MAX_FAILURE_ERROR_CHARS = 800
MAX_FAILURES = 8


def compact_cases(cases):
    result = []
    for case in cases:
        row = {"case_id": case.get("case_id"), "state": case_state(case)}
        for key in ("elapsed_us", "baseline_perf_us", "speedup"):
            row[key] = case.get(key)
        row["outputs"] = {out.get("name", "?"): {name: check.get("status", "unknown")
                          for name, check in (out.get("checks") or {}).items()}
                          for out in case.get("outputs") or []}
        if case.get("failure_type"):
            row["failure_type"] = case["failure_type"]
        if row["state"] != "passed":
            for key in ("reason", "error_msg", "accuracy_error", "error"):
                val = case.get(key)
                if val is None:
                    continue
                cleaned = str(val).strip()
                if cleaned and cleaned != "(error detail not captured)":
                    row["reason"] = cleaned[:300]
                    break
        result.append(row)
    return result


ERROR_MARKERS = (
    "error:",
    "fatal error",
    "undefined reference",
    "undefined symbol",
    "no matching function",
    "static assertion",
)


def error_lines(text, cap=2000):
    """Compiler/loader diagnostic lines, deduplicated; ignores wrapper chatter."""
    raw = str(text or "")
    # Wrappers embed the inner build log JSON-escaped on a single line; split it
    # before matching so one trailing ERR99999 cannot hide the real diagnostics.
    if "\\n" in raw:
        raw = raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    selected = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(marker in stripped.lower() for marker in ERROR_MARKERS):
            selected.append(stripped)
    return "\n".join(dict.fromkeys(selected))[:cap]


def diagnostic_excerpt(result, cap=1600):
    """Keep actual compiler/loader errors, avoiding repeated build-wrapper prose."""
    text = ""
    for raw_val in (
        result.get("diagnostic_tail"),
        result.get("exception_chain"),
        result.get("compilation_error"),
        result.get("error"),
    ):
        candidate = str(raw_val or "")
        if candidate.strip() and candidate.strip() != "(error detail not captured)":
            text = candidate
            break
    report = (result.get("reports") or {}).get("compile_failed")
    if (not text.strip() or text.strip() == "(error detail not captured)") and report:
        try:
            payload = json.loads(Path(report).read_text())
            errors = []
            for operator in payload.get("operators") or []:
                error = operator.get("compilation_error")
                if isinstance(error, str) and error.strip() and error.strip() != "(error detail not captured)":
                    errors.append(error)
                for case in operator.get("cases") or []:
                    msg = case.get("error_msg")
                    if msg and str(msg).strip() and str(msg).strip() != "(error detail not captured)":
                        errors.append(str(msg))
            text = "\n".join(dict.fromkeys(errors))
        except (OSError, ValueError):
            pass
    if not text.strip() or text.strip() == "(error detail not captured)":
        case_errors = []
        for case in result.get("cases") or []:
            if not isinstance(case, Mapping):
                continue
            msg = case.get("error_msg") or case.get("reason")
            if msg and str(msg).strip() and str(msg).strip() != "(error detail not captured)":
                case_errors.append(str(msg).strip())
        if case_errors:
            text = "\n".join(dict.fromkeys(case_errors))
    return error_lines(text, cap=cap) or "\n".join(text.splitlines()[-8:])[:cap]


def compact_formal(result):
    """Keep verdicts and provenance without repeating the runtime inventory."""
    reduced = {key: value for key, value in result.items() if key not in {
        "cases", "runtime", "diagnostic_tail", "exception_chain", "stdout", "stderr",
        "stdout_tail", "stderr_tail"}}
    runtime = result.get("runtime")
    if isinstance(runtime, dict):
        reduced["runtime"] = {key: runtime[key] for key in (
            "fingerprint", "isolated_runtime_fingerprint", "host", "host_mode", "image", "device") if key in runtime}
    elif "runtime" in result:
        reduced["runtime"] = runtime
    reduced["full_details"] = "Use detail=full for the runtime inventory and raw diagnostics; no device execution."
    return reduced


def compact_record(row):
    value = row["value"]
    if row["kind"] != "trial":
        reduced = compact_cases([value])[0]
        if value.get("error") or value.get("accuracy_error"):
            reduced["diagnostic_excerpt"] = diagnostic_excerpt({"error": value.get("error") or value.get("accuracy_error")}, cap=600)
            reduced["full_details"] = "Use detail=full for complete diagnostics; check states above are authoritative."
        return {**row, "value": reduced}
    observed = value.get("result") or {}
    reduced = {key: value.get(key) for key in ("trial_id", "tool", "request", "status", "source_tree_sha256", "archive_sha256", "job_ref")}
    reduced["result"] = {key: observed[key] for key in (
        "status", "phase", "error", "trial_id", "source_sha256", "wheel_sha256", "metrics_valid",
        "completed_cases", "slow_lower_bound",
        "completed_case_ids", "not_run_case_ids", "diagnostic_refs", "reports_dir", "report_dir", "log_path", "phase_timings") if key in observed}
    reduced["result"]["diagnostic_excerpt"] = diagnostic_excerpt(observed)
    reduced["full_details"] = "Repeat this registered query with detail=full; no device execution."
    return {**row, "value": reduced}


def _parent_speedup(request, parent_id: str) -> Optional[float]:
    """Controller-owned node speedup for the fixed parent, when recorded."""
    for node in request.extra.get("tree_nodes") or []:
        if not isinstance(node, Mapping) or node.get("node_id") != parent_id:
            continue
        speedup = node.get("speedup")
        if isinstance(speedup, (int, float)) and math.isfinite(float(speedup)):
            return float(speedup)
        return None
    return None


def _layout(public: Mapping[str, Any], row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    shapes = public.get("input_shape") or []
    attrs = row.get("attrs") or {}
    axis = attrs.get("dim", attrs.get("axis"))
    if len(shapes) == 1 and isinstance(axis, int) and shapes[0] and -len(shapes[0]) <= axis < len(shapes[0]):
        shape = shapes[0]
        axis %= len(shape)
        try:
            outer = math.prod(shape[:axis])
            inner = math.prod(shape[axis + 1:])
        except TypeError:
            return None
        return {"outer": outer, "axis_length": shape[axis], "inner": inner, "axis": axis}
    return None


def _raw_error(case: Mapping[str, Any]) -> str:
    """Best concise failure message for one case (never tensor payloads)."""
    for key in ("error_msg", "accuracy_error", "error"):
        text = case.get(key)
        if isinstance(text, str) and text.strip():
            return text.strip()[:MAX_FAILURE_ERROR_CHARS]
    messages = []
    for output in case.get("outputs") or []:
        if not isinstance(output, Mapping):
            continue
        text = output.get("error_msg")
        if isinstance(text, str) and text.strip():
            messages.append(f"{output.get('name', '?')}: {text.strip()}")
    return "; ".join(messages)[:MAX_FAILURE_ERROR_CHARS]


def _failure(case: Mapping[str, Any], number: int, state: str) -> Dict[str, Any]:
    checks = {}
    for output in case.get("outputs") or []:
        if not isinstance(output, Mapping):
            continue
        recorded = output.get("checks") or {}
        checks[str(output.get("name") or "?")] = {
            str(name): str((check or {}).get("status") or "unknown")
            for name, check in recorded.items()
            if isinstance(check, Mapping)
        }
    entry: Dict[str, Any] = {"case_id": number, "state": state}
    if case.get("failure_type"):
        entry["failure_type"] = case["failure_type"]
    error = _raw_error(case)
    if error:
        entry["error"] = error
    if checks:
        entry["checks"] = checks
    for key in ("dim", "axis", "dtype", "dtypes"):
        if key in case:
            entry[key] = case[key]
    return entry


def workspace_feedback(request, objects, public_cases):
    """Build the slim default context for one candidate workspace."""
    parent_id = request.parent_node_id
    parent = objects.get(parent_id) or {}
    formal = parent.get("result") or {}
    raw_cases: Dict[Any, Mapping[str, Any]] = {}
    for case in formal.get("cases") or []:
        if not isinstance(case, Mapping):
            continue
        number = case_number(case.get("case_id"))
        raw_cases.setdefault(number, case)
    observed = {case_number(case["case_id"]): case
                for case in compact_cases(formal.get("cases") or [])}
    matrix: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for public in public_cases:
        number = public["case_id"]
        base = observed.get(number)
        if base is None:
            state = "not-run" if not request.parent_source_ref else "unknown"
            row: Dict[str, Any] = {"case_id": number, "state": state}
        else:
            row = dict(base)
            # Full per-output check maps belong to the failures view; the case
            # matrix keeps only the observed state and timings.
            row.pop("outputs", None)
        row.update({
            "case_id": number,
            "input_shapes": public.get("input_shape"),
            "dtypes": public.get("dtype"),
            "attrs": public.get("attrs") or {},
        })
        layout = _layout(public, row)
        if layout is not None:
            row["layout"] = layout
        matrix.append(row)
        if row.get("state") != "passed" and isinstance(raw_cases.get(number), Mapping):
            failures.append(_failure(raw_cases[number], number, str(row.get("state"))))

    plan = request.extra.get("plan")
    history_refs = request.extra.get("history_refs") or []
    family_id = (
        str(request.extra.get("plan_family") or "")
        or (str(plan.get("family_id") or "") if isinstance(plan, Mapping) else "")
    )
    return {
        "schema_version": 2,
        "scope": "current_run_only",
        "generation_mode": request.generation_mode,
        "parent": {
            "node_id": parent_id,
            "status": request.parent_status,
            "archive_sha256": request.parent_source_ref or None,
            "source_tree_sha256": parent.get("source_tree_sha256", "unknown"),
            "wheel_sha256": formal.get("wheel_sha256", "unknown"),
            "evaluation_run_id": formal.get("evaluation_run_id"),
            "speedup": _parent_speedup(request, parent_id),
        },
        "plan": dict(plan) if isinstance(plan, Mapping) else None,
        "plan_id": str(request.extra.get("plan_id") or ""),
        "family_id": family_id,
        "case_matrix": matrix,
        "failures": failures[:MAX_FAILURES],
        "failures_omitted": max(0, len(failures) - MAX_FAILURES),
        "history_refs": [dict(item) for item in history_refs if isinstance(item, Mapping)][:8],
    }
