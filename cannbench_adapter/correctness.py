"""Structured correctness evidence extracted from official CANN Bench reports.

The official evaluator remains the source of truth. This module only
normalizes evidence already present in its JSON reports so repair agents
receive actionable diagnostics without receiving raw tensors or an unbounded
report dump.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


_MAX_SCALAR_ITEMS = 48
_MAX_LIST_ITEMS = 16


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    return None


def _summarize_scalars(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 3,
    budget: list[int] | None = None,
) -> Any:
    """Keep metadata and scalar diagnostics while dropping tensor payloads."""
    if budget is None:
        budget = [_MAX_SCALAR_ITEMS]
    scalar = _json_scalar(value)
    if scalar is not None:
        budget[0] -= 1
        return _diagnostic_text(scalar) if isinstance(scalar, str) and "exact match" in scalar else scalar
    if budget[0] <= 0 or depth >= max_depth:
        return "<omitted>"
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if budget[0] <= 0:
                break
            key_text = str(key)
            if key_text.lower() in {"accuracy", "stdout", "stderr", "stdout_tail", "stderr_tail"}:
                continue
            # Large tensor-like fields are never useful to a repair prompt.
            if key_text.lower() in {"values", "tensor", "data", "actual", "expected"}:
                if isinstance(item, (list, tuple, Mapping)):
                    continue
            result[key_text] = _summarize_scalars(
                item, depth=depth + 1, max_depth=max_depth, budget=budget
            )
        return result
    if isinstance(value, (list, tuple)):
        if not value:
            return []
        if all(_json_scalar(item) is not None for item in value):
            values = [_json_scalar(item) for item in value[:_MAX_LIST_ITEMS]]
            if len(value) > _MAX_LIST_ITEMS:
                values.append(f"<{len(value) - _MAX_LIST_ITEMS} more>")
            budget[0] -= min(len(values), _MAX_LIST_ITEMS)
            return values
        return "<omitted>"
    return "<omitted>"


def verdict_report(reports):
    """Use final; without it, retain an explicit failure from either stage."""
    if reports.get("final"):
        return reports["final"]
    for stage in ("correctness", "performance"):
        if not reports.get(stage):
            continue
        try:
            payload = _load_payload(reports[stage])
        except (OSError, ValueError):
            continue
        if any(case_state(case) == "failed" for op in payload.get("operators", [])
               for case in op.get("cases", [])):
            return reports[stage]
    return next((reports[stage] for stage in
                 ("correctness", "performance", "compile_failed")
                 if reports.get(stage)), None)


def case_state(case):
    status = str(case.get("status") or "").lower()
    if status == "cascade" or case.get("failure_type") == "cascade_device":
        return "cascade"
    if status == "skipped" or case.get("failure_type") == "skipped":
        return "skipped"
    if status in {"not_run", "pending", "not-run"}:
        return "not-run"
    if status in {"failed", "error", "runtime_error", "incorrect"}:
        return "failed"
    if status in {"success", "passed", "pass"}:
        return "passed"
    passed = case.get("passed", case.get("success"))
    if isinstance(passed, bool):
        return "passed" if passed else "failed"
    return "failed" if case.get("failure_type") or case.get("error_type") else "unknown"


def case_counts(cases):
    counts = {f"{name}_cases": 0 for name in
              ("passed", "failed", "cascade", "skipped", "not_run", "unknown")}
    for case in cases:
        counts[f"{case_state(case).replace('-', '_')}_cases"] += 1
    return {"total_cases": len(cases), **counts}

CHECK_STATES = {"passed", "failed", "skipped", "not-run", "unknown"}


def _diagnostic_text(value: Any) -> str:
    # Raw checker prose labels skipped outputs as exact. Raw reports stay on disk.
    text = _clean_text(value)
    pieces, start = [], 0
    # Search only for the marker. Scanning every possible prefix with a lazy
    # regex is quadratic on long error messages that contain no marker.
    for marker in re.finditer(r"✅\s*\(exact match\)", text):
        boundary = max(text.rfind(separator, start, marker.start()) for separator in "|;\n") + 1
        pieces.extend((text[start:boundary], " elementwise result: see output checks"))
        start = marker.end()
    pieces.append(text[start:])
    return "".join(pieces).replace("exact match", "raw elementwise label (see checks)")


def _output_evidence(output, accuracy, case):
    selected = {key: _summarize_scalars(output[key]) for key in ("name", "dtype") if key in output}
    recorded = output.get("checks") or {}
    elementwise = recorded.get("elementwise") or {}
    skipped = (elementwise.get("status") == "skipped" or
               "跳过对比" in str(output.get("error_msg", "")) or output.get("compare") is False)
    not_run = str(case.get("status", "")) in {"cascade", "skipped", "not_run", "pending"}
    state = ("skipped" if skipped else "not-run" if not_run else
             "passed" if output.get("passed") is True else
             "failed" if output.get("passed") is False else "unknown")
    checks = {"elementwise": {"status": state}, "gather": {"status": "unknown"},
              "range": {"status": "unknown"}}
    for check in ("elementwise", "gather", "range", "structure", "prefix", "reference"):
        explicit = recorded.get(check)
        if isinstance(explicit, Mapping) and explicit.get("status") in CHECK_STATES:
            checks[check] = {"status": explicit["status"]}
            if explicit["status"] not in {"skipped", "not-run"}:
                for key, value in explicit.items():
                    if key not in {"status", "passed"}:
                        checks[check][key] = _diagnostic_text(value) if isinstance(value, str) else _summarize_scalars(value)
        elif not_run and check in checks:
            checks[check] = {"status": "not-run"}
    message = str(accuracy.get("error_msg") or case.get("error_msg") or "")
    name = str(output.get("name") or "")
    if name and f"index_gather[{name}]" in message and "gather" not in recorded and not not_run:
        if "索引越界" in message:
            if "range" not in recorded:
                checks["range"] = {"status": "failed", "diagnostic": _diagnostic_text(message)}
            checks["gather"] = {"status": "not-run"}
        else:
            checks["gather"] = {"status": "failed", "diagnostic": _diagnostic_text(message)}
    # Never infer gather/range passed from the case verdict.
    selected["checks"] = checks
    if checks["elementwise"]["status"] not in {"skipped", "not-run"}:
        for key in ("mismatch_count", "total_count", "max_diff", "max_abs_diff", "mean_abs_diff",
                    "max_relative_diff", "threshold", "nan_count", "inf_count",
                    "first_mismatch_index", "first_mismatch_coord", "mismatch_index", "mismatch_coordinate"):
            if key in output:
                selected[key] = _summarize_scalars(output[key])
    if output.get("error_msg"):
        selected["diagnostic"] = _diagnostic_text(output["error_msg"])
    return selected


def _case_evidence(case: Mapping[str, Any], operator: str = "") -> dict[str, Any]:
    state = case_state(case)
    evidence: dict[str, Any] = {
        "operator": operator or None,
        "case_id": case.get("case_id", case.get("id")),
        "status": case.get("status") or state,
        "passed": True if state == "passed" else False if state == "failed" else None,
        "failure_type": case.get("failure_type") or case.get("error_type"),
    }
    error = case.get("error_msg") or case.get("error") or case.get("message")
    if error:
        evidence["error"] = _diagnostic_text(error)

    accuracy = case.get("accuracy")
    if isinstance(accuracy, Mapping):
        if accuracy.get("error_msg"):
            evidence["accuracy_error"] = _diagnostic_text(accuracy["error_msg"])
        outputs = accuracy.get("output_results")
        if isinstance(outputs, list):
            evidence["outputs"] = [_output_evidence(output, accuracy, case)
                                   for output in outputs if isinstance(output, Mapping)]

    for section in (
        "runtime",
        "runtime_result",
        "performance",
        "perf_result",
        "perf_recheck",
    ):
        value = case.get(section)
        if isinstance(value, Mapping):
            summary = _summarize_scalars(value)
            if summary:
                evidence[section] = summary
            for key in ("runtime_code", "returncode", "status_code"):
                if key in value and key not in evidence:
                    evidence[key] = _summarize_scalars(value[key])

    # Preserve useful case metadata (shape, dtype, dimension, seed, etc.) but
    # never copy full input/output tensors into the agent-facing result.
    for key in (
        "shape",
        "shapes",
        "dtype",
        "dtypes",
        "dim",
        "axis",
        "seed",
        "input_shape",
        "output_shape",
        "runtime_code",
        "returncode",
        "status_code",
    ):
        if key in case:
            evidence[key] = _summarize_scalars(case[key])
    return evidence


def _load_payload(report: Path | str | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(report, Mapping):
        return report
    return json.loads(Path(report).read_text(encoding="utf-8"))


def extract_correctness_evidence(
    report: Path | str | Mapping[str, Any],
    *,
    failed_only: bool = False,
    max_cases: int = 16,
) -> dict[str, Any]:
    """Return bounded, structured evidence from a correctness report."""
    payload = _load_payload(report)
    operators = payload.get("operators") or []
    all_cases: list[dict[str, Any]] = []
    failure_types: dict[str, int] = {}
    observed = case_counts([])
    for operator_payload in operators:
        if not isinstance(operator_payload, Mapping):
            continue
        operator = str(operator_payload.get("operator") or "")
        for case in operator_payload.get("cases") or []:
            if not isinstance(case, Mapping):
                continue
            item = _case_evidence(case, operator)
            state = case_state(case)
            observed["total_cases"] += 1
            observed[f"{state.replace('-', '_')}_cases"] += 1
            if state != "passed":
                failure_type = str(item.get("failure_type") or "unknown")
                failure_types[failure_type] = failure_types.get(failure_type, 0) + 1
            if failed_only and item["passed"]:
                continue
            all_cases.append(item)

    def count(key, fallback):
        value = payload.get(key)
        if value is None:
            value = (payload.get("summary") or {}).get(key)
        return int(fallback if value is None else value)

    total = count("total_cases", observed["total_cases"])
    failed = count("failed_cases", observed["failed_cases"])
    passed = count("passed_cases", observed["passed_cases"])
    cascade = count("cascade_cases", observed["cascade_cases"])
    skipped = count("skipped_cases", observed["skipped_cases"])
    not_run = count("not_run_cases", observed["not_run_cases"])
    unknown = max(observed["unknown_cases"], total - passed - failed - cascade - skipped - not_run)
    omitted = max(0, len(all_cases) - max_cases)
    return {
        "result_stage": payload.get("result_stage") or "correctness",
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "cascade_cases": cascade,
        "skipped_cases": skipped,
        "unknown_cases": unknown,
        "not_run_cases": not_run,
        "failure_type_counts": failure_types,
        "cases": all_cases[:max_cases],
        "omitted_cases": omitted,
        "framework_version": payload.get("framework_version"),
        "tasks_version": payload.get("tasks_version"),
    }


def render_correctness_feedback(
    evidence: Mapping[str, Any], *, cap_chars: int = 12000
) -> str:
    """Render structured evidence as compact repair feedback."""
    total = evidence.get("total_cases", "?")
    passed = evidence.get("passed_cases", "?")
    failed = evidence.get("failed_cases", "?")
    counts = evidence.get("failure_type_counts") or {}
    summary = ", ".join(f"{key}x{value}" for key, value in sorted(counts.items()))
    lines = [f"Correctness evidence: {failed}/{total} failed (passing {passed})."]
    lines.append(f"Cascade: {evidence.get('cascade_cases', 0)}; skipped: {evidence.get('skipped_cases', 0)}; "
                 f"not run: {evidence.get('not_run_cases', 0)}; unknown: {evidence.get('unknown_cases', 0)}.")
    if summary:
        lines.append(f"Failure types: {summary}.")
    for case in evidence.get("cases") or []:
        line = f"- case {case.get('case_id', '?')} [{case.get('failure_type') or 'unknown'}]"
        output_parts = []
        for output in case.get("outputs") or []:
            checks = output.get("checks") or {}
            states = ", ".join(f"{k}={v['status']}" for k, v in checks.items())
            output_parts.append(f"{output.get('name', '?')}: {states}")
            if (checks.get("elementwise") or {}).get("status") == "skipped":
                output_parts.append("elementwise comparison skipped")
            if (checks.get("elementwise") or {}).get("status") in {"skipped", "not-run"}:
                continue
            output_parts.append(
                f"{output.get('name', '?')}: mismatch "
                f"{output.get('mismatch_count')}/{output.get('total_count')}, "
                f"{'max_diff' if 'max_diff' in output else 'max_abs_diff'}={output.get('max_diff', output.get('max_abs_diff'))}, "
                f"threshold={output.get('threshold')}"
            )
        if output_parts:
            line += " " + "; ".join(output_parts)
        for key in ("runtime_code", "returncode", "status_code"):
            if key in case:
                line += f" {key}={case[key]}"
        if case.get("accuracy_error"):
            line += f" | accuracy: {case['accuracy_error']}"
        if case.get("error"):
            line += f" | {case['error']}"
        lines.append(line)
    omitted = int(evidence.get("omitted_cases") or 0)
    if omitted:
        lines.append(f"- ... {omitted} more failed cases omitted")
    kept = []
    for line in lines:
        if sum(len(v) + 1 for v in kept) + len(line) > cap_chars:
            kept.append("Further complete diagnostics are available via read_node_result/raw report references.")
            break
        kept.append(line)
    return "\n".join(kept)


__all__ = [
    "extract_correctness_evidence",
    "render_correctness_feedback",
]
