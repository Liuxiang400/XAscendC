"""Small model-facing views of feedback; raw evidence stays on trusted disk.

This is a transport projection only. Runners, trial records and caches retain
their complete results, including the runtime identity used for comparability.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

from .feedback_summary import error_lines
from .fsutil import atomic_write_json


PROJECTED_TOOLS = {"compile_check", "probe_perf", "smoke_evaluate", "smoke_result", "cancel_smoke"}
_SMOKE_TOOLS = {"smoke_evaluate", "smoke_result", "cancel_smoke"}
_LOG_FIELDS = ("diagnostic_tail", "stdout_tail", "stderr_tail", "exception_chain")
_INTERNAL_FIELDS = {
    "service_pid", "service_birth", "pid", "birth", "pgid", "worker_pid", "worker_birth",
    "worker_pgid", "owner_pid", "owner_birth",
    "result_path", "reports_dir", "report_dir", "report_root", "diagnostic_refs",
    "log_path", "command", "command_line",
    "wheel", "package_path", "extension_path", "stdout", "stderr",
}
_COMPILE_FIELDS = {
    "_mcp_is_error", "schema_version", "compile_check_version", "operator", "tool",
    "status", "phase", "returncode", "elapsed_seconds", "cached", "error",
    "source_sha256", "source_tree_sha256", "source_matches_current", "wheel_sha256",
    "task_sha256", "trial_id", "runtime", "static_validation", "python_entry",
    "torch_registration", "job_id", "next_action", "retryable", "advisory_only",
}
_RUNNING_FIELDS = {
    "_mcp_is_error", "tool", "status", "job_id", "phase", "source_sha256",
    "source_tree_sha256", "source_matches_current", "wheel_sha256", "task_sha256",
    "case_ids", "completed_case_ids", "not_run_case_ids", "cases", "phase_timings",
    "elapsed_seconds", "timeout_seconds", "recommended_timeout_seconds", "next_action",
    "error", "result_read_error", "retryable", "trial_id", "cancel_requested",
    "cleanup_complete", "wait_expired",
}
_SMOKE_FIELDS = _RUNNING_FIELDS | {
    "schema_version", "smoke_classification_version", "cached", "operator", "runtime",
    "total_cases", "passed_cases", "failed_cases", "skipped_cases", "unknown_cases",
    "cascade_cases", "not_run_cases", "evidence_trial_ids", "preparation_in_budget",
    "case_plan", "static_validation", "feedback",
}
_CASE_FIELDS = ("case_id", "status", "passed", "failure_type")


def _runtime_view(value: Any) -> Any:
    if not isinstance(value, Mapping):
        return value
    return {key: value[key] for key in ("fingerprint", "isolated_runtime_fingerprint", "device", "host_mode")
            if key in value}


def _public_fields(value: Any) -> Any:
    """Remove process-control internals and repeated inventories recursively."""
    if isinstance(value, Mapping):
        return {key: (_runtime_view(item) if key == "runtime" else _public_fields(item))
                for key, item in value.items()
                if key not in _INTERNAL_FIELDS and key not in _LOG_FIELDS}
    if isinstance(value, (list, tuple)):
        return [_public_fields(item) for item in value]
    return value


def _diagnostics(result: Mapping[str, Any], *, include_cases: bool = False) -> dict[str, Any]:
    """Full logs or case evidence on demand without exposing runtime identity or PIDs."""
    details = {}
    if any(result.get(key) for key in _LOG_FIELDS):
        details = {key: result[key] for key in (*_LOG_FIELDS, "primary_errors", "error", "static_validation")
                   if result.get(key)}
    if include_cases and result.get("cases"):
        details["cases"] = result["cases"]
    return details


def _case_summary(case: Any) -> Any:
    if not isinstance(case, Mapping):
        return case
    return {key: case[key] for key in _CASE_FIELDS if key in case}


def _smoke_view(result: Mapping[str, Any]) -> dict[str, Any]:
    """Terminal smoke keeps verdicts and counts; full per-case evidence is a detail."""
    view = _public_fields({key: value for key, value in result.items() if key in _SMOKE_FIELDS})
    cases = result.get("cases")
    if isinstance(cases, list) and cases:
        view["cases"] = [_case_summary(case) for case in cases]
    if isinstance(view.get("feedback"), str):
        view["feedback"] = view["feedback"][:2000]
    return view


def _trusted_root(report_root: Path, workspace: Path) -> Path:
    """Per-candidate trusted directory for the complete original reply."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(workspace).name).strip("._") or "candidate"
    return Path(report_root) / "feedback-delivery" / name


def _short_diagnostic(result: Mapping[str, Any]) -> str:
    primary = str(result.get("primary_errors") or "").strip()
    if primary:
        return primary[:2000]
    combined = "\n".join(str(result.get(key) or "") for key in _LOG_FIELDS)
    return error_lines(combined, cap=2000) or "\n".join(dict.fromkeys(combined.splitlines()))[-2000:]


def public_feedback(tool: str, result: dict[str, Any], *, workspace: Path,
                    report_root: Path) -> dict[str, Any]:
    """Persist the full reply and return the bounded useful model-facing facts.

    Diagnostic details are a read-only task artifact, referenced only when logs
    exist. They are not a second automatic context injection. Device PID and
    runtime/environment inventories remain in trusted evidence only.
    """
    if tool not in PROJECTED_TOOLS or not isinstance(result, dict):
        return result
    raw = json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    atomic_write_json(_trusted_root(report_root, workspace) / f"{digest}.json", result)
    if tool == "compile_check":
        view = _public_fields({key: value for key, value in result.items() if key in _COMPILE_FIELDS})
    elif tool in _SMOKE_TOOLS:
        view = _smoke_view(result)
    elif result.get("status") == "running":
        view = _public_fields({key: value for key, value in result.items() if key in _RUNNING_FIELDS})
    else:
        view = _public_fields(result)
    view.setdefault("tool", tool)
    view["detail_level"] = "compact"
    if isinstance(view.get("error"), str):
        view["error"] = view["error"][:2000]
    if tool == "compile_check" and result.get("status") not in {"passed", "busy"}:
        diagnostic = _short_diagnostic(result)
        if diagnostic:
            view["primary_errors"] = diagnostic
    if tool == "compile_check":
        lines = "\n".join(str(result.get(key) or "") for key in _LOG_FIELDS).splitlines()
        warnings = list(dict.fromkeys(line.strip() for line in lines
                                    if "warning:" in line.lower() and len(line) <= 1000))
        if warnings:
            view["warnings"] = warnings[:4]
    details = _diagnostics(result, include_cases=tool in _SMOKE_TOOLS)
    if details:
        path = Path(workspace) / "task" / "feedback_details" / f"{digest}.json"
        atomic_write_json(path, {"tool": tool, "status": result.get("status"),
                                 "source_sha256": result.get("source_sha256"), **details})
        view["details_ref"] = str(path)
        view["details_note"] = ("Read only the relevant case or diagnostic fields when needed; "
                                "full evidence is not injected automatically.")
    return view
