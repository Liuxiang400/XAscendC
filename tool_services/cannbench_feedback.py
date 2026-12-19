#!/usr/bin/env python3
"""MCP service exposing bounded CANN Bench feedback tools.

This server intentionally does not import or expose the memory subsystem.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.agent_feedback import AgentFeedbackRunner
from cannbench_adapter.completion import CandidateReviewer
from cannbench_adapter.feedback_limits import DEFAULT_SMOKE_CASES, MAX_PROBE_CASES, MAX_SMOKE_CASES
from cannbench_adapter.feedback_view import public_feedback
from cannbench_adapter.fsutil import read_json
from cannbench_adapter.node_query import NodeQuery
from cannbench_adapter.smoke_jobs import SmokeJobs, run_smoke_job
from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import load_profile
from cannbench_adapter.trials import TrialRecorder
from control_plane.configuration import DEFAULT_CONFIG
from tool_services.session_clock import (
    TERMINAL_SMOKE_STATUSES,
    attach_verification_checkpoint,
    attach_wrapup_warning,
    has_terminal_smoke_result,
    session_remaining_seconds,
)
from tool_services.stdio_mcp import StdioMCP


class _SessionMilestones:
    """Per-MCP-process compile and terminal smoke milestone tracker for one workspace."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace)
        self.compile_completed = False
        self.terminal_smoke_completed = has_terminal_smoke_result(self.workspace)

    def observe(self, tool_name: str, result: Any) -> None:
        if not isinstance(result, dict):
            return
        status = result.get("status")
        if tool_name == "compile_check" and status == "passed":
            self.compile_completed = True
        elif tool_name in {"smoke_evaluate", "smoke_result"} and status in TERMINAL_SMOKE_STATUSES:
            self.terminal_smoke_completed = True


def _tool_specs(allow_probe_perf: bool, allow_completion_review: bool = False) -> list[dict[str, Any]]:
    tools = [
        {
            "name": "compile_check",
            "description": (
                "Run the framework-owned Direct Launch build, wheel install, isolated "
                "import, and Torch registration check for the current candidate. "
                "Returns a phase-labelled result for build, install, import, or "
                "registration, preserves the underlying exception chain, does not "
                "allocate tensors or execute kernels, and caches only candidate "
                "outcomes for the current check version and source hash."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {},
            },
        },
        {
            "name": "smoke_evaluate",
            "description": (
                "Start a background correctness batch with performance disabled. Explicit case_ids "
                f"must contain 1 to {MAX_SMOKE_CASES} unique public cases per call and are exact "
                "(no implicit regression union); requests above this limit are rejected, not truncated. "
                f"Omitted IDs select up to {DEFAULT_SMOKE_CASES} hints/defaults. "
                "Waits for terminal evidence within the job's whole-batch deadline and cleanup grace. "
                "Set wait_seconds=0 for an asynchronous job_id; if running is returned, resume with smoke_result(job_id). "
                "Use cancel_smoke(job_id) to stop a job; never kill a process from tool output. "
                "timeout_seconds bounds the whole batch including validation/build/install/runtime setup; use the default budget unless measured phase timings justify shortening it. Partial evidence is preserved. Advisory only."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"case_ids": {"type": "array", "minItems": 1, "maxItems": MAX_SMOKE_CASES,
                                           "uniqueItems": True, "items": {"type": "integer"}},
                               "timeout_seconds": {"type": "integer", "minimum": 30, "maximum": 7200},
                               "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 7200}},
            },
        },
    ]
    tools.append({
        "name": "smoke_result",
        "description": "Wait for terminal smoke evidence within the existing job deadline and cleanup grace; "
                       "set wait_seconds=0 for an immediate status query. Running means the same job is still active; resume waiting rather than starting another. "
                       "Results persist and are tied to the evaluated source hash; changed source requires a new job. "
                       "Use cancel_smoke(job_id) if the job must stop before editing or checking a new source.",
        "inputSchema": {"type": "object", "additionalProperties": False, "required": ["job_id"],
                        "properties": {"job_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                                       "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 7200}}},
    })
    tools.append({
        "name": "cancel_smoke",
        "description": "Cancel one known smoke job and clean up its owned worker and descendants. "
                       "Preserves completed case evidence and returns cleanup_complete. "
                       "Cancelled is not a correctness failure. Never cancel using a PID or shell kill.",
        "inputSchema": {"type": "object", "additionalProperties": False, "required": ["job_id"],
                        "properties": {"job_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"}}},
    })
    tools.extend([
        {"name": "read_node_result", "description": "Read registered current-run formal cases and immutable negative trials. Read-only, available while device busy. Agent claims are labelled separately. Follow next_cursor for complete evidence; no device work or budget charge.",
         "inputSchema": {"type": "object", "additionalProperties": False, "required": ["node_id"],
             "properties": {"node_id": {"type": "string"}, "case_ids": {"type": "array", "items": {"type": "integer"}},
                            "include_trials": {"type": "boolean"}, "cursor": {"type": "string"},
                            "detail": {"type": "string", "enum": ["compact", "full"]}}}},
        {"name": "read_node_source", "description": "Read current-run registered source only. Omit path for file directory; pass exact path for <=200 lines/16 KiB. Follow next_start_line. Identity distinguishes archive/tree/wheel. No device work or budget charge.",
         "inputSchema": {"type": "object", "additionalProperties": False, "required": ["node_id"],
             "properties": {"node_id": {"type": "string"}, "path": {"type": "string"},
                            "start_line": {"type": "integer", "minimum": 1},
                            "max_lines": {"type": "integer", "minimum": 1, "maximum": 200}}}},
    ])
    if allow_completion_review:
        tools.append({"name": "check_candidate", "description": "Review final source change, intent, source-bound compile/smoke/probe evidence and unfinished jobs before ending. Read-only advisory review; missing items require work or an explicit blocker. Never a formal verdict.",
                      "inputSchema": {"type": "object", "additionalProperties": False,
                                      "required": ["summary"], "properties": {"summary": {"type": "string", "maxLength": 4000}}}})
    if allow_probe_perf:
        tools.append(
            {
                "name": "probe_perf",
                "description": (
                    "Measure the current compile-checked wheel on exact public case_ids. "
                    f"Provide 1 to {MAX_PROBE_CASES} unique public cases per call; requests above this limit "
                    "are rejected, not truncated. "
                    "The host tool owns input/attrs, official output checks and Level1 profiler kernel timings; "
                    "no probe.py is executed and no rebuild is needed. Available only for optimize "
                    "candidates. Check candidate_validation, metrics_valid and sampling_coverage; advisory only. "
                    "elapsed_us uses the same official kernel_details aggregation as formal scoring, not NPU event ranges. "
                    "Default warmup/repeat is 3/5; requested values are upper bounds and sampling_plan reports adaptation. "
                    "Compare parent/baseline only with matching case, device, runtime and sampling; changed sampling is flagged. "
                    "A timeout returns completed_cases and a case-wall-time lower bound, never a kernel latency estimate. "
                    "Reserve a probe for the final changed source before delivery."
                ),
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["case_ids"],
                    "properties": {
                        "case_ids": {"type": "array", "minItems": 1, "maxItems": MAX_PROBE_CASES,
                                     "uniqueItems": True, "items": {"type": "integer", "minimum": 1}},
                        "warmup": {"type": "integer", "minimum": 0, "maximum": 10},
                        "repeat": {"type": "integer", "minimum": 1, "maximum": 20},
                    },
                },
            }
        )
    for tool in tools:
        if tool["name"] in {"compile_check", "probe_perf", "smoke_evaluate", "smoke_result", "cancel_smoke"}:
            tool["description"] += (
                " Default output is compact; details_ref points to retained diagnostics. "
                "Read specific fields or log sections for a concrete question; do not cat the whole record again."
            )
    return tools


def main() -> int:
    parser = argparse.ArgumentParser(description="CANN Bench agent feedback MCP service")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--command-timeout", type=int, default=900)
    parser.add_argument("--probe-timeout", type=int, default=300)
    parser.add_argument("--allow-probe-perf", action="store_true")
    parser.add_argument("--allow-completion-review", action="store_true")
    parser.add_argument("--mechanism-ledger", action="store_true")
    parser.add_argument("--case-id", type=int, action="append", dest="case_ids")
    parser.add_argument("--mcp", action="store_true")
    parser.add_argument("--smoke-job", type=Path)
    parser.add_argument("--tool", choices=("compile_check", "smoke_evaluate", "probe_perf"))
    parser.add_argument("--read-only", action="store_true", help="Expose registry queries only; no device tools")
    parser.add_argument("--disable-source-query", action="store_true", help="Do not expose read_node_source")
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--registry-sha256")
    parser.add_argument("--trial-root", type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--session-clock", type=Path, default=None)
    args = parser.parse_args()

    profile = load_profile(args.profile or args.config)
    catalog = CannBenchCatalog(
        args.lock or profile.lock_path,
        expected_count=profile.expected_operators,
    )
    runner = AgentFeedbackRunner(
        profile=profile,
        catalog=catalog,
        operator=args.operator,
        workspace=args.workspace,
        report_root=args.reports_dir,
        device=args.device,
        command_timeout=args.command_timeout,
        probe_timeout=args.probe_timeout,
    )

    if args.trial_root:
        if not args.session_id:
            parser.error("--trial-root requires --session-id")
        runner.trial_recorder = TrialRecorder(args.trial_root, args.session_id)
    query = None
    if args.registry:
        query = NodeQuery(args.registry, args.registry_sha256)

    if args.read_only and (not args.mcp or not args.registry or args.smoke_job or args.tool):
        parser.error("--read-only requires --mcp and a controller registry; execution entrypoints are forbidden")

    if args.smoke_job:
        run_smoke_job(runner, args.smoke_job)
        return 0

    def worker_command(workspace, directory):
        command = [sys.executable, str(Path(__file__).resolve()), "--workspace", str(workspace),
                "--operator", args.operator, "--device", str(args.device),
                "--profile", str(args.profile or args.config), "--config", str(args.config),
                "--lock", str(catalog.lock_path), "--reports-dir", str(args.reports_dir),
                "--command-timeout", str(args.command_timeout), "--smoke-job", str(directory)]
        if args.trial_root:
            command += ["--trial-root", str(args.trial_root), "--session-id", args.session_id]
        return command

    jobs = SmokeJobs(runner, worker_command)

    def wait_for_job(value, arguments, control):
        if not value.get("job_id") or value.get("status") != "running":
            return value
        if control is not None and control.reason == "request_cancelled":
            return jobs.cancel(value["job_id"], reason="Agent feedback request cancelled")
        value = jobs.result(value["job_id"], arguments.get("wait_seconds"),
                            interrupt=control.event if control is not None else None)
        if control is not None and control.reason == "request_cancelled":
            return jobs.cancel(value["job_id"], reason="Agent feedback request cancelled")
        return value

    def dispatch(name: str, arguments: dict[str, Any], control=None) -> dict[str, Any]:
        if name in {"read_node_source", "read_node_result"}:
            if query is None:
                return {"_mcp_is_error": True, "status": "unavailable", "error": "no controller registry"}
            try:
                return getattr(query, name)(**arguments)
            except (ValueError, OSError, KeyError, UnicodeError) as exc:
                return {"_mcp_is_error": True, "status": "invalid_request", "error": str(exc)}
        if name == "check_candidate" and args.allow_completion_review:
            inputs = read_json(args.workspace / "candidate_inputs.json") or {}
            request = SimpleNamespace(generation_mode=inputs.get("generation_mode", "unknown"),
                                      parent_source_ref=inputs.get("parent_source_sha256", ""))
            reviewer = CandidateReviewer(runner.task, profile, args.device, args.reports_dir,
                                         probe_enabled=args.allow_probe_perf,
                                         mechanism_ledger_enabled=args.mechanism_ledger)
            return reviewer(args.workspace, request, b"present" if runner.submission.is_dir() else None, arguments["summary"])
        if name == "smoke_result":
            return wait_for_job(jobs.result(arguments["job_id"]), arguments, control)
        if name == "cancel_smoke":
            return jobs.cancel(arguments["job_id"])
        if name == "smoke_evaluate":
            if control is not None and control.reason in {"eof", "request_cancelled"}:
                return {"status": "cancelled", "cleanup_complete": True, "error": "Request cancelled before job start"}
            req_timeout = arguments.get("timeout_seconds")
            clamped = False
            rem = session_remaining_seconds(args.session_clock)
            if rem is not None:
                if rem < 90.0:
                    return {
                        "status": "rejected_session_deadline",
                        "cleanup_complete": True,
                        "remaining_seconds": round(max(0.0, rem), 1),
                        "error": (
                            "Session deadline is imminent (<90s remaining); do not start a new "
                            "smoke_evaluate job. Keep your best compilable source, update "
                            "change_intent.json, run check_candidate, and output SUMMARY: now."
                        ),
                    }
                effective_req = int(req_timeout) if req_timeout is not None else int(args.command_timeout)
                if rem < effective_req + 60.0:
                    req_timeout = max(30, int(rem - 60.0))
                    clamped = True
            started_job = jobs.start(arguments.get("case_ids"), req_timeout)
            result_job = wait_for_job(started_job, arguments, control)
            if clamped and isinstance(result_job, dict):
                result_job = {**result_job, "timeout_clamped_by_session_deadline": True}
            return result_job
        active = jobs.active()
        if active:
            return {"status": "busy", "job_id": active["job_id"],
                    "next_action": "Query smoke_result or cancel_smoke(job_id) before another device check"}
        if name == "compile_check":
            return runner.compile_check()
        if name == "probe_perf":
            if not args.allow_probe_perf:
                return {
                    "_mcp_is_error": True,
                    "status": "unavailable",
                    "error": "probe_perf is only enabled for optimize candidates",
                }
            return runner.probe_perf(case_ids=arguments.get("case_ids"),
                                     warmup=arguments.get("warmup", 3), repeat=arguments.get("repeat", 5))
        return {"_mcp_is_error": True, "error": f"unknown tool: {name}"}

    tool_call_counter = {"count": 0}
    milestones = _SessionMilestones(args.workspace)

    def public_dispatch(name: str, arguments: dict[str, Any], control=None) -> dict[str, Any]:
        tool_call_counter["count"] += 1
        result = dispatch(name, arguments, control)
        if name in {"compile_check", "probe_perf", "smoke_evaluate", "smoke_result", "cancel_smoke"}:
            result = public_feedback(name, result, workspace=args.workspace, report_root=args.reports_dir)
        milestones.observe(name, result)
        result = attach_wrapup_warning(result, args.session_clock, tool_calls_used=tool_call_counter["count"])
        if args.read_only:
            return result
        return attach_verification_checkpoint(
            result,
            args.session_clock,
            workspace=args.workspace,
            tool_calls_used=tool_call_counter["count"],
            terminal_smoke_completed=milestones.terminal_smoke_completed,
            compile_completed=milestones.compile_completed,
        )

    if args.mcp:
        try:
            StdioMCP("cannbench-feedback", [t for t in _tool_specs(args.allow_probe_perf, args.allow_completion_review)
                if (not args.read_only or t["name"] in {"read_node_source", "read_node_result"})
                and not (args.disable_source_query and t["name"] == "read_node_source")], public_dispatch,
                interruptible_tools={"smoke_evaluate", "smoke_result"}, interrupt_tools={"cancel_smoke"}).run()
        finally:
            jobs.close()
        return 0
    if not args.tool:
        parser.error("--tool is required without --mcp")
    if args.tool == "smoke_evaluate":
        result = public_feedback(args.tool, runner.smoke_evaluate(args.case_ids),
                                 workspace=args.workspace, report_root=args.reports_dir)
    else:
        result = public_dispatch(args.tool, {"case_ids": args.case_ids})
    print(json.dumps(result,
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
