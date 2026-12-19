"""Trace stream parsers.

Parsers turn a provider's stream-json trace into the provider metrics block.
The block format is unchanged from the linear harness adapter so the
linear flow keeps working; provider-specific keys live only here and in the
raw trace, never in the MCTS controller.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict


def _classify_proxy_error(metrics, final_message):
    """Recognize the observed gateway envelope, not arbitrary timeout prose.

    Some gateways encode a failed request as a successful assistant message.
    No HTTP status is inferred from that text. Tool output and quoted examples
    are deliberately excluded by the caller and the anchored envelope match.
    """
    if not isinstance(final_message, str):
        return
    if (re.match(r"\A\s*\[req_[A-Za-z0-9_-]+\]\s*\[[^\]\r\n]+\]\s*"
                 r"\*\*Request exceeded \d+(?:\.\d+)?s limit\*\*", final_message)
            and "Your prompt took too long to process" in final_message
            and "**Billing:**" in final_message):
        metrics.update(claude_is_error=True, claude_error_type="api_error",
                       claude_stop_reason="error", terminal_reason="api_error",
                       provider_error_code="proxy_request_timeout")


def new_metrics() -> Dict[str, Any]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cost_usd": None,
        "tool_calls": 0,
        "bash_calls": 0,
        "command_execution_calls": 0,
        "command_execution_successes": 0,
        "command_execution_failures": 0,
        "file_change_calls": 0,
        "mcp_servers": [],
        "evaluator_calls": 0,
        "memory_read_calls": 0,
        "memory_write_calls": 0,
        "session_id": None,
        "claude_result": None,
        "claude_is_error": False,
        "claude_error_type": None,
        "claude_api_error_status": None,
        "claude_stop_reason": None,
        "terminal_reason": None,
    }


def parse_codex_stream(path: Path) -> Dict[str, Any]:
    metrics = new_metrics()
    agent_messages = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("thread_id"):
            metrics["session_id"] = row["thread_id"]
        row_type = row.get("type")
        if row_type == "turn.completed":
            # Intermediate reconnect errors do not invalidate a completed turn.
            metrics["claude_is_error"] = False
            metrics["claude_error_type"] = None
            metrics["claude_api_error_status"] = None
            metrics["claude_result"] = "\n".join(agent_messages)
            usage = row.get("usage") or {}
            for key in ("input_tokens", "output_tokens"):
                if usage.get(key) is not None:
                    metrics[key] = usage[key]
            if usage.get("cached_input_tokens") is not None:
                metrics["cache_read_input_tokens"] = usage["cached_input_tokens"]
            metrics["claude_stop_reason"] = row.get("stop_reason") or "completed"
            metrics["terminal_reason"] = "completed"
        elif row_type in {"error", "turn.failed"}:
            error = row.get("error") or row.get("message") or row.get("detail") or row
            if isinstance(error, dict):
                metrics["claude_api_error_status"] = (
                    error.get("status")
                    or error.get("status_code")
                    or error.get("http_status")
                )
                error = error.get("message") or json.dumps(error, ensure_ascii=False)
            elif metrics["claude_api_error_status"] is None:
                metrics["claude_api_error_status"] = (
                    row.get("status")
                    or row.get("status_code")
                    or row.get("http_status")
                )
            metrics["claude_result"] = str(error)
            metrics["claude_is_error"] = True
            metrics["claude_error_type"] = "api_error"
            metrics["claude_stop_reason"] = "error"
            metrics["terminal_reason"] = "api_error"
        if row_type not in {"item.completed", "item.failed"}:
            continue
        item = row.get("item") or {}
        item_type = item.get("type")
        if item_type == "mcp_tool_call":
            metrics["tool_calls"] += 1
            server = str(item.get("server") or "")
            tool = str(item.get("tool") or item.get("name") or "")
            name = f"mcp__{server}__{tool}" if server and tool else tool
            if server and server not in metrics["mcp_servers"]:
                metrics["mcp_servers"].append(server)
            metrics["evaluator_calls"] += "evaluate_cannbench_submission" in name
            metrics["memory_read_calls"] += "memory_read" in name
            metrics["memory_write_calls"] += "memory_write" in name
        elif item_type in {"command_execution", "shell_command"}:
            metrics["tool_calls"] += 1
            metrics["bash_calls"] += 1
            metrics["command_execution_calls"] += 1
            status = str(item.get("status") or "").strip().lower()
            exit_code = item.get("exit_code")
            if row_type == "item.failed" or status == "failed" or exit_code not in (None, 0):
                metrics["command_execution_failures"] += 1
            elif status == "completed" or exit_code == 0:
                metrics["command_execution_successes"] += 1
        elif item_type in {"file_change", "file_edit", "patch_apply"}:
            metrics["tool_calls"] += 1
            metrics["file_change_calls"] += 1
        elif item_type == "agent_message" and item.get("text"):
            agent_messages.append(item["text"])
            # Accumulate every assistant message: multi-turn CLIs (notably
            # codex) may emit intermediate status text, and the payload we
            # care about (e.g. the planner's JSON) can appear in any of
            # them -- not necessarily the last one.
            existing = metrics.get("claude_result") or ""
            metrics["claude_result"] = (
                f"{existing}\n{item['text']}" if existing else item["text"]
            )
    if metrics["terminal_reason"] is None:
        metrics["terminal_reason"] = "completed"
    _classify_proxy_error(metrics, agent_messages[-1] if agent_messages else None)
    return metrics


def parse_claude_stream(path: Path) -> Dict[str, Any]:
    metrics = new_metrics()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("session_id"):
            metrics["session_id"] = row["session_id"]
        if row.get("is_api_error_message") and row.get("error"):
            error = row["error"]
            if isinstance(error, dict):
                metrics["claude_error_type"] = str(
                    error.get("type") or error.get("code") or "api_error"
                )
                metrics["claude_api_error_status"] = (
                    error.get("status")
                    or error.get("status_code")
                    or error.get("http_status")
                )
            else:
                metrics["claude_error_type"] = str(error)
            if metrics["claude_api_error_status"] is None:
                metrics["claude_api_error_status"] = (
                    row.get("api_error_status")
                    or row.get("status")
                    or row.get("status_code")
                    or row.get("http_status")
                )
            metrics["terminal_reason"] = "api_error"
        if row.get("type") == "result":
            metrics["cost_usd"] = row.get("total_cost_usd")
            metrics["claude_result"] = row.get("result")
            metrics["claude_is_error"] = bool(row.get("is_error"))
            if row.get("api_error_status") is not None:
                metrics["claude_api_error_status"] = row["api_error_status"]
            metrics["claude_stop_reason"] = row.get("stop_reason")
            metrics["terminal_reason"] = (
                row.get("terminal_reason") or metrics["terminal_reason"]
            )
            usage = row.get("usage") or {}
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ):
                metrics[key] = usage.get(key, metrics[key])
        message = row.get("message") or {}
        for block in message.get("content", []) if isinstance(message, dict) else []:
            if block.get("type") != "tool_use":
                continue
            metrics["tool_calls"] += 1
            name = block.get("name", "")
            metrics["bash_calls"] += name == "Bash"
            metrics["evaluator_calls"] += "evaluate_operator" in name or "evaluate_cannbench_submission" in name
            metrics["memory_read_calls"] += "memory_read" in name
            metrics["memory_write_calls"] += "memory_write" in name
    _classify_proxy_error(metrics, metrics.get("claude_result"))
    return metrics


def parse_stream(path: Path, backend: str = "claude_code") -> Dict[str, Any]:
    """Dispatch on provider for the linear harness and tests."""
    if backend == "codex":
        return parse_codex_stream(path)
    return parse_claude_stream(path)
