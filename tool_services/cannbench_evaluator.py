#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import load_profile
from cannbench_adapter.performance_history import PerformanceHistory
from control_plane.configuration import DEFAULT_CONFIG, load_config
from cannbench_adapter.evaluator import evaluate_submission
from tool_services.stdio_mcp import StdioMCP


def main() -> int:
    parser = argparse.ArgumentParser(description="Official CANN Bench evaluator adapter")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--condition", default=None)
    parser.add_argument("--performance-run-id", default=None)
    parser.add_argument("--performance-history-dir", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mcp", action="store_true")
    args = parser.parse_args()

    profile = load_profile(args.profile or args.config)
    lock = args.lock or profile.lock_path
    catalog = CannBenchCatalog(lock, expected_count=profile.expected_operators)
    task = catalog.get(args.operator)
    reports = args.reports_dir or (ROOT / "artifacts" / "cannbench" / "evaluations" / task.slug)
    history = None
    if args.performance_history_dir is not None:
        if not args.condition or not args.performance_run_id:
            parser.error(
                "--condition and --performance-run-id are required with --performance-history-dir"
            )
        history = PerformanceHistory.from_config(
            args.performance_history_dir,
            operator=task.name,
            function_name=task.function_name,
            condition=args.condition,
            run_id=args.performance_run_id,
            config=load_config(args.config),
        )

    def run(trigger: str) -> dict:
        def evaluate() -> dict:
            return evaluate_submission(
                profile,
                catalog,
                args.operator,
                args.workspace / "submission",
                reports,
                execute=args.execute,
                device=args.device,
            )

        if history is None:
            return evaluate()
        return history.evaluate(
            args.workspace / "submission",
            evaluate,
            trigger=trigger,
        )

    if not args.mcp:
        print(json.dumps(run("manual_evaluator"), ensure_ascii=False, indent=2))
        return 0

    tools = [
        {
            "name": "evaluate_cannbench_submission",
            "description": (
                "Statically validate the Direct Launch source root and, only when the pinned "
                "official runtime is available, run the official staged CANN Bench evaluator. "
                "In performance conditions the framework snapshots the candidate and records "
                "latency and speedup history automatically; the agent must not write that record."
            ),
            "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}},
        }
    ]
    StdioMCP("cannbench-evaluator", tools, lambda _name, _arguments: run("agent_evaluator")).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
