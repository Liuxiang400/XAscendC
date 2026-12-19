#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import DEFAULT_PROFILE, load_profile
from control_plane.configuration import condition_config, load_config
from control_plane.controllers.run_cannbench_session import controller_kind
from scripts.train_batch import (
    DEFAULT_LEVEL_BUDGETS,
    SPLIT,
    budget_for_task,
    parse_level_budgets,
)


def _read_result(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return result if isinstance(result, dict) else None


def _has_performance_history(result: dict) -> bool:
    history_dir = result.get("performance_history_dir")
    history = result.get("performance_history")
    if not isinstance(history_dir, str) or not history_dir.strip() or not isinstance(history, dict):
        return False
    unique_candidates = history.get("unique_candidates")
    measurements = history.get("measurements")
    if type(unique_candidates) is not int or unique_candidates < 1:
        return False
    if type(measurements) is not int or measurements < 1:
        return False
    return (Path(history_dir) / "performance_history.jsonl").is_file()


def _formally_passed(path: Path, *, require_performance_history: bool = False) -> bool:
    result = _read_result(path)
    if result is None:
        return False
    return (
        result.get("official_evaluation_completed") is True
        and result.get("compile_success") is True
        and result.get("correctness_passed") is True
        and result.get("final_passed") is True
        and (not require_performance_history or _has_performance_history(result))
    )


def _completed(path: Path, *, require_performance_history: bool = False) -> bool:
    result = _read_result(path)
    if result is None:
        return False
    return (
        result.get("official_evaluation_completed") is True
        and not result.get("infrastructure_failure", False)
        and (not require_performance_history or _has_performance_history(result))
    )


def resolve_tasks(catalog: CannBenchCatalog, *, operators: list[str] | None, split: str | None, split_path: Path | None = None):
    if operators:
        return [catalog.get(name) for name in operators]
    if split:
        split_data = json.loads((split_path or SPLIT).read_text(encoding="utf-8"))
        return [catalog.get(name) for name in split_data[split]]
    return list(catalog.tasks)


def materialize_level_configs(
    base_config_path: Path,
    level_budgets: dict[str, int | float],
    output_dir: Path | None = None,
) -> dict[str, Path]:
    raw_config = json.loads(base_config_path.read_text(encoding="utf-8"))
    target_dir = output_dir or (ROOT / "artifacts" / "cannbench" / "level_configs")
    target_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for level, budget in level_budgets.items():
        cfg = dict(raw_config)
        cfg["run_budget_seconds"] = budget
        out_path = target_dir / f"{level}.json"
        out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        load_config(out_path)
        paths[level] = out_path
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the dynamic 53-op CANN Bench suite")
    parser.add_argument("--conditions", nargs="+", default=["baseline", "full"])
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1, 2, 3])
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument("--operators", nargs="+", default=None)
    target_group.add_argument("--split", choices=["train", "test"], default=None)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "skip sessions with a completed current-protocol official evaluation, "
            "regardless of pass/fail"
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument(
        "--tiered-budgets",
        action="store_true",
        help=f"use default per-level run budgets ({DEFAULT_LEVEL_BUDGETS})",
    )
    parser.add_argument(
        "--level-budgets",
        default=None,
        help="comma-separated per-level budgets, e.g. level1=9000,level2=14400,level3=21600,level4=25200",
    )
    args = parser.parse_args()
    if args.rerun and args.resume:
        parser.error("--rerun and --resume are mutually exclusive")
    if not args.devices or len(set(args.devices)) != len(args.devices):
        parser.error("--devices must contain unique device identifiers")

    config = load_config(args.config)
    raw_config = json.loads(args.config.read_text(encoding="utf-8"))
    base_budget = raw_config.get("run_budget_seconds", config.get("run_budget_seconds", 21600))
    level_budgets = parse_level_budgets(
        args.level_budgets,
        tiered=args.tiered_budgets,
        default_budget=base_budget,
    )
    level_config_paths = (
        materialize_level_configs(args.config, level_budgets)
        if level_budgets is not None
        else {}
    )
    condition_configs = {
        condition: condition_config(config, condition) for condition in args.conditions
    }
    profile_path = args.profile or args.config
    profile = load_profile(profile_path)
    catalog = CannBenchCatalog(args.lock or profile.lock_path, expected_count=profile.expected_operators)
    tasks = resolve_tasks(catalog, operators=args.operators, split=args.split)
    jobs = []
    for condition in args.conditions:
        require_performance_history = bool(
            condition_configs[condition].get("track_performance")
        )
        for task in tasks:
            controller_kind(config)
            run_id = f"cannbench__{condition}__{task.level}__{task.slug}"
            result = ROOT / "artifacts/mcts" / condition / task.slug / run_id / "result.json"
            if args.rerun or (
                not _completed(
                    result,
                    require_performance_history=require_performance_history,
                )
                if args.resume
                else not _formally_passed(
                    result,
                    require_performance_history=require_performance_history,
                )
            ):
                jobs.append((condition, task))

    lock = threading.Lock()
    available = list(args.devices)
    stop = threading.Event()

    def one(job):
        condition, task = job
        if stop.is_set():
            return condition, task.name, -1, 99, 0.0, "skipped_after_infrastructure_failure"
        with lock:
            device = available.pop(0)
        try:
            log = ROOT / "artifacts" / "cannbench" / "batch_logs" / condition / f"{task.slug}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            session_config = level_config_paths[task.level] if level_budgets is not None else args.config
            command = [
                sys.executable,
                str(ROOT / "control_plane" / "controllers" / "run_cannbench_session.py"),
                "--condition",
                condition,
                "--operator",
                task.name,
                "--device",
                str(device),
                "--profile",
                str(profile_path),
                "--config",
                str(session_config),
            ]
            if args.lock:
                command += ["--lock", str(args.lock)]
            started = time.time()
            with log.open("w", encoding="utf-8") as stream:
                returncode = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
            if returncode == 75:
                stop.set()
            return condition, task.name, device, returncode, time.time() - started, str(log)
        finally:
            with lock:
                available.append(device)

    print(f"starting {len(jobs)} CANN Bench sessions with devices={args.devices}", flush=True)
    if level_budgets is not None:
        print(f"tiered level budgets (seconds): {level_budgets}", flush=True)
    for condition, task in jobs:
        resolved_budget = budget_for_task(task.rel_path, level_budgets) if level_budgets is not None else base_budget
        print(
            f"  queued condition={condition} task={task.level}/{task.slug} run_budget_seconds={resolved_budget}",
            flush=True,
        )
    returncodes: list[int] = []
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for future in as_completed(futures):
            condition, operator, device, returncode, elapsed, log = future.result()
            returncodes.append(returncode)
            print(
                f"done condition={condition} op={operator} device={device} "
                f"rc={returncode} elapsed={elapsed:.1f}s log={log}",
                flush=True,
            )
    if any(code in (75, 99) for code in returncodes):
        return 75
    return 0 if all(code == 0 for code in returncodes) else 2


if __name__ == "__main__":
    raise SystemExit(main())
