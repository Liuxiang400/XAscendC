#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control_plane.configuration import (
    DEFAULT_CONFIG,
    condition_config,
    load_config,
    run_budget_seconds,
)

from kernelbench_eval.task_budget import (
    artifact_condition_dir,
    budget_state_path as task_budget_state_path,
    load_task_budget,
    normalize_round,
    read_budget_state,
    write_budget_state,
)
from tool_services.resource_cleanup import sweep_orphan_evaluation_dirs

BATCH = {}
RUN_BUDGET_SECONDS = 0.0
MAX_ATTEMPTS = 30


def result_path(condition: str, op: str, round_tag: str | None = None) -> Path:
    return ROOT / "artifacts" / "results" / artifact_condition_dir(condition, round_tag) / f"{op}.json"


def budget_state_path(condition: str, op: str, round_tag: str | None = None) -> Path:
    return task_budget_state_path(ROOT, condition, op, round_tag)


def load_result(condition: str, op: str, round_tag: str | None = None) -> dict | None:
    path = result_path(condition, op, round_tag)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def is_infrastructure_failure(result: dict | None) -> bool:
    return bool(result and result.get("infrastructure_failure"))


def needs_run(condition: str, op: str, *, rerun: bool, retry_infra: bool, round_tag: str | None = None) -> bool:
    if rerun:
        return True
    state = read_budget_state(
        budget_state_path(condition, op, round_tag),
        {"condition": condition, "operator": op, "round": normalize_round(round_tag) or ""},
    )
    if state is not None:
        return state.get("status") not in {"completed", "budget_exhausted"} and retry_infra
    if not result_path(condition, op, round_tag).is_file():
        return True
    result = load_result(condition, op, round_tag)
    return retry_infra and (result is None or is_infrastructure_failure(result))


def retry_delay(attempt: int, batch: dict | None = None) -> float:
    active_batch = BATCH if batch is None else batch
    return min(
        float(active_batch.get("retry_max_seconds", 600)),
        float(active_batch.get("retry_initial_seconds", 60)) * (2 ** max(0, attempt - 1)),
    )


def run_session_once(condition: str, op: str, device: int, log: Path, round_tag: str | None, config_path: Path, deadline: float | None = None, *, attempt_id: str) -> int:
    command = [sys.executable, str(ROOT / "kernelbench_eval" / "controller.py"), "--condition", condition, "--operator", op, "--device", str(device), "--config", str(config_path)]
    command += ["--attempt-id", attempt_id]
    if round_tag:
        command += ["--round", round_tag]
    if deadline is not None:
        command += ["--deadline-unix", str(deadline)]
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n===== attempt {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} =====\n")
        stream.flush()
        return subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode


def one(
    job,
    *,
    devices_lock,
    available,
    round_tag,
    config_path,
    batch: dict | None = None,
    run_budget_seconds_value: float | None = None,
    max_attempts: int | None = None,
):
    condition, op = job
    active_batch = BATCH if batch is None else batch
    budget_seconds = RUN_BUDGET_SECONDS if run_budget_seconds_value is None else run_budget_seconds_value
    attempt_limit = MAX_ATTEMPTS if max_attempts is None else max_attempts
    artifact_dir = artifact_condition_dir(condition, round_tag)
    log = ROOT / "artifacts" / "batch_logs" / artifact_dir / f"{op}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with devices_lock:
        device = available.pop(0)
    try:
        state_path, state = load_task_budget(
            ROOT, condition, op, round_tag, budget_seconds
        )
        started = float(state["started_unix"])
        deadline = state["deadline_unix"]
        attempts, returncode = 0, 1
        if state.get("status") in {"completed", "budget_exhausted"}:
            return condition, op, device, int(state.get("exit_code", 2)), time.time() - started, str(log), attempts
        while attempts < attempt_limit:
            if deadline is not None and time.time() >= deadline:
                returncode = 2
                break
            attempts += 1
            attempt_id = uuid.uuid4().hex
            returncode = run_session_once(
                condition, op, device, log, round_tag, config_path, deadline,
                attempt_id=attempt_id,
            )
            result = load_result(condition, op, round_tag)
            child_state = read_budget_state(
                state_path, {"condition": condition, "operator": op,
                             "round": normalize_round(round_tag) or ""},
            )
            if (returncode == 2 and child_state is not None
                    and child_state.get("status") == "budget_exhausted"
                    and child_state.get("last_attempt_id") == attempt_id
                    and child_state.get("deadline_unix") == deadline):
                # The child crossed the deadline during startup. Its budget
                # receipt is current, but an existing formal result is not.
                return condition, op, device, 2, time.time() - started, str(log), attempts
            current_result = bool(
                isinstance(result, dict)
                and result.get("attempt_id") == attempt_id
                and result.get("condition") == condition
                and result.get("operator") == op
                and (result.get("round") or "") == (round_tag or "")
                and result.get("deadline_unix") == deadline
                and type(result.get("infrastructure_failure")) is bool
            )
            if current_result and not is_infrastructure_failure(result) and returncode in (0, 2):
                state.update(status="completed", exit_code=returncode,
                             finished_unix=time.time(), last_attempt_id=attempt_id)
                write_budget_state(state_path, state)
                return condition, op, device, returncode, time.time() - started, str(log), attempts
            # A process without a matching terminal result has not completed
            # the task. Keep its original deadline and report infrastructure,
            # even if a stale result exists or the process happened to exit 0.
            state.update(status="blocked", last_attempt_id=attempt_id,
                         last_child_returncode=returncode,
                         failure_kind="infrastructure_failure" if current_result else "missing_or_stale_result")
            write_budget_state(state_path, state)
            returncode = 75
            if attempts >= attempt_limit or (deadline is not None and time.time() >= deadline):
                break
            delay = retry_delay(attempts, active_batch)
            if deadline is not None:
                delay = min(delay, max(0.0, deadline - time.time()))
            print(f"infra retry condition={condition} round={round_tag} op={op} device={device} attempt={attempts}/{attempt_limit}; sleep {delay:.0f}s", flush=True)
            time.sleep(delay)
        state.update(status="blocked" if returncode == 75 else "budget_exhausted",
                     exit_code=returncode, finished_unix=time.time())
        write_budget_state(state_path, state)
        return condition, op, device, returncode, time.time() - started, str(log), attempts
    finally:
        with devices_lock:
            available.append(device)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the legacy 20-operator suite")
    parser.add_argument("--conditions", nargs="+", default=["baseline", "evaluator"])
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--no-retry-infra", action="store_true")
    parser.add_argument("--round", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if not args.devices or len(set(args.devices)) != len(args.devices):
        parser.error("--devices must contain unique device identifiers")
    config = load_config(args.config)
    batch = config["batch"]
    budget_seconds = run_budget_seconds(config)
    max_attempts = 30
    for condition in args.conditions:
        condition_config(config, condition)
    round_tag = normalize_round(args.round)
    operators = [row["name"] for row in json.loads((ROOT / "kernelbench_eval" / "config" / "operators.json").read_text(encoding="utf-8"))]
    jobs = [(condition, op) for condition in args.conditions for op in operators if needs_run(condition, op, rerun=args.rerun, retry_infra=not args.no_retry_infra, round_tag=round_tag)]
    if not jobs:
        print("no sessions to run", flush=True); return 0
    print(f"plan jobs={len(jobs)} conditions={args.conditions} round={round_tag} devices={args.devices}", flush=True)
    if args.dry_run:
        for condition, op in jobs:
            print(f"  would_run condition={condition} round={round_tag} op={op}", flush=True)
        return 0
    jobs_per_worker = str(max(1, min(16, int(batch.get("build_jobs_per_worker", 4)))))
    os.environ.update({"LLM4ASCENDC_BUILD_JOBS": jobs_per_worker, "EVAL_OPS_BUILD_JOBS": jobs_per_worker, "MAKEFLAGS": f"-j{jobs_per_worker}", "CMAKE_BUILD_PARALLEL_LEVEL": jobs_per_worker})
    swept = sweep_orphan_evaluation_dirs()
    lock, available, returncodes = threading.Lock(), list(args.devices), []
    print(f"starting {len(jobs)} sessions with devices={args.devices} infra_max_attempts={max_attempts} swept_orphan_evals={len(swept)}", flush=True)
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures = [
            pool.submit(
                one,
                job,
                devices_lock=lock,
                available=available,
                round_tag=round_tag,
                config_path=args.config,
                batch=batch,
                run_budget_seconds_value=budget_seconds,
                max_attempts=max_attempts,
            )
            for job in jobs
        ]
        for future in as_completed(futures):
            condition, op, device, returncode, elapsed, log, attempts = future.result()
            returncodes.append(returncode)
            print(f"done condition={condition} round={round_tag} op={op} device={device} rc={returncode} attempts={attempts}/{max_attempts} elapsed={elapsed:.1f}s log={log}", flush=True)
    if any(code == 75 for code in returncodes):
        return 75
    return 0 if all(code == 0 for code in returncodes) else 2


if __name__ == "__main__":
    raise SystemExit(main())
