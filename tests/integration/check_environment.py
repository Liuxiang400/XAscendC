"""Explicit full-chain device check; experiments never import this module."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.bounded_process import run_bounded
from cannbench_adapter.catalog import CannBenchCatalog
from cannbench_adapter.config import load_profile
from cannbench_adapter.evaluator import evaluate_submission
from cannbench_adapter.isolated_runtime import runtime_fingerprint, tree_stamp
from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.performance_history import (
    comparable_performance_problem,
    extract_official_performance,
)
from cannbench_adapter.runtime_guard import guarded_command
from cannbench_adapter.config import resolve_launcher
from control_plane.configuration import load_config
from control_plane.experiment_policy import prepare_experiment
from tests.support.runtime_environment import audit_runtime


def check_environment(
    config_path, operator, device, fixture, output, *, require_performance=True
):
    config = load_config(config_path)
    profile = load_profile(config_path)
    catalog = CannBenchCatalog(
        profile.lock_path, expected_count=profile.expected_operators
    )
    fixture = Path(fixture).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = config.get("experiment", {})
    readable = [
        settings["evaluation_runtime_root"],
        settings["evaluation_harness_root"],
        *settings.get("runtime_read_roots", []),
    ]
    if any(fixture.is_relative_to(Path(path).resolve()) for path in readable):
        raise ValueError("fixture must be outside candidate-readable runtime roots")
    record = {
        "status": "checking",
        "operator": operator,
        "device": device,
        "fixture_sha256": tree_stamp(fixture),
    }
    try:
        with patch.dict(os.environ):
            prepare_experiment(config, output, profile=profile)
            audit_runtime(settings["evaluation_runtime_root"])
            fingerprint = runtime_fingerprint(settings, profile)
            with tempfile.TemporaryDirectory(prefix="environment-selfcheck-") as temp:
                command, environment = guarded_command(
                    ["bash", resolve_launcher(profile), "--preflight"],
                    profile=profile,
                    writable=[Path(temp)],
                    environment={
                        **os.environ,
                        "ASCEND_RT_VISIBLE_DEVICES": str(device),
                    },
                )
                preflight = run_bounded(
                    command, cwd=profile.repository, env=environment, timeout=180
                )
            atomic_write_json(
                output / "runtime_selfcheck.json",
                {
                    "returncode": preflight.returncode,
                    "stdout": preflight.stdout,
                    "stderr": preflight.stderr,
                },
            )
            if preflight.returncode:
                raise RuntimeError(
                    "device preflight failed: "
                    + (preflight.stderr or preflight.stdout)[-3000:]
                )
            result = evaluate_submission(
                profile,
                catalog,
                operator,
                fixture,
                output / "official",
                execute=True,
                device=device,
            )
            atomic_write_json(output / "fixture_result.json", result)
            if (
                result.get("status") != "evaluated"
                or result.get("final_passed") is not True
            ):
                raise RuntimeError(
                    "fixture failed official evaluation: " + str(result.get("status"))
                )
            manifest = json.loads(Path(result["evaluation_manifest"]).read_text())
            if not manifest.get("wheel_sha256"):
                raise RuntimeError("fixture produced no identified wheel")
            if require_performance:
                performance = extract_official_performance(result)
                problem = comparable_performance_problem(
                    performance, catalog.get(operator).case_count
                )
                if problem:
                    raise RuntimeError("incomplete fixture performance: " + problem)
                record["performance"] = performance
            if runtime_fingerprint(settings, profile) != fingerprint:
                raise RuntimeError("runtime changed during environment check")
            record.update(
                status="passed",
                fingerprint=fingerprint,
                evaluation_manifest=result["evaluation_manifest"],
            )
        return record
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_write_json(output / "environment_check.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--operator", required=True)
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="physical device passed to the host launcher",
    )
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    try:
        result = check_environment(
            args.config,
            args.operator,
            args.device,
            args.fixture,
            args.output,
            require_performance=not args.correctness_only,
        )
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
