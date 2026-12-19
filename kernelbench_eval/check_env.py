#!/usr/bin/env python3
"""Check configurable external prerequisites without changing the environment."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from eval_core.config import (
    env_int,
    env_path,
    env_value,
    make_tool_config,
    tool_environment,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check bundled quick evaluator prerequisites.")
    parser.add_argument(
        "--cann-home", type=Path,
        default=Path(value).expanduser() if (value := env_value("EVAL_OPS_CANN_HOME")) else None,
    )
    parser.add_argument(
        "--ascend-install-path", type=Path,
        default=(
            Path(value).expanduser()
            if (value := env_value("EVAL_OPS_ASCEND_INSTALL_PATH"))
            else None
        ),
    )
    parser.add_argument("--msopgen", default=env_value("EVAL_OPS_MSOPGEN"))
    parser.add_argument("--cmake", default=env_value("EVAL_OPS_CMAKE", "cmake"))
    parser.add_argument(
        "--cxx", default=env_value("EVAL_OPS_CXX", env_value("CXX", "g++"))
    )
    parser.add_argument("--bash", default=env_value("EVAL_OPS_BASH", "bash"))
    parser.add_argument(
        "--python", default=env_value("EVAL_OPS_PYTHON", sys.executable)
    )
    parser.add_argument(
        "--build-jobs", type=int,
        default=env_int("EVAL_OPS_BUILD_JOBS", min(os.cpu_count() or 1, 16)),
    )
    parser.add_argument(
        "--input-dir", type=Path,
        default=env_path("EVAL_OPS_INPUT_DIR", ROOT / "ops"),
    )
    parser.add_argument(
        "--manifest-dir", type=Path,
        default=env_path("EVAL_OPS_MANIFEST_DIR", ROOT.parent / "kernelbench_eval/eval_manifests"),
    )
    parser.add_argument(
        "--include-dir", type=Path,
        default=env_path("EVAL_OPS_INCLUDE_DIR", ROOT / "include"),
    )
    parser.add_argument(
        "--utility-dir", type=Path,
        default=env_path("EVAL_OPS_UTILITY_DIR", ROOT / "vendor"),
    )
    return parser.parse_args()


def command_exists(command: str) -> bool:
    path = Path(command)
    return path.is_file() if path.is_absolute() else shutil.which(command) is not None


def main() -> int:
    args = parse_args()
    failures: list[str] = []
    try:
        tools = make_tool_config(
            cann_home=args.cann_home,
            ascend_install_path=args.ascend_install_path,
            msopgen=args.msopgen,
            cmake=args.cmake,
            cxx=args.cxx,
            bash=args.bash,
            python=args.python,
            build_jobs=args.build_jobs,
        )
    except ValueError as exc:
        print(f"CANN/tool configuration: FAILED: {exc}")
        return 1

    print("Resolved configuration:")
    resolved = {
        "python": tools.python,
        "cann_home": str(tools.cann_home),
        "ascend_install_path": str(tools.ascend_install_path),
        "msopgen": tools.msopgen,
        "cmake": tools.cmake,
        "cxx": tools.cxx,
        "bash": tools.bash,
        "build_jobs": tools.build_jobs,
        "input_dir": str(args.input_dir.expanduser().resolve()),
        "manifest_dir": str(args.manifest_dir.expanduser().resolve()),
        "include_dir": str(args.include_dir.expanduser().resolve()),
        "utility_dir": str(args.utility_dir.expanduser().resolve()),
    }
    print(json.dumps(resolved, indent=2))

    for label, command in (
        ("python", tools.python),
        ("msopgen", tools.msopgen),
        ("cmake", tools.cmake),
        ("cxx", tools.cxx),
        ("bash", tools.bash),
    ):
        if not command_exists(command):
            failures.append(f"{label} command not found: {command}")

    for label, path in (
        ("CANN home", tools.cann_home),
        ("manifest directory", args.manifest_dir),
        ("include directory", args.include_dir),
        ("utility directory", args.utility_dir),
    ):
        if not path.expanduser().exists():
            failures.append(f"{label} not found: {path}")

    required_utility_files = (
        args.utility_dir / "cann_correctness.py",
        args.utility_dir / "profiler.py",
        args.utility_dir / "l2_cache_clear.py",
    )
    for path in required_utility_files:
        if not path.expanduser().is_file():
            failures.append(f"evaluation utility not found: {path}")

    import_check = (
        "import json, torch, torch_npu, pybind11, yaml\n"
        "print(json.dumps({"
        "'python': __import__('sys').version.split()[0],"
        "'torch': torch.__version__,"
        "'torch_npu': torch_npu.__version__,"
        "'pybind11': pybind11.__version__,"
        "'pyyaml': yaml.__version__,"
        "'npu_available': bool(torch.npu.is_available())"
        "}))"
    )
    if command_exists(tools.python):
        proc = subprocess.run(
            [tools.python, "-c", import_check],
            capture_output=True,
            text=True,
            env=tool_environment(tools),
        )
        if proc.returncode:
            failures.append(f"Python dependency check failed: {proc.stderr.strip()}")
        else:
            details = json.loads(proc.stdout.splitlines()[-1])
            print("Python environment:")
            print(json.dumps(details, indent=2))
            if not details["npu_available"]:
                failures.append("NPU unavailable in configured Python environment")

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print("-", failure)
        return 1
    print("\nEnvironment OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
