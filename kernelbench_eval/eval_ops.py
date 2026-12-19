#!/usr/bin/env python3
"""Evaluate six-part CANN custom-op artifacts."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval_core import __version__
from eval_core.config import (
    ToolConfig,
    env_int,
    env_path,
    env_value,
    make_tool_config,
    tool_environment,
)
from eval_core.evaluator import evaluate_one


ROOT = Path(__file__).resolve().parent


def git_revision(path: Path) -> str | None:
    git = shutil.which("git")
    if not git:
        return None
    try:
        return subprocess.check_output(
            [git, "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def collect_environment(
    devices: list[int],
    tools: ToolConfig,
    benchmark_root: Path,
) -> dict[str, Any]:
    env: dict[str, Any] = {
        "platform": platform.platform(),
        "cann_home": str(tools.cann_home),
        "ascend_install_path": str(tools.ascend_install_path),
        "msopgen_path": tools.msopgen,
        "cmake_path": tools.cmake,
        "cxx_path": tools.cxx,
        "bash_path": tools.bash,
        "python_executable": tools.python,
        "build_jobs": tools.build_jobs,
        "cann_bench_commit": git_revision(benchmark_root),
        "devices": devices,
    }
    python_probe = (
        "import json, sys, torch, torch_npu, pybind11, yaml\n"
        f"devices = {devices!r}\n"
        "print(json.dumps({"
        "'python': sys.version.split()[0],"
        "'torch': torch.__version__,"
        "'torch_npu': torch_npu.__version__,"
        "'pybind11': pybind11.__version__,"
        "'pyyaml': yaml.__version__,"
        "'npu_available': bool(torch.npu.is_available()),"
        "'device_names': {str(i): torch.npu.get_device_name(i) for i in devices}"
        "}))"
    )
    try:
        probe = subprocess.run(
            [tools.python, "-c", python_probe],
            capture_output=True,
            text=True,
            timeout=30,
            env=tool_environment(tools),
        )
        if probe.returncode:
            raise RuntimeError(probe.stderr.strip())
        env.update(json.loads(probe.stdout.splitlines()[-1]))
    except Exception as exc:
        env["npu_error"] = f"{type(exc).__name__}: {exc}"
    try:
        result = subprocess.run(
            [tools.msopgen, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            env=tool_environment(tools),
        )
        env["msopgen"] = (result.stdout or result.stderr).strip()
    except Exception:
        env["msopgen"] = None
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and evaluate six-part CANN custom-op .txt artifacts."
    )
    parser.add_argument(
        "--input-dir", type=Path,
        default=env_path("EVAL_OPS_INPUT_DIR", ROOT / "ops"),
    )
    parser.add_argument(
        "--manifest-dir", type=Path,
        default=env_path("EVAL_OPS_MANIFEST_DIR", ROOT / "manifests"),
    )
    parser.add_argument(
        "--mode", choices=("quick",),
        default=env_value("EVAL_OPS_MODE", "quick"),
    )
    parser.add_argument(
        "--benchmark-root", type=Path,
        default=env_path("EVAL_OPS_BENCHMARK_ROOT", ROOT / "thirdparty/cann-bench"),
    )
    parser.add_argument(
        "--cann-bench-src", type=Path,
        default=Path(value).expanduser() if (value := env_value("EVAL_OPS_CANN_BENCH_SRC")) else None,
        help="CANN-Bench Python source root; default: <benchmark-root>/src",
    )
    parser.add_argument(
        "--include-dir", type=Path,
        default=env_path("EVAL_OPS_INCLUDE_DIR", ROOT / "include"),
    )
    parser.add_argument(
        "--utility-dir", type=Path,
        default=env_path("EVAL_OPS_UTILITY_DIR", ROOT / "vendor"),
        help="directory containing cann_correctness.py, profiler.py, and l2_cache_clear.py",
    )
    parser.add_argument(
        "--ops", default=env_value("EVAL_OPS_OPS"),
        help="comma-separated artifact stems; default: all",
    )
    parser.add_argument(
        "--devices", default=env_value("EVAL_OPS_DEVICES", "0"),
        help="comma-separated NPU device IDs",
    )
    parser.add_argument("--warmup", type=int, default=env_int("EVAL_OPS_WARMUP", 5))
    parser.add_argument("--repeat", type=int, default=env_int("EVAL_OPS_REPEAT", 50))
    parser.add_argument(
        "--compute-unit", default=env_value("EVAL_OPS_COMPUTE_UNIT", "ascend910b")
    )
    parser.add_argument(
        "--build-root", type=Path,
        default=env_path("EVAL_OPS_BUILD_ROOT", ROOT / "build"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=env_path("EVAL_OPS_OUTPUT_DIR", ROOT / "reports"),
    )
    parser.add_argument(
        "--cann-home", type=Path,
        default=Path(value).expanduser() if (value := env_value("EVAL_OPS_CANN_HOME")) else None,
        help="CANN Toolkit root; also accepts ASCEND_HOME_PATH/ASCEND_TOOLKIT_HOME",
    )
    parser.add_argument(
        "--ascend-install-path", type=Path,
        default=(
            Path(value).expanduser()
            if (value := env_value("EVAL_OPS_ASCEND_INSTALL_PATH"))
            else None
        ),
        help="ASCEND_INSTALL_PATH value; default: existing environment or CANN home",
    )
    parser.add_argument("--msopgen", default=env_value("EVAL_OPS_MSOPGEN"))
    parser.add_argument("--cmake", default=env_value("EVAL_OPS_CMAKE", "cmake"))
    parser.add_argument(
        "--cxx", default=env_value("EVAL_OPS_CXX", env_value("CXX", "g++"))
    )
    parser.add_argument("--bash", default=env_value("EVAL_OPS_BASH", "bash"))
    parser.add_argument(
        "--python", default=env_value("EVAL_OPS_PYTHON", sys.executable),
        help="Python executable used for build inspection and isolated workers",
    )
    parser.add_argument(
        "--build-jobs", type=int,
        default=env_int("EVAL_OPS_BUILD_JOBS", min(os.cpu_count() or 1, 16)),
    )
    parser.add_argument(
        "--keep-build",
        action=argparse.BooleanOptionalAction,
        default=env_value("EVAL_OPS_KEEP_BUILD", "0").lower() in ("1", "true", "yes"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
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
        raise SystemExit(str(exc)) from exc
    cann_bench_src = (
        args.cann_bench_src or (args.benchmark_root / "src")
    ).expanduser().resolve()
    devices = [int(value.strip()) for value in args.devices.split(",") if value.strip()]
    if not devices:
        raise SystemExit("--devices must contain at least one device ID")
    op_files = sorted(args.input_dir.resolve().glob("*.txt"))
    if args.ops:
        selected = {value.strip() for value in args.ops.split(",") if value.strip()}
        found = {path.stem for path in op_files}
        missing = sorted(selected - found)
        if missing:
            raise SystemExit(f"unknown operators: {', '.join(missing)}")
        op_files = [path for path in op_files if path.stem in selected]
    if not op_files:
        raise SystemExit(f"no .txt artifacts found in {args.input_dir}")
    if args.warmup < 0 or args.repeat <= 0:
        raise SystemExit("--warmup must be >= 0 and --repeat must be > 0")

    args.build_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_dir = args.output / timestamp
    report_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(
        f"eval-ops {__version__}: {len(op_files)} operators, mode={args.mode}, "
        f"devices={devices}, warmup={args.warmup}, repeat={args.repeat}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(len(devices), len(op_files))) as pool:
        futures = {}
        for index, op_file in enumerate(op_files):
            device = devices[index % len(devices)]
            future = pool.submit(
                evaluate_one,
                op_file=op_file,
                root=ROOT,
                build_root=args.build_root.resolve(),
                manifest_root=args.manifest_dir.resolve(),
                benchmark_root=args.benchmark_root.resolve(),
                cann_bench_src=cann_bench_src,
                include_dir=args.include_dir.resolve(),
                utility_dir=args.utility_dir.resolve(),
                tools=tools,
                mode=args.mode,
                device=device,
                compute_unit=args.compute_unit,
                warmup=args.warmup,
                repeat=args.repeat,
                keep_build=args.keep_build,
            )
            futures[future] = op_file.stem
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["op"])

    stats = {
        "total": len(results),
        "passed": sum(item.get("status") == "PASS" for item in results),
        "failed": sum(item.get("status") == "FAIL" for item in results),
        "unaligned": sum(item.get("status") == "UNALIGNED" for item in results),
    }
    report = {
        "schema_version": 1,
        "tool": "eval-ops",
        "tool_version": __version__,
        "mode": args.mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": time.time() - started,
        "environment": collect_environment(devices, tools, args.benchmark_root.resolve()),
        "settings": {
            "input_dir": str(args.input_dir.resolve()),
            "manifest_dir": str(args.manifest_dir.resolve()),
            "benchmark_root": str(args.benchmark_root.resolve()),
            "cann_bench_src": str(cann_bench_src),
            "include_dir": str(args.include_dir.resolve()),
            "utility_dir": str(args.utility_dir.resolve()),
            "build_root": str(args.build_root.resolve()),
            "output_dir": str(args.output.resolve()),
            "cann_home": str(tools.cann_home),
            "ascend_install_path": str(tools.ascend_install_path),
            "msopgen": tools.msopgen,
            "cmake": tools.cmake,
            "cxx": tools.cxx,
            "bash": tools.bash,
            "python": tools.python,
            "build_jobs": tools.build_jobs,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "compute_unit": args.compute_unit,
        },
        "stats": stats,
        "results": results,
    }
    report_path = report_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    latest_path = args.output / "latest.json"
    latest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'Operator':<32} {'Status':<12} {'Cases':<10} {'Speedup':<10} Stage")
    for item in results:
        cases = (
            f"{item.get('passed_cases', 0)}/{item.get('case_count', 0)}"
            if "case_count" in item else "-"
        )
        speedup = f"{item['speedup']:.3f}x" if item.get("speedup") else "-"
        print(f"{item['op']:<32} {item['status']:<12} {cases:<10} "
              f"{speedup:<10} {item.get('stage', '-')}")
        if item.get("error"):
            print(f"  {item['error'].splitlines()[0]}")
    print(f"\nSummary: {stats}; report={report_path}")
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
