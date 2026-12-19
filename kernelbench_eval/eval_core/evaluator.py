"""Per-operator orchestration."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from .artifact import get_project_spec, parse_op_file, source_sha256
from .builder import build_cann_custom_op, build_pybind_module, runtime_env
from .command import last_error, run_cmd
from .config import ToolConfig
from .discovery import find_problem
from .manifest import load_manifest


def evaluate_one(
    *,
    op_file: Path,
    root: Path,
    build_root: Path,
    manifest_root: Path,
    benchmark_root: Path,
    cann_bench_src: Path,
    include_dir: Path,
    utility_dir: Path,
    tools: ToolConfig,
    mode: str,
    device: int,
    compute_unit: str,
    warmup: int,
    repeat: int,
    keep_build: bool,
) -> dict[str, Any]:
    name = op_file.stem
    print(f"\n{'=' * 72}\nEvaluating {name} in {mode} mode on NPU {device}\n{'=' * 72}", flush=True)
    build_dir = build_root / name
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    base = {
        "op": name,
        "mode": mode,
        "device": device,
        "source_sha256": source_sha256(op_file),
    }
    try:
        sources = parse_op_file(op_file)
        project_spec = get_project_spec(sources["project_json_src"])
        manifest_path = manifest_root / f"{name}.yaml"
        manifest = load_manifest(manifest_path) if manifest_path.exists() else None
        if mode == "quick" and manifest is None:
            return {**base, "status": "FAIL", "passed": False, "stage": "manifest",
                    "error": f"missing manifest: {manifest_path}"}
        problem_dir = None
        if mode == "aligned":
            problem_dir = find_problem(benchmark_root, name, manifest)
            if problem_dir is None:
                return {**base, "status": "UNALIGNED", "passed": None,
                        "stage": "benchmark", "error": "matching CANN-Bench task not found"}

        opp_vendor_dir, error = build_cann_custom_op(
            sources, build_dir, compute_unit, tools
        )
        if opp_vendor_dir is None:
            return {**base, "status": "FAIL", "passed": False, "stage": "build", "error": error}
        so_path, error = build_pybind_module(
            sources, build_dir, opp_vendor_dir, include_dir, tools
        )
        if so_path is None:
            return {**base, "status": "FAIL", "passed": False, "stage": "pybind", "error": error}

        payload = {
            "mode": mode,
            "name": name,
            "device": device,
            "warmup": warmup,
            "repeat": repeat,
            "so_dir": str(so_path.parent),
            "model_path": str(build_dir / "model_impl.py"),
            "manifest_path": str(manifest_path) if manifest else None,
            "problem_dir": str(problem_dir) if problem_dir else None,
            "cann_bench_src": str(cann_bench_src),
            "utility_dir": str(utility_dir),
            "profile_dir": str(build_dir / "profiles"),
            "op_type": project_spec["op"],
        }
        payload_path = build_dir / "payload.json"
        payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        env = runtime_env(opp_vendor_dir, tools)
        python_paths = [str(root), os.environ.get("PYTHONPATH", "")]
        env["PYTHONPATH"] = os.pathsep.join(value for value in python_paths if value)
        retained_artifact = {}
        if keep_build:
            # The caller owns this unique build directory.  Returning only the
            # runtime values required for loading the generated OPP makes it
            # possible for a later, non-scoring profiler process to use the
            # exact same artifacts without recompiling them.
            retained_artifact = {
                "build_dir": str(build_dir),
                "runtime_env": {
                    key: env[key]
                    for key in ("ASCEND_HOME_PATH", "ASCEND_INSTALL_PATH", "ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH")
                    if key in env
                },
            }
        rc, stdout, stderr = run_cmd(
            [tools.python, "-m", "eval_core.worker", str(payload_path)],
            cwd=root,
            env=env,
            timeout=max(600, 300 * max(1, len((manifest or {}).get("cases", [])))),
        )
        marker = "EVAL_OP_RESULT="
        for line in reversed(stdout.splitlines()):
            if line.startswith(marker):
                result = json.loads(line[len(marker):])
                return {**base, **retained_artifact, **result}
        return {**base, **retained_artifact, "status": "FAIL", "passed": False, "stage": "runtime",
                "error": f"worker failed rc={rc}:\n{last_error(stdout, stderr)}"}
    except Exception as exc:
        return {**base, "status": "FAIL", "passed": False, "stage": "script",
                "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if not keep_build and build_dir.exists():
            shutil.rmtree(build_dir)
