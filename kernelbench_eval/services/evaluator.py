#!/usr/bin/env python3
"""Classic (non-CannBench) evaluator MCP tool service.

Part of the LLM4AscendC subset stack used by the Kernel-bench controller.
CannBench sessions use ``tool_services/cannbench_evaluator.py`` instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.fsutil import sha256_file as _sha256_file
from kernelbench_eval.configuration import load_suite

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
COMPILER_DIAGNOSTIC = re.compile(r"\S+\.(?:c|cc|cpp|cxx|h|hpp):\d+(?::\d+)?:\s*(?:fatal\s+)?error:.*", re.I)
DIAGNOSTIC_PATTERNS = (
    COMPILER_DIAGNOSTIC,
    re.compile(r"\b(?:[A-Za-z_][\w.]*(?:Error|Exception)):\s*"),
    re.compile(r"\b(?:TIMEOUT after|cannot stat|not generated|undefined reference|No such file or directory)\b", re.I),
    re.compile(r"\b(?:unsupported|invalid|missing)\b", re.I),
    re.compile(r"\bfailed:", re.I),
)


def summarize_result(result: dict, max_lines: int = 12, max_chars: int = 4000) -> str:
    lines = [ANSI_ESCAPE.sub("", line).strip() for line in str(result.get("error", result.get("status", "evaluation failed"))).splitlines() if line.strip()]
    selected, seen = [], set()
    for pattern_index, pattern in enumerate(DIAGNOSTIC_PATTERNS):
        for line in lines:
            normalized = " ".join(line.split())
            match = pattern.search(normalized)
            if not match or (pattern_index == 1 and COMPILER_DIAGNOSTIC.search(normalized)):
                continue
            diagnostic = match.group(0) if pattern_index == 0 else normalized
            if diagnostic not in seen:
                selected.append(diagnostic); seen.add(diagnostic)
            if len(selected) >= max_lines:
                break
        if len(selected) >= max_lines:
            break
    summary = "\n".join(selected or lines[-max_lines:] or ["evaluation failed without diagnostics"])
    return summary if len(summary) <= max_chars else summary[:max_chars - 15].rstrip() + "\n...[truncated]"


def _resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _sha256_tree(root: Path) -> tuple[str, list[dict[str, str]]]:
    """Digest the runtime-critical immutable build inputs deterministically."""

    paths = [root / "model_impl.py"]
    paths.extend(sorted((root / "pybind").glob("custom_ops_lib*")))
    vendor_root = root / "install" / "vendors"
    if vendor_root.is_dir():
        paths.extend(path for path in sorted(vendor_root.rglob("*")) if path.is_file())
    digest = hashlib.sha256()
    entries: list[dict[str, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        value = _sha256_file(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
        entries.append({"path": relative, "sha256": value})
    if not entries:
        raise ValueError("retained build has no model, pybind, or installed custom OPP artifact")
    return digest.hexdigest(), entries


def _new_profile_build_id() -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


def _toolchain_snapshot(python: str, config: dict, device: int, environment: dict[str, str]) -> dict:
    suite = config
    probe = (
        "import json, sys\n"
        "import torch, torch_npu\n"
        f"device={int(device)!r}\n"
        "name = None\n"
        "try: name = torch.npu.get_device_name(device)\n"
        "except Exception: pass\n"
        "print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,"
        "'torch_npu':getattr(torch_npu,'__version__',None),'device_name':name}))\n"
    )
    result = {
        "cann_version": suite["hardware"].get("cann_version"),
        "cann_home": suite["hardware"].get("cann_home"),
        "device": int(device),
    }
    try:
        completed = subprocess.run(
            [str(python), "-c", probe], text=True, capture_output=True,
            timeout=30, env=environment,
        )
        if completed.returncode == 0:
            result.update(json.loads(completed.stdout.splitlines()[-1]))
        else:
            result["probe_error"] = (completed.stderr or completed.stdout)[-1000:]
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        result["probe_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _finalize_profile_build(
    *,
    staging: Path,
    build_id: str,
    op: str,
    artifact: Path,
    manifest_path: Path,
    result: dict,
    python: str,
    config: dict,
    device: int,
    environment: dict[str, str],
) -> Path:
    """Publish an immutable build only after quick correctness succeeds."""

    from kernelbench_eval.eval_core.artifact import parse_op_file

    build_dir = staging / "build" / op
    source_copy = staging / "operator.txt"
    manifest_copy = staging / "eval_manifest.yaml"
    shutil.copy2(artifact, source_copy)
    shutil.copy2(manifest_path, manifest_copy)
    source_fields = parse_op_file(source_copy)
    fields_digest = {
        name: hashlib.sha256(value.encode("utf-8")).hexdigest()
        for name, value in source_fields.items()
    }
    artifact_sha256, artifact_files = _sha256_tree(build_dir)
    source_sha256 = _sha256_file(source_copy)
    manifest_sha256 = _sha256_file(manifest_copy)
    toolchain = _toolchain_snapshot(python, config, device, environment)
    identity = {
        "operator_txt_sha256": source_sha256,
        "eval_manifest_sha256": manifest_sha256,
        "build_artifact_sha256": artifact_sha256,
        "toolchain": toolchain,
    }
    immutable_identity = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    public_result = {
        key: value for key, value in result.items()
        if key not in {"runtime_env", "build_dir"}
    }
    payload = {
        "schema_version": 1,
        "status": "ready",
        "build_id": build_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "operator": op,
        "identity": {**identity, "immutable_identity_sha256": immutable_identity},
        "source_fields_sha256": fields_digest,
        "artifacts": {
            "build_dir": str(build_dir.relative_to(staging)),
            "runtime_env": result.get("runtime_env") or {},
            "critical_files": artifact_files,
        },
        "evaluation": public_result,
        "correctness_passed_cases": [
            {"case_number": index + 1, "case_id": case.get("case"), "gen_time_us": case.get("gen_time_us")}
            for index, case in enumerate(result.get("cases") or [])
            if case.get("passed") is True
        ],
    }
    (staging / "build_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    final = staging.parent / build_id
    if final.exists():
        raise FileExistsError(f"profile build already exists: {final}")
    os.replace(staging, final)
    return final


def evaluate(workspace: Path, op: str, phase: str, device: int = 0, config_path: Path | None = None):
    from kernelbench_eval.services.environment import build_eval_subprocess_env
    from tool_services.resource_cleanup import sweep_orphan_evaluation_dirs
    from kernelbench_eval.submission_format import validate_submission

    config = load_suite(config_path)
    artifact = workspace / "submission" / "operator.txt"
    format_result = validate_submission(artifact)
    if not format_result["valid"]:
        return {"compile_success": False, "passed": False, "status": "FAIL", "stage": "submission_format", "score": 0.0, "message": format_result["message"]}
    suite = config
    eval_root = _resolve_project_path(suite["evaluation_root"])
    python = os.environ.get("ASCENDC_EVAL_PYTHON") or suite.get("eval_python") or sys.executable
    cann_home = suite["hardware"]["cann_home"]
    base = ROOT / "artifacts" / "evaluations" / phase / op
    base.mkdir(parents=True, exist_ok=True)
    profile_builds = ROOT / "artifacts" / "profiles" / "legacy" / op / "builds"
    build_id = _new_profile_build_id()
    staging: Path | None = profile_builds / f".{build_id}.tmp"
    profile_build_error = None
    try:
        staging.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        # Profiling is a sidecar: inability to retain a diagnostic artifact
        # must not change a score-bearing quick evaluation result.
        staging = None
        profile_build_error = f"could not initialize profile build retention: {type(exc).__name__}: {exc}"
    sweep_orphan_evaluation_dirs()
    temp_parent = Path(os.environ.get("TMPDIR", "/tmp"))
    try:
        temp_parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        temp_parent = base
    try:
        with tempfile.TemporaryDirectory(prefix=f"{op}-", dir=str(temp_parent)) as temporary:
            temporary = Path(temporary)
            inputs = temporary / "ops"; inputs.mkdir(); shutil.copy2(artifact, inputs / f"{op}.txt")
            output = temporary / "report"
            build = (staging / "build") if staging is not None else (temporary / "build")
            started = time.time(); log_path = base / f"{int(started)}.eval.log"
            command = [str(python), str(eval_root / "eval_ops.py"), "--input-dir", str(inputs), "--manifest-dir", str(ROOT / "kernelbench_eval" / "eval_manifests"), "--build-root", str(build), "--output", str(output), "--ops", op, "--mode", "quick", "--devices", str(device), "--warmup", "0", "--repeat", "1", "--cann-home", cann_home]
            if staging is not None:
                command.append("--keep-build")
            environment = build_eval_subprocess_env(config)
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.run(command, cwd=eval_root, text=True, stdout=log, stderr=subprocess.STDOUT, env=environment)
            latest = output / "latest.json"
            report = json.loads(latest.read_text(encoding="utf-8")) if latest.exists() else {}
            result = (report.get("results") or [{}])[0]
            if not result and process.returncode:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
                result = {"status": "FAIL", "passed": False, "stage": "script", "error": tail}
            stage = result.get("stage", "")
            compile_success = stage not in ("submission", "script", "manifest", "build", "pybind") and bool(result)
            persisted = base / f"{int(started)}.json"
            persisted.write_text(json.dumps({"command": command, "returncode": process.returncode, "elapsed_s": time.time() - started, "result": result, "log": str(log_path)}, indent=2) + "\n", encoding="utf-8")
            try:
                raw = log_path.read_bytes()
                if len(raw) > 200_000:
                    log_path.write_bytes(raw[-200_000:])
            except OSError:
                pass
            response = {"compile_success": compile_success, "passed": result.get("passed", False), "status": result.get("status", "FAIL"), "stage": stage, "score": result.get("passed_cases", 0) / max(1, result.get("case_count", 1)), "message": summarize_result(result), "report": str(persisted)}
            if bool(result.get("passed")) and staging is not None:
                try:
                    final = _finalize_profile_build(
                        staging=staging,
                        build_id=build_id,
                        op=op,
                        artifact=artifact,
                        manifest_path=ROOT / "kernelbench_eval" / "eval_manifests" / f"{op}.yaml",
                        result=result,
                        python=str(python),
                        config=config,
                        device=device,
                        environment=environment,
                    )
                    response["profile_build"] = {"id": build_id, "path": str(final)}
                    staging = None
                except Exception as exc:
                    profile_build_error = f"could not publish immutable profile build: {type(exc).__name__}: {exc}"
            if profile_build_error:
                response["profile_build_error"] = profile_build_error
            return response
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True); parser.add_argument("--op", required=True)
    parser.add_argument("--phase", default="interactive"); parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--config", type=Path, default=None); parser.add_argument("--mcp", action="store_true")
    args = parser.parse_args()
    if not args.mcp:
        print(json.dumps(evaluate(args.workspace, args.op, args.phase, args.device, args.config))); return
    from tool_services.stdio_mcp import StdioMCP
    tools = [{"name": "evaluate_operator", "description": "Build and evaluate submission/operator.txt.", "inputSchema": {"type": "object", "properties": {}}}]
    StdioMCP("ascendc-evaluator", tools, lambda _name, _values: evaluate(args.workspace, args.op, "interactive", args.device, args.config)).run()


if __name__ == "__main__":
    main()
