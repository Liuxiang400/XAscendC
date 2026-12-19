#!/usr/bin/env python3
"""Create a separate harness release with CPU/NPU correlation data enabled."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

CPU = "torch_npu.profiler.ProfilerActivity.CPU"
NPU = "torch_npu.profiler.ProfilerActivity.NPU"


def enable_framework_trace(path: Path) -> dict:
    """Add CPU collection to NPU profile contexts without rewriting other code."""
    before = path.read_bytes()
    source = before.decode("utf-8")
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    insertions = []
    contexts = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != "torch_npu.profiler.profile":
            continue
        activities = next((kw.value for kw in node.keywords if kw.arg == "activities"), None)
        if not isinstance(activities, ast.List):
            raise ValueError("Profiler activities must be an explicit list")
        names = [ast.unparse(value) for value in activities.elts]
        if NPU not in names:
            continue
        contexts += 1
        if CPU in names:
            continue
        if activities.lineno == activities.end_lineno:
            raise ValueError("Expected a multiline profiler activities list")
        npu = activities.elts[names.index(NPU)]
        indent = lines[npu.lineno - 1][:npu.col_offset]
        insertions.append((npu.lineno - 1, indent + CPU + ",\n"))
    if not contexts:
        raise ValueError("No NPU profiler contexts found")
    for index, line in sorted(insertions, reverse=True):
        lines.insert(index, line)
    after = "".join(lines).encode("utf-8")
    ast.parse(after)
    path.write_bytes(after)
    return {"path": str(path), "contexts": contexts, "patched_contexts": len(insertions),
            "before_sha256": hashlib.sha256(before).hexdigest(),
            "after_sha256": hashlib.sha256(after).hexdigest()}


def snapshot_diagnostic_profiler(harness: Path, runtime: Path) -> dict:
    """Pin the diagnostic package alongside the evaluation harness."""
    destination = harness / "src/kernel_eval/profiler"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(runtime, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    collector = destination / "collector.py"
    before = collector.read_bytes()
    old = ('            activities = [torch_npu.profiler.ProfilerActivity.NPU]\n'
           '            if name == "pipe":\n'
           '                activities.insert(0, torch_npu.profiler.ProfilerActivity.CPU)\n')
    new = ('            activities = [torch_npu.profiler.ProfilerActivity.CPU,\n'
           '                          torch_npu.profiler.ProfilerActivity.NPU]\n')
    source = before.decode("utf-8")
    if source.count(old) != 1:
        raise ValueError("Expected the pinned diagnostic collector's activity selection")
    after = source.replace(old, new).encode("utf-8")
    ast.parse(after)
    collector.write_bytes(after)
    return {"source": str(runtime.resolve()), "path": str(destination),
            "collector_before_sha256": hashlib.sha256(before).hexdigest(),
            "collector_after_sha256": hashlib.sha256(after).hexdigest()}


def prepare(harness: Path, destination: Path, profiler_runtime: Path | None = None) -> dict:
    harness, destination = harness.resolve(), destination.resolve()
    shutil.copytree(harness, destination,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    patch = enable_framework_trace(destination / "src/kernel_eval/eval/perf_eval.py")
    record = {"harness_source": str(harness), "evaluation_harness_root": str(destination),
              "framework_trace_patch": patch}
    if profiler_runtime is not None:
        record["diagnostic_profiler"] = snapshot_diagnostic_profiler(destination, profiler_runtime)
    (destination / "profiler_release.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--profiler-runtime", type=Path, help="User-provided profiler package directory; omit to disable diagnostic profiling")
    args = parser.parse_args()
    print(json.dumps(prepare(args.harness, args.destination, args.profiler_runtime), indent=2))
