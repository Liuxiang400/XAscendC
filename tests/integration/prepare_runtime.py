#!/usr/bin/env python3
"""Build integration-test fixtures from a Python environment and CannBench source.

The fixture has its own dependency environment and harness resources so tests
can modify them without affecting the supplied inputs.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path


LANDLOCK_V1_RENAME_SHIM = """# Landlock v1 sandbox shim (kernel < 6.2): cross-directory rename/link
# inside the enforced domain fails with EXDEV (REFER exists only from ABI 2).
# Fall back to copy+delete so build tooling behaves as outside the sandbox;
# every copied byte still obeys the same Landlock read/write rules.
import os as _os
import shutil as _shutil

_rename = _os.rename

def _rename_or_copy(src, dst, *args, **kwargs):
    try:
        return _rename(src, dst, *args, **kwargs)
    except OSError as exc:
        if exc.errno != 18:
            raise
        if _os.path.isdir(src) and not _os.path.islink(src):
            _shutil.copytree(src, dst, symlinks=True)
            _shutil.rmtree(src)
        else:
            _shutil.copy2(src, dst, follow_symlinks=False)
            _os.unlink(src)
        return None

_os.rename = _rename_or_copy
_os.replace = _rename_or_copy
"""

import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cannbench_adapter.isolated_runtime import tree_stamp
from tests.support.runtime_environment import audit_runtime
from scripts.prepare_profiler_harness import (
    enable_framework_trace,
    snapshot_diagnostic_profiler,
)


def prepare(source, harness, destination, profiler_runtime=None):
    source, harness, destination = map(
        lambda p: Path(p).resolve(), (source, harness, destination)
    )
    destination.mkdir(parents=True, exist_ok=False)
    base = destination / "python"
    shutil.copytree(
        source,
        base,
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # Kernel 5.15 Landlock v1 denies cross-directory rename (EXDEV) inside the
    # enforced domain; build tooling (setuptools) relies on it. Install a
    # copy-fallback shim so sandboxed builds behave as outside the sandbox.
    sites = sorted(base.glob("lib/python*/site-packages"))
    if sites:
        (sites[0] / "sitecustomize.py").write_text(LANDLOCK_V1_RENAME_SHIM)
    removed = []
    # cann_bench is the submission package; cann_bench_utils is a dependency.
    for site in set(p.resolve() for p in base.glob("lib/python*/site-packages")):
        if not site.is_relative_to(base):
            raise ValueError(f"External site directory in copied environment: {site}")
        for path in [site / "cann_bench", *site.glob("cann_bench-*.dist-info")]:
            if path.exists():
                removed.append(str(path.relative_to(base)))
                shutil.rmtree(path)
    release = destination / "harness"
    release.mkdir()
    # A release includes complete runtime directories and root resource files,
    # but never development history, reports, examples or candidate artifacts.
    for name in ("src", "scripts", "tasks"):
        shutil.copytree(
            harness / name,
            release / name,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "build", "dist", "*.egg-info"
            ),
        )
    for path in harness.iterdir():
        if (
            path.is_file()
            and not path.name.startswith(".")
            and path.suffix not in (".whl", ".zip", ".log")
        ):
            shutil.copy2(path, release / path.name)
    profiler_patch = enable_framework_trace(
        release / "src/kernel_eval/eval/perf_eval.py"
    )
    diagnostic_profiler = snapshot_diagnostic_profiler(release, profiler_runtime) if profiler_runtime else None
    info = audit_runtime(base)
    record = dict(
        source=str(source),
        harness_source=str(harness),
        removed_candidate_packages=removed,
        python=info,
        runtime_stamp=tree_stamp(base),
        harness_stamp=tree_stamp(release),
        framework_trace_patch=profiler_patch,
        diagnostic_profiler=diagnostic_profiler,
    )
    (destination / "release.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps(
            {
                "evaluation_runtime_root": str(base),
                "evaluation_harness_root": str(release),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-root", required=True, type=Path)
    parser.add_argument("--harness", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--profiler-runtime", type=Path, help="User-provided diagnostic profiler directory")
    args = parser.parse_args()
    prepare(args.python_root, args.harness, args.destination, args.profiler_runtime)
