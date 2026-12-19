#!/usr/bin/env python3
"""Run the pinned CannBench profiler package against a host checkout.

``kernel_eval`` itself comes from the checkout (it is not bundled), while the
``profiler`` must be provided independently by the user. Set
ASCEND_EXP_DIAGNOSTIC_PROFILER_ROOT to the parent kernel_eval directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get("ASCEND_EXP_DIAGNOSTIC_PROFILER_ROOT", "")) if os.environ.get("ASCEND_EXP_DIAGNOSTIC_PROFILER_ROOT") else None
REPOSITORY = Path(
    os.environ.get("ASCEND_EXP_CANN_BENCH_REPO", ROOT.parent / "cann-bench")
).expanduser().resolve()
if os.environ.get("ASCEND_EXP_ISOLATED_RUNTIME") == "1":
    RUNTIME = REPOSITORY / "src/kernel_eval"
    if not (RUNTIME / "profiler/runtime.py").is_file():
        raise RuntimeError("Harness has no diagnostic profiler; prepare its src/kernel_eval/profiler package")

if RUNTIME is None or not (RUNTIME / "profiler/runtime.py").is_file():
    raise RuntimeError("Diagnostic profiler unavailable: set ASCEND_EXP_DIAGNOSTIC_PROFILER_ROOT to a user-provided kernel_eval directory containing profiler/runtime.py")

sys.path.insert(0, str(REPOSITORY / "src"))

import kernel_eval  # noqa: E402

# The user-provided copy wins on purpose: appending would let a checkout that ships
# its own kernel_eval/profiler silently replace the profiler the container
# backends run.
runtime_path = str(RUNTIME)
if runtime_path not in kernel_eval.__path__:
    kernel_eval.__path__.insert(0, runtime_path)

from kernel_eval.profiler.runtime import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
