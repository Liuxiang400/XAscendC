#!/usr/bin/env python3
"""Cleanup helpers to keep peak RAM/disk bounded across Claude sessions."""

from __future__ import annotations

import os
import shutil
import signal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_HEAVY_DIR_NAMES = frozenset({
    "build",
    "build_out",
    "op_project",
    "roundtrip",
    "__pycache__",
    ".cache",
    "CMakeFiles",
})


def prune_workspace_heavy_dirs(workspace: Path) -> list[str]:
    """Remove agent-created build trees; keep submission/ and light source drafts."""
    removed: list[str] = []
    if not workspace.is_dir():
        return removed
    for child in list(workspace.iterdir()):
        if child.name == "submission":
            continue
        remove = False
        if child.is_dir():
            if child.name in _HEAVY_DIR_NAMES:
                remove = True
            elif child.name.endswith("Custom") or child.name.endswith("_custom"):
                remove = True
            elif (child / "build_out").is_dir() or (child / "CMakeLists.txt").is_file():
                remove = True
        elif child.suffix == ".run":
            remove = True
        if remove:
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed.append(child.name)
            except OSError:
                pass
    for path in sorted(workspace.rglob("*"), reverse=True):
        if not path.is_dir() or path.name == "submission" or "submission" in path.parts:
            continue
        if path.name in _HEAVY_DIR_NAMES:
            shutil.rmtree(path, ignore_errors=True)
            try:
                removed.append(str(path.relative_to(workspace)))
            except ValueError:
                pass
    return removed


def sweep_orphan_evaluation_dirs(evaluations_root: Path | None = None) -> list[str]:
    """
    Remove leftover TemporaryDirectory trees under artifacts/evaluations.

    tempfile.TemporaryDirectory(prefix=f'{op}-', dir=base) creates dirs like
    softplus-euxakjul/. Keep timestamped summary JSON files.
    """
    root = evaluations_root or (ROOT / "artifacts" / "evaluations")
    removed: list[str] = []
    if not root.is_dir():
        return removed
    for phase_dir in root.iterdir():
        if not phase_dir.is_dir():
            continue
        for op_dir in phase_dir.iterdir():
            if not op_dir.is_dir():
                continue
            prefix = f"{op_dir.name}-"
            for child in list(op_dir.iterdir()):
                if child.is_dir() and child.name.startswith(prefix):
                    shutil.rmtree(child, ignore_errors=True)
                    removed.append(str(child.relative_to(root)))
    return removed


def kill_process_group(pid: int | None, sig: int = signal.SIGTERM) -> None:
    if not pid:
        return
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass
