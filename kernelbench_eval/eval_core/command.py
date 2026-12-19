"""Subprocess helpers with useful stage diagnostics."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Mapping, Sequence


def run_cmd(
    cmd: Sequence[str],
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: int = 300,
) -> tuple[int, str, str]:
    display = [
        f"<inline-code:{len(str(part))} chars>" if len(str(part)) > 200 else str(part)
        for part in cmd
    ]
    print("  [CMD]", " ".join(display), flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    try:
        proc = subprocess.run(
            [str(part) for part in cmd],
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        return -1, exc.stdout or "", f"TIMEOUT after {timeout}s"


def last_error(stdout: str, stderr: str, limit: int = 8000) -> str:
    text = "\n".join(part for part in (stdout, stderr) if part).strip()
    return text[-limit:] if text else "command failed without output"
