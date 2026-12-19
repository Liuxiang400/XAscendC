"""Framework-owned build/install/import check for a Direct Launch submission.

This file is copied into the temporary submission snapshot before the host or
Docker launcher starts it.  Keeping the check here makes both transports use
the same wheel and registration contract; the launchers only provide the
toolkit environment and the evaluator interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from typing import Any


RESULT_PREFIX = "CANNBENCH_COMPILE_CHECK_RESULT="
BUILD_EXIT = 41
INSTALL_EXIT = 42
IMPORT_EXIT = 43
REGISTRATION_EXIT = 44


def _emit(payload: dict[str, Any], returncode: int) -> int:
    print(RESULT_PREFIX + json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)
    return returncode


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _failure(
    phase: str,
    error: str,
    *,
    exception_chain: str = "",
    stdout: str = "",
    stderr: str = "",
    **extra: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "failed",
        "phase": phase,
        "error": error,
        "exception_chain": exception_chain,
        "stdout": stdout,
        "stderr": stderr,
    }
    payload.update(extra)
    return payload


def _marker(text: str) -> dict[str, Any] | None:
    for line in reversed((text or "").splitlines()):
        if not line.startswith(RESULT_PREFIX):
            continue
        try:
            value = json.loads(line[len(RESULT_PREFIX) :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _probe(args: argparse.Namespace) -> int:
    target = Path(args.install_root).resolve()
    source = Path(args.submission).resolve()
    sys.path[:] = [
        entry
        for entry in sys.path
        if entry and not _inside(Path(entry), source)
    ]
    sys.path.insert(0, str(target))

    phase = "import"
    try:
        import torch
        import torch_npu
        import cann_bench
        from cann_bench import _C
    except BaseException as exc:
        chain = traceback.format_exc()
        return _emit(
            _failure(
                phase,
                f"{type(exc).__name__}: {exc}",
                exception_chain=chain,
            ),
            IMPORT_EXIT,
        )

    package_path = Path(getattr(cann_bench, "__file__", "")).resolve()
    extension_path = Path(getattr(_C, "__file__", "")).resolve()
    if not _inside(package_path, target) or not _inside(extension_path, target):
        return _emit(
            _failure(
                "import",
                "the probe loaded cann_bench or _C outside the isolated wheel install",
                package_path=str(package_path),
                extension_path=str(extension_path),
                install_root=str(target),
            ),
            IMPORT_EXIT,
        )

    phase = "registration"
    try:
        namespace = getattr(torch.ops, "cann_bench")
        getattr(namespace, args.operator)
        python_entry = getattr(cann_bench, args.operator)
        if not callable(python_entry):
            raise TypeError(f"cann_bench.{args.operator} is not callable")
    except BaseException as exc:
        chain = traceback.format_exc()
        return _emit(
            _failure(
                phase,
                f"{type(exc).__name__}: {exc}",
                exception_chain=chain,
                package_path=str(package_path),
                extension_path=str(extension_path),
            ),
            REGISTRATION_EXIT,
        )

    return _emit(
        {
            "status": "passed",
            "phase": "passed",
            "package_path": str(package_path),
            "extension_path": str(extension_path),
            "install_root": str(target),
            "operator": args.operator,
            "python_entry": True,
            "torch_registration": True,
            "torch_version": str(getattr(torch, "__version__", "")),
            "torch_npu_version": str(getattr(torch_npu, "__version__", "")),
        },
        0,
    )


def _check(args: argparse.Namespace) -> int:
    source = Path(args.submission).resolve()
    wheel_dir = source / "dist"
    try:
        build = subprocess.run(
            ["bash", "build.sh"],
            cwd=source,
            env=os.environ.copy(),
            text=True,
            capture_output=True,
        )
    except BaseException as exc:
        return _emit(
            _failure(
                "build",
                f"{type(exc).__name__}: {exc}",
                exception_chain=traceback.format_exc(),
            ),
            BUILD_EXIT,
        )
    if build.returncode != 0:
        return _emit(
            _failure(
                "build",
                f"candidate build exited with status {build.returncode}",
                stdout=build.stdout,
                stderr=build.stderr,
                returncode=build.returncode,
            ),
            BUILD_EXIT,
        )

    wheels = sorted(path for path in wheel_dir.glob("*.whl") if path.is_file())
    if len(wheels) != 1:
        return _emit(
            _failure(
                "build",
                f"expected exactly one wheel under {wheel_dir}, found {len(wheels)}",
                stdout=build.stdout,
                stderr=build.stderr,
                wheel_candidates=[str(path) for path in wheels],
            ),
            BUILD_EXIT,
        )
    wheel = wheels[0]
    wheel_sha256 = _sha256(wheel)

    with tempfile.TemporaryDirectory(prefix="cannbench-compile-install-") as install_dir:
        target = Path(install_dir).resolve()
        try:
            install = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-deps",
                    "--no-index",
                    "--target",
                    str(target),
                    str(wheel),
                ],
                cwd=target.parent,
                env=os.environ.copy(),
                text=True,
                capture_output=True,
            )
        except BaseException as exc:
            return _emit(
                _failure(
                    "install",
                    f"{type(exc).__name__}: {exc}",
                    exception_chain=traceback.format_exc(),
                    wheel=str(wheel),
                    wheel_sha256=wheel_sha256,
                ),
                INSTALL_EXIT,
            )
        if install.returncode != 0:
            return _emit(
                _failure(
                    "install",
                    f"wheel installation exited with status {install.returncode}",
                    stdout=install.stdout,
                    stderr=install.stderr,
                    returncode=install.returncode,
                    wheel=str(wheel),
                    wheel_sha256=wheel_sha256,
                ),
                INSTALL_EXIT,
            )

        probe = subprocess.run(
            [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--probe",
                "--submission",
                str(source),
                "--install-root",
                str(target),
                "--operator",
                args.operator,
            ],
            cwd=target.parent,
            env={
                **os.environ,
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            text=True,
            capture_output=True,
        )
        probe_result = _marker(probe.stdout) or _marker(probe.stderr)
        if probe_result is None:
            return _emit(
                _failure(
                    "import",
                    f"isolated import probe exited with status {probe.returncode} without a result",
                    stdout=probe.stdout,
                    stderr=probe.stderr,
                    returncode=probe.returncode,
                    wheel=str(wheel),
                    wheel_sha256=wheel_sha256,
                ),
                IMPORT_EXIT,
            )
        probe_result.update(
            {
                "wheel": str(wheel),
                "wheel_sha256": wheel_sha256,
                "build_stdout": build.stdout,
                "build_stderr": build.stderr,
                "install_stdout": install.stdout,
                "install_stderr": install.stderr,
                "probe_stdout": probe.stdout,
                "probe_stderr": probe.stderr,
            }
        )
        if probe_result.get("status") != "passed":
            phase = str(probe_result.get("phase") or "import")
            return _emit(
                probe_result,
                {
                    "build": BUILD_EXIT,
                    "install": INSTALL_EXIT,
                    "import": IMPORT_EXIT,
                    "registration": REGISTRATION_EXIT,
                }.get(phase, IMPORT_EXIT),
            )
        return _emit(probe_result, 0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--install-root")
    args = parser.parse_args()
    if args.probe:
        if not args.install_root:
            parser.error("--install-root is required with --probe")
        return _probe(args)
    return _check(args)


if __name__ == "__main__":
    raise SystemExit(main())
