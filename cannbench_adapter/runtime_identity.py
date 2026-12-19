"""Stable, non-secret evaluation identity shared by feedback and official runs."""
from __future__ import annotations
import hashlib
import json
import os
import platform
import shutil
from pathlib import Path
from .config import resolve_launcher
from .isolated_runtime import cached_runtime_fingerprint, runtime_settings


def runtime_identity(profile, device):
    launcher = Path(resolve_launcher(profile))
    python = os.environ.get("ASCEND_EXP_EVAL_PYTHON", "python3")
    executable = Path(shutil.which(python) or python)
    files = {}
    for path in (launcher, launcher.parent / "host_runtime_env.sh", executable):
        if path.is_file():
            st = path.stat()
            files[str(path.resolve())] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
            if path.suffix == ".sh":
                files[str(path.resolve())]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    identity = {
        "host": platform.node(), "device": str(device),
        "image": profile.docker_image, "host_mode": profile.host_mode,
        "files": files,
        "environment": {k: os.environ.get(k, "") for k in (
            "ASCEND_EXP_EVAL_PYTHON", "ASCEND_EXP_CANN_BENCH_REPO",
            "ASCEND_OPP_PATH", "ASCEND_HOME_PATH", "LD_LIBRARY_PATH",
        )},
    }
    settings = runtime_settings()
    if settings is not None:
        identity["isolated_runtime_fingerprint"] = cached_runtime_fingerprint(settings, profile)
    identity["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity
