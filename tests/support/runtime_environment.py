from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
from cannbench_adapter.isolated_runtime import IsolatedRuntimeError, python_path


def audit_runtime(root):
    """Reject development installs and previously installed candidate wheels."""
    root = Path(root).resolve(strict=True)
    sites = sorted(set(p.resolve() for p in root.glob("lib/python*/site-packages")))
    if not sites:
        raise IsolatedRuntimeError(f"No site-packages in {root}")
    for site in sites:
        if not site.is_relative_to(root):
            raise IsolatedRuntimeError(f"External site-packages: {site}")
        for path in site.glob("*.egg-link"):
            raise IsolatedRuntimeError(f"Editable installation: {path}")
        for path in site.glob("*.dist-info/direct_url.json"):
            if json.loads(path.read_text()).get("dir_info", {}).get("editable"):
                raise IsolatedRuntimeError(f"Editable installation: {path}")
        for path in site.glob("*.pth"):
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(("import ", "import\t")):
                    # setuptools' standard hook has no project-path dependency.
                    expected = "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = os.environ.get(var, 'local') == 'local'; enabled and __import__('_distutils_hack').add_shim();"
                    if path.name != "distutils-precedence.pth" or line != expected:
                        raise IsolatedRuntimeError(
                            f"Executable .pth requires a clean wheel install: {path}"
                        )
                elif not (site / line).resolve().is_relative_to(root):
                    raise IsolatedRuntimeError(f"External .pth dependency: {path}: {line}")
        if (site / "cann_bench").exists() or list(site.glob("cann_bench-*.dist-info")):
            raise IsolatedRuntimeError(
                f"Historical candidate package cann_bench installed in {site}"
            )
    cfg = root / "pyvenv.cfg"
    if (
        cfg.exists()
        and "include-system-site-packages = true" in cfg.read_text().lower()
    ):
        raise IsolatedRuntimeError("Runtime must not inherit system site-packages")
    result = subprocess.run(
        [
            str(python_path(root)),
            "-I",
            "-c",
            'import json,sys,sysconfig; print(json.dumps(dict(prefix=sys.prefix,base=sys.base_prefix,paths=sys.path,version=sys.version,site=sysconfig.get_path("purelib"))))',
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise IsolatedRuntimeError("Runtime Python failed: " + result.stderr[-2000:])
    info = json.loads(result.stdout)
    for entry in info["paths"]:
        if "site-packages" in entry and not Path(entry).resolve().is_relative_to(root):
            raise IsolatedRuntimeError(f"Runtime imports external packages: {entry}")
    for folder, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(folder) / name
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                if (
                    path.parent == root / "bin"
                    and path.resolve() == python_path(root).resolve()
                ):
                    # Venvs alias their base interpreter as python/python3 and,
                    # on CPython 3.14, as "𝜋thon"; all are the same executable.
                    continue
                raise IsolatedRuntimeError(
                    f"External runtime symlink: {path} -> {path.resolve()}"
                )
    info["sites"] = [str(p) for p in sites]
    return info
