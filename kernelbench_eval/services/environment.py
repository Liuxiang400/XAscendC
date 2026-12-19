from __future__ import annotations

import os
import subprocess
from pathlib import Path

from kernelbench_eval.configuration import load_suite

BUILD_PYTHON_CANDIDATES = ("/usr/local/python3.11.13/bin", "/usr/local/bin")


def _parse_exports(environment: dict[str, str], text: str) -> None:
    for line in text.splitlines():
        prefix = "declare -x " if line.startswith("declare -x ") else "export " if line.startswith("export ") else None
        if not prefix or "=" not in line:
            continue
        key, _, value = line[len(prefix):].partition("=")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        environment[key] = value


def _prepend_build_python(environment: dict[str, str]) -> None:
    explicit = environment.get("ASCEND_PYTHON_EXECUTABLE", "").strip()
    if explicit and Path(explicit).is_file():
        environment["PATH"] = f"{Path(explicit).parent}:{environment.get('PATH', '')}"
        return
    for directory in BUILD_PYTHON_CANDIDATES:
        python = Path(directory) / "python3"
        if not python.is_file():
            continue
        try:
            version = subprocess.check_output(
                [str(python), "-c", "import sys; print(sys.version_info[:2])"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).replace(" ", "").strip()
        except (OSError, subprocess.CalledProcessError):
            continue
        if version == "(3,11)":
            environment["ASCEND_PYTHON_EXECUTABLE"] = str(python)
            environment["PATH"] = f"{directory}:{environment.get('PATH', '')}"
            return


def _strip_conda_pythonpath(environment: dict[str, str]) -> None:
    parts = [
        part for part in environment.get("PYTHONPATH", "").split(":")
        if part and "miniconda" not in part and "/conda/" not in part and "envs/" not in part
    ]
    environment["PYTHONPATH"] = ":".join(parts)


def build_eval_subprocess_env(config: dict | None = None) -> dict[str, str]:
    config = config or load_suite()
    environment = os.environ.copy()
    cann_home = Path(config["hardware"]["cann_home"]).resolve()
    set_env = cann_home / "set_env.sh"
    if not set_env.is_file():
        set_env = Path("/usr/local/Ascend/ascend-toolkit/set_env.sh")
    if set_env.is_file():
        try:
            exports = subprocess.check_output(
                ["bash", "-c", f"source '{set_env}' >/dev/null 2>&1 && export -p"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            _parse_exports(environment, exports)
        except (OSError, subprocess.CalledProcessError):
            pass
    environment["ASCEND_HOME_PATH"] = str(cann_home)
    environment.setdefault("ASCEND_INSTALL_PATH", str(cann_home))
    environment.setdefault("ASCEND_TOOLKIT_HOME", str(cann_home))
    site_packages = cann_home / "python" / "site-packages"
    if site_packages.is_dir():
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(site_packages)] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
        )
    _prepend_build_python(environment)
    _strip_conda_pythonpath(environment)
    environment.setdefault(
        "ASCEND_CUSTOM_OPP_PATH",
        str((Path(__file__).resolve().parents[2] / "artifacts" / "ascend_custom_opp").resolve()),
    )
    jobs_value = environment.get("LLM4ASCENDC_BUILD_JOBS", str(config.get("build_jobs_per_worker", 4)))
    try:
        jobs = str(max(1, min(16, int(jobs_value))))
    except ValueError:
        jobs = "4"
    environment.update(
        {
            "LLM4ASCENDC_BUILD_JOBS": jobs,
            "EVAL_OPS_BUILD_JOBS": jobs,
            "MAKEFLAGS": f"-j{jobs}",
            "CMAKE_BUILD_PARALLEL_LEVEL": jobs,
        }
    )
    return environment
