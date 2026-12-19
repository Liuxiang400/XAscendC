"""Configuration resolution for paths, tools, and environment variables."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def env_value(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def env_path(name: str, default: Path) -> Path:
    value = env_value(name)
    return Path(value).expanduser() if value else default


def env_int(name: str, default: int) -> int:
    value = env_value(name)
    return int(value) if value is not None else default


def resolve_command(command: str) -> str:
    expanded = Path(command).expanduser()
    if expanded.parent != Path(".") or expanded.is_absolute():
        return str(expanded.resolve())
    return shutil.which(command) or command


def resolve_cann_home(
    explicit: Path | None = None,
    msopgen: str | None = None,
) -> Path:
    if explicit:
        candidate = explicit.expanduser()
        if not candidate.exists():
            raise ValueError(f"configured CANN Toolkit path does not exist: {candidate}")
        return candidate.resolve()

    candidates = []
    candidates.extend(
        Path(value).expanduser() if value else None
        for value in (
            env_value("EVAL_OPS_CANN_HOME"),
            env_value("ASCEND_HOME_PATH"),
            env_value("ASCEND_TOOLKIT_HOME"),
            env_value("ASCEND_INSTALL_PATH"),
        )
    )
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate.resolve()

    discovered = resolve_command(
        msopgen or env_value("EVAL_OPS_MSOPGEN", "msopgen") or "msopgen"
    )
    discovered_path = Path(discovered)
    if discovered_path.is_absolute() and discovered_path.exists():
        if discovered_path.parent.name == "bin":
            return discovered_path.parent.parent.resolve()

    raise ValueError(
        "CANN Toolkit not found. Pass --cann-home, set EVAL_OPS_CANN_HOME "
        "or ASCEND_HOME_PATH, or put msopgen on PATH."
    )


def resolve_msopgen(cann_home: Path, explicit: str | None = None) -> str:
    configured = explicit or env_value("EVAL_OPS_MSOPGEN")
    if configured:
        return resolve_command(configured)
    candidates = (
        cann_home / "python/site-packages/bin/msopgen",
        cann_home / "bin/msopgen",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    discovered = shutil.which("msopgen")
    if discovered:
        return discovered
    raise ValueError(
        f"msopgen not found under {cann_home}; pass --msopgen or set EVAL_OPS_MSOPGEN"
    )


@dataclass(frozen=True)
class ToolConfig:
    cann_home: Path
    ascend_install_path: Path
    msopgen: str
    cmake: str
    cxx: str
    bash: str
    python: str
    build_jobs: int


def make_tool_config(
    *,
    cann_home: Path | None,
    ascend_install_path: Path | None,
    msopgen: str | None,
    cmake: str,
    cxx: str,
    bash: str,
    python: str,
    build_jobs: int,
) -> ToolConfig:
    resolved_home = resolve_cann_home(cann_home, msopgen)
    resolved_install = ascend_install_path or (
        Path(value).expanduser()
        if (value := env_value("EVAL_OPS_ASCEND_INSTALL_PATH"))
        else None
    ) or (
        Path(value).expanduser()
        if (value := env_value("ASCEND_INSTALL_PATH"))
        else resolved_home
    )
    resolved_install = resolved_install.expanduser()
    if not resolved_install.exists():
        raise ValueError(
            f"configured Ascend install path does not exist: {resolved_install}"
        )
    return ToolConfig(
        cann_home=resolved_home,
        ascend_install_path=resolved_install.resolve(),
        msopgen=resolve_msopgen(resolved_home, msopgen),
        cmake=resolve_command(cmake),
        cxx=resolve_command(cxx),
        bash=resolve_command(bash),
        python=resolve_command(python),
        build_jobs=max(1, build_jobs),
    )


def tool_environment(tools: ToolConfig) -> dict[str, str]:
    env = os.environ.copy()
    env["ASCEND_HOME_PATH"] = str(tools.cann_home)
    env["ASCEND_INSTALL_PATH"] = str(tools.ascend_install_path)
    return env
