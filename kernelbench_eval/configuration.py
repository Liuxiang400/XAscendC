"""Runtime configuration for the LLM4AscendC task subset."""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "suite.json"


def suite_config_path() -> Path:
    return (
        Path(os.environ.get("KERNELBENCH_CONFIG") or DEFAULT_CONFIG)
        .expanduser()
        .resolve()
    )


def load_suite(path: Path | str | None = None) -> dict:
    source = (
        Path(path).expanduser().resolve() if path is not None else suite_config_path()
    )
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data.get("hardware"), dict) or not data.get("evaluation_root"):
        raise ValueError(f"invalid Kernel-bench suite config: {source}")
    return data
