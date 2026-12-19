"""Quick-mode manifest loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"quick manifest not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"manifest must be a mapping: {path}")
    if data.get("version") != 1:
        raise ValueError(f"unsupported manifest version in {path}")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"manifest must contain at least one case: {path}")
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"case {index} must be a mapping")
        if not isinstance(case.get("inputs"), list):
            raise ValueError(f"case {index} must define inputs")
        if not isinstance(case.get("reference"), str):
            raise ValueError(f"case {index} must define a reference expression")
        if not isinstance(case.get("model_args", []), list):
            raise ValueError(f"case {index} model_args must be a list")
    return data
