"""Parsing and metadata helpers for six-part operator artifacts."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any


SOURCE_KEYS = (
    "project_json_src",
    "host_tiling_src",
    "host_operator_src",
    "kernel_src",
    "python_bind_src",
    "model_src",
)


def parse_op_file(path: Path) -> dict[str, str]:
    content = path.read_text(encoding="utf-8").strip()
    lines = content.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    tree = ast.parse("\n".join(lines).strip(), filename=str(path))
    result = {key: "" for key in SOURCE_KEYS}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in result:
            value = ast.literal_eval(node.value)
            if not isinstance(value, str):
                raise TypeError(f"{target.id} must be a string")
            result[target.id] = value
    missing = [key for key, value in result.items() if not value]
    if missing:
        raise ValueError(f"missing source fields: {', '.join(missing)}")
    return result


def get_project_spec(project_json_src: str) -> dict[str, Any]:
    specs = json.loads(project_json_src)
    if not isinstance(specs, list) or len(specs) != 1:
        raise ValueError("project_json_src must contain exactly one operator")
    if not isinstance(specs[0], dict) or not specs[0].get("op"):
        raise ValueError("project_json_src operator must define 'op'")
    return specs[0]


def camel_to_snake(name: str) -> str:
    name = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_name(name: str) -> str:
    value = re.sub(r"custom$", "", name, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", value.lower())
