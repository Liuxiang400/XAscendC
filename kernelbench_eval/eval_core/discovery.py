"""Locate matching CANN-Bench problems."""

from __future__ import annotations

from pathlib import Path

import yaml

from .artifact import normalized_name


def is_problem_dir(path: Path) -> bool:
    return all((path / name).is_file() for name in ("proto.yaml", "golden.py", "cases.yaml"))


def find_problem(
    benchmark_root: Path,
    artifact_name: str,
    manifest: dict | None = None,
) -> Path | None:
    relative = (manifest or {}).get("benchmark")
    if relative:
        candidate = benchmark_root / relative
        return candidate if is_problem_dir(candidate) else None
    direct = benchmark_root / artifact_name
    if is_problem_dir(direct):
        return direct
    wanted = normalized_name(artifact_name)
    matches: list[Path] = []
    for proto in benchmark_root.rglob("proto.yaml"):
        parent = proto.parent
        if not is_problem_dir(parent):
            continue
        names = {normalized_name(parent.name)}
        try:
            spec = yaml.safe_load(proto.read_text(encoding="utf-8")).get("operator", {})
            names.add(normalized_name(str(spec.get("name", ""))))
            schema = str(spec.get("schema", ""))
            names.add(normalized_name(schema.split("(", 1)[0]))
        except (OSError, yaml.YAMLError, AttributeError, TypeError):
            spec = None
        if spec is not None and wanted in names:
            matches.append(parent)
    return sorted(matches)[0] if matches else None
