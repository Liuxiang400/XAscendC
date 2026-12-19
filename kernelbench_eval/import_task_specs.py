#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "kernelbench_eval" / "config"
OUT = ROOT / "kernelbench_eval" / "task_specs"


def find_reference(source_root: Path, name: str) -> Path:
    matches = sorted((source_root / "vendor" / "mkb" / "reference").rglob(f"{name}.py"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one reference for {name}, found {len(matches)}: {matches}")
    return matches[0]


def load_operators() -> list[dict]:
    operators = json.loads((CONFIG / "operators.json").read_text(encoding="utf-8"))
    if not operators or len({row["name"] for row in operators}) != len(operators):
        raise RuntimeError("operators.json must contain unique selected operators")
    return operators


def verify_embedded(operators: list[dict]) -> int:
    paths = sorted(OUT.glob("*.json"))
    if len(paths) != len(operators):
        raise RuntimeError(f"expected {len(operators)} selected task specs, found {len(paths)}; run with a user-supplied LLM4AscendC checkout")
    expected = {row["name"]: row for row in operators}
    seen = set()
    for path in paths:
        spec = json.loads(path.read_text(encoding="utf-8"))
        name = spec.get("name")
        if name not in expected:
            raise RuntimeError(f"unexpected task spec {path.name}: {name}")
        source = spec.get("reference", {}).get("python_source", "")
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if digest != spec.get("reference", {}).get("sha256"):
            raise RuntimeError(f"reference digest mismatch: {path}")
        for key in ("id", "type", "difficulty"):
            if spec.get(key) != expected[name].get(key):
                raise RuntimeError(f"{path.name} has stale {key}")
        seen.add(name)
    missing = sorted(set(expected) - seen)
    if missing:
        raise RuntimeError(f"missing local task specs: {missing}")
    print(f"verified {len(paths)} local task specs in {OUT}")
    return 0


def import_from_upstream(source_root: Path, operators: list[dict]) -> int:
    source_root = source_root.expanduser().resolve()
    sys.path.insert(0, str(source_root))
    from vendor.mkb.dataset import dataset

    OUT.mkdir(parents=True, exist_ok=True)
    expected = set()
    for row in operators:
        name = row["name"]
        if name not in dataset:
            raise KeyError(f"operator is missing from upstream dataset: {name}")
        path = find_reference(source_root, name)
        source = path.read_text(encoding="utf-8")
        spec = {
            "schema_version": 1,
            **row,
            "category": dataset[name]["category"],
            "reference": {
                "repository": "LLM4AscendC",
                "relative_path": str(path.relative_to(source_root)),
                "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "python_source": source,
            },
            "submission": {
                "format": "six_part_txt",
                "relative_path": "submission/operator.txt",
            },
        }
        output = OUT / f"{row['id']:02d}_{name}.json"
        output.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        expected.add(output.name)
    stale = [path for path in OUT.glob("*.json") if path.name not in expected]
    if stale:
        raise RuntimeError(f"stale task specs found: {[path.name for path in stale]}")
    print(f"generated {len(expected)} task specs in {OUT} from {source_root}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify local task specs, or generate them from a user-supplied upstream checkout."
    )
    parser.add_argument(
        "source_root",
        nargs="?",
        type=Path,
        help="user-supplied LLM4AscendC checkout used to generate local specs",
    )
    args = parser.parse_args()
    operators = load_operators()
    return import_from_upstream(args.source_root, operators) if args.source_root else verify_embedded(operators)


if __name__ == "__main__":
    raise SystemExit(main())
