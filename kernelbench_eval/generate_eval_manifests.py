#!/usr/bin/env python3
"""Generate this subset's quick-mode inputs without touching official datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parent


def generate(output: Path = STACK_ROOT / "eval_manifests") -> list[Path]:
    cases = json.loads((STACK_ROOT / "config" / "eval_cases.json").read_text())
    operators = json.loads((STACK_ROOT / "config" / "operators.json").read_text())
    if set(cases) != {row["name"] for row in operators}:
        raise ValueError("operator selection and quick-mode cases must match")
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for operator in operators:
        name = operator["name"]
        case = cases[name]
        constants = case.get("constants", {})
        inputs = []
        for input_name, shape, dtype, distribution in case["inputs"]:
            item = {
                "name": input_name,
                "shape": shape,
                "dtype": dtype,
                "distribution": distribution,
            }
            if input_name in constants:
                item["value"] = constants[input_name]
            inputs.append(item)
        manifest = {
            "version": 1,
            "model_class": "ModelNew",
            "cases": [
                {
                    "name": "default",
                    "seed": 42,
                    "inputs": inputs,
                    "attrs": {},
                    "model_init": case["init"],
                    "model_args": case["args"],
                    "reference": case["reference"],
                }
            ],
        }
        path = output / f"{name}.yaml"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STACK_ROOT / "eval_manifests")
    print(f"generated {len(generate(parser.parse_args().output))} subset manifests")
