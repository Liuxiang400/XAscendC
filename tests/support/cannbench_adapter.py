"""Reusable cannbench adapter fixtures."""

from __future__ import annotations


import hashlib

import json


from pathlib import Path


import yaml


from cannbench_adapter.config import (
    CannBenchProfile,
)


from cannbench_adapter.locking import (
    _tree_hash,
)


ROOT = Path(__file__).resolve().parents[2]


def make_locked_catalog(root: Path, count: int = 53) -> tuple[Path, list[dict]]:
    tasks_root = root / "tasks"
    metadata: dict = {"_metadata": {"hardware": "910b2"}}
    definitions = []
    for index in range(count):
        level = f"level{index % 4 + 1}"
        slug = f"op_{index:02d}"
        name = f"Op{index:02d}"
        function = slug
        task = tasks_root / level / slug
        task.mkdir(parents=True)
        schema = f"{function}(Tensor x, int axis=0) -> Tensor y"
        (task / "proto.yaml").write_text(
            yaml.safe_dump(
                {
                    "operator": {
                        "name": name,
                        "category": "Fixture",
                        "difficulty": level.upper(),
                        "inputs": [{"name": "x", "dtype": ["float16"]}],
                        "outputs": [{"name": "y", "dtype": ["float16"]}],
                        "attrs": [{"name": "axis", "type": "int", "default": 0}],
                        "schema": schema,
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        (task / "cases.yaml").write_text(
            yaml.safe_dump(
                [
                    {
                        "operator": name,
                        "case_id": 1,
                        "input_shape": [[8]],
                        "dtype": ["float16"],
                    }
                ]
            ),
            encoding="utf-8",
        )
        (task / "golden.py").write_text(
            f"def {function}(x, axis=0):\n    return x\n", encoding="utf-8"
        )
        (task / "desc.md").write_text(f"# {name}\n", encoding="utf-8")
        metadata.setdefault(level, {})[slug] = {
            "1": {"baseline_perf_us": 10.0, "t_hw_us": 1.0}
        }
        definitions.append(
            {"level": level, "slug": slug, "name": name, "function": function}
        )
    metadata_dir = tasks_root / "metadata"
    metadata_dir.mkdir()
    metadata_path = metadata_dir / "910b2.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    (tasks_root / "VERSION").write_text("1.1.0\n", encoding="utf-8")
    lock = {
        "schema_version": 1,
        "slug": "official-tasks",
        "version": "1.1.0",
        "hardware": "910b2",
        "tasks_dir": "tasks",
        "tasks_tree_sha256": _tree_hash(tasks_root),
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "operator_count": count,
        "case_count": count,
    }
    lock_path = root / "lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    return lock_path, definitions


def make_scaffold(root: Path) -> Path:
    scaffold = root / "official" / "examples" / "direct_launch_example"
    for relative, content in {
        "build.sh": "#!/bin/bash\nset -e\n",
        "setup.py": "from setuptools import setup\nsetup(name='cann_bench')\n",
        "requirements.txt": "torch\n",
        "CMakeLists.txt": "cmake_minimum_required(VERSION 3.16)\n",
        "csrc/CMakeLists.txt": "add_subdirectory(ops)\n",
        "csrc/extension.cpp": "int fixture_extension;\n",
        "csrc/ops/CMakeLists.txt": "# discover ops\n",
        "cmake/func.cmake": "# fixture\n",
        "scripts/build_wheel.sh": "#!/bin/bash\n",
    }.items():
        path = scaffold / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return scaffold


def make_profile(root: Path, repository: Path, expected: int) -> CannBenchProfile:
    return CannBenchProfile(
        slug="official-tasks",
        version="1.1.0",
        hardware="910b2",
        expected_operators=expected,
        expected_cases=expected,
        release_api="https://example.invalid/api/benchmarks",
        reference_url="https://example.invalid/reference",
        repository=repository,
        state_root=root / "state",
        scaffold="examples/direct_launch_example",
        max_zip_bytes=50 * 1024 * 1024,
        docker_image="cann-bench-eval:1.1.0-ascend910b-opsnone",
    )


def complete_source(source: Path, slug: str) -> None:
    op = source / "csrc" / "ops" / slug
    (op / "op_kernel").mkdir(parents=True)
    (op / "op_plugin").mkdir()
    (op / "CMakeLists.txt").write_text("# register fixture\n", encoding="utf-8")
    (op / "op_kernel" / f"{slug}_kernel.cpp").write_text(
        "int kernel_fixture;\n", encoding="utf-8"
    )
    (op / "op_plugin" / f"{slug}_plugin.cpp").write_text(
        "int plugin_fixture;\n", encoding="utf-8"
    )
