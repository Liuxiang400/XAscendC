"""Reusable cannbench profiler fixtures."""

from __future__ import annotations


import json


from pathlib import Path


from cannbench_adapter.catalog import CannBenchTask, task_artifact_hash

from cannbench_adapter.config import CannBenchProfile


RUN_ID = "20260808T010203Z-1234abcd"

PROFILE_ID = "20260808T020304Z-abcdef12"

ROOT = Path(__file__).resolve().parents[2]


def write_task_files(task_path: Path, *, wrapped_proto: bool = False) -> None:
    task_path.mkdir(parents=True, exist_ok=True)
    proto = (
        "operator:\n  name: Op00\n  schema: op_00(Tensor x) -> Tensor y\n"
        if wrapped_proto
        else "name: Op00\nschema: op_00(Tensor x) -> Tensor y\n"
    )
    payloads = {
        "proto.yaml": proto,
        "cases.yaml": "cases:\n  - case_id: 1\n",
        "golden.py": "def op_00(x):\n    return x\n",
        "desc.md": "fixture task\n",
    }
    for name, payload in payloads.items():
        (task_path / name).write_text(payload, encoding="utf-8")


def make_task(root: Path, count: int = 4) -> CannBenchTask:
    task_path = root / "tasks" / "level1" / "op_00"
    write_task_files(task_path)
    return CannBenchTask(
        level="level1",
        slug="op_00",
        name="Op00",
        function_name="op_00",
        category="Fixture",
        difficulty="LEVEL1",
        schema="op_00(Tensor x) -> Tensor y",
        path=task_path,
        case_count=count,
        task_sha256=task_artifact_hash(task_path),
    )


def make_profile(root: Path) -> CannBenchProfile:
    state_root = root / "state"
    (state_root / "official" / "1.1.0" / "tasks").mkdir(parents=True)
    repository = root / "cann_bench"
    repository.mkdir()
    # The official repository intentionally uses the operator wrapper present
    # on the real host; its digest therefore differs from the flattened lock.
    write_task_files(repository / "tasks" / "level1" / "op_00", wrapped_proto=True)
    return CannBenchProfile(
        slug="official",
        version="1.1.0",
        hardware="910b2",
        expected_operators=1,
        expected_cases=4,
        release_api="https://example.invalid",
        reference_url="https://example.invalid",
        repository=repository,
        state_root=state_root,
        scaffold="examples/direct_launch_example",
        max_zip_bytes=1024,
        docker_image="cann-bench-eval:fixture",
    )


def write_final(run_dir: Path, elapsed: list[float] | None = None) -> Path:
    elapsed = elapsed or [5.0, 50.0, 20.0, 40.0]
    cases = []
    for number, value in enumerate(elapsed, 1):
        cases.append(
            {
                "case_id": f"level1/op_00_{number}",
                "status": "success",
                "accuracy": {"passed": True},
                "elapsed_us": value,
                "baseline_perf_us": value * 2,
                "t_hw_us": value / 2,
                "speedup": 2.0,
                "perf_score": 1.0,
                "op_times": {"device_kernels": {"official_kernel": value}},
            }
        )
    payload = {
        "result_stage": "final",
        "contains_performance": True,
        "tasks_version": "1.1.0",
        "framework_version": "1.1.0",
        "total_cases": len(cases),
        "passed_cases": len(cases),
        "failed_cases": 0,
        "operators": [
            {
                "operator": "Op00",
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "compilation_error": None,
                "subprocess_failure_reason": None,
                "cases": cases,
            }
        ],
    }
    path = run_dir / "cann_final_eval_fixture.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_kernel_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "Name,Duration(us),Start Time(us),Stream ID,Task ID\n"
        "kernel_a,10,0,3,1\n"
        "kernel_b,5,12,3,2\n"
        "kernel_a,12,100,3,3\n"
        "kernel_b,4,114,3,4\n",
        encoding="utf-8",
    )
