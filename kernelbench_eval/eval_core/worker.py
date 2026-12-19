"""Isolated NPU worker used by quick and aligned evaluation modes."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import yaml


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_package_module(package_name: str, path: Path):
    package = types.ModuleType(package_name)
    package.__path__ = [str(path.parent)]
    sys.modules[package_name] = package
    return _load_module(f"{package_name}.{path.stem}", path)


def _resolve(value: Any, inputs: dict[str, Any], attrs: dict[str, Any]) -> Any:
    if not isinstance(value, dict):
        return value
    if "input" in value:
        return inputs[value["input"]]
    if "attr" in value:
        return attrs[value["attr"]]
    if "literal" in value:
        return value["literal"]
    raise ValueError(f"unsupported argument reference: {value}")


def _eval_reference(reference: str, inputs: dict[str, Any], attrs: dict[str, Any]) -> Any:
    """Evaluate a manifest reference expression with inputs in globals.

    Python 3 comprehensions have their own scope, so values needed by a
    reference expression cannot be supplied only through ``eval`` locals.
    """

    namespace = {"torch": torch, "F": torch.nn.functional, **inputs, **attrs}
    return eval(reference, namespace)


def _make_tensor(spec: dict[str, Any], device: str) -> torch.Tensor:
    dtype_name = spec.get("dtype", "float32")
    dtype = getattr(torch, dtype_name)
    shape = tuple(spec.get("shape", []))
    distribution = spec.get("distribution", "normal")
    if distribution == "normal":
        tensor = torch.randn(shape, dtype=dtype)
        tensor = tensor * float(spec.get("std", 1.0)) + float(spec.get("mean", 0.0))
    elif distribution == "uniform":
        low, high = spec.get("range", [-1.0, 1.0])
        tensor = torch.empty(shape, dtype=dtype).uniform_(float(low), float(high))
    elif distribution == "bernoulli":
        probability = float(spec.get("probability", 0.5))
        tensor = (torch.rand(shape) < probability).to(dtype)
    elif distribution == "constant":
        tensor = torch.full(shape, spec.get("value", 0), dtype=dtype)
    else:
        raise ValueError(f"unsupported distribution: {distribution}")
    return tensor.to(device)


def _prepare_quick_case(index: int, case: dict[str, Any], manifest: dict[str, Any], model_module, compare_tensors, set_seed):
    """Construct the quick-mode inputs and the exact ``gen_fn`` callable."""

    set_seed(int(case.get("seed", 42)))
    inputs = {item["name"]: _make_tensor(item, "npu") for item in case["inputs"]}
    attrs = dict(case.get("attrs", {}))
    init_args = [_resolve(item, inputs, attrs) for item in case.get("model_init", [])]
    model = getattr(model_module, manifest.get("model_class", "ModelNew"))(*init_args).to("npu")
    model_args = [_resolve(item, inputs, attrs) for item in case.get("model_args", [])]

    def ref_fn(case=case, inputs=inputs, attrs=attrs):
        return _eval_reference(case["reference"], inputs, attrs)

    def gen_fn(model=model, model_args=model_args):
        return model(*model_args)

    ref_out = ref_fn()
    gen_out = gen_fn()
    torch.npu.synchronize()
    primary_dtype = case["inputs"][0].get("dtype", "float32")
    compare = compare_tensors(
        gen_out,
        ref_out,
        dtype=primary_dtype,
        custom_thresholds=case.get("precision_thresholds"),
        ignore_output_indices=case.get("ignore_output_indices"),
    )
    detail = {
        "case": case.get("name", str(index)),
        "case_number": index + 1,
        "passed": bool(compare["passed"]),
        "mere": compare["mere"],
        "mare": compare["mare"],
        "threshold": compare["threshold"],
        "error": compare.get("error_msg"),
    }
    return detail, ref_fn, gen_fn, primary_dtype


def _quick(payload: dict[str, Any], model_module, compare_tensors, set_seed) -> dict[str, Any]:
    manifest = yaml.safe_load(Path(payload["manifest_path"]).read_text(encoding="utf-8"))
    details = []
    ref_times = []
    gen_times = []
    all_passed = True
    for index, case in enumerate(manifest["cases"]):
        case_result, ref_fn, gen_fn, _ = _prepare_quick_case(
            index, case, manifest, model_module, compare_tensors, set_seed
        )
        passed = bool(case_result["passed"])
        all_passed = all_passed and passed
        if passed:
            for _ in range(payload["warmup"]):
                ref_fn()
                gen_fn()
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(payload["repeat"]):
                ref_fn()
            torch.npu.synchronize()
            ref_us = (time.perf_counter() - start) * 1e6 / payload["repeat"]
            start = time.perf_counter()
            for _ in range(payload["repeat"]):
                gen_fn()
            torch.npu.synchronize()
            gen_us = (time.perf_counter() - start) * 1e6 / payload["repeat"]
            ref_times.append(ref_us)
            gen_times.append(gen_us)
            case_result.update(
                {"ref_time_us": ref_us, "gen_time_us": gen_us, "speedup": ref_us / gen_us}
            )
        details.append(case_result)
    ref_mean = math.exp(sum(math.log(x) for x in ref_times) / len(ref_times)) if ref_times else None
    gen_mean = math.exp(sum(math.log(x) for x in gen_times) / len(gen_times)) if gen_times else None
    return {
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "stage": "complete",
        "aligned": False,
        "case_count": len(details),
        "passed_cases": sum(item["passed"] for item in details),
        "ref_time_us": ref_mean,
        "gen_time_us": gen_mean,
        "speedup": ref_mean / gen_mean if ref_mean and gen_mean else None,
        "cases": details,
    }


def _percentile(values: list[float], ratio: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * ratio
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _measure_end_to_end(gen_fn, *, warmup: int, active: int) -> dict[str, Any]:
    """Measure the complete Python-to-NPU call; it is not a pipe-time split."""

    for _ in range(warmup):
        gen_fn()
    torch.npu.synchronize()
    samples: list[float] = []
    for _ in range(active):
        started = time.perf_counter()
        gen_fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - started) * 1e6)
    return {
        "available": bool(samples),
        "sample_count": len(samples),
        "p50_us": _percentile(samples, 0.50),
        "p90_us": _percentile(samples, 0.90),
        "mean_us": sum(samples) / len(samples) if samples else None,
        "semantics": "Python model forward through synchronization; includes binding, host tiling/launch, NPU work, and synchronization",
    }


def _profile(payload: dict[str, Any], model_module, compare_tensors, set_seed) -> dict[str, Any]:
    """Profile correctness-passed quick cases using the exact quick ``gen_fn``."""

    from eval_core.profile_runtime import (
        PROFILE_ACTIVE,
        PROFILE_WARMUP,
        DiagnosticCollector,
        ProfileCollectionError,
    )

    manifest = yaml.safe_load(Path(payload["manifest_path"]).read_text(encoding="utf-8"))
    requested = payload.get("case_ids") or list(range(1, min(3, len(manifest["cases"])) + 1))
    if not isinstance(requested, list) or not requested:
        raise ValueError("case_ids must be a non-empty list of one-based case numbers")
    selected: list[int] = []
    for value in requested:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("case_ids must contain positive integers")
        if value not in selected:
            selected.append(value)
    if len(selected) > 3:
        raise ValueError("at most three cases may be profiled")
    unavailable = [number for number in selected if number > len(manifest["cases"])]
    if unavailable:
        raise ValueError(f"requested case numbers do not exist: {unavailable}")

    raw_root = Path(payload["profile_dir"])
    raw_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for number in selected:
        index, case = number - 1, manifest["cases"][number - 1]
        detail, ref_fn, gen_fn, primary_dtype = _prepare_quick_case(
            index, case, manifest, model_module, compare_tensors, set_seed
        )
        item: dict[str, Any] = {
            "case_number": number,
            "case_id": detail["case"],
            "correctness": {
                key: detail.get(key)
                for key in ("passed", "mere", "mare", "threshold", "error")
            },
            "end_to_end": None,
            "passes": {},
            "post_profile_correctness": None,
        }
        if not detail["passed"]:
            item.update({"status": "failed", "error": "case no longer passes quick correctness"})
            results.append(item)
            continue
        item["end_to_end"] = _measure_end_to_end(
            gen_fn, warmup=PROFILE_WARMUP, active=PROFILE_ACTIVE
        )
        collector = DiagnosticCollector(
            raw_root / f"case_{number}", synchronize=torch.npu.synchronize
        )
        try:
            profiled_output = collector.run(gen_fn)
            ref_output = ref_fn()
            torch.npu.synchronize()
            post = compare_tensors(
                profiled_output,
                ref_output,
                dtype=primary_dtype,
                custom_thresholds=case.get("precision_thresholds"),
                ignore_output_indices=case.get("ignore_output_indices"),
            )
            item["post_profile_correctness"] = {
                "passed": bool(post["passed"]),
                "mere": post["mere"],
                "mare": post["mare"],
                "threshold": post["threshold"],
                "error": post.get("error_msg"),
            }
        except ProfileCollectionError as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
            item["post_profile_correctness"] = {"passed": False, "error": item["error"]}
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
            item["post_profile_correctness"] = {"passed": False, "error": item["error"]}
        item["passes"] = collector.public_results()
        pass_statuses = [value.get("status") for value in item["passes"].values()]
        post_ok = bool((item.get("post_profile_correctness") or {}).get("passed"))
        if not post_ok:
            item["status"] = "failed"
        elif pass_statuses and all(status == "ok" for status in pass_statuses):
            item["status"] = "ok"
        else:
            item["status"] = "partial"
        results.append(item)

    failed = [item for item in results if item["status"] == "failed"]
    partial = [item for item in results if item["status"] == "partial"]
    status = "failed" if len(failed) == len(results) else "partial" if failed or partial else "ok"
    return {
        "status": status,
        "passed": not failed,
        "stage": "profile",
        "profile_configuration": {
            "profiler_level": "Level1",
            "warmup_steps": PROFILE_WARMUP,
            "active_steps": PROFILE_ACTIVE,
            "passes": ["PipeUtilization", "MemoryAccess"],
        },
        "cases": results,
    }


def _aligned(payload: dict[str, Any], model_module, compare_tensors, set_seed) -> dict[str, Any]:
    problem = Path(payload["problem_dir"])
    sys.path.insert(0, payload["cann_bench_src"])
    sys.path.insert(0, str(problem))
    from kernel_eval.benches.cann_spec import CannInputSpec
    from kernel_eval.data.data_generator import DataGenerator
    from kernel_eval.utils.param_builder import ParamBuilder
    profiler_module = _load_package_module(
        "standalone_eval_utils", Path(payload["utility_dir"]) / "profiler.py"
    )
    profiler_npu = profiler_module.profiler_npu

    golden = _load_module(f"golden_{payload['name']}", problem / "golden.py")
    proto = yaml.safe_load((problem / "proto.yaml").read_text(encoding="utf-8"))
    cases = yaml.safe_load((problem / "cases.yaml").read_text(encoding="utf-8")).get("cases", [])
    op_spec = proto.get("operator", {})
    schema = op_spec.get("schema", "")
    fn_name = schema.split("(", 1)[0] if "(" in schema else payload["name"]
    golden_fn = getattr(golden, fn_name, None) or getattr(golden, fn_name.lower(), None)
    if golden_fn is None:
        raise AttributeError(f"golden function not found: {fn_name}")
    proto_inputs = [
        CannInputSpec(
            name=item.get("name", ""),
            dtypes=item.get("dtype", []),
            description=item.get("description", ""),
            optional=item.get("optional", False),
        )
        for item in op_spec.get("inputs", []) or []
    ]
    ignored = [
        index for index, item in enumerate(op_spec.get("outputs", []))
        if item.get("compare", True) is False
    ]
    thresholds = op_spec.get("precision_thresholds") or {}
    generator = DataGenerator(seed=42)
    builder = ParamBuilder()
    model = getattr(model_module, "ModelNew")().to("npu")
    details = []
    prepared = []
    for index, case in enumerate(cases):
        set_seed(42)
        tensors = generator.generate_input_tensors_from_case(
            case.get("input_shape", []),
            case.get("dtype", []),
            case.get("value_range", []),
        )
        cpu_kwargs = builder.build_params_by_proto_order(
            tensors, proto_inputs, case_attrs=case.get("attrs", {})
        )
        golden_kwargs = {}
        for key, value in cpu_kwargs.items():
            if isinstance(value, torch.Tensor):
                golden_kwargs[key] = value.detach().cpu().double()
            elif isinstance(value, list):
                golden_kwargs[key] = [
                    item.detach().cpu().double() if isinstance(item, torch.Tensor) else item
                    for item in value
                ]
            else:
                golden_kwargs[key] = value
        golden_out = golden_fn(**golden_kwargs)
        device_kwargs = {}
        for key, value in cpu_kwargs.items():
            if isinstance(value, torch.Tensor):
                device_kwargs[key] = value.to("npu")
            elif isinstance(value, list):
                device_kwargs[key] = [
                    item.to("npu") if isinstance(item, torch.Tensor) else item for item in value
                ]
            else:
                device_kwargs[key] = value
        try:
            generated = model(**device_kwargs)
            primary_dtype = case.get("dtype", ["float32"])[0]
            if isinstance(primary_dtype, list):
                primary_dtype = primary_dtype[0]
            compare = compare_tensors(
                generated,
                golden_out,
                dtype=primary_dtype,
                custom_thresholds=thresholds,
                ignore_output_indices=ignored,
            )
            passed = bool(compare["passed"])
            detail = {
                "case": case.get("case_id", index + 1),
                "passed": passed,
                "mere": compare["mere"],
                "mare": compare["mare"],
                "threshold": compare["threshold"],
                "error": compare.get("error_msg"),
            }
            if passed:
                prepared.append((detail, lambda kw=device_kwargs: model(**kw),
                                 lambda kw=device_kwargs: golden_fn(**kw)))
        except Exception as exc:
            detail = {
                "case": case.get("case_id", index + 1),
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        details.append(detail)

    all_passed = len(details) > 0 and all(item["passed"] for item in details)
    ref_times = []
    gen_times = []
    if all_passed:
        profile_root = Path(payload["profile_dir"])
        profile_root.mkdir(parents=True, exist_ok=True)
        for detail, gen_fn, ref_fn in prepared:
            ref_us = profiler_npu(
                ref_fn, warmup=payload["warmup"], active=payload["repeat"],
                prof_dir_name=str(profile_root / f"base_{detail['case']}"),
                keep_res=False, clear_l2_cache=True, dsl="ascendc",
            )
            gen_us = profiler_npu(
                gen_fn, warmup=payload["warmup"], active=payload["repeat"],
                prof_dir_name=str(profile_root / f"gen_{detail['case']}"),
                keep_res=False, clear_l2_cache=True, dsl="ascendc",
            )
            detail.update({"ref_time_us": ref_us, "gen_time_us": gen_us,
                           "speedup": ref_us / gen_us})
            ref_times.append(ref_us)
            gen_times.append(gen_us)
    ref_mean = math.exp(sum(math.log(x) for x in ref_times) / len(ref_times)) if ref_times else None
    gen_mean = math.exp(sum(math.log(x) for x in gen_times) / len(gen_times)) if gen_times else None
    return {
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "stage": "complete",
        "aligned": True,
        "benchmark_dir": str(problem),
        "case_count": len(details),
        "passed_cases": sum(item["passed"] for item in details),
        "ref_time_us": ref_mean,
        "gen_time_us": gen_mean,
        "speedup": ref_mean / gen_mean if ref_mean and gen_mean else None,
        "cases": details,
    }


def main() -> int:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.path.insert(0, payload["so_dir"])
    sys.path.insert(0, payload["utility_dir"])
    torch.npu.set_device(payload["device"])
    import custom_ops_lib  # noqa: F401
    model_module = _load_module(f"model_{payload['name']}", Path(payload["model_path"]))
    correctness = _load_module(
        "standalone_cann_correctness",
        Path(payload["utility_dir"]) / "cann_correctness.py",
    )
    try:
        if payload["mode"] == "quick":
            result = _quick(payload, model_module, correctness.compare_tensors, correctness.set_seed)
        elif payload["mode"] == "profile":
            result = _profile(payload, model_module, correctness.compare_tensors, correctness.set_seed)
        else:
            result = _aligned(payload, model_module, correctness.compare_tensors, correctness.set_seed)
    except Exception as exc:
        result = {
            "status": "FAIL",
            "passed": False,
            "stage": "runtime",
            "error": f"{type(exc).__name__}: {exc}",
        }
    marker = "EVAL_OP_PROFILE_RESULT=" if payload["mode"] == "profile" else "EVAL_OP_RESULT="
    print(marker + json.dumps(result, ensure_ascii=False))
    return 0 if result.get("passed") is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
