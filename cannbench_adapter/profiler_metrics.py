"""Metric schema for profiler output: normalization, merging and diagnosis.

The profiler emits metrics from several sources (official reports, kernel
CSVs, the pinned runtime summary).  This module maps them onto one canonical
schema and derives the bottleneck diagnosis the agents read.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Any, Sequence

from .fsutil import finite_float
from .profiler_limits import MAX_KERNELS, MAX_METRICS_PER_KERNEL

_PIPE_METRICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "vector_activity_pct": ("percent", ("vec_ratio", "vector_ratio", "vector_utilization", "vector_utilization_pct")),
    "cube_activity_pct": ("percent", ("mac_ratio", "cube_ratio", "aic_mac_ratio", "aic_cube_ratio")),
    "cube_core_utilization_pct": ("percent", ("cube_utilization", "cube_utilization_pct")),
    "scalar_activity_pct": ("percent", ("scalar_ratio", "scalar_utilization", "scalar_utilization_pct")),
    "mte1_activity_pct": ("percent", ("mte1_ratio", "mte1_utilization", "mte1_utilization_pct")),
    "mte2_activity_pct": ("percent", ("mte2_ratio", "mte2_utilization", "mte2_utilization_pct")),
    "mte3_activity_pct": ("percent", ("mte3_ratio", "mte3_utilization", "mte3_utilization_pct")),
    "fixpipe_activity_pct": ("percent", ("fixpipe_ratio", "fix_pipe_ratio", "fixpipe_utilization")),
}


_MEMORY_METRICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "gm_read_bandwidth_gbps": (
        "GB/s",
        ("gm_read_bw_gb_s", "gm_read_bandwidth_gb_s", "memory_read_bandwidth_gb_s", "read_bandwidth_gb_s"),
    ),
    "gm_write_bandwidth_gbps": (
        "GB/s",
        ("gm_write_bw_gb_s", "gm_write_bandwidth_gb_s", "memory_write_bandwidth_gb_s", "write_bandwidth_gb_s"),
    ),
    "memory_bandwidth_utilization_pct": (
        "percent",
        ("memory_bandwidth_utilization", "memory_bandwidth_utilization_pct", "bandwidth_utilization_pct"),
    ),
    "l2_hit_rate_pct": (
        "percent",
        (
            "l2_hit_rate",
            "l2_hit_rate_pct",
            "l2_cache_hit_rate",
            "l2_hit_ratio",
            "l2_cache_hit_ratio",
            "aic_l2_hit_rate",
            "aiv_l2_hit_rate",
            "aic_l2_cache_hit_rate",
            "aiv_l2_cache_hit_rate",
            "aic_l2_read_hit_rate_pct",
            "aiv_l2_read_hit_rate_pct",
        ),
    ),
    "gm_read_bytes": ("bytes", ("gm_read_bytes", "memory_read_bytes", "read_bytes")),
    "gm_write_bytes": ("bytes", ("gm_write_bytes", "memory_write_bytes", "write_bytes")),
}


# Current AscendC MemoryAccess output reports aggregate main-memory traffic
# under separate AI-core/vector columns, in KB. Keep these aliases separate
# from byte-native fields so the adapter can apply an explicit conversion.
_MEMORY_BYTE_ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "read": {
        "bytes": ("gm_read_bytes", "memory_read_bytes", "read_bytes"),
        "kb": (
            "aic_read_main_memory_datas_kb",
            "aiv_read_main_memory_datas_kb",
            "read_main_memory_datas_kb",
        ),
    },
    "write": {
        "bytes": ("gm_write_bytes", "memory_write_bytes", "write_bytes"),
        "kb": (
            "aic_write_main_memory_datas_kb",
            "aiv_write_main_memory_datas_kb",
            "write_main_memory_datas_kb",
        ),
    },
}


_RUNTIME_METRIC_NAMES = (
    "vector_active_pct",
    "cube_active_pct",
    "scalar_active_pct",
    "mte1_active_pct",
    "mte2_active_pct",
    "mte3_active_pct",
    "fixpipe_active_pct",
    "cube_core_utilization_pct",
    "l2_hit_rate_pct",
    "memory_bandwidth_utilization_pct",
    "gm_read_bandwidth",
    "gm_write_bandwidth",
    "gm_read_volume",
    "gm_write_volume",
)


_RUNTIME_CASE_METRIC_MAP = {
    "vector_active_pct": "vector_activity_pct",
    "cube_active_pct": "cube_activity_pct",
    "scalar_active_pct": "scalar_activity_pct",
    "mte1_active_pct": "mte1_activity_pct",
    "mte2_active_pct": "mte2_activity_pct",
    "mte3_active_pct": "mte3_activity_pct",
    "fixpipe_active_pct": "fixpipe_activity_pct",
    "cube_core_utilization_pct": "cube_core_utilization_pct",
    "memory_bandwidth_utilization_pct": "memory_bandwidth_utilization_pct",
    "gm_read_bandwidth": "gm_read_bandwidth_gbps",
    "gm_write_bandwidth": "gm_write_bandwidth_gbps",
    "gm_read_volume": "gm_read_bytes",
    "l2_hit_rate_pct": "l2_hit_rate_pct",
    "gm_write_volume": "gm_write_bytes",
}


METRIC_SEMANTICS = {
    "cube_active_pct": "MAC instruction cycles / corresponding core total cycles, expressed as percent",
    "cube_core_utilization_pct": (
        "total task core cycles / (frequency * core count * task duration), expressed as percent; "
        "not MAC instruction activity or useful FLOPs throughput"
    ),
    "pipe_activity": "pipeline activities may overlap; do not add them to 100%",
    "case_pipeline": "case_kernel_max means maxima across kernels, not whole-operator averages; inspect metric scope and kernels",
    "missing_metrics": "unavailable means not measured; a reported zero does not prove an instruction never executed",
}


def _normalize_header(value: str) -> str:
    value = value.strip().lower().replace("%", " pct ").replace("/", "_")
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def _csv_float(value: Any) -> float | None:
    if isinstance(value, str):
        value = value.strip().rstrip("\t").replace(",", "")
    return finite_float(value)


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def _metric(
    value: float | int | None,
    *,
    source: str,
    unit: str,
    scope: str,
    additive: bool,
    reason: str | None = None,
) -> dict[str, Any]:
    available = value is not None
    result: dict[str, Any] = {
        "available": available,
        "value": _round(float(value)) if available else None,
        "unit": unit,
        "source": source,
        "scope": scope,
        "additive": additive,
    }
    if not available:
        result["reason"] = reason or "metric was not present in the profiler output"
    return result


def _unavailable(*, source: str, unit: str, scope: str, additive: bool, reason: str) -> dict[str, Any]:
    return _metric(None, source=source, unit=unit, scope=scope, additive=additive, reason=reason)


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _canonical_metrics(
    rows: Sequence[dict[str, Any]],
    aliases: dict[str, tuple[str, tuple[str, ...]]],
    *,
    source: str,
    unavailable_reason: str,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for canonical, (unit, names) in aliases.items():
        values: list[float] = []
        normalized_aliases = {_normalize_header(name) for name in names}
        for row in rows:
            for key in normalized_aliases:
                value = _csv_float(row.get(key))
                if value is not None:
                    if unit == "percent" and "ratio" in key and 0 <= value <= 1:
                        value *= 100
                    values.append(value)
                    break
        result[canonical] = _metric(
            statistics.fmean(values) if values else None,
            source=source,
            unit=unit,
            scope="case_kernel_samples",
            additive=False,
            reason=unavailable_reason,
        )
    return result


def _first_alias_value(
    row: dict[str, Any],
    aliases: Sequence[str],
) -> tuple[float | None, bool]:
    present = False
    for alias in aliases:
        if alias not in row:
            continue
        present = True
        value = _csv_float(row.get(alias))
        if value is not None:
            return value, True
    return None, present


def _sum_alias_values(
    row: dict[str, Any],
    aliases: Sequence[str],
) -> tuple[float | None, bool]:
    """Return the sum and whether at least one usable alias was present."""
    values: list[float] = []
    present = False
    for alias in aliases:
        if alias not in row:
            continue
        present = True
        value = _csv_float(row.get(alias))
        if value is not None:
            values.append(value)
    return (sum(values) if values else None), present


def _memory_bytes_for_row(
    row: dict[str, Any],
    direction: str,
) -> float | None:
    aliases = _MEMORY_BYTE_ALIASES[direction]
    kb_value, kb_present = _sum_alias_values(row, aliases["kb"])
    if kb_present and kb_value is not None:
        # AscendC labels these counters KB; normalize to byte units.
        return kb_value * 1024.0
    byte_value, byte_present = _first_alias_value(row, aliases["bytes"])
    return byte_value if byte_present else None


def _canonical_memory_metrics(
    rows: Sequence[dict[str, Any]],
    *,
    source: str,
    unavailable_reason: str,
) -> dict[str, dict[str, Any]]:
    """Normalize MemoryAccess counters and derive bandwidth when possible."""
    result = _canonical_metrics(
        rows,
        _MEMORY_METRICS,
        source=source,
        unavailable_reason=unavailable_reason,
    )
    if rows:
        for name, description in (
            (
                "memory_bandwidth_utilization_pct",
                "a memory-bandwidth utilization field",
            ),
            ("l2_hit_rate_pct", "an L2 hit-rate field"),
        ):
            if not result[name].get("available"):
                result[name]["reason"] = (
                    f"{source} does not expose {description}"
                )

    for direction, canonical in (
        ("read", "gm_read_bytes"),
        ("write", "gm_write_bytes"),
    ):
        values = [
            value
            for row in rows
            if (value := _memory_bytes_for_row(row, direction)) is not None
        ]
        result[canonical] = _metric(
            statistics.fmean(values) if values else None,
            source=source,
            unit="bytes",
            scope="case_kernel_samples",
            additive=False,
            reason=unavailable_reason,
        )

    for direction, canonical in (
        ("read", "gm_read_bandwidth_gbps"),
        ("write", "gm_write_bandwidth_gbps"),
    ):
        if result[canonical].get("available"):
            continue
        rates: list[float] = []
        for row in rows:
            bytes_value = _memory_bytes_for_row(row, direction)
            duration_us = _csv_float(row.get("duration_us"))
            if bytes_value is None or duration_us is None or duration_us <= 0:
                continue
            # bytes/us divided by 1000 equals decimal GB/s.
            rates.append(bytes_value / duration_us / 1000.0)
        result[canonical] = _metric(
            statistics.fmean(rates) if rates else None,
            source=f"{source}+Duration(us)",
            unit="GB/s",
            scope="case_kernel_samples",
            additive=False,
            reason=(
                f"{unavailable_reason}; bytes and positive Duration(us) "
                "are required to derive bandwidth"
            ),
        )
    return result


def _metric_value(metric: dict[str, Any]) -> float | None:
    return _csv_float(metric.get("value")) if metric.get("available") else None


def _runtime_bytes_value(metric: dict[str, Any]) -> float | None:
    value = _metric_value(metric)
    if value is None:
        return None
    unit = str(metric.get("unit") or "").strip().lower()
    if unit in {"kb", "kib"}:
        return value * 1024.0
    if unit in {"mb", "mib"}:
        return value * 1024.0**2
    if unit in {"gb", "gib"}:
        return value * 1024.0**3
    if unit in {"b", "byte", "bytes"}:
        return value
    return None


def _diagnose(
    timeline: dict[str, Any],
    pipeline: dict[str, dict[str, Any]],
    memory: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    compute_values = [_metric_value(pipeline[name]) for name in ("vector_activity_pct", "cube_activity_pct")]
    compute = max((value for value in compute_values if value is not None), default=None)
    movement_values = [_metric_value(pipeline[name]) for name in ("mte2_activity_pct", "mte3_activity_pct")]
    memory_util = _metric_value(memory["memory_bandwidth_utilization_pct"])
    movement = max((value for value in movement_values + [memory_util] if value is not None), default=None)
    busy = _metric_value(timeline["device_busy_union_us"])
    wrapper = _metric_value(timeline["host_wrapper_span_us"])
    gap = _metric_value(timeline["kernel_gap_us"])
    busy_ratio = busy / wrapper * 100 if busy is not None and wrapper and wrapper > 0 else None
    overhead_ratio = gap / wrapper * 100 if gap is not None and wrapper and wrapper > 0 else None

    kind = "unknown"
    evidence: list[str] = []
    recommendation = "Collect both PipeUtilization and MemoryAccess passes before choosing an optimization direction."
    if compute is not None and movement is not None and compute >= 70 and movement < 50:
        kind = "compute_bound"
        evidence = [f"compute activity={compute:.2f}%", f"movement activity={movement:.2f}%"]
        recommendation = "Prioritize vector/cube instruction efficiency, tiling, and compute pipeline occupancy."
    elif compute is not None and movement is not None and movement >= 70 and compute < 70:
        kind = "memory_bound"
        evidence = [f"movement activity={movement:.2f}%", f"compute activity={compute:.2f}%"]
        recommendation = "Prioritize data reuse, contiguous transfers, tiling, and GM/UB traffic reduction."
    elif overhead_ratio is not None and busy_ratio is not None and overhead_ratio >= 30 and busy_ratio <= 70:
        kind = "launch_bound"
        evidence = [f"host/gap share={overhead_ratio:.2f}%", f"device busy share={busy_ratio:.2f}%"]
        recommendation = "Prioritize kernel fusion, launch-count reduction, and removing host/device synchronization gaps."
    elif compute is not None and movement is not None:
        kind = "mixed"
        evidence = [f"compute activity={compute:.2f}%", f"movement activity={movement:.2f}%"]
        recommendation = "Use the dominant kernel and its pipe metrics; optimize compute and data movement together."
    return {
        "rule_version": 1,
        "bottleneck": kind,
        "evidence": evidence,
        "recommendation": recommendation,
        "confidence": "unknown",
    }


def _runtime_metric(raw: Any, *, name: str, scope: str = "case_kernel") -> dict[str, Any]:
    value = raw if isinstance(raw, dict) else {"available": raw is not None, "value": raw}
    available = bool(value.get("available", value.get("value") is not None))
    number = _csv_float(value.get("value")) if available else None
    source_column = str(value.get("source_column") or name)
    unit = str(value.get("unit") or "raw")
    result = _metric(
        number,
        source=f"profile_summary:{source_column}",
        unit=unit,
        scope=scope,
        additive=False,
        reason=str(value.get("reason") or "runtime profiler metric is unavailable"),
    )
    for field in ("sample_count", "source_columns", "selection", "collection_pass"):
        if value.get(field) is not None:
            result[field] = value[field]
    if "collection_pass" not in result and "::" in name:
        prefix = name.split("::", 1)[0]
        if prefix in {"pipe", "memory"}:
            result["collection_pass"] = prefix
    result["source_column"] = source_column
    return result


def _runtime_kernel(raw: dict[str, Any]) -> dict[str, Any]:
    duration = raw.get("duration_us") if isinstance(raw.get("duration_us"), dict) else {}
    metrics_raw = dict(raw.get("metrics")) if isinstance(raw.get("metrics"), dict) else {}
    # Existing runtime summaries retain this explicitly named export in raw
    # counters. It measures core execution occupancy, not MAC pipe activity.
    for field in ("pipe_raw_metrics", "raw_metrics"):
        values = raw.get(field)
        if not isinstance(values, dict):
            continue
        for name, value in values.items():
            if _normalize_header(str(name).split("::")[-1]) in {"cube_utilization", "cube_utilization_pct"}:
                if isinstance(value, dict) and (field == "pipe_raw_metrics" or str(name).startswith("pipe::")):
                    value = {**value, "collection_pass": "pipe"}
                metrics_raw.setdefault("cube_core_utilization_pct", value)
    cube = metrics_raw.get("cube_active_pct")
    if isinstance(cube, dict) and "cube_utilization" in _normalize_header(str(cube.get("source_column") or "")):
        metrics_raw.setdefault("cube_core_utilization_pct", cube)
        metrics_raw["cube_active_pct"] = {
            "available": False, "reason": "exported cube_utilization is core occupancy, not MAC instruction activity"
        }
    metrics = {
        name: _runtime_metric(
            metrics_raw.get(
                name,
                {"available": False, "reason": "metric is not supported by the collected profiler pass"},
            ),
            name=name,
        )
        for name in _RUNTIME_METRIC_NAMES
    }
    raw_metrics: dict[str, Any] = {}
    for field, prefix in (
        ("pipe_raw_metrics", "pipe"),
        ("memory_raw_metrics", "memory"),
        ("raw_metrics", "generic"),
    ):
        values = raw.get(field)
        if not isinstance(values, dict):
            continue
        for name, value in values.items():
            if len(raw_metrics) >= MAX_METRICS_PER_KERNEL:
                break
            raw_name = str(name)
            qualified = raw_name if "::" in raw_name else f"{prefix}::{raw_name}"
            raw_metrics[qualified] = _runtime_metric(value, name=qualified)
    cv = _csv_float(duration.get("cv_pct"))
    return {
        "name": str(raw.get("name") or "unknown"),
        "types": list(raw.get("types") or [])[:16],
        "accelerator_cores": list(raw.get("accelerator_cores") or [])[:16],
        "block_dims": list(raw.get("block_dims") or [])[:16],
        "mix_block_dims": list(raw.get("mix_block_dims") or [])[:16],
        "source": "profile_summary.profile.kernels",
        "launch_count": _metric(
            _csv_float(raw.get("launch_count")),
            source="profile_summary",
            unit="count",
            scope="case_kernel",
            additive=True,
        ),
        "duration_us": {
            name: _metric(
                _csv_float(duration.get(name)),
                source="profile_summary",
                unit="us",
                scope="case_kernel_launches",
                additive=True,
            )
            for name in ("p50", "p90", "p99", "mean", "stddev")
        },
        "cv_pct": _metric(
            cv,
            source="profile_summary",
            unit="percent",
            scope="case_kernel_launches",
            additive=False,
            reason="at least two representative launch samples are required",
        ),
        "representative_per_step": _metric(
            _csv_float(duration.get("representative_per_step")),
            source="profile_summary",
            unit="us",
            scope="case_kernel_representative_step",
            additive=True,
            reason="runtime did not expose a representative per-step duration",
        ),
        "serial_share_pct": _metric(
            _csv_float(raw.get("serial_share_pct")),
            source="profile_summary",
            unit="percent",
            scope="case_serial_kernel_median_sum",
            additive=True,
        ),
        "share_semantics": "share of the sum of representative per-kernel durations; not a multi-stream critical-path share",
        "stream_ids": list(raw.get("stream_ids") or [])[:16],
        "task_ids": list(raw.get("task_ids") or [])[:16],
        "hardware_metrics": metrics,
        "raw_hardware_metrics": raw_metrics,
        "raw_hardware_metrics_truncated": max(
            0,
            sum(len(raw.get(field) or {}) for field in ("pipe_raw_metrics", "memory_raw_metrics", "raw_metrics"))
            - len(raw_metrics),
        ),
    }


def _runtime_timeline(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    reason = str(raw.get("reason") or "runtime could not infer a repeated per-step timeline")
    available = raw.get("available") is True
    result = {
        "step_count": _metric(
            _csv_float(raw.get("step_count")) if available else None,
            source="profile_summary",
            unit="count",
            scope="case",
            additive=False,
            reason=reason,
        )
    }
    for name in ("device_span_us", "device_busy_union_us", "kernel_gap_us", "kernel_overlap_us"):
        result[name] = _metric(
            _csv_float(raw.get(name)) if available else None,
            source="profile_summary",
            unit="us",
            scope="case_representative_step",
            additive=False,
            reason=reason,
        )
    for source_name, target_name in (
        ("host_wrapper_us", "host_wrapper_span_us"),
        ("launch_to_device_us", "launch_to_device_us"),
        ("host_device_overlap_us", "host_device_overlap_us"),
    ):
        value = raw.get(source_name)
        if isinstance(value, dict):
            result[target_name] = _runtime_metric(value, name=source_name, scope="case")
        else:
            result[target_name] = _metric(
                _csv_float(value),
                source="profile_summary",
                unit="us",
                scope="case",
                additive=False,
                reason=reason,
            )
    result["kernel_sum_us"] = _metric(
        _csv_float(raw.get("kernel_sum_us")),
        source="profile_summary",
        unit="us",
        scope="case_representative_step",
        additive=True,
        reason=reason,
    )
    result["step_inference"] = raw.get("step_inference")
    return result


def _merge_runtime_case(normalized: dict[str, Any], runtime_case: dict[str, Any]) -> None:
    profile = runtime_case.get("profile") if isinstance(runtime_case.get("profile"), dict) else {}
    runtime_kernels = [item for item in profile.get("kernels") or [] if isinstance(item, dict)]
    if runtime_kernels:
        normalized["kernels"] = [_runtime_kernel(item) for item in runtime_kernels[:MAX_KERNELS]]
        normalized["kernels_truncated"] = max(
            int(profile.get("kernels_truncated") or 0), len(runtime_kernels) - MAX_KERNELS
        )
        for runtime_name, case_name in _RUNTIME_CASE_METRIC_MAP.items():
            is_volume = case_name in {"gm_read_bytes", "gm_write_bytes"}
            values = [
                (
                    _runtime_bytes_value(kernel["hardware_metrics"][runtime_name])
                    if is_volume
                    else _metric_value(kernel["hardware_metrics"][runtime_name])
                )
                for kernel in normalized["kernels"]
            ]
            available = [value for value in values if value is not None]
            target = normalized["pipeline"] if case_name in _PIPE_METRICS else normalized["memory"]
            prior = target.get(case_name)
            if not available and prior:
                continue
            runtime_units = [
                kernel["hardware_metrics"][runtime_name].get("unit")
                for kernel in normalized["kernels"]
                if kernel["hardware_metrics"][runtime_name].get("available")
            ]
            unit = (
                "bytes"
                if is_volume
                else (runtime_units[0] if runtime_units else None)
                or (prior or {}).get("unit")
                or "raw"
            )
            target[case_name] = _metric(
                max(available) if available else None,
                source="profile_summary.kernel.metrics",
                unit=unit,
                scope="case_kernel_max",
                additive=False,
                reason="no selected kernel exposed this metric",
            )

        for volume_name, bandwidth_name in (
            ("gm_read_volume", "gm_read_bandwidth_gbps"),
            ("gm_write_volume", "gm_write_bandwidth_gbps"),
        ):
            if normalized["memory"][bandwidth_name].get("available"):
                continue
            rates: list[float] = []
            for kernel in normalized["kernels"]:
                volume = _runtime_bytes_value(
                    kernel["hardware_metrics"][volume_name]
                )
                durations = kernel.get("duration_us") or {}
                duration_us = _metric_value(durations.get("mean"))
                if duration_us is None:
                    duration_us = _metric_value(durations.get("p50"))
                if volume is None or duration_us is None or duration_us <= 0:
                    continue
                rates.append(volume / duration_us / 1000.0)
            if rates:
                normalized["memory"][bandwidth_name] = _metric(
                    max(rates),
                    source="profile_summary.kernel.metrics+Duration(us)",
                    unit="GB/s",
                    scope="case_kernel_max",
                    additive=False,
                )
    timeline = _runtime_timeline(profile.get("timeline"))
    if timeline:
        normalized["timeline"] = timeline
    max_cv = _csv_float(profile.get("max_kernel_cv_pct"))
    if "unstable" in profile and profile["unstable"] is None and max_cv is None:
        normalized["stability"] = {"status": "unknown", "max_kernel_cv_pct": _unavailable("insufficient repeated samples"),
                                   "threshold_pct": 5.0}
    elif max_cv is not None:
        normalized["stability"] = {
            "status": "unstable" if bool(profile.get("unstable")) else "stable",
            "max_kernel_cv_pct": _metric(
                max_cv,
                source="profile_summary",
                unit="percent",
                scope="case",
                additive=False,
            ),
            "threshold_pct": 5.0,
        }
    deviation = _csv_float(profile.get("profiler_deviation_pct"))
    if deviation is not None:
        normalized["profiler_perturbation"] = {
            "status": "perturbed" if bool(profile.get("perturbed")) else "acceptable",
            "difference_pct": _metric(
                deviation,
                source="profile_summary",
                unit="percent",
                scope="case",
                additive=False,
            ),
            "threshold_pct": 10.0,
        }
    if isinstance(profile.get("diagnosis"), dict):
        normalized["diagnosis"] = dict(profile["diagnosis"])
        if profile.get("confidence") is not None:
            normalized["measurement_confidence"] = profile["confidence"]
            normalized["diagnosis"]["confidence"] = (
                "unknown" if normalized["diagnosis"].get("bottleneck") == "unknown" else profile["confidence"]
            )
    normalized["semantics"] = {**(profile.get("semantics") or {}), **METRIC_SEMANTICS}
    normalized["profile_status"] = profile.get("status")
    pass_payload = profile.get("passes")
    if isinstance(pass_payload, dict):
        def pass_ok(name: str) -> bool:
            value = pass_payload.get(name)
            return isinstance(value, dict) and value.get("status") == "ok"
    else:
        pass_rows = [item for item in pass_payload or [] if isinstance(item, dict)]

        def pass_ok(name: str) -> bool:
            return any(item.get("name") == name and item.get("status") == "ok" for item in pass_rows)

    pipe_names = [name for name, target in _RUNTIME_CASE_METRIC_MAP.items() if target in _PIPE_METRICS]
    memory_names = [name for name in _RUNTIME_METRIC_NAMES if name not in pipe_names]
    pipe_available = any(
        kernel["hardware_metrics"][name].get("available")
        or any(str(raw_name).startswith("pipe::") for raw_name in kernel["raw_hardware_metrics"])
        for kernel in normalized["kernels"]
        for name in pipe_names
    ) if normalized.get("kernels") else False
    memory_available = any(
        kernel["hardware_metrics"][name].get("available")
        or any(str(raw_name).startswith("memory::") for raw_name in kernel["raw_hardware_metrics"])
        for kernel in normalized["kernels"]
        for name in memory_names
    ) if normalized.get("kernels") else False
    complete = pass_ok("pipe") and pass_ok("memory") and pipe_available and memory_available
    if profile.get("status") == "ok" and complete:
        normalized["status"] = "ok"
        normalized["partial_reasons"] = []
    elif profile.get("status"):
        normalized["status"] = "partial"
        missing = []
        if not pass_ok("pipe") or not pipe_available:
            missing.append("PipeUtilization pass did not expose a usable hardware metric")
        if not pass_ok("memory") or not memory_available:
            missing.append("MemoryAccess pass did not expose a usable hardware metric")
        normalized["partial_reasons"] = sorted(
            set(normalized.get("partial_reasons") or [])
            | {f"runtime profile status is {profile.get('status')}"}
            | set(missing)
        )


def _apply_confidence(case: dict[str, Any]) -> None:
    case["semantics"] = {**(case.get("semantics") or {}), **METRIC_SEMANTICS}
    pipe_complete = all(
        item.get("available") for name, item in case["pipeline"].items()
        if name != "cube_core_utilization_pct"
    )
    memory_present = any(item.get("available") for item in case["memory"].values())
    stable = case["stability"]["status"] == "stable"
    unperturbed = case["profiler_perturbation"]["status"] == "acceptable"
    if case['diagnosis']['bottleneck'] == 'unknown':
        case['diagnosis']['confidence'] = 'unknown'
    elif pipe_complete and memory_present and stable and unperturbed:
        case["diagnosis"]["confidence"] = "high"
    elif (pipe_complete or memory_present) and case["diagnosis"]["bottleneck"] != "unknown":
        case["diagnosis"]["confidence"] = "medium"
    elif case["diagnosis"]["bottleneck"] != "unknown":
        case["diagnosis"]["confidence"] = "low"
