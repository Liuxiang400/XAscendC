"""Shared extraction of bounded kernel metrics from controller profile reports."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

AVAILABLE_PROFILE_STATUSES = frozenset(
    {"ok", "collected", "already_collected", "cached", "partial"}
)
_CUBE_NAME_TOKENS = ("cube", "matmul", "gemm", "mmad")


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _metric_number(entry: Any) -> Optional[float]:
    if isinstance(entry, Mapping):
        if entry.get("available") is False:
            return None
        return _finite_number(entry.get("value"))
    return _finite_number(entry)


def _metric_percent(entry: Any) -> Optional[float]:
    if isinstance(entry, Mapping):
        if entry.get("available") is False:
            return None
        val = _finite_number(entry.get("value"))
        unit = str(entry.get("unit") or "").strip().lower()
    else:
        val = _finite_number(entry)
        unit = ""
    if val is None:
        return None
    if unit == "percent":
        return val
    return val * 100.0 if 0.0 < val <= 1.0 else val


def _extract_ratio(
    kernel: Mapping[str, Any],
    raw_keys: Sequence[str],
    hw_keys: Sequence[str],
) -> Optional[float]:
    for key in raw_keys:
        if key in kernel:
            val = _metric_percent(kernel.get(key))
            if val is not None:
                return val
    raw_hw = kernel.get("raw_hardware_metrics")
    if isinstance(raw_hw, Mapping):
        for prefix in ("pipe::", "generic::", ""):
            for key in raw_keys:
                if f"{prefix}{key}" in raw_hw:
                    val = _metric_percent(raw_hw[f"{prefix}{key}"])
                    if val is not None:
                        return val
    hw = kernel.get("hardware_metrics")
    if isinstance(hw, Mapping):
        for key in hw_keys:
            if key in hw:
                val = _metric_percent(hw[key])
                if val is not None:
                    return val
    return None


def _accelerator_cores(raw_cores: Any) -> List[str]:
    if isinstance(raw_cores, str):
        raw_cores = [raw_cores]
    if not isinstance(raw_cores, (list, tuple)):
        return []
    cores: List[str] = []
    for item in raw_cores:
        if isinstance(item, str):
            text = item.strip()
            if text:
                cores.append(text)
    return cores


def _block_dims(raw_dims: Any) -> List[float | int]:
    if isinstance(raw_dims, (int, float)) and not isinstance(raw_dims, bool):
        raw_dims = [raw_dims]
    if not isinstance(raw_dims, (list, tuple)):
        return []
    dims: List[float | int] = []
    for item in raw_dims:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            dims.append(item)
        else:
            num = _finite_number(item)
            if num is not None:
                dims.append(num)
    return dims


def profile_status(
    profile: Optional[Mapping[str, Any]], fallback_status: str = ""
) -> str:
    raw = profile.get("status") if isinstance(profile, Mapping) else ""
    return str(raw or fallback_status or "").strip().lower()


def profile_is_available(
    profile: Optional[Mapping[str, Any]], fallback_status: str = ""
) -> bool:
    return (
        isinstance(profile, Mapping)
        and profile_status(profile, fallback_status) in AVAILABLE_PROFILE_STATUSES
    )


def extract_profile_kernels(
    profile: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Extract normalized per-kernel timing and pipe metrics from a profile report."""
    if not isinstance(profile, Mapping):
        return []
    rows: List[Dict[str, Any]] = []
    for case in profile.get("cases") or ():
        if not isinstance(case, Mapping):
            continue
        case_number = case.get("case_number")
        if case_number is None:
            case_number = case.get("case_id")
        for kernel in case.get("kernels") or ():
            if not isinstance(kernel, Mapping):
                continue
            duration = kernel.get("duration_us")
            p50 = (
                _metric_number(duration.get("p50"))
                if isinstance(duration, Mapping)
                else None
            )
            if p50 is None:
                p50 = _metric_number(
                    kernel.get("p50_us")
                    if "p50_us" in kernel
                    else kernel.get("duration_p50_us")
                )
            raw_cores = (
                kernel.get("accelerator_cores")
                if kernel.get("accelerator_cores") is not None
                else kernel.get("accelerator_core")
            )
            raw_mix_dims = (
                kernel.get("mix_block_dims")
                if kernel.get("mix_block_dims") is not None
                else kernel.get("mix_block_dim")
            )
            cores = _accelerator_cores(raw_cores)
            cores_upper = {core.upper() for core in cores}
            name = str(kernel.get("name") or "unknown")
            aic_mac_ratio = _extract_ratio(
                kernel,
                ("aic_mac_ratio", "aic_cube_ratio", "mac_ratio", "cube_ratio"),
                ("cube_active_pct", "cube_activity_pct", "cube_core_utilization_pct"),
            )
            aic_mte1_ratio = _extract_ratio(
                kernel,
                ("aic_mte1_ratio", "mte1_ratio"),
                ("mte1_active_pct", "mte1_activity_pct"),
            )
            aic_fixpipe_ratio = _extract_ratio(
                kernel,
                ("aic_fixpipe_ratio", "fixpipe_ratio", "fix_pipe_ratio"),
                ("fixpipe_active_pct", "fixpipe_activity_pct"),
            )
            is_cube_or_mix = (
                "AI_CUBE" in cores_upper
                or "MIX_AIC" in cores_upper
                or aic_mac_ratio is not None
                or aic_mte1_ratio is not None
                or aic_fixpipe_ratio is not None
                or any(token in name.lower() for token in _CUBE_NAME_TOKENS)
            )
            aic_mte2_ratio = _extract_ratio(kernel, ("aic_mte2_ratio",), ())
            if aic_mte2_ratio is None and is_cube_or_mix:
                aic_mte2_ratio = _extract_ratio(
                    kernel,
                    ("mte2_ratio",),
                    ("mte2_active_pct", "mte2_activity_pct"),
                )
            rows.append(
                {
                    "case_number": case_number,
                    "name": name,
                    "accelerator_cores": cores,
                    "block_dims": _block_dims(kernel.get("block_dims")),
                    "mix_block_dims": _block_dims(raw_mix_dims),
                    "launch_count": _metric_number(kernel.get("launch_count")),
                    "p50_us": p50,
                    "aiv_vec_ratio": _extract_ratio(
                        kernel,
                        ("aiv_vec_ratio", "vec_ratio", "vector_ratio"),
                        ("vector_active_pct", "vector_activity_pct"),
                    ),
                    "aiv_scalar_ratio": _extract_ratio(
                        kernel,
                        ("aiv_scalar_ratio", "scalar_ratio"),
                        ("scalar_active_pct", "scalar_activity_pct"),
                    ),
                    "aiv_mte2_ratio": _extract_ratio(
                        kernel,
                        ("aiv_mte2_ratio", "mte2_ratio"),
                        ("mte2_active_pct", "mte2_activity_pct"),
                    ),
                    "aic_mac_ratio": aic_mac_ratio,
                    "aic_mte1_ratio": aic_mte1_ratio,
                    "aic_mte2_ratio": aic_mte2_ratio,
                    "aic_fixpipe_ratio": aic_fixpipe_ratio,
                }
            )
    return rows


def detect_profile_hotspot(
    profile: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Identify single-block parallelism or scalar-bound compute hotspots."""
    kernels = extract_profile_kernels(profile)
    single_block = [
        k for k in kernels if k["block_dims"] and 0 < max(k["block_dims"]) <= 1
    ]
    if single_block:
        top = max(single_block, key=lambda k: k["p50_us"] if k["p50_us"] is not None else -1.0)
        return {
            "kind": "parallelism",
            "case_number": top["case_number"],
            "kernel_name": top["name"],
            "block_dims": top["block_dims"],
            "p50_us": top["p50_us"],
        }
    scalar_hot = [
        k
        for k in kernels
        if k["aiv_scalar_ratio"] is not None and k["aiv_scalar_ratio"] >= 50.0
    ]
    if scalar_hot:
        top = max(scalar_hot, key=lambda k: k["p50_us"] if k["p50_us"] is not None else -1.0)
        return {
            "kind": "compute",
            "case_number": top["case_number"],
            "kernel_name": top["name"],
            "aiv_scalar_ratio": top["aiv_scalar_ratio"],
            "p50_us": top["p50_us"],
        }
    return None
