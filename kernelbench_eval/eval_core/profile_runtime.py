"""CANN 8.3-compatible, non-scoring torch-npu profiler collection helpers.

This module deliberately has no dependency on the CANN-Bench profiler image.
It is loaded only by the legacy six-part worker after a successful immutable
build has been selected.
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


PROFILE_WARMUP = 10
PROFILE_ACTIVE = 30
MAX_RUN_BYTES = 1024 * 1024 * 1024
MAX_PROFILE_FILES = 20_000
PASS_METRICS = (("pipe", "PipeUtilization"), ("memory", "MemoryAccess"))


class ProfilerCapabilityError(RuntimeError):
    """The installed torch-npu runtime does not expose a requested metric."""


class ProfileCollectionError(RuntimeError):
    """No profiler pass produced a valid output."""


@dataclass
class PassResult:
    name: str
    metric: str
    raw_dir: str
    status: str = "pending"
    elapsed_s: float = 0.0
    error: str | None = None
    raw_files: list[str] = field(default_factory=list)
    raw_files_truncated: int = 0
    bytes_discovered: int = 0
    output: Any = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric": self.metric,
            "status": self.status,
            "raw_dir": self.raw_dir,
            "elapsed_s": round(self.elapsed_s, 6),
            "error": self.error,
            "profiler_level": "Level1",
            "warmup_steps": PROFILE_WARMUP,
            "active_steps": PROFILE_ACTIVE,
            "raw_files": self.raw_files,
            "raw_files_truncated": self.raw_files_truncated,
            "bytes_discovered": self.bytes_discovered,
        }


def _error(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {message[:2000]}"


def _wait_for_export() -> None:
    """Flush torch-npu's asynchronous text exporter when the API is present."""

    try:
        from torch_npu.profiler.analysis.prof_common_func._multi_process_pool import MultiProcessPool

        MultiProcessPool().close_pool(wait=True)
    except Exception:
        # CANN versions without MultiProcessPool still flush on context exit.
        # A small grace period avoids parsing half-written CSV files.
        time.sleep(1.0)


def _unsupported_feature_reason(raw_dir: Path, metric_name: str) -> str | None:
    """Return CANN's explicit unsupported-feature diagnostic, if it emitted one.

    CANN can produce a partial CSV even when an AiC metric pass is declared
    unsupported in ``incompatible_features.json``.  The CSV must remain raw
    evidence only in that case: callers must not infer MemoryAccess values
    from its incidental columns.
    """

    for path in raw_dir.rglob("incompatible_features.json"):
        try:
            if path.stat().st_size > 1024 * 1024:
                continue
            value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(value, dict):
            continue
        entries = value.get(metric_name)
        if not entries:
            continue
        details: list[str] = []
        for entry in entries if isinstance(entries, list) else [entries]:
            if isinstance(entry, dict) and entry.get("infoLog"):
                details.append(" ".join(str(entry["infoLog"]).split()))
        suffix = f": {details[0][:1000]}" if details else ""
        return f"CANN profiler reports {metric_name} unsupported{suffix}"
    return None


def build_experimental_config(torch_npu, metric_name: str):
    """Return the exact Level1/Text configuration for one profiler pass."""

    profiler = getattr(torch_npu, "profiler", None)
    metrics = getattr(getattr(profiler, "AiCMetrics", None), metric_name, None)
    if metrics is None:
        raise ProfilerCapabilityError(
            f"torch_npu does not support AiCMetrics.{metric_name}"
        )
    export_type = getattr(getattr(profiler, "ExportType", None), "Text", None)
    level = getattr(getattr(profiler, "ProfilerLevel", None), "Level1", None)
    factory = getattr(profiler, "_ExperimentalConfig", None)
    if export_type is None or level is None or factory is None:
        raise ProfilerCapabilityError(
            "torch_npu profiler lacks the Level1/Text experimental-config API"
        )
    return factory(export_type=[export_type], profiler_level=level, aic_metrics=metrics)


class DiagnosticCollector:
    """Collect two independent fixed profiler passes for a single callable."""

    def __init__(
        self,
        case_dir: Path | str,
        *,
        synchronize: Callable[[], None],
        max_bytes: int = MAX_RUN_BYTES,
    ) -> None:
        self.case_dir = Path(case_dir)
        self.case_dir.mkdir(parents=True, exist_ok=True)
        self.synchronize = synchronize
        self.max_bytes = max(0, int(max_bytes))
        self.results: dict[str, PassResult] = {}

    def _inventory(self) -> tuple[int, list[str], int, str | None]:
        total = 0
        files: list[str] = []
        count = 0
        for path in self.case_dir.rglob("*"):
            if not path.is_file():
                continue
            count += 1
            if count <= MAX_PROFILE_FILES:
                files.append(str(path))
            try:
                total += path.stat().st_size
            except OSError:
                continue
            if total > self.max_bytes:
                return total, files, max(0, count - MAX_PROFILE_FILES), "byte budget exceeded"
            if count > MAX_PROFILE_FILES:
                return total, files, count - MAX_PROFILE_FILES, "file-count budget exceeded"
        return total, files, max(0, count - MAX_PROFILE_FILES), None

    def _run_pass(self, name: str, metric_name: str, fn: Callable[[], Any]) -> PassResult:
        import torch
        import torch_npu

        raw_dir = self.case_dir / name
        raw_dir.mkdir(parents=True, exist_ok=True)
        result = PassResult(name=name, metric=metric_name, raw_dir=str(raw_dir))
        started = time.monotonic()
        try:
            experimental_config = build_experimental_config(torch_npu, metric_name)
            activities = [torch_npu.profiler.ProfilerActivity.NPU]
            # CPU activity is required for the end-to-end trace side of the pipe pass.
            if name == "pipe":
                activities.insert(0, torch_npu.profiler.ProfilerActivity.CPU)
            with torch_npu.profiler.profile(
                activities=activities,
                schedule=torch_npu.profiler.schedule(
                    wait=0,
                    warmup=PROFILE_WARMUP,
                    active=PROFILE_ACTIVE,
                    repeat=1,
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(raw_dir)),
                record_shapes=name == "pipe",
                profile_memory=False,
                with_stack=False,
                experimental_config=experimental_config,
            ) as profiler:
                for _ in range(PROFILE_WARMUP + PROFILE_ACTIVE):
                    try:
                        with torch.profiler.record_function("six_part_profile::model_forward"):
                            result.output = fn()
                        with torch.profiler.record_function("six_part_profile::synchronize"):
                            self.synchronize()
                    except Exception:
                        # Keep the schedule balanced so the exporter can flush a partial trace.
                        with contextlib.suppress(Exception):
                            profiler.step()
                        raise
                    profiler.step()
            _wait_for_export()
            unsupported_reason = _unsupported_feature_reason(raw_dir, metric_name)
            if unsupported_reason:
                result.status = "capability_error"
                result.error = unsupported_reason
            else:
                result.status = "ok"
        except Exception as exc:
            result.status = "capability_error" if isinstance(exc, ProfilerCapabilityError) else "failed"
            result.error = _error(exc)
        finally:
            result.elapsed_s = time.monotonic() - started
            total, files, truncated, limit_error = self._inventory()
            result.bytes_discovered = total
            result.raw_files = files
            result.raw_files_truncated = truncated
            if limit_error:
                result.status = "size_limit_exceeded"
                result.error = (
                    f"{name} pass {limit_error}; discovered at least {total} bytes "
                    f"(limit {self.max_bytes})"
                )
        return result

    def run(self, fn: Callable[[], Any]) -> Any:
        latest_output = None
        for name, metric_name in PASS_METRICS:
            result = self._run_pass(name, metric_name, fn)
            self.results[name] = result
            if result.status == "ok":
                latest_output = result.output
            result.output = None
            if result.status == "size_limit_exceeded":
                break
        if latest_output is None:
            details = "; ".join(
                f"{name}: {item.error or item.status}" for name, item in self.results.items()
            )
            raise ProfileCollectionError(f"all diagnostic profiler passes failed ({details})")
        return latest_output

    def public_results(self) -> dict[str, dict[str, Any]]:
        return {name: result.public() for name, result in self.results.items()}


def profile_output_inventory(root: Path | str) -> dict[str, Any]:
    """Bounded metadata-only inventory used by the profile-sidecar manifest."""

    root = Path(root)
    total = 0
    count = 0
    for path in root.rglob("*") if root.is_dir() else ():
        if not path.is_file():
            continue
        count += 1
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return {"root": str(root), "file_count": count, "bytes": total, "limit_bytes": MAX_RUN_BYTES}
