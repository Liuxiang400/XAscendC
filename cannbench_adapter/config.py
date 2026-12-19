from __future__ import annotations

import json
import os
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = ROOT / "control_plane" / "config" / "experiment.json.example"

DOCKER_RUNTIME_BACKEND = "official_docker_staged_eval"
HOST_RUNTIME_BACKEND = "host_staged_eval"
RUNTIME_BACKENDS = (DOCKER_RUNTIME_BACKEND, HOST_RUNTIME_BACKEND)

# Transport the diagnostic profiler launches with.  ``PROFILER_RUNTIME_ENV``
# carries a transport pinned by the job environment (Slurm exports ``slurm``);
# without a pin ``runtime.profiler_transport`` selects it directly, else the
# profiler backend shape decides (host backend -> host, container -> docker).
RUNTIME_DOCKER = "docker"
RUNTIME_SLURM = "slurm"
RUNTIME_HOST = "host"
PROFILER_TRANSPORTS = (RUNTIME_DOCKER, RUNTIME_HOST, RUNTIME_SLURM)
PROFILER_RUNTIME_ENV = "ASCEND_EXP_PROFILER_RUNTIME"


def _validated_choice(value: str, allowed: tuple[str, ...], key: str) -> str:
    if value not in allowed:
        raise ValueError(
            f"cannbench.runtime.{key} must be one of {list(allowed)}; got {value!r}"
        )
    return value


@dataclass(frozen=True)
class CannBenchProfile:
    slug: str
    version: str
    hardware: str
    expected_operators: int
    expected_cases: int
    release_api: str
    reference_url: str
    repository: Path
    state_root: Path
    scaffold: str
    max_zip_bytes: int
    docker_image: str
    runtime_backend: str = DOCKER_RUNTIME_BACKEND
    profiler_backend: str = DOCKER_RUNTIME_BACKEND
    profiler_transport: str | None = None
    scaffold_revision: str | None = None
    # Explicit frozen official SDK material; never inferred from the vendor tree.
    api_reference_manifest: Path | None = None
    # One monotonic deadline for the whole candidate evaluation flow
    # (compile + correctness + gate + performance + merge).  Every phase,
    # device-lock wait and retry draws on the same remaining budget.
    evaluation_timeout_seconds: float = 1800.0
    # Inner per-case budget forwarded to the launcher
    # (``--correctness-timeout-per-case`` / ``--performance-timeout-per-case``;
    # the legacy launcher flag is named ``--timeout-per-process`` and the harness
    # maps it to its TaskUnit per-operator timeout).
    correctness_process_timeout_seconds: float = 300.0
    performance_process_timeout_seconds: float = 300.0
    # Reserved out of the candidate deadline for process-group kill/drain.
    termination_reserve_seconds: float = 15.0
    # Bounded performance gate (``cannbench.runtime.performance_gate_*``).
    # Disabled by default so the adapter keeps its single staged-evaluation
    # semantics unless a condition explicitly opts in.
    performance_gate_enabled: bool = False
    performance_gate_threshold_us: float = 1_000_000.0
    # Gate sampling phase budget only; compile/correctness are not inside it.
    performance_gate_timeout_seconds: float = 120.0
    performance_gate_warmup: int = 1
    performance_gate_repeat: int = 1
    performance_gate_case: int | None = None

    def __post_init__(self):
        for key in (
            "evaluation_timeout_seconds",
            "correctness_process_timeout_seconds",
            "performance_process_timeout_seconds",
            "termination_reserve_seconds",
            "performance_gate_threshold_us",
            "performance_gate_timeout_seconds",
        ):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
        if self.termination_reserve_seconds >= self.evaluation_timeout_seconds:
            raise ValueError(
                "termination_reserve_seconds must be smaller than evaluation_timeout_seconds"
            )
        if self.performance_gate_warmup < 0:
            raise ValueError('performance_gate_warmup must be non-negative')
        if self.performance_gate_repeat < 1:
            raise ValueError('performance_gate_repeat must be positive')
        if self.performance_gate_case is not None and self.performance_gate_case < 1:
            raise ValueError('performance_gate_case must be a positive public case number')

    @property
    def lock_path(self) -> Path:
        return self.state_root / self.slug / self.version / "lock.json"

    @property
    def host_mode(self) -> bool:
        return self.runtime_backend == HOST_RUNTIME_BACKEND

    @property
    def effective_profiler_transport(self) -> str:
        """Effective transport for the diagnostic profiler (env pin resolved).

        A transport pinned by the job environment wins; otherwise an explicit
        ``runtime.profiler_transport`` wins; otherwise the profiler backend
        shape decides (host backend -> host, container backend -> docker).
        """
        pinned = os.environ.get(PROFILER_RUNTIME_ENV)
        if pinned:
            return _validated_choice(pinned, PROFILER_TRANSPORTS, "profiler_transport(env)")
        if self.profiler_transport:
            return self.profiler_transport
        if self.profiler_backend == HOST_RUNTIME_BACKEND:
            return RUNTIME_HOST
        return RUNTIME_DOCKER


def resolve_launcher(profile: CannBenchProfile) -> str:
    """Staged-eval launcher: explicit override wins, else the bundled docker script."""
    return os.environ.get("ASCEND_EXP_EVAL_LAUNCHER") or str(
        ROOT / "scripts" / "host_eval_launcher.sh" if profile.host_mode
        else profile.repository / "docker" / "eval" / "run.sh"
    )


def _resolve_path(value: str, env_name: str) -> Path:
    override = os.environ.get(env_name)
    path = Path(os.path.expanduser(override or value))
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _optional_int(value) -> int | None:
    return None if value is None else int(value)


def _api_reference_path(value) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("cannbench.api_reference_manifest must be a nonempty path or null")
    path = Path(value).expanduser()
    # Keep a manifest-file symlink visible to the snapshot validator.
    return (path if path.is_absolute() else ROOT / path).absolute()


def load_profile(path: Path | str = DEFAULT_PROFILE) -> CannBenchProfile:
    profile_path = Path(path)
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    data = data.get("cannbench", data)
    benchmark = data["benchmark"]
    runtime = data["runtime"]
    return CannBenchProfile(
        slug=benchmark["slug"],
        version=benchmark["version"],
        hardware=data["hardware"],
        expected_operators=int(benchmark["expected_operators"]),
        expected_cases=int(benchmark["expected_cases"]),
        release_api=benchmark["release_api"],
        reference_url=benchmark["reference_url"],
        repository=_resolve_path(data["repository"], "CANN_BENCH_REPO"),
        state_root=_resolve_path(data["state_root"], "CANNBENCH_STATE_ROOT"),
        scaffold=data["scaffold"],
        api_reference_manifest=_api_reference_path(data.get("api_reference_manifest")),
        max_zip_bytes=int(data["packaging"]["max_zip_bytes"]),
        docker_image=os.environ.get("CANNBENCH_EVAL_IMAGE", runtime["docker_image"]),
        runtime_backend=_validated_choice(
            str(runtime.get("backend") or DOCKER_RUNTIME_BACKEND),
            RUNTIME_BACKENDS,
            "backend",
        ),
        evaluation_timeout_seconds=float(runtime.get('evaluation_timeout_seconds', 1800)),
        correctness_process_timeout_seconds=float(
            runtime.get("correctness_process_timeout_seconds", 300.0)
        ),
        performance_process_timeout_seconds=float(
            runtime.get("performance_process_timeout_seconds", 300.0)
        ),
        termination_reserve_seconds=float(
            runtime.get("termination_reserve_seconds", 15.0)
        ),
        performance_gate_enabled=bool(runtime.get("performance_gate_enabled", False)),
        performance_gate_threshold_us=float(
            runtime.get("performance_gate_threshold_us", 1_000_000.0)
        ),
        performance_gate_timeout_seconds=float(
            runtime.get("performance_gate_timeout_seconds", 120.0)
        ),
        performance_gate_warmup=int(runtime.get("performance_gate_warmup", 1)),
        performance_gate_repeat=int(runtime.get("performance_gate_repeat", 1)),
        performance_gate_case=_optional_int(runtime.get("performance_gate_case")),
        profiler_backend=_validated_choice(
            str(runtime.get("profiler_backend") or DOCKER_RUNTIME_BACKEND),
            RUNTIME_BACKENDS,
            "profiler_backend",
        ),
        profiler_transport=(
            _validated_choice(
                str(runtime["profiler_transport"]),
                PROFILER_TRANSPORTS,
                "profiler_transport",
            )
            if runtime.get("profiler_transport")
            else None
        ),
        scaffold_revision=str(
            data.get("scaffold_revision")
            or benchmark.get("scaffold_revision")
            or ""
        )
        or None,
    )
