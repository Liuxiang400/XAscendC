"""One isolated execution policy with explicit memory-input provenance."""

from __future__ import annotations
import json
import os
from pathlib import Path
from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.isolated_runtime import dependency_release
from control_plane.memory.patterns import PATTERNS_SHA256, RECALL_SCOPE


def prepare_experiment(config, run_dir, *, profile=None):
    settings = config.setdefault("experiment", {})
    settings.setdefault("memory_ids", [])
    if not isinstance(settings["memory_ids"], list) or any(
        not isinstance(item, str) for item in settings["memory_ids"]
    ):
        raise ValueError("experiment.memory_ids must be a list of record IDs")
    root = Path(__file__).resolve().parents[1]
    for required_path in (
        "evaluation_runtime_root",
        "evaluation_harness_root",
        "isolation_launcher",
    ):
        if not settings.get(required_path):
            raise ValueError(f"isolated execution requires experiment.{required_path}")
        path = Path(settings[required_path]).expanduser()
        settings[required_path] = str(
            (path if path.is_absolute() else root / path).resolve()
        )
    if profile is not None and not profile.host_mode:
        raise ValueError("isolated evaluation currently requires host_staged_eval")
    run_dir = Path(run_dir)
    manifest = run_dir / "experiment.json"
    existing = json.loads(manifest.read_text()) if manifest.exists() else None
    payload = {
        "isolated": True,
        "memory_ids": settings["memory_ids"],
        "evaluation_runtime_root": settings["evaluation_runtime_root"],
        "evaluation_harness_root": settings["evaluation_harness_root"],
        "isolation_launcher": settings["isolation_launcher"],
        "runtime_read_roots": settings.get("runtime_read_roots", []),
    }
    if (config.get("controller") or {}).get("kind") == "mcts":
        payload["experience_recall"] = {"scope": RECALL_SCOPE, "patterns_sha256": PATTERNS_SHA256}
    skillbook = (config.get("agent") or {}).get("skillbook")
    if skillbook:
        payload["memory_backend"] = {
            "name": "skillbook",
            "scope": "shared_live",
            "memory_root": skillbook["memory_root"],
        }
        if skillbook.get("source_run_dirs") is not None:
            payload["memory_backend"]["source_run_dirs"] = skillbook["source_run_dirs"]
        payload["memory_ids"] = []
    if existing is not None and (
        any(existing.get(field) != value for field, value in payload.items())
        or existing.get("experience_recall") != payload.get("experience_recall")
        or existing.get("memory_backend") != payload.get("memory_backend")
    ):
        raise ValueError("experiment inputs changed on resume; use a new run directory")
    # Both live controller entrypoints supply a profile. Manifest-only callers
    # without a profile retain full worker verification instead of publication.
    # Regenerate on every controller start/resume; never trust config-supplied
    # digests or a previous process's record after administrator updates.
    if profile is not None:
        payload["dependency_release"] = dependency_release(payload)
    atomic_write_json(manifest, payload)
    os.environ["ASCEND_EXP_EXPERIMENT_POLICY"] = str(manifest.resolve())
    return payload
