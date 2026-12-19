"""Session clock writer and 4-gate fail-closed timeout salvage helpers."""
from __future__ import annotations

import hashlib
import json
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from cannbench_adapter.agent_feedback import COMPILE_CHECK_VERSION, FEEDBACK_SCHEMA_VERSION
from cannbench_adapter.fsutil import atomic_write_json, read_json
from cannbench_adapter.packaging import source_hash, validate_source
from cannbench_adapter.runtime_identity import runtime_identity
from cannbench_adapter.source_archive import archive_files, source_files, tree_digest
from control_plane.context.candidate_prompts import extract_summary_section
from control_plane.contracts.candidate import CandidateOutput, CandidateRequest
from control_plane.persistence.source_store import SourceStore
from substrate.session import AgentSessionResult


def write_session_clock(
    workspace: Path,
    *,
    remaining_seconds: float,
    enabled: bool,
    ratio: float,
    urgent_seconds: float,
    clock_root: Path,
) -> Optional[Path]:
    """Write controller-owned session clock JSON outside the candidate workspace (0o600)."""
    if not enabled or remaining_seconds <= 0:
        return None
    resolved_ws = workspace.resolve()
    resolved_root = clock_root.resolve()
    if resolved_root == resolved_ws or resolved_ws in resolved_root.parents:
        return None
    resolved_root.mkdir(parents=True, exist_ok=True)
    now_epoch = time.time()
    hard_deadline = now_epoch + float(remaining_seconds)
    soft_epoch = now_epoch + float(remaining_seconds) * ratio
    urgent_epoch = max(soft_epoch, hard_deadline - urgent_seconds)
    clock_path = resolved_root / f"session_clock__{workspace.name}.json"
    atomic_write_json(
        clock_path,
        {
            "session_id": workspace.name,
            "soft_wrapup_enabled": True,
            "session_start_epoch": now_epoch,
            "hard_deadline_epoch": hard_deadline,
            "soft_wrapup_epoch": soft_epoch,
            "urgent_epoch": urgent_epoch,
            "session_timeout_seconds": float(remaining_seconds),
        },
        durable=True,
    )
    clock_path.chmod(0o600)
    return clock_path


def has_active_smoke_job(workspace: Path) -> bool:
    smoke_dir = workspace / "task" / "smoke_jobs"
    if not smoke_dir.is_dir():
        return False
    for status_file in smoke_dir.glob("*/status.json"):
        try:
            data = json.loads(status_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("status") == "running":
                return True
        except (OSError, ValueError):
            return True  # fail-closed
    return False


def _assigned_plan_id(workspace: Path, request: Any) -> str:
    extra = getattr(request, "extra", None)
    extra_map = extra if isinstance(extra, Mapping) else {}
    plan_obj = extra_map.get("plan") if isinstance(extra_map.get("plan"), Mapping) else {}
    plan_id = str(extra_map.get("plan_id") or plan_obj.get("plan_id") or "").strip()
    if plan_id:
        return plan_id
    feedback = read_json(Path(workspace) / "task" / "feedback_summary.json")
    if isinstance(feedback, Mapping):
        fb_plan = feedback.get("plan") if isinstance(feedback.get("plan"), Mapping) else {}
        return str(feedback.get("plan_id") or fb_plan.get("plan_id") or "").strip()
    return ""


def _computed_source_locations(
    workspace: Path,
    request: Any,
    source_store: Optional[SourceStore],
) -> list[str]:
    submission_dir = Path(workspace) / "submission"
    if not submission_dir.is_dir():
        return []
    try:
        child_files = {
            path.relative_to(submission_dir).as_posix(): path.read_bytes()
            for path in source_files(submission_dir)
        }
    except (OSError, ValueError):
        return []
    if not child_files:
        return []
    parent_ref = str(getattr(request, "parent_source_ref", "") or "").strip()
    if not parent_ref:
        return sorted(child_files)
    if source_store is None:
        return []
    try:
        parent_blob = source_store.get(parent_ref)
        parent_files = archive_files(parent_blob, parent_ref)
    except (KeyError, FileNotFoundError, OSError, ValueError, tarfile.TarError):
        return []
    changed = [path for path, data in child_files.items() if parent_files.get(path) != data]
    removed = [path for path in parent_files if path not in child_files]
    return sorted(set(changed) | set(removed))


def autofill_change_intent(
    workspace: Path,
    request: Any,
    source_store: Optional[SourceStore] = None,
) -> Dict[str, Any]:
    """Deterministically fill missing plan_id/source_locations and persist change_intent.json."""
    workspace = Path(workspace)
    intent_path = workspace / "change_intent.json"
    is_symlink = intent_path.is_symlink()
    intent: Dict[str, Any] = {}
    if not is_symlink:
        try:
            raw = read_json(intent_path)
            if isinstance(raw, Mapping):
                intent = dict(raw)
        except (OSError, ValueError):
            intent = {}

    locations = [
        str(item).strip()
        for item in (intent.get("source_locations") or [])
        if isinstance(item, str) and str(item).strip()
    ]
    computed = _computed_source_locations(workspace, request, source_store) if not locations else []
    parent_ref = str(getattr(request, "parent_source_ref", "") or "").strip()
    submission_exists = (workspace / "submission").is_dir()
    has_modified_source = (
        bool(computed)
        or bool(locations)
        or not submission_exists
        or not parent_ref
        or source_store is None
    )

    updated = False
    if not locations and computed:
        locations = computed
        intent["source_locations"] = locations
        updated = True

    assigned_plan_id = _assigned_plan_id(workspace, request)
    if has_modified_source and not str(intent.get("plan_id") or "").strip() and assigned_plan_id:
        intent["plan_id"] = assigned_plan_id
        updated = True

    if updated and not is_symlink:
        atomic_write_json(intent_path, intent, compact=True)

    return {
        "plan_id": str(intent.get("plan_id") or ""),
        "source_locations": locations,
        "deviations": list(intent.get("deviations") or []),
        "plan_steps": list(intent.get("plan_steps") or []),
    }


def try_timeout_salvage(
    *,
    workspace: Path,
    request: CandidateRequest,
    result: AgentSessionResult,
    budget_exhausted: bool,
    read_source_fn: Callable[[Path], Optional[bytes]],
    source_store: Optional[SourceStore],
    salvage_task: Any,
    salvage_profile: Any,
    salvage_device: Any,
    salvage_report_root: Optional[Path],
) -> Optional[CandidateOutput]:
    """Four-gate fail-closed timeout salvage (verified_compile_only; INV-01/02/05)."""
    # Gate 4: budget must not be exhausted, and no active smoke jobs may remain.
    if budget_exhausted or has_active_smoke_job(workspace):
        return None
    if salvage_task is None or salvage_profile is None or salvage_report_root is None:
        return None
    submission_dir = workspace / "submission"
    if not submission_dir.is_dir():
        return None

    # Gate 1: static structure validation
    try:
        validation = validate_source(submission_dir, salvage_task)
    except Exception:
        return None
    if not isinstance(validation, dict) or validation.get("valid") is not True:
        return None

    # Gate 2: non-empty source differing from parent tree hash
    try:
        source = read_source_fn(workspace)
        current_tree_sha = source_hash(submission_dir)
    except Exception:
        return None
    if not source or not current_tree_sha:
        return None
    if request.parent_source_ref:
        current_archive_sha = hashlib.sha256(source).hexdigest()
        if current_archive_sha == request.parent_source_ref:
            return None
        if source_store is not None:
            try:
                parent_blob = source_store.get(request.parent_source_ref)
                parent_tree_sha = tree_digest(archive_files(parent_blob, request.parent_source_ref))
            except (KeyError, OSError, ValueError):
                return None  # fail-closed if parent source archive cannot be verified
            if parent_tree_sha == current_tree_sha:
                return None

    # Gate 3: exact source_tree_sha256 compile.json with matching runtime & versions & status=="passed"
    compile_path = Path(salvage_report_root) / "agent_feedback" / current_tree_sha[:16] / "compile.json"
    compile_doc = read_json(compile_path)
    if not isinstance(compile_doc, dict):
        return None
    current_runtime = runtime_identity(salvage_profile, salvage_device)
    if (
        compile_doc.get("source_sha256") != current_tree_sha
        or compile_doc.get("runtime") != current_runtime
        or compile_doc.get("schema_version") != FEEDBACK_SCHEMA_VERSION
        or compile_doc.get("compile_check_version") != COMPILE_CHECK_VERSION
        or compile_doc.get("status") != "passed"
    ):
        return None

    change_intent = autofill_change_intent(workspace, request, source_store)
    summary = extract_summary_section(result.final_message or "") or (
        f"Salvaged after agent_session_timeout (verified compile_check passed for tree {current_tree_sha[:12]})."
    )
    return CandidateOutput(
        source=source,
        strategy_summary=summary,
        change_intent=change_intent,
        timed_out=True,
        salvaged_from_timeout=True,
        failure_kind="agent_session_timeout",
    )
