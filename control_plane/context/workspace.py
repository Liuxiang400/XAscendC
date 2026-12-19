"""Workspace management for agent sessions: layout, staging, and material manifest tracking."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from cannbench_adapter.fsutil import atomic_write_json
from cannbench_adapter.source_archive import pack_source, unpack_source
from control_plane.contracts.planning import PlanningRequest, formal_case_report
from control_plane.memory.query import recall_payload_from_text


def brief_formal_report(report: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Keep the bounded normalized formal report the planner actually needs.

    Controllers pass :func:`formal_case_report` output (fixed identity/coverage/
    per-case keys).  Older callers may still pass the previous compact shape --
    ``status``/``final_passed``/``speedup`` plus ``cases`` -- which is normalized
    through the same crop so its cases survive.  Never raw tensors, report
    paths, runtime or environment data.
    """
    if (
        isinstance(report, Mapping)
        and "report_status" not in report
        and isinstance(report.get("cases"), (list, tuple))
        and report.get("cases")
    ):
        report = _compact_brief_report(report)
    return formal_case_report(report if isinstance(report, Mapping) else None)


def _compact_brief_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    cases = [dict(case) for case in report.get("cases") or [] if isinstance(case, Mapping)]
    has_timing = report.get("speedup") is not None or any(
        case.get("elapsed_us") is not None or case.get("speedup") is not None
        for case in cases
    )
    return {
        "report_status": "available",
        "performance_status": "available" if has_timing else "unavailable",
        "performance_error": "" if has_timing else "the supplied report has no performance report reference",
        "status": report.get("status"),
        "final_passed": report.get("final_passed"),
        "speedup": report.get("speedup"),
        "evaluation_run_id": report.get("evaluation_run_id"),
        "cases": cases,
    }


@dataclass(frozen=True)
class MaterialManifest:
    """Records the contents and file identity of a prepared workspace."""
    workspace_path: Path
    file_hashes: Mapping[str, str] = field(default_factory=dict)
    readonly_paths: Sequence[str] = field(default_factory=tuple)
    writable_paths: Sequence[str] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workspace_path": str(self.workspace_path),
            "file_hashes": dict(self.file_hashes),
            "readonly_paths": list(self.readonly_paths),
            "writable_paths": list(self.writable_paths),
        }


def pack_submission_tree(workspace: Path) -> Optional[bytes]:
    """Pack ``workspace/submission`` into a deterministic tar archive."""
    submission = Path(workspace) / "submission"
    if not submission.is_dir():
        return None
    return pack_source(submission)


def unpack_submission_tree(source: bytes, destination: Path) -> None:
    """Safely unpack a submission tar into ``destination``."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(source)) as tar:
        for member in tar.getmembers():
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not member.isfile():
                raise ValueError(f"unsafe tar member: {member.name!r}")
        tar.extractall(destination, filter="data")


def _compute_hashes(root: Path) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    if not root.is_dir():
        return hashes
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(root))
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


class WorkspaceManager:
    """Handles directory layouts, staging materials, and source packing for candidate workspaces."""

    def prepare_planning_workspace(
        self, workspace: Path, request: PlanningRequest
    ) -> MaterialManifest:
        """Materialise one planner-visible workspace.

        The layout is part of the experiment condition: task material,
        parent submission, the bounded formal report, profile status,
        controller feedback, related-candidate history and the planning
        request identity.  Prompt builders and the planner prompt hash depend
        on these exact files.
        """
        workspace = Path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        task_dir = workspace / "task"
        if task_dir.exists():
            shutil.rmtree(task_dir)
        if request.task_material_dir is not None and Path(request.task_material_dir).is_dir():
            shutil.copytree(request.task_material_dir, task_dir)
        submission = workspace / "submission"
        if submission.exists():
            shutil.rmtree(submission)
        submission.mkdir(parents=True)
        if request.parent_source:
            unpack_source(request.parent_source, request.parent_source_sha256, submission)
        reports = workspace / "reports"
        reports.mkdir(exist_ok=True)
        (reports / "formal_result.json").write_text(
            json.dumps(brief_formal_report(request.formal_report), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        profile_payload: Mapping[str, Any]
        if isinstance(request.profile, Mapping) and request.profile:
            profile_payload = request.profile
        else:
            profile_payload = {
                "status": request.profile_status or "unavailable",
                "error": request.profile_error or "no profile report was collected",
                "note": (
                    "No hardware profile is available for this planning call. "
                    "Plan from the parent source and formal per-case timings; "
                    "mark bottleneck statements as inferences."
                ),
            }
        (workspace / "profile.json").write_text(
            json.dumps(profile_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (workspace / "feedback.txt").write_text(
            (request.feedback or "No additional controller feedback.") + "\n",
            encoding="utf-8",
        )
        (workspace / "history.json").write_text(
            json.dumps(
                {
                    "recent_candidates": [dict(item) for item in request.recent_candidates],
                    "other_branch_best": [dict(item) for item in request.other_best_candidates],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        recall_payload = getattr(request, "memory_recall", None)
        if recall_payload is None:
            recall_payload = recall_payload_from_text(
                getattr(request, "memory_excerpt", ""), source="provided_excerpt"
            )
        recall_payload = dict(recall_payload or {})
        recall_ref = ""
        if recall_payload:
            recall_path = workspace / "task" / "experience_recall.json"
            recall_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(recall_path, recall_payload, compact=True)
            recall_ref = "task/experience_recall.json"
        (workspace / "planning_request.json").write_text(
            json.dumps(
                {
                    "phase": request.phase,
                    "task": request.task_name,
                    "available_plans": request.available_plans,
                    "family_id": request.family_id,
                    "parent_node_id": request.parent_node_id,
                    "parent_source_sha256": request.parent_source_sha256,
                    "parent_status": request.parent_status,
                    "plan_kind": request.plan_kind,
                    "parent_performance_status": request.parent_performance_status,
                    "parent_observed_cases": [dict(row) for row in request.parent_observed_cases],
                    "parent_deviations": [dict(row) for row in request.parent_deviations],
                    "profile_status": request.profile_status,
                    "profile_error": request.profile_error,
                    "feedback": request.feedback,
                    "memory_recall": {
                        "path": recall_ref,
                        "text_sha256": str(recall_payload.get("text_sha256") or ""),
                        "source": str(recall_payload.get("source") or ""),
                        "records": list(recall_payload.get("records") or []),
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        hashes = _compute_hashes(workspace)
        return MaterialManifest(
            workspace_path=workspace,
            file_hashes=hashes,
            readonly_paths=(
                "task",
                "submission",
                "reports",
                "profile.json",
                "feedback.txt",
                "history.json",
                "planning_request.json",
            ),
            writable_paths=(),
        )

def provision_evidence_contract(workspace: Path) -> str:
    """Copy the tool-evidence reference; behavioral instructions live in prompts."""
    source = Path(__file__).resolve().parents[1] / "prompts" / "evidence_contract.md"
    destination = Path(workspace) / "task" / "evidence_contract.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return hashlib.sha256(destination.read_bytes()).hexdigest()
