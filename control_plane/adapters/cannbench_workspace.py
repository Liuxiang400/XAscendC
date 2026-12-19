"""CannBench candidate workspace provisioning for MCTS expansions."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import re
import shutil
import tarfile
import yaml
from itertools import count
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from cannbench_adapter.feedback_summary import workspace_feedback
from cannbench_adapter.fsutil import atomic_write_json, read_json, utc_now
from cannbench_adapter.mechanism_ledger import build_ledger, compact_ledger, refresh_run_ledger
from cannbench_adapter.node_query import ancestor_node_ids, formal_result, thin_node
from cannbench_adapter.probe import provision_probe_channel
from cannbench_adapter.source_archive import archive_files, tree_digest
from cannbench_adapter.trials import recover_annotations
from cannbench_adapter.workspace import prepare_workspace as prepare_task_workspace
from control_plane.persistence.artifacts import ContentAddressedStore
from control_plane.contracts.candidate import DEBUG, OPTIMIZE
from control_plane.context.candidate_prompts import summarize_submission_layout
from control_plane.context.workspace import (
    provision_evidence_contract,
    unpack_submission_tree,
)
from control_plane.adapters.cannbench_experience import sync_observed
from control_plane.memory.query import recall_payload_from_text



class WorkspaceFactory:
    """One fresh CannBench task workspace per expansion.

    DEBUG/OPTIMIZE expansions seed the scaffold with the parent's
    immutable submission snapshot. The inherited code is a starting point;
    DEBUG may replace it when it does not implement the assigned plan.
    """

    def __init__(
        self,
        root: Path,
        profile,
        catalog,
        operator: str,
        sources: Optional[ContentAddressedStore] = None,
        probe_channel: Optional[dict] = None,
        mechanism_ledger_enabled: bool = False,
        experience_memory=None,
        extra_knowledge_dir: Optional[Path] = None,
    ) -> None:
        self.root = Path(root)
        self.profile = profile
        self.catalog = catalog
        self.operator = operator
        self.sources = sources
        self.probe_channel = probe_channel
        self.mechanism_ledger_enabled = mechanism_ledger_enabled
        self.experience_memory = experience_memory
        self.extra_knowledge_dir = extra_knowledge_dir
        self._counter = count(1)

    def __call__(self, request) -> Path:
        while True:
            workspace = self.root / f"candidate-{next(self._counter):04d}"
            if not workspace.exists():
                break
        prepare_task_workspace(
            self.profile, self.catalog, self.operator, workspace,
            extra_knowledge_dir=self.extra_knowledge_dir,
        )
        self._inherit_parent_submission(request, workspace)
        submission_summary = summarize_submission_layout(workspace / "submission")
        evidence_contract_sha256 = provision_evidence_contract(workspace)
        raw_plan = request.extra.get("plan")
        plan = dict(raw_plan) if isinstance(raw_plan, Mapping) else {}
        self._write_change_intent(workspace, request, plan)
        self._provision_query(request, workspace, plan)
        workspace.mkdir(parents=True, exist_ok=True)
        failed_ids = list(dict.fromkeys(int(v) for v in re.findall(r"case\s+(?:level\d+/[^\s]+_)?(\d+)\s+\[", getattr(request, "feedback", "") or "")))
        (workspace / "feedback_cases.json").write_text(json.dumps({"case_ids": failed_ids[:6]}))
        (workspace / "candidate_inputs.json").write_text(json.dumps({
            "generation_mode": request.generation_mode,
            "parent_source_sha256": getattr(request, "parent_source_ref", ""),
            "parent_node_id": request.parent_node_id,
            "plan_id": request.extra.get("plan_id") or plan.get("plan_id") or "",
            "plan_family": request.extra.get("plan_family") or plan.get("family_id") or "",
            "task_manifest": str(workspace / "task" / "manifest.json"),
            "feedback_case_ids": failed_ids[:6],
            "submission_summary": submission_summary,
            "paths": {
                "submission": str(workspace.resolve() / "submission"),
                "task": str(workspace.resolve() / "task"),
                "change_intent": str(workspace.resolve() / "change_intent.json"),
                "probe": str(workspace.resolve() / "probe.py"),
                "evidence_contract": str(workspace.resolve() / "task" / "evidence_contract.md"),
                "search_tree": str(workspace.resolve() / "task" / "search_tree.json"),
                "feedback_summary": str(workspace.resolve() / "task" / "feedback_summary.json"),
                "memory_recall": str(workspace.resolve() / "task" / "experience_recall.json")
                if (workspace / "task" / "experience_recall.json").is_file() else "",
                **({"mechanism_ledger": str(workspace.resolve() / "task/mechanism_ledger.json")}
                   if self.mechanism_ledger_enabled else {}),
            },
            "evidence_contract_sha256": evidence_contract_sha256,
        }, indent=2))
        # Performance probes are an optimization diagnostic. Initial and
        # debug agents get the cheaper correctness tools but no perf harness.
        if self.probe_channel and request.generation_mode == OPTIMIZE:
            channel = dict(self.probe_channel)
            channel["session_budget_path"] = workspace / "probe_budget.json"
            provision_probe_channel(workspace, **channel)
        return workspace

    def _write_change_intent(self, workspace: Path, request, plan: Dict[str, Any]) -> None:
        """Prefill the controller-owned plan binding the delivery review checks."""
        inherited = [
            {
                "step_id": str(row.get("step_id") or ""),
                "reason": str(row.get("reason") or ""),
            }
            for row in (request.extra.get("parent_deviations") or [])
            if isinstance(row, Mapping) and str(row.get("reason") or "").strip()
        ]
        intent = {
            "plan_id": request.extra.get("plan_id") or plan.get("plan_id") or "",
            "family_id": request.extra.get("plan_family") or plan.get("family_id") or "",
            "case_ids": [int(case) for case in plan.get("target_cases") or []],
            "planned_source_locations": [str(item) for item in plan.get("source_locations") or []],
            "source_locations": [],
            # Inherited deviations are prefilled by the controller and may be
            # extended by this candidate but not silently dropped.
            "inherited_deviations": inherited,
            "deviations": [],
            # The agent fills one row per required plan step; advisory only.
            "plan_steps": [],
        }
        atomic_write_json(workspace / "change_intent.json", intent, compact=True)

    def _provision_query(self, request, workspace, plan=None):
        plan = plan if isinstance(plan, Mapping) else {}
        objects, nodes = {}, []
        run_root = self.sources.root.parent if self.sources is not None else self.root.parent
        recover_annotations(run_root)
        sessions = [read_json(p) or {} for p in sorted((run_root / "sessions").glob("*.json"))]
        trials = [read_json(p) or {} for p in sorted((run_root / "trials").glob("*/*.json"))]

        all_tree_nodes = list(getattr(request, "extra", {}).get("tree_nodes") or [])
        parent_node_id = str(getattr(request, "parent_node_id", "") or "")
        allowed_node_ids = ancestor_node_ids(parent_node_id, all_tree_nodes)
        visible_tree_nodes = [
            node for node in all_tree_nodes
            if str(node.get("node_id") or "") in allowed_node_ids
        ]
        allowed_session_ids = {workspace.name} | {
            str(s.get("session_id") or "")
            for s in sessions
            if str(s.get("node_id") or "") in allowed_node_ids and s.get("session_id")
        }
        visible_sessions = [
            s for s in sessions
            if str(s.get("session_id") or "") in allowed_session_ids
        ]
        visible_trials = [
            t for t in trials
            if str(t.get("session_id") or "") in allowed_session_ids
        ]

        def details(digest, result, claim, session_ids):
            tree = "unknown"
            if digest and self.sources is not None:
                tree = tree_digest(archive_files(self.sources.get(digest), digest))
            return {"archive_sha256": digest or None, "source_tree_sha256": tree,
                    "result": result, "agent_claim": claim, "session_ids": session_ids,
                    "trials": [t for t in visible_trials if t.get("session_id") in session_ids]}
        for node in visible_tree_nodes:
            result = formal_result(node.get("raw_result") or {}, node["status"])
            matched = [s for s in visible_sessions if s.get("node_id") == node["node_id"]
                       and s.get("node_archive_sha256") == (node.get("source_sha256") or None)]
            objects[node["node_id"]] = details(node.get("source_sha256"), result,
                [s.get("agent_claim", "") for s in matched] or node.get("agent_claim", ""),
                [s["session_id"] for s in matched])
            nodes.append(thin_node(node, result))
        for session in visible_sessions:
            sid = session.get("session_id")
            if not sid:
                continue
            objects[f"session:{sid}"] = details(session.get("archive_sha256"),
                {"status": session.get("status", "unknown"), "cases": [],
                 "parent_id": session.get("parent_node_id"), "trace_ref": session.get("trace_ref")},
                session.get("agent_claim", ""), [sid])
        for trial in visible_trials:
            tid = trial.get("trial_id")
            if tid:
                objects[f"trial:{tid}"] = details(trial.get("archive_sha256"),
                    trial.get("result") or {"status": trial.get("status", "unknown"), "cases": []},
                    "", [trial["session_id"]])
        objects[f"session:{workspace.name}"] = details(None, {"status": "running", "cases": []}, "", [workspace.name])
        manifest = read_json(workspace / "task" / "manifest.json") or {}
        index = {"schema_version": 2, "scope": "current_run_only", "run_id": run_root.name,
                 "case_set_ref": {"path": "task/cases.yaml",
                    "sha256": hashlib.sha256((workspace / "task" / "cases.yaml").read_bytes()).hexdigest() if (workspace / "task" / "cases.yaml").is_file() else "unknown",
                    "task_manifest": manifest}, "nodes": nodes,
                 "sessions": [{"session_id": s.get("session_id"), "node_id": s.get("node_id"),
                    "status": s.get("status", "unknown"), "result_ref": f"session:{s.get('session_id')}"}
                    for s in visible_sessions]}
        atomic_write_json(workspace / "task" / "search_tree.json", index, compact=True)
        public = yaml.safe_load((workspace / "task" / "cases.yaml").read_text())
        public = public.get("cases", []) if isinstance(public, dict) else public
        if self.experience_memory is not None:
            sync_observed(self.experience_memory, all_tree_nodes, sessions, trials, scene=public)
        feedback = workspace_feedback(request, objects, public)
        feedback["planned_source_locations"] = [
            str(item) for item in (plan.get("source_locations") or [])
        ]
        recall_payload = getattr(request, "memory_recall", None)
        if recall_payload is None:
            recall_payload = recall_payload_from_text(
                getattr(request, "memory_excerpt", ""), source="provided_excerpt"
            )
        recall_payload = dict(recall_payload or {})
        if recall_payload:
            atomic_write_json(
                workspace / "task" / "experience_recall.json", recall_payload, compact=True
            )
            feedback["experience_recall"] = {
                "path": str((workspace / "task" / "experience_recall.json").resolve()),
                "scope": str(recall_payload.get("source") or "reme"),
                "records": list(recall_payload.get("records") or []),
                "budget": dict(recall_payload.get("budget") or {}),
                "audit": dict(recall_payload.get("audit") or {}),
                "text_sha256": str(recall_payload.get("text_sha256") or ""),
            }
        atomic_write_json(workspace / "task" / "feedback_summary.json", feedback, compact=True)
        if self.mechanism_ledger_enabled and self.sources is not None:
            refresh_run_ledger(
                run_root,
                all_tree_nodes,
                load_source=self.sources.get,
                sessions=sessions,
            )
            ledger = build_ledger(
                objects,
                visible_tree_nodes,
                visible_sessions,
                load_source=self.sources.get,
                run_id=run_root.name,
            )
            atomic_write_json(workspace / 'task/mechanism_ledger.full.json', ledger)
            atomic_write_json(workspace / 'task/mechanism_ledger.json', compact_ledger(ledger, request.parent_node_id), compact=True)
        if self.sources is not None:
            atomic_write_json(run_root / "query_registries" / f"{workspace.name}.json", {
                "schema_version": 1, "scope": "current_run_only", "run_id": run_root.name,
                "source_root": str(self.sources.root.resolve()), "objects": objects,
                "live_session_id": workspace.name, "trial_root": str((run_root / "trials").resolve()),
                "session_root": str((run_root / "sessions").resolve())})
            atomic_write_json(run_root / "sessions" / f"{workspace.name}.json", {
                "schema_version": 1, "session_id": workspace.name, "status": "running",
                "parent_node_id": getattr(request, "parent_node_id", "unknown"), "generation_mode": request.generation_mode,
                "started_at": utc_now(), "workspace": str(workspace.resolve()),
                "owner": {"pid": os.getpid(), "host": socket.gethostname()},
                "trace_ref": str(workspace / "traces" / "programmer.jsonl")}, durable=True)

    def _inherit_parent_submission(self, request, workspace: Path) -> None:
        if self.sources is None:
            return
        if request.generation_mode not in (DEBUG, OPTIMIZE):
            return
        if not request.parent_source_ref:
            raise RuntimeError(
                f"{request.generation_mode} expansion has no parent source snapshot"
            )
        try:
            parent_source = self.sources.get(request.parent_source_ref)
        except (FileNotFoundError, OSError) as exc:
            raise RuntimeError(
                f"parent source snapshot {request.parent_source_ref} is unavailable"
            ) from exc
        if hashlib.sha256(parent_source).hexdigest() != request.parent_source_ref:
            raise RuntimeError(
                f"parent source snapshot {request.parent_source_ref} failed digest verification"
            )
        submission = workspace / "submission"
        try:
            shutil.rmtree(submission)
            submission.mkdir()
            unpack_submission_tree(parent_source, submission)
            # Old sessions sometimes archived intent inside the source tree.
            # A new experiment must not inherit this stale workspace metadata.
            (submission / "change_intent.json").unlink(missing_ok=True)
        except (ValueError, tarfile.TarError, OSError) as exc:
            raise RuntimeError(
                f"parent source snapshot {request.parent_source_ref} is invalid"
            ) from exc
