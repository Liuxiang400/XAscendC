"""Read only controller-registered current-run evidence, outside the agent sandbox."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .correctness import case_state, verdict_report
from .fsutil import owner_alive, read_json
from .source_archive import archive_files, tree_digest

QUERY_SCHEMA_VERSION = 1


def formal_result(raw: dict, status: str) -> dict:
    from .correctness import extract_correctness_evidence
    result = {key: raw.get(key) for key in (
        "evaluation_run_id", "passed_cases", "total_cases", "performance_completed",
        "runtime", "wheel_sha256", "correctness_contract", "status", "failure_kind", "compile_success", "official_evaluation_completed")}
    manifest_path = raw.get("evaluation_manifest")
    if manifest_path and Path(manifest_path).is_file():
        manifest = json.loads(Path(manifest_path).read_text())
        for key in ("runtime", "wheel_sha256", "source_tree_sha256", "task_sha256", "device"):
            result[key] = manifest.get(key, "unknown")
    result["node_status"] = status
    reports = raw.get("reports") or {}
    path = verdict_report(reports)
    evidence = raw.get("correctness_evidence") or {}
    if path and Path(path).is_file():
        evidence = extract_correctness_evidence(path, max_cases=1_000_000)
    result["cases"] = evidence.get("cases") or []
    from .performance_history import extract_official_performance
    timings = {row["case_id"]: row for row in extract_official_performance(raw).get("cases", [])}
    result["cases"] = [{**case, **{key: timings.get(case["case_id"], {}).get(key)
                        for key in ("elapsed_us", "baseline_perf_us", "speedup")}}
                       for case in result["cases"]]
    result["coverage"] = {k: evidence.get(k) for k in (
        "total_cases", "passed_cases", "failed_cases", "cascade_cases", "skipped_cases", "not_run_cases", "unknown_cases")}
    result["verdict_stage"] = evidence.get("result_stage")
    result["diagnostic_refs"] = {"kind": "raw_evaluator_reports", "reports": raw.get("reports") or {}}
    return result


def thin_node(node: dict, result: dict) -> dict:
    cases = [{"case_id": c["case_id"], "status": case_state(c)} for c in result.get("cases", [])]
    complete = (node["status"] == "SUCCESS" and result.get("performance_completed") is True
                and bool(cases) and all(c["status"] == "passed" for c in cases)
                and result["coverage"].get("total_cases") == len(cases))
    states = {}
    for case in cases:
        value = case["case_id"]
        match = re.fullmatch(r"(?:level[1-4]/[a-zA-Z0-9_]+_)?([0-9]+)", str(value))
        public_id = int(match[1]) if match else value
        states.setdefault(case["status"], []).append(public_id)
    return {"node_id": node["node_id"], "parent_id": node["parent_id"],
            "status": node["status"],
            "compile_status": "not-run" if not node.get("source_sha256") or node["status"] == "STATIC_INVALID" else
                              "failed" if node["status"] == "COMPILE_ERROR" else
                              "passed" if result.get("compile_success") is True else "unknown",
            "cases": states, "coverage": result.get("coverage"),
            "unreported_cases": "not-run" if node["status"] in {"GENERATION_ERROR", "STATIC_INVALID", "COMPILE_ERROR"} else "unknown",
            "evaluation_completed": result.get("official_evaluation_completed"),
            "speedup": node.get("speedup") if complete else None,
            "source_ref": node["node_id"] if node.get("source_sha256") else None,
            "result_ref": node["node_id"]}


def ancestor_node_ids(
    parent_node_id: str,
    tree_nodes: Sequence[Mapping[str, Any]],
) -> set[str]:
    """Walk parent_id pointers up from parent_node_id to collect visible ancestor node_ids."""
    by_id = {
        str(node.get("node_id") or ""): node
        for node in tree_nodes
        if isinstance(node, Mapping) and str(node.get("node_id") or "")
    }
    ancestors: set[str] = set()
    cur = str(parent_node_id or "").strip()
    while cur and cur in by_id and cur not in ancestors:
        ancestors.add(cur)
        cur = str(by_id[cur].get("parent_id") or "").strip()
    return ancestors


class NodeQuery:
    def __init__(self, registry_path: Path, expected_sha256: str):
        data = registry_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("controller registry identity mismatch")
        self.registry = json.loads(data)
        if self.registry.get("scope") != "current_run_only":
            raise ValueError("invalid visibility scope")

    def _node(self, node_id):
        node = self.registry["objects"].get(node_id)
        live = self.registry.get("live_session_id")
        trials = []
        if live:
            root = Path(self.registry["trial_root"]) / live
            for path in sorted(root.glob("*.json")):
                if path.is_symlink() or not re.fullmatch(r"[0-9a-f]{32}\.json", path.name):
                    raise ValueError("invalid live trial object")
                trial = read_json(path)
                if trial and trial.get("session_id") == live:
                    if trial.get("status") == "running" and trial.get("owner") and owner_alive(trial["owner"]) is False:
                        trial = {**trial, "status": "interrupted",
                                 "result": {**trial.get("result", {}), "status": "interrupted"}}
                    trials.append(trial)
            if node_id == f"session:{live}" and node is not None:
                node = {**node, "trials": trials}
                if self.registry.get("session_root"):
                    session_path = Path(self.registry["session_root"]) / f"{live}.json"
                    if session_path.is_symlink():
                        raise ValueError("invalid live session object")
                    session = read_json(session_path) or {}
                    node = {**node, "archive_sha256": session.get("archive_sha256"),
                            "source_tree_sha256": session.get("source_tree_sha256", "unknown"),
                            "agent_claim": session.get("agent_claim", ""),
                            "result": {**node["result"], "status": session.get("status", "unknown")}}
            if node is None and node_id.startswith("trial:"):
                trial = next((t for t in trials if f"trial:{t['trial_id']}" == node_id), None)
                if trial:
                    node = {"archive_sha256": trial["archive_sha256"],
                            "source_tree_sha256": trial["source_tree_sha256"],
                            "result": trial.get("result") or {"status": trial["status"], "cases": []},
                            "trials": [trial], "agent_claim": "", "session_ids": [live]}
        if node is None:
            raise ValueError("object is not visible in this current run/session")
        return node

    def read_node_source(self, node_id, path=None, start_line=1, max_lines=200):
        node = self._node(node_id)
        digest = node.get("archive_sha256")
        if not digest:
            return {"schema_version": QUERY_SCHEMA_VERSION, "node_id": node_id,
                    "status": "no_source", "files": [], "has_more": False}
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid registered source identity")
        root = Path(self.registry["source_root"]).resolve(strict=True)
        target = root / digest
        if target.is_symlink() or target.resolve(strict=True).parent != root:
            raise ValueError("source CAS escape")
        files = archive_files(target.read_bytes(), digest)
        identity = {"archive_sha256": digest, "source_tree_sha256": tree_digest(files),
                    "wheel_sha256": node["result"].get("wheel_sha256") or "unknown"}
        start = int(start_line) - 1
        count = int(max_lines)
        if start < 0 or not 1 <= count <= 200:
            raise ValueError("start_line >= 1 and 1 <= max_lines <= 200 required")
        if path is None:
            rows = sorted(files)
        else:
            if path not in files:
                raise ValueError("path is not a registered source file")
            rows = files[path].decode("utf-8", errors="strict").splitlines()
        page = []
        size = 0
        for row in rows[start:start + count]:
            if size + len(row.encode()) + 1 > 16 * 1024:
                break
            page.append(row)
            size += len(row.encode()) + 1
        if not page and start < len(rows):
            raise ValueError("one source line exceeds 16 KiB")
        end = start + len(page)
        return {"schema_version": QUERY_SCHEMA_VERSION, "run_id": self.registry["run_id"],
                "node_id": node_id, "identity": identity, "path": path,
                "files" if path is None else "lines": page, "start_line": start + 1,
                "total_lines": len(rows), "next_start_line": end + 1 if end < len(rows) else None,
                "has_more": end < len(rows)}

    def read_node_result(self, node_id, case_ids=None, include_trials=False, cursor=None, detail="full"):
        node = self._node(node_id)
        if detail not in {"compact", "full"}:
            raise ValueError("detail must be compact or full")
        query = {"node_id": node_id, "case_ids": case_ids, "include_trials": include_trials, "detail": detail}
        fingerprint = hashlib.sha256(json.dumps({"query": query, "snapshot": node}, sort_keys=True).encode()).hexdigest()[:16]
        offset = 0
        if cursor:
            prefix, index = cursor.split(":")
            if prefix != fingerprint or not index.isdigit():
                raise ValueError("cursor does not belong to this query/snapshot; restart pagination if live evidence changed")
            offset = int(index)
        cases = node["result"].get("cases") or []
        if case_ids is not None:
            selected = {str(i) for i in case_ids}
            cases = [c for c in cases if str(c["case_id"]) in selected
                     or str(c["case_id"]).split("_")[-1] in selected]
        rows = [{"kind": "formal_case", "value": c} for c in cases]
        if include_trials:
            for trial in node.get("trials", []):
                result = trial.get("result") or {}
                metadata = {k: v for k, v in trial.items() if k != "result"}
                metadata["result"] = {k: v for k, v in result.items() if k not in {"cases", "evidence", "feedback", "stdout_tail", "stderr_tail"}}
                rows.append({"kind": "trial", "value": metadata})
                trial_cases = result.get("cases") or (result.get("evidence") or {}).get("cases") or []
                rows += [{"kind": "trial_case", "trial_id": trial["trial_id"], "value": c} for c in trial_cases]
        from .feedback_summary import compact_cases
        summary = compact_cases(cases)
        # Whole records only. Case/trial pages never truncate conclusions mid-sentence.
        page = rows[offset:offset + 4]
        if detail == "compact":
            from .feedback_summary import compact_formal, compact_record
            page = [compact_record(row) for row in page]
            formal = compact_formal(node["result"])
        else:
            formal = {k: v for k, v in node["result"].items() if k != "cases"}
        end = offset + len(page)
        return {"schema_version": QUERY_SCHEMA_VERSION, "run_id": self.registry["run_id"],
                "node_id": node_id, "snapshot_revision": fingerprint, "detail": detail, "identity": {"archive_sha256": node.get("archive_sha256"),
                "source_tree_sha256": node.get("source_tree_sha256", "unknown"),
                "wheel_sha256": node["result"].get("wheel_sha256") or "unknown"},
                "formal": formal,
                "agent_claim": node.get("agent_claim", ""), "agent_claim_is_observation": False,
                "session_ids": node.get("session_ids", []), "records": page,
                "case_summary": summary,
                "coverage": {"matching_cases": len(cases), "trials": len(node.get("trials", []))},
                "next_cursor": f"{fingerprint}:{end}" if end < len(rows) else None,
                "has_more": end < len(rows)}
