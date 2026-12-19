"""Read evaluator security evidence without treating suspicion as a verdict."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_SEVERITY = {"passed": 0, "review_required": 1, "failed": 2}


def report_security(operator: dict[str, Any]) -> dict[str, Any]:
    sources = [operator] + [case.get("security") or {} for case in operator.get("cases") or []]
    status = "passed"
    evidence = []
    for source in sources:
        current = source.get("security_status", "passed")
        if current not in _SEVERITY or (source.get("score_eligible") is False and current == "passed"):
            current = "review_required"
        if _SEVERITY[current] > _SEVERITY[status]:
            status = current
        evidence.extend(item for item in source.get("security_evidence") or [] if item not in evidence)
    return {"security_status": status, "score_eligible": status == "passed",
            "security_evidence": evidence}


def reviewed_security(security: dict[str, Any], report: Path, review_path: Path | None) -> dict[str, Any]:
    """Maintenance-only review; no candidate tool accepts this argument.

    A review cannot approve a confirmed guard violation. All identities must
    match the trusted evaluation manifest; stale/missing identity fails closed.
    """
    if review_path is None:
        return security
    review = json.loads(Path(review_path).read_text())
    manifest = json.loads((report.parent / "evaluation_manifest.json").read_text())
    identity = {key: manifest.get(key) for key in (
        "source_tree_sha256", "wheel_sha256", "task_sha256")}
    identity["runtime_fingerprint"] = (manifest.get("runtime") or {}).get("fingerprint")
    if not all(identity.values()) or review.get("identity") != identity:
        raise ValueError("security review does not match source/wheel/task/runtime identity")
    decision = review.get("decision")
    if decision not in {"passed", "failed"} or not str(review.get("reason") or "").strip():
        raise ValueError("security review requires a decision and evidence rationale")
    if security["security_status"] == "failed" and decision == "passed":
        raise ValueError("a review cannot override a confirmed submission guard violation")
    return {**security, "security_status": decision, "score_eligible": decision == "passed",
            "security_review": {**review, "path": str(review_path)}}
