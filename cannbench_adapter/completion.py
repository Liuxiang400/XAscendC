"""Evidence-based candidate delivery review, separate from official evaluation.

The review checks the controller's delivery contract only: a valid submission,
a concrete source change from the fixed parent, a ``change_intent.json`` bound
to the assigned plan (``plan_id`` plus either modified source locations or
explicitly reasoned deviations), final-source compile/smoke evidence, and the
optional probe/mechanism-ledger evidence.  It also
displays the agent's advisory ``plan_steps`` self-report and the inherited
deviations merged with its own; neither adds a delivery gate.  It never grants
correctness, reward or a formal verdict.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping

from .fsutil import atomic_write_json, read_json, sha256_file
from .catalog import CannBenchTask
from .config import CannBenchProfile
from .packaging import source_hash, validate_source
from .runtime_identity import runtime_identity

REVIEW_VERSION = 3


def _text(value: Any) -> str:
    return str(value).strip() if isinstance(value, str) else ""


def _locations(intent: Mapping[str, Any]) -> List[str]:
    raw = intent.get("source_locations")
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]


def _deviation_row(item: Mapping[str, Any]) -> Dict[str, str]:
    """One deviation row; ``step_id`` is preserved when the agent supplied it."""
    reason = ""
    for key in ("reason", "deviation", "explanation", "note"):
        reason = _text(item.get(key))
        if reason:
            break
    if not reason:
        return {}
    row = {"reason": reason}
    step_id = _text(item.get("step_id"))
    if step_id:
        row["step_id"] = step_id
    return row


def _deviations(value: Any) -> List[Dict[str, str]]:
    """Reasoned deviations from the assigned plan, if the agent recorded any."""
    if not isinstance(value, list):
        return []
    result: List[Dict[str, str]] = []
    for item in value:
        if isinstance(item, Mapping):
            row = _deviation_row(item)
            if row:
                result.append(row)
        elif isinstance(item, str) and item.strip():
            result.append({"reason": item.strip()})
    return result


def _inherited_deviations(intent: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Deviations inherited from the parent; shown, never silently removed."""
    result: List[Dict[str, Any]] = []
    for row in _deviations(intent.get("inherited_deviations")):
        result.append({**row, "inherited": True})
    return result


def _plan_steps(intent: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Advisory self-report of the assigned required steps (never a gate)."""
    raw = intent.get("plan_steps")
    if not isinstance(raw, list):
        return []
    result: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        step_id = _text(item.get("id") or item.get("step_id"))
        if not step_id:
            continue
        evidence = ""
        for key in ("evidence", "basis", "detail", "reason"):
            evidence = _text(item.get(key))
            if evidence:
                break
        result.append(
            {
                "id": step_id,
                "status": _text(item.get("status") or item.get("state")) or "unknown",
                "evidence": evidence,
            }
        )
    return result


@dataclass
class CandidateReviewer:
    task: CannBenchTask
    profile: CannBenchProfile
    device: object
    report_root: Path
    feedback_enabled: bool = True
    probe_enabled: bool = True
    mechanism_ledger_enabled: bool = False

    def __call__(self, workspace, request, source, summary):
        from .agent_feedback import FEEDBACK_SCHEMA_VERSION, COMPILE_CHECK_VERSION
        workspace = Path(workspace)
        digest = source_hash(workspace / "submission")
        runtime = runtime_identity(self.profile, self.device)
        root = self.report_root / "agent_feedback" / digest[:16]
        feedback = read_json(workspace / "task/feedback_summary.json") or {}
        parent = feedback.get("parent") or {}
        plan = feedback.get("plan") or {}
        assigned_plan_id = _text(feedback.get("plan_id")) or _text(plan.get("plan_id"))
        missing: List[str] = []
        observations: Dict[str, Any] = {}
        validation = validate_source(workspace / "submission", self.task)
        if source is None or not validation.get("valid"):
            missing.append("complete valid submission source")
        if request.parent_source_ref and digest == parent.get("source_tree_sha256"):
            missing.append("a concrete source change from the fixed parent")
        intent = read_json(workspace / "change_intent.json") or {}
        source_locations = _locations(intent)
        deviations = _deviations(intent.get("deviations"))
        inherited_deviations = _inherited_deviations(intent)
        plan_steps = _plan_steps(intent)
        intent_plan_id = _text(intent.get("plan_id"))
        if assigned_plan_id:
            if not intent_plan_id:
                missing.append(
                    f"change_intent: plan_id must be the assigned {assigned_plan_id}"
                )
            elif intent_plan_id != assigned_plan_id:
                missing.append(
                    f"change_intent: plan_id {intent_plan_id} does not match assigned {assigned_plan_id}"
                )
        if not source_locations and not deviations:
            missing.append(
                "change_intent: modified source_locations or deviations with a reason"
            )
        if not summary.strip():
            missing.append("a SUMMARY describing the actual change, checks and unmeasured scope")

        def matches(value):
            return value.get("source_sha256") == digest and value.get("runtime") == runtime

        negative = False
        if self.feedback_enabled:
            compile_result = read_json(root / "compile.json") or {}
            compiled = (matches(compile_result) and compile_result.get("schema_version") == FEEDBACK_SCHEMA_VERSION
                        and compile_result.get("compile_check_version") == COMPILE_CHECK_VERSION)
            if compiled and compile_result.get("status") == "passed":
                wheel = Path(compile_result.get("wheel") or "")
                if not wheel.is_file() or sha256_file(wheel) != compile_result.get("wheel_sha256"):
                    compiled = False
            observations["compile"] = compile_result.get("status", "not-run") if compiled else "not-run"
            negative = compiled and compile_result.get("status") == "compile_error"
            if not compiled or compile_result.get("status") not in {"passed", "compile_error"}:
                missing.append("compile_check evidence for the final source/runtime")
            jobs = [read_json(path) or {} for path in (workspace / ".smoke_jobs").glob("*/result.json")]
            if any(job.get("status") == "running" for job in jobs):
                missing.append("wait for the running smoke job to finish")
            checked = [job for job in jobs if matches(job) and job.get("status") in {"passed", "failed"}
                       and job.get("cases") and not job.get("not_run_case_ids")]
            observations["smoke"] = [{"status": job["status"], "case_ids": job.get("completed_case_ids")}
                                      for job in checked]
            if not negative and not checked:
                missing.append("terminal smoke evidence for the final source/runtime")
            negative = negative or any(job.get("status") == "failed" for job in checked)
            if request.generation_mode == "optimize" and self.probe_enabled and not negative:
                probes = [read_json(path) or {} for path in (root / "probe-runs").glob("*/probe-result.json")]
                measured = any(matches(value) and value.get("metrics_valid") is True for value in probes)
                observations["probe"] = "measured" if measured else "unmeasured"
                # Probe is advisory; a declared infrastructure/budget blocker is an honest partial delivery.
                if not measured and not intent.get("blocker"):
                    missing.append(
                        "bounded probe evidence or a blocker describing the probe tool/trial and "
                        "the exact infrastructure or budget blocker"
                    )
        review = {
            "schema_version": REVIEW_VERSION,
            "advisory_only": True,
            "status": "incomplete" if missing else "negative_candidate" if negative else "candidate_ready",
            "source_tree_sha256": digest,
            "parent": parent,
            "plan_id": assigned_plan_id,
            # Inherited deviations are displayed merged with this candidate's own
            # deviations; they are inherited state, not a delivery gate.
            "plan_deviations": inherited_deviations + deviations,
            "inherited_deviations": inherited_deviations,
            "plan_steps": plan_steps,
            "planned_source_locations": list(plan.get("source_locations") or []),
            "source_locations": source_locations,
            "missing": missing,
            "observations": observations,
            "blocker_claim": intent.get("blocker"),
            "blocker_is_verified": False,
            "note": "Delivery status grants no correctness verdict or reward; all source outcomes remain available to the controller.",
        }
        if self.mechanism_ledger_enabled:
            from .mechanism_ledger import repeated_implementation
            from .source_archive import source_files
            ledger = read_json(workspace / "task/mechanism_ledger.full.json") or {}
            files = {p.relative_to(workspace / "submission").as_posix(): p.read_bytes()
                     for p in source_files(workspace / "submission")}
            repeated = repeated_implementation(files, ledger)
            review["repeated_implementation_refs"] = repeated
            review["repeat_is_semantic_equivalence_proof"] = False
            if repeated and not deviations:
                missing.append(
                    "new implementation or a reasoned deviation for repeated source; "
                    "see repeated_implementation_refs"
                )
                review["status"] = "incomplete"
        atomic_write_json(workspace / "completion_review.json", review)
        return review
