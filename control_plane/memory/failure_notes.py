"""Deterministic failure signatures and negative lessons from published notes.

Inputs are evaluator-owned records projected by ``ExperiencePublisher`` (cases,
coverage, diagnostic excerpts, plan execution).  Nothing here is inferred from
agent prose: every claim carries an authority label, and agent self-reports stay
separately marked as unverified.
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from control_plane.memory.capability import render_capability, strip_capability_block

FAILURE_STATES = {"failed", "error", "cascade", "incorrect", "timeout", "nan", "mismatch"}

ERROR_LINE = re.compile(r"error:\s*(.+)$", re.IGNORECASE)
ERROR_CODE = re.compile(r"(?:error\s*code(?:\s*is)?|errcode|errorcode|ret(?:urn)?\s*code)"
                        r"[^0-9A-Za-z]*(\d{5,6})", re.IGNORECASE)
BARE_CODE = re.compile(r"\b(EZ\d{4,5})\b")

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)

_MAX_LESSON_CHARS = 420


def parse_published_record(note: str) -> dict[str, Any] | None:
    """Extract the record JSON embedded in a published ReMe note."""
    match = _JSON_BLOCK.search(str(note or ""))
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def record_id(record: Mapping[str, Any]) -> str:
    run_id = str(record.get("run_id") or "").strip()
    candidate = str(record.get("candidate_id") or "").strip()
    if run_id and candidate:
        return f"{run_id}:{candidate}"
    return candidate


def _lines(text: Any) -> list[str]:
    seen: set[str] = set()
    lines: list[str] = []
    for raw in str(text or "").splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if line and line not in seen:
            seen.add(line)
            lines.append(line)
    return lines


def _diagnostic_lines(record: Mapping[str, Any], limit: int = 40) -> list[str]:
    return _lines(record.get("diagnostic_excerpt"))[:limit]


def _stage(record: Mapping[str, Any]) -> str:
    status = str(record.get("status") or "").upper()
    if record.get("compile_success") is False or "COMPILE" in status or status == "STATIC_INVALID":
        return "compile"
    if "RUNTIME" in status or status in {"DEVICE_ERROR", "TIMEOUT"}:
        return "runtime"
    if status in {"INCORRECT", "CORRECTNESS_FAILED"}:
        return "correctness"
    if status == "CORRECT_PERF_PARTIAL" or record.get("performance_status"):
        return "performance"
    return "unknown"


def _coverage(record: Mapping[str, Any]) -> dict[str, int]:
    raw = record.get("coverage")
    if isinstance(raw, Mapping):
        values = {str(k): _int(v) for k, v in raw.items() if str(k).endswith("_cases")}
        if values:
            return values
    total = _int(record.get("correctness_total_cases")) or len(record.get("cases") or ())
    passed = _int(record.get("correctness_passed_cases"))
    return {"total_cases": total, "passed_cases": passed,
            "failed_cases": total - passed if total else 0}


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _cases(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    cases = record.get("cases")
    if not isinstance(cases, (list, tuple)):
        cases = record.get("observed_cases")
    return [dict(case) for case in cases or () if isinstance(case, Mapping)]


def _case_state(case: Mapping[str, Any]) -> str:
    state = str(case.get("state") or case.get("status") or "").strip().lower()
    if not state and case.get("passed") is True:
        return "passed"
    return state


def failure_signature(record: Mapping[str, Any], *, max_cases: int = 4) -> dict[str, Any]:
    """Verified failure facts: stage, first error, codes and failing cases."""
    status = str(record.get("status") or "unknown")
    lines = _diagnostic_lines(record)
    error_lines: list[str] = []
    for line in lines:
        match = ERROR_LINE.search(line)
        if match:
            message = match.group(1).strip()
            if message and message not in error_lines:
                error_lines.append(message[:240])
    codes = ERROR_CODE.findall(str(record.get("diagnostic_excerpt") or ""))
    codes += BARE_CODE.findall(str(record.get("diagnostic_excerpt") or ""))
    if not codes:
        codes = ERROR_CODE.findall(" ".join(lines))
    coverage = _coverage(record)
    counts: dict[str, int] = {}
    failing: list[dict[str, Any]] = []
    for case in _cases(record):
        state = _case_state(case)
        if state in FAILURE_STATES:
            counts[state] = counts.get(state, 0) + 1
            if len(failing) < max_cases:
                item = {"case_id": str(case.get("case_id") or case.get("case_number") or "?"),
                        "state": state}
                if case.get("failure_type"):
                    item["failure_type"] = str(case["failure_type"])
                reason = str(case.get("reason") or "").strip()
                if reason:
                    item["reason"] = re.sub(r"\s+", " ", reason)[:200]
                outputs = case.get("outputs")
                if isinstance(outputs, Mapping) and outputs:
                    summary = []
                    for name, checks in outputs.items():
                        if isinstance(checks, Mapping):
                            bad = [str(check) for check, value in checks.items()
                                   if str(value).lower() not in {"passed", "pass", "ok"}]
                            summary.append(f"{name}: {', '.join(bad) or 'all checks passed'}")
                        else:
                            summary.append(f"{name}: {checks}")
                    if summary:
                        item["outputs"] = "; ".join(summary)[:240]
                failing.append(item)
    return {
        "status": status,
        "stage": _stage(record),
        "compile_success": record.get("compile_success"),
        "first_error": (lines[0][:300] if lines else ""),
        "error_messages": error_lines[:3],
        "error_codes": sorted(set(codes))[:6],
        "coverage": coverage,
        "case_states": counts,
        "failing_cases": failing,
        "authority": "formal_evaluator",
    }


def negative_lessons(record: Mapping[str, Any], signature: Mapping[str, Any]) -> list[dict[str, str]]:
    """Actionable "do not repeat" items with the evidence each one rests on."""
    lessons: list[dict[str, str]] = []

    messages = list(signature.get("error_messages") or ())
    if messages and signature.get("stage") == "compile":
        lessons.append({
            "text": (
                f"Official compile rejected the source: {messages[0][:240]}. Do not "
                "resubmit the same construct without changing the reported line."
            ),
            "authority": "formal_evaluator",
            "evidence": "diagnostic_excerpt",
        })

    failing = list(signature.get("failing_cases") or ())
    if failing and signature.get("stage") != "compile":
        first = failing[0]
        detail = f" ({first.get('failure_type')})" if first.get("failure_type") else ""
        lessons.append({
            "text": (
                f"First failing case {first.get('case_id')}{detail}. Reproduce and fix "
                "this case before tuning the full case set."
            ),
            "authority": "formal_evaluator",
            "evidence": "cases",
        })

    states = signature.get("case_states") or {}
    cascade = _int(states.get("cascade")) or _int((signature.get("coverage") or {}).get("cascade_cases"))
    if cascade and not signature.get("case_states", {}).get("failed"):
        lessons.append({
            "text": (
                f"All {cascade} cases are cascade results of one upstream failure. "
                "Per-case tuning cannot help until the first error is fixed."
            ),
            "authority": "formal_evaluator",
            "evidence": "coverage",
        })

    claim = strip_capability_block(record.get("agent_claim") or "")
    if not claim:
        claims = record.get("intent_claims")
        if isinstance(claims, (list, tuple)) and claims:
            claim = str(claims[0])
    if claim:
        lessons.append({
            "text": f"Agent's own account (unverified): {claim[:_MAX_LESSON_CHARS]}",
            "authority": "agent_claim_unverified",
            "evidence": "agent_claim",
        })
    return lessons


def _coverage_text(signature: Mapping[str, Any]) -> str:
    coverage = signature.get("coverage") or {}
    parts = [f"{key}={value}" for key, value in coverage.items() if _int(value)]
    return ", ".join(parts) or "unknown"


def render_published_record(record: Mapping[str, Any], *, budget: int = 4000,
                            full_source: Mapping[str, Any] | None = None,
                            source_error: str = "") -> str:
    """Bound result prose; append verified complete source without truncation."""
    rid = record_id(record) or "unknown"
    status = str(record.get("status") or "unknown")
    signature = failure_signature(record)
    header = (f"[Skillbook experience] {rid} | "
              f"{record.get('operator') or 'unknown'} | {record.get('hardware') or 'unknown'} | "
              f"status={status} | stage={signature['stage']}")
    sections: list[str] = [header]
    details = [f"coverage: {_coverage_text(signature)}",
               f"authority: {record.get('authority') or 'unknown'}; "
               "evaluator facts are verified, agent claims are not"]
    speedup = record.get("speedup_vs_official")
    if isinstance(speedup, (int, float)):
        details.append(f"speedup_vs_official={speedup:.3f}")
    if record.get("measurement_kind") == "posthoc":
        details.append("measurement_kind=posthoc; outside the original search budget; "
                       f"extra_elapsed_seconds={record.get('extra_elapsed_seconds')}; "
                       f"original_candidate={record.get('original_candidate_id')}")
    family = str(record.get("architecture_family") or "").strip()
    if family:
        details.append(f"architecture_family={family}")
    sections.append("\n".join(details))
    description = render_capability(record)
    if description:
        sections.append(description)

    if status not in {"SUCCESS", "CORRECT_PERF_PARTIAL"}:
        facts = [f"failure_signature: stage={signature['stage']}"]
        if signature.get("compile_success") is not None:
            facts.append(f"compile_success={signature['compile_success']}")
        if signature["error_codes"]:
            facts.append("error_codes=" + ", ".join(signature["error_codes"]))
        if signature["error_messages"]:
            facts.append("error: " + signature["error_messages"][0])
        elif signature["first_error"]:
            facts.append("first_error: " + signature["first_error"])
        states = signature.get("case_states") or {}
        if states:
            facts.append("case_states: " + ", ".join(f"{k}={v}" for k, v in states.items()))
        for case in signature.get("failing_cases") or ():
            line = f"- case {case['case_id']} {case['state']}"
            if case.get("failure_type"):
                line += f" ({case['failure_type']})"
            if case.get("reason"):
                line += f": {case['reason']}"
            if case.get("outputs"):
                line += f" [checks {case['outputs']}]"
            facts.append(line)
        sections.append("\n".join([_section_title("verified failure facts")] + facts))

        lessons = negative_lessons(record, signature)
        if lessons:
            blocks = [_section_title("negative lessons (authority in brackets)")]
            for lesson in lessons[:4]:
                blocks.append(f"- [{lesson['authority']}] {lesson['text']}")
            sections.append("\n".join(blocks))

        diagnostic = "\n".join(_diagnostic_lines(record)[:16])
        if diagnostic:
            sections.append(_section_title("diagnostic excerpt") + "\n" + diagnostic)
    else:
        facts = [f"correctness passed: {_coverage_text(signature)}"]
        if isinstance(speedup, (int, float)):
            facts.append(f"speedup_vs_official={speedup:.3f}")
        if record.get("performance_status"):
            facts.append(f"performance_status={record['performance_status']}")
        sections.append("\n".join([_section_title("verified result")] + facts))
        claim = strip_capability_block(record.get("agent_claim") or "")
        if claim:
            sections.append(_section_title("agent claim (unverified)") + "\n" + claim[:800])

    repair_diff = str(record.get("repair_diff") or "").strip()
    if repair_diff:
        sections.append(_section_title("verified repair diff") + "\n" + repair_diff[:1200])
    code_snippet = str(record.get("code_snippet") or "").strip()
    if code_snippet:
        sections.append(_section_title("verified code snippet") + "\n" + code_snippet[:1400])

    source_ref = str(record.get("source_ref") or "").strip()
    if source_ref:
        sections.append(f"source_ref: {source_ref}")
    parent = str(record.get("parent_id") or "").strip()
    if parent and parent != "node-000000":
        sections.append(f"inherited_from: {parent}")

    text = fit_sections(sections, budget)
    if full_source is not None:
        manifest = json.dumps({key: value for key, value in full_source.items()
                               if key != "text"}, ensure_ascii=False, sort_keys=True)
        text += ("\n" + _section_title("complete archived implementation source; "
                  "historical teaching material, receiving task requires independent validation")
                 + "\nsource_manifest: " + manifest + "\n" + str(full_source["text"]))
    elif source_error:
        text += "\ncomplete_source_unavailable: " + source_error
    return text


def _section_title(text: str) -> str:
    return f"== {text} =="


def fit_sections(sections: Sequence[str], budget: int) -> str:
    budget = max(0, int(budget))
    kept: list[str] = []
    used = 0
    for section in sections:
        separator = 1 if kept else 0
        remaining = budget - used - separator
        if remaining <= 0:
            break
        if len(section) <= remaining:
            kept.append(section)
            used += separator + len(section)
            continue
        if remaining >= 120:
            marker = "\n[truncated by recall budget]"
            kept.append(section[:max(0, remaining - len(marker))] + marker)
        break
    return "\n".join(kept)
