"""Mapping from cannbench_adapter raw verdicts to shared evidence contracts.

The formal evaluator remains the authority (INV-01); this module only maps its
raw verdict dict onto the shared :class:`EvaluationResult`, preserving
correctness/performance/infrastructure classification (INV-03) and the
partial-performance verdict semantics.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional

from cannbench_adapter.correctness import render_correctness_feedback
from cannbench_adapter.evaluator import (
    MEASUREMENT_RETRYABLE_STATUSES,
    extract_failure_digest,
    extract_failure_evidence,
)
from cannbench_adapter.performance_history import (
    comparable_performance_problem,
    extract_official_performance,
)
from control_plane.contracts.evidence import (
    COMPILE_ERROR,
    CORRECT_PERF_PARTIAL,
    INCORRECT,
    RUNTIME_ERROR,
    STATIC_INVALID,
    SUCCESS,
    EvaluationResult,
)


def _finite_score(result: Mapping[str, Any]) -> Optional[float]:
    raw = result.get("overall_score")
    if raw is None:
        raw = result.get("score")
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None
    return value if (value is not None and math.isfinite(value)) else None


def _compile_success_flag(result: Mapping[str, Any]) -> Optional[bool]:
    raw = result.get("compile_success")
    return raw if isinstance(raw, bool) else None


def _base_eval_details(result: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "overall_score": _finite_score(result),
        "compile_success": _compile_success_flag(result),
    }


def map_adapter_result(
    result: Dict[str, Any],
    performance_fn: Callable[[Dict[str, Any]], Dict[str, Any]] = extract_official_performance,
) -> EvaluationResult:
    """Map one cannbench_adapter verdict onto a MCTS evaluation result."""
    base_details = _base_eval_details(result)
    status = str(result.get("status") or "")
    if status == "static_invalid":
        validation = result.get("static_validation") or {}
        reasons = validation.get("reasons") or validation.get("errors") or []
        return EvaluationResult(
            status=STATIC_INVALID,
            message="; ".join(str(reason) for reason in reasons) or "static validation failed",
            details={**base_details, "static_validation": validation},
        )
    if result.get("compile_success") is False:
        reason = str(result.get("compilation_error") or "").strip()
        details = {**base_details, "compile_success": False, "reports": result.get("reports") or {}}
        message = f"official compilation failed ({status})"
        if reason:
            message += "\n\n" + reason
            details["compilation_error"] = reason
        return EvaluationResult(status=COMPILE_ERROR, message=message, details=details)
    correctness = result.get("correctness_passed")
    if result.get("score_eligible") is False:
        security = {key: result.get(key) for key in (
            "security_status", "security_evidence", "security_review", "score_eligible")}
        details = {**base_details, "security": security, "reports": result.get("reports") or {},
                   "diagnostic_score": result.get("score"),
                   "performance": performance_fn(result), "measurement_retryable": False,
                   "correctness_evidence": {"passed_cases": result.get("passed_cases"),
                                            "total_cases": result.get("total_cases")}}
        if result.get("security_status") == "failed":
            return EvaluationResult(status=STATIC_INVALID,
                                    message="submission rejected by confirmed security evidence",
                                    details=details)
        if correctness is True:
            return EvaluationResult(status=CORRECT_PERF_PARTIAL,
                                    message="measured performance retained; security review required",
                                    performance_status="security_review_required",
                                    observed_cases=tuple(result.get("observed_cases") or ()),
                                    details=details)
    if correctness is False:
        # Feed the official report's failed-case evidence straight into the
        # message: the DEBUG repair agent used to receive a single bare
        # line and had to guess which cases failed and how.
        digest = extract_failure_digest(result)
        evidence = extract_failure_evidence(result)
        structured_feedback = render_correctness_feedback(evidence) if evidence else ""
        feedback = digest
        if structured_feedback and structured_feedback not in feedback:
            feedback = f"{feedback}\n\n{structured_feedback}" if feedback else structured_feedback
        message = f"correctness failed ({status})"
        if feedback:
            message += "\n\n" + feedback
        failure_types = set(evidence.get("failure_type_counts") or {})
        runtime_failure = bool(failure_types & {
            "compile_runtime_error", "runtime_error", "interface_error", "timeout",
            "subprocess_failure", "oom_killed",
        })
        details = {
            **base_details,
            "reports": result.get("reports") or {},
            "verdict_stage": evidence.get("result_stage"),
            "failure_digest": feedback,
            "correctness_evidence": evidence,
        }
        if failure_types - {"cascade_device", "skipped"} == {"golden_error"}:
            return EvaluationResult.infra_error(message, retryable=False,
                                                failure_kind="golden_error", **details)
        return EvaluationResult(
            status=RUNTIME_ERROR if runtime_failure else INCORRECT,
            message=message,
            details=details,
        )
    if (
        correctness is not True
        or status == "runtime_unavailable"
        or status == "official_report_incomplete"
    ):
        # Incomplete official evidence is infrastructure: no candidate verdict,
        # no node, no reward.  A correct-but-unmeasured candidate reaches the
        # CORRECT_PERF_PARTIAL branch below instead.
        failure_kind = result.get("failure_kind") or (
            "runtime_unavailable" if status == "runtime_unavailable" else
            "incomplete_official_evidence" if result.get("reports") else "missing_official_verdict"
        )
        correctness_evidence = extract_failure_evidence(result)
        if (
            not correctness_evidence
            and result.get("total_cases") is not None
        ):
            correctness_evidence = {
                "passed_cases": result.get("passed_cases"),
                "total_cases": result.get("total_cases"),
            }
        return EvaluationResult.infra_error(
            str(result.get("runtime_unavailable_reason") or f"official evidence incomplete: {status or 'unknown'}"),
            **base_details,
            adapter_status=status,
            retryable=bool(result.get("retryable", False)),
            failure_kind=failure_kind,
            correctness_passed=correctness,
            correctness_evidence=correctness_evidence,
            reports=result.get("reports") or {},
            measurement_retryable=bool(
                result.get("measurement_retryable")
                or failure_kind in MEASUREMENT_RETRYABLE_STATUSES
            ),
            timeout_stage=str(result.get("timeout_stage") or ""),
            evaluation_stages=list(result.get("evaluation_stages") or []),
            measurement_attempt=result.get("measurement_attempt"),
        )
    if status == "correct_perf_partial":
        # The adapter produced an official correctness verdict and no complete
        # formal performance result.  The cause is evidence-based: a measured
        # extremely-slow case, a sampling timeout, a budget exhaust, or a
        # preparation-stage timeout.  Correctness is authoritative; the
        # aggregate speedup is deliberately absent.
        if correctness is not True:
            return EvaluationResult.infra_error(
                "adapter reported correct_perf_partial without complete correctness",
                **base_details,
                failure_kind="invalid_partial_result",
                retryable=False,
            )
        evidence = {
            "passed_cases": result.get("passed_cases"),
            "total_cases": result.get("total_cases"),
        }
        observed = tuple(result.get("observed_cases") or ())
        partial_evidence = dict(result.get("partial_evidence") or {})
        performance_status = str(
            result.get("performance_status") or "performance_early_stop"
        )
        retryable = bool(
            result.get("measurement_retryable")
            or performance_status in MEASUREMENT_RETRYABLE_STATUSES
        )
        return EvaluationResult(
            status=CORRECT_PERF_PARTIAL,
            message=(
                "correct candidate without complete comparable performance: "
                + performance_status
                + _observed_message(observed)
            ),
            performance_status=performance_status,
            observed_cases=observed,
            details={
                **base_details,
                "reports": result.get("reports") or {},
                "verdict_stage": "correctness",
                "correctness_evidence": evidence,
                "performance": result.get("performance") or {},
                "partial_evidence": partial_evidence,
                "observed_cases": list(observed),
                "measurement_retryable": retryable,
                "timeout_stage": str(result.get("timeout_stage") or ""),
                "evaluation_stages": list(result.get("evaluation_stages") or []),
                "measurement_attempt": result.get("measurement_attempt"),
                "reuse": dict(result.get("reuse") or {}),
            },
        )
    performance = performance_fn(result)
    speedup = performance.get("speedup_vs_official_baseline")
    problem = comparable_performance_problem(performance, result.get("total_cases"))
    if problem:
        # Complete official correctness without a complete formal performance
        # result is the CORRECT_PERF_PARTIAL contract, never a candidate
        # failure and never an aggregate speedup.  Re-measuring the same source
        # is the first response to the cause.
        performance_status = str(
            result.get("performance_status") or "performance_incomplete"
        )
        return EvaluationResult(
            status=CORRECT_PERF_PARTIAL,
            message="correct candidate without complete comparable performance: "
            + performance_status
            + (f" ({problem})" if problem else ""),
            performance_status=performance_status,
            observed_cases=tuple(result.get("observed_cases") or ()),
            details={
                **base_details,
                "reports": result.get("reports") or {},
                "verdict_stage": "performance",
                "correctness_evidence": {
                    "passed_cases": result.get("passed_cases"),
                    "total_cases": result.get("total_cases"),
                },
                "performance": performance,
                "measurement_retryable": True,
                "performance_problem": problem,
                "timeout_stage": str(result.get("timeout_stage") or ""),
            },
        )
    return EvaluationResult(
        status=SUCCESS,
        speedup=float(speedup),
        message="correct candidate measured against the official baseline",
        details={
            **base_details,
            "comparable_cases": performance.get("comparable_cases"),
            "elapsed_us_geomean": performance.get("elapsed_us_geomean"),
            "baseline_perf_us_geomean": performance.get("baseline_perf_us_geomean"),
        },
    )


def _observed_message(observed) -> str:
    if not observed:
        return ""
    parts = []
    for row in list(observed)[:4]:
        if not isinstance(row, dict):
            continue
        case = row.get("case_number", row.get("case_id", "?"))
        elapsed = row.get("elapsed_us")
        if elapsed is None:
            # No valid timing is not a measured timeout: do not present it as
            # latency evidence.
            parts.append(f"case {case}: no valid timing")
        else:
            parts.append(f"case {case}: {elapsed} us")
    return " (observed " + ", ".join(parts) + ")" if parts else ""


__all__ = ["map_adapter_result"]
