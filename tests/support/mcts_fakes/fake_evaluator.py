"""Deterministic fake Evaluator for closed-loop testing without an NPU.

Outcomes are pure functions of the candidate's sha256, so repeated runs are
bit-identical.  Roughly the first quarter of the hash space fails
(compiler/runtime/static), a slice is incorrect, and the remainder is a
SUCCESS whose speedup is derived from the digest (range ~0.9..2.9, so
rewards ln(speedup) can be negative — paper-consistent, no clipping).
"""

from __future__ import annotations

from control_plane.contracts.candidate import CandidateSubmission
from control_plane.contracts.evidence import (
    COMPILE_ERROR,
    INCORRECT,
    RUNTIME_ERROR,
    STATIC_INVALID,
    SUCCESS,
    EvaluationResult,
)


class FakeEvaluator:
    def __init__(self, infra_prefix: str = "") -> None:
        self._infra_prefix = infra_prefix
        self.calls = 0
        self.infra_calls = 0

    def evaluate(self, submission: CandidateSubmission) -> EvaluationResult:
        self.calls += 1
        digest = submission.source_sha256
        if self._infra_prefix and digest.startswith(self._infra_prefix):
            self.infra_calls += 1
            return EvaluationResult.infra_error(
                "simulated device loss", digest=digest
            )
        bucket = int(digest[:2], 16)
        if bucket < 26:
            return EvaluationResult(
                status=COMPILE_ERROR, message="fake compile failure"
            )
        if bucket < 40:
            return EvaluationResult(
                status=RUNTIME_ERROR, message="fake runtime failure"
            )
        if bucket < 55:
            return EvaluationResult(
                status=INCORRECT, message="fake mismatch"
            )
        if bucket < 62:
            return EvaluationResult(
                status=STATIC_INVALID, message="fake static check failure"
            )
        speedup = 0.9 + (int(digest[2:10], 16) % 200) / 100.0
        return EvaluationResult(status=SUCCESS, speedup=speedup)
