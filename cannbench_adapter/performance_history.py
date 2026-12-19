from __future__ import annotations

from .fsutil import (
    atomic_write_json as _atomic_write_json,
    finite_float,
    utc_now as _utc_now,
)

import csv
import json
import math
import os
import re
import shutil
import statistics
import uuid
from pathlib import Path
from typing import Any, Callable

from .packaging import source_hash
from .source_archive import EXCLUDED_NAMES, EXCLUDED_SUFFIXES
from .report_contract import case_number


SCHEMA_VERSION = 1

# Progress lines the official harness prints per executed case.  Only lines
# that completed a timed measurement carry ``耗时: <n>μs``; the correctness
# stage prints ``耗时: N/A`` and is ignored.  This parser is a post-hoc
# observation source for runs whose report chain was cut off (e.g. a staged
# evaluation killed by its outer timeout), never a formal scoring path.
STDOUT_CASE_TIMING_RE = re.compile(
    r"\[(?P<index>\d+)/(?P<total>\d+)\](?P<body>[^\n]*?)"
    r"耗时:\s*(?P<elapsed>[0-9]+(?:\.[0-9]+)?)μs"
)
_STDOUT_CASE_ID_PREFIX_RE = re.compile(r"^\s*(?P<case_id>[^:\s][^:]*):")

CSV_FIELDS = (
    "measurement_id",
    "recorded_at",
    "trigger",
    "candidate_id",
    "source_sha256",
    "is_new_candidate",
    "status",
    "compile_success",
    "correctness_passed",
    "final_passed",
    "comparable_cases",
    "elapsed_us_geomean",
    "baseline_perf_us_geomean",
    "speedup_vs_official_baseline",
    "speedup_vs_first_correct",
    "speedup_vs_previous_correct_candidate",
    "speedup_vs_best_before",
    "official_score",
    "evaluation_run_id",
    "evaluation_run_dir",
    "snapshot_path",
    "intent_id",
    "analysis_id",
    "recommendation_id",
    "bottleneck_id",
    "variant_id",
    "parent_candidate_id",
    "repair_attempt",
    "profile_signature_before",
    "profile_signature_after",
    "variant_outcome",
    "error",
)




def _positive_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _geomean(values: list[float]) -> float | None:
    positive = [value for value in values if math.isfinite(value) and value > 0]
    if not positive:
        return None
    return math.exp(statistics.fmean(math.log(value) for value in positive))


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _read_final_report(result: dict[str, Any]) -> dict[str, Any] | None:
    report = (result.get("reports") or {}).get("final")
    if not report:
        return None
    try:
        payload = json.loads(Path(report).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def extract_official_performance(result: dict[str, Any]) -> dict[str, Any]:
    """Extract comparable per-case latency and speedup from one official final report."""

    payload = _read_final_report(result)
    operator_payload: dict[str, Any] | None = None
    if payload is not None:
        operators = [item for item in payload.get("operators", []) if isinstance(item, dict)]
        expected = result.get("operator")
        operator_payload = next(
            (item for item in operators if item.get("operator") == expected),
            operators[0] if len(operators) == 1 else None,
        )

    normalized_cases: list[dict[str, Any]] = []
    for case in (operator_payload or {}).get("cases", []):
        if not isinstance(case, dict):
            continue
        accuracy = case.get("accuracy") if isinstance(case.get("accuracy"), dict) else {}
        elapsed_us = _positive_float(case.get("elapsed_us"))
        baseline_us = _positive_float(case.get("baseline_perf_us"))
        speedup = _positive_float(case.get("speedup"))
        if speedup is None and elapsed_us is not None and baseline_us is not None:
            speedup = baseline_us / elapsed_us
        normalized_cases.append(
            {
                "case_id": case.get("case_id"),
                "status": case.get("status"),
                "accuracy_passed": accuracy.get("passed"),
                "elapsed_us": elapsed_us,
                "baseline_perf_us": baseline_us,
                "speedup": speedup,
                "perf_score": finite_float(case.get("perf_score")),
            }
        )

    comparable = [
        case
        for case in normalized_cases
        if case["status"] == "success"
        and case["accuracy_passed"] is True
        and case["elapsed_us"] is not None
        and case["baseline_perf_us"] is not None
        and case["speedup"] is not None
    ]
    return {
        "score_eligible": result.get("score_eligible", (operator_payload or {}).get("score_eligible", True)),
        "security_status": result.get("security_status", (operator_payload or {}).get("security_status", "passed")),
        "case_count": len(normalized_cases),
        "comparable_cases": len(comparable),
        "elapsed_us_geomean": _geomean([case["elapsed_us"] for case in comparable]),
        "baseline_perf_us_geomean": _geomean(
            [case["baseline_perf_us"] for case in comparable]
        ),
        "speedup_vs_official_baseline": _geomean([case["speedup"] for case in comparable]),
        "official_score": finite_float(result.get("score")),
        "cases": normalized_cases,
    }


def comparable_performance_problem(performance: dict[str, Any], expected_cases: int | None = None) -> str | None:
    """Require real positive timing for every case, not a partial geometric mean."""
    if performance.get("score_eligible") is False:
        return "security: " + str(performance.get("security_status") or "review_required")
    count = performance.get("case_count", 0)
    if not count or (expected_cases is not None and count != expected_cases):
        return f"performance case count {count}, expected {expected_cases or 'nonzero'}"
    ids = [case.get("case_id") for case in performance.get("cases", [])]
    if ids:
        numbers = [case_number(value) for value in ids]
        if len(numbers) != count or len(set(numbers)) != count or any(value is None for value in numbers):
            return "missing or duplicate performance case identity"
        if expected_cases is not None and set(numbers) != set(range(1, expected_cases + 1)):
            return "performance does not cover the required public case identities"
    comparable = performance.get("comparable_cases", 0)
    if comparable != count:
        return f"comparable performance available for {comparable}/{count} cases"
    if _positive_float(performance.get("speedup_vs_official_baseline")) is None:
        return "no positive finite official speedup"
    return None


def parse_stdout_case_timings(stdout: str) -> dict[str, dict[str, Any]]:
    """Recover per-case ``elapsed_us`` from an official stdout log, post hoc.

    Returns records keyed by the official case id printed by the harness.  A
    case that is timed more than once (e.g. a repeated performance stage)
    keeps its last timed occurrence.  These are measurement observations with
    a distinct identity, not an official score: callers must not aggregate
    them into a comparable speedup.
    """
    timings: dict[str, dict[str, Any]] = {}
    for match in STDOUT_CASE_TIMING_RE.finditer(stdout or ""):
        try:
            elapsed = float(match.group("elapsed"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(elapsed) or elapsed <= 0:
            continue
        index = int(match.group("index"))
        body = match.group("body") or ""
        prefix = _STDOUT_CASE_ID_PREFIX_RE.match(body)
        case_id = prefix.group("case_id").strip() if prefix else ""
        if not case_id:
            case_id = f"case_{index}"
        number = case_number(case_id)
        if number is None:
            number = index
        timings[case_id] = {
            "case_id": case_id,
            "case_number": number,
            "index": index,
            "total_cases": int(match.group("total")),
            "elapsed_us": elapsed,
        }
    return timings


def _snapshot_ignore(_directory: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in EXCLUDED_NAMES or Path(name).suffix in EXCLUDED_SUFFIXES:
            ignored.add(name)
    return ignored


class PerformanceHistory:
    """Framework-owned, append-only history for evaluated source candidates."""

    def __init__(
        self,
        root: Path,
        *,
        operator: str,
        function_name: str,
        condition: str,
        run_id: str,
        max_unique_candidates: int = 30,
        min_correct_candidates: int = 4,
        plateau_window: int = 3,
        min_improvement_percent: float = 1.0,
    ) -> None:
        if max_unique_candidates < 1:
            raise ValueError("max_unique_candidates must be positive")
        if plateau_window < 1:
            raise ValueError("plateau_window must be positive")
        if min_correct_candidates <= plateau_window:
            raise ValueError("min_correct_candidates must exceed plateau_window")
        if min_improvement_percent < 0:
            raise ValueError("min_improvement_percent must be non-negative")

        self.root = Path(root)
        self.operator = operator
        self.function_name = function_name
        self.condition = condition
        self.run_id = run_id
        self.max_unique_candidates = int(max_unique_candidates)
        self.min_correct_candidates = int(min_correct_candidates)
        self.plateau_window = int(plateau_window)
        self.min_improvement_percent = float(min_improvement_percent)
        self.history_path = self.root / "performance_history.jsonl"
        self.csv_path = self.root / "performance_history.csv"
        self.summary_path = self.root / "summary.json"
        self.candidates_root = self.root / "candidates"
        self._initialize()

    @classmethod
    def from_config(
        cls,
        root: Path,
        *,
        operator: str,
        function_name: str,
        condition: str,
        run_id: str,
        config: dict[str, Any],
    ) -> "PerformanceHistory":
        policy = config.get("performance_optimization") or {}
        return cls(
            root,
            operator=operator,
            function_name=function_name,
            condition=condition,
            run_id=run_id,
            max_unique_candidates=int(policy.get("max_unique_candidates", 30)),
            min_correct_candidates=int(policy.get("min_correct_candidates", 4)),
            plateau_window=int(policy.get("plateau_window", 3)),
            min_improvement_percent=float(policy.get("min_improvement_percent", 1.0)),
        )

    def _initialize(self) -> None:
        self.candidates_root.mkdir(parents=True, exist_ok=True)
        metadata_path = self.root / "metadata.json"
        expected = {
            "schema_version": SCHEMA_VERSION,
            "operator": self.operator,
            "function_name": self.function_name,
            "condition": self.condition,
            "run_id": self.run_id,
            "policy": {
                "max_unique_candidates": self.max_unique_candidates,
                "min_correct_candidates": self.min_correct_candidates,
                "plateau_window": self.plateau_window,
                "min_improvement_percent": self.min_improvement_percent,
            },
        }
        if metadata_path.is_file():
            actual = json.loads(metadata_path.read_text(encoding="utf-8"))
            for key in ("schema_version", "operator", "function_name", "condition", "run_id"):
                if actual.get(key) != expected[key]:
                    raise ValueError(f"performance history metadata mismatch for {key}")
            return
        _atomic_write_json(metadata_path, {**expected, "created_at": _utc_now()})

    def _rows(self) -> list[dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.history_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows

    def _candidate_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for path in sorted(self.candidates_root.glob("candidate-*/candidate.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(value, dict):
                records.append(value)
        return records

    def capture_candidate(self, source_root: Path) -> dict[str, Any]:
        source_root = Path(source_root)
        source_exists = source_root.is_dir()
        digest = source_hash(source_root)
        for record in self._candidate_records():
            if record.get("source_sha256") == digest:
                return {**record, "is_new_candidate": False}

        existing = self._candidate_records()
        numbers = []
        for record in existing:
            try:
                numbers.append(int(str(record.get("candidate_id", "")).split("-")[-1]))
            except ValueError:
                continue
        candidate_id = f"candidate-{max(numbers, default=0) + 1:03d}"
        destination = self.candidates_root / candidate_id
        temporary = self.candidates_root / f".{candidate_id}.{uuid.uuid4().hex}.tmp"
        snapshot = temporary / "submission"
        try:
            if source_exists:
                shutil.copytree(source_root, snapshot, ignore=_snapshot_ignore)
            else:
                snapshot.mkdir(parents=True)
            snapshot_digest = source_hash(snapshot)
            if snapshot_digest != digest:
                raise RuntimeError("submission changed while the framework captured a candidate")
            record = {
                "schema_version": SCHEMA_VERSION,
                "candidate_id": candidate_id,
                "source_sha256": digest,
                "source_exists": source_exists,
                "captured_at": _utc_now(),
                "snapshot_path": str((destination / "submission").resolve()),
            }
            _atomic_write_json(temporary / "candidate.json", record)
            os.replace(temporary, destination)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return {**record, "is_new_candidate": True}

    @staticmethod
    def _successful(row: dict[str, Any]) -> bool:
        return bool(
            row.get("correctness_passed") is True
            and row.get("score_eligible") is not False
            and row.get("final_passed") is True
            and _positive_float(row.get("speedup_vs_official_baseline")) is not None
        )

    def _candidate_stats(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for row in rows:
            candidate_id = row.get("candidate_id")
            if not isinstance(candidate_id, str):
                continue
            if candidate_id not in by_id:
                order.append(candidate_id)
                by_id[candidate_id] = {
                    "candidate_id": candidate_id,
                    "source_sha256": row.get("source_sha256"),
                    "snapshot_path": row.get("snapshot_path"),
                    "measurements": 0,
                    "successful_measurements": 0,
                    "speedups": [],
                    "scores": [],
                }
            item = by_id[candidate_id]
            item["measurements"] += 1
            if self._successful(row):
                item["successful_measurements"] += 1
                item["speedups"].append(float(row["speedup_vs_official_baseline"]))
                score = finite_float(row.get("official_score"))
                if score is not None:
                    item["scores"].append(score)

        result: list[dict[str, Any]] = []
        for candidate_id in order:
            item = by_id[candidate_id]
            speedups = item.pop("speedups")
            scores = item.pop("scores")
            item["speedup_vs_official_baseline_median"] = (
                statistics.median(speedups) if speedups else None
            )
            item["official_score_median"] = statistics.median(scores) if scores else None
            result.append(item)
        return result

    def _build_summary(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        candidates = self._candidate_stats(rows)
        correct = [
            item
            for item in candidates
            if item.get("speedup_vs_official_baseline_median") is not None
        ]
        best = max(
            correct,
            key=lambda item: float(item["speedup_vs_official_baseline_median"]),
            default=None,
        )
        plateau = False
        recent_improvement_percent: float | None = None
        if len(correct) >= self.min_correct_candidates:
            prior = correct[: -self.plateau_window]
            recent = correct[-self.plateau_window :]
            if prior:
                prior_best = max(float(item["speedup_vs_official_baseline_median"]) for item in prior)
                recent_best = max(float(item["speedup_vs_official_baseline_median"]) for item in recent)
                recent_improvement_percent = (recent_best / prior_best - 1.0) * 100.0
                plateau = recent_improvement_percent < self.min_improvement_percent

        budget_exhausted = len(candidates) >= self.max_unique_candidates
        if budget_exhausted:
            stop_reason = "candidate_budget_exhausted"
        else:
            stop_reason = None
        should_continue = not budget_exhausted
        recommendation = (
            "Stop editing and leave the best correct candidate in submission/."
            if stop_reason
            else (
                "Establish an officially correct candidate before performance optimization."
                if not correct
                else "Continue with the next evidence-supported variant; measured plateau is diagnostic only and is not a terminal condition."
            )
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "updated_at": _utc_now(),
            "operator": self.operator,
            "condition": self.condition,
            "run_id": self.run_id,
            "history_jsonl": str(self.history_path.resolve()),
            "history_csv": str(self.csv_path.resolve()),
            "measurements": len(rows),
            "unique_candidates": len(candidates),
            "correct_candidates": len(correct),
            "best_candidate": best,
            "plateau": plateau,
            "recent_improvement_percent": recent_improvement_percent,
            "diagnostic_stop_reason": "measured_plateau" if plateau else None,
            "budget_exhausted": budget_exhausted,
            "should_continue": should_continue,
            "stop_reason": stop_reason,
            "recommendation": recommendation,
            "policy": {
                "max_unique_candidates": self.max_unique_candidates,
                "min_correct_candidates": self.min_correct_candidates,
                "plateau_window": self.plateau_window,
                "min_improvement_percent": self.min_improvement_percent,
            },
            "candidates": candidates,
        }

    def summary(self) -> dict[str, Any]:
        return self._build_summary(self._rows())

    def _write_csv(self, rows: list[dict[str, Any]]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.csv_path.with_name(f".{self.csv_path.name}.{uuid.uuid4().hex}.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, self.csv_path)

    def _append(self, entry: dict[str, Any]) -> dict[str, Any]:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        rows = self._rows()
        self._write_csv(rows)
        summary = self._build_summary(rows)
        _atomic_write_json(self.summary_path, summary)
        return summary

    def record_result(
        self,
        candidate: dict[str, Any],
        result: dict[str, Any],
        *,
        trigger: str,
        error: str | None = None,
        optimization_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prior_rows = self._rows()
        prior_stats = self._candidate_stats(prior_rows)
        prior_correct_all = [
            item
            for item in prior_stats
            if item.get("speedup_vs_official_baseline_median") is not None
        ]
        prior_other_correct = [
            item
            for item in prior_correct_all
            if item.get("speedup_vs_official_baseline_median") is not None
            and item.get("candidate_id") != candidate["candidate_id"]
        ]
        performance = extract_official_performance(result)
        current_speedup = performance["speedup_vs_official_baseline"]
        first_speedup = (
            float(prior_correct_all[0]["speedup_vs_official_baseline_median"])
            if prior_correct_all
            else current_speedup
        )
        previous_speedup = (
            float(prior_other_correct[-1]["speedup_vs_official_baseline_median"])
            if prior_other_correct
            else None
        )
        best_before = (
            max(
                float(item["speedup_vs_official_baseline_median"])
                for item in prior_other_correct
            )
            if prior_other_correct
            else None
        )
        entry = {
            "schema_version": SCHEMA_VERSION,
            "measurement_id": f"measurement-{len(prior_rows) + 1:04d}",
            "recorded_at": _utc_now(),
            "trigger": trigger,
            "candidate_id": candidate["candidate_id"],
            "source_sha256": candidate["source_sha256"],
            "is_new_candidate": candidate["is_new_candidate"],
            "snapshot_path": candidate["snapshot_path"],
            "status": result.get("status"),
            "compile_success": result.get("compile_success"),
            "correctness_passed": result.get("correctness_passed"),
            "final_passed": result.get("final_passed"),
            "official_evaluation_completed": result.get("official_evaluation_completed"),
            **{key: value for key, value in performance.items() if key != "cases"},
            "speedup_vs_first_correct": _ratio(current_speedup, first_speedup),
            "speedup_vs_previous_correct_candidate": _ratio(current_speedup, previous_speedup),
            "speedup_vs_best_before": _ratio(current_speedup, best_before),
            "evaluation_run_id": result.get("evaluation_run_id"),
            "evaluation_run_dir": result.get("evaluation_run_dir"),
            "reports": result.get("reports") or {},
            "error": error,
            "cases": performance["cases"],
        }
        context = optimization_context or {}
        for key in (
            "intent_id",
            "analysis_id",
            "recommendation_id",
            "bottleneck_id",
            "variant_id",
            "parent_candidate_id",
            "repair_attempt",
            "profile_signature_before",
            "profile_signature_after",
            "variant_outcome",
        ):
            entry[key] = context.get(key)
        summary = self._append(entry)
        return {
            "measurement_id": entry["measurement_id"],
            "candidate_id": entry["candidate_id"],
            "source_sha256": entry["source_sha256"],
            "speedup_vs_official_baseline": entry["speedup_vs_official_baseline"],
            "speedup_vs_first_correct": entry["speedup_vs_first_correct"],
            "speedup_vs_previous_correct_candidate": entry[
                "speedup_vs_previous_correct_candidate"
            ],
            "speedup_vs_best_before": entry["speedup_vs_best_before"],
            **{
                key: entry.get(key)
                for key in (
                    "intent_id",
                    "analysis_id",
                    "recommendation_id",
                    "bottleneck_id",
                    "variant_id",
                    "parent_candidate_id",
                    "repair_attempt",
                    "profile_signature_before",
                    "profile_signature_after",
                    "variant_outcome",
                )
            },
            **summary,
        }

    def evaluate(
        self,
        source_root: Path,
        evaluator: Callable[[], dict[str, Any]],
        *,
        trigger: str,
        optimization_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        candidate = self.capture_candidate(source_root)
        try:
            result = evaluator()
        except Exception as exc:
            synthetic = {
                "status": "adapter_error",
                "compile_success": None,
                "correctness_passed": None,
                "final_passed": None,
                "official_evaluation_completed": False,
                "score": None,
                "reports": {},
            }
            self.record_result(
                candidate,
                synthetic,
                trigger=trigger,
                error=f"{type(exc).__name__}: {exc}",
                optimization_context=optimization_context,
            )
            raise
        tracking = self.record_result(
            candidate,
            result,
            trigger=trigger,
            optimization_context=optimization_context,
        )
        return {**result, "performance_history": tracking}

    def restore_source_hash(self, source_root: Path, source_sha256: str) -> dict[str, Any]:
        """Restore a captured candidate by source hash, preserving the current tree."""
        source_root = Path(source_root)
        target = next(
            (
                record
                for record in self._candidate_records()
                if record.get("source_sha256") == str(source_sha256)
            ),
            None,
        )
        if target is None:
            return {"restored": False, "reason": "source_hash_not_captured"}
        snapshot = Path(str(target.get("snapshot_path") or ""))
        if not snapshot.is_dir() or source_hash(snapshot) != str(source_sha256):
            raise RuntimeError("requested candidate snapshot is missing or failed its source hash check")
        temporary = source_root.with_name(f".{source_root.name}.restore.{uuid.uuid4().hex}.tmp")
        previous = source_root.with_name(f".{source_root.name}.restore-previous.{uuid.uuid4().hex}")
        shutil.copytree(snapshot, temporary)
        try:
            if source_root.exists():
                os.replace(source_root, previous)
            os.replace(temporary, source_root)
        except Exception:
            if not source_root.exists() and previous.exists():
                os.replace(previous, source_root)
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        if previous.exists():
            preserved = self.root / "superseded_at_restore" / source_hash(previous) / "submission"
            preserved.parent.mkdir(parents=True, exist_ok=True)
            if not preserved.exists():
                os.replace(previous, preserved)
            else:
                shutil.rmtree(previous)
        return {
            "restored": True,
            "candidate_id": target.get("candidate_id"),
            "source_sha256": source_sha256,
        }

    def restore_best_submission(self, source_root: Path) -> dict[str, Any]:
        summary = self.summary()
        best = summary.get("best_candidate")
        if not isinstance(best, dict):
            return {"restored": False, "reason": "no_correct_candidate"}
        source_root = Path(source_root)
        current_sha256 = source_hash(source_root)
        best_sha256 = str(best["source_sha256"])
        if current_sha256 == best_sha256:
            return {
                "restored": False,
                "reason": "already_best",
                "candidate_id": best["candidate_id"],
                "source_sha256": best_sha256,
            }

        snapshot = Path(str(best["snapshot_path"]))
        if not snapshot.is_dir() or source_hash(snapshot) != best_sha256:
            raise RuntimeError("best candidate snapshot is missing or failed its source hash check")
        temporary = source_root.with_name(f".{source_root.name}.best.{uuid.uuid4().hex}.tmp")
        previous = source_root.with_name(f".{source_root.name}.previous.{uuid.uuid4().hex}")
        shutil.copytree(snapshot, temporary)
        if source_hash(temporary) != best_sha256:
            shutil.rmtree(temporary, ignore_errors=True)
            raise RuntimeError("restored best candidate failed its source hash check")
        try:
            if source_root.exists():
                os.replace(source_root, previous)
            os.replace(temporary, source_root)
        except Exception:
            if not source_root.exists() and previous.exists():
                os.replace(previous, source_root)
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        if previous.exists():
            preserved = self.root / "superseded_at_finalize" / current_sha256 / "submission"
            preserved.parent.mkdir(parents=True, exist_ok=True)
            if preserved.exists():
                shutil.rmtree(previous)
            else:
                os.replace(previous, preserved)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "restored": True,
            "restored_at": _utc_now(),
            "candidate_id": best["candidate_id"],
            "source_sha256": best_sha256,
            "superseded_source_sha256": current_sha256,
        }
        _atomic_write_json(self.root / "best_restore.json", manifest)
        return manifest


__all__ = ["PerformanceHistory", "extract_official_performance"]
