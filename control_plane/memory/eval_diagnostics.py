"""Evaluation report parsing and deduplicated diagnostic extraction for ACE curation."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping

from cannbench_adapter.correctness import extract_correctness_evidence, render_correctness_feedback
from cannbench_adapter.feedback_summary import diagnostic_excerpt

_PLACEHOLDER_ERROR = "(error detail not captured)"
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_TIMESTAMP_RE = re.compile(r"\b20\d{2}[-/]\d{2}[-/]\d{2}[T _-]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_DRV_RE = re.compile(r"\bDRV\(\d+,\s*[^)]+\)")
_SLOT_RE = re.compile(r"\b(?:pid|tid|core|aicore|block|stream|task|device|rank|thread)(?:_id)?\s*[=:#_-]?\s*\d+\b", re.IGNORECASE)
_BRACKET_CORE_RE = re.compile(r"\[\s*(?:core|aicore|block|device|pid|tid)\s*[#:=_-]?\s*\d+\s*\]", re.IGNORECASE)

_HIGH_SIGNAL_RE = re.compile(
    r"(?:507\d{3}|mpu|invalid|error|fail|fault|exception|mismatch|nan|inf|assert|"
    r"cascade|ez\d{3,}|el\d{3,}|eh\d{3,}|e\d{5}|pc=|addr|reg|timeout|killed|core\s*dump)",
    re.IGNORECASE,
)


def _norm_line_key(line: str) -> str:
    clean = _ANSI_RE.sub("", line).strip()
    clean = _TIMESTAMP_RE.sub("<TS>", clean)
    clean = _DRV_RE.sub("DRV(<PID>)", clean)
    clean = _BRACKET_CORE_RE.sub("[<CORE>]", clean)
    clean = _SLOT_RE.sub("<ID>", clean)
    return re.sub(r"\s+", " ", clean).lower()


def dedupe_runtime_error_lines(text: str, *, max_chars: int = 2400) -> str:
    """Deduplicate multi-core/repeated NPU diagnostic lines while preserving error codes and details."""
    raw = str(text or "")
    if not raw.strip():
        return ""
    if "\\n" in raw and "\n" not in raw:
        raw = raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    raw = _ANSI_RE.sub("", raw)

    grouped: dict[str, tuple[str, int]] = {}
    order: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped == _PLACEHOLDER_ERROR:
            continue
        key = _norm_line_key(stripped)
        if not key:
            continue
        if key in grouped:
            first, count = grouped[key]
            grouped[key] = (first, count + 1)
        else:
            grouped[key] = (stripped, 1)
            order.append(key)

    if not order:
        return ""

    prioritized = [k for k in order if _HIGH_SIGNAL_RE.search(grouped[k][0])]
    others = [k for k in order if k not in set(prioritized)]
    selected_keys = prioritized if prioritized else others
    if prioritized and len("\n".join(grouped[k][0] for k in prioritized)) < max_chars // 2:
        selected_keys = prioritized + [k for k in others[:10]]

    out_lines: list[str] = []
    used = 0
    for key in selected_keys:
        line_text, count = grouped[key]
        rendered = f"{line_text} [x{count}]" if count > 1 else line_text
        if len(rendered) > 500:
            rendered = rendered[:497] + "..."
        extra = len(rendered) + (1 if out_lines else 0)
        if used + extra > max_chars:
            if not out_lines:
                out_lines.append(rendered[:max_chars])
            break
        out_lines.append(rendered)
        used += extra
    return "\n".join(out_lines)


def parse_markdown_correctness_counts(md_text: str) -> tuple[int | None, int | None]:
    """Parse (passed_cases, total_cases) from cann_correctness_eval_*.md."""
    text = str(md_text or "")
    if not text.strip():
        return None, None

    ratio_patterns = (
        r"(?:passed|pass|通过(?:用例)?|success)[^0-9\n]{0,18}(\d+)\s*/\s*(\d+)",
        r"(\d+)\s*/\s*(\d+)\s*(?:cases?\s*)?(?:passed|通过)",
    )
    for pat in ratio_patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            passed_val, total_val = int(match.group(1)), int(match.group(2))
            if total_val >= passed_val >= 0:
                return passed_val, total_val

    fail_ratio = re.search(r"(\d+)\s*/\s*(\d+)\s*(?:cases?\s*)?(?:failed|失败)", text, re.IGNORECASE)
    if fail_ratio:
        failed_val, total_val = int(fail_ratio.group(1)), int(fail_ratio.group(2))
        if total_val >= failed_val >= 0:
            return total_val - failed_val, total_val

    total_m = re.search(
        r"(?:total[_\s]*cases?|总用例数?|总计)\s*[:|]\s*(\d+)",
        text,
        re.IGNORECASE,
    )
    passed_m = re.search(
        r"(?:passed[_\s]*cases?|通过用例数?|通过数?|passed)\s*[:|]\s*(\d+)",
        text,
        re.IGNORECASE,
    )
    if total_m and passed_m:
        total_val, passed_val = int(total_m.group(1)), int(passed_m.group(1))
        if total_val >= passed_val >= 0:
            return passed_val, total_val

    table_total = 0
    table_passed = 0
    saw_status = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if not cells or all(re.fullmatch(r"[-:\s]+", c or "-") for c in cells):
            continue
        joined = " ".join(cells).lower()
        if any(hdr in joined for hdr in ("case_id", "case id", "用例", "status", "状态")) and not re.search(
            r"✅|❌|\b(?:passed|failed|cascade|skipped)\b", joined
        ):
            continue
        if re.search(r"✅|\b(?:pass|passed|success)\b", joined):
            saw_status = True
            table_total += 1
            table_passed += 1
        elif re.search(r"❌|\b(?:fail|failed|error|incorrect|runtime_error|cascade|skipped)\b", joined):
            saw_status = True
            table_total += 1
    if saw_status and table_total > 0:
        return table_passed, table_total
    return None, None


def find_eval_report_files(
    raw: Mapping[str, Any],
    report_dir: Path | None = None,
) -> dict[str, list[Path]]:
    """Locate evaluation JSON/MD artifacts scoped strictly to the candidate's report paths/dir."""
    buckets: dict[str, list[Path]] = {
        "compile_failed": [],
        "correctness_json": [],
        "final_json": [],
        "correctness_md": [],
        "performance_md": [],
    }
    seen: set[Path] = set()

    def _add(bucket: str, path: Path) -> None:
        if path.is_file() and path not in seen:
            seen.add(path)
            buckets[bucket].append(path)

    eval_run_id = str(raw.get("evaluation_run_id") or "").strip()
    search_dirs: list[Path] = []
    if report_dir is not None and report_dir.is_dir():
        if eval_run_id and "/" not in eval_run_id and (report_dir / "runs" / eval_run_id).is_dir():
            search_dirs.append(report_dir / "runs" / eval_run_id)
        search_dirs.append(report_dir)

    reports = raw.get("reports") or {}
    if isinstance(reports, Mapping):
        for key, val in reports.items():
            if not isinstance(val, str) or not val.strip():
                continue
            p = Path(val)
            if p.is_file():
                low = p.name.lower()
                if key == "compile_failed" or low == "compile_failed.json":
                    _add("compile_failed", p)
                elif key == "final" or low == "final.json":
                    _add("final_json", p)
                elif low.endswith(".json"):
                    _add("correctness_json", p)
                if p.parent.is_dir() and p.parent not in search_dirs:
                    search_dirs.append(p.parent)

    for base in search_dirs:
        for pattern, bucket in (
            ("cann_correctness_eval_*.json", "correctness_json"),
            ("correctness.json", "correctness_json"),
            ("final.json", "final_json"),
            ("compile_failed.json", "compile_failed"),
            ("cann_correctness_eval_*.md", "correctness_md"),
            ("cann_performance_eval_*.md", "performance_md"),
        ):
            for match in sorted(base.rglob(pattern)):
                _add(bucket, match)
    return buckets


def _int_or_none(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def resolve_case_counts(
    node: Mapping[str, Any],
    raw: Mapping[str, Any],
    result: Mapping[str, Any] | None = None,
    *,
    report_files: Mapping[str, list[Path]] | None = None,
) -> tuple[int | None, int | None]:
    """Resolve (passed_cases, total_cases) across node, formal result, JSON, and MD reports."""
    passed = _int_or_none(node.get("correctness_passed_cases"))
    total = _int_or_none(node.get("correctness_total_cases"))

    sources: list[Mapping[str, Any]] = []
    if isinstance(result, Mapping):
        if isinstance(result.get("coverage"), Mapping):
            sources.append(result["coverage"])
        sources.append(result)
    if isinstance(raw.get("coverage"), Mapping):
        sources.append(raw["coverage"])
    sources.append(raw)

    for src in sources:
        if passed is None:
            passed = _int_or_none(src.get("passed_cases"))
        if total is None:
            total = _int_or_none(src.get("total_cases"))
        if passed is not None and total is not None and total > 0:
            return passed, total

    if report_files:
        for path in [*(report_files.get("final_json") or ()), *(report_files.get("correctness_json") or ())]:
            try:
                ev = extract_correctness_evidence(path, max_cases=1)
            except (OSError, ValueError, TypeError):
                continue
            p_val = _int_or_none(ev.get("passed_cases"))
            t_val = _int_or_none(ev.get("total_cases"))
            if passed is None and p_val is not None:
                passed = p_val
            if total is None and t_val is not None and t_val > 0:
                total = t_val
            if passed is not None and total is not None and total > 0:
                return passed, total

        for path in report_files.get("correctness_md") or ():
            try:
                md_text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            p_val, t_val = parse_markdown_correctness_counts(md_text)
            if passed is None and p_val is not None:
                passed = p_val
            if total is None and t_val is not None and t_val > 0:
                total = t_val
            if passed is not None and total is not None and total > 0:
                return passed, total

    return passed, total


def extract_markdown_correctness_diagnostics(md_text: str, *, max_chars: int = 2000) -> str:
    """Extract failing cases, precision diffs, and deduped runtime errors from correctness MD."""
    if not md_text.strip():
        return ""
    interesting: list[str] = []
    for line in md_text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if ("| pass" in low or "✅" in s) and not _HIGH_SIGNAL_RE.search(s):
            continue
        if _HIGH_SIGNAL_RE.search(s) or any(
            tok in low for tok in ("max_diff", "max_abs_diff", "threshold", "case_", "accuracy", "failed")
        ):
            interesting.append(s)
    if not interesting:
        return ""
    return dedupe_runtime_error_lines("\n".join(interesting), max_chars=max_chars)


def extract_markdown_performance_summary(md_text: str, *, max_chars: int = 700) -> str:
    """Extract compact speedup/latency overview from cann_performance_eval_*.md."""
    if not md_text.strip():
        return ""
    selected: list[str] = []
    for line in md_text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if any(
            tok in low
            for tok in (
                "speedup",
                "mean",
                "avg",
                "median",
                "official",
                "candidate",
                "elapsed",
                "latency",
                "加速比",
                "耗时",
                "error",
                "fail",
            )
        ):
            selected.append(s[:220])
    return "\n".join(dict.fromkeys(selected))[:max_chars]


def build_enriched_diagnostic_excerpt(
    node: Mapping[str, Any],
    raw: Mapping[str, Any],
    result: Mapping[str, Any] | None = None,
    *,
    report_files: Mapping[str, list[Path]] | None = None,
    max_chars: int = 4000,
) -> str:
    """Build a bounded, deduplicated diagnostic summary across evaluator reports and logs."""
    sections: list[str] = []

    eval_msg = str(node.get("evaluation_message") or "").strip()
    if eval_msg and eval_msg != _PLACEHOLDER_ERROR:
        sections.append(eval_msg[:600])

    base_diag = diagnostic_excerpt(raw, cap=2200).strip()
    if base_diag and base_diag != _PLACEHOLDER_ERROR:
        deduped_base = dedupe_runtime_error_lines(base_diag, max_chars=2200) or base_diag
        if deduped_base and deduped_base not in "\n".join(sections):
            sections.append(deduped_base)

    if report_files:
        for path in [*(report_files.get("final_json") or ()), *(report_files.get("correctness_json") or ())]:
            try:
                payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                ev = extract_correctness_evidence(payload, failed_only=True, max_cases=10)
            except (OSError, ValueError, TypeError):
                continue
            if ev.get("failed_cases") or ev.get("cases"):
                rendered = render_correctness_feedback(ev, cap_chars=1800)
                cleaned = dedupe_runtime_error_lines(rendered, max_chars=1800) or rendered
                if cleaned and cleaned not in "\n".join(sections):
                    sections.append(cleaned)
                break

        for path in report_files.get("correctness_md") or ():
            try:
                md_text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            md_diag = extract_markdown_correctness_diagnostics(md_text, max_chars=1800)
            if md_diag and md_diag not in "\n".join(sections):
                sections.append(f"[correctness_md]\n{md_diag}")
            break

        for path in report_files.get("performance_md") or ():
            try:
                perf_text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            perf_summary = extract_markdown_performance_summary(perf_text, max_chars=700)
            if perf_summary:
                sections.append(f"[performance_md]\n{perf_summary}")
            break

    if not sections and isinstance(result, Mapping):
        for case in result.get("cases") or ():
            if not isinstance(case, Mapping):
                continue
            msg = str(case.get("error_msg") or case.get("reason") or case.get("accuracy_error") or "").strip()
            if msg and msg != _PLACEHOLDER_ERROR:
                sections.append(dedupe_runtime_error_lines(msg, max_chars=1200))
                break

    combined = "\n\n".join(part for part in sections if part.strip())
    if len(combined) > max_chars:
        return combined[: max_chars - 3].rstrip() + "..."
    return combined
