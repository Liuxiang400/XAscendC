"""Validate positive official verdicts without inventing candidate failures."""
from __future__ import annotations

from pathlib import Path
import re

_C_EXTENSION_SO_RE = re.compile(r"(?:^|[/\\])_C(?:\.[^/\s:]+)?\.so\b")
_CANDIDATE_ELF_ERROR_RE = re.compile(
    r"(?:undefined symbol|symbol lookup error|invalid ELF header|file too short|wrong ELF class|Exec format error)\s*[: ]",
    re.IGNORECASE,
)
_CANDIDATE_MISSING_MODULE_RE = re.compile(
    r"(?:No module named ['\"]cann_bench(?:\.[^'\"]+)?['\"]"
    r"|cannot import name .+? from ['\"]cann_bench(?:\.[^'\"]+)?['\"])",
    re.IGNORECASE,
)
_CANDIDATE_IMPORT_OR_LOAD_RE = re.compile(
    r"(?:无法导入\s*cann_bench\s*模块"
    r"|未扫描到任何\s*cann_bench\s*接口"
    r"|Cannot import cann_bench\._C"
    r"|(?:ImportError|OSError)\s*:.*?(?:cann_bench|_C(?:\.[^/\s:]+)?\.so)"
    r"|(?:SyntaxError|IndentationError|NameError)\s*:.*?cann_bench"
    r"|torch\.ops\.cann_bench\b.*?(?:AttributeError|RuntimeError|NotImplementedError|ImportError|not found|does not exist|doesn't exist|no attribute|not registered|无算子)"
    r"|(?:AttributeError|RuntimeError|NotImplementedError|ImportError)\s*:.*?torch\.ops\.cann_bench\b)",
    re.IGNORECASE,
)
_INFRA_IMPORT_BLOCKER_RE = re.compile(
    r"(?:"
    r"cannot open shared object file"
    r"|permission denied"
    r"|operation not permitted"
    r"|no space left on device"
    r"|cannot allocate memory"
    r"|read-only file system"
    r"|no module named ['\"](?!cann_bench(?:\.|['\"]))"
    r"|err\d{5}"
    r"|isolated_runtime|docker:|oci runtime"
    r")",
    re.IGNORECASE,
)
_IMPORT_DIAGNOSTIC_LINE_RE = re.compile(
    r"(?:undefined symbol|symbol lookup error|invalid ELF header|file too short|wrong ELF class|Exec format error"
    r"|ImportError|ModuleNotFoundError|SyntaxError|IndentationError|NameError|AttributeError|RuntimeError|OSError"
    r"|\[WARN\]\s*cann_bench|Cannot import cann_bench\._C|无法导入\s*cann_bench\s*模块|未扫描到任何\s*cann_bench\s*接口"
    r"|torch\.ops\.cann_bench|cann_bench[/\\])",
    re.IGNORECASE,
)


def candidate_import_compile_error(report_dir: Path) -> str | None:
    """Return bounded diagnostics when the candidate wheel/module fails to import.

    ``staged_eval.py`` Stage 1 builds the wheel without importing ``cann_bench``,
    so ELF symbol errors, missing module/extension exports, or candidate-side
    import/registration failures crash ``scan_interfaces()`` in Stage 2 before any
    JSON report is written.  Environment and infrastructure load failures
    (``Permission denied``, missing system ``.so``, missing ``torch``, container
    or device init errors) return ``None`` so they stay ``official_report_incomplete``.
    """
    lines: list[str] = []
    for name in ("stderr.log", "stdout.log"):
        try:
            text = (report_dir / name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if text.strip():
            lines.extend(line.strip() for line in text[-200_000:].splitlines() if line.strip())
    if not lines:
        return None

    has_candidate_elf_error = any(
        _CANDIDATE_ELF_ERROR_RE.search(line)
        and ("cann_bench" in line or _C_EXTENSION_SO_RE.search(line))
        for line in lines
    )
    has_missing_module = any(_CANDIDATE_MISSING_MODULE_RE.search(line) for line in lines)
    if not has_candidate_elf_error and not has_missing_module:
        has_non_candidate_elf_error = any(
            _CANDIDATE_ELF_ERROR_RE.search(line)
            and not ("cann_bench" in line or _C_EXTENSION_SO_RE.search(line))
            for line in lines
        )
        if has_non_candidate_elf_error or any(_INFRA_IMPORT_BLOCKER_RE.search(line) for line in lines):
            return None
        if not any(_CANDIDATE_IMPORT_OR_LOAD_RE.search(line) for line in lines):
            return None

    selected = [line for line in lines if _IMPORT_DIAGNOSTIC_LINE_RE.search(line)]
    excerpt = "\n".join(dict.fromkeys(selected or lines[-8:]))
    return excerpt[:2000].strip() or None


def case_number(value):
    match = re.fullmatch(r"(?:[a-zA-Z0-9_/]+_)?([0-9]+)", str(value))
    return int(match[1]) if match else None


def positive_correctness_problems(payload, task):
    """A summary claiming all-pass needs exact, executed per-case coverage."""
    operators = payload.get("operators") or []
    matching = [op for op in operators if str(op.get("operator", "")).lower()
                in {task.name.lower(), task.slug.lower(), task.function_name.lower()}]
    if len(matching) != 1:
        return ["missing or ambiguous operator correctness report"]
    cases = matching[0].get("cases") or []
    ids = [case_number(case.get("case_id")) for case in cases]
    problems = []
    if len(cases) != task.case_count or set(ids) != set(range(1, task.case_count + 1)):
        problems.append(f"expected unique public cases 1..{task.case_count}; got {ids}")
    for case in cases:
        accuracy = case.get("accuracy") or {}
        if case.get("status") != "success" or accuracy.get("passed") is not True:
            problems.append(f"case {case.get('case_id')}: correctness not executed/passed")
        if task.slug.lower() != "cummin":
            continue
        outputs = accuracy.get("output_results") or []
        values = [out for out in outputs if out.get("name") == "values"]
        indices = [out for out in outputs if out.get("name") == "indices"]
        if len(values) != 1 or len(indices) != 1:
            problems.append(f"case {case.get('case_id')}: missing/duplicate Cummin outputs")
            continue
        value_checks = values[0].get("checks") or {}
        if (values[0].get("passed") is not True or values[0].get("compare") is False
                or (value_checks.get("elementwise") or {}).get("status", "passed") != "passed"):
            problems.append(f"case {case.get('case_id')}: values comparison not passed")
        checks = indices[0].get("checks") or {}
        if indices[0].get("passed") is not True or any(
            (checks.get(name) or {}).get("status") != "passed"
            for name in ("structure", "range", "gather", "prefix", "reference")
        ):
            problems.append(f"case {case.get('case_id')}: incomplete Cummin index checks")
    return problems
