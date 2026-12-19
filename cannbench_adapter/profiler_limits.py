"""Budgets, identifier validation and small JSON/checksum helpers.

Shared base for the profiler modules: parser budgets, run-identifier rules and
the JSON/checksum helpers used by the parse, runtime and orchestration layers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = 1


MAX_CASES = 3


MAX_KERNELS = 16


MAX_METRICS_PER_KERNEL = 24


MAX_PROFILE_FILE_BYTES = 64 * 1024 * 1024


MAX_PROFILE_PARSE_BYTES = 256 * 1024 * 1024


MAX_CSV_ROWS = 200_000


MAX_TRACE_EVENTS = 200_000


RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")


SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _new_run_id() -> str:
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def _validate_run_id(run_id: str) -> None:
    if run_id != "latest" and not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("run_id must be 'latest' or a generated run identifier")


def _validate_label(value: str, field: str) -> None:
    if not value or not SAFE_LABEL_RE.fullmatch(value):
        raise ValueError(f"{field} contains unsupported characters")


def _case_number(case_id: Any) -> int | None:
    if isinstance(case_id, bool):
        return None
    if isinstance(case_id, int):
        return case_id if case_id > 0 else None
    text = str(case_id or "")
    match = re.search(r"(?:^|_)([1-9][0-9]*)$", text)
    return int(match.group(1)) if match else None


def normalize_case_ids(case_ids: Sequence[int | str] | None) -> list[int] | None:
    if case_ids is None:
        return None
    if isinstance(case_ids, (str, bytes)):
        raise ValueError("case_ids must be an array")
    if len(case_ids) == 0:
        raise ValueError("case_ids must contain at least one entry when provided")
    if len(case_ids) > MAX_CASES:
        raise ValueError(f"case_ids accepts at most {MAX_CASES} entries")
    result: list[int] = []
    for value in case_ids:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError("case_ids entries must be positive integers")
        text = str(value)
        if not text.isdigit() or int(text) <= 0:
            raise ValueError("case_ids entries must be positive integers")
        number = int(text)
        if number in result:
            raise ValueError("case_ids entries must be unique")
        result.append(number)
    return result


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
