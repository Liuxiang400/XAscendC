"""Durable archive of correctness-PASS operator.txt submissions.

Survives workspace wipes and is separate from the codebank seed namespace, so
reseeding / clearing solution_data does not erase the only copy of a PASS op.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kernelbench_eval.submission_format import validate_submission


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def archive_pass_submission(
    *,
    root: Path,
    condition: str,
    op: str,
    artifact_dir: str,
    run_id: str,
    submission: Path,
    category: str = "",
) -> dict[str, Any]:
    """Copy a correctness-PASS submission to pass_data/ and next to the result JSON."""
    submission = Path(submission)
    if not submission.is_file():
        return {"archived": False, "reason": "submission/operator.txt is missing", "op": op}
    validation = validate_submission(submission)
    if not validation.get("valid"):
        return {
            "archived": False,
            "reason": validation.get("message", "invalid submission"),
            "op": op,
            "stage": validation.get("stage"),
        }

    text = submission.read_bytes()
    digest = hashlib.sha256(text).hexdigest()

    # Canonical latest PASS per condition/op (independent of solution_data).
    canon_dir = Path(root) / "pass_data" / condition / "ops" / op
    canon_dir.mkdir(parents=True, exist_ok=True)
    canon_path = canon_dir / "operator.txt"
    canon_path.write_bytes(text)
    meta = {
        "schema_version": 1,
        "op": op,
        "category": category,
        "condition": condition,
        "source_run_id": run_id,
        "artifact_dir": artifact_dir,
        "sha256": digest,
        "bytes": len(text),
        "path": str(canon_path),
        "verified_eval_passed": True,
        "archived_at": now(),
    }
    (canon_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = Path(root) / "pass_data" / condition / "audit.jsonl"
    audit.parent.mkdir(parents=True, exist_ok=True)
    with audit.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": now(), "event": "archive", **meta}, ensure_ascii=False) + "\n")

    # Per-round snapshot beside the result JSON (easy to find after a round finishes).
    result_dir = Path(root) / "artifacts" / "results" / artifact_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    snapshot = result_dir / f"{op}.operator.txt"
    shutil.copy2(submission, snapshot)
    (result_dir / f"{op}.pass_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "archived": True,
        "op": op,
        "sha256": digest,
        "bytes": len(text),
        "canonical": str(canon_path),
        "snapshot": str(snapshot),
    }
