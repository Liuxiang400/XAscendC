"""Condition-isolated successful AscendC submission bank.

Stores correctness-verified (final_evaluation.passed) six-part operator.txt
files under condition namespaces and materializes them into the workspace as
successful_ops/ for Claude Code to read.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kernelbench_eval.submission_format import validate_submission

WORKSPACE_MOUNT = "successful_ops"
OPS_DIRNAME = "ops"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SolutionBank:
    def __init__(
        self,
        root: Path,
        condition: str,
        *,
        run_id: str = "",
        op: str = "",
        category: str = "",
        workspace_mount: str = WORKSPACE_MOUNT,
    ) -> None:
        if condition not in ("memory", "memory_evaluator"):
            raise ValueError("solution bank namespace requires a memory condition")
        self.root = Path(root).expanduser().resolve() / condition
        self.condition = condition
        self.run_id = run_id
        self.op = op
        self.category = category
        self.workspace_mount = workspace_mount or WORKSPACE_MOUNT
        self.ops_root = self.root / OPS_DIRNAME
        self.manifest = self.root / "manifest.jsonl"
        self.audit = self.root / "audit.jsonl"
        self.ops_root.mkdir(parents=True, exist_ok=True)

    def _append(self, path: Path, row: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            fcntl.flock(handle, fcntl.LOCK_UN)

    def _load(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    def solution_path(self, op: str) -> Path:
        return self.ops_root / op / "operator.txt"

    def list_solutions(self) -> list[dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for row in self._load(self.manifest):
            name = str(row.get("op") or "")
            if not name:
                continue
            latest[name] = row
        # Also discover files that may exist without a matching manifest line.
        if self.ops_root.is_dir():
            for op_dir in sorted(self.ops_root.iterdir()):
                artifact = op_dir / "operator.txt"
                if not op_dir.is_dir() or not artifact.is_file():
                    continue
                name = op_dir.name
                if name in latest:
                    continue
                latest[name] = {
                    "op": name,
                    "path": str(artifact),
                    "bytes": artifact.stat().st_size,
                }
        return [latest[name] for name in sorted(latest)]

    def commit(
        self,
        operator_txt_path: Path,
        *,
        op: str | None = None,
        category: str | None = None,
        run_id: str | None = None,
        reason: str = "eval_passed",
    ) -> dict[str, Any]:
        op_name = op or self.op
        cat = category if category is not None else self.category
        rid = run_id if run_id is not None else self.run_id
        source = Path(operator_txt_path)
        if not op_name:
            result = {"committed": False, "reason": "operator name is empty"}
            self._append(self.audit, {"time": now(), "event": "commit_rejected", "run_id": rid, **result})
            return result
        if not source.is_file():
            result = {"committed": False, "reason": "submission/operator.txt is missing", "op": op_name}
            self._append(self.audit, {"time": now(), "event": "commit_rejected", "run_id": rid, **result})
            return result
        validation = validate_submission(source)
        if not validation.get("valid"):
            result = {
                "committed": False,
                "reason": validation.get("message", "invalid submission"),
                "op": op_name,
                "stage": validation.get("stage"),
            }
            self._append(self.audit, {"time": now(), "event": "commit_rejected", "run_id": rid, **result})
            return result

        text = source.read_text(encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        target = self.solution_path(op_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        row = {
            "schema_version": 1,
            "op": op_name,
            "category": cat,
            "condition": self.condition,
            "source_run_id": rid,
            "sha256": digest,
            "bytes": len(text.encode("utf-8")),
            "path": str(target),
            "verified_compile_success": True,
            "verified_eval_passed": True,
            "committed_at": now(),
            "reason": reason,
        }
        self._append(self.manifest, row)
        self._append(
            self.audit,
            {
                "time": now(),
                "event": "commit",
                "run_id": rid,
                "op": op_name,
                "sha256": digest,
                "path": str(target),
                "reason": reason,
            },
        )
        return {"committed": True, "op": op_name, "path": str(target), "sha256": digest, "bytes": row["bytes"]}

    def discard(self, *, reason: str, op: str | None = None, run_id: str | None = None) -> dict[str, Any]:
        op_name = op or self.op
        rid = run_id if run_id is not None else self.run_id
        result = {"committed": False, "discarded": True, "op": op_name, "reason": reason}
        self._append(self.audit, {"time": now(), "event": "discard", "run_id": rid, **result})
        return result

    def materialize(self, workspace: Path) -> dict[str, Any]:
        workspace = Path(workspace)
        mount = workspace / self.workspace_mount
        if mount.exists():
            shutil.rmtree(mount)
        mount.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for row in self.list_solutions():
            op_name = str(row.get("op") or "")
            source = self.solution_path(op_name)
            if not op_name or not source.is_file():
                continue
            dest_dir = mount / op_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest_dir / "operator.txt")
            copied.append(op_name)

        index_lines = [
            "# Successful operator reference bank",
            "",
            "These files are correctness-verified (eval passed) six-part AscendC",
            f"submissions from earlier sessions in the `{self.condition}` condition.",
            "",
            "- Read `successful_ops/<op>/operator.txt` for full source.",
            "- If the current operator name appears below, you may adapt or reuse that",
            "  six-part artifact for `submission/operator.txt`.",
            "- Other operators are structural/engineering references; still emit your",
            "  own `submission/operator.txt` for the current task.",
            "- This directory is read-only under experiment policy; do not edit it.",
            "",
            f"Available operators ({len(copied)}):",
        ]
        if copied:
            index_lines.extend(f"- `{name}`" for name in copied)
        else:
            index_lines.append("- (empty — no committed solutions yet)")
        index_lines.append("")
        (mount / "INDEX.md").write_text("\n".join(index_lines), encoding="utf-8")
        self._append(
            self.audit,
            {
                "time": now(),
                "event": "materialize",
                "run_id": self.run_id,
                "op": self.op,
                "workspace": str(workspace),
                "mounted_ops": copied,
                "count": len(copied),
            },
        )
        return {
            "mount": str(mount),
            "mounted_ops": copied,
            "count": len(copied),
            "index": str(mount / "INDEX.md"),
        }
