"""Durable annotations for actual feedback executions, never search/budget state."""
from __future__ import annotations

import os
import hashlib
import json
import socket
from pathlib import Path
import uuid

from .fsutil import atomic_write_json, owner_alive, read_json, utc_now
from .source_archive import archive_files, pack_source, tree_digest
from control_plane.persistence.artifacts import ContentAddressedStore


class TrialRecorder:
    def __init__(self, root: Path, session_id: str):
        self.root = root
        self.session_id = session_id
        self.sources = ContentAddressedStore(root.parent / "sources")
        self.current = None

    def begin(self, source: Path, tool: str, request: dict, runtime: dict, expected_tree: str | None = None):
        data = pack_source(source)
        if data is None:
            raise ValueError("executing trial has no source")
        digest = self.sources.put(data)
        tree = tree_digest(archive_files(data, digest))
        if expected_tree is not None and tree != expected_tree:
            raise ValueError("immutable trial source differs from validated source")
        trial_id = uuid.uuid4().hex
        self.current = {"schema_version": 1, "trial_id": trial_id,
                        "session_id": self.session_id, "source_ref": f"trial:{trial_id}",
                        "archive_sha256": digest, "source_tree_sha256": tree,
                        "tool": tool, "request": request, "runtime": runtime,
                        "started_at": utc_now(), "status": "running",
                        "owner": {"pid": os.getpid(), "host": socket.gethostname()}}
        self._write()
        return trial_id

    def _write(self):
        atomic_write_json(self.root / self.session_id / f"{self.current['trial_id']}.json", self.current, durable=True)

    def launch(self, command):
        if self.current is not None:
            self.current.update(launch_attempted=True,
                command_sha256=hashlib.sha256(json.dumps(command).encode()).hexdigest())
            self._write()

    def observe(self, value: dict):
        if self.current is not None:
            self.current["result"] = value
            self._write()

    def finish(self, result: dict):
        if self.current is None:
            return result
        observed = {**self.current.get("result", {}), **result}
        self.current.update(status=observed.get("status", "unknown"), completed_at=utc_now(), result=observed)
        self._write()
        result = {**result, "trial_id": self.current["trial_id"],
                  "archive_sha256": self.current["archive_sha256"],
                  "source_tree_sha256": self.current["source_tree_sha256"]}
        self.current = None
        return result


def session_record(workspace: Path, sources_root: Path, result=None):
    """Keep incomplete, duplicate and interrupted sessions independently of nodes."""
    path = sources_root.parent / "sessions" / f"{workspace.name}.json"
    record = read_json(path) or {}
    try:
        source = pack_source(workspace / "submission")
    except (OSError, ValueError) as exc:
        source = None
        record.update(source_capture_status="invalid", source_capture_error=f"{type(exc).__name__}: {exc}")
    if source is not None:
        digest = ContentAddressedStore(sources_root).put(source)
        record.update(archive_sha256=digest, source_tree_sha256=tree_digest(archive_files(source, digest)))
    review = read_json(workspace / "completion_review.json")
    intent_path = workspace / 'change_intent.json'
    if intent_path.is_file() and not intent_path.is_symlink():
        record['intent'] = read_json(intent_path) or {}
        record['intent_is_agent_claim'] = True
    if review is not None:
        record["delivery_review"] = review
        record["delivery_status"] = review.get("status", "unknown")
    if result is not None:
        if result.ok:
            sess_status = "completed"
        elif getattr(result, "timed_out", False):
            sess_status = "timed_out"
        elif result.infrastructure:
            sess_status = "interrupted"
        else:
            sess_status = "generation_failed"
        record.update(
            status=sess_status,
            error=result.error,
            completed_at=utc_now(),
            **({"salvaged_from_timeout": True} if getattr(result, "salvaged_from_timeout", False) else {}),
        )
    atomic_write_json(path, record, durable=True)
    return record


def recover_annotations(run_root: Path):
    """Recover orphan annotations only; no evaluator/reward/budget replay."""
    for path in (run_root / "sessions").glob("*.json"):
        record = read_json(path) or {}
        if record.get("status") == "running" and record.get("owner") and owner_alive(record["owner"]) is False:
            workspace = Path(record["workspace"])
            if workspace.is_dir():
                record = session_record(workspace, run_root / "sources")
            record.update(status="interrupted", recovered_at=utc_now())
            atomic_write_json(path, record, durable=True)
    for path in (run_root / "trials").glob("*/*.json"):
        record = read_json(path) or {}
        if record.get("status") == "running" and record.get("owner") and owner_alive(record["owner"]) is False:
            record.update(status="interrupted", recovered_at=utc_now())
            record["result"] = {**record.get("result", {}), "status": "interrupted"}
            atomic_write_json(path, record, durable=True)
