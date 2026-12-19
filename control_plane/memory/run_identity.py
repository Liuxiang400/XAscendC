"""Persistent memory identity, independent of a run directory's basename."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import uuid


def _valid(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}", value):
        raise ValueError("invalid memory run identity")
    return value


def memory_run_id(run: Path, *, create: bool = False) -> str:
    """Read donor identities without mutation; initialize writers exactly once.

    Existing published runs retain their recorded identity for retry/resume.
    New runs receive a UUID even when their directory names are identical.
    Keep this file with sources when archiving or moving a run; a fresh repeat
    must use a fresh run directory, not a copy of controller state.
    """
    run = Path(run)
    path = run / "memory_identity.json"
    if path.exists():
        payload = json.loads(path.read_text())
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported memory run identity schema")
        return _valid(payload.get("run_id"))
    if not create:
        return _valid(run.name)

    journal = run / "experience_publication.json"
    if not journal.exists():
        journal = run / "reme_publication.json"
    published = json.loads(journal.read_text()).get("published", {}) if journal.exists() else {}
    # Legacy session/tool bodies omit run_id (their note metadata carried it).
    # Keep the identity from formal records, or the legacy basename when the
    # journal contains only such observations; never give old notes a new UUID.
    legacy_ids = {_valid(record["run_id"]) for record in published.values()
                  if "run_id" in record}
    if len(legacy_ids) > 1:
        raise ValueError("publication journal contains conflicting run identities")
    identity = (next(iter(legacy_ids)) if legacy_ids else
                _valid(run.name) if published else "run-" + uuid.uuid4().hex)
    run.mkdir(parents=True, exist_ok=True)
    temporary = run / (".memory-identity-" + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x") as stream:
            json.dump({"schema_version": 1, "run_id": identity}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)  # publish a complete file without replacing another initializer
        except FileExistsError:
            pass
        descriptor = os.open(run, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return memory_run_id(run)
