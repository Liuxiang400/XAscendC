"""Restore a frozen official task release without consulting a moving API."""
from __future__ import annotations

import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from .catalog import CannBenchCatalog
from .config import CannBenchProfile
from .fsutil import sha256_file
from .locking import LockError, _safe_member, verify_lock


def restore_task_snapshot(profile: CannBenchProfile, manifest_path: Path) -> Path:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise LockError("unsupported task snapshot schema")
    for key in ("slug", "version", "hardware"):
        if manifest.get(key) != getattr(profile, key):
            raise LockError(f"task snapshot {key} does not match the profile")
    archive_name = manifest["archive"]
    if not isinstance(archive_name, str) or _safe_member(archive_name).parts != (archive_name,):
        raise LockError("task snapshot archive must be a filename beside the manifest")
    archive = manifest_path.parent / archive_name
    if sha256_file(archive) != manifest["archive_sha256"]:
        raise LockError("task snapshot archive hash mismatch")

    def verify(path: Path) -> None:
        if sha256_file(path) != manifest["lock_sha256"]:
            raise LockError("task snapshot lock hash mismatch")
        lock = verify_lock(path, profile.version)
        for key in ("slug", "hardware"):
            if lock.get(key) != getattr(profile, key):
                raise LockError(f"task snapshot lock {key} does not match the profile")
        catalog = CannBenchCatalog(path, expected_count=profile.expected_operators)
        if sum(task.case_count for task in catalog.tasks) != profile.expected_cases:
            raise LockError("task snapshot case count does not match the profile")

    target = profile.lock_path.parent
    if target.exists():
        # An identical, intact release is idempotent; never merge or replace one.
        verify(profile.lock_path)
        return profile.lock_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="restore-tasks-", dir=target.parent) as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        with tarfile.open(archive, "r:gz") as bundle:
            seen: set[str] = set()
            for member in bundle:
                relative = _safe_member(member.name)
                if relative.parts[0] not in ("lock.json", "tasks") or (
                    relative.parts[0] == "lock.json" and (len(relative.parts) != 1 or not member.isfile())
                ):
                    raise LockError(f"unexpected task snapshot member: {member.name}")
                if member.name in seen or not (member.isdir() or member.isfile()):
                    raise LockError(f"duplicate or unsupported task snapshot member: {member.name}")
                seen.add(member.name)
                destination = staging.joinpath(*relative.parts)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    source = bundle.extractfile(member)
                    if source is None:
                        raise LockError(f"unreadable task snapshot member: {member.name}")
                    with source, destination.open("xb") as output:
                        shutil.copyfileobj(source, output)
        verify(staging / "lock.json")
        staging.rename(target)
    return profile.lock_path
