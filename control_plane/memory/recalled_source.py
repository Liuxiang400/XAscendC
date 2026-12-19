"""Digest-verified source for a recalled, declared experiment run.

This reader never uses the stored teaching excerpt as a fallback. It accepts
only a run identity and source digest from the recalled record, and reads the
corresponding controller archive under the trusted artifact roots.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re
from typing import Any, Mapping

from control_plane.memory.source_excerpt import (
    MAX_SOURCE_ARCHIVE_BYTES,
    complete_source,
)
from control_plane.memory.run_identity import memory_run_id


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}")
_SOURCE_REF = re.compile(r"[0-9a-fA-F]{64}")


class RecalledSource:
    def __init__(self, artifact_root: Path, current_run: Path, source_run_dirs=None):
        # Publication can construct the reader before the run directories
        # exist. Resolve and validate roots only when an archive is requested.
        self.artifact_root = Path(artifact_root)
        self.current_run = Path(current_run)
        self.source_run_dirs = source_run_dirs

    @staticmethod
    def _root(path: Path) -> Path:
        path = Path(path)
        if path.is_symlink():
            raise ValueError("source root must not be a symlink")
        root = path.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("source root must be a directory")
        return root

    @staticmethod
    def _safe_file(root: Path, target: Path) -> Path:
        try:
            parts = target.relative_to(root).parts
        except ValueError as exc:
            raise ValueError("source archive escapes trusted root") from exc
        cursor = root
        for part in parts:
            cursor /= part
            if cursor.is_symlink():
                raise ValueError("source archive path contains a symlink")
        resolved = target.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError("source archive escapes trusted root or is not a file")
        return resolved

    def __call__(self, record: Mapping[str, Any], *, paths=None, page=None) -> dict[str, Any]:
        run_id = record.get("run_id")
        digest = record.get("source_ref")
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ValueError("invalid recalled run identity")
        if not isinstance(digest, str) or not _SOURCE_REF.fullmatch(digest):
            raise ValueError("invalid recalled source digest")
        digest = digest.lower()

        current_run = self._root(self.current_run)
        candidates = []
        if run_id == memory_run_id(current_run) and (current_run / "sources" / digest).exists():
            candidates.append((current_run, current_run / "sources" / digest))
        if self.source_run_dirs is not None:
            # Trusted controller configuration, never paths supplied by notes.
            # Explicit [] limits retrieval to the current run.
            for raw in self.source_run_dirs:
                root = self._root(Path(raw))
                target = root / "sources" / digest
                if memory_run_id(root) == run_id and (target.exists() or target.is_symlink()):
                    candidates.append((root, target))
        elif not candidates:
            artifact_root = self._root(self.artifact_root)
            for root in artifact_root.glob("mcts/*/*/*"):
                target = root / "sources" / digest
                if root.is_dir() and (target.exists() or target.is_symlink()) and memory_run_id(root) == run_id:
                    candidates.append((artifact_root, target))
        if not candidates:
            raise FileNotFoundError("recalled source archive is unavailable in authorized runs")
        safe = {self._safe_file(root, path) for root, path in candidates}
        if len(safe) != 1:
            raise ValueError("recalled run source archive is ambiguous")
        archive = safe.pop()

        # A repaired teaching projection preserves the evaluated archive and
        # records exactly which runtime artifacts were excluded. Never rewrite
        # the original source identity or accept a projection from note prose.
        projection = None
        projection_path = archive.parent.parent / "source_projections" / f"{digest}.json"
        if projection_path.exists():
            projection_path = self._safe_file(archive.parent.parent, projection_path)
            if projection_path.stat().st_size > 32768:
                raise ValueError("source projection manifest is too large")
            projection = json.loads(projection_path.read_text())
            projected_digest = projection.get("source_archive_sha256")
            if (projection.get("original_archive_sha256") != digest
                    or not isinstance(projected_digest, str)
                    or not _SOURCE_REF.fullmatch(projected_digest)
                    or not projection.get("excluded_files")):
                raise ValueError("invalid source projection identity")
            if archive.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("original projected archive exceeds verification limit")
            actual = hashlib.sha256()
            with archive.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    actual.update(chunk)
            if actual.hexdigest() != digest:
                raise ValueError("original projected archive digest mismatch")
            archive = self._safe_file(archive.parent, archive.parent / projected_digest)
            source_digest = projected_digest
        else:
            source_digest = digest

        # Bound the read as well as checking stat, including a file that grows
        # between stat and read. archive_files then verifies the actual bytes.
        if archive.stat().st_size > MAX_SOURCE_ARCHIVE_BYTES:
            raise ValueError("recalled source archive exceeds 4 MiB")
        with archive.open("rb") as handle:
            data = handle.read(MAX_SOURCE_ARCHIVE_BYTES + 1)
        if len(data) > MAX_SOURCE_ARCHIVE_BYTES:
            raise ValueError("recalled source archive exceeds 4 MiB")
        result = complete_source(data, source_digest, paths=paths, page=page)
        if projection is not None:
            result["evaluated_archive_sha256"] = digest
            result["source_projection"] = projection
        return result
