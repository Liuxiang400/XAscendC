"""Content-addressed source storage.

A candidate's source, once stored under its sha256, is immutable; search
nodes only reference digests.  ``put`` is idempotent and verifies that an
existing object still matches its digest, so replaying a generation after a
crash never corrupts prior evidence.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def _fsync_path(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


class ContentAddressedStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, digest: str) -> Path:
        return self.root / digest

    def contains(self, digest: str) -> bool:
        return self.path_for(digest).exists()

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        target = self.path_for(digest)
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f"CAS digest collision for {digest}")
            return digest
        temporary = target.with_name(f".{digest}.{os.getpid()}.tmp")
        temporary.write_bytes(data)
        _fsync_path(temporary)
        os.replace(temporary, target)
        directory = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return digest

    def get(self, digest: str) -> bytes:
        return self.path_for(digest).read_bytes()
