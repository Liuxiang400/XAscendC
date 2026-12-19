"""Deterministic source archives; the archive and tree hashes are distinct."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path, PurePosixPath
import tarfile

EXCLUDED_NAMES = {".git", ".codex", ".agents", "__pycache__", "build", "dist", ".pytest_cache", ".venv", "venv", "site-packages", ".eggs"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".so", ".o", ".a", ".whl", ".zip", ".gz", ".tar", ".bin", ".exe", ".dll"}


def is_source_path(name: str) -> bool:
    path = PurePosixPath(name)
    return (not path.is_absolute() and ".." not in path.parts
            and not any(p in EXCLUDED_NAMES or p.endswith(".egg-info") for p in path.parts)
            and path.suffix not in EXCLUDED_SUFFIXES
            and not re.fullmatch(r"core(?:\.\d+)?", path.name))


def source_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if not is_source_path(relative):
            continue
        if path.is_symlink():
            raise ValueError(f"submission symlinks are not allowed: {relative}")
        if path.is_file():
            files.append(path)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def pack_source(root: Path) -> bytes | None:
    files = source_files(root)
    if not files:
        return None
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in files:
            info = tar.gettarinfo(str(path), arcname=path.relative_to(root).as_posix())
            info.mtime = info.uid = info.gid = 0
            info.uname = info.gname = ""
            with path.open("rb") as handle:
                tar.addfile(info, handle)
    return buffer.getvalue()


def archive_files(data: bytes, digest: str) -> dict[str, bytes]:
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("source archive digest mismatch")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar:
            if not member.isfile() or not is_source_path(member.name):
                raise ValueError(f"unsafe/non-source archive member: {member.name}")
            if member.name in files:
                raise ValueError("duplicate archive member")
            files[member.name] = tar.extractfile(member).read()
    return files


def unpack_source(data: bytes, digest: str, destination: Path) -> dict[str, bytes]:
    """Verify and materialise one source archive under ``destination``.

    Returns the file mapping so callers can reuse the verified contents for
    alignment checks without reading the tree back.
    """
    files = archive_files(data, digest)
    destination = Path(destination)
    for name, payload in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return files


def tree_digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        relative = name.encode()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()
