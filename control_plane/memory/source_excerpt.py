"""Complete, digest-verified historical implementation source.

Archives that exceed the inline budget are published as verified manifests. The explicit
source tool reads the archive again by its identity and can select exact files,
so historical notes do not need to be rewritten. Hard limits reject oversized
responses; selected files always retain the complete archive manifest.
"""
from __future__ import annotations

import hashlib
import io
import tarfile

from cannbench_adapter.source_archive import archive_files

MAX_SOURCE_EXCERPT_CHARS = 128000
MAX_SOURCE_ARCHIVE_BYTES = 4 * 1024 * 1024


class SourceTextTooLarge(ValueError):
    """Valid source that must be served by manifest and bounded file pages."""
    def __init__(self, manifest):
        super().__init__("complete source exceeds 128000 characters or requested hard limit; no partial source returned; "
                         "inspect paths=[] or select one file and page=0")
        self.manifest = manifest


def complete_source(archive: bytes, digest: str,
                    limit: int = MAX_SOURCE_EXCERPT_CHARS, *, paths=None, page=None) -> dict:
    """Verify the archive and render all members or exact requested files."""
    if len(archive) > MAX_SOURCE_ARCHIVE_BYTES:
        raise ValueError("complete source archive exceeds 4 MiB hard limit")
    if hashlib.sha256(archive).hexdigest() != digest:
        raise ValueError("source archive digest mismatch")
    # Controller archives are plain tar. Bound expansion before archive_files
    # materialises members; compressed/untrusted oversized members are rejected.
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            if sum(member.size for member in tar) > MAX_SOURCE_ARCHIVE_BYTES:
                raise ValueError("complete source member bytes exceed hard limit")
    except tarfile.TarError as exc:
        raise ValueError("source archive must be a controller plain tar archive") from exc
    files = archive_files(archive, digest)
    if not files:
        raise ValueError("complete source archive is empty")
    if paths is not None:
        if (not isinstance(paths, list)
                or any(not isinstance(path, str) for path in paths)
                or len(set(paths)) != len(paths)):
            raise ValueError("paths must be a list of unique exact archive paths")
        missing = set(paths) - set(files)
        if missing:
            raise ValueError("unknown source paths: " + ", ".join(sorted(missing)))
    if page is not None and (type(page) is not int or page < 0 or paths is None or len(paths) != 1):
        raise ValueError("page must be a nonnegative integer with one exact file path")
    selected = set(files) if paths is None else set(paths)
    blocks = []
    manifest = []
    total_bytes = 0
    page_info = {}
    for name, data in sorted(files.items()):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"source archive member is not UTF-8: {name}") from exc
        if "\0" in text:
            raise ValueError(f"binary source archive member: {name}")
        if name in selected:
            if page is None:
                blocks.append(f"// file: {name}\n" + text)
            else:
                start = page * MAX_SOURCE_EXCERPT_CHARS
                if start >= len(text) and (page or text):
                    raise ValueError("source page out of range")
                end = min(start + MAX_SOURCE_EXCERPT_CHARS, len(text))
                blocks.append(text[start:end])
                page_info = {"page": page, "start_char": start, "end_char": end,
                             "file_chars": len(text), "next_page": page + 1 if end < len(text) else None}
        total_bytes += len(data)
        manifest.append({"path": name, "bytes": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()})
    text = "\n\n".join(blocks)
    if len(text) > min(MAX_SOURCE_EXCERPT_CHARS, max(0, int(limit))):
        raise SourceTextTooLarge({"archive_sha256": digest, "total_bytes": total_bytes, "files": manifest})
    return {**page_info, "text": text, "complete": page is None and selected == set(files), "source_ref": digest,
            "archive_sha256": digest, "files": manifest,
            "selected_paths": sorted(selected), "total_bytes": total_bytes,
            "selected_bytes": len(text.encode()) if page is not None else sum(len(files[name]) for name in selected),
            "content_sha256": excerpt_sha256(text)}


def source_excerpt(archive: bytes, digest: str,
                   limit: int = MAX_SOURCE_EXCERPT_CHARS) -> str:
    """The existing publication field stores complete source, never an excerpt."""
    return complete_source(archive, digest, limit)["text"]


def excerpt_sha256(excerpt: str) -> str:
    return hashlib.sha256(str(excerpt or "").encode("utf-8")).hexdigest()
