"""Verify and project an explicitly frozen SDK header snapshot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def _relative_path(value, field: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{field} must be a normalized relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value or value == ".":
        raise ValueError(f"unsafe {field}: {value!r}")
    return path


def load_api_reference(manifest_path: Path):
    """Read verified bytes before changing a workspace; no runtime is invoked."""
    path = Path(manifest_path).expanduser()
    if path.is_symlink():
        raise ValueError(f"API snapshot manifest must not be a symlink: {path}")
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest.get("schema_version") != 1 or manifest.get("kind") != "ascendc_api_reference"):
        raise ValueError("unsupported AscendC API reference manifest")
    source = manifest.get("source")
    if not isinstance(source, dict) or source.get("kind") != "installed_sdk":
        raise ValueError("API reference source.kind must be installed_sdk")
    for key in ("host", "sdk_version", "source_root"):
        if not isinstance(source.get(key), str) or not source[key].strip():
            raise ValueError(f"API reference source.{key} is required")
    if not PurePosixPath(source["source_root"]).is_absolute():
        raise ValueError("API reference source.source_root must be absolute")
    root = path.parent
    for part in _relative_path(manifest.get("headers_root"), "headers_root").parts:
        root = root / part
        if root.is_symlink():
            raise ValueError(f"API snapshot paths must not contain symlinks: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"API snapshot header directory is missing: {root}")
    expected = manifest.get("files_sha256")
    if not isinstance(expected, dict) or not expected:
        raise ValueError("API reference files_sha256 must be nonempty")
    for name, digest in expected.items():
        _relative_path(name, "header path")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid header SHA256: {name}")
    actual = {}
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"API snapshot paths must not contain symlinks: {item}")
        if item.is_file():
            actual[item.relative_to(root).as_posix()] = item
        elif not item.is_dir():
            raise ValueError(f"unsupported API snapshot entry: {item}")
    if set(actual) != set(expected):
        raise ValueError("API snapshot file set differs from its manifest")
    files = {}
    for name, item in actual.items():
        content = item.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected[name]:
            raise ValueError(f"API snapshot header hash mismatch: {name}")
        files[name] = content
    return manifest, hashlib.sha256(raw).hexdigest(), files


def project_api_reference(snapshot, task_material: Path) -> dict:
    manifest, snapshot_sha256, files = snapshot
    root = task_material / "cann_api"
    root.mkdir()
    for name, content in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    projected = {**manifest, "headers_root": "cann_api", "snapshot_manifest_sha256": snapshot_sha256}
    manifest_path = task_material / "cann_api_manifest.json"
    manifest_path.write_text(json.dumps(projected, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return {
        "path": "cann_api", "manifest_path": manifest_path.name,
        "snapshot_manifest_sha256": snapshot_sha256, "file_count": len(files),
        "source": manifest["source"],
        "verification": "snapshot_bytes_verified; runtime_matching_requires_separate_validation",
    }
