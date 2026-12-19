#!/usr/bin/env python3
"""Freeze headers from an explicitly selected installed CANN SDK.

The output is a new snapshot directory, never the shared vendor tree. A
CannBench profile must explicitly select its manifest before it is projected
into agent workspaces. Capturing a snapshot does not prove runtime matching;
freeze/launch validation must compare it with the actual compilation SDK.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def inside_sdk(path: Path, sdk_root: Path) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(sdk_root):
        raise ValueError(f"SDK path escapes the declared SDK root: {path}")
    return resolved


def collect_headers(source: Path, sdk_root: Path):
    files, symlinks = {}, {}

    def visit(path: Path, relative: Path, parents: set[Path]) -> None:
        resolved = inside_sdk(path, sdk_root)
        if path.is_symlink():
            symlinks[relative.as_posix()] = {
                "target": path.readlink().as_posix(), "resolved_path": str(resolved)
            }
        if resolved.is_dir():
            if resolved in parents:
                raise ValueError(f"SDK directory link cycle: {path}")
            for child in sorted(path.iterdir()):
                visit(child, relative / child.name, parents | {resolved})
        elif resolved.is_file():
            content = resolved.read_bytes()
            if path.suffix in {".o", ".a", ".so", ".bin", ".whl", ".pyc"} or b"\0" in content:
                raise ValueError(f"non-text artifact in the declared header directory: {path}")
            files[relative.as_posix()] = content
        else:
            raise ValueError(f"unsupported SDK filesystem entry: {path}")

    visit(source, Path(), set())
    if not files:
        raise ValueError("the declared header directory is empty")
    return files, symlinks


def extract(args) -> dict:
    source = args.source.expanduser().absolute()
    sdk_root = args.sdk_root.expanduser().resolve(strict=True)
    source_root = inside_sdk(source, sdk_root)
    if not source_root.is_dir():
        raise ValueError("--source must be an installed SDK header directory")
    output = args.output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"snapshot output already exists: {output}")
    if output.resolve().is_relative_to(sdk_root):
        raise ValueError("snapshot output must be outside the source SDK")
    compiler = args.compiler.expanduser().absolute()
    resolved_compiler = inside_sdk(compiler, sdk_root)
    if not resolved_compiler.is_file():
        raise ValueError("--compiler must identify a file inside the SDK root")
    host = socket.gethostname()
    if args.source_host and args.source_host != host:
        raise ValueError(f"--source-host does not match the capture host: {host}")
    version = subprocess.run(
        [str(compiler), "--version"], capture_output=True, text=True, check=True, timeout=15
    )
    files, symlinks = collect_headers(source, sdk_root)
    version_files = {}
    for path in args.version_file:
        resolved = inside_sdk(path.expanduser(), sdk_root)
        version_files[str(resolved)] = digest(resolved.read_bytes())
    manifest = {
        "schema_version": 1,
        "kind": "ascendc_api_reference",
        "headers_root": "headers",
        "files_sha256": {name: digest(content) for name, content in sorted(files.items())},
        "source": {
            "host": host, "kind": "installed_sdk", "sdk_version": args.sdk_version,
            "source_root": str(source_root), "sdk_root": str(sdk_root),
            "compiler": {
                "path": str(compiler), "resolved_path": str(resolved_compiler),
                "sha256": digest(resolved_compiler.read_bytes()),
                "version": (version.stdout + version.stderr).strip(),
            },
            "version_files_sha256": version_files,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cann-api-snapshot-", dir=output.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        staged.mkdir()
        for name, content in files.items():
            target = staged / "headers" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (staged / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        (staged / "source_symlinks.json").write_text(json.dumps(symlinks, sort_keys=True, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(f"snapshot output appeared during capture: {output}")
        shutil.move(str(staged), str(output))
    return {"output": str(output), "files": len(files), "bytes": sum(map(len, files.values())),
            "manifest_sha256": digest((output / "manifest.json").read_bytes()),
            "source_symlinks": len(symlinks)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdk-root", "output", "compiler"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sdk-version", required=True)
    parser.add_argument("--source-host")
    parser.add_argument("--version-file", type=Path, action="append", default=[])
    args = parser.parse_args()

    if not args.sdk_version.strip():
        parser.error("--sdk-version must not be empty")
    print(json.dumps(extract(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
