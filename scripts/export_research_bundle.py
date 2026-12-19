#!/usr/bin/env python3
"""Export an explicit, hash-locked evidence selection without session homes.

Dry-run by default. This is a local review bundle, not a publication action or a
proof of anonymization. See docs/research-bundle.md for the selection contract.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cannbench_adapter.source_archive import archive_files, tree_digest

MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_BUNDLE_BYTES = 128 * 1024 * 1024
MAX_SOURCE_BYTES = 4 * 1024 * 1024
KINDS = {"source", "source_archive", "report", "trace"}
BLOCKED_PARTS = {".git", ".ssh", ".aws", ".codex", "codex_home", "mcp_configs", "secrets", "credentials"}
BLOCKED_NAMES = {"auth.json", "mcp.json", "settings.json", "config.toml", "credentials.json", "id_rsa", "id_ed25519",
                 ".netrc", ".npmrc", ".pypirc", ".git-credentials", "environment.json", "env.json"}
SECRET_PATTERNS = {
    "private key": r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----",
    "bearer credential": r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{12,}",
    "unquoted credential assignment": r"(?i)\b(?:[a-z][a-z0-9]*_)*(?:api_key|access_token|refresh_token|client_secret|password)\s*=\s*[A-Za-z0-9_~+/-]{12,}",
    "provider credential": r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b",
    "credential assignment": r'''(?ix)["']?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|authorization)["']?\s*[:=]\s*["'][^"'\r\n]+["']''',
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked_name(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not name or any(ord(c) < 32 for c in name) or path.is_absolute() or ".." in path.parts or "\\" in name
            or name != path.as_posix() or any(part.lower() in BLOCKED_PARTS for part in path.parts)
            or any(part.lower().startswith('.env') for part in path.parts)
            or path.name.lower() in BLOCKED_NAMES):
        raise ValueError("unsafe or credential-related input path")
    return path


def read_file(root: Path, name: str) -> bytes:
    rel = checked_name(name)
    path = root
    for part in rel.parts:
        path /= part
        if path.is_symlink():
            raise ValueError("symlink input is not supported")
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("input must be a regular file within the size limit")
    with path.open('rb') as handle:
        data = handle.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("input exceeds size limit")
    return data


def inspect_payload(data: bytes, kind: str) -> dict:
    # Do not echo matching text: it may itself be a credential.
    text_for_scan = data.decode('utf-8', errors='replace').replace(r'\"', '"')
    for label, pattern in SECRET_PATTERNS.items():
        if re.search(pattern, text_for_scan):
            raise ValueError(f"potential {label}; review a separate copy, never the original")
    if kind == 'source_archive':
        if len(data) > MAX_SOURCE_BYTES:
            raise ValueError("source archive exceeds 4 MiB")
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as archive:
            if sum(member.size for member in archive) > MAX_SOURCE_BYTES:
                raise ValueError("source member bytes exceed 4 MiB")
        members = archive_files(data, digest(data))
        if not members:
            raise ValueError("empty source archive")
        result = []
        for name, payload in sorted(members.items()):
            checked_name(name)
            inspect_payload(payload, 'source')
            result.append({'path': name, 'sha256': digest(payload), 'bytes': len(payload)})
        return {'archive_members': result, 'source_tree_sha256': tree_digest(members)}
    text = data.decode('utf-8')
    if '\0' in text:
        raise ValueError("binary evidence is not supported")
    if kind == 'report':
        json.loads(text)
    return {}


def export_bundle(root: Path, selection: dict, output: Path, *, include_traces=False, apply=False) -> dict:
    root = Path(root).absolute()
    if any(p.is_symlink() for p in [root, *root.parents]) or not root.is_dir():
        raise ValueError("evidence root must be an existing directory without symlink ancestors")
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists")
    if '..' in output.parts or output.resolve().is_relative_to(root.resolve()) or any(p.is_symlink() for p in output.parents):
        raise ValueError("output must be outside the evidence root, without symlink ancestors")
    if not isinstance(selection, dict) or selection.get('schema_version') != 1 or not re.fullmatch(r'[A-Za-z0-9_.-]+', selection.get('run_id', '')):
        raise ValueError("selection needs schema_version=1 and a simple run_id")
    entries = selection.get('files')
    if not isinstance(entries, list) or not entries:
        raise ValueError("selection needs a nonempty files list")
    manifest = {'schema_version': 1, 'run_id': selection['run_id'],
                'scope': 'explicit selection; not a complete-run assertion',
                'transformation': 'byte-identical copy; no automatic redaction',
                'publication_review_required': True, 'files': [], 'omitted': []}
    contents = []
    seen = set()
    total = 0
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError('each selection entry must be an object')
        name = item.get('path', '')
        checked_name(name)
        kind = item.get('kind')
        if kind not in KINDS or name in seen:
            raise ValueError("unknown evidence kind or duplicate input path")
        suffix = PurePosixPath(name).suffix.lower()
        if kind == 'report' and (suffix != '.json' or PurePosixPath(name).name in {'config.json', 'run.json'}):
            raise ValueError('report must be a reviewed JSON result, not a run/config snapshot')
        if kind == 'trace' and suffix != '.jsonl':
            raise ValueError('trace must be a selected JSONL event stream')
        if kind != 'trace' and ('traces' in PurePosixPath(name).parts or suffix == '.jsonl'):
            raise ValueError('trace inputs cannot be labelled as source/report')
        if kind == 'source' and suffix not in {'.c', '.cc', '.cpp', '.cxx', '.h', '.hpp', '.py', '.cmake', '.sh', '.txt'}:
            raise ValueError('loose source file type not supported; use its verified source archive')
        seen.add(name)
        record = {key: item.get(key) for key in ('path', 'kind', 'candidate_id', 'session_id')}
        for key in ('candidate_id', 'session_id'):
            if record[key] is not None and not re.fullmatch(r'[A-Za-z0-9_.-]+', record[key]):
                raise ValueError("candidate/session IDs must be simple identifiers")
        if kind in {'source', 'source_archive'} and not record['candidate_id']:
            raise ValueError("source evidence requires candidate_id")
        if kind == 'trace' and not record['session_id']:
            raise ValueError("trace evidence requires session_id")
        expected = item.get('sha256', '')
        if not re.fullmatch(r'[a-f0-9]{64}', expected):
            raise ValueError("every selected file needs its SHA-256")
        if kind == 'trace' and not include_traces:
            manifest['omitted'].append({**record, 'sha256': expected, 'reason': 'trace opt-in required; bytes not read'})
            continue
        data = read_file(root, name)
        if digest(data) != expected:
            raise ValueError("input SHA-256 mismatch")
        total += len(data)
        if total > MAX_BUNDLE_BYTES:
            raise ValueError("bundle exceeds 128 MiB")
        archive_info = inspect_payload(data, kind)
        record.update(bytes=len(data), original_sha256=expected, exported_sha256=expected,
                      exported_path='evidence/' + name)
        record.update(archive_info)
        manifest['files'].append(record)
        contents.append((record['exported_path'], data))
    if not contents:
        raise ValueError("selection exports no evidence; traces require explicit opt-in")
    # Validate the whole selection before creating output. Failures leave no partial bundle.
    if apply:
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.research-bundle-', dir=output.parent))
        try:
            for name, data in contents:
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            (staging / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
            if output.exists() or output.is_symlink():
                raise ValueError("output appeared during export")
            os.rename(staging, output)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path, help='local stopped/snapshotted evidence directory')
    parser.add_argument('--selection', required=True, type=Path, help='reviewed JSON file list with SHA-256 identities')
    parser.add_argument('--output', required=True, type=Path, help='new local directory outside root')
    parser.add_argument('--include-traces', action='store_true', help='include explicitly selected traces after scanning')
    parser.add_argument('--apply', action='store_true', help='write bundle; otherwise validate only')
    args = parser.parse_args()
    try:
        manifest = export_bundle(args.root, json.loads(args.selection.read_text()), args.output,
                                 include_traces=args.include_traces, apply=args.apply)
    except (OSError, ValueError, TypeError, tarfile.TarError) as exc:
        print(f'Export refused: {exc}', file=sys.stderr)
        return 2
    print(json.dumps({'mode': 'exported' if args.apply else 'dry-run',
                      'files': len(manifest['files']), 'omitted': len(manifest['omitted']),
                      'bytes': sum(f['bytes'] for f in manifest['files']),
                      'publication_review_required': True}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
