from __future__ import annotations

from .fsutil import (
    sha256_file as _sha256_file,
    write_json as _write_json,
)

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from .config import CannBenchProfile


class LockError(RuntimeError):
    pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    # Evaluating golden.py can generate bytecode inside the locked task tree.
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.relative_to(root).parts
        and path.suffix != ".pyc"
    )
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(_sha256_file(path)))
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(raw)


def _url_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "AscendC-Exp-CANNBench/1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.URLError as exc:
        curl = shutil.which("curl")
        if curl is None:
            raise LockError(f"HTTPS request failed and curl is unavailable: {exc}") from exc
        process = subprocess.run(
            [
                curl,
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "60",
                "--user-agent",
                "AscendC-Exp-CANNBench/1",
                url,
            ],
            capture_output=True,
        )
        if process.returncode:
            raise LockError(
                f"HTTPS request failed via urllib ({exc}) and curl: "
                f"{process.stderr.decode(errors='replace').strip()}"
            ) from exc
        return process.stdout


def fetch_release(profile: CannBenchProfile) -> dict[str, Any]:
    payload = json.loads(_url_bytes(profile.release_api))
    matches = [item for item in payload.get("benchmarks", []) if item.get("slug") == profile.slug]
    if len(matches) != 1:
        raise LockError(f"release API did not return exactly one benchmark named {profile.slug!r}")
    release = matches[0]
    accepted = release.get("accepted_submission_versions") or []
    if profile.version not in accepted:
        raise LockError(
            f"{profile.slug}@{profile.version} is not accepted by the release API; accepted={accepted}"
        )
    if release.get("submission_version") != profile.version:
        raise LockError(
            f"release API submission_version={release.get('submission_version')!r}, expected {profile.version!r}"
        )
    if int(release.get("operator_count") or 0) != profile.expected_operators:
        raise LockError("release API operator count does not match the pinned profile")
    if int(release.get("total_case_count") or 0) != profile.expected_cases:
        raise LockError("release API case count does not match the pinned profile")
    return release


def read_tasks_version(tasks_root: Path) -> str | None:
    version_path = tasks_root / "VERSION"
    if not version_path.is_file():
        version_path = tasks_root / "metadata" / "VERSION"
    if not version_path.is_file():
        return None
    for line in version_path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#"):
            return value
    return None


def require_tasks_version(tasks_root: Path, expected: str) -> None:
    actual = read_tasks_version(tasks_root)
    if actual != expected:
        raise LockError(f"task source version is {actual or 'missing'}, required {expected}")


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=check,
        text=False,
        capture_output=True,
    )


def _find_release_ref(profile: CannBenchProfile) -> tuple[str, str] | None:
    candidates = (f"tasks-v{profile.version}", f"v{profile.version}")
    for ref in candidates:
        probe = _git(profile.repository, "show", f"{ref}:tasks/VERSION", check=False)
        if probe.returncode:
            probe = _git(profile.repository, "show", f"{ref}:tasks/metadata/VERSION", check=False)
        if probe.returncode:
            continue
        first = next((line.strip() for line in probe.stdout.decode().splitlines() if line.strip() and not line.startswith("#")), "")
        if first == profile.version:
            commit = _git(profile.repository, "rev-parse", f"{ref}^{{commit}}").stdout.decode().strip()
            return ref, commit
    return None


def _safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise LockError(f"unsafe archive member: {name!r}")
    return path


def _extract_ref(profile: CannBenchProfile, ref: str, destination: Path) -> None:
    archive = _git(profile.repository, "archive", "--format=tar", ref, "tasks").stdout
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as bundle:
        for member in bundle.getmembers():
            path = _safe_member(member.name)
            if not path.parts or path.parts[0] != "tasks":
                raise LockError(f"unexpected git archive member: {member.name}")
            if member.issym() or member.islnk():
                raise LockError(f"links are not allowed in task archives: {member.name}")
            target = destination.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise LockError(f"unsupported git archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = bundle.extractfile(member)
            if source is None:
                raise LockError(f"could not read git archive member: {member.name}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def _extract_bundle(raw: bytes, destination: Path, slug: str) -> None:
    prefix = PurePosixPath(slug, "data")
    with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
        for info in bundle.infolist():
            path = _safe_member(info.filename)
            if path.parts[:2] != prefix.parts:
                raise LockError(f"unexpected reference bundle member: {info.filename}")
            if info.is_dir():
                continue
            relative = Path(*path.parts[2:])
            target = destination / "tasks" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def verify_lock(lock_path: Path | str, expected_version: str | None = None) -> dict[str, Any]:
    path = Path(lock_path)
    if not path.is_file():
        raise LockError(f"task lock is missing: {path}")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if expected_version and lock.get("version") != expected_version:
        raise LockError(f"locked version {lock.get('version')!r} does not match {expected_version!r}")
    tasks_root = path.parent / lock["tasks_dir"]
    metadata = tasks_root / "metadata" / f"{lock['hardware']}.json"
    if not tasks_root.is_dir() or not metadata.is_file():
        raise LockError("locked task tree or hardware metadata is missing")
    actual_tasks_hash = _tree_hash(tasks_root)
    if actual_tasks_hash != lock.get("tasks_tree_sha256"):
        raise LockError("locked task tree hash mismatch")
    actual_metadata_hash = _sha256_file(metadata)
    if actual_metadata_hash != lock.get("metadata_sha256"):
        raise LockError("locked metadata hash mismatch")
    require_tasks_version(tasks_root, lock["version"])
    return lock


def sync_official_tasks(
    profile: CannBenchProfile,
    *,
    fetch_git: bool = True,
) -> Path:
    if not (profile.repository / ".git").is_dir():
        raise LockError(f"CANN Bench repository is missing: {profile.repository}")
    release = fetch_release(profile)
    if fetch_git:
        fetched = _git(profile.repository, "fetch", "--tags", "--prune", check=False)
        if fetched.returncode:
            raise LockError(f"git fetch failed: {fetched.stderr.decode(errors='replace').strip()}")

    release_ref = _find_release_ref(profile)
    raw_bundle: bytes | None = None
    bundle_hash: str | None = None
    if release_ref is None:
        raw_bundle = _url_bytes(profile.reference_url)
        bundle_hash = _sha256_bytes(raw_bundle)

    target = profile.state_root / profile.slug / profile.version
    existing = target / "lock.json"
    if existing.is_file():
        lock = verify_lock(existing, profile.version)
        if lock.get("release_metadata_sha256") != _canonical_hash(release):
            raise LockError("release API metadata changed for the locked version")
        if lock.get("bundle_sha256") != bundle_hash:
            raise LockError("official reference bundle hash changed for the locked version")
        return existing

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cannbench-lock-", dir=target.parent) as temp_name:
        temp = Path(temp_name)
        source_kind: str
        source_ref: str | None = None
        source_commit: str
        if release_ref:
            source_ref, source_commit = release_ref
            _extract_ref(profile, source_ref, temp)
            source_kind = "git_ref"
            require_tasks_version(temp / "tasks", profile.version)
        else:
            if raw_bundle is None:
                raise LockError("release bundle is required when release_ref is absent")
            _extract_bundle(raw_bundle, temp, profile.slug)
            source_kind = "release_bundle_overlay"
            source_commit = _git(profile.repository, "rev-parse", "HEAD").stdout.decode().strip()

        tasks_root = temp / "tasks"
        metadata_source = profile.repository / "tasks" / "metadata" / f"{profile.hardware}.json"
        if not metadata_source.is_file():
            raise LockError(f"official hardware metadata is missing: {metadata_source}")
        metadata_dir = tasks_root / "metadata"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metadata_source, metadata_dir / metadata_source.name)
        (tasks_root / "VERSION").write_text(
            f"{profile.version}\n# release-api: {profile.release_api}\n",
            encoding="utf-8",
        )

        task_dirs = sorted(tasks_root.glob("level[1-4]/*"))
        task_dirs = [path for path in task_dirs if path.is_dir()]
        if len(task_dirs) != profile.expected_operators:
            raise LockError(f"locked bundle has {len(task_dirs)} operators, expected {profile.expected_operators}")

        metadata_hash = _sha256_file(metadata_dir / metadata_source.name)
        lock = {
            "schema_version": 1,
            "slug": profile.slug,
            "version": profile.version,
            "hardware": profile.hardware,
            "source_kind": source_kind,
            "source_ref": source_ref,
            "source_commit": source_commit,
            "release_api": profile.release_api,
            "reference_url": profile.reference_url,
            "release_metadata_sha256": _canonical_hash(release),
            "bundle_sha256": bundle_hash,
            "tasks_tree_sha256": _tree_hash(tasks_root),
            "metadata_sha256": metadata_hash,
            "operator_count": len(task_dirs),
            "case_count": profile.expected_cases,
            "tasks_dir": "tasks",
            "locked_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(temp / "lock.json", lock)
        temp.rename(target)

    verify_lock(existing, profile.version)
    return existing
