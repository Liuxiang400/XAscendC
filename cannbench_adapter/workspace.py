from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Optional

from .catalog import CannBenchCatalog, CannBenchTask, task_artifact_hash
from .config import CannBenchProfile
from .task_descriptions import correct_description
from .api_reference import load_api_reference, project_api_reference


COMMON_FILES = (
    "build.sh",
    "setup.py",
    "requirements.txt",
    "CMakeLists.txt",
    "csrc/CMakeLists.txt",
    "csrc/extension.cpp",
    "csrc/ops/CMakeLists.txt",
)
COMMON_DIRS = ("cmake", "scripts")
REFERENCE_IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
}
REFERENCE_IGNORED_SUFFIXES = {".o", ".a", ".so", ".pyc"}
REFERENCE_SUMMARY = (
    "The read-only reference contains the official Direct Launch README, "
    "shared CMake/build files, Python package and wheel setup, complete add "
    "and sqrt kernel/launch/plugin examples, and interface/device tests. "
    "Generated build, wheel, object, shared-library, bytecode, and cache "
    "artifacts are excluded."
)


def _reference_artifact(relative: Path) -> bool:
    return bool(
        set(relative.parts) & REFERENCE_IGNORED_DIRS
        or relative.name.endswith(".egg-info")
        or relative.suffix in REFERENCE_IGNORED_SUFFIXES
        or relative.name in {"compile_commands.json"}
    )


def _reference_revision(profile: CannBenchProfile) -> str:
    if profile.scaffold_revision:
        return profile.scaffold_revision
    # A dirty scaffold must not be attributed to the last commit that touched
    # it: the provenance would name a revision whose content is not what the
    # workspace received.
    dirty = subprocess.run(
        [
            "git",
            "-C",
            str(profile.repository),
            "status",
            "--porcelain",
            "--",
            profile.scaffold,
        ],
        capture_output=True,
        text=True,
    )
    if dirty.returncode == 0 and dirty.stdout.strip():
        return "working-tree"
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(profile.repository),
                "log",
                "-1",
                "--format=%H",
                "--",
                profile.scaffold,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        revision = result.stdout.strip()
        if revision:
            return revision
    except (OSError, subprocess.CalledProcessError):
        pass
    return "working-tree"


def _copy_locked_reference(profile: CannBenchProfile, destination: Path) -> str:
    """Copy the pinned teaching scaffold without copying build prodmcts."""
    source = profile.repository / profile.scaffold
    revision = _reference_revision(profile)
    destination.mkdir(parents=True, exist_ok=True)
    if revision == "working-tree":
        if not source.is_dir():
            raise FileNotFoundError(f"Direct Launch scaffold is missing: {source}")
        shutil.copytree(
            source,
            destination,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                *REFERENCE_IGNORED_DIRS,
                "*.egg-info",
                "*.o",
                "*.a",
                "*.so",
                "*.pyc",
                "compile_commands.json",
            ),
        )
    else:
        try:
            archive = subprocess.run(
                [
                    "git",
                    "-C",
                    str(profile.repository),
                    "archive",
                    "--format=tar",
                    revision,
                    "--",
                    profile.scaffold,
                ],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", b"")
            if isinstance(detail, bytes):
                detail = detail.decode("utf-8", errors="replace")
            raise RuntimeError(
                f"cannot read locked Direct Launch scaffold {revision}: {detail}"
            ) from exc
        prefix = profile.scaffold.rstrip("/") + "/"
        with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tar:
            for member in tar.getmembers():
                if not member.name.startswith(prefix):
                    continue
                relative = Path(member.name[len(prefix) :])
                if (
                    not relative
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or _reference_artifact(relative)
                ):
                    continue
                if not member.isfile():
                    continue
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = tar.extractfile(member)
                if stream is None:
                    continue
                target.write_bytes(stream.read())
    provenance = destination / "PROVENANCE.md"
    provenance.write_text(
        "# Direct Launch reference provenance\n\n"
        f"- Source path: {profile.scaffold}\n"
        f"- Source revision: {revision}\n"
        "- Reference policy: read-only teaching material; edit only submission/.\n"
        f"- Content summary: {REFERENCE_SUMMARY}\n",
        encoding="utf-8",
    )
    return revision


def _split_arguments(arguments: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(arguments):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(arguments[start:index].strip())
            start = index + 1
    tail = arguments[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def schema_parameters(schema: str) -> list[tuple[str, str, str | None]]:
    match = re.fullmatch(r"\s*[A-Za-z_]\w*\s*\((.*)\)\s*->\s*.+", schema, flags=re.DOTALL)
    if not match:
        raise ValueError(f"unsupported CANN Bench schema: {schema!r}")
    result: list[tuple[str, str, str | None]] = []
    for raw in _split_arguments(match.group(1)):
        if raw in ("*", "/"):
            result.append(("", raw, None))
            continue
        left, equals, default = raw.partition("=")
        pieces = left.strip().rsplit(None, 1)
        if len(pieces) != 2:
            raise ValueError(f"unsupported schema argument: {raw!r}")
        type_name, name = pieces
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise ValueError(f"invalid schema argument name: {name!r}")
        result.append((type_name, name, default.strip() if equals else None))
    return result


def _annotation(type_name: str) -> str:
    optional = type_name.endswith("?")
    if optional:
        type_name = type_name[:-1]
    is_list = type_name.endswith("[]")
    if is_list:
        type_name = type_name[:-2]
    base = {
        "Tensor": "torch.Tensor",
        "Scalar": "float | int",
        "SymInt": "int",
        "int": "int",
        "float": "float",
        "bool": "bool",
        "str": "str",
    }.get(type_name, "object")
    if is_list:
        base = f"list[{base}]"
    if optional:
        base = f"{base} | None"
    return base


def _python_default(value: str) -> str:
    lowered = value.lower()
    if lowered == "true":
        return "True"
    if lowered == "false":
        return "False"
    if lowered in ("none", "null"):
        return "None"
    return value


def render_public_api(task: CannBenchTask, version: str) -> str:
    parameters = schema_parameters(task.schema)
    signature: list[str] = []
    names: list[str] = []
    for type_name, name, default in parameters:
        if name in ("*", "/"):
            signature.append(name)
            continue
        token = f"{name}: {_annotation(type_name)}"
        if default is not None:
            token += f" = {_python_default(default)}"
        signature.append(token)
        names.append(name)
    joined = ", ".join(signature)
    call = ", ".join(names)
    return f'''#!/usr/bin/env python3
"""CANN Bench Direct Launch submission API."""

from __future__ import annotations

import torch

__version__ = {version!r}

try:
    from . import _C
except ImportError as exc:
    raise ImportError(
        "Cannot import cann_bench._C; build and install this submission first."
    ) from exc


def {task.function_name}({joined}):
    """Official schema: {task.schema}"""
    return torch.ops.cann_bench.{task.function_name}({call})
'''


def resolve_extra_knowledge_dir(config: dict) -> Optional[Path]:
    """Absolute directory of markdown entries added on top of the shared knowledge pack.

    Absent or empty means the shared pack only. Both arms of a comparison must
    resolve this explicitly so a missing key cannot be confused with a typo.
    """
    raw = (config.get("cannbench") or {}).get("extra_knowledge_dir")
    if raw in (None, ""):
        return None
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        raise ValueError("cannbench.extra_knowledge_dir must be an absolute path")
    return path.resolve()


def apply_extra_knowledge(knowledge: Path, extra: Path) -> list[str]:
    """Copy regular markdown entries into ``knowledge`` and point README at them."""
    extra = extra.resolve()
    if not extra.is_dir():
        raise FileNotFoundError(f"extra knowledge directory is missing: {extra}")
    names: list[str] = []
    for path in sorted(extra.iterdir(), key=lambda item: item.name):
        if path.is_symlink() or not path.is_file() or path.suffix != ".md":
            raise ValueError(f"extra knowledge entry must be a regular markdown file: {path.name}")
        destination = knowledge / path.name
        if path.name in {"README.md", "manifest.json"} or destination.exists():
            raise ValueError(f"extra knowledge collides with an existing entry: {path.name}")
        shutil.copy2(path, destination)
        names.append(path.name)
    if not names:
        raise ValueError(f"extra knowledge directory has no markdown files: {extra}")
    readme = knowledge / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").rstrip()
        + "\n\nRead these run-specific entries before editing: "
        + ", ".join(names)
        + ".\n",
        encoding="utf-8",
    )
    return names


def prepare_workspace(
    profile: CannBenchProfile,
    catalog: CannBenchCatalog,
    operator: str,
    workspace: Path,
    *,
    extra_knowledge_dir: Optional[Path] = None,
) -> CannBenchTask:
    task = catalog.get(operator)
    api_snapshot = (
        load_api_reference(profile.api_reference_manifest)
        if profile.api_reference_manifest is not None else None
    )
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    task_material = workspace / "task"
    submission = workspace / "submission"
    task_material.mkdir()
    submission.mkdir()

    for name in ("proto.yaml", "cases.yaml", "golden.py", "desc.md"):
        shutil.copy2(task.path / name, task_material / name)

    description_path = task_material / "desc.md"
    description, correction = correct_description(task.rel_path, description_path.read_bytes())
    if correction is not None:
        description_path.write_bytes(description)
    agent_material = {"agent_task_sha256": task_artifact_hash(task_material)}
    if correction is not None:
        agent_material["description_correction"] = correction

    metadata = catalog.metadata
    filtered_metadata = {
        "_metadata": metadata.get("_metadata", {}),
        task.level: {task.slug: metadata[task.level][task.slug]},
    }
    metadata_dir = task_material / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / f"{profile.hardware}.json").write_text(
        json.dumps(filtered_metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (task_material / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark": profile.slug,
                "version": profile.version,
                "hardware": profile.hardware,
                **task.to_dict(),
                **agent_material,
                "metadata_sha256": catalog.lock["metadata_sha256"],
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    reference_revision = _copy_locked_reference(
        profile, task_material / "direct_launch_example"
    )
    contract_source = (
        Path(__file__).resolve().parents[1]
        / "control_plane"
        / "prompts"
        / "submission_contract.md"
    )
    shutil.copy2(contract_source, task_material / "submission_contract.md")
    knowledge_source = Path(__file__).resolve().parents[1] / "control_plane" / "prompts" / "knowledge"
    knowledge = task_material / "knowledge"
    shutil.copytree(knowledge_source, knowledge)
    if extra_knowledge_dir is not None:
        apply_extra_knowledge(knowledge, extra_knowledge_dir)
    knowledge_manifest = {"version": "20261028.1", "files_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(knowledge.glob("*.md"))}}
    (knowledge / "manifest.json").write_text(json.dumps(knowledge_manifest, indent=2) + "\n")
    manifest_path = task_material / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["device_knowledge"] = knowledge_manifest
    manifest["direct_launch_reference"] = {
        "path": "direct_launch_example",
        "source_path": profile.scaffold,
        "source_revision": reference_revision,
        "content_summary": REFERENCE_SUMMARY,
    }
    if api_snapshot is not None:
        manifest["cann_api_reference"] = project_api_reference(api_snapshot, task_material)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    if api_snapshot is not None:
        api_note = (
            "Frozen AscendC API headers are in `task/cann_api/`. Their source SDK "
            "identity is recorded under `cann_api_reference` in `task/manifest.json`; "
            "per-file hashes are in `task/cann_api_manifest.json`. Snapshot byte "
            "verification alone does not establish a match to the runtime compiler.\n"
        )
    else:
        api_note = "No frozen AscendC API header snapshot is configured for this workspace.\n"

    scaffold = task_material / "direct_launch_example"
    if not scaffold.is_dir():
        raise FileNotFoundError(f"official Direct Launch scaffold is missing: {scaffold}")
    for relative in COMMON_FILES:
        source = scaffold / relative
        target = submission / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for relative in COMMON_DIRS:
        shutil.copytree(scaffold / relative, submission / relative)
    package = submission / "cann_bench"
    package.mkdir()
    (package / "__init__.py").write_text(render_public_api(task, profile.version), encoding="utf-8")
    (submission / "build.sh").chmod(0o755)

    (workspace / "TASK.md").write_text(
        f"# {task.name}\n\n"
        f"- Benchmark: `{profile.slug}@{profile.version}`\n"
        f"- Hardware: `{profile.hardware}`\n"
        f"- Official schema: `{task.schema}`\n"
        f"- Submission root: `submission/`\n\n"
        "Read only the material in `task/` and implement this operator in the provided "
        "Direct Launch scaffold.\n"
        f"{api_note}"
        "- Read-only Direct Launch reference: task/direct_launch_example/\n"
        "- Submission contract: task/submission_contract.md\n"
        "- Device correctness knowledge: task/knowledge/README.md\n"
        f"- Reference source revision: {reference_revision}\n\n"
        "Before editing, read task/direct_launch_example/README.md and "
        "task/submission_contract.md. The reference is a complete teaching "
        "example and must not be edited; implement only the assigned operator "
        "under submission/, which remains the current candidate.\n",
        encoding="utf-8",
    )
    return task


def render_prompt(
    root: Path,
    task: CannBenchTask,
    condition: str,
) -> str:
    """Short base prompt injected into every fresh linear session.

    The controller handoff (phase objective, the one assigned plan and the
    ``task/feedback_summary.json`` entry point) is appended per session by
    ``control_plane.context.prompts``.  This base text only carries
    the task identity and the durable workspace rules.
    """
    common = (root / "control_plane" / "prompts" / "cannbench.md").read_text(encoding="utf-8")
    conditions = json.loads(
        (root / "control_plane" / "prompts" / "cannbench_conditions.json").read_text(encoding="utf-8")
    )
    condition_text = conditions.get(condition)
    if not condition_text:
        raise ValueError(f"unknown prompt condition: {condition}")
    return f"""{common}

## Condition

{condition_text}

## Current operator

- Name: {task.name}
- Function: {task.function_name}
- Level: {task.level}
- Category: {task.category}
- Official schema: `{task.schema}`
- Public cases: {task.case_count}
"""
