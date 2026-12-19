from __future__ import annotations

import ast
import hashlib
import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .catalog import CannBenchCatalog, CannBenchTask
from .config import CannBenchProfile
from .workspace import render_public_api, schema_parameters

FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
from .source_archive import source_files as _source_files, tree_digest
REQUIRED_ROOT = ("build.sh", "setup.py", "cann_bench", "csrc")


def source_hash(root: Path) -> str:
    return tree_digest({p.relative_to(root).as_posix(): p.read_bytes() for p in _source_files(root)})


def _literal_default(node: ast.expr) -> tuple[bool, Any]:
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def _function_signature(init_path: Path, function_name: str) -> list[tuple[str, str, bool, Any]] | None:
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            positional = node.args.posonlyargs + node.args.args
            required = len(positional) - len(node.args.defaults)
            result: list[tuple[str, str, bool, Any]] = []
            for index, argument in enumerate(positional):
                kind = "positional_only" if index < len(node.args.posonlyargs) else "positional_or_keyword"
                if index < required:
                    result.append((argument.arg, kind, False, None))
                else:
                    parsed, value = _literal_default(node.args.defaults[index - required])
                    result.append((argument.arg, kind, parsed, value))
            for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if default is None:
                    result.append((argument.arg, "keyword_only", False, None))
                else:
                    parsed, value = _literal_default(default)
                    result.append((argument.arg, "keyword_only", parsed, value))
            return result
    return None


def _proto_signature(schema: str) -> list[tuple[str, str, bool, Any]]:
    result: list[tuple[str, str, bool, Any]] = []
    kind = "positional_or_keyword"
    for _type_name, name, default in schema_parameters(schema):
        if name == "/":
            result = [(item[0], "positional_only", item[2], item[3]) for item in result]
            continue
        if name == "*":
            kind = "keyword_only"
            continue
        if default is None:
            result.append((name, kind, False, None))
            continue
        normalized = {"true": "True", "false": "False", "none": "None", "null": "None"}.get(
            default.lower(), default
        )
        try:
            value = ast.literal_eval(normalized)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"unsupported proto default for {name}: {default!r}") from exc
        result.append((name, kind, True, value))
    return result


def validate_source(root: Path, task: CannBenchTask) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    for name in REQUIRED_ROOT:
        if not (root / name).exists():
            errors.append(f"missing submission root entry: {name}")
    init_path = root / "cann_bench" / "__init__.py"
    if not init_path.is_file():
        errors.append("missing cann_bench/__init__.py")
    else:
        try:
            actual = _function_signature(init_path, task.function_name)
            expected = _proto_signature(task.schema)
            if actual is None:
                errors.append(f"public API function is missing: cann_bench.{task.function_name}")
            elif actual != expected:
                errors.append(f"public API signature {actual} does not match proto {expected}")
        except (SyntaxError, ValueError) as exc:
            errors.append(f"invalid public API: {exc}")
    op_dir = root / "csrc" / "ops" / task.slug
    if not op_dir.is_dir():
        errors.append(f"missing Direct Launch operator directory: csrc/ops/{task.slug}")
    else:
        if not (op_dir / "CMakeLists.txt").is_file():
            errors.append(f"missing csrc/ops/{task.slug}/CMakeLists.txt")
        if not list((op_dir / "op_kernel").glob("*.cpp")):
            errors.append(f"missing csrc/ops/{task.slug}/op_kernel/*.cpp")
        if not list((op_dir / "op_plugin").glob("*.cpp")):
            errors.append(f"missing csrc/ops/{task.slug}/op_plugin/*.cpp")
    try:
        files = _source_files(root)
    except ValueError as exc:
        errors.append(str(exc))
        files = []
    if not files:
        errors.append("submission contains no packageable source files")
    suspicious = ("operator.txt", "cases.yaml", "golden.py", "proto.yaml")
    for path in files:
        relative = path.relative_to(root).as_posix()
        if relative in suspicious or relative.startswith("task/"):
            warnings.append(f"task/evaluator material should not be included in submission: {relative}")
    return {"valid": not errors, "errors": errors, "warnings": warnings, "file_count": len(files)}


def _zip_info(relative: str, executable: bool) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(relative, FIXED_ZIP_TIME)
    info.create_system = 3
    mode = 0o755 if executable else 0o644
    info.external_attr = (stat.S_IFREG | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def build_zip(root: Path, output: Path, max_bytes: int) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    files = _source_files(root)
    with zipfile.ZipFile(output, "w", compresslevel=9) as archive:
        for path in files:
            relative = path.relative_to(root).as_posix()
            executable = relative.endswith(".sh")
            archive.writestr(_zip_info(relative, executable), path.read_bytes())
    size = output.stat().st_size
    if size > max_bytes:
        output.unlink()
        raise ValueError(f"submission zip is {size} bytes, limit is {max_bytes}")
    return {
        "zip": str(output),
        "zip_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "zip_bytes": size,
        "files": [path.relative_to(root).as_posix() for path in files],
    }


def validate_zip(path: Path, max_bytes: int) -> dict[str, Any]:
    errors: list[str] = []
    if not path.is_file():
        return {"valid": False, "errors": [f"zip is missing: {path}"]}
    if path.stat().st_size > max_bytes:
        errors.append(f"zip exceeds {max_bytes} bytes")
    names: list[str] = []
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                pure = PurePosixPath(info.filename)
                if pure.is_absolute() or ".." in pure.parts:
                    errors.append(f"unsafe zip member: {info.filename}")
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    errors.append(f"zip symlink is not allowed: {info.filename}")
                if not info.is_dir():
                    names.append(info.filename)
    except zipfile.BadZipFile as exc:
        errors.append(f"invalid zip: {exc}")
    for required in ("build.sh", "setup.py", "cann_bench/__init__.py", "csrc/ops/CMakeLists.txt"):
        if required not in names:
            errors.append(f"zip root is missing {required}")
    return {"valid": not errors, "errors": errors, "files": sorted(names)}


def package_operator(
    profile: CannBenchProfile,
    catalog: CannBenchCatalog,
    operator: str,
    source_root: Path,
    output_zip: Path,
    reports: Iterable[Path] = (),
) -> dict[str, Any]:
    task = catalog.get(operator)
    validation = validate_source(source_root, task)
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"]))
    packaged = build_zip(source_root, output_zip, profile.max_zip_bytes)
    zip_validation = validate_zip(output_zip, profile.max_zip_bytes)
    if not zip_validation["valid"]:
        raise ValueError("; ".join(zip_validation["errors"]))
    manifest = {
        "schema_version": 1,
        "benchmark": profile.slug,
        "version": profile.version,
        "hardware": profile.hardware,
        "operators": [task.name],
        "operator_functions": [task.function_name],
        "source_sha256": source_hash(source_root),
        "task_sha256": {task.name: task.task_sha256},
        "metadata_sha256": catalog.lock["metadata_sha256"],
        "reports": [str(path) for path in reports],
        **{key: packaged[key] for key in ("zip_sha256", "zip_bytes", "files")},
    }
    sidecar = output_zip.with_suffix(output_zip.suffix + ".manifest.json")
    sidecar.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return {"validation": validation, "zip_validation": zip_validation, "manifest": str(sidecar), **packaged}


def merge_operator_sources(
    profile: CannBenchProfile,
    catalog: CannBenchCatalog,
    sources: dict[str, Path],
    destination: Path,
) -> list[CannBenchTask]:
    resolved = [(catalog.get(name), path) for name, path in sources.items()]
    tasks = [item[0] for item in resolved]
    if not tasks:
        raise ValueError("at least one operator source is required")
    if destination.exists():
        shutil.rmtree(destination)
    first = tasks[0]
    shutil.copytree(resolved[0][1], destination)
    for task, source in resolved[1:]:
        validation = validate_source(source, task)
        if not validation["valid"]:
            raise ValueError(f"{task.name}: {'; '.join(validation['errors'])}")
        target_op = destination / "csrc" / "ops" / task.slug
        if target_op.exists():
            raise ValueError(f"duplicate operator source: {task.slug}")
        shutil.copytree(source / "csrc" / "ops" / task.slug, target_op)
    api_parts = [render_public_api(task, profile.version) for task in tasks]
    header, _, first_function = api_parts[0].partition(f"def {first.function_name}")
    functions = [f"def {first.function_name}{first_function}"]
    for task, content in zip(tasks[1:], api_parts[1:]):
        _, marker, body = content.partition(f"def {task.function_name}")
        if not marker:
            raise ValueError(f"could not merge public API for {task.name}")
        functions.append(f"def {task.function_name}{body}")
    (destination / "cann_bench" / "__init__.py").write_text(
        header + "\n\n".join(functions), encoding="utf-8"
    )
    return tasks
