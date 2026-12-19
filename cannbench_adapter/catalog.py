from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .locking import LockError, verify_lock

try:
    import yaml
except ImportError:  # pragma: no cover - exercised by the CLI error path
    yaml = None


TASK_ARTIFACT_FILES = ("proto.yaml", "cases.yaml", "golden.py", "desc.md")


def task_artifact_hash(task_dir: Path | str) -> str:
    """Hash the four files that define one runtime CANN Bench task.

    Keep this byte-for-byte compatible with ``kernel_eval.profiler``: each
    filename is followed by the raw SHA-256 digest of that file, in the fixed
    order declared above.
    """
    root = Path(task_dir)
    digest = hashlib.sha256()
    for name in TASK_ARTIFACT_FILES:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"official task artifact is missing: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class CannBenchTask:
    level: str
    slug: str
    name: str
    function_name: str
    category: str
    difficulty: str
    schema: str
    path: Path
    case_count: int
    task_sha256: str

    @property
    def rel_path(self) -> str:
        return f"{self.level}/{self.slug}"

    @property
    def tasks_root(self) -> Path:
        """Root of the locked task tree that owns this task."""
        return self.path.parents[1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "slug": self.slug,
            "name": self.name,
            "function_name": self.function_name,
            "category": self.category,
            "difficulty": self.difficulty,
            "schema": self.schema,
            "rel_path": self.rel_path,
            "case_count": self.case_count,
            "task_sha256": self.task_sha256,
        }


class CannBenchCatalog:
    def __init__(self, lock_path: Path | str, expected_count: int = 53):
        if yaml is None:
            raise RuntimeError("PyYAML is required to load CANN Bench tasks")
        # MCP servers run from agent workspaces, not necessarily the controller's
        # working directory. Preserve the successfully resolved lock location so
        # every child process receives a portable absolute path.
        self.lock_path = Path(lock_path).expanduser().resolve()
        self.lock = verify_lock(self.lock_path)
        self.tasks_root = self.lock_path.parent / self.lock["tasks_dir"]
        self.metadata_path = self.tasks_root / "metadata" / f"{self.lock['hardware']}.json"
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.tasks = self._load()
        if len(self.tasks) != expected_count:
            raise LockError(f"catalog discovered {len(self.tasks)} tasks, expected {expected_count}")
        self._by_key: dict[str, CannBenchTask] = {}
        for task in self.tasks:
            for key in (task.slug, task.name, task.function_name, task.rel_path):
                lowered = key.lower()
                if lowered in self._by_key and self._by_key[lowered] != task:
                    raise LockError(f"ambiguous catalog key: {key}")
                self._by_key[lowered] = task

    def _load(self) -> list[CannBenchTask]:
        result: list[CannBenchTask] = []
        for path in sorted(self.tasks_root.glob("level[1-4]/*")):
            if not path.is_dir():
                continue
            required = [path / name for name in TASK_ARTIFACT_FILES]
            missing = [item.name for item in required if not item.is_file()]
            if missing:
                raise LockError(f"{path}: missing required task files: {', '.join(missing)}")
            proto = yaml.safe_load((path / "proto.yaml").read_text(encoding="utf-8"))
            cases = yaml.safe_load((path / "cases.yaml").read_text(encoding="utf-8"))
            if not isinstance(proto, dict):
                raise LockError(f"{path}: proto.yaml must contain a mapping")
            op = proto.get("operator", proto)
            if not isinstance(op, dict):
                raise LockError(f"{path}: proto.yaml operator definition must be a mapping")
            if isinstance(cases, dict):
                cases = cases.get("cases")
            if not isinstance(cases, list) or not cases:
                raise LockError(f"{path}: cases.yaml must contain a non-empty cases list")
            ast.parse((path / "golden.py").read_text(encoding="utf-8"), filename=str(path / "golden.py"))
            schema = " ".join(str(op.get("schema") or "").split())
            function_name = schema.split("(", 1)[0].strip()
            if not function_name or "(" not in schema or "->" not in schema:
                raise LockError(f"{path}: invalid proto schema")
            level, slug = path.parent.name, path.name
            metadata_cases = self.metadata.get(level, {}).get(slug)
            if not isinstance(metadata_cases, dict):
                raise LockError(f"{path}: {self.lock['hardware']} metadata is missing")
            case_ids = {str(item.get("case_id")) for item in cases}
            missing_ids = sorted(case_ids - set(metadata_cases))
            if missing_ids:
                raise LockError(f"{path}: metadata is missing case ids {missing_ids[:5]}")
            result.append(
                CannBenchTask(
                    level=level,
                    slug=slug,
                    name=str(op.get("name") or ""),
                    function_name=function_name,
                    category=str(op.get("category") or ""),
                    difficulty=str(op.get("difficulty") or level.upper()),
                    schema=schema,
                    path=path,
                    case_count=len(cases),
                    task_sha256=task_artifact_hash(path),
                )
            )
        return result

    def get(self, key: str) -> CannBenchTask:
        try:
            return self._by_key[key.lower()]
        except KeyError as exc:
            raise KeyError(f"unknown CANN Bench operator: {key}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "slug": self.lock["slug"],
            "version": self.lock["version"],
            "hardware": self.lock["hardware"],
            "operator_count": len(self.tasks),
            "case_count": sum(task.case_count for task in self.tasks),
            "tasks": [task.to_dict() for task in self.tasks],
        }
