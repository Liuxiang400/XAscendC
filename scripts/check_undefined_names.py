#!/usr/bin/env python3
"""Fail CI when a module Load-references a module-level name it never defines.

Catches refactor losses such as a dropped ``_FEEDBACK_MCP_PREFIX`` Assign or a
mixin split that leaves ``_tree_files`` unimported.  Locals/params/builtins are
treated as defined; only UPPER and ``_private`` suspects are reported to keep
the signal tight.
"""
from __future__ import annotations

import ast
import builtins
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (
    "control_plane",
    "cannbench_adapter",
    "tool_services",
    "kernelbench_eval",
    "substrate",
)
SKIP_PARTS = {
    ".git",
    "__pycache__",
    "artifacts",
    "workspaces",
    "memory_data",
    "cannbench_state",
    "reference",
    ".pytest_cache",
}


def defined_names(tree: ast.AST) -> set[str]:
    defined = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        defined.add(item.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        defined.add(name.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.For):
            for name in ast.walk(node.target):
                if isinstance(name, ast.Name):
                    defined.add(name.id)
        elif isinstance(node, ast.comprehension):
            for name in ast.walk(node.target):
                if isinstance(name, ast.Name):
                    defined.add(name.id)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    for name in ast.walk(item.optional_vars):
                        if isinstance(name, ast.Name):
                            defined.add(name.id)
        elif isinstance(node, ast.Global):
            defined.update(node.names)
    return defined


def loaded_names(tree: ast.AST) -> set[str]:
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def suspects(tree: ast.AST) -> list[str]:
    defined = defined_names(tree)
    loaded = loaded_names(tree)
    return sorted(
        name
        for name in loaded - defined
        if name.isupper() or (name.startswith("_") and not name.startswith("__"))
    )


def iter_files() -> list[Path]:
    files: list[Path] = []
    for root_name in SCAN_ROOTS:
        root = ROOT / root_name
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            if any(part in SKIP_PARTS for part in path.parts):
                continue
            files.append(path)
    return sorted(files)


def main() -> int:
    failed = 0
    for path in iter_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            print(f"FAIL {path}: syntax {exc}")
            failed += 1
            continue
        bad = suspects(tree)
        if bad:
            print(f"FAIL {path}: undefined {bad}")
            failed += 1
        else:
            print(f"OK   {path.relative_to(ROOT)}")
    print(f"check_undefined_names: {failed} file(s) with suspects")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
