#!/usr/bin/env python3
"""Static AST and directory hygiene checker for AscendC_Exp.

Enforces zero import cycles, layered module boundaries, shrink-only ratchets
for legacy oversized files/directories/deferred imports/globals/helpers, and
bans commented-out code, divider banner comments, TODO/FIXME slop, and
mutable default arguments.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import re
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

SCAN_ROOTS: tuple[str, ...] = (
    "control_plane",
    "cannbench_adapter",
    "tool_services",
    "kernelbench_eval",
    "substrate",
    "scripts",
)
TEST_ROOT = "tests"
SKIP_PARTS: frozenset[str] = frozenset({
    ".git",
    ".venv",
    "__pycache__",
    "artifacts",
    "workspaces",
    "build",
})

MAX_PY_FILES_PER_DIR = 15
MAX_LINES_PER_FILE = 800

# Shrink-only ratchets for existing oversized directories (file count).
OVERSIZED_DIR_LIMITS: dict[str, int] = {
    "cannbench_adapter": 42,
    "control_plane/memory": 16,
    "scripts": 24,
    "tests/unit/cannbench": 24,
    "tests/unit/control_plane": 43,
}

# Shrink-only ratchets for existing oversized files (line count).
OVERSIZED_FILE_LIMITS: dict[str, int] = {
    "cannbench_adapter/evaluator.py": 2344,
    "cannbench_adapter/profiler.py": 859,
    "control_plane/contracts/planning.py": 1219,
    "control_plane/controllers/mcts/controller.py": 1859,
    "control_plane/memory/handbook_curation.py": 2175,
    "control_plane/memory/skillbook.py": 978,
}


@dataclass(frozen=True)
class LayerRule:
    name: str
    source_prefix: str
    forbidden_prefixes: tuple[str, ...]
    exact_exempt_targets: frozenset[str] = frozenset()
    allowlisted_edges: frozenset[tuple[str, str]] = frozenset()


LAYER_RULES: tuple[LayerRule, ...] = (
    LayerRule(
        name="substrate_no_upper_layers",
        source_prefix="substrate",
        forbidden_prefixes=("control_plane", "cannbench_adapter", "kernelbench_eval", "tool_services"),
    ),
    LayerRule(
        name="cannbench_no_kernelbench",
        source_prefix="cannbench_adapter",
        forbidden_prefixes=("kernelbench_eval",),
    ),
    LayerRule(
        name="cannbench_no_control_plane",
        source_prefix="cannbench_adapter",
        forbidden_prefixes=("control_plane",),
        allowlisted_edges=frozenset({
            ("cannbench_adapter/trials.py", "control_plane.persistence.artifacts"),
        }),
    ),
    LayerRule(
        name="kernelbench_no_cannbench",
        source_prefix="kernelbench_eval",
        forbidden_prefixes=("cannbench_adapter",),
        exact_exempt_targets=frozenset({"cannbench_adapter.fsutil"}),
        allowlisted_edges=frozenset({
            ("kernelbench_eval/services/profiler.py", "cannbench_adapter.profiler_metrics"),
            ("kernelbench_eval/services/profiler.py", "cannbench_adapter.profiler_parse"),
        }),
    ),
    LayerRule(
        name="persistence_no_controllers",
        source_prefix="control_plane.persistence",
        forbidden_prefixes=("control_plane.controllers",),
        allowlisted_edges=frozenset({
            ("control_plane/persistence/checkpoint.py", "control_plane.controllers.mcts.tree"),
            ("control_plane/persistence/controller_resume.py", "control_plane.controllers.mcts.tree"),
            ("control_plane/persistence/controller_resume.py", "control_plane.controllers.mcts.pruning"),
        }),
    ),
    LayerRule(
        name="contracts_no_upper_or_adapter",
        source_prefix="control_plane.contracts",
        forbidden_prefixes=("cannbench_adapter", "control_plane.controllers", "control_plane.services"),
        allowlisted_edges=frozenset({
            ("control_plane/contracts/planning.py", "cannbench_adapter.correctness"),
            ("control_plane/contracts/planning.py", "cannbench_adapter.node_query"),
            ("control_plane/contracts/planning.py", "cannbench_adapter.performance_history"),
            ("control_plane/contracts/planning.py", "cannbench_adapter.report_contract"),
        }),
    ),
    LayerRule(
        name="memory_boundary",
        source_prefix="control_plane.memory",
        forbidden_prefixes=("control_plane.configuration", "tool_services", "cannbench_adapter"),
        exact_exempt_targets=frozenset({"cannbench_adapter.fsutil"}),
        allowlisted_edges=frozenset({
            ("control_plane/memory/eval_diagnostics.py", "cannbench_adapter.correctness"),
            ("control_plane/memory/eval_diagnostics.py", "cannbench_adapter.feedback_summary"),
            ("control_plane/memory/route.py", "tool_services.memory_store"),
            ("control_plane/memory/skillbook.py", "control_plane.configuration"),
            ("control_plane/memory/skillbook.py", "cannbench_adapter.source_archive"),
            ("control_plane/memory/source_excerpt.py", "cannbench_adapter.source_archive"),
        }),
    ),
)

NESTED_CLASS_ALLOWLIST: frozenset[tuple[str, str]] = frozenset({
    ("kernelbench_eval/vendor/profiler.py", "OutputFilter"),
    ("scripts/isolated_agent.py", "Ruleset"),
    ("scripts/isolated_agent.py", "Beneath"),
})

# Shrink-only per-file ratchet for function/method-local deferred imports.
LOCAL_IMPORT_LIMITS: dict[str, int] = {
    "cannbench_adapter/agent_feedback.py": 4,
    "cannbench_adapter/compile_check.py": 4,
    "cannbench_adapter/completion.py": 3,
    "cannbench_adapter/evaluator.py": 7,
    "cannbench_adapter/mechanism_ledger.py": 2,
    "cannbench_adapter/node_query.py": 4,
    "cannbench_adapter/probe_runtime.py": 7,
    "cannbench_adapter/profiler_transport.py": 8,
    "cannbench_adapter/smoke_jobs.py": 2,
    "cannbench_adapter/smoke_runtime.py": 4,
    "control_plane/application.py": 1,
    "control_plane/contracts/planning.py": 4,
    "control_plane/controllers/mcts/controller.py": 2,
    "control_plane/controllers/mcts/selection.py": 1,
    "control_plane/controllers/run_cannbench_session.py": 1,
    "control_plane/controllers/run_mcts_session.py": 4,
    "control_plane/memory/route.py": 1,
    "control_plane/memory/skillbook.py": 3,
    "control_plane/persistence/checkpoint.py": 1,
    "control_plane/persistence/controller_resume.py": 3,
    "control_plane/persistence/lifecycle.py": 2,
    "kernelbench_eval/controller.py": 7,
    "kernelbench_eval/eval_core/profile_runtime.py": 3,
    "kernelbench_eval/eval_core/worker.py": 5,
    "kernelbench_eval/import_task_specs.py": 1,
    "kernelbench_eval/services/evaluator.py": 5,
    "kernelbench_eval/services/profiler.py": 4,
    "kernelbench_eval/vendor/l2_cache_clear.py": 6,
    "kernelbench_eval/vendor/profiler.py": 4,
    "scripts/collect_cannbench_baselines.py": 5,
    "scripts/train_batch.py": 4,
    "scripts/train_task.py": 12,
    "substrate/registry.py": 2,
}

GLOBAL_STATEMENT_LIMITS: dict[str, int] = {
    "kernelbench_eval/vendor/l2_cache_clear.py": 6,
}

DUPLICATE_HELPER_NAMES: frozenset[str] = frozenset({
    "_atomic_write_text",
    "_finite_float",
    "_utc_now",
    "write_json",
})
DUPLICATE_HELPER_LIMITS: dict[str, int] = {}

_BANNER_COMMENT_RE = re.compile(r"^#\s*(?:([-=])\1{4,}|[-=]{2,}\s+\S.*[-=]{2,}\s*$)")
_TODO_COMMENT_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")
_DEF_COMMENT_RE = re.compile(r"^(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(")
_CLASS_COMMENT_RE = re.compile(r"^class\s+[A-Za-z_]\w*\s*[:(]")
_FROM_IMPORT_COMMENT_RE = re.compile(r"^from\s+[A-Za-z_.][\w.]*\s+import\b")
_IMPORT_COMMENT_RE = re.compile(
    r"^import\s+[A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*(?:\s+as\s+[A-Za-z_]\w*)?(?:\s+#.*)?$"
)
_RETURN_COMMENT_RE = re.compile(r"^return\b")


def iter_python_files(root: Path, roots: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for root_name in roots:
        base = root / root_name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if any(part in SKIP_PARTS for part in path.relative_to(root).parts):
                continue
            files.append(path)
    return files


def module_name_for_path(root: Path, path: Path) -> str:
    parts = list(path.relative_to(root).parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts)


def resolve_import_targets(
    cur_module: str,
    is_package: bool,
    node: ast.Import | ast.ImportFrom,
    known_modules: set[str],
) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name)
        return targets

    level = node.level
    base = node.module or ""
    if level > 0:
        cur_parts = cur_module.split(".")
        if not is_package:
            cur_parts = cur_parts[:-1]
        pops = level - 1
        pkg_parts = cur_parts[: len(cur_parts) - pops] if pops <= len(cur_parts) else []
        full_base = ".".join(pkg_parts + ([base] if base else []))
    else:
        full_base = base

    if full_base:
        targets.append(full_base)
    for alias in node.names:
        if alias.name == "*":
            continue
        candidate = f"{full_base}.{alias.name}" if full_base else alias.name
        if candidate in known_modules:
            targets.append(candidate)
    return targets


def find_import_cycles(nodes: set[str], edges: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(vertex: str) -> None:
        nonlocal index
        indices[vertex] = index
        lowlink[vertex] = index
        index += 1
        stack.append(vertex)
        on_stack.add(vertex)

        for neighbor in sorted(edges.get(vertex, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[vertex] = min(lowlink[vertex], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[vertex] = min(lowlink[vertex], indices[neighbor])

        if lowlink[vertex] == indices[vertex]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == vertex:
                    break
            if len(component) > 1:
                cycles.append(sorted(component))

    for vertex in sorted(nodes):
        if vertex not in indices:
            strongconnect(vertex)
    return sorted(cycles)


def _matches_prefix(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _is_commented_statement(comment_text: str) -> bool:
    body = comment_text[1:].strip()
    if (
        _DEF_COMMENT_RE.match(body)
        or _CLASS_COMMENT_RE.match(body)
        or _FROM_IMPORT_COMMENT_RE.match(body)
        or _IMPORT_COMMENT_RE.match(body)
    ):
        return True
    if _RETURN_COMMENT_RE.match(body):
        try:
            ast.parse(f"def _():\n    {body}\n")
        except SyntaxError:
            return False
        return True
    return False


def _scan_comments(rel_path: str, source: str) -> dict[str, list[dict[str, Any]]]:
    commented_code: list[dict[str, Any]] = []
    banners: list[dict[str, Any]] = []
    todos: list[dict[str, Any]] = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        line = tok.start[0]
        text = tok.string
        if _is_commented_statement(text):
            commented_code.append({"file": rel_path, "line": line, "text": text})
        if _BANNER_COMMENT_RE.match(text):
            banners.append({"file": rel_path, "line": line, "text": text})
        if _TODO_COMMENT_RE.search(text):
            todos.append({"file": rel_path, "line": line, "text": text})
    return {"commented_code": commented_code, "banners": banners, "todos": todos}


def _scan_ast(
    rel_path: str,
    cur_module: str,
    is_package: bool,
    tree: ast.AST,
    known_modules: set[str],
) -> dict[str, Any]:
    imported_targets: list[tuple[str, int]] = []
    nested_classes: list[dict[str, Any]] = []
    mutable_defaults: list[dict[str, Any]] = []
    top_level_helpers: list[dict[str, Any]] = []
    local_import_count = 0
    global_count = 0

    def walk(node: ast.AST, *, in_func: bool, in_class: bool) -> None:
        nonlocal local_import_count, global_count
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                if in_func or in_class:
                    nested_classes.append({
                        "file": rel_path,
                        "line": child.lineno,
                        "name": child.name,
                    })
                walk(child, in_func=in_func, in_class=True)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not in_func and not in_class and child.name in DUPLICATE_HELPER_NAMES:
                    top_level_helpers.append({
                        "name": child.name,
                        "file": rel_path,
                        "line": child.lineno,
                    })
                defaults = list(child.args.defaults) + [
                    item for item in child.args.kw_defaults if item is not None
                ]
                for default in defaults:
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        mutable_defaults.append({
                            "file": rel_path,
                            "line": child.lineno,
                            "function": child.name,
                            "type": type(default).__name__,
                        })
                walk(child, in_func=True, in_class=in_class)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                if in_func:
                    local_import_count += 1
                for target in resolve_import_targets(cur_module, is_package, child, known_modules):
                    imported_targets.append((target, child.lineno))
            elif isinstance(child, ast.Global):
                global_count += 1
            else:
                walk(child, in_func=in_func, in_class=in_class)

    walk(tree, in_func=False, in_class=False)
    return {
        "imported_targets": imported_targets,
        "nested_classes": nested_classes,
        "mutable_defaults": mutable_defaults,
        "top_level_helpers": top_level_helpers,
        "local_import_count": local_import_count,
        "global_count": global_count,
    }


def check_repository(root: Path = ROOT) -> dict[str, Any]:
    src_files = iter_python_files(root, SCAN_ROOTS)
    test_files = iter_python_files(root, (TEST_ROOT,))
    mod_by_file = {path: module_name_for_path(root, path) for path in src_files}
    known_modules = set(mod_by_file.values())

    edges: dict[str, set[str]] = defaultdict(set)
    imports_by_file: dict[str, tuple[str, list[tuple[str, int]]]] = {}
    nested_class_violations: list[dict[str, Any]] = []
    local_import_counts: dict[str, int] = {}
    mutable_defaults: list[dict[str, Any]] = []
    global_counts: dict[str, int] = {}
    helper_defs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    commented_code: list[dict[str, Any]] = []
    banner_comments: list[dict[str, Any]] = []
    todo_comments: list[dict[str, Any]] = []
    oversized_files: list[dict[str, Any]] = []
    syntax_errors: list[dict[str, Any]] = []

    for path in src_files:
        rel_path = path.relative_to(root).as_posix()
        module = mod_by_file[path]
        source = path.read_text(encoding="utf-8")
        line_count = len(source.splitlines())
        file_limit = OVERSIZED_FILE_LIMITS.get(rel_path, MAX_LINES_PER_FILE)
        if line_count > file_limit:
            oversized_files.append({"file": rel_path, "lines": line_count, "limit": file_limit})

        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            syntax_errors.append({"file": rel_path, "line": exc.lineno or 1, "error": str(exc)})
            continue

        ast_info = _scan_ast(rel_path, module, path.name == "__init__.py", tree, known_modules)
        imports_by_file[rel_path] = (module, ast_info["imported_targets"])
        for target, _ in ast_info["imported_targets"]:
            if target in known_modules and target != module:
                edges[module].add(target)

        for item in ast_info["nested_classes"]:
            if (item["file"], item["name"]) not in NESTED_CLASS_ALLOWLIST:
                nested_class_violations.append(item)
        if ast_info["local_import_count"] > 0:
            local_import_counts[rel_path] = ast_info["local_import_count"]
        mutable_defaults.extend(ast_info["mutable_defaults"])
        if ast_info["global_count"] > 0:
            global_counts[rel_path] = ast_info["global_count"]
        for helper in ast_info["top_level_helpers"]:
            helper_defs[helper["name"]].append({"file": helper["file"], "line": helper["line"]})

        cmt_info = _scan_comments(rel_path, source)
        commented_code.extend(cmt_info["commented_code"])
        banner_comments.extend(cmt_info["banners"])
        todo_comments.extend(cmt_info["todos"])

    for path in test_files:
        rel_path = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        cmt_info = _scan_comments(rel_path, source)
        commented_code.extend(cmt_info["commented_code"])
        banner_comments.extend(cmt_info["banners"])
        todo_comments.extend(cmt_info["todos"])

    cycles = find_import_cycles(known_modules, edges)

    layer_violations: list[dict[str, Any]] = []
    for rel_path, (module, targets) in sorted(imports_by_file.items()):
        for rule in LAYER_RULES:
            if not _matches_prefix(module, rule.source_prefix):
                continue
            for target, lineno in targets:
                if target in rule.exact_exempt_targets:
                    continue
                if not any(_matches_prefix(target, fp) for fp in rule.forbidden_prefixes):
                    continue
                if (rel_path, target) in rule.allowlisted_edges:
                    continue
                layer_violations.append({
                    "rule": rule.name,
                    "file": rel_path,
                    "line": lineno,
                    "source_module": module,
                    "target_module": target,
                })

    local_import_violations = [
        {"file": rel_path, "count": count, "limit": LOCAL_IMPORT_LIMITS.get(rel_path, 0)}
        for rel_path, count in sorted(local_import_counts.items())
        if count > LOCAL_IMPORT_LIMITS.get(rel_path, 0)
    ]

    dir_counts = Counter(path.parent.relative_to(root).as_posix() for path in src_files + test_files)
    oversized_dirs = [
        {"dir": rel_dir, "files": count, "limit": OVERSIZED_DIR_LIMITS.get(rel_dir, MAX_PY_FILES_PER_DIR)}
        for rel_dir, count in sorted(dir_counts.items())
        if count > OVERSIZED_DIR_LIMITS.get(rel_dir, MAX_PY_FILES_PER_DIR)
    ]

    global_violations = [
        {"file": rel_path, "count": count, "limit": GLOBAL_STATEMENT_LIMITS.get(rel_path, 0)}
        for rel_path, count in sorted(global_counts.items())
        if count > GLOBAL_STATEMENT_LIMITS.get(rel_path, 0)
    ]

    duplicate_helpers = []
    for name, defs in sorted(helper_defs.items()):
        if len(defs) <= 1:
            continue
        limit = DUPLICATE_HELPER_LIMITS.get(name, 1)
        if len(defs) > limit:
            duplicate_helpers.append({
                "name": name,
                "count": len(defs),
                "limit": limit,
                "locations": defs,
            })

    findings = {
        "syntax_errors": syntax_errors,
        "import_cycles": cycles,
        "layer_violations": layer_violations,
        "nested_classes": nested_class_violations,
        "local_import_violations": local_import_violations,
        "oversized_dirs": oversized_dirs,
        "oversized_files": oversized_files,
        "commented_code": commented_code,
        "banner_comments": banner_comments,
        "todo_comments": todo_comments,
        "mutable_defaults": mutable_defaults,
        "global_violations": global_violations,
        "duplicate_helpers": duplicate_helpers,
    }
    ok = not any(findings.values())
    return {
        "ok": ok,
        "root": str(root),
        "scanned_files": len(src_files),
        "scanned_test_files": len(test_files),
        "summary": {key: len(value) for key, value in findings.items()},
        "findings": findings,
    }


def _format_human_report(report: dict[str, Any]) -> str:
    lines = [
        f"Code hygiene check: {'PASS' if report['ok'] else 'FAIL'} "
        f"({report['scanned_files']} source files, {report['scanned_test_files']} test files)"
    ]
    findings = report["findings"]
    for key, items in findings.items():
        if not items:
            continue
        lines.append(f"\n[{key}] ({len(items)})")
        for item in items:
            lines.append(f"  - {json.dumps(item, ensure_ascii=False)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify AscendC_Exp static code hygiene.")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to scan.")
    args = parser.parse_args(argv)

    report = check_repository(args.root.resolve())
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(_format_human_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
