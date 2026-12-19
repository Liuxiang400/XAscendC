from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import py_compile
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace


from cannbench_adapter.catalog import CannBenchCatalog, task_artifact_hash
from cannbench_adapter.config import (
    DOCKER_RUNTIME_BACKEND,
    HOST_RUNTIME_BACKEND,
    load_profile,
)
from cannbench_adapter.evaluator import (
    PROFILER_LEVEL,
    build_launcher_command,
    evaluate_submission,
    parse_official_reports,
)
from cannbench_adapter.locking import (
    LockError,
    _tree_hash,
    require_tasks_version,
    verify_lock,
)
from cannbench_adapter.packaging import (
    build_zip,
    merge_operator_sources,
    package_operator,
    validate_source,
    validate_zip,
)
from cannbench_adapter.workspace import prepare_workspace
from cannbench_adapter.snapshots import restore_task_snapshot
from substrate.agent import infrastructure_failure, parse_stream
from scripts.run_cannbench_conditions import _completed, _formally_passed
from control_plane.configuration import evaluation_device
from control_plane.tools.mcp import mcp_child_environment

from tests.support.cannbench_adapter import (
    make_locked_catalog,
    make_scaffold,
    make_profile,
    complete_source,
)

ROOT = Path(__file__).resolve().parents[3]


class CannBenchStackTests(unittest.TestCase):
    def test_logical_device_maps_to_configured_physical_device(self):
        config = {
            "deployment": {"experiment": {"physical_devices": [4, 5, 6, 7]}},
            "performance_optimization": {"max_unique_candidates": 120},
        }
        self.assertEqual(evaluation_device(config, 3), 7)
        self.assertEqual(
            config["performance_optimization"]["max_unique_candidates"], 120
        )
        with self.assertRaises(ValueError):
            evaluation_device(config, 4)

    def test_version_1_0_source_is_rejected_for_formal_1_1(self):
        with tempfile.TemporaryDirectory() as temp:
            tasks = Path(temp) / "tasks"
            tasks.mkdir()
            (tasks / "VERSION").write_text("1.0.0\n", encoding="utf-8")
            with self.assertRaises(LockError):
                require_tasks_version(tasks, "1.1.0")

    def test_catalog_preserves_lock_as_an_absolute_path(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            lock, _ = make_locked_catalog(Path(temp), 1)
            relative_lock = lock.relative_to(ROOT)
            catalog = CannBenchCatalog(relative_lock, expected_count=1)
            self.assertEqual(catalog.lock_path, lock.resolve())
            self.assertTrue(catalog.lock_path.is_absolute())

    def test_lock_detects_mutation_and_ignores_generated_bytecode(self):
        with self.subTest(case="task_or_metadata_mutation"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root, 1)
                verify_lock(lock, "1.1.0")
                (root / "tasks" / "level1" / "op_00" / "desc.md").write_text(
                    "changed\n", encoding="utf-8"
                )
                with self.assertRaises(LockError):
                    verify_lock(lock, "1.1.0")
        with self.subTest(case="generated_bytecode_ignored"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root, 1)
                golden = root / "tasks" / "level1" / "op_00" / "golden.py"
                py_compile.compile(str(golden), doraise=True)
                self.assertEqual(len(list(golden.parent.glob("__pycache__/*.pyc"))), 1)

                verify_lock(lock, "1.1.0")
                golden.write_text(
                    "def op_00(x, axis=0):\n    return x + 1\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(LockError, "locked task tree hash mismatch"):
                    verify_lock(lock, "1.1.0")

    def test_task_snapshot_restores_offline_and_refuses_corruption_or_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "original", 2)
            archive = root / "tasks.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(lock, arcname="lock.json")
                bundle.add(lock.parent / "tasks", arcname="tasks")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1, "slug": "official-tasks", "version": "1.1.0",
                "hardware": "910b2", "archive": archive.name,
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
            }))
            profile = make_profile(root, root / "no-repository-needed", 2)
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("offline")):
                restored = restore_task_snapshot(profile, manifest)
                self.assertEqual(restored.read_bytes(), lock.read_bytes())
                self.assertEqual(len(CannBenchCatalog(restored, 2).tasks), 2)
                self.assertEqual(restore_task_snapshot(profile, manifest), restored)
            golden = restored.parent / "tasks/level1/op_00/golden.py"
            golden.write_text("changed")
            with self.assertRaisesRegex(LockError, "tree hash mismatch"):
                restore_task_snapshot(profile, manifest)
            self.assertEqual(golden.read_text(), "changed")
            archive.write_bytes(archive.read_bytes() + b"corruption")
            with self.assertRaisesRegex(LockError, "archive hash mismatch"):
                restore_task_snapshot(profile, manifest)

    def test_task_snapshot_rejects_archive_links_before_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "tasks.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                link = tarfile.TarInfo("tasks/escape")
                link.type = tarfile.SYMTYPE
                link.linkname = str(root / "outside")
                bundle.addfile(link)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1, "slug": "official-tasks", "version": "1.1.0",
                "hardware": "910b2", "archive": archive.name,
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "lock_sha256": "unused",
            }))
            profile = make_profile(root, root / "unused", 1)
            with self.assertRaisesRegex(LockError, "unsupported"):
                restore_task_snapshot(profile, manifest)
            self.assertFalse(profile.lock_path.parent.exists())


    def test_workspace_contains_only_one_task_and_proto_aligned_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 2)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 2)
            catalog = CannBenchCatalog(lock, expected_count=2)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "Op00", workspace)
            self.assertEqual(
                sorted(path.name for path in (workspace / "task").iterdir()),
                [
                    "cases.yaml",
                    "desc.md",
                    "direct_launch_example",
                    "golden.py",
                    "knowledge",
                    "manifest.json",
                    "metadata",
                    "proto.yaml",
                    "submission_contract.md",
                ],
            )
            self.assertTrue((workspace / "task" / "direct_launch_example").is_dir())
            self.assertTrue((workspace / "task" / "submission_contract.md").is_file())
            self.assertEqual(
                json.loads((workspace / "task" / "manifest.json").read_text())[
                    "direct_launch_reference"
                ]["path"],
                "direct_launch_example",
            )
            init_text = (
                workspace / "submission" / "cann_bench" / "__init__.py"
            ).read_text(encoding="utf-8")
            self.assertIn("def op_00(x: torch.Tensor, axis: int = 0)", init_text)
            self.assertNotIn("op_01", init_text)
            complete_source(workspace / "submission", task.slug)
            self.assertTrue(validate_source(workspace / "submission", task)["valid"])

    def test_extra_knowledge_is_copied_into_task_and_candidate_only_when_configured(self):
        from control_plane.adapters.cannbench_workspace import WorkspaceFactory
        from control_plane.contracts.candidate import CandidateRequest, INITIAL

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            extra = root / "extra"
            extra.mkdir()
            (extra / "01-search-procedure.md").write_text("# procedure\n", encoding="utf-8")
            (extra / "02-conditional-conv2d.md").write_text("# constraints\n", encoding="utf-8")
            plain = root / "plain"
            prepare_workspace(profile, catalog, "Op00", plain)
            self.assertFalse((plain / "task/knowledge/01-search-procedure.md").exists())
            self.assertNotIn("run-specific entries", (plain / "task/knowledge/README.md").read_text())

            common = root / "common"
            prepare_workspace(profile, catalog, "Op00", common, extra_knowledge_dir=extra)
            factory = WorkspaceFactory(
                root / "candidates", profile, catalog, "Op00", extra_knowledge_dir=extra,
            )
            candidate = factory(CandidateRequest(INITIAL, "", "", memory_recall={}))
            for workspace in (common, candidate):
                knowledge = workspace / "task/knowledge"
                self.assertEqual(
                    (knowledge / "01-search-procedure.md").read_text(encoding="utf-8"),
                    "# procedure\n",
                )
                readme = (knowledge / "README.md").read_text(encoding="utf-8")
                self.assertIn(
                    "Read these run-specific entries before editing: "
                    "01-search-procedure.md, 02-conditional-conv2d.md.",
                    readme,
                )
                listed = json.loads((knowledge / "manifest.json").read_text())["files_sha256"]
                self.assertEqual(
                    listed["01-search-procedure.md"],
                    hashlib.sha256(b"# procedure\n").hexdigest(),
                )
                self.assertEqual(
                    listed["README.md"],
                    hashlib.sha256(readme.encode()).hexdigest(),
                )
            occupied = root / "occupied"
            occupied.mkdir()
            (occupied / "README.md").write_text("# no\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "collides"):
                prepare_workspace(
                    profile, catalog, "Op00", root / "rejected", extra_knowledge_dir=occupied,
                )

    def test_frozen_sdk_material_reaches_task_and_candidate_with_verified_identity(self):
        from scripts.extract_cann_headers import extract
        from control_plane.adapters.cannbench_workspace import WorkspaceFactory
        from control_plane.contracts.candidate import CandidateRequest, INITIAL

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sdk = root / "sdk"
            headers = sdk / "include"
            (headers / "basic_api/interface").mkdir(parents=True)
            interface = headers / "basic_api/interface/workspace.h"
            interface.write_text("// installed SDK declaration\n")
            (headers / "kernel_operator.h").write_text('#include "basic_api/interface/workspace.h"\n')
            (headers / "alias.h").symlink_to("basic_api/interface/workspace.h")
            compiler = sdk / "compiler"
            compiler.write_text("#!/bin/sh\nprintf 'fixture compiler 1\\n'\n")
            compiler.chmod(0o755)
            snapshot = root / "snapshot"
            extract(SimpleNamespace(source=headers, sdk_root=sdk, output=snapshot,
                                    compiler=compiler, sdk_version="fixture-sdk", source_host=None,
                                    version_file=[]))
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = dataclasses.replace(make_profile(root, scaffold.parents[1], 1),
                                          api_reference_manifest=snapshot / "manifest.json")
            catalog = CannBenchCatalog(lock, expected_count=1)
            common = root / "task-workspace"
            prepare_workspace(profile, catalog, "Op00", common)
            factory = WorkspaceFactory(root / "candidates", profile, catalog, "Op00")
            candidate = factory(CandidateRequest(INITIAL, "", "", memory_recall={}))
            source = json.loads((snapshot / "manifest.json").read_text())
            expected = source["files_sha256"]
            for workspace in (common, candidate):
                api = workspace / "task/cann_api"
                self.assertEqual({p.relative_to(api).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in api.rglob("*") if p.is_file()}, expected)
                self.assertFalse(any(p.is_symlink() for p in api.rglob("*")))
                manifest = json.loads((workspace / "task/manifest.json").read_text())["cann_api_reference"]
                self.assertEqual(manifest["snapshot_manifest_sha256"],
                                 hashlib.sha256((snapshot / "manifest.json").read_bytes()).hexdigest())
                self.assertEqual(manifest["source"], source["source"])
            self.assertEqual((common / "task/cann_api_manifest.json").read_bytes(),
                             (candidate / "task/cann_api_manifest.json").read_bytes())

            # A configured stale snapshot must fail before deleting existing work.
            sentinel = candidate / "submission/keep.txt"
            sentinel.write_text("existing candidate")
            captured = snapshot / "headers/basic_api/interface/workspace.h"
            captured.write_text("changed declaration\n")
            with self.assertRaisesRegex(ValueError, "header hash mismatch"):
                prepare_workspace(profile, catalog, "Op00", candidate)
            self.assertEqual(sentinel.read_text(), "existing candidate")
            captured.write_bytes(interface.read_bytes())
            (snapshot / "headers/extra.h").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "file set differs"):
                prepare_workspace(profile, catalog, "Op00", candidate)
            (snapshot / "headers/extra.h").unlink()
            captured.unlink()
            captured.symlink_to(interface)
            with self.assertRaisesRegex(ValueError, "symlinks"):
                prepare_workspace(profile, catalog, "Op00", candidate)
            missing = dataclasses.replace(profile, api_reference_manifest=root / "missing.json")
            with self.assertRaises(FileNotFoundError):
                prepare_workspace(missing, catalog, "Op00", candidate)
            (snapshot / "manifest.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "unsupported"):
                prepare_workspace(profile, catalog, "Op00", candidate)
            source["headers_root"] = "../sdk/include"
            (snapshot / "manifest.json").write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, "unsafe headers_root"):
                prepare_workspace(profile, catalog, "Op00", candidate)
            self.assertEqual(sentinel.read_text(), "existing candidate")

    def test_sdk_capture_rejects_escape_cycles_and_existing_output(self):
        from scripts.extract_cann_headers import collect_headers, extract

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sdk = root / "sdk"
            headers = sdk / "include"
            headers.mkdir(parents=True)
            (headers / "valid.h").write_text("// valid\n")
            outside = root / "outside.h"
            outside.write_text("// outside declared SDK\n")
            link = headers / "link.h"
            link.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "escapes"):
                collect_headers(headers, sdk.resolve())
            link.unlink()
            (headers / "cycle").symlink_to(headers, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "cycle"):
                collect_headers(headers, sdk.resolve())
            (headers / "cycle").unlink()
            (headers / "object.so").write_bytes(b"binary\0")
            with self.assertRaisesRegex(ValueError, "non-text"):
                collect_headers(headers, sdk.resolve())
            existing = root / "snapshot"
            existing.mkdir()
            marker = existing / "preserve.txt"
            marker.write_text("original")
            with self.assertRaises(FileExistsError):
                extract(SimpleNamespace(source=headers, sdk_root=sdk, output=existing))
            self.assertEqual(marker.read_text(), "original")

    def test_cummin_prose_is_corrected_for_agents_without_changing_official_task(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock_path, _ = make_locked_catalog(root / "locked", 1)
            tasks = lock_path.parent / "tasks"
            source = tasks / "level2" / "cummin"
            source.parent.mkdir()
            (tasks / "level1" / "op_00").rename(source)
            prose = "# Cummin\n- 当沿轴存在相等的最小值时，`indices` 保留最先出现的索引位置（与 `torch.cummin` 一致）\n"
            (source / "desc.md").write_text(prose, encoding="utf-8")
            (source / "proto.yaml").write_text(
                (source / "proto.yaml").read_text().replace("op_00", "cummin")
            )
            metadata_path = tasks / "metadata" / "910b2.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["level2"] = {"cummin": metadata.pop("level1")["op_00"]}
            metadata_path.write_text(json.dumps(metadata))
            lock = json.loads(lock_path.read_text())
            lock.update(
                tasks_tree_sha256=_tree_hash(tasks),
                metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            )
            lock_path.write_text(json.dumps(lock))
            catalog = CannBenchCatalog(lock_path, expected_count=1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "cummin", workspace)
            delivered = workspace / "task"
            self.assertIn("最后出现的最小值索引", (delivered / "desc.md").read_text())
            self.assertIn("最后出现的 NaN", (delivered / "desc.md").read_text())
            self.assertIn("[0, 1, 2, 2]", (delivered / "desc.md").read_text())
            self.assertEqual((source / "desc.md").read_text(), prose)
            for name in ["golden.py", "proto.yaml", "cases.yaml"]:
                self.assertEqual(
                    (source / name).read_bytes(), (delivered / name).read_bytes()
                )
            manifest = json.loads((delivered / "manifest.json").read_text())
            self.assertEqual(manifest["task_sha256"], task.task_sha256)
            self.assertEqual(
                manifest["agent_task_sha256"], task_artifact_hash(delivered)
            )
            self.assertNotEqual(manifest["agent_task_sha256"], task.task_sha256)
            correction = manifest["description_correction"]
            self.assertEqual(
                correction["original_sha256"],
                hashlib.sha256((source / "desc.md").read_bytes()).hexdigest(),
            )
            self.assertEqual(
                correction["delivered_sha256"],
                hashlib.sha256((delivered / "desc.md").read_bytes()).hexdigest(),
            )
            verify_lock(lock_path)

    def test_reference_revision_detects_dirty_scaffold(self):
        from cannbench_adapter.workspace import _reference_revision

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository = root / "repo"
            scaffold = repository / "examples" / "direct_launch_example"
            scaffold.mkdir(parents=True)
            (scaffold / "README.md").write_text("scaffold\n", encoding="utf-8")

            def git(*arguments: str) -> None:
                subprocess.run(
                    ["git", "-C", str(repository), *arguments],
                    check=True,
                    capture_output=True,
                )

            git("init", "-q")
            git("config", "user.email", "fixture@example.invalid")
            git("config", "user.name", "fixture")
            git("add", "-A")
            git("commit", "-qm", "scaffold")
            profile = make_profile(root, repository, 1)
            self.assertNotEqual(_reference_revision(profile), "working-tree")
            (scaffold / "README.md").write_text("edited\n", encoding="utf-8")
            self.assertEqual(_reference_revision(profile), "working-tree")
            pinned = dataclasses.replace(
                profile, scaffold_revision="ec136594138ec6a433556781feae35601e75d6aa"
            )
            self.assertEqual(_reference_revision(pinned), pinned.scaffold_revision)

    def test_deterministic_zip_and_sidecar_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "Op00", workspace)
            complete_source(workspace / "submission", task.slug)
            first = package_operator(
                profile, catalog, task.name, workspace / "submission", root / "one.zip"
            )
            second = package_operator(
                profile, catalog, task.name, workspace / "submission", root / "two.zip"
            )
            self.assertEqual(first["zip_sha256"], second["zip_sha256"])
            self.assertTrue(
                validate_zip(root / "one.zip", profile.max_zip_bytes)["valid"]
            )
            manifest = json.loads(
                (root / "one.zip.manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["version"], "1.1.0")
            self.assertEqual(manifest["operators"], ["Op00"])

    def test_static_validation_rejects_proto_default_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "Op00", workspace)
            complete_source(workspace / "submission", task.slug)
            init_path = workspace / "submission" / "cann_bench" / "__init__.py"
            init_path.write_text(
                init_path.read_text(encoding="utf-8").replace(
                    "axis: int = 0", "axis: int = 1"
                ),
                encoding="utf-8",
            )
            result = validate_source(workspace / "submission", task)
            self.assertFalse(result["valid"])
            self.assertTrue(
                any("does not match proto" in item for item in result["errors"])
            )

    def test_merge_combines_operator_directories_and_public_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 2)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 2)
            catalog = CannBenchCatalog(lock, expected_count=2)
            sources = {}
            for name in ("Op00", "Op01"):
                workspace = root / name
                task = prepare_workspace(profile, catalog, name, workspace)
                complete_source(workspace / "submission", task.slug)
                sources[name] = workspace / "submission"
            tasks = merge_operator_sources(profile, catalog, sources, root / "merged")
            self.assertEqual(len(tasks), 2)
            api = (root / "merged" / "cann_bench" / "__init__.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("def op_00", api)
            self.assertIn("def op_01", api)
            first = build_zip(
                root / "merged", root / "merged-one.zip", profile.max_zip_bytes
            )
            second = build_zip(
                root / "merged", root / "merged-two.zip", profile.max_zip_bytes
            )
            self.assertEqual(first["zip_sha256"], second["zip_sha256"])

    def test_official_report_fixture_controls_success_and_score(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            task = CannBenchCatalog(lock, expected_count=1).get("Op00")
            common = {
                "framework_version": "1.1.0",
                "tasks_version": "1.1.0",
                "total_operators": 1,
                "total_cases": 1,
                "passed_cases": 1,
                "failed_cases": 0,
                "operators": [
                    {
                        "operator": "Op00",
                        "compilation_error": None,
                        "subprocess_failure_reason": None,
                        "cases": [
                            {
                                "case_id": i,
                                "status": "success",
                                "accuracy": {"passed": True},
                                "elapsed_us": 10,
                                "baseline_perf_us": 20,
                            }
                            for i in (1,)
                        ],
                    }
                ],
            }
            for stage, performance in (
                ("correctness", False),
                ("performance", True),
                ("final", True),
            ):
                payload = {
                    **common,
                    "result_stage": stage,
                    "contains_performance": performance,
                    "overall_score": 87.5 if stage == "final" else None,
                }
                (root / f"cann_{stage}_eval_fixture.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
            result = parse_official_reports(root, task)
            self.assertTrue(result["official_evaluation_completed"])
            self.assertTrue(result["compile_success"])
            self.assertTrue(result["correctness_passed"])
            self.assertTrue(result["final_passed"])
            self.assertEqual(result["score"], 87.5)

    def test_cummin_formal_pass_requires_executed_index_contract(self):
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            task = replace(
                CannBenchCatalog(lock, expected_count=1).get("Op00"),
                slug="cummin",
                name="Cummin",
                case_count=1,
            )
            checks = {
                name: {"status": "passed"}
                for name in ("structure", "range", "gather", "prefix", "reference")
            }
            checks["elementwise"] = {"status": "skipped"}
            for recorded in ({}, checks):
                case = {
                    "case_id": "cummin_1",
                    "status": "success",
                    "elapsed_us": 10,
                    "baseline_perf_us": 20,
                    "accuracy": {
                        "passed": True,
                        "output_results": [
                            {"name": "values", "passed": True},
                            {"name": "indices", "passed": True, "checks": recorded},
                        ],
                    },
                }
                common = {
                    "total_cases": 1,
                    "passed_cases": 1,
                    "failed_cases": 0,
                    "operators": [{"operator": "Cummin", "cases": [case]}],
                }
                for stage in ("correctness", "performance", "final"):
                    payload = {
                        **common,
                        "result_stage": stage,
                        "contains_performance": stage != "correctness",
                        "overall_score": 99,
                    }
                    (root / f"cann_{stage}_eval_fixture.json").write_text(
                        json.dumps(payload)
                    )
                result = parse_official_reports(root, task)
                if recorded:
                    self.assertTrue(result["final_passed"])
                    self.assertEqual(
                        result["correctness_contract"], "cummin-indices-v1"
                    )
                    partial = parse_official_reports(root, replace(task, case_count=2))
                    self.assertIsNone(partial["correctness_passed"])
                    self.assertFalse(partial["final_passed"])
                else:
                    self.assertIsNone(result["correctness_passed"])
                    self.assertFalse(result["final_passed"])
                    self.assertEqual(result["status"], "official_report_incomplete")
                    self.assertIsNone(result["score"])

    def test_legacy_cummin_success_is_not_reused_as_repaired_evidence(self):
        from control_plane.services.evaluation import EvaluationService

        with tempfile.TemporaryDirectory() as temp:
            evaluator = EvaluationService("Cummin", None, None, 0, Path(temp))
            result = {"correctness_passed": True, "passed_cases": 20, "total_cases": 20}
            evaluator.raw_results["digest"] = result
            self.assertIsNone(evaluator.load_raw_result("digest"))
            result["correctness_contract"] = "cummin-indices-v1"
            self.assertIs(evaluator.load_raw_result("digest"), result)

    def test_candidate_so_import_failure_vs_environment_load_error(self):
        from control_plane.adapters.cannbench_evidence import map_adapter_result
        from control_plane.contracts.evidence import COMPILE_ERROR, INFRASTRUCTURE_ERROR

        with self.subTest(case="undefined_symbol_import_failure"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root / "locked", 1)
                task = CannBenchCatalog(lock, expected_count=1).get("Op00")
                (root / "stderr.log").write_text(
                    "Traceback (most recent call last):\n"
                    '  File "/tmp/eval/.runtime-x/python-abc/lib/python3.11/site-packages/cann_bench/__init__.py", line 11, in <module>\n'
                    "    from . import _C\n"
                    "ImportError: "
                    "/tmp/eval/.runtime-x/python-abc/lib/python3.11/site-packages/cann_bench/_C.abi3.so: "
                    "undefined symbol: cummin_float\n"
                    "ImportError: Cannot import cann_bench._C; build and install this submission first.\n",
                    encoding="utf-8",
                )
                result = parse_official_reports(root, task)
                self.assertEqual(result["status"], "official_compile_failed")
                self.assertIs(result["compile_success"], False)
                self.assertIs(result["performance_completed"], False)
                self.assertIs(result["final_passed"], False)
                self.assertIsNone(result["correctness_passed"])
                self.assertIn("undefined symbol: cummin_float", result["compilation_error"])
                mapped = map_adapter_result(result)
                self.assertEqual(mapped.status, COMPILE_ERROR)
                self.assertIs(mapped.infrastructure, False)
        with self.subTest(case="missing_cann_bench_module"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root / "locked", 1)
                task = CannBenchCatalog(lock, expected_count=1).get("Op00")
                (root / "stderr.log").write_text(
                    "ModuleNotFoundError: No module named 'cann_bench'\n",
                    encoding="utf-8",
                )
                result = parse_official_reports(root, task)
                self.assertEqual(result["status"], "official_compile_failed")
                self.assertIs(result["compile_success"], False)
                self.assertIn("No module named 'cann_bench'", result["compilation_error"])
        with self.subTest(case="environment_load_error"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root / "locked", 1)
                task = CannBenchCatalog(lock, expected_count=1).get("Op00")
                (root / "stderr.log").write_text(
                    "ImportError: "
                    "/tmp/eval/.runtime-x/python-abc/lib/python3.11/site-packages/cann_bench/_C.abi3.so: "
                    "cannot open shared object file: Permission denied\n"
                    "ImportError: Cannot import cann_bench._C; build and install this submission first.\n",
                    encoding="utf-8",
                )
                result = parse_official_reports(root, task)
                self.assertEqual(result["status"], "official_report_incomplete")
                self.assertIsNone(result["compile_success"])
                mapped = map_adapter_result(result)
                self.assertEqual(mapped.status, INFRASTRUCTURE_ERROR)
                self.assertIs(mapped.infrastructure, True)
        for label, stderr_text in (
            ("missing_torch", "ModuleNotFoundError: No module named 'torch'\n"),
            (
                "wrapped_missing_torch",
                "ImportError: 无法导入 cann_bench 模块: No module named 'torch'，且 torch.ops.cann_bench 中无算子\n",
            ),
            (
                "device_runtime_err99999",
                "[ERROR] ERR99999 UNKNOWN application exception\nRuntimeError: NPU device init failed\n",
            ),
            (
                "docker_runtime_error",
                "docker: Error response from daemon: OCI runtime create failed for cann_bench\n",
            ),
            ("empty_logs", ""),
        ):
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    lock, _ = make_locked_catalog(root / "locked", 1)
                    task = CannBenchCatalog(lock, expected_count=1).get("Op00")
                    if stderr_text:
                        (root / "stderr.log").write_text(stderr_text, encoding="utf-8")
                    result = parse_official_reports(root, task)
                    self.assertEqual(result["status"], "official_report_incomplete")
                    self.assertIsNone(result["compile_success"])
                    mapped = map_adapter_result(result)
                    self.assertEqual(mapped.status, INFRASTRUCTURE_ERROR)
                    self.assertIs(mapped.infrastructure, True)

    def test_evaluate_submission_non_staged_undefined_symbol_is_compile_failed(self):
        from control_plane.adapters.cannbench_evidence import map_adapter_result
        from control_plane.contracts.evidence import COMPILE_ERROR

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "Op00", workspace)
            complete_source(workspace / "submission", task.slug)
            reports = root / "reports"
            reports.mkdir()

            def fake_run(command, **_kwargs):
                return subprocess.CompletedProcess(
                    command,
                    1,
                    "[WARN] cann_bench 导入失败: /tmp/site-packages/cann_bench/_C.abi3.so: undefined symbol: _Z3foov\n",
                    "ImportError: 无法导入 cann_bench 模块: /tmp/site-packages/cann_bench/_C.abi3.so: undefined symbol: _Z3foov，且 torch.ops.cann_bench 中无算子\n",
                )

            with (
                mock.patch(
                    "cannbench_adapter.evaluator.probe_runtime",
                    return_value={"available": True, "reason": None},
                ),
                mock.patch(
                    "cannbench_adapter.evaluator.run_bounded", side_effect=fake_run
                ),
            ):
                result = evaluate_submission(
                    profile,
                    catalog,
                    task.name,
                    workspace / "submission",
                    reports,
                    execute=True,
                )
            self.assertEqual(result["status"], "official_compile_failed")
            self.assertIs(result["compile_success"], False)
            self.assertIs(result["final_passed"], False)
            self.assertIn("undefined symbol: _Z3foov", result["compilation_error"])
            mapped = map_adapter_result(result)
            self.assertEqual(mapped.status, COMPILE_ERROR)
            self.assertIs(mapped.infrastructure, False)


    def test_runtime_unavailable_never_fabricates_flags_or_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "Op00", workspace)
            complete_source(workspace / "submission", task.slug)
            with mock.patch(
                "cannbench_adapter.evaluator.shutil.which", return_value=None
            ):
                result = evaluate_submission(
                    profile,
                    catalog,
                    task.name,
                    workspace / "submission",
                    root / "reports",
                    execute=True,
                )
            self.assertEqual(result["status"], "runtime_unavailable")
            for key in (
                "compile_success",
                "correctness_passed",
                "performance_completed",
                "final_passed",
                "score",
            ):
                self.assertIsNone(result[key])

    def test_evaluation_isolates_reports_and_binds_device(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 1)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 1)
            catalog = CannBenchCatalog(lock, expected_count=1)
            workspace = root / "workspace"
            task = prepare_workspace(profile, catalog, "Op00", workspace)
            complete_source(workspace / "submission", task.slug)
            reports = root / "reports"
            reports.mkdir()
            stale = {
                "result_stage": "final",
                "contains_performance": True,
                "overall_score": 99,
                "total_cases": 2,
                "passed_cases": 2,
                "failed_cases": 0,
                "operators": [{"operator": "Op00", "compilation_error": None}],
            }
            (reports / "stale_final.json").write_text(
                json.dumps(stale), encoding="utf-8"
            )
            captured = {}

            def fake_run(command, **kwargs):
                captured.update(kwargs["env"])
                current = Path(kwargs["env"]["REPORTS"])
                payload = {"result_stage": "compile_failed"}
                (current / "compile_failed.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
                return subprocess.CompletedProcess(command, 1, "", "compile failed")

            with (
                mock.patch(
                    "cannbench_adapter.evaluator.probe_runtime",
                    return_value={"available": True, "reason": None},
                ),
                mock.patch(
                    "cannbench_adapter.evaluator.run_bounded", side_effect=fake_run
                ),
            ):
                result = evaluate_submission(
                    profile,
                    catalog,
                    task.name,
                    workspace / "submission",
                    reports,
                    execute=True,
                    device=3,
                )
            self.assertEqual(captured["ASCEND_RT_VISIBLE_DEVICES"], "3")
            self.assertFalse(result["final_passed"])
            self.assertEqual(result["status"], "official_compile_failed")
            self.assertIn("runs", result["evaluation_run_dir"])

    def test_launcher_commands_pin_wrapper_flags_and_task_tree(self):
        with self.subTest(case="docker_wrapper_arguments"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root / "locked", 1)
                scaffold = make_scaffold(root)
                profile = make_profile(root, scaffold.parents[1], 1)
                task = CannBenchCatalog(lock, expected_count=1).get("Op00")
                command = build_launcher_command(profile, task, root / "snapshot")
                self.assertIn("--staged", command)
                # The launcher forwards the profiler verbosity to the inner
                # staged_eval so the analyst reports carry hardware counters.
                operator_index = command.index("--operator")
                self.assertEqual(
                    command[operator_index : operator_index + 4],
                    ["--operator", "Op00", "--profiler-level", PROFILER_LEVEL],
                )
                self.assertNotIn("--selected-operators", command)
        with self.subTest(case="host_task_tree_is_absolute"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root / "locked", 1)
                scaffold = make_scaffold(root)
                profile = dataclasses.replace(
                    make_profile(root, scaffold.parents[1], 1),
                    runtime_backend=HOST_RUNTIME_BACKEND,
                )
                task = CannBenchCatalog(lock, expected_count=1).get("Op00")
                command = build_launcher_command(profile, task, root / "snapshot")
                self.assertIn("--task-dir", command)
                # The host harness has no container mount, so the launcher must
                # hand it the lock's absolute tasks root, not the checkout's.
                self.assertEqual(
                    command[command.index("--task-dir") + 1], str(task.tasks_root)
                )
        with self.subTest(case="docker_task_tree_is_container_path"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                lock, _ = make_locked_catalog(root / "locked", 1)
                scaffold = make_scaffold(root)
                profile = make_profile(root, scaffold.parents[1], 1)
                task = CannBenchCatalog(lock, expected_count=1).get("Op00")
                command = build_launcher_command(profile, task, root / "snapshot")
                # The container mount pins the locked task tree at the in-repo
                # "tasks" path; both backends name it explicitly.
                self.assertEqual(command[command.index("--task-dir") + 1], "tasks")

    def test_batch_skip_requires_formal_official_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            result = Path(temp) / "result.json"
            base = {
                "official_evaluation_completed": True,
                "compile_success": True,
                "correctness_passed": True,
                "final_passed": True,
            }
            result.write_text(json.dumps(base), encoding="utf-8")
            self.assertTrue(_formally_passed(result))
            self.assertFalse(_formally_passed(result, require_performance_history=True))
            self.assertFalse(_completed(result, require_performance_history=True))

            history = Path(temp) / "performance-history"
            history.mkdir()
            (history / "performance_history.jsonl").write_text("{}\n", encoding="utf-8")
            tracked = {
                **base,
                "performance_history_dir": str(history),
                "performance_history": {"unique_candidates": 1, "measurements": 1},
            }
            result.write_text(json.dumps(tracked), encoding="utf-8")
            self.assertTrue(_formally_passed(result, require_performance_history=True))
            self.assertTrue(_completed(result, require_performance_history=True))

            for key in base:
                failed = {**base, key: None}
                result.write_text(json.dumps(failed), encoding="utf-8")
                self.assertFalse(_formally_passed(result), key)

    def test_only_terminal_api_errors_are_agent_infrastructure_failures(self):
        config = {
            "infrastructure_failure_policy": {
                "terminal_reasons": ["api_error"],
                "http_statuses": [429, 500, 502, 503],
            }
        }
        ordinary_error = {
            "claude_is_error": True,
            "claude_stop_reason": "max_tokens",
            "terminal_reason": "completed",
            "claude_api_error_status": None,
        }
        self.assertFalse(infrastructure_failure(config, False, ordinary_error))
        self.assertFalse(infrastructure_failure(config, True, ordinary_error))
        self.assertTrue(
            infrastructure_failure(
                config, False, {**ordinary_error, "terminal_reason": "api_error"}
            )
        )
        self.assertTrue(
            infrastructure_failure(
                config, False, {**ordinary_error, "claude_api_error_status": 502}
            )
        )

    def test_max_output_tokens_is_an_operator_failure_not_infrastructure(self):
        config = {
            "infrastructure_failure_policy": {
                "terminal_reasons": ["api_error"],
                "http_statuses": [429, 500, 502, 503],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            rows = [
                {
                    "type": "assistant",
                    "session_id": "s1",
                    "is_api_error_message": True,
                    "error": "max_output_tokens",
                    "message": {"content": []},
                },
                {
                    "type": "result",
                    "session_id": "s1",
                    "is_error": True,
                    "terminal_reason": "api_error",
                    "result": "API Error: Claude's response exceeded the 32000 output token maximum.",
                    "usage": {},
                },
            ]
            trace.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            metrics = parse_stream(trace)

        self.assertEqual(metrics["claude_error_type"], "max_output_tokens")
        self.assertFalse(infrastructure_failure(config, False, metrics))
        self.assertFalse(
            infrastructure_failure(
                config,
                False,
                {
                    **metrics,
                    "claude_error_type": None,
                    "claude_result": "API Error: response exceeded the 32000 output token maximum",
                },
            )
        )


class ProfilerRuntimeSelectionTests(unittest.TestCase):
    """`cannbench.runtime.profiler_backend`/`profiler_transport` pick the profiler transport."""

    def _profile(self, profiler_backend=None, profiler_transport=None):
        profile = make_profile(Path("/tmp/state"), Path("/tmp/cann-bench"), 1)
        if profiler_backend is None and profiler_transport is None:
            return profile
        return dataclasses.replace(
            profile,
            profiler_backend=profiler_backend or profile.profiler_backend,
            profiler_transport=profiler_transport,
        )

    def test_profiler_transport_selection_matrix(self):
        with self.subTest(case="default_backend_is_docker"):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ASCEND_EXP_PROFILER_RUNTIME", None)
                self.assertEqual(self._profile().effective_profiler_transport, "docker")
        with self.subTest(case="host_backend"):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ASCEND_EXP_PROFILER_RUNTIME", None)
                runtime = self._profile(HOST_RUNTIME_BACKEND).effective_profiler_transport
            self.assertEqual(runtime, "host")
        with self.subTest(case="explicit_transport_overrides_backend"):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ASCEND_EXP_PROFILER_RUNTIME", None)
                runtime = self._profile(
                    profiler_transport="slurm"
                ).effective_profiler_transport
            self.assertEqual(runtime, "slurm")
        with self.subTest(case="job_env_pin_wins_over_config"):
            with mock.patch.dict(
                os.environ, {"ASCEND_EXP_PROFILER_RUNTIME": "slurm"}, clear=False
            ):
                runtime = self._profile(
                    HOST_RUNTIME_BACKEND, profiler_transport="host"
                ).effective_profiler_transport
            self.assertEqual(runtime, "slurm")
        with self.subTest(case="job_env_pin_must_name_a_transport"):
            with mock.patch.dict(
                os.environ,
                {"ASCEND_EXP_PROFILER_RUNTIME": "host_staged_profile"},
                clear=False,
            ):
                with self.assertRaises(ValueError):
                    _ = self._profile().effective_profiler_transport

    def test_load_profile_reads_the_configured_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "experiment.json"
            config.write_text(
                json.dumps(
                    {
                        "cannbench": {
                            "benchmark": {
                                "slug": "official-tasks",
                                "version": "1.1.2",
                                "expected_operators": 53,
                                "expected_cases": 1060,
                                "release_api": "https://example.invalid/api",
                                "reference_url": "https://example.invalid/ref",
                            },
                            "hardware": "910b2",
                            "repository": "../cann-bench",
                            "state_root": "cannbench_state",
                            "scaffold": "examples/direct_launch_example",
                            "packaging": {"max_zip_bytes": 1024},
                            "runtime": {
                                "backend": "host_staged_eval",
                                "docker_image": "eval:1",
                                "profiler_backend": "official_docker_staged_eval",
                                "profiler_transport": "slurm",
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            data = json.loads(config.read_text())
            data["cannbench"]["runtime"]["evaluation_timeout_seconds"] = 3600
            data["cannbench"]["runtime"]["correctness_process_timeout_seconds"] = 240
            data["cannbench"]["runtime"]["performance_process_timeout_seconds"] = 480
            data["cannbench"]["runtime"]["termination_reserve_seconds"] = 20
            data["cannbench"]["api_reference_manifest"] = "snapshots/sdk/manifest.json"
            config.write_text(json.dumps(data))
            profile = load_profile(config)
            self.assertEqual(profile.evaluation_timeout_seconds, 3600)
            self.assertEqual(profile.correctness_process_timeout_seconds, 240)
            self.assertEqual(profile.performance_process_timeout_seconds, 480)
            self.assertEqual(profile.termination_reserve_seconds, 20)
            self.assertEqual(profile.api_reference_manifest, ROOT / "snapshots/sdk/manifest.json")
        self.assertEqual(profile.runtime_backend, HOST_RUNTIME_BACKEND)
        self.assertEqual(profile.profiler_backend, DOCKER_RUNTIME_BACKEND)
        self.assertEqual(profile.effective_profiler_transport, "slurm")

    def test_load_profile_rejects_a_misspelled_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "experiment.json"
            config.write_text(
                json.dumps(
                    {
                        "cannbench": {
                            "benchmark": {
                                "slug": "official-tasks",
                                "version": "1.1.2",
                                "expected_operators": 53,
                                "expected_cases": 1060,
                                "release_api": "https://example.invalid/api",
                                "reference_url": "https://example.invalid/ref",
                            },
                            "hardware": "910b2",
                            "repository": "../cann-bench",
                            "state_root": "cannbench_state",
                            "scaffold": "examples/direct_launch_example",
                            "packaging": {"max_zip_bytes": 1024},
                            "runtime": {
                                "backend": "host_staged_eval",
                                "docker_image": "eval:1",
                                "profiler_backend": "host_staged_profile",
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_profile(config)


class MCPChildEnvironmentTests(unittest.TestCase):
    def test_job_env_pins_propagate_to_children(self):
        # The profiler MCP child is gone (collection is controller-internal), so
        # only the remaining evaluation/probe runtime pins reach MCP children.
        with self.subTest(case="probe_launcher_pin"):
            pinned = {
                "ASCEND_EXP_PROBE_LAUNCHER": "/opt/probe/run.sh",
                "ASCEND_EXP_PROFILER_RUNTIME": "slurm",
            }
            with mock.patch.dict(os.environ, pinned, clear=False):
                environment = mcp_child_environment()
            self.assertEqual(environment["ASCEND_EXP_PROBE_LAUNCHER"], "/opt/probe/run.sh")
            self.assertNotIn("ASCEND_EXP_PROFILER_RUNTIME", environment)
        with self.subTest(case="evaluation_launcher_overrides"):
            pinned = {
                "ASCEND_EXP_EVAL_LAUNCHER": "/opt/run.sh",
                "ASCEND_EXP_EVAL_PYTHON": "/opt/venv/bin/python",
                "ASCEND_EXP_CANN_BENCH_REPO": "/opt/cann-bench",
                "LD_LIBRARY_PATH": "/opt/driver/lib64:/opt/cann/lib64",
            }
            with mock.patch.dict(os.environ, pinned, clear=False):
                environment = mcp_child_environment()
            for name, value in pinned.items():
                self.assertEqual(environment[name], value)
            self.assertNotIn("ASCEND_EXP_PROFILER_RUNTIME", environment)


class ExportRunsAndFallbackMergeTests(unittest.TestCase):
    def test_export_runs_and_merge_allow_fallback(self):
        import contextlib
        import io
        import shutil
        from types import SimpleNamespace
        from cannbench_adapter.source_archive import pack_source
        from control_plane.persistence.source_store import SourceStore
        from scripts.cannbench import command_export_runs, command_merge

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, _ = make_locked_catalog(root / "locked", 4)
            scaffold = make_scaffold(root)
            profile = make_profile(root, scaffold.parents[1], 4)
            cfg_path = root / "profile.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "cannbench": {
                            "benchmark": {
                                "slug": profile.slug,
                                "version": profile.version,
                                "expected_operators": 4,
                                "expected_cases": 4,
                                "release_api": "https://example.invalid/api",
                                "reference_url": "https://example.invalid/ref",
                            },
                            "hardware": profile.hardware,
                            "repository": str(scaffold.parents[1]),
                            "state_root": str(root / "state"),
                            "scaffold": profile.scaffold,
                            "packaging": {"max_zip_bytes": profile.max_zip_bytes},
                            "runtime": {
                                "backend": "host_staged_eval",
                                "docker_image": "eval:1",
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            catalog = CannBenchCatalog(lock, expected_count=4)
            runs_root = root / "runs"
            runs_root.mkdir()

            def build_src(op_name: str, marker: str) -> bytes:
                ws = root / f"stage_{op_name}"
                task = prepare_workspace(profile, catalog, op_name, ws)
                complete_source(ws / "submission", task.slug)
                kpath = ws / "submission" / "csrc" / "ops" / task.slug / "op_kernel" / f"{task.slug}_kernel.cpp"
                kpath.write_text(f"// {marker}\n" + kpath.read_text(encoding="utf-8"), encoding="utf-8")
                return pack_source(ws / "submission")

            # Op00: 20/20 SUCCESS via best_score_source_sha256
            src0 = build_src("Op00", "op00_v2")
            sha0 = SourceStore(runs_root / "run_op00" / "sources").put(src0)
            (runs_root / "run_op00" / "result.json").write_text(
                json.dumps(
                    {
                        "operator": "Op00",
                        "final_passed": True,
                        "compile_success": True,
                        "correctness_passed": True,
                        "score": 81.2,
                        "mcts_report": {
                            "best_node_id": "node-000001",
                            "best_source_sha256": sha0,
                            "best_score_node_id": "node-000002",
                            "best_score_source_sha256": sha0,
                            "best_overall_score": 81.2,
                            "best_speedup": 1.35,
                        },
                        "final_evaluation": {
                            "passed_cases": 20,
                            "total_cases": 20,
                            "overall_score": 81.2,
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Op01: partial/fallback (12/20 compiled)
            src1 = build_src("Op01", "op01_partial")
            sha1 = SourceStore(runs_root / "run_op01" / "sources").put(src1)
            (runs_root / "run_op01" / "result.json").write_text(
                json.dumps(
                    {
                        "operator": "Op01",
                        "final_passed": False,
                        "compile_success": True,
                        "correctness_passed": False,
                        "mcts_report": {
                            "best_fallback_node_id": "node-000004",
                            "best_fallback_source_sha256": sha1,
                            "best_fallback_passed_cases": 12,
                            "best_fallback_compile_success": True,
                        },
                        "final_evaluation": {"passed_cases": 12, "total_cases": 20, "score": 15.0},
                    }
                ),
                encoding="utf-8",
            )

            # Op02: compile-only (0/20 compiled) via workspace/submission fallback
            build_src("Op02", "op02_compile")
            ws02 = runs_root / "run_op02" / "workspace" / "submission"
            shutil.copytree(root / "stage_Op02" / "submission", ws02)
            (runs_root / "run_op02" / "result.json").write_text(
                json.dumps(
                    {
                        "operator": "Op02",
                        "final_passed": False,
                        "compile_success": True,
                        "correctness_passed": False,
                        "mcts_report": {
                            "best_fallback_node_id": "node-000001",
                            "best_fallback_source_sha256": "",
                            "best_fallback_passed_cases": 0,
                            "best_fallback_compile_success": True,
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Op03: uncompilable -> skipped/missing
            (runs_root / "run_op03").mkdir()
            (runs_root / "run_op03" / "result.json").write_text(
                json.dumps(
                    {
                        "operator": "Op03",
                        "final_passed": False,
                        "compile_success": False,
                        "correctness_passed": False,
                        "mcts_report": {},
                    }
                ),
                encoding="utf-8",
            )

            export_dir = root / "export_strict"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = command_export_runs(
                    SimpleNamespace(
                        profile=cfg_path,
                        lock=lock,
                        export_dir=export_dir,
                        runs_root=[runs_root],
                        run_dir=[],
                        allow_fallback=False,
                        summary=None,
                        json=False,
                    )
                )
            self.assertEqual(rc, 0)
            strict_out = buf.getvalue()
            self.assertIn("20/20=1", strict_out)
            self.assertIn("partial/fallback=1", strict_out)
            self.assertIn("compile-only=1", strict_out)
            self.assertIn("skipped/missing=1", strict_out)
            strict_summary = json.loads((export_dir / "export_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(strict_summary["counts"]["exported"], 1)

            export_fb = root / "export_fb"
            buf_fb = io.StringIO()
            with contextlib.redirect_stdout(buf_fb):
                rc_fb = command_export_runs(
                    SimpleNamespace(
                        profile=cfg_path,
                        lock=lock,
                        export_dir=export_fb,
                        runs_root=[runs_root],
                        run_dir=[],
                        allow_fallback=True,
                        summary=None,
                        json=False,
                    )
                )
            self.assertEqual(rc_fb, 0)
            fb_summary = json.loads((export_fb / "export_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(fb_summary["counts"]["exported"], 3)
            self.assertEqual(fb_summary["counts"]["valid"], 3)

            # Merge strict must fail because Op01/Op02/Op03 did not formally pass.
            with self.assertRaises(ValueError):
                command_merge(
                    SimpleNamespace(
                        profile=cfg_path,
                        lock=lock,
                        paths=[root / "merged_fail", root / "fail.zip"],
                        export_summary=export_fb / "export_summary.json",
                        allow_fallback=False,
                    )
                )

            # Merge with --allow-fallback produces valid zip with 3 ops and skips Op03.
            merge_out = io.StringIO()
            with contextlib.redirect_stdout(merge_out):
                rc_merge = command_merge(
                    SimpleNamespace(
                        profile=cfg_path,
                        lock=lock,
                        paths=[root / "merged_ok", root / "ok.zip"],
                        export_summary=export_fb / "export_summary.json",
                        allow_fallback=True,
                    )
                )
            self.assertEqual(rc_merge, 0)
            merged_payload = json.loads(merge_out.getvalue())
            self.assertEqual(merged_payload["included_count"], 3)
            self.assertTrue(merged_payload["zip_validation"]["valid"])
            self.assertEqual([row["operator"] for row in merged_payload["skipped_operators"]], ["Op03"])


class RunCannBenchConditionsTests(unittest.TestCase):
    def test_tiered_budgets_and_split_config_generation(self):
        import contextlib
        import io
        import sys
        from types import SimpleNamespace
        from scripts import run_cannbench_conditions as rcc

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base_cfg = json.loads(
                (Path(rcc.ROOT) / "control_plane" / "config" / "experiment.json.example").read_text(
                    encoding="utf-8"
                )
            )
            cfg_path = root / "base.json"
            cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")

            split_path = root / "split.json"
            split_path.write_text(
                json.dumps({"train": ["level1/op_00"], "test": ["level4/op_01"]}),
                encoding="utf-8",
            )
            fake_catalog = SimpleNamespace(
                tasks=[
                    SimpleNamespace(name="Op00", slug="op_00", level="level1", rel_path="level1/op_00"),
                    SimpleNamespace(name="Op01", slug="op_01", level="level4", rel_path="level4/op_01"),
                ],
                get=lambda k: SimpleNamespace(name="Op00", slug="op_00", level="level1", rel_path="level1/op_00")
                if "op_00" in k.lower()
                else SimpleNamespace(name="Op01", slug="op_01", level="level4", rel_path="level4/op_01"),
            )
            train_tasks = rcc.resolve_tasks(fake_catalog, operators=None, split="train", split_path=split_path)
            test_tasks = rcc.resolve_tasks(fake_catalog, operators=None, split="test", split_path=split_path)
            self.assertEqual([t.slug for t in train_tasks], ["op_00"])
            self.assertEqual([t.slug for t in test_tasks], ["op_01"])

            level_dir = root / "level_configs"
            level_paths = rcc.materialize_level_configs(
                cfg_path,
                {"level1": 9000, "level2": 14400, "level3": 21600, "level4": 25200},
                output_dir=level_dir,
            )
            self.assertEqual(
                json.loads(level_paths["level1"].read_text(encoding="utf-8"))["run_budget_seconds"],
                9000,
            )
            self.assertEqual(
                json.loads(level_paths["level4"].read_text(encoding="utf-8"))["run_budget_seconds"],
                25200,
            )

            recorded_commands: list[list[str]] = []

            def fake_run(cmd, **_kwargs):
                recorded_commands.append(list(cmd))
                return SimpleNamespace(returncode=0)

            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(base_cfg), encoding="utf-8")
            fake_profile = SimpleNamespace(lock_path=root / "lock.json", expected_operators=2)

            with (
                mock.patch.object(sys, "argv", [
                    "run_cannbench_conditions.py",
                    "--conditions", "full",
                    "--devices", "0",
                    "--split", "test",
                    "--tiered-budgets",
                    "--config", str(cfg_path),
                    "--profile", str(profile_path),
                    "--rerun",
                ]),
                mock.patch.object(rcc, "SPLIT", split_path),
                mock.patch.object(rcc, "ROOT", root),
                mock.patch.object(rcc, "load_profile", return_value=fake_profile),
                mock.patch.object(rcc, "CannBenchCatalog", return_value=fake_catalog),
                mock.patch.object(rcc.subprocess, "run", side_effect=fake_run),
            ):
                out_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf):
                    rc = rcc.main()
            self.assertEqual(rc, 0)
            self.assertEqual(len(recorded_commands), 1)
            cmd = recorded_commands[0]
            self.assertEqual(cmd[cmd.index("--profile") + 1], str(profile_path))
            self.assertEqual(
                cmd[cmd.index("--config") + 1],
                str(root / "artifacts" / "cannbench" / "level_configs" / "level4.json"),
            )
            self.assertIn("run_budget_seconds=25200", out_buf.getvalue())

            # --split and --operators are mutually exclusive
            with (
                mock.patch.object(sys, "argv", [
                    "run_cannbench_conditions.py",
                    "--split", "train",
                    "--operators", "Op00",
                ]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                rcc.main()


if __name__ == "__main__":
    unittest.main()
