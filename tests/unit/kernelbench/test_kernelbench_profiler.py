from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
RUN_ID = "20260810T120000Z-deadbeef"


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_ready_build(root: Path, workspace: Path, op: str = "softplus") -> Path:
    from kernelbench_eval.services.profiler import _profile_root

    source = "project_json_src = '[]'\nhost_tiling_src = 'x'\nhost_operator_src = 'x'\nkernel_src = 'x'\npython_bind_src = 'x'\nmodel_src = 'x'\n"
    (workspace / "submission").mkdir(parents=True)
    (workspace / "submission" / "operator.txt").write_text(source, encoding="utf-8")
    build = _profile_root(root, op) / "builds" / RUN_ID
    runtime = build / "build" / op
    (runtime / "pybind").mkdir(parents=True)
    (runtime / "install" / "vendors" / "demo" / "op_api" / "lib").mkdir(parents=True)
    (runtime / "model_impl.py").write_text("# model\n", encoding="utf-8")
    (runtime / "pybind" / "custom_ops_lib.so").write_bytes(b"pybind")
    (
        runtime / "install" / "vendors" / "demo" / "op_api" / "lib" / "libdemo.so"
    ).write_bytes(b"opp")
    (build / "operator.txt").write_text(source, encoding="utf-8")
    (build / "eval_manifest.yaml").write_text(
        "version: 1\ncases: []\n", encoding="utf-8"
    )
    entries = []
    digest = hashlib.sha256()
    for path in sorted(path for path in runtime.rglob("*") if path.is_file()):
        relative = path.relative_to(runtime).as_posix()
        value = digest_file(path)
        entries.append({"path": relative, "sha256": value})
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(value.encode())
        digest.update(b"\n")
    identity = {
        "operator_txt_sha256": digest_file(build / "operator.txt"),
        "eval_manifest_sha256": digest_file(build / "eval_manifest.yaml"),
        "build_artifact_sha256": digest.hexdigest(),
        "immutable_identity_sha256": "identity",
        "toolchain": {"device": 0, "cann_version": "8.3.RC2"},
    }
    payload = {
        "schema_version": 1,
        "status": "ready",
        "build_id": RUN_ID,
        "operator": op,
        "identity": identity,
        "artifacts": {
            "build_dir": f"build/{op}",
            "runtime_env": {},
            "critical_files": entries,
        },
        "correctness_passed_cases": [
            {"case_number": 1, "case_id": "small", "gen_time_us": 4.0},
            {"case_number": 2, "case_id": "large", "gen_time_us": 9.0},
        ],
    }
    (build / "build_manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return build


class KernelbenchProfilerTests(unittest.TestCase):
    def test_normalize_case_ids_has_strict_bounds_and_uniqueness(self):
        from kernelbench_eval.services.profiler import normalize_case_ids

        self.assertEqual(normalize_case_ids([3, 1]), [3, 1])
        with self.assertRaises(ValueError):
            normalize_case_ids([])
        with self.assertRaises(ValueError):
            normalize_case_ids([1, 1])
        with self.assertRaises(ValueError):
            normalize_case_ids([True])
        with self.assertRaises(ValueError):
            normalize_case_ids([1, 2, 3, 4])

    def test_resolve_build_requires_the_current_submission_hash(self):
        from kernelbench_eval.services.profiler import _resolve_build

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            expected = make_ready_build(root, workspace)
            resolved, manifest = _resolve_build(root, workspace, "softplus", "latest")
            self.assertEqual(resolved, expected)
            self.assertEqual(manifest["build_id"], RUN_ID)
            (workspace / "submission" / "operator.txt").write_text(
                "changed", encoding="utf-8"
            )
            resolved, error = _resolve_build(root, workspace, "softplus", "latest")
            self.assertIsNone(resolved)
            self.assertEqual(error["status"], "source_not_evaluated")
            self.assertIn("hash differs", error["error"])

    def test_finalizer_publishes_an_atomic_runtime_snapshot(self):
        from kernelbench_eval.configuration import load_suite
        from kernelbench_eval.services.evaluator import _finalize_profile_build

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            staging = root / ".staging"
            runtime = staging / "build" / "softplus"
            (runtime / "pybind").mkdir(parents=True)
            (runtime / "install" / "vendors" / "demo" / "op_api" / "lib").mkdir(
                parents=True
            )
            (runtime / "model_impl.py").write_text("# model\n", encoding="utf-8")
            (runtime / "pybind" / "custom_ops_lib.so").write_bytes(b"pybind")
            (
                runtime
                / "install"
                / "vendors"
                / "demo"
                / "op_api"
                / "lib"
                / "libdemo.so"
            ).write_bytes(b"opp")
            source = root / "operator.txt"
            source.write_text(
                "project_json_src = '[]'\nhost_tiling_src = 'x'\nhost_operator_src = 'x'\nkernel_src = 'x'\npython_bind_src = 'x'\nmodel_src = 'x'\n",
                encoding="utf-8",
            )
            eval_manifest = root / "softplus.yaml"
            eval_manifest.write_text("version: 1\ncases: []\n", encoding="utf-8")
            config = load_suite()
            final = _finalize_profile_build(
                staging=staging,
                build_id=RUN_ID,
                op="softplus",
                artifact=source,
                manifest_path=eval_manifest,
                result={"runtime_env": {}, "cases": [{"case": "x", "passed": True}]},
                python=sys.executable,
                config=config,
                device=0,
                environment=os.environ.copy(),
            )
            manifest = json.loads((final / "build_manifest.json").read_text())
            self.assertEqual(manifest["status"], "ready")
            self.assertTrue((final / "build" / "softplus" / "model_impl.py").is_file())

    def test_analyze_existing_report_never_starts_a_subprocess(self):
        from kernelbench_eval.services.profiler import (
            _profile_root,
            analyze_operator_profile,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = _profile_root(root, "softplus") / "runs" / RUN_ID
            run.mkdir(parents=True)
            (run / "profile_manifest.json").write_text(
                json.dumps({"provenance": {"build": "x"}}), encoding="utf-8"
            )
            (run / "profile_summary.json").write_text(
                json.dumps({"status": "partial", "operator": "softplus", "cases": []}),
                encoding="utf-8",
            )
            with mock.patch(
                "kernelbench_eval.services.profiler.subprocess.run",
                side_effect=AssertionError("must not run"),
            ):
                result = analyze_operator_profile(root=root, op="softplus")
            self.assertEqual(result["status"], "partial")
            self.assertIn("profile_summary_json", result["reports"])

    def test_case_summary_keeps_missing_memory_access_as_explicit_partial(self):
        from kernelbench_eval.services.profiler import _case_summary

        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            csv_dir = run / "raw" / "case_1" / "pipe" / "ASCEND_PROFILER_OUTPUT"
            csv_dir.mkdir(parents=True)
            (csv_dir / "kernel_details.csv").write_text(
                "Name,Duration(us),Start Time(us),Stream ID,Task ID,vec_ratio,mte2_ratio,mte3_ratio\n"
                "demo_kernel,10,1,1,1,0.5,0.2,0.2\n",
                encoding="utf-8",
            )
            memory_csv_dir = (
                run / "raw" / "case_1" / "memory" / "ASCEND_PROFILER_OUTPUT"
            )
            memory_csv_dir.mkdir(parents=True)
            (memory_csv_dir / "kernel_details.csv").write_text(
                "Name,Duration(us),Start Time(us),gm_read_bytes,gm_write_bytes\n"
                "demo_kernel,10,1,128,64\n",
                encoding="utf-8",
            )
            runtime_case = {
                "case_number": 1,
                "case_id": "small",
                "status": "partial",
                "correctness": {"passed": True},
                "post_profile_correctness": {"passed": True},
                "end_to_end": {"p50_us": 20.0, "p90_us": 24.0},
                "passes": {
                    "pipe": {"status": "ok"},
                    "memory": {
                        "status": "capability_error",
                        "error": "AiCMetrics.MemoryAccess missing",
                    },
                },
            }
            summary, reasons, _ = _case_summary(runtime_case, run)
            self.assertEqual(summary["status"], "partial")
            self.assertTrue(
                any("MemoryAccess pass is unavailable" in reason for reason in reasons)
            )
            self.assertFalse(summary["memory"]["gm_read_bytes"]["available"])
            self.assertIsNone(summary["memory"]["gm_read_bytes"]["value"])
            self.assertIn("not an additive", summary["end_to_end"]["semantics"])

    def test_cann_incompatible_features_metadata_is_a_capability_error(self):
        from kernelbench_eval.eval_core.profile_runtime import (
            _unsupported_feature_reason,
        )

        with tempfile.TemporaryDirectory() as temporary:
            raw_dir = Path(temporary) / "memory" / "device_0"
            raw_dir.mkdir(parents=True)
            (raw_dir / "incompatible_features.json").write_text(
                json.dumps(
                    {
                        "MemoryAccess": [
                            {"infoLog": "It not support feature: MemoryAccess!"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            reason = _unsupported_feature_reason(raw_dir.parent, "MemoryAccess")
            self.assertIn("MemoryAccess unsupported", reason or "")

    def test_profile_config_rejects_missing_memory_capability(self):
        from kernelbench_eval.eval_core.profile_runtime import (
            ProfilerCapabilityError,
            build_experimental_config,
        )

        fake = SimpleNamespace(
            profiler=SimpleNamespace(
                AiCMetrics=SimpleNamespace(PipeUtilization="pipe"),
                ExportType=SimpleNamespace(Text="text"),
                ProfilerLevel=SimpleNamespace(Level1="level1"),
                _ExperimentalConfig=lambda **kwargs: kwargs,
            )
        )
        self.assertEqual(
            build_experimental_config(fake, "PipeUtilization")["aic_metrics"], "pipe"
        )
        with self.assertRaises(ProfilerCapabilityError):
            build_experimental_config(fake, "MemoryAccess")

    def test_collect_stops_on_device_mismatch_before_worker_execution(self):
        from kernelbench_eval.services.profiler import collect_operator_profile

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            make_ready_build(root, workspace)
            with mock.patch(
                "kernelbench_eval.services.profiler._run_worker",
                side_effect=AssertionError("must not run"),
            ):
                result = collect_operator_profile(
                    root=root,
                    workspace=workspace,
                    op="softplus",
                    device=1,
                    config_path=ROOT / "kernelbench_eval" / "config" / "suite.json",
                    execute=True,
                )
            self.assertEqual(result["status"], "toolchain_mismatch")


if __name__ == "__main__":
    unittest.main()
