from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cannbench_adapter.probe_runtime import (
    TIMING_SCOPE,
    _logical_device,
    _parse_kernel_csv,
    _performance_evidence,
    _sample_coverage,
)
from cannbench_adapter.evaluator import probe_host_runtime


class ProbeRuntimeDeviceTests(unittest.TestCase):
    def test_visible_card_count_maps_to_logical_device(self):
        with self.subTest(case="single_visible_card"):
            self.assertEqual(0, _logical_device("1", 1))
        with self.subTest(case="multiple_visible_cards"):
            self.assertEqual(2, _logical_device("2", 4))


class HostPreflightTests(unittest.TestCase):
    def test_isolated_harness_and_python_override_scaffold_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scaffold, harness, runtime = (root / name for name in ("scaffold", "harness", "python"))
            (harness / "scripts").mkdir(parents=True)
            runner = harness / "scripts/run_evaluation.sh"
            runner.touch()
            (runtime / "bin").mkdir(parents=True)
            python = runtime / "bin/python3"
            python.touch()
            launcher = root / "launcher.sh"
            launcher.touch()
            policy = root / "policy.json"
            policy.write_text(json.dumps({"isolated": True, "evaluation_harness_root": str(harness),
                                          "evaluation_runtime_root": str(runtime)}))
            profile = SimpleNamespace(repository=scaffold, runtime_backend="host_staged_eval")
            with patch.dict(os.environ, {"ASCEND_EXP_EXPERIMENT_POLICY": str(policy),
                                         "ASCEND_EXP_EVAL_PYTHON": "/missing/stale-python"}), \
                 patch("cannbench_adapter.evaluator.resolve_launcher", return_value=str(launcher)), \
                 patch("cannbench_adapter.evaluator._cann_home", return_value=root), \
                 patch("cannbench_adapter.evaluator.shutil.which", return_value="/usr/bin/tool"):
                result = probe_host_runtime(profile)
                self.assertTrue(result["available"], result)
                self.assertEqual(str(python), result["python"])
                runner.unlink()
                (scaffold / "scripts").mkdir(parents=True)
                (scaffold / "scripts/run_evaluation.sh").touch()
                result = probe_host_runtime(profile)
                self.assertFalse(result["available"])
                self.assertIn(str(runner), result["reason"])
                # Non-isolated callers retain the repository-based contract.
                del os.environ["ASCEND_EXP_EXPERIMENT_POLICY"]
                self.assertTrue(probe_host_runtime(profile)["available"])


class ProbeKernelCsvStatsTests(unittest.TestCase):
    def test_single_pass_csv_skips_warmup_and_extracts_kernel_stats(self):
        csv_text = (
            "Name,Type,Input Shapes,Duration(us),Wait Time(us),Accelerator Core,Block Dim,Mix Block Dim\n"
            "mix_kernel,MIX_AIV,\"16,16\",999.0,888.0,MIX_AIC,32,64\n"
            "CannBenchCacheClean,_Z19CannBenchCacheCleanIDhEvPhS0_llj,\"96,1024,1024\",12.0,0.5,AI_VECTOR_CORE,48,0\n"
            "warmup_helper,AI_CORE,\"1,2\",50.0,1.0,AI_VECTOR_CORE,48,0\n"
            "mix_kernel,MIX_AIV,\"16,16\",105.0,206.317,MIX_AIC,32,64\n"
            "mix_kernel,MIX_AIV,\"16,16\",107.0,206.317,MIX_AIC,32,64\n"
            "vec_kernel,AI_CORE,\"16,16\",40.0,N/A,AI_VECTOR_CORE,48,\n"
            "CannBenchCacheClean,_Z19CannBenchCacheCleanIDhEvPhS0_llj,\"96,1024,1024\",11.5,0.4,AI_VECTOR_CORE,48,0\n"
            "mix_kernel,MIX_AIV,\"16,16\",103.0,191.979,MIX_AIC,32,64\n"
            "vec_kernel,AI_CORE,\"16,16\",42.0,,AI_VECTOR_CORE,48,\n"
        )
        def is_warmup(kind, shape):
            del shape
            return "CannBenchWarmup" in kind or "CannBenchCacheClean" in kind

        warmup_names = {"warmup_helper", "CannBenchCacheClean"}

        coverage, stats = _parse_kernel_csv(
            csv.DictReader(io.StringIO(csv_text)),
            repeat=2,
            is_warmup_kernel=is_warmup,
            warmup_names=warmup_names,
        )
        self.assertTrue(coverage["complete"])
        self.assertEqual(coverage["target_launches_per_step"], [3, 2])
        self.assertEqual(
            _sample_coverage(
                csv.DictReader(io.StringIO(csv_text)),
                repeat=2,
                is_warmup_kernel=is_warmup,
                warmup_names=warmup_names,
            ),
            coverage,
        )

        self.assertEqual(
            stats["mix_kernel"],
            {
                "accelerator_core": "MIX_AIC",
                "block_dim": 32,
                "mix_block_dim": 64,
                "launches_per_step": 1.5,
                "median_wait_us": 206.317,
            },
        )
        self.assertEqual(
            stats["vec_kernel"],
            {
                "accelerator_core": "AI_VECTOR_CORE",
                "block_dim": 48,
                "mix_block_dim": None,
                "launches_per_step": 1.0,
                "median_wait_us": None,
            },
        )
        self.assertNotIn("warmup_helper", stats)
        self.assertNotIn("CannBenchCacheClean", stats)

        perf = SimpleNamespace(
            elapsed_us=145.0,
            error_msg=None,
            metadata={"elapsed_us_source": TIMING_SCOPE},
            op_times={"device_kernels": {"mix_kernel": 105.0, "vec_kernel": 41.0}},
        )
        verdict = SimpleNamespace(success=True, perf_result=perf)
        evidence = _performance_evidence(verdict, coverage, kernel_stats=stats)
        self.assertTrue(evidence["metrics_valid"])
        self.assertEqual(evidence["kernel_stats"], stats)

        # Backwards compatibility: 2-arg call with mocked coverage works cleanly.
        legacy_evidence = _performance_evidence(verdict, {"complete": True})
        self.assertTrue(legacy_evidence["metrics_valid"])
        self.assertEqual(legacy_evidence["kernel_stats"], {})

    def test_malformed_rows_excluded_from_kernel_stats(self):
        csv_text = (
            "Name,Type,Duration(us),Wait Time(us),Accelerator Core,Block Dim,Mix Block Dim\n"
            "CannBenchCacheClean,CannBenchCacheClean,10.0,0.1,AI_VECTOR_CORE,48,0\n"
            "good_kernel,AI_CORE,25.0,1.5,AI_VECTOR_CORE,48,0\n"
            "bad_kernel,AI_CORE,nan,5.0,MIX_AIC,1,1\n"
        )
        coverage, stats = _parse_kernel_csv(
            csv.DictReader(io.StringIO(csv_text)),
            repeat=1,
            is_warmup_kernel=lambda kind, shape: kind == "CannBenchCacheClean",
            warmup_names={"CannBenchCacheClean"},
        )
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["malformed_target_rows"], 1)
        self.assertIn("good_kernel", stats)
        self.assertNotIn("bad_kernel", stats)
