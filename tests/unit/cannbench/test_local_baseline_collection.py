"""Coverage and process cleanup checks for the standalone NPU baseline runner."""
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[3] / 'scripts/collect_cannbench_baselines.py'
spec = importlib.util.spec_from_file_location('local_baseline_collection', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def sleeping_worker(*args):
    os.setsid()
    time.sleep(30)


class LocalBaselineCollectionTests(unittest.TestCase):
    def test_call_golden_binds_positional_keyword_and_optional_none(self):
        with self.subTest(case="interleaved_named_attribute"):
            def gru(x, weight, hiddenSize, bias=None):
                return x, weight, hiddenSize, bias
            x, weight, bias = object(), object(), object()
            self.assertEqual(runner.call_golden(gru, ['x', 'weight', 'bias'],
                                              [x, weight, bias], {'hiddenSize': 32}),
                             (x, weight, 32, bias))
        with self.subTest(case="optional_none_and_conflict"):
            def quant_matmul(x, *, offset=None, output_dtype=None):
                return x, offset, output_dtype
            self.assertEqual(runner.call_golden(quant_matmul, ['x', 'offset'], [3, None],
                                              {'offset': None, 'output_dtype': 'float16'}),
                             (3, None, 'float16'))
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                runner.call_golden(quant_matmul, ['x', 'offset'], [3, object()], {'offset': None})

    def test_partial_coverage_and_uncapped_measurements(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            cases = [dict(op_path='level2/cummin', case_id=i, published_us=10.0,
                          raw={'input_shape': [[4]], 'dtype': ['float32']}) for i in (1, 2)]
            runner.write_json(output/'cases/level2/cummin/1/case.json',
                              dict(status='measured', elapsed_us=2500.0, reference_kind='native'))
            result = runner.summarize(output, cases, {})
            self.assertEqual((result['measured'], result['not_run']), (1, 1))
            self.assertFalse(result['attempted_all'])
            self.assertFalse(result['operators'][0]['complete'])
            baseline = json.loads((output/'baseline.local.json').read_text())
            self.assertEqual(baseline['level2']['cummin']['1']['baseline_perf_us'], 2500.0)
            runner.write_json(output/'cases/level2/cummin/2/case.json',
                              dict(status='error', error='unsupported dtype'))
            result = runner.summarize(output, cases, {})
            self.assertTrue(result['attempted_all'])
            self.assertFalse(result['all_measured'])
            self.assertEqual(result['failed'], 1)
            baseline = json.loads((output/'baseline.local.json').read_text())
            self.assertNotIn('2', baseline['level2']['cummin'])

    @unittest.skipUnless('fork' in multiprocessing.get_all_start_methods(), 'requires fork')
    def test_timeout_cleans_owned_worker(self):
        with tempfile.TemporaryDirectory() as root, patch.object(runner, 'worker', sleeping_worker):
            args = types.SimpleNamespace(warmup=1, repeat=1, timeout=0.1)
            result = runner.run_attempt(multiprocessing.get_context('fork'), {}, 'native', Path(root), args)
            self.assertEqual(result['status'], 'infrastructure_error')
            self.assertIn('timeout=True', result['error'])
            self.assertFalse(multiprocessing.active_children())
