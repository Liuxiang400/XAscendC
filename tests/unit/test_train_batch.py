"""Queue barrier and crash accounting, using real short-lived subprocesses."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import train_batch


class TrainingQueueTests(unittest.TestCase):
    def test_adopted_training_coverage(self):
        plan = train_batch.plan()
        self.assertEqual(plan['level_counts'], dict(level1=4, level2=8, level3=9, level4=3))
        self.assertEqual(len(plan['batches']), 6)
        self.assertEqual(
            [row['physical_device'] for row in plan['batches'][0]],
            [0, 1, 2, 3],
        )
        split = json.loads(train_batch.SPLIT.read_text())
        tasks = {row['task'] for batch in plan['batches'] for row in batch}
        self.assertEqual(tasks, set(split['train']))
        self.assertFalse(tasks & set(split['test']))

    def test_skip_prior_two_retains_full_partition_and_hashes(self):
        skipped = ['level2/gather', 'level2/rms_norm']
        plan = train_batch.plan(skipped)
        queued = [row['task'] for batch in plan['batches'] for row in batch]
        self.assertEqual((len(queued), len(plan['batches'])), (22, 6))
        self.assertEqual(len(queued), len(set(queued)))
        self.assertEqual(set(queued) | set(skipped), set(plan['training_tasks']))
        self.assertFalse(set(queued) & set(skipped))
        self.assertEqual(plan['training_level_counts'], dict(level1=4, level2=8, level3=9, level4=3))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evidence_file = root / 'prior-result.json'
            evidence_file.write_text('prior recorded result')
            evidence = {task: {'reason': 'User requested skip of prior training run', 'run_dir': str(root),
                              'evidence': {str(evidence_file): train_batch.digest(evidence_file)}} for task in skipped}
            train_batch.verify_skips(skipped, evidence)
            evidence_file.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                train_batch.verify_skips(skipped, evidence)
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                train_batch.verify_skips(skipped, {})

    def test_framework_change_and_missing_formal_publication_rejected(self):
        from scripts.train_task import audit_publication
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'active.py'
            source.write_text('original')
            manifest = root / 'framework.json'
            manifest.write_text(json.dumps({'commit': 'a' * 40, 'files': {'active.py': train_batch.digest(source)}}))
            train_batch.verify_framework(manifest, root)
            source.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'source differs'):
                train_batch.verify_framework(manifest, root)
            (root / 'checkpoints').mkdir()
            (root / 'sources').mkdir()
            archive = b'candidate archive'
            source_ref = hashlib.sha256(archive).hexdigest()
            (root / 'sources' / source_ref).write_bytes(archive)
            node = {'node_id': 'node-000001', 'status': 'SUCCESS', 'source_sha256': source_ref,
                    'speedup': 1.2, 'raw_result': {'performance_completed': True,
                    'correctness_evidence': {'total_cases': 20, 'passed_cases': 20}}}
            report_dir = root / 'evaluations/reports' / source_ref[:16]
            report_dir.mkdir(parents=True)
            (report_dir / 'adapter_result.json').write_text(json.dumps(node.pop('raw_result')))
            (root / 'checkpoints/latest.json').write_text(json.dumps({'nodes': [node]}))
            journal = root / 'experience_publication.json'
            journal.write_text(json.dumps({'published': {}, 'errors': {}}))
            with self.assertRaisesRegex(RuntimeError, 'Missing formal-node'):
                audit_publication(root, 20)
            coverage = {k: json.loads((report_dir / 'adapter_result.json').read_text())['correctness_evidence'].get(k) for k in (
                'total_cases', 'passed_cases', 'failed_cases', 'cascade_cases', 'skipped_cases', 'not_run_cases', 'unknown_cases')}
            record = {'source_ref': source_ref, 'status': 'SUCCESS', 'authority': 'formal_evaluator',
                      'performance_completed': True, 'coverage': coverage, 'speedup_vs_official': 1.2}
            journal.write_text(json.dumps({'published': {node['node_id']: record}, 'errors': {}}))
            audit_publication(root, 20)
            record['performance_completed'] = False
            journal.write_text(json.dumps({'published': {node['node_id']: record}, 'errors': {}}))
            with self.assertRaisesRegex(RuntimeError, 'lacks full'):
                audit_publication(root, 20)

    def test_real_subprocess_barrier_and_queue_continuation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for index in range(4):
                run = root / f'run{index}'
                run.mkdir()
                (run / '.fresh-training-run').touch()
                script = ('from pathlib import Path;import time;'
                          f'p=Path({str(run)!r});'
                          '(p/"start").write_text(str(time.time()));'
                          f'time.sleep({0.15 if index == 0 else 0.03});'
                          '(p/"end").write_text(str(time.time()))')
                rows.append({'task': str(index), 'run_dir': str(run), 'closeout_seconds': 2100,
                             'command': [sys.executable, '-c', script],
                             'preflight_command': [sys.executable, '-c', 'pass'],
                             'completion_command': [sys.executable, '-c', 'pass']})
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'cwd': str(root), 'tasks': rows}))
            expected = {'batches': [[{'task': '0'}, {'task': '1'}], [{'task': '2'}, {'task': '3'}]]}
            with patch.object(train_batch, 'validate', return_value=expected), \
                    patch.object(train_batch, 'process_birth', return_value='test-birth'):
                train_batch.run(manifest, root / 'queue')
                self.assertGreaterEqual(float((root / 'run2/start').read_text()),
                                        max(float((root / f'run{i}/end').read_text()) for i in (0, 1)))
                original = (root / 'run0/start').read_text()
                train_batch.run(manifest, root / 'queue')
                self.assertEqual((root / 'run0/start').read_text(), original)
                state_path = root / 'queue/queue.json'
                state = json.loads(state_path.read_text())
                state['tasks']['0']['status'] = 'running'
                state_path.write_text(json.dumps(state))
                with self.assertRaisesRegex(ValueError, 'no automatic restart'):
                    train_batch.run(manifest, root / 'queue')

    def test_prepare_sets_skillbook_curated_defaults_and_honors_overrides(self):
        import argparse
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            framework = root / 'framework-manifest.json'
            rel_files = ['scripts/train_batch.py', 'control_plane/memory/skillbook.py']
            framework.write_text(json.dumps({
                'commit': '0' * 40,
                'files': {rel: train_batch.digest(train_batch.ROOT / rel) for rel in rel_files},
            }))
            train_batch.verify_framework(framework, train_batch.ROOT)

            frozen = json.loads(train_batch.SPLIT.read_text())['benchmark']
            state_root = root / 'state'
            lock_file = state_root / 'official-tasks' / '1.1.2' / 'lock.json'
            lock_file.parent.mkdir(parents=True)
            lock_file.write_text(json.dumps(frozen))

            base_cfg = json.loads(
                (train_batch.ROOT / 'control_plane/config/experiment.json.example').read_text()
            )
            base_cfg['cannbench']['state_root'] = str(state_root)
            base_cfg['memory'] = {
                'backend': 'skillbook',
                'skillbook': {'memory_root': str(root / 'placeholder')},
            }
            tmpl = root / 'template.json'
            tmpl.write_text(json.dumps(base_cfg))
            mem_root = root / 'skillbook'
            mem_root.mkdir()
            out_dir = root / 'prepared'

            class _FakeCatalog:
                def __init__(self, _lock_path):
                    self.lock = dict(frozen)

                def get(self, slug):
                    return SimpleNamespace(name=slug.split('/')[-1], to_dict=lambda: {'slug': slug})

            args = argparse.Namespace(
                output=out_dir,
                template_config=tmpl,
                framework_manifest=framework,
                memory_root=mem_root,
                source_run_dir=[],
                skip_task=[],
                skip_evidence=None,
                python=sys.executable,
                condition='full',
            )
            with patch('cannbench_adapter.catalog.CannBenchCatalog', _FakeCatalog):
                train_batch.prepare(args)

            manifest = json.loads((out_dir / 'manifest.json').read_text())
            first_cfg = json.loads(Path(manifest['tasks'][0]['config']).read_text())
            sb = first_cfg['memory']['skillbook']
            self.assertNotIn('exclude_self_run', sb)
            self.assertEqual(sb['curation_mode'], 'curated')
            self.assertEqual(sb['max_source_calls'], 4)

            # Explicit overrides in template_config are preserved by setdefault
            override_cfg = json.loads(json.dumps(base_cfg))
            override_cfg['memory']['skillbook'].update({
                'curation_mode': 'raw',
                'max_source_calls': 0,
            })
            tmpl2 = root / 'template_override.json'
            tmpl2.write_text(json.dumps(override_cfg))
            args2 = argparse.Namespace(
                output=root / 'prepared_override',
                template_config=tmpl2,
                framework_manifest=framework,
                memory_root=mem_root,
                source_run_dir=[],
                skip_task=[],
                skip_evidence=None,
                python=sys.executable,
                condition='full',
            )
            with patch('cannbench_adapter.catalog.CannBenchCatalog', _FakeCatalog):
                train_batch.prepare(args2)

            manifest2 = json.loads((root / 'prepared_override/manifest.json').read_text())
            cfg2 = json.loads(Path(manifest2['tasks'][0]['config']).read_text())
            sb2 = cfg2['memory']['skillbook']
            self.assertNotIn('exclude_self_run', sb2)
            self.assertEqual(sb2['curation_mode'], 'raw')
            self.assertEqual(sb2['max_source_calls'], 0)

    def test_tiered_level_budgets_prepare_validate_and_envelope(self):
        import argparse
        import socket
        from types import SimpleNamespace

        with self.assertRaisesRegex(ValueError, 'Invalid level key'):
            train_batch.parse_level_budgets('level5=1000')
        with self.assertRaisesRegex(ValueError, 'positive finite'):
            train_batch.parse_level_budgets('level1=0')

        partial = train_batch.parse_level_budgets('level4=25200', tiered=False)
        self.assertEqual(
            partial,
            {'level1': 21600, 'level2': 21600, 'level3': 21600, 'level4': 25200},
        )
        tiered = train_batch.parse_level_budgets('level1=7200', tiered=True)
        self.assertEqual(
            tiered,
            {'level1': 7200, 'level2': 14400, 'level3': 21600, 'level4': 25200},
        )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            framework = root / 'framework-manifest.json'
            rel_files = ['scripts/train_batch.py', 'control_plane/memory/skillbook.py']
            framework.write_text(json.dumps({
                'commit': '0' * 40,
                'files': {rel: train_batch.digest(train_batch.ROOT / rel) for rel in rel_files},
            }))
            frozen = json.loads(train_batch.SPLIT.read_text())['benchmark']
            state_root = root / 'state'
            lock_file = state_root / 'official-tasks' / '1.1.2' / 'lock.json'
            lock_file.parent.mkdir(parents=True)
            lock_file.write_text(json.dumps(frozen))

            base_cfg = json.loads(
                (train_batch.ROOT / 'control_plane/config/experiment.json.example').read_text()
            )
            base_cfg['cannbench']['state_root'] = str(state_root)
            base_cfg['memory'] = {'backend': 'skillbook', 'skillbook': {}}
            tmpl = root / 'template.json'
            tmpl.write_text(json.dumps(base_cfg))
            mem_root = root / 'skillbook'
            mem_root.mkdir()
            out_dir = root / 'prepared_tiered'

            class _FakeCatalog:
                def __init__(self, _lock_path):
                    self.lock = dict(frozen)

                def get(self, slug):
                    return SimpleNamespace(name=slug.split('/')[-1], to_dict=lambda: {'slug': slug})

            args = argparse.Namespace(
                output=out_dir,
                template_config=tmpl,
                framework_manifest=framework,
                memory_root=mem_root,
                source_run_dir=[],
                skip_task=[],
                skip_evidence=None,
                python=sys.executable,
                condition='full',
                tiered_budgets=True,
                level_budgets=None,
            )
            with patch('cannbench_adapter.catalog.CannBenchCatalog', _FakeCatalog):
                train_batch.prepare(args)

            manifest = json.loads((out_dir / 'manifest.json').read_text())
            self.assertEqual(manifest['level_budgets'], train_batch.DEFAULT_LEVEL_BUDGETS)
            by_task = {row['task']: row for row in manifest['tasks']}
            for slug, expected_budget in (
                ('level1/exp', 9000),
                ('level2/cummin', 14400),
                ('level3/conv_2d', 21600),
                ('level4/mha', 25200),
            ):
                if slug in by_task:
                    self.assertEqual(by_task[slug]['run_budget_seconds'], expected_budget)
                    cfg = json.loads(Path(by_task[slug]['config']).read_text())
                    self.assertEqual(cfg['run_budget_seconds'], expected_budget)

            manifest['hostname'] = socket.gethostname()
            train_batch.validate(manifest)

            bad_manifest = json.loads(json.dumps(manifest))
            bad_manifest['tasks'][0]['run_budget_seconds'] = 99999
            with self.assertRaisesRegex(ValueError, 'must match the queue contract'):
                train_batch.validate(bad_manifest)

            # Verify run() uses per-row run_budget_seconds (e.g. 25200s for L4)
            # instead of hardcoded 21600s in receipt and envelope check.
            l4_run = root / 'l4_run'
            l4_run.mkdir()
            (l4_run / '.fresh-training-run').touch()
            l4_row = {
                'task': 'level4/gru',
                'run_dir': str(l4_run),
                'run_budget_seconds': 25200,
                'formal_eval_envelope_seconds': 1800,
                'command': [sys.executable, '-c', 'pass'],
                'preflight_command': [sys.executable, '-c', 'pass'],
                'completion_command': [sys.executable, '-c', 'pass'],
            }
            l4_manifest = root / 'l4_manifest.json'
            l4_manifest.write_text(json.dumps({'cwd': str(root), 'tasks': [l4_row]}))

            class _FakeProc:
                def __init__(self, polls):
                    self._polls = list(polls)
                    self.pid = 12345
                    self.returncode = 0

                def poll(self):
                    return self._polls.pop(0) if self._polls else 0

                def send_signal(self, _sig):
                    return None

                def wait(self, timeout=None):
                    return 0

            # Elapsed = 24000s (> 21600+1800+300=23700, < 25200+1800+300=27300) -> succeeds.
            times = iter([1000.0, 25000.0, 25000.0, 25001.0])
            with (
                patch.object(train_batch, 'validate', return_value={'batches': [[{'task': 'level4/gru'}]]}),
                patch.object(train_batch, 'checked', return_value=None),
                patch.object(train_batch, 'process_birth', return_value='b1'),
                patch.object(train_batch.subprocess, 'Popen', return_value=_FakeProc([None, None, 0])),
                patch.object(train_batch.time, 'time', side_effect=lambda: next(times, 25001.0)),
                patch.object(train_batch.time, 'sleep', return_value=None),
            ):
                train_batch.run(l4_manifest, root / 'q_ok')
            q_state = json.loads((root / 'q_ok/queue.json').read_text())
            self.assertEqual(q_state['tasks']['level4/gru']['run_budget_seconds'], 25200.0)
            self.assertEqual(q_state['tasks']['level4/gru']['status'], 'completed')

            # Elapsed = 27400s (> 25200+1800+300=27300) -> raises envelope RuntimeError.
            l4_run2 = root / 'l4_run2'
            l4_run2.mkdir()
            (l4_run2 / '.fresh-training-run').touch()
            l4_row2 = dict(l4_row, run_dir=str(l4_run2))
            l4_manifest2 = root / 'l4_manifest2.json'
            l4_manifest2.write_text(json.dumps({'cwd': str(root), 'tasks': [l4_row2]}))
            times2 = iter([1000.0, 28400.0, 28400.0])
            with (
                patch.object(train_batch, 'validate', return_value={'batches': [[{'task': 'level4/gru'}]]}),
                patch.object(train_batch, 'checked', return_value=None),
                patch.object(train_batch, 'process_birth', return_value='b2'),
                patch.object(train_batch.subprocess, 'Popen', return_value=_FakeProc([None, None, 0])),
                patch.object(train_batch.time, 'time', side_effect=lambda: next(times2, 28400.0)),
                patch.object(train_batch.time, 'sleep', return_value=None),
                self.assertRaisesRegex(RuntimeError, 'exceeded scheduling envelope'),
            ):
                train_batch.run(l4_manifest2, root / 'q_fail')
