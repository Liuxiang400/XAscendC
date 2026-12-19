"""The review bundle must not mutate source evidence or include session secrets."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cannbench_adapter.source_archive import pack_source
from scripts.export_research_bundle import export_bundle


class BundleExportTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.out = base / 'run', base / 'bundle'
        self.root.mkdir()
        self.selection = {'schema_version': 1, 'run_id': 'run-42', 'files': []}

    def select(self, path, content, kind):
        dest = self.root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        self.selection['files'].append({'path': path, 'kind': kind, 'candidate_id': 'node-000001',
            'session_id': 'candidate-0001', 'sha256': hashlib.sha256(content).hexdigest()})

    def test_source_identity_trace_opt_in_and_no_credential_files(self):
        submission = self.root / 'submission'
        submission.mkdir()
        (submission / 'kernel.cpp').write_text('void kernel() {}')
        archive = pack_source(submission)
        self.select('sources/' + hashlib.sha256(archive).hexdigest(), archive, 'source_archive')
        self.select('evaluations/adapter_result.json', b'{"status":"INCORRECT"}', 'report')
        self.select('workspaces/candidate-0001/traces/programmer.jsonl', b'{"event":"start"}\n', 'trace')
        (self.root / 'auth.json').write_text('{"access_token":"must-not-export"}')
        export_bundle(self.root, self.selection, self.out)
        self.assertFalse(self.out.exists())
        result = export_bundle(self.root, self.selection, self.out, apply=True)
        self.assertEqual(len(result['omitted']), 1)
        self.assertEqual(result['files'][0]['archive_members'][0]['path'], 'kernel.cpp')
        self.assertEqual(json.loads((self.out / 'manifest.json').read_text()), result)
        self.assertEqual({p.relative_to(self.out).as_posix() for p in self.out.rglob('*') if p.is_file()},
                         {'manifest.json', *(entry['exported_path'] for entry in result['files'])})
        included = export_bundle(self.root, self.selection, self.out.with_name('with-traces'), include_traces=True)
        self.assertEqual(len(included['files']), 3)
        for entry in result['files']:
            self.assertEqual((self.out / entry['exported_path']).read_bytes(), (self.root / entry['path']).read_bytes())

    def test_refuse_sensitive_archive_or_trace_and_leave_no_partial_directory(self):
        self.select('traces/programmer.jsonl', b'{"authorization":"private-value"}', 'trace')
        with self.assertRaisesRegex(ValueError, 'credential'):
            export_bundle(self.root, self.selection, self.out, apply=True, include_traces=True)
        self.selection['files'].clear()
        self.select('traces/programmer.jsonl', b'{"call":"export API_KEY=test1234567890000"}', 'trace')
        with self.assertRaisesRegex(ValueError, 'credential'):
            export_bundle(self.root, self.selection, self.out, apply=True, include_traces=True)
        self.selection['files'].clear()
        tree = self.root / 'submission'; tree.mkdir()
        (tree / 'auth.json').write_text('{}')
        self.select('sources/test.tar', pack_source(tree), 'source_archive')
        with self.assertRaisesRegex(ValueError, 'credential-related'):
            export_bundle(self.root, self.selection, self.out, apply=True)
        self.assertFalse(self.out.exists())

    def test_refuse_path_escape_changed_source_and_symlink(self):
        self.select('kernel.cpp', b'void kernel() {}', 'source')
        entry = self.selection['files'][0]
        for path in ('../kernel.cpp', 'codex_home/sessions/kernel.cpp', 'a/../kernel.cpp'):
            entry['path'] = path
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                export_bundle(self.root, self.selection, self.out, apply=True)
        entry['path'] = 'kernel.cpp'
        (self.root / entry['path']).write_text('changed')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            export_bundle(self.root, self.selection, self.out, apply=True)
        (self.root / entry['path']).unlink(); (self.root / entry['path']).symlink_to(self.out.parent / 'outside.cpp')
        with self.assertRaisesRegex(ValueError, 'symlink'):
            export_bundle(self.root, self.selection, self.out, apply=True)
        self.assertFalse(self.out.exists())
