"""Run identity survives resume and cannot merge same-basename experiences."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cannbench_adapter.source_archive import pack_source
from control_plane.memory.recalled_source import RecalledSource
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from control_plane.memory.run_identity import memory_run_id


class MemoryRunIdentityTests(unittest.TestCase):
    def test_same_basename_publish_resume_and_full_source_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            runs = [root / arm / 'softmax' for arm in ('training', 'repeat')]
            settings = SkillbookConfig.parse({
                "memory_root": str(shared),
                "curation_mode": "raw",
                "source_run_dirs": [str(p) for p in runs],
            })
            identities, contents = [], []
            for index, run in enumerate(runs):
                submission = run / 'submission'
                submission.mkdir(parents=True)
                content = (
                    f'void kernel_{index}() {{\n'
                    + ''.join(f'  int v{i} = {i};\n' for i in range(55))
                    + f'  // FULL_SOURCE_ONLY_{index}\n}}\n'
                )
                (submission / 'kernel.cpp').write_text(content)
                data = pack_source(submission)
                digest = hashlib.sha256(data).hexdigest()
                (run / 'sources').mkdir()
                (run / 'sources' / digest).write_bytes(data)
                publisher = ExperiencePublisher(settings, run, 'Softmax', '910b2')
                record = {'run_id': publisher.run_id, 'candidate_id': 'node-000001',
                          'operator': 'Softmax', 'hardware': '910b2',
                          'authority': 'formal_evaluator', 'status': 'SUCCESS',
                          'source_ref': digest, 'speedup_vs_official': 1.1,
                          'coverage': {'passed_cases': 20, 'total_cases': 20}}
                publisher._publish('node-000001', record)
                before = len(publisher.store._read_skills())
                resumed = ExperiencePublisher(settings, run, 'Softmax', '910b2')
                resumed._publish('node-000001', record)
                self.assertEqual(len(publisher.store._read_skills()), before)
                self.assertEqual(resumed.run_id, publisher.run_id)
                identities.append(publisher.run_id)
                contents.append(content.strip())
            self.assertEqual(len(set(identities)), 2)
            self.assertEqual(len(json.loads((shared / "skills.json").read_text())["skills"]), 2)
            resumed = ExperiencePublisher(settings, runs[-1], 'Softmax', '910b2')
            self_recalled = resumed.recall_payload(query_text='Softmax resident reductions',
                role='programmer', phase='optimize', curated_top_k=0, budget_chars=20000)
            self.assertEqual(self_recalled['status'], 'ok')
            self.assertEqual([opt['record']['run_id'] for opt in self_recalled['source_options']], [identities[0]])

            asker = ExperiencePublisher(settings, root / 'eval' / 'softmax', 'Softmax', '910b2')
            recalled = asker.recall_payload(query_text='Softmax resident reductions',
                role='programmer', phase='optimize', curated_top_k=0, budget_chars=20000)
            self.assertEqual(recalled['status'], 'ok')
            skills_payload = json.loads((shared / "skills.json").read_text())
            self.assertEqual(set(recalled['records']), set(skills_payload["skills"].keys()))
            sources = {row['record']['run_id']: asker.recall_source_loader(row['record'])
                       for row in recalled['source_options']}
            for identity, content in zip(identities, contents):
                self.assertNotIn(content, recalled['text'])
                self.assertIn(content, sources[identity]['text'])
                self.assertTrue(sources[identity]['complete'])
            moved = root / 'archived'
            runs[0].rename(moved)
            reader = RecalledSource(root / 'artifacts', runs[1], [str(moved)])
            skills_map = skills_payload["skills"]
            entry_first = next(v for v in skills_map.values() if v.get("run_id") == identities[0])
            self.assertIn(contents[0], reader(entry_first)['text'])

    def test_legacy_publication_identity_is_retained_and_corruption_is_not_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'softmax'
            run.mkdir()
            (run / 'experience_publication.json').write_text(json.dumps({
                'published': {'node-000001': {'run_id': 'original-run'},
                              'session-1': {'authority': 'session_observation'},
                              'trial-1': {'authority': 'tool_observation_not_formal'}}, 'errors': {}}))
            self.assertEqual(memory_run_id(run, create=True), 'original-run')
            (run / 'memory_identity.json').write_text('{broken')
            with self.assertRaises(ValueError):
                memory_run_id(run, create=True)

    def test_legacy_observation_only_journal_keeps_basename(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'softmax'
            run.mkdir()
            (run / 'experience_publication.json').write_text(json.dumps({
                'published': {'trial-1': {'authority': 'tool_observation_not_formal'}}}))
            self.assertEqual(memory_run_id(run, create=True), 'softmax')


if __name__ == "__main__":
    unittest.main()
