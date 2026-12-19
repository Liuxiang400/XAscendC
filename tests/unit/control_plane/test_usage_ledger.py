from __future__ import annotations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.usage_ledger import discover, ledger


def receipt(response_id, **usage):
    return {'type': 'token_usage_record', 'payload': {'response_id': response_id, 'usage': usage}}


def write_events(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


class UsageLedgerTest(unittest.TestCase):
    def test_discovery_partial_coverage_and_native_cumulative_not_billed_twice(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'run.json').write_text('{"run_id":"example"}')
            prog = root/'workspaces/candidate-0001/codex_home/sessions/2026/10/31/rollout-1.jsonl'
            missing = root/'sessions/candidate-0002.json'; missing.parent.mkdir(); missing.write_text('{}')
            usage = dict(input_tokens=12, cached_input_tokens=10, output_tokens=3, reasoning_output_tokens=1)
            a = receipt('a', **usage)
            write_events(prog, a, a, {'type':'event_msg','payload':{'type':'token_count','info':{'total_token_usage':usage}}})
            rid, files, expected = discover(root)
            result = ledger(rid, files, expected)
            self.assertEqual(result['observed_tokens']['total_tokens'], 15)
            self.assertEqual(result['observed_tokens']['uncached_input_tokens'], 2)
            self.assertIsNone(result['observed_tokens']['cache_write_input_tokens'])
            self.assertEqual(result['observed_responses'], 1)
            self.assertEqual(len(result['duplicates_removed']), 1)
            self.assertEqual(result['coverage'], {'identified_sessions':2, 'sessions_with_receipts':1})
            self.assertTrue(result['files'][0]['native_matches_observed_on_fields'])
            self.assertIsNone(result['by_role']['reme-native'])
            self.assertIsNone(result['sessions'][1]['observed_tokens'])

    def test_conflicts_and_missing_not_zero(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'rollout-a.jsonl'
            write_events(p, receipt('a',input_tokens=1), receipt('a',input_tokens=2))
            with self.assertRaisesRegex(ValueError, 'conflicting duplicate'):
                ledger('x', [('planner','p',p)])
            write_events(p, receipt('b',input_tokens=2))
            with self.assertRaisesRegex(ValueError, 'conflicting duplicate'):
                ledger('x', [('planner','p',p),('programmer','g',p)])
            r = ledger('x', [('planner','p',p)])
            self.assertIsNone(r['observed_tokens']['output_tokens'])
            self.assertIsNone(r['observed_tokens']['total_tokens'])
            self.assertIsNone(r['complete_system_tokens'])
            write_events(p, {'type':'event_msg','payload':{'type':'token_count','info':{'total_token_usage':{'total_tokens':456}}}})
            r = ledger('x', [('reme-native','run',p)])
            self.assertIsNone(r['observed_tokens'])
            self.assertEqual(r['files'][0]['last_native_cumulative']['total_tokens'], 456)

            write_events(p, {'type':'token_usage_record','payload':None})
            with self.assertRaisesRegex(ValueError, 'invalid usage receipt'):
                ledger('x', [('planner','p',p)])
