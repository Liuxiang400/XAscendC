import json
from pathlib import Path
import tempfile
import unittest

from substrate.trace import parse_codex_stream, parse_claude_stream
from substrate.base import result_from_metrics


BANNER = ('[req_test] [deepseek-v4.1-flash]\n**Request exceeded 570s limit**\n'
          '- Your prompt took too long to process, likely due to a large context window.\n'
          '**Billing:**\n- This request still counts as a request.')


class ProxyErrorTest(unittest.TestCase):
    def parse(self, rows, parser=parse_codex_stream):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'trace.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            return parser(path)

    def message(self, text):
        return {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': text}}

    def test_gateway_banner_overrides_successful_transport_and_keeps_usage(self):
        metrics = self.parse([self.message(BANNER), {'type': 'turn.completed',
            'usage': {'input_tokens': 123, 'output_tokens': 45}}])
        result = result_from_metrics('codex', 0, False, metrics, started=0,
                                     trace_path=None, stderr_path=None)
        self.assertEqual(result.status, 'failed')
        self.assertEqual(metrics['terminal_reason'], 'api_error')
        self.assertEqual(metrics['provider_error_code'], 'proxy_request_timeout')
        self.assertIsNone(metrics['claude_api_error_status'])
        self.assertEqual(result.token_usage['input_tokens'], 123)

    def test_quotes_tools_and_recovered_reply_are_not_provider_failures(self):
        for rows in [
            [self.message('Example:\n' + BANNER)],
            [self.message('```\n' + BANNER + '\n```')],
            [{'type': 'item.completed', 'item': {'type': 'command_execution',
               'status': 'completed', 'exit_code': 0, 'aggregated_output': BANNER}}],
            [self.message(BANNER), {'type': 'turn.completed'},
             {'type': 'turn.started'}, self.message('Implemented and checked.')],
            [self.message('Request exceeded 570s limit while running my local test.')],
        ]:
            with self.subTest(rows=rows):
                metrics = self.parse(rows + [{'type': 'turn.completed'}])
                self.assertFalse(metrics['claude_is_error'])

    def test_normal_claude_result_with_same_gateway_envelope_is_failure(self):
        metrics = self.parse([{'type': 'result', 'result': BANNER, 'is_error': False,
                               'usage': {'input_tokens': 7}}], parse_claude_stream)
        self.assertTrue(metrics['claude_is_error'])
        self.assertEqual(metrics['terminal_reason'], 'api_error')


if __name__ == '__main__':
    unittest.main()
