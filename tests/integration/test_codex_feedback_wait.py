"""Opt-in real Codex CLI + MCP transport, with a loopback fixed-response provider.

ASCEND_EXP_TEST_CODEX_CLI=1 python -m unittest tests.integration.test_codex_feedback_wait
No model service or NPU is used. This verifies routing, not model compliance.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest

from substrate.base import InvocationRequest
from substrate.codex import CodexCliBackend

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.environ.get('ASCEND_EXP_TEST_CODEX_CLI') == '1', 'explicit local Codex CLI check')
class CodexFeedbackWaitTests(unittest.TestCase):
    def test_feedback_is_native_and_waits_without_model_polling(self):
        binary = shutil.which('codex')
        if not binary:
            self.skipTest('Codex CLI is not installed')
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                # Keep only declarations, not prompt contents or request headers.
                declarations = list(body.get('tools') or [])
                for item in body.get('input') or []:
                    declarations.extend(item.get('tools') or [])
                requests.append(declarations)
                if len(requests) == 1:
                    item = {'id': 'fc_fixture', 'type': 'function_call', 'call_id': 'call_fixture',
                            'name': 'smoke_evaluate', 'namespace': 'mcp__cannbench_feedback', 'arguments': '{}'}
                    events = [
                        ('response.output_item.added', {'output_index': 0, 'item': dict(item, arguments='')}),
                        ('response.function_call_arguments.delta', {'item_id': item['id'], 'output_index': 0, 'delta': '{}'}),
                    ]
                else:
                    item = {'id': 'msg_fixture', 'type': 'message', 'role': 'assistant', 'status': 'completed',
                            'content': [{'type': 'output_text', 'text': 'fixture complete', 'annotations': []}]}
                    events = [
                        ('response.output_item.added', {'output_index': 0, 'item': dict(item, content=[])}),
                        ('response.output_text.delta', {'item_id': item['id'], 'output_index': 0,
                                                        'content_index': 0, 'delta': 'fixture complete'}),
                    ]
                events.insert(0, ('response.created', {'response': {'id': 'resp_fixture', 'status': 'in_progress'}}))
                events.extend([
                    ('response.output_item.done', {'output_index': 0, 'item': item}),
                    ('response.completed', {'response': {'id': 'resp_fixture', 'status': 'completed',
                        'output': [item], 'usage': {'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2}}}),
                ])
                payload = ''.join('event: ' + name + '\ndata: ' + json.dumps({'type': name, **value}) + '\n\n'
                                  for name, value in events).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix='codex-feedback-wait-') as temp:
                root = Path(temp)
                home = root / 'base-home'
                home.mkdir()
                (home / 'config.toml').write_text(
                    'model_provider="fixture"\nweb_search="disabled"\n'
                    '[features.code_mode]\nenabled=true\n'
                    '[model_providers.fixture]\nname="local fixed responses"\n'
                    f'base_url="http://127.0.0.1:{server.server_port}/v1"\n'
                    'wire_api="responses"\nrequires_openai_auth=false\n')
                workspace = root / 'workspace'
                (workspace / 'submission').mkdir(parents=True)
                service = root / 'fixture.py'
                service.write_text(
                    'import sys,time\n'
                    f'sys.path.insert(0,{str(ROOT)!r})\n'
                    'from tool_services.stdio_mcp import StdioMCP\n'
                    'StdioMCP("fixture",[{"name":"smoke_evaluate","description":"CPU-only fixture",'
                    '"inputSchema":{"type":"object","properties":{}}}],'
                    'lambda n,a:(time.sleep(2),{"status":"passed"})[1]).run()\n')
                mcp = workspace / 'mcp.json'
                mcp.write_text(json.dumps({'mcpServers': {'cannbench_feedback': {
                    'command': sys.executable, 'args': [str(service)], 'required': True,
                    'tool_timeout_sec': 60, 'default_tools_approval_mode': 'auto',
                }}}))
                config = {'agent': {
                    'codex_binary': binary, 'codex_home': str(home), 'model': 'gpt-5',
                    # Match the CLI's inner sandbox setting in the isolated
                    # production path; this test has no NPU or real model.
                    'codex_approve_for_me': False, 'codex_sandbox': 'danger-full-access',
                    'codex_mcp_preflight': False, 'session_persistence': False,
                    'allow_subagents': False, 'session_timeout_seconds': 45,
                }}
                trace = workspace / 'trace.jsonl'
                result = CodexCliBackend(config).invoke(InvocationRequest(
                    role='executor', prompt='Run the fixed CPU fixture.', workspace=workspace,
                    mcp_servers=mcp, trace_path=trace, stderr_path=workspace / 'stderr.log',
                    # Prevent optional CLI metadata fetches reaching external hosts.
                    child_env={'HTTPS_PROXY': 'http://127.0.0.1:9', 'HTTP_PROXY': 'http://127.0.0.1:9',
                               'ALL_PROXY': 'http://127.0.0.1:9', 'NO_PROXY': '127.0.0.1,localhost'},
                ))
                self.assertEqual(result.status, 'completed', result.provider_metrics)
                self.assertEqual(len(requests), 2, 'Only tool request and final response are needed')
                native = [t for t in requests[0] if t.get('name') == 'mcp__cannbench_feedback']
                self.assertTrue(native, 'Feedback must be declared outside code-mode exec')
                events = [json.loads(line) for line in trace.read_text().splitlines()]
                calls = [e['item'] for e in events if e.get('type') == 'item.completed'
                         and e.get('item', {}).get('type') == 'mcp_tool_call']
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]['tool'], 'smoke_evaluate')
                self.assertEqual(calls[0]['status'], 'completed')
                self.assertEqual(json.loads(calls[0]['result']['content'][0]['text'])['status'], 'passed')
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


@unittest.skipUnless(os.environ.get('ASCEND_EXP_TEST_CODEX_CLI') == '1', 'explicit local Codex CLI check')
class CodexPlannerDeliveryTests(unittest.TestCase):
    def test_native_schema_and_final_delivery(self):
        from control_plane.contracts.planning import INITIAL, planning_response_schema
        binary = shutil.which('codex')
        if not binary:
            self.skipTest('Codex CLI is not installed')
        schema = planning_response_schema(INITIAL, 1)
        requests = []
        mode = "final"
        final = '{"families": []}'  # Transport fixture, deliberately not a semantic plan.

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(body.get('text', {}).get('format'))
                events = [('response.created', {'response': {'id': 'resp_delivery', 'status': 'in_progress'}})]
                output = []
                for index, (phase, text) in enumerate(
                        ([] if mode == 'empty' else [('commentary', 'Reading the task now.')])
                        + ([('final_answer', final)] if mode == 'final' else [])):
                    item = {'id': f'msg_{index}', 'type': 'message', 'role': 'assistant',
                            'status': 'completed', 'phase': phase,
                            'content': [{'type': 'output_text', 'text': text, 'annotations': []}]}
                    output.append(item)
                    events.extend([
                        ('response.output_item.added', {'output_index': index, 'item': dict(item, content=[])}),
                        ('response.output_text.delta', {'item_id': item['id'], 'output_index': index,
                                                       'content_index': 0, 'delta': text}),
                        ('response.output_item.done', {'output_index': index, 'item': item}),
                    ])
                events.append(('response.completed', {'response': {'id': 'resp_delivery', 'status': 'completed',
                    'output': output, 'usage': {'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2}}}))
                payload = ''.join('event: ' + name + '\ndata: ' + json.dumps({'type': name, **value}) + '\n\n'
                                  for name, value in events).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix='codex-planner-delivery-') as temp:
                root = Path(temp)
                home = root / 'base-home'
                home.mkdir()
                (home / 'config.toml').write_text(
                    'model_provider="fixture"\nweb_search="disabled"\n'
                    '[model_providers.fixture]\nname="local fixed responses"\n'
                    f'base_url="http://127.0.0.1:{server.server_port}/v1"\n'
                    'wire_api="responses"\nrequires_openai_auth=false\n')
                for mode in ("final", "commentary", "empty"):
                    with self.subTest(mode=mode):
                        workspace = root / mode
                        (workspace / 'submission').mkdir(parents=True)
                        mcp = workspace / 'mcp.json'
                        mcp.write_text('{"mcpServers": {}}')
                        config = {'agent': {
                            'codex_binary': binary, 'codex_home': str(home), 'model': 'gpt-5',
                            'codex_approve_for_me': False, 'codex_sandbox': 'danger-full-access',
                            'codex_mcp_preflight': False, 'session_persistence': False,
                            'allow_subagents': False, 'session_timeout_seconds': 30,
                        }}
                        trace = workspace / 'trace.jsonl'
                        result = CodexCliBackend(config).invoke(InvocationRequest(
                            role='planner', prompt='Return the requested plan JSON.', workspace=workspace,
                            response_schema=schema, mcp_servers=mcp, trace_path=trace,
                            stderr_path=workspace / 'stderr.log',
                            child_env={'HTTPS_PROXY': 'http://127.0.0.1:9', 'HTTP_PROXY': 'http://127.0.0.1:9',
                                       'ALL_PROXY': 'http://127.0.0.1:9', 'NO_PROXY': '127.0.0.1,localhost'},
                        ))
                        if mode == "final":
                            self.assertEqual(result.status, 'completed', result.provider_metrics)
                            self.assertEqual(result.final_message, final)
                            self.assertEqual(trace.with_suffix('.final.txt').read_text(), final)
                            self.assertIn('Reading the task now.', trace.read_text())
                        elif mode == "commentary":
                            # CLI 0.165 omits message phase in JSONL and writes
                            # commentary to --output-last-message if no final exists.
                            # Planner contract validation must still reject it.
                            from control_plane.contracts.planning import parse_initial_plans
                            self.assertIsNone(parse_initial_plans(result.final_message))
                        else:
                            self.assertEqual(result.status, 'failed', result.provider_metrics)
                            self.assertEqual(result.error_kind, 'missing_final_response')
                self.assertEqual(len(requests), 3)
                for response_format in requests:
                    self.assertEqual(response_format['type'], 'json_schema')
                    self.assertTrue(response_format['strict'])
                    self.assertEqual(response_format['schema'], schema)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
