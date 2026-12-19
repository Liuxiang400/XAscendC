from __future__ import annotations

import io
import json
import unittest
from unittest import mock

from tool_services.stdio_mcp import StdioMCP


TOOLS = [
    {
        "name": "echo",
        "description": "Echo one string.",
        "inputSchema": {
            "type": "object",
            "properties": {"value": {"type": "string", "maxLength": 20}},
            "required": ["value"],
            "additionalProperties": False,
        },
    }
]


def exchange(lines, handler=lambda _name, arguments: arguments, tools=TOOLS):
    source = "".join(
        json.dumps(line) + "\n" if not isinstance(line, str) else line + "\n"
        for line in lines
    )
    output = io.StringIO()
    with (
        mock.patch("tool_services.stdio_mcp.sys.stdin", io.StringIO(source)),
        mock.patch("tool_services.stdio_mcp.sys.stdout", output),
    ):
        StdioMCP("fixture", tools, handler).run()
    return [json.loads(line) for line in output.getvalue().splitlines()]


class StdioMCPTests(unittest.TestCase):
    def test_schema_bound_errors_are_actionable_without_echoing_text(self):
        handler = mock.Mock(return_value={})
        tool = {"name": "bounded", "inputSchema": {"type": "object", "properties": {
            "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 7200},
            "summary": {"type": "string", "minLength": 1, "maxLength": 4},
            "metadata": {"type": "object", "minProperties": 1, "maxProperties": 2},
        }}}
        cases = [({"wait_seconds": -1}, "received=-1, minimum=0"),
                 ({"wait_seconds": 7201}, "received=7201, maximum=7200"),
                 ({"summary": ""}, "received length=0, minLength=1"),
                 ({"summary": "private-text"}, "received length=12, maxLength=4"),
                 ({"metadata": {}}, "received=0, minProperties=1"),
                 ({"metadata": {"a": 1, "b": 2, "c": 3}}, "received=3, maxProperties=2")]
        responses = exchange([
            {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {
                "name": "bounded", "arguments": args}}
            for i, (args, _) in enumerate(cases)
        ], handler, tools=[tool])
        for response, (_, expected) in zip(responses, cases):
            self.assertEqual(response["error"]["code"], -32602)
            self.assertIn(expected, response["error"]["message"])
        self.assertNotIn("private-text", json.dumps(responses))
        handler.assert_not_called()

    def test_interruptible_reader_keeps_invalid_requests_recoverable(self):
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "cancel"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": []}},
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": []}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "echo", "arguments": {"value": "still usable"}}},
        ]
        output = io.StringIO()
        with (mock.patch("tool_services.stdio_mcp.sys.stdin", io.StringIO(
                "".join(json.dumps(request) + "\n" for request in requests))),
              mock.patch("tool_services.stdio_mcp.sys.stdout", output)):
            StdioMCP("fixture", TOOLS, lambda _name, arguments, _control: arguments,
                     interruptible_tools={"echo"}, interrupt_tools={"cancel"}).run()
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([item["error"]["code"] for item in responses[:2]], [-32602, -32602])
        self.assertEqual(json.loads(responses[2]["result"]["content"][0]["text"]), {"value": "still usable"})

    def test_initialize_and_valid_tool_call_remain_compatible(self):
        responses = exchange(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "echo", "arguments": {"value": "ok"}},
                },
            ]
        )
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "fixture")
        payload = json.loads(responses[1]["result"]["content"][0]["text"])
        self.assertEqual(payload, {"value": "ok"})
        self.assertNotIn("isError", responses[1]["result"])
        self.assertNotIn("structuredContent", responses[1]["result"])

    def test_profiler_expected_failure_is_a_sanitized_tool_error(self):
        def unavailable(_name, _arguments):
            return {
                "_mcp_is_error": True,
                "status": "runtime_unavailable",
                "message": "profiler image is unavailable",
            }

        response = exchange(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "echo", "arguments": {"value": "profile"}},
                }
            ],
            unavailable,
        )[0]
        self.assertNotIn("error", response)
        result = response["result"]
        expected = {
            "status": "runtime_unavailable",
            "message": "profiler image is unavailable",
        }
        self.assertIs(result["isError"], True)
        self.assertEqual(result["structuredContent"], expected)
        self.assertEqual(json.loads(result["content"][0]["text"]), expected)
        self.assertNotIn("_mcp_is_error", json.dumps(response))

    def test_large_profile_payload_is_not_truncated_or_rewritten(self):
        profile = {
            "status": "ok",
            "cases": [
                {
                    "case_number": index + 1,
                    "kernels": [
                        {
                            "name": f"kernel_{index}",
                            "raw_hardware_metrics": {"opaque": "x" * 5500},
                            "metric": {
                                "available": index % 2 == 0,
                                "value": index if index % 2 == 0 else None,
                                "reason": None
                                if index % 2 == 0
                                else "counter unavailable",
                            },
                        }
                    ],
                }
                for index in range(30)
            ],
        }
        tool = {"name": "profile", "inputSchema": {"type": "object"}}
        response = exchange(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "profile", "arguments": {}},
                }
            ],
            handler=lambda _name, _arguments: profile,
            tools=[tool],
        )[0]
        returned = json.loads(response["result"]["content"][0]["text"])
        self.assertGreater(len(json.dumps(returned)), 165_000)
        self.assertEqual(returned, profile)

    def test_invalid_requests_map_to_jsonrpc_error_codes(self):
        with self.subTest("unknown tool and unknown method"):
            responses = exchange(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "missing", "arguments": {}},
                    },
                    {"jsonrpc": "2.0", "id": 2, "method": "unknown", "params": {}},
                ]
            )
            self.assertEqual(
                [item["error"]["code"] for item in responses], [-32602, -32601]
            )
        with self.subTest("missing or wrong jsonrpc version"):
            responses = exchange(
                [
                    {"id": 1, "method": "ping", "params": {}},
                    {"jsonrpc": "1.0", "id": 2, "method": "ping", "params": {}},
                ]
            )
            self.assertEqual(
                [item["error"]["code"] for item in responses], [-32600, -32600]
            )

    def test_unique_items_uses_canonical_json_deep_comparison(self):
        tools = [
            {
                "name": "unique",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "uniqueItems": True,
                            "items": {"type": "object"},
                        }
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                },
            }
        ]
        response = exchange(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "unique",
                        "arguments": {
                            "items": [
                                {"case_id": 3, "shape": [4, 8]},
                                {"shape": [4, 8], "case_id": 3},
                            ]
                        },
                    },
                }
            ],
            tools=tools,
        )[0]
        self.assertEqual(response["error"]["code"], -32602)

    def test_invalid_arguments_are_rejected_before_handler(self):
        handler = mock.Mock(return_value={})
        responses = exchange(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "echo", "arguments": []},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "echo", "arguments": {}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "echo",
                        "arguments": {"value": "ok", "path": "/untrusted"},
                    },
                },
            ],
            handler,
        )
        self.assertEqual(
            [item["error"]["code"] for item in responses], [-32602, -32602, -32602]
        )
        handler.assert_not_called()

    def test_internal_error_does_not_leak_exception_or_traceback(self):
        def fail(_name, _arguments):
            raise RuntimeError("sensitive /root/private/path")

        response = exchange(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "echo", "arguments": {"value": "ok"}},
                }
            ],
            fail,
        )[0]
        encoded = json.dumps(response)
        self.assertEqual(
            response["error"], {"code": -32603, "message": "Internal error"}
        )
        self.assertNotIn("sensitive", encoded)
        self.assertNotIn("Traceback", encoded)

    def test_parse_error_does_not_stop_server_and_notifications_are_ignored(self):
        responses = exchange(
            [
                "{bad json",
                {"jsonrpc": "2.0", "method": "ping"},
                {"jsonrpc": "2.0", "id": 3, "method": "ping"},
            ]
        )
        self.assertEqual(len(responses), 2)
        self.assertEqual(responses[0]["error"]["code"], -32700)
        self.assertEqual(responses[1]["result"], {})


if __name__ == "__main__":
    unittest.main()
