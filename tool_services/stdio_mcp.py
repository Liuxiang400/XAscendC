from __future__ import annotations

import json
import queue
import re
import sys
import threading
from typing import Any


class _ProtocolError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class _InvalidParams(_ProtocolError):
    def __init__(self, message: str):
        super().__init__(-32602, message)


class RequestControl:
    """Reader-owned interruption signal; handlers remain strictly serial."""

    def __init__(self):
        self.event = threading.Event()
        self.reason = None

    def interrupt(self, reason):
        if self.reason not in {"eof", "request_cancelled"}:
            self.reason = reason
        self.event.set()


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _validate_schema(value: Any, schema: dict[str, Any], path: str = "arguments", depth: int = 0) -> None:
    """Validate the small JSON Schema subset used by the local MCP tools."""
    if depth > 32:
        raise _InvalidParams(f"{path} exceeds the supported nesting depth")

    expected = schema.get("type")
    if expected:
        expected_types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_type(value, item) for item in expected_types):
            raise _InvalidParams(f"{path} has the wrong JSON type")

    if "enum" in schema and value not in schema["enum"]:
        raise _InvalidParams(f"{path} is not one of the allowed values")
    if "const" in schema and value != schema["const"]:
        raise _InvalidParams(f"{path} does not match the required value")

    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in value:
                raise _InvalidParams(f"{path}.{name} is required")
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            child = properties.get(name)
            if child is not None:
                _validate_schema(item, child, f"{path}.{name}", depth + 1)
            elif additional is False:
                raise _InvalidParams(f"{path} contains an unsupported property")
            elif isinstance(additional, dict):
                _validate_schema(item, additional, f"{path} property", depth + 1)
        if "minProperties" in schema and len(value) < int(schema["minProperties"]):
            raise _InvalidParams(f"{path} has too few properties (received={len(value)}, minProperties={schema['minProperties']})")
        if "maxProperties" in schema and len(value) > int(schema["maxProperties"]):
            raise _InvalidParams(f"{path} has too many properties (received={len(value)}, maxProperties={schema['maxProperties']})")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise _InvalidParams(f"{path} has too few items (received={len(value)}, minItems={schema['minItems']})")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise _InvalidParams(f"{path} has too many items (received={len(value)}, maxItems={schema['maxItems']})")
        if schema.get("uniqueItems"):
            seen: set[str] = set()
            for item in value:
                try:
                    fingerprint = json.dumps(
                        item,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                except (TypeError, ValueError) as exc:
                    raise _InvalidParams(f"{path} contains a non-JSON item") from exc
                if fingerprint in seen:
                    raise _InvalidParams(f"{path} contains duplicate items")
                seen.add(fingerprint)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _validate_schema(item, item_schema, f"{path}[{index}]", depth + 1)

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise _InvalidParams(f"{path} is too short (received length={len(value)}, minLength={schema['minLength']})")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise _InvalidParams(f"{path} is too long (received length={len(value)}, maxLength={schema['maxLength']})")
        if schema.get("pattern") and re.search(str(schema["pattern"]), value) is None:
            raise _InvalidParams(f"{path} has an invalid format")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise _InvalidParams(f"{path} is below the minimum (received={value}, minimum={schema['minimum']})")
        if "maximum" in schema and value > schema["maximum"]:
            raise _InvalidParams(f"{path} exceeds the maximum (received={value}, maximum={schema['maximum']})")


class StdioMCP:
    def __init__(self, name: str, tools: list[dict[str, Any]], handler, *,
                 interruptible_tools=(), interrupt_tools=()):
        self.name = name
        self.tools = tools
        self.handler = handler
        self.interruptible_tools = set(interruptible_tools)
        self.interrupt_tools = set(interrupt_tools)
        self._tools_by_name = {
            tool["name"]: tool
            for tool in tools
            if isinstance(tool, dict) and isinstance(tool.get("name"), str)
        }

    def send(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        sys.stdout.write(data + "\n")
        sys.stdout.flush()

    def _dispatch(self, req: dict[str, Any], control=None) -> Any:
        if req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
            raise _ProtocolError(-32600, "Invalid Request")
        method = req["method"]
        params = req.get("params", {})
        if params is not None and not isinstance(params, dict):
            raise _InvalidParams("params must be a JSON object")

        if method == "initialize":
            return {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": self.name, "version": "1.0"},
            }
        if method == "tools/list":
            return {"tools": self.tools}
        if method == "tools/call":
            call = params or {}
            name = call.get("name")
            if not isinstance(name, str) or not name:
                raise _InvalidParams("params.name must be a non-empty string")
            tool = self._tools_by_name.get(name)
            if tool is None:
                raise _InvalidParams("params.name identifies an unknown tool")
            arguments = call.get("arguments", {})
            if not isinstance(arguments, dict):
                raise _InvalidParams("params.arguments must be a JSON object")
            schema = tool.get("inputSchema") or {"type": "object"}
            if not isinstance(schema, dict):
                raise RuntimeError("invalid server tool schema")
            _validate_schema(arguments, schema)
            value = (self.handler(name, arguments, control) if self.interruptible_tools
                     else self.handler(name, arguments))
            is_error = isinstance(value, dict) and value.get("_mcp_is_error") is True
            if isinstance(value, dict) and "_mcp_is_error" in value:
                value = dict(value)
                value.pop("_mcp_is_error", None)
            result = {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(value, ensure_ascii=False),
                    }
                ]
            }
            if is_error:
                result["isError"] = True
                result["structuredContent"] = value
            return result
        if method == "ping":
            return {}
        raise _ProtocolError(-32601, "Method not found")

    def _requests(self):
        if not self.interruptible_tools:
            for line in sys.stdin:
                yield line, None
            return
        incoming = queue.Queue()
        pending = {}
        lock = threading.Lock()

        def read():
            try:
                for line in sys.stdin:
                    control = RequestControl()
                    try:
                        req = json.loads(line)
                    except ValueError:
                        req = None
                    with lock:
                        if isinstance(req, dict) and req.get("jsonrpc") == "2.0":
                            params = req.get("params") or {}
                            if not isinstance(params, dict):
                                params = {}
                            if req.get("method") == "notifications/cancelled":
                                cancelled_id = params.get("requestId")
                                item = pending.get(cancelled_id) if isinstance(cancelled_id, (str, int)) else None
                                if item:
                                    item[1].interrupt("request_cancelled")
                            if req.get("method") == "tools/call":
                                name = params.get("name")
                                arguments = params.get("arguments") or {}
                                if (isinstance(name, str) and name in self.interrupt_tools
                                        and name in self._tools_by_name and isinstance(arguments, dict)):
                                    try:
                                        _validate_schema(arguments, self._tools_by_name[name]["inputSchema"])
                                    except _InvalidParams:
                                        pass
                                    else:
                                        for old, signal in pending.values():
                                            previous = (old.get("params") or {}).get("arguments") or {}
                                            if not isinstance(previous, dict) or not previous.get("job_id") or previous.get("job_id") == arguments.get("job_id"):
                                                signal.interrupt("tool_request")
                                if (isinstance(name, str) and name in self.interruptible_tools
                                        and name in self._tools_by_name
                                        and isinstance(req.get("id"), (str, int))):
                                    pending[req["id"]] = (req, control)
                    incoming.put((line, control, req))
            finally:
                with lock:
                    for _, control in pending.values():
                        control.interrupt("eof")
                incoming.put(None)

        threading.Thread(target=read, daemon=True, name="mcp-stdin").start()
        while (item := incoming.get()) is not None:
            line, control, req = item
            try:
                yield line, control
            finally:
                if isinstance(req, dict) and isinstance(req.get("id"), (str, int)):
                    with lock:
                        if (current := pending.get(req.get("id"))) and current[1] is control:
                            pending.pop(req["id"])

    def run(self) -> None:
        for line, control in self._requests():
            if not line.strip():
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                )
                continue
            if not isinstance(req, dict):
                self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Invalid Request"},
                    }
                )
                continue
            if "id" not in req:
                continue
            request_id = req["id"]
            try:
                result = self._dispatch(req, control)
                self.send({"jsonrpc": "2.0", "id": request_id, "result": result})
            except _ProtocolError as exc:
                self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": exc.code, "message": exc.message},
                    }
                )
            except Exception:
                self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32603, "message": "Internal error"},
                    }
                )
