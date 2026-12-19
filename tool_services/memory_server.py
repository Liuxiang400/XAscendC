#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control_plane.configuration import DEFAULT_CONFIG, load_config
from tool_services.memory_store import MemoryStore
from tool_services.stdio_mcp import StdioMCP


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--op", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--memory-root", type=Path, default=ROOT / "memory_data")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    memory = config["memory"]
    policy = config.get("experiment") or {}
    policy_path = os.environ.get("ASCEND_EXP_EXPERIMENT_POLICY")
    if policy_path:
        policy = json.loads(Path(policy_path).read_text())
    allowed_ids = policy.get("memory_ids", [])
    if not isinstance(allowed_ids, list) or any(not isinstance(item, str) for item in allowed_ids):
        raise ValueError("memory_ids must be a list of record IDs")
    store = MemoryStore(args.memory_root, args.run_id, args.op, args.category, config)
    tools = [
        {
            "name": "memory_read",
            "description": "Recall explicitly selected, verified AscendC engineering memories from the shared store.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "memory_write",
            "description": "Submit concise reusable engineering memory candidates; they are committed only after final success.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "maxLength": int(memory["max_item_chars"])},
                    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                },
                "required": ["content"],
            },
        },
    ]

    def handle(name, values):
        if name == "memory_read":
            return store.read(values.get("query", ""), allowed_ids=allowed_ids)
        if name == "memory_write":
            return store.write(values.get("content", ""), values.get("tags"))
        raise ValueError(name)

    StdioMCP("ascendc-experiment-memory", tools, handle).run()


if __name__ == "__main__":
    main()
