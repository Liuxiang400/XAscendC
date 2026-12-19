"""Controller-scoped, agent-query-driven Skillbook recall over stdio MCP.

The broker starts this service outside the candidate filesystem boundary.
Settings and durable call accounting stay under the run directory; only the
bounded results are projected into the current workspace.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cannbench_adapter.fsutil import atomic_write_json
from control_plane.memory.skillbook import ExperiencePublisher, SkillbookConfig
from control_plane.memory.recalled_source import RecalledSource
from control_plane.memory.source_excerpt import MAX_SOURCE_EXCERPT_CHARS
from tool_services.session_clock import attach_wrapup_warning
from tool_services.stdio_mcp import StdioMCP

TOOL_NAME = "recall_experience"
SOURCE_TOOL_NAME = "read_experience_source"
TOOLS = [{
    "name": TOOL_NAME,
    "description": (
        "Retrieve bounded summaries of reusable candidates and technical knowledge. "
        "Write a concise capability query with relevant hardware/dtype/layout constraints; "
        "do not paste the full task or error log. Evidence retains its source scope and "
        "qualification. Returned cards include compact semantic code skeletons and an inline "
        "`Files` section listing exact archive paths and key symbol line ranges. Inspect "
        "applicability first, then call read_experience_source(record_id=..., paths=[...]) "
        "directly with the needed paths only when deeper implementation details matter. "
        "Bounded by the session's configured summary call limit (default 4) and character budget."
    ),
    "inputSchema": {"type": "object", "additionalProperties": False,
                    "properties": {"query": {"type": "string", "minLength": 1,
                                                "maxLength": 2000}},
                    "required": ["query"]},
}, {
    "name": SOURCE_TOOL_NAME,
    "description": (
        "Read hash-verified archived source for a record already returned by this "
        "session's recall. Recall summaries already provide exact archive paths and symbol "
        "line ranges in their `Files` section—pass those exact paths directly in `paths=[...]` "
        "and DO NOT call `paths=[]` first unless `Files` is missing. Omit paths for the "
        "complete implementation within the 128000-character limit, or pass one exact path "
        "with page=0 for paginated reads of large files. Source read quotas are pooled by "
        "channel when decoupled (default: Tier 1 knowledge=1, Tier 2 pattern_recipe=4); "
        "fallback `paths=[]` manifest inspection does not consume quota. Previously delivered "
        "selections are referenced by their workspace result instead of replaying source text."
    ),
    "inputSchema": {"type": "object", "additionalProperties": False,
                    "properties": {"record_id": {"type": "string", "minLength": 1,
                                                     "maxLength": 512},
                                   "page": {"type": "integer", "minimum": 0},
                                   "paths": {"type": "array", "minItems": 0,
                                             "uniqueItems": True,
                                             "items": {"type": "string", "minLength": 1}}},
                    "required": ["record_id"]},
}]

class ExperienceRecall:
    def __init__(self, settings_path: Path, settings_sha256: str, *, session_clock: Path | None = None):
        settings_path = Path(settings_path).resolve(strict=True)
        raw = settings_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != settings_sha256:
            raise ValueError("experience recall settings identity mismatch")
        self.settings_sha256 = settings_sha256
        self.settings = json.loads(raw)
        clock_from_settings = self.settings.get("session_clock_path")
        self.session_clock = Path(session_clock) if session_clock else (Path(clock_from_settings) if clock_from_settings else None)
        self.workspace = Path(self.settings["workspace"]).resolve(strict=True)
        self.state_path = Path(self.settings["state_path"]).resolve()
        for path in (settings_path, self.state_path):
            if path == self.workspace or self.workspace in path.parents:
                raise ValueError("experience recall settings and state must stay outside the workspace")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.publisher = ExperiencePublisher(
            SkillbookConfig.parse(self.settings["skillbook"]), Path(self.settings["run_dir"]),
            self.settings["operator"], self.settings["hardware"],
            recall_source_loader=RecalledSource(Path(self.settings["source_artifacts_root"]),
                                               Path(self.settings["run_dir"]),
                                               self.settings["skillbook"].get("source_run_dirs")))
        self.publisher.scene = self.settings.get("scene") or []

    def _read_state(self) -> dict:
        if not self.state_path.exists():
            return {"settings_sha256": self.settings_sha256, "calls": [], "used_chars": 0,
                    "source_calls": [], "source_records": {}}
        # A damaged journal must never refund calls or substitute a new budget.
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("settings_sha256") != self.settings_sha256:
            raise ValueError("experience recall state settings identity mismatch")
        if (not isinstance(state.get("calls"), list)
                or type(state.get("used_chars")) is not int
                or state["used_chars"] < 0):
            raise ValueError("invalid experience recall state")
        # Prior sessions have no source authorizations; do not infer them from
        # agent-visible files or refund their existing summary-call budget.
        state.setdefault("source_calls", [])
        state.setdefault("source_records", {})
        if not isinstance(state["source_calls"], list) or not isinstance(state["source_records"], dict):
            raise ValueError("invalid experience source state")
        return state

    def _write_state(self, state: dict) -> None:
        atomic_write_json(self.state_path, state, durable=True)
        self.state_path.chmod(0o600)

    @staticmethod
    def _error(reason: str) -> dict:
        return {"_mcp_is_error": True, "text": "", "records": [], "error": reason}

    def _project(self, directory: str, index: int, payload: dict) -> Path:
        path = self.workspace / "task" / directory / f"{index:04d}.json"
        if not path.resolve().is_relative_to(self.workspace):
            raise ValueError("experience projection escapes the current workspace")
        atomic_write_json(path, payload)
        return path

    def _remember_sources(self, state, payload):
        options = payload.pop("source_options", [])
        public = []
        for option in options:
            if not isinstance(option, dict):
                continue
            identity, record = option.get("record_id"), option.get("record")
            available = (isinstance(identity, str) and bool(identity)
                         and option.get("complete") is True and isinstance(record, dict)
                         and record.get("hardware") == self.settings["hardware"])
            if available:
                previous = state["source_records"].get(identity)
                fields = ("run_id", "source_ref", "hardware")
                if previous and any(previous["record"].get(k) != record.get(k) for k in fields):
                    available = False  # never silently rebind a returned ID
                else:
                    state["source_records"][identity] = {
                        "record": record, "complete": True,
                        "origin_channel": option.get("origin_channel", "candidate")}
            if isinstance(identity, str):
                pub_opt = {"record_id": identity, "available": available,
                           "origin_channel": option.get("origin_channel", "candidate")}
                if isinstance(option.get("files"), list) and option["files"]:
                    pub_opt["files"] = list(option["files"])
                public.append(pub_opt)
        payload["source_options"] = public

    def _recall(self, state, query):
        call_limit = int(
            self.settings.get("max_recall_calls")
            or (self.settings.get("skillbook") or {}).get("max_recall_calls")
            or 4
        )
        calls = state["calls"]
        if len(calls) >= call_limit:
            return self._error(f"experience recall call budget exhausted ({call_limit} per session)")
        remaining = max(0, int(self.settings["budget_chars"]) - int(state["used_chars"]))
        if remaining <= 0:
            return self._error("experience recall character budget exhausted")
        index = len(calls) + 1
        attempt = {"call_index": index, "query_text": query, "status": "pending",
                   "allocated_chars": remaining}
        calls.append(attempt)
        self._write_state(state)
        try:
            payload = self.publisher.recall_payload(
                query_text=query, role=self.settings["role"], phase=self.settings["phase"],
                operator=self.settings["operator"], hardware=self.settings["hardware"],
                failure_kind=self.settings.get("failure_kind", ""),
                budget_chars=remaining, top_k=int(self.settings["top_k"]),
                curated_top_k=int(self.settings["curated_top_k"]),
                curated_max_chars=int(self.settings["curated_max_chars"]))
            if len(str(payload.get("text") or "")) > remaining:
                raise ValueError("recall summary exceeds session character budget")
            self._remember_sources(state, payload)
        except Exception as exc:
            payload = {"text": "", "records": [], "error": f"{type(exc).__name__}: {exc}"[:300]}
        text = str(payload.get("text") or "")
        digest = hashlib.sha256(text.encode()).hexdigest()
        state["used_chars"] += len(text)
        payload["text_sha256"] = digest
        payload["source"] = "agent_query_skillbook"
        payload["session_budget"] = {"call_index": index, "call_limit": call_limit,
            "soft": int(self.settings["budget_chars"]), "used": state["used_chars"],
            "overflow": max(0, state["used_chars"]-int(self.settings["budget_chars"]))}
        attempt.update(status=("partial" if payload.get("status") == "partial" else
                               "failed" if payload.get("error") else "completed"),
                       text_sha256=digest, result=payload)
        self._write_state(state)
        self._project("experience_recall_calls", index, {"query_text": query, **payload})
        latest = self.workspace / "task" / "experience_recall.json"
        if not latest.resolve().is_relative_to(self.workspace):
            raise ValueError("experience projection escapes the current workspace")
        atomic_write_json(latest, {"query_text": query, **payload})
        return payload

    def _read_source(self, state, identity, paths, page=None):
        sb_cfg = self.settings.get("skillbook") or {}
        raw_limit = self.settings.get("max_source_calls")
        if raw_limit is None:
            raw_limit = sb_cfg.get("max_source_calls")
        call_limit = 4 if raw_limit is None else int(raw_limit)
        if call_limit <= 0:
            return self._error("experience source reading is disabled (max_source_calls=0)")
        decoupled = bool(
            self.settings.get("decoupled_source_quotas")
            if "decoupled_source_quotas" in self.settings
            else sb_cfg.get("decoupled_source_quotas", True)
        )
        t1_limit = int(
            self.settings.get("tier1_max_source_calls")
            if self.settings.get("tier1_max_source_calls") is not None
            else sb_cfg.get("tier1_max_source_calls", 1)
        )
        t2_limit = int(
            self.settings.get("tier2_max_source_calls")
            if self.settings.get("tier2_max_source_calls") is not None
            else sb_cfg.get("tier2_max_source_calls", 4)
        )
        if decoupled and (t1_limit + t2_limit) <= 0:
            return self._error("experience source reading is disabled (tier1+tier2 limits=0)")

        option = state["source_records"].get(identity)
        if not option or option.get("complete") is not True:
            return self._error("source record was not completely parsed in this session's recall")
        record = option["record"]
        if record.get("hardware") != self.settings["hardware"]:
            return self._error("source record hardware does not match this session")
        channel = str(option.get("origin_channel") or "pattern_recipe")
        is_tier1 = channel == "knowledge"
        calls = state["source_calls"]
        is_manifest_only = (paths is not None and len(paths) == 0)

        if decoupled:
            t1_charged = [
                c for c in calls
                if not c.get("manifest_only") and c.get("origin_channel") == "knowledge"
            ]
            t2_charged = [
                c for c in calls
                if not c.get("manifest_only") and c.get("origin_channel") != "knowledge"
            ]
            chan_limit = t1_limit if is_tier1 else t2_limit
            chan_used_before = len(t1_charged) if is_tier1 else len(t2_charged)
            chan_label = "tier1 (knowledge)" if is_tier1 else "tier2 (pattern_recipe)"
            if not is_manifest_only and chan_used_before >= chan_limit:
                return self._error(
                    f"experience source call budget exhausted ({chan_limit} per session for {chan_label})"
                )
            charged_index = chan_used_before if is_manifest_only else chan_used_before + 1
            t1_used_after = len(t1_charged) + (0 if is_manifest_only or not is_tier1 else 1)
            t2_used_after = len(t2_charged) + (0 if is_manifest_only or is_tier1 else 1)
            budget_view = {
                "mode": "decoupled",
                "channel": channel,
                "call_index": charged_index,
                "call_limit": chan_limit,
                "tier1": {"used": t1_used_after, "limit": t1_limit},
                "tier2": {"used": t2_used_after, "limit": t2_limit},
                "manifest_exempt": is_manifest_only,
                "max_chars_per_call": MAX_SOURCE_EXCERPT_CHARS,
            }
        else:
            charged_calls = [c for c in calls if not c.get("manifest_only")]
            if not is_manifest_only and len(charged_calls) >= call_limit:
                return self._error(f"experience source call budget exhausted ({call_limit} per session)")
            charged_index = len(charged_calls) if is_manifest_only else len(charged_calls) + 1
            budget_view = {
                "mode": "shared",
                "channel": channel,
                "call_index": charged_index,
                "call_limit": call_limit,
                "manifest_exempt": is_manifest_only,
                "max_chars_per_call": MAX_SOURCE_EXCERPT_CHARS,
            }

        index = len(calls) + 1
        attempt = {"call_index": index, "record_id": identity, "paths": paths, "page": page,
                   "source_ref": record.get("source_ref"), "manifest_only": is_manifest_only,
                   "origin_channel": channel, "status": "pending"}
        calls.append(attempt)
        self._write_state(state)  # failures and interrupted reads remain charged
        duplicate = next((call for call in calls[:-1]
                          if call.get("status") == "completed"
                          and call.get("source_ref") == record.get("source_ref")
                          and (call["result"].get("complete") is True or
                               (paths is not None and call.get("page") == page and set(paths).issubset(
                                   call["result"].get("selected_paths", []))))), None)
        try:
            if duplicate:
                first = duplicate["result"]
                payload = {"status": "already_delivered", "text": "", "record_id": identity,
                           "result_ref": first["result_ref"],
                           "first_call_index": duplicate["call_index"],
                           "content_sha256": first.get("content_sha256"),
                           "archive_sha256": first.get("archive_sha256"),
                           "selected_paths": first.get("selected_paths"),
                           "complete": False,
                           "note": "No source body returned; inspect the referenced first result."}
            else:
                source = self.publisher.recall_source_loader(record, paths=paths, **({"page": page} if page is not None else {}))
                if len(source.get("text", "")) > MAX_SOURCE_EXCERPT_CHARS:
                    raise ValueError("source response exceeds 128000 characters")
                payload = {**source, "status": "ok", "record_id": identity,
                           "origin_channel": channel,
                           "hardware": record["hardware"],
                           "note": "Full manifest includes unselected files. Follow kernel, host, launch "
                                   "and build dependencies; partial file selections are not complete source."}
                payload["result_ref"] = str(self.workspace / "task" / "experience_source_calls" / f"{index:04d}.json")
            payload["source_budget"] = dict(budget_view)
            self._project("experience_source_calls", index, payload)
            attempt.update(status="completed", result=payload)
        except Exception as exc:
            payload = self._error(f"{type(exc).__name__}: {exc}"[:300])
            payload.update(record_id=identity, source_budget=dict(budget_view))
            attempt.update(status="failed", result=payload)
            self._project("experience_source_calls", index, payload)
        self._write_state(state)
        return payload

    def call(self, name: str, arguments: dict) -> dict:
        if name not in (TOOL_NAME, SOURCE_TOOL_NAME):
            return self._error("unknown experience tool")
        if name == TOOL_NAME:
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip() or len(query) > 2000:
                return self._error("query must contain 1–2000 characters")
        else:
            identity, paths = arguments.get("record_id"), arguments.get("paths")
            if not isinstance(identity, str) or not identity or len(identity) > 512:
                return self._error("record_id must identify a record returned by recall")
            if paths is not None and (not isinstance(paths, list)
                    or any(not isinstance(p, str) or not p for p in paths)
                    or len(set(paths)) != len(paths)):
                return self._error("paths must be unique exact archive paths")
            page = arguments.get("page")
            if page is not None and (type(page) is not int or page < 0 or not paths or len(paths) != 1):
                return self._error("page requires one exact file path and a nonnegative integer")
        with self.state_path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = self._read_state()
            except (OSError, ValueError) as exc:
                return self._error(f"experience recall state unavailable: {exc}")
            if name == SOURCE_TOOL_NAME:
                response = self._read_source(state, identity, paths, arguments.get("page"))
            else:
                response = self._recall(state, query)
            total_calls = len(state.get("calls") or ()) + len(state.get("source_calls") or ())
            return attach_wrapup_warning(response, self.session_clock, tool_calls_used=total_calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--settings-sha256", required=True)
    parser.add_argument("--session-clock", type=Path, default=None)
    args = parser.parse_args()
    service = ExperienceRecall(args.settings, args.settings_sha256, session_clock=args.session_clock)
    StdioMCP("experience", TOOLS, service.call).run()


if __name__ == "__main__":
    main()
