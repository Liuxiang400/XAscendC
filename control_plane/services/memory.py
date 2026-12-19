"""Branch-scoped search memory; shared experience uses the agent MCP tool."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from control_plane.contracts.evidence import (
    PARTIAL_STATUSES,
    SUCCESS,
    is_failed,
)
from control_plane.memory.excerpts import _planner_memory_excerpt
from control_plane.memory.query import RecallQuery
from control_plane.memory.search_memory import SearchMemory


def _empty_budget(used: int = 0) -> Dict[str, Any]:
    return {"soft": 0, "used": used, "overflow": 0, "top1_forced": False}


@dataclass
class MemoryService:
    """Projects the run's branch-scoped Search Memory into role inputs."""

    search_memory: Optional[SearchMemory] = None
    memory_agent: Optional[Any] = None

    @staticmethod
    def _stamp(result: Dict[str, Any], text: str, source: str) -> Dict[str, Any]:
        """Bind the exact injected text identity to the recall audit."""
        result["text"] = text
        result["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        result["source"] = source
        return result

    def planner_recall(self, query: RecallQuery) -> Dict[str, Any]:
        """Inject branch-local facts; shared experience is queried by the agent."""
        if self.search_memory is None:
            return {}
        try:
            text = _planner_memory_excerpt(self.search_memory)
        except Exception:
            text = ""
        if not text:
            return {}
        payload = {"records": [], "skipped": [], "budget": _empty_budget(len(text)),
                   "audit": {"source": "search_memory"}}
        return self._stamp(payload, text, "search_memory")

    def planner_excerpt(self, query: RecallQuery) -> str:
        return str(self.planner_recall(query).get("text") or "")

    def programmer_recall(
        self, query: RecallQuery, tree: Any, node_id: str
    ) -> Dict[str, Any]:
        """Return branch-scoped run facts without a shared-library query."""
        text = ""
        if self.search_memory is not None:
            try:
                text = str(self.search_memory.excerpt(tree, node_id) or "")
            except Exception:
                text = ""
        if not text:
            return {}
        payload = {"records": [], "skipped": [], "budget": _empty_budget(len(text)),
                   "audit": {"source": "search_memory"}, "search_memory_excerpt": text}
        return self._stamp(payload, text, "search_memory")

    def programmer_excerpt(
        self, query: RecallQuery, tree: Any, node_id: str
    ) -> str:
        return str(self.programmer_recall(query, tree, node_id).get("text") or "")

    def record_proposal(
        self,
        iteration: int,
        node_snapshot: Mapping[str, Any],
        plan: Optional[Mapping[str, Any]],
    ) -> None:
        """Ask the MemoryAgent for a patch; a failing agent never stops the search."""
        if self.memory_agent is None or self.search_memory is None:
            return
        try:
            items = self.memory_agent.propose(
                {
                    "iteration": iteration,
                    "node": node_snapshot,
                    "plan": plan,
                }
            )
        except Exception:
            return
        for item in items or []:
            if not isinstance(item, Mapping):
                continue
            self.search_memory.add(
                iteration,
                str(node_snapshot.get("node_id", "")),
                str(item.get("kind") or ""),
                str(item.get("text") or ""),
            )

    def record_node(
        self,
        node_id: str,
        parent_id: str,
        plan_id: str,
        status: str,
        speedup: Optional[float] = None,
        strategy_summary: str = "",
    ) -> None:
        if not self.search_memory:
            return
        text = f"{node_id} {status} plan={plan_id}"
        if speedup is not None:
            text += f" speedup={speedup:.3f}"
        if strategy_summary:
            text += f" {strategy_summary}"
        self.search_memory.add(0, node_id, "search_findings", text)


class MemoryAgent:
    """Interface: one attached-candidate snapshot -> memory patch items."""

    def propose(self, context: Mapping[str, Any]) -> List[Dict[str, str]]:
        raise NotImplementedError


class DeterministicMemoryAgent(MemoryAgent):
    """Pure snapshot->patch derivation; keeps memory reproducible on replay."""

    def propose(self, context: Mapping[str, Any]) -> List[Dict[str, str]]:
        node = context.get("node") or {}
        iteration = int(context.get("iteration") or 0)
        plan = context.get("plan")
        status = str(node.get("status") or "")
        mode = str(node.get("generation_mode") or "")
        items: List[Dict[str, str]] = []

        line = (
            f"iteration {iteration}: {mode} candidate "
            f"{node.get('node_id', '?')} evaluated as {status}"
        )
        if node.get("speedup") is not None:
            line += f" (speedup {node['speedup']:.3f})"
        items.append({"kind": "search_findings", "text": line})

        if status == SUCCESS:
            summary = str(node.get("strategy_summary") or "").strip()
            if not summary:
                bits = [f"{mode} candidate {node.get('node_id', '?')} passed"]
                if node.get("architecture_family"):
                    bits.append(f"architecture {node['architecture_family']}")
                if node.get("speedup") is not None:
                    bits.append(f"speedup {node['speedup']:.3f}")
                bits.append("agent session provided no SUMMARY paragraph")
                summary = "; ".join(bits)
            items.append(
                {
                    "kind": "successful_patterns",
                    "text": f"[agent description; correctness verified, mechanism unverified; source={node.get('source_sha256', '')}] " + summary[:400],
                }
            )
        elif status in PARTIAL_STATUSES:
            observed = node.get("observed_cases") or []
            slowest = observed[0] if observed else {}
            case = slowest.get("case_number", slowest.get("case_id", "?"))
            elapsed = slowest.get("elapsed_us")
            text = (
                f"formal correctness passed; formal performance incomplete "
                f"({node.get('performance_status') or 'performance_early_stop'})"
            )
            if elapsed is not None:
                text += f"; observed case {case} at {elapsed} us"
            text += (
                f"; src={node.get('source_sha256', '')}. Complete formal performance "
                "measurement before drawing conclusions about speed or its cause."
            )
            items.append({"kind": "search_findings", "text": text})
        elif is_failed(status):
            message = str(node.get("evaluation_message") or "").strip()
            text = f"{status} at {node.get('node_id', '?')}"
            if message:
                text += f": {message[:400]}"
            items.append({"kind": "errors_and_corrections", "text": text})

        if isinstance(plan, Mapping) and plan.get("title"):
            items.append(
                {
                    "kind": "learnings",
                    "text": (
                        f"[assigned plan {plan.get('plan_id', '?')}; "
                        f"execution unverified; source={node.get('source_sha256', '')}] "
                        f"{str(plan.get('bottleneck_kind') or 'unknown')} bottleneck -- "
                        f"{str(plan.get('title')).strip()[:300]}"
                    ),
                }
            )
        return items
