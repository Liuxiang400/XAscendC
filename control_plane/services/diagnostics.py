"""Diagnostic service: controller-side profile collection.

The service owns the production ``CannBenchProfileCollector`` and its
persisted budgets.  Collection failures remain explicit statuses
(``disabled``/``unavailable``/``infrastructure_error``) and never become a
successful profile (INV-03); the controller only consumes the resulting
``ProfileCollection``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from control_plane.adapters.cannbench_profile import (
    CannBenchProfileCollector,
    ProfileCollection,
)


class DiagnosticService:
    """Collect and cache one representative hardware profile per planning."""

    def __init__(
        self,
        *,
        profile,
        task,
        condition: str,
        evaluation_root: Path,
        profile_root: Path,
        device: int | str,
        profiler_image: str,
        run_budget_path: Optional[Path] = None,
        max_collections: int = 0,
        planning_budget_root: Optional[Path] = None,
        max_collections_per_planning: int = 1,
        execute: bool = True,
    ) -> None:
        self.collector = CannBenchProfileCollector(
            profile=profile,
            task=task,
            condition=condition,
            evaluation_root=Path(evaluation_root),
            profile_root=Path(profile_root),
            device=device,
            profiler_image=profiler_image,
            run_budget_path=run_budget_path,
            max_collections=max_collections,
            planning_budget_root=planning_budget_root,
            max_collections_per_planning=max_collections_per_planning,
            execute=execute,
        )

    @property
    def collections(self) -> int:
        return self.collector.collections

    def representative_target_cases(
        self, formal_result: Mapping[str, Any], limit: int = 3
    ) -> tuple[int, ...]:
        return self.collector.representative_target_cases(formal_result, limit=limit)

    def collect(
        self,
        *,
        workspace: Path,
        source: bytes,
        source_sha256: str,
        formal_result: Mapping[str, Any],
        budget_key: str = "",
        deadline_monotonic: float | None = None,
    ) -> ProfileCollection:
        return self.collector.collect(
            workspace=workspace,
            source=source,
            source_sha256=source_sha256,
            formal_result=formal_result,
            budget_key=budget_key,
            deadline_monotonic=deadline_monotonic,
        )


__all__ = ["DiagnosticService"]
