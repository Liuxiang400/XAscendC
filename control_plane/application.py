"""Application lifecycle coordinating controller selection, run identity and reporting."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from cannbench_adapter.config import DEFAULT_PROFILE
from control_plane.configuration import DEFAULT_CONFIG, ResolvedConfig
from control_plane.contracts.run import RunIdentity, RunResult
from control_plane.controllers.base import Controller
from control_plane.reporting import RunReporter

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RunApplication:
    """Manages the full lifecycle of an operator experiment run."""

    def run(
        self,
        *,
        condition: str,
        operator: str,
        device: int = 0,
        config_path: Optional[Path] = None,
        profile_path: Optional[Path] = None,
        lock_path: Optional[Path] = None,
        run_dir: Optional[Path] = None,
    ) -> RunResult:
        config_path = Path(config_path or DEFAULT_CONFIG)
        profile_path = Path(profile_path or config_path or DEFAULT_PROFILE)
        resolved = ResolvedConfig.resolve(config_path, condition=condition, logical_device=device)

        if not run_dir:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            slug = operator.lower().replace("_", "-")
            run_dir = ROOT / "artifacts" / resolved.controller_kind / condition / slug / ts
        run_dir = Path(run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        identity = RunIdentity(
            operator=operator,
            condition=condition,
            run_id=run_dir.name,
            run_dir=run_dir,
            device=resolved.physical_device,
            config_hash=resolved.config_hash,
        )

        controller = self._build_controller(
            resolved.controller_kind,
            condition=condition,
            operator=operator,
            device=device,
            config_path=config_path,
            profile_path=profile_path,
            lock_path=lock_path,
            run_dir=run_dir,
        )
        result = controller.run()
        result.run_identity = identity

        RunReporter.write_summary_report(run_dir, result)
        return result

    @staticmethod
    def _build_controller(
        kind: str,
        *,
        condition: str,
        operator: str,
        device: int,
        config_path: Path,
        profile_path: Path,
        lock_path: Optional[Path],
        run_dir: Path,
    ) -> Controller:
        """Select the controller implementation for the configured run kind."""
        if kind == "mcts":
            from control_plane.controllers.run_mcts_session import MctsSessionController

            return MctsSessionController(
                condition=condition,
                operator=operator,
                device=device,
                config_path=config_path,
                profile_path=profile_path,
                lock_path=lock_path,
                run_dir=run_dir,
            )
        raise ValueError(f"unsupported controller kind: {kind!r}")
