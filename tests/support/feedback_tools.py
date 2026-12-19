"""Reusable feedback tools fixtures."""

from __future__ import annotations


from pathlib import Path

from types import SimpleNamespace


from cannbench_adapter.agent_feedback import (
    FEEDBACK_SCHEMA_VERSION,
    AgentFeedbackRunner,
)


class _StubRunner(AgentFeedbackRunner):
    """Runner with the task/profile fixtures stripped, for status classification."""

    def __init__(self, report_root: Path) -> None:
        self.profile = SimpleNamespace(
            repository=Path("/repo"), docker_image="IMG", host_mode=False
        )
        self.command_timeout = 60
        self.device = 0
        self.workspace = Path("/ws")
        self.report_root = report_root

    @property
    def source_digest(self) -> str:
        return "a" * 64

    def _static_result(self) -> dict:
        return {
            "schema_version": FEEDBACK_SCHEMA_VERSION,
            "operator": "Cummin",
            "source_sha256": self.source_digest,
            "static_validation": {"valid": True, "errors": [], "warnings": []},
        }

    def _root(self) -> Path:
        return self.report_root / "agent_feedback" / "stub"

    def _snapshot(self, directory: Path) -> Path:
        target = directory / "submission"
        target.mkdir(parents=True, exist_ok=True)
        source = Path(self.workspace) / "submission"
        if source.is_dir():
            import shutil

            shutil.copytree(source, target, dirs_exist_ok=True)
        return target

    def _compile_command(self, snapshot: Path, check_script: Path) -> list[str]:
        return ["true"]
