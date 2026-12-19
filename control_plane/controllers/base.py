"""Controller minimal protocol."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from control_plane.contracts.run import RunResult


@runtime_checkable
class Controller(Protocol):
    """Protocol for experiment controllers (linear and MCTS)."""

    def run(self) -> RunResult:
        """Run the controller session to completion or termination."""
        ...
