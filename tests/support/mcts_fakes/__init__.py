"""Deterministic fake components for the Stage 1 closed loop (no LLM/NPU).

``fake_loop`` is deliberately not imported here so that
``python3 -m tests.support.mcts_fakes.fake_loop`` runs without the
runpy double-import warning.
"""

from .fake_evaluator import FakeEvaluator
from .fake_programmer import FakeProgrammer

__all__ = ["FakeEvaluator", "FakeProgrammer"]


def run_fake_search(*args, **kwargs):
    from .fake_loop import run_fake_search as _run

    return _run(*args, **kwargs)
