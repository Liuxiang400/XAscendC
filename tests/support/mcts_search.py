"""Reusable mcts search fixtures."""

from __future__ import annotations


from control_plane.controllers.mcts.config import MCTSConfig


from control_plane.controllers.mcts.tree import SearchTree


def make_config(**overrides) -> MCTSConfig:
    return MCTSConfig(**overrides)


def quick_tree() -> SearchTree:
    return SearchTree()
