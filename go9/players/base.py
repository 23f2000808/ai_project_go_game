"""Base player interface and fast eye-aware random move selection."""

from __future__ import annotations

import random
from typing import Protocol

from go9.engine.board import EMPTY, PASS, GoBoard


class Player(Protocol):
    """Protocol implemented by all 9x9 Go agents."""

    name: str

    def select_move(self, board: GoBoard) -> int:
        """Choose a legal move (0..80 or PASS) for ``board.to_play``."""
        ...


def eye_aware_random_move(board: GoBoard, rng: random.Random) -> int:
    """Select a uniformly random legal move that does not fill an own single-point eye.

    Passes only when no legal non-eye intersection exists. Sampling empty
    intersections uniformly without replacement via swap-pop yields an exact
    uniform distribution over all legal non-eye moves while avoiding scanning
    all 81 intersections on every playout step.
    """
    if board.game_over:
        raise ValueError("Cannot select a move when the game is over.")

    grid = board.grid
    color = board.to_play
    empty = [pos for pos, val in enumerate(grid) if val == EMPTY]
    remaining = len(empty)

    while remaining > 0:
        idx = int(rng.random() * remaining)
        pos = empty[idx]
        remaining -= 1
        empty[idx] = empty[remaining]

        if not board.is_single_point_eye(pos, color) and board.is_legal(pos, color):
            return pos

    return PASS


def play_eye_aware_random_move(board: GoBoard, rng: random.Random) -> int:
    """Select and immediately play an eye-aware random move in one legality pass."""
    grid = board.grid
    color = board.to_play
    empty = [pos for pos, val in enumerate(grid) if val == EMPTY]
    remaining = len(empty)

    while remaining > 0:
        idx = int(rng.random() * remaining)
        pos = empty[idx]
        remaining -= 1
        empty[idx] = empty[remaining]

        if not board.is_single_point_eye(pos, color) and board.try_play(pos):
            return pos

    board.try_play(PASS)
    return PASS
