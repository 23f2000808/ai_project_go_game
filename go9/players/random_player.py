"""Eye-aware random baseline player for 9x9 Go."""

from __future__ import annotations

import random
from typing import Optional

from go9.engine.board import GoBoard
from go9.players.base import eye_aware_random_move


class RandomPlayer:
    """Baseline agent playing uniformly random legal moves, avoiding own single-point eyes."""

    def __init__(self, seed: Optional[int] = None, name: str = "Random") -> None:
        self.name = name
        self.rng = random.Random(seed)

    def select_move(self, board: GoBoard) -> int:
        """Select a uniformly random legal non-eye move, or PASS if none exist."""
        return eye_aware_random_move(board, self.rng)
