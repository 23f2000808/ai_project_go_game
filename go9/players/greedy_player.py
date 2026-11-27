"""Greedy capture-and-escape baseline player for 9x9 Go."""

from __future__ import annotations

import random
from typing import Optional

from go9.engine.board import EMPTY, GoBoard, opponent
from go9.players.base import eye_aware_random_move


class GreedyPlayer:
    """Tactical greedy baseline:

    1. Capture the largest possible opponent group(s) in atari if legal.
    2. Otherwise save the largest own group in atari by extending to >= 2 liberties.
    3. Otherwise fall back to eye-aware uniform random play.
    """

    def __init__(self, seed: Optional[int] = None, name: str = "Greedy") -> None:
        self.name = name
        self.rng = random.Random(seed)

    def select_move(self, board: GoBoard) -> int:
        """Select a greedy tactical move or fall back to eye-aware random play."""
        if board.game_over:
            raise ValueError("Cannot select a move when the game is over.")

        color = board.to_play
        opp = opponent(color)
        grid = board.grid
        n = board.num_intersections

        visited_opp = [False] * n
        visited_own = [False] * n

        # Map liberty intersection -> total opponent stones captured by playing there.
        capture_gains: dict[int, int] = {}
        # Map liberty intersection -> max own atari group size touching that liberty.
        save_candidates: dict[int, int] = {}

        for pos in range(n):
            val = grid[pos]
            if val == opp and not visited_opp[pos]:
                group, liberties = board.get_group_and_liberties(pos)
                for g in group:
                    visited_opp[g] = True
                if len(liberties) == 1:
                    lib = next(iter(liberties))
                    capture_gains[lib] = capture_gains.get(lib, 0) + len(group)
            elif val == color and not visited_own[pos]:
                group, liberties = board.get_group_and_liberties(pos)
                for g in group:
                    visited_own[g] = True
                if len(liberties) == 1:
                    lib = next(iter(liberties))
                    prev = save_candidates.get(lib, 0)
                    if len(group) > prev:
                        save_candidates[lib] = len(group)

        # 1. Capture if possible (preferring largest total capture).
        if capture_gains:
            best_gain = -1
            best_caps: list[int] = []
            for lib, gain in capture_gains.items():
                if not board.is_legal(lib, color):
                    continue
                if gain > best_gain:
                    best_gain = gain
                    best_caps = [lib]
                elif gain == best_gain:
                    best_caps.append(lib)
            if best_caps:
                return self.rng.choice(best_caps)

        # 2. Save own group in atari if playing its sole liberty yields >= 2 liberties.
        if save_candidates:
            best_size = -1
            best_saves: list[int] = []
            for lib, gsize in save_candidates.items():
                if not board.is_legal(lib, color):
                    continue
                probe = board.copy()
                probe.play(lib)
                _, new_libs = probe.get_group_and_liberties(lib)
                if len(new_libs) >= 2:
                    if gsize > best_size:
                        best_size = gsize
                        best_saves = [lib]
                    elif gsize == best_size:
                        best_saves.append(lib)
            if best_saves:
                return self.rng.choice(best_saves)

        # 3. Eye-aware random legal fallback.
        return eye_aware_random_move(board, self.rng)
