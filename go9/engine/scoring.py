"""Tromp-Taylor area scoring for Go."""

from __future__ import annotations

from dataclasses import dataclass

from go9.engine.board import BLACK, EMPTY, WHITE, GoBoard


@dataclass(frozen=True)
class ScoreResult:
    """Detailed breakdown of a Tromp-Taylor area score."""

    black_stones: int
    white_stones: int
    black_territory: int
    white_territory: int
    neutral_empty: int
    komi: float
    black_score: float
    white_score: float
    margin: float
    winner: int
    territory_map: list[int]

    @property
    def winner_name(self) -> str:
        """Return 'Black', 'White', or 'Draw'."""
        if self.winner == BLACK:
            return "Black"
        if self.winner == WHITE:
            return "White"
        return "Draw"


def tromp_taylor_score(board: GoBoard, komi: float = 7.0) -> ScoreResult:
    """Compute Tromp-Taylor area score for ``board`` with given ``komi``.

    Under Tromp-Taylor scoring, a player's score equals the number of intersections
    occupied by their stones plus the number of empty intersections in connected
    empty regions that reach only that player's color. White receives ``komi``.
    """
    grid = board.grid
    n = board.num_intersections
    neighbors = board._neighbors

    black_stones = 0
    white_stones = 0
    black_territory = 0
    white_territory = 0
    neutral_empty = 0

    territory_map = [EMPTY] * n
    visited = [False] * n

    for pos in range(n):
        val = grid[pos]
        if val == BLACK:
            black_stones += 1
            territory_map[pos] = BLACK
        elif val == WHITE:
            white_stones += 1
            territory_map[pos] = WHITE
        elif not visited[pos]:
            # Flood-fill connected empty region.
            region: list[int] = [pos]
            visited[pos] = True
            touches_black = False
            touches_white = False
            idx = 0
            while idx < len(region):
                curr = region[idx]
                idx += 1
                for nb in neighbors[curr]:
                    nb_val = grid[nb]
                    if nb_val == EMPTY:
                        if not visited[nb]:
                            visited[nb] = True
                            region.append(nb)
                    elif nb_val == BLACK:
                        touches_black = True
                    elif nb_val == WHITE:
                        touches_white = True

            if touches_black and not touches_white:
                black_territory += len(region)
                for p in region:
                    territory_map[p] = BLACK
            elif touches_white and not touches_black:
                white_territory += len(region)
                for p in region:
                    territory_map[p] = WHITE
            else:
                neutral_empty += len(region)

    black_score = float(black_stones + black_territory)
    white_score = float(white_stones + white_territory) + float(komi)
    margin = black_score - white_score
    if margin > 0:
        winner = BLACK
    elif margin < 0:
        winner = WHITE
    else:
        winner = EMPTY

    return ScoreResult(
        black_stones=black_stones,
        white_stones=white_stones,
        black_territory=black_territory,
        white_territory=white_territory,
        neutral_empty=neutral_empty,
        komi=float(komi),
        black_score=black_score,
        white_score=white_score,
        margin=margin,
        winner=winner,
        territory_map=territory_map,
    )
