"""Match runner with alternating colours and 95% Wilson confidence intervals."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from go9.engine.board import BLACK, EMPTY, WHITE, GoBoard
from go9.engine.scoring import ScoreResult, tromp_taylor_score
from go9.players.base import Player


def wilson_ci(wins: float, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) for proportion wins/total."""
    if total <= 0:
        return (0.0, 1.0)
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    )
    return (max(0.0, center - half_width), min(1.0, center + half_width))


@dataclass(frozen=True)
class GameResult:
    """Outcome and timing summary of a single 9x9 Go game."""

    winner: int
    score: ScoreResult
    moves: int
    black_time_s: float
    white_time_s: float
    black_moves: int
    white_moves: int


@dataclass(frozen=True)
class MatchStats:
    """Aggregated match statistics for Player A vs Player B with colour alternation."""

    player_a: str
    player_b: str
    num_games: int
    wins_a: int
    wins_b: int
    draws: int
    win_rate_a: float
    ci95_low_a: float
    ci95_high_a: float
    avg_moves: float
    avg_margin_a: float
    avg_time_per_move_a_s: float
    avg_time_per_move_b_s: float
    wins_a_as_black: int
    wins_a_as_white: int


def play_single_game(
    black_player: Player,
    white_player: Player,
    board_size: int = 9,
    max_moves: int = 200,
    komi: float = 7.0,
) -> GameResult:
    """Play a single complete game between ``black_player`` and ``white_player``."""
    board = GoBoard(size=board_size, max_moves=max_moves)
    black_time = 0.0
    white_time = 0.0
    black_moves = 0
    white_moves = 0

    while not board.game_over:
        if board.to_play == BLACK:
            t0 = time.perf_counter()
            move = black_player.select_move(board)
            black_time += time.perf_counter() - t0
            black_moves += 1
        else:
            t0 = time.perf_counter()
            move = white_player.select_move(board)
            white_time += time.perf_counter() - t0
            white_moves += 1
        board.play(move)

    score = tromp_taylor_score(board, komi=komi)
    return GameResult(
        winner=score.winner,
        score=score,
        moves=board.move_count,
        black_time_s=black_time,
        white_time_s=white_time,
        black_moves=black_moves,
        white_moves=white_moves,
    )


def play_match(
    player_a: Player,
    player_b: Player,
    num_games: int = 50,
    board_size: int = 9,
    max_moves: int = 200,
    komi: float = 7.0,
) -> MatchStats:
    """Play ``num_games`` alternating colours between ``player_a`` and ``player_b``.

    Even-indexed games place ``player_a`` as Black; odd-indexed games place
    ``player_a`` as White.
    """
    wins_a = 0
    wins_b = 0
    draws = 0
    wins_a_as_black = 0
    wins_a_as_white = 0
    total_moves = 0
    total_margin_a = 0.0
    total_time_a = 0.0
    total_moves_a = 0
    total_time_b = 0.0
    total_moves_b = 0

    for g in range(num_games):
        a_is_black = g % 2 == 0
        if a_is_black:
            res = play_single_game(
                player_a, player_b, board_size=board_size, max_moves=max_moves, komi=komi
            )
            total_time_a += res.black_time_s
            total_moves_a += res.black_moves
            total_time_b += res.white_time_s
            total_moves_b += res.white_moves
            total_margin_a += res.score.margin
            if res.winner == BLACK:
                wins_a += 1
                wins_a_as_black += 1
            elif res.winner == WHITE:
                wins_b += 1
            else:
                draws += 1
        else:
            res = play_single_game(
                player_b, player_a, board_size=board_size, max_moves=max_moves, komi=komi
            )
            total_time_a += res.white_time_s
            total_moves_a += res.white_moves
            total_time_b += res.black_time_s
            total_moves_b += res.black_moves
            total_margin_a -= res.score.margin
            if res.winner == WHITE:
                wins_a += 1
                wins_a_as_white += 1
            elif res.winner == BLACK:
                wins_b += 1
            else:
                draws += 1
        total_moves += res.moves

    effective_wins_a = wins_a + 0.5 * draws
    win_rate_a = effective_wins_a / num_games if num_games > 0 else 0.0
    ci_low, ci_high = wilson_ci(effective_wins_a, num_games)

    return MatchStats(
        player_a=player_a.name,
        player_b=player_b.name,
        num_games=num_games,
        wins_a=wins_a,
        wins_b=wins_b,
        draws=draws,
        win_rate_a=win_rate_a,
        ci95_low_a=ci_low,
        ci95_high_a=ci_high,
        avg_moves=total_moves / num_games if num_games > 0 else 0.0,
        avg_margin_a=total_margin_a / num_games if num_games > 0 else 0.0,
        avg_time_per_move_a_s=(
            total_time_a / total_moves_a if total_moves_a > 0 else 0.0
        ),
        avg_time_per_move_b_s=(
            total_time_b / total_moves_b if total_moves_b > 0 else 0.0
        ),
        wins_a_as_black=wins_a_as_black,
        wins_a_as_white=wins_a_as_white,
    )
