"""Stage 2 tests: RandomPlayer, GreedyPlayer, eye detection, and match runner."""

from go9.engine.board import BLACK, EMPTY, PASS, WHITE, GoBoard, coord_to_pos
from go9.players.greedy_player import GreedyPlayer
from go9.players.match import play_match
from go9.players.random_player import RandomPlayer
from tests.test_board import _place_stones


def test_single_point_eye_detection() -> None:
    board = GoBoard()
    # True corner eye at (0,0): Black at (0,1), (1,0), (1,1).
    _place_stones(board, [(0, 1), (1, 0), (1, 1)], [])
    assert board.is_single_point_eye(coord_to_pos(0, 0), BLACK)

    # False corner eye when diagonal (1,1) is White.
    board2 = GoBoard()
    _place_stones(board2, [(0, 1), (1, 0)], [(1, 1)])
    assert not board2.is_single_point_eye(coord_to_pos(0, 0), BLACK)

    # True interior eye at (4,4) with 1 White diagonal at (3,3) is still true eye.
    board3 = GoBoard()
    _place_stones(
        board3,
        [(3, 4), (5, 4), (4, 3), (4, 5), (3, 5), (5, 3), (5, 5)],
        [(3, 3)],
    )
    assert board3.is_single_point_eye(coord_to_pos(4, 4), BLACK)

    # False interior eye when 2 diagonals are White.
    board4 = GoBoard()
    _place_stones(
        board4,
        [(3, 4), (5, 4), (4, 3), (4, 5), (5, 3), (5, 5)],
        [(3, 3), (3, 5)],
    )
    assert not board4.is_single_point_eye(coord_to_pos(4, 4), BLACK)


def test_random_player_avoids_own_eye_and_passes_when_forced() -> None:
    board = GoBoard(size=5, max_moves=50)
    # Fill 5x5 board with Black except (0,0) which is a true eye for Black.
    blacks = [
        (r, c) for r in range(5) for c in range(5) if not (r == 0 and c == 0)
    ]
    _place_stones(board, blacks, [])
    board.to_play = BLACK
    player = RandomPlayer(seed=42)
    assert player.select_move(board) == PASS


def test_greedy_player_captures_and_saves_atari() -> None:
    # 1. Greedy captures an opponent group in atari.
    board = GoBoard()
    _place_stones(board, [(3, 4), (4, 3), (4, 5)], [(4, 4)])
    board.to_play = BLACK
    greedy = GreedyPlayer(seed=1)
    assert greedy.select_move(board) == coord_to_pos(5, 4)

    # 2. Greedy prefers larger capture over smaller capture.
    board2 = GoBoard()
    _place_stones(
        board2,
        [(0, 1), (3, 4), (3, 5), (4, 3), (4, 6), (5, 4)],
        [(0, 0), (4, 4), (4, 5)],
    )
    board2.to_play = BLACK
    assert greedy.select_move(board2) == coord_to_pos(5, 5)

    # 3. Greedy saves own stone in atari when no capture exists.
    board3 = GoBoard()
    _place_stones(board3, [(4, 4)], [(3, 4), (4, 3), (4, 5)])
    board3.to_play = BLACK
    assert greedy.select_move(board3) == coord_to_pos(5, 4)


def test_greedy_beats_random_in_match() -> None:
    greedy = GreedyPlayer(seed=10)
    rand = RandomPlayer(seed=20)
    stats = play_match(greedy, rand, num_games=30, board_size=9, max_moves=200, komi=7.0)
    assert stats.num_games == 30
    assert stats.wins_a + stats.wins_b + stats.draws == 30
    assert 0.0 <= stats.ci95_low_a <= stats.win_rate_a <= stats.ci95_high_a <= 1.0
    assert stats.win_rate_a > 0.65
    assert stats.avg_margin_a > 10.0
