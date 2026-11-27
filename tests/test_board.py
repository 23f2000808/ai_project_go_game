"""Stage 1 tests: 9x9 Go rules engine and Tromp-Taylor area scoring."""

import pytest

from go9.engine.board import (
    BLACK,
    EMPTY,
    PASS,
    WHITE,
    GoBoard,
    coord_to_pos,
    gtp_to_pos,
    pos_to_gtp,
)
from go9.engine.scoring import tromp_taylor_score


def _place_stones(board: GoBoard, black_coords: list[tuple[int, int]], white_coords: list[tuple[int, int]]) -> None:
    """Helper to set up arbitrary static positions for testing rules and scoring."""
    for r, c in black_coords:
        pos = coord_to_pos(r, c, board.size)
        board.grid[pos] = BLACK
        board.board_hash ^= board._zobrist_b[pos]
    for r, c in white_coords:
        pos = coord_to_pos(r, c, board.size)
        board.grid[pos] = WHITE
        board.board_hash ^= board._zobrist_w[pos]
    board.history = {board.board_hash}


def test_gtp_coordinate_roundtrip() -> None:
    for r in range(9):
        for c in range(9):
            pos = coord_to_pos(r, c)
            gtp = pos_to_gtp(pos)
            assert "I" not in gtp
            assert gtp_to_pos(gtp) == pos
    assert pos_to_gtp(PASS) == "PASS"
    assert gtp_to_pos("pass") == PASS


def test_single_stone_capture_center() -> None:
    board = GoBoard()
    # White stone at (4,4), surrounded on 3 sides by Black.
    _place_stones(board, [(3, 4), (4, 3), (4, 5)], [(4, 4)])
    board.to_play = BLACK
    captured = board.play(coord_to_pos(5, 4))
    assert captured == [coord_to_pos(4, 4)]
    assert board.grid[coord_to_pos(4, 4)] == EMPTY
    assert board.captures[BLACK] == 1


def test_multi_stone_capture() -> None:
    board = GoBoard()
    # White 2-stone chain at (4,4) and (4,5).
    white = [(4, 4), (4, 5)]
    black = [(3, 4), (3, 5), (4, 3), (4, 6), (5, 4)]
    _place_stones(board, black, white)
    board.to_play = BLACK
    captured = board.play(coord_to_pos(5, 5))
    assert set(captured) == {coord_to_pos(4, 4), coord_to_pos(4, 5)}
    assert board.grid[coord_to_pos(4, 4)] == EMPTY
    assert board.grid[coord_to_pos(4, 5)] == EMPTY
    assert board.captures[BLACK] == 2


def test_capture_in_corner() -> None:
    board = GoBoard()
    _place_stones(board, [(0, 1)], [(0, 0)])
    board.to_play = BLACK
    captured = board.play(coord_to_pos(1, 0))
    assert captured == [coord_to_pos(0, 0)]
    assert board.grid[coord_to_pos(0, 0)] == EMPTY


def test_capture_on_edge() -> None:
    board = GoBoard()
    _place_stones(board, [(0, 3), (0, 5)], [(0, 4)])
    board.to_play = BLACK
    captured = board.play(coord_to_pos(1, 4))
    assert captured == [coord_to_pos(0, 4)]
    assert board.grid[coord_to_pos(0, 4)] == EMPTY


def test_suicide_rejected_single_and_group() -> None:
    board = GoBoard()
    # Corner (0,0) surrounded by White -> Black cannot play there.
    _place_stones(board, [], [(0, 1), (1, 0)])
    board.to_play = BLACK
    assert not board.is_legal(coord_to_pos(0, 0))
    with pytest.raises(ValueError):
        board.play(coord_to_pos(0, 0))

    # Multi-stone suicide: Black at (0,0) has 1 liberty at (0,1), surrounded by White.
    board2 = GoBoard()
    _place_stones(board2, [(0, 0)], [(1, 0), (1, 1), (0, 2)])
    board2.to_play = BLACK
    assert not board2.is_legal(coord_to_pos(0, 1))


def test_suicide_allowed_when_it_captures() -> None:
    board = GoBoard()
    # White surrounds (0,0), EXCEPT White at (0,1) only has 1 liberty at (0,0).
    # White stones: (0,1) surrounded by Black at (0,2), (1,1); and White at (1,0) surrounded?
    # Setup: White at (0,1) has Black neighbors at (0,2), (1,1). Black also at (1,0).
    # Then (0,0) has neighbors (0,1)=White and (1,0)=Black? Wait: if (1,0)=Black, (0,0) is adjacent to Black.
    # Make (0,0) surrounded ONLY by White: White at (0,1) and (1,0).
    # Give White at (0,1) zero other liberties (Black at (0,2) and (1,1)),
    # and White at (1,0) has a liberty at (2,0) so it survives.
    # Playing Black at (0,0) has no empty neighbors and no friendly neighbors,
    # yet is LEGAL because it captures White (0,1).
    _place_stones(board, [(0, 2), (1, 1)], [(0, 1), (1, 0)])
    board.to_play = BLACK
    assert board.is_legal(coord_to_pos(0, 0))
    captured = board.play(coord_to_pos(0, 0))
    assert captured == [coord_to_pos(0, 1)]
    assert board.grid[coord_to_pos(0, 0)] == BLACK


def test_ko_rule_and_superko() -> None:
    board = GoBoard()
    # Classic ko shape around (4,4) and (4,5):
    # Black at (3,4), (5,4), (4,3)
    # White at (3,5), (5,5), (4,6), (4,4)
    _place_stones(
        board,
        [(3, 4), (5, 4), (4, 3)],
        [(3, 5), (5, 5), (4, 6), (4, 4)],
    )
    board.to_play = BLACK
    ko_capture = coord_to_pos(4, 5)
    ko_recapture = coord_to_pos(4, 4)

    cap = board.play(ko_capture)
    assert cap == [ko_recapture]
    assert board.ko_point == ko_recapture
    # Immediate recapture by White at (4,4) is illegal.
    assert not board.is_legal(ko_recapture)
    with pytest.raises(ValueError):
        board.play(ko_recapture)

    # White plays a ko threat elsewhere, Black answers elsewhere, then White can recapture.
    board.play(coord_to_pos(0, 0))
    board.play(coord_to_pos(0, 1))
    assert board.is_legal(ko_recapture)
    cap2 = board.play(ko_recapture)
    assert cap2 == [ko_capture]


def test_two_pass_ending_and_max_moves() -> None:
    board = GoBoard()
    board.play(coord_to_pos(4, 4))
    board.play(PASS)
    assert not board.game_over
    assert board.consecutive_passes == 1
    # Playing a stone resets consecutive passes.
    board.play(coord_to_pos(2, 2))
    assert board.consecutive_passes == 0
    board.play(PASS)
    assert not board.game_over
    board.play(PASS)
    assert board.game_over
    assert board.legal_moves() == []

    # Max moves limit ends the game.
    small = GoBoard(size=5, max_moves=3)
    small.play(coord_to_pos(0, 0, 5))
    small.play(coord_to_pos(0, 1, 5))
    assert not small.game_over
    small.play(coord_to_pos(0, 2, 5))
    assert small.game_over


def test_tromp_taylor_scoring_handmade_positions() -> None:
    # Empty board: 0 territory each, White wins by komi 7.0.
    empty_board = GoBoard()
    res_empty = tromp_taylor_score(empty_board, komi=7.0)
    assert res_empty.black_score == 0.0
    assert res_empty.white_score == 7.0
    assert res_empty.neutral_empty == 81
    assert res_empty.winner == WHITE

    # Split 9x9 board vertically: Black stones on col 3, White stones on col 5.
    # Cols 0..2 (27 pts) = Black territory, Col 3 (9 pts) = Black stones -> 36.
    # Col 4 (9 pts) = neutral (touches both).
    # Col 5 (9 pts) = White stones, Cols 6..8 (27 pts) = White territory -> 36 + 7.0 = 43.0.
    board = GoBoard()
    black_wall = [(r, 3) for r in range(9)]
    white_wall = [(r, 5) for r in range(9)]
    _place_stones(board, black_wall, white_wall)
    res = tromp_taylor_score(board, komi=7.0)
    assert res.black_stones == 9
    assert res.black_territory == 27
    assert res.white_stones == 9
    assert res.white_territory == 27
    assert res.neutral_empty == 9
    assert res.black_score == 36.0
    assert res.white_score == 43.0
    assert res.winner == WHITE

    # Copy preserves independence.
    copy_b = board.copy()
    copy_b.play(coord_to_pos(0, 0))
    assert board.grid[coord_to_pos(0, 0)] == EMPTY

    # try_play agrees with is_legal/play on legal and illegal moves.
    assert not copy_b.try_play(coord_to_pos(0, 0))
    assert copy_b.try_play(coord_to_pos(0, 1))
    assert copy_b.grid[coord_to_pos(0, 1)] == WHITE
