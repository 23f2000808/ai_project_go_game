"""Stage 3 & Stage 4 tests: UCT MCTS, RAVE/AMAF backpropagation, and tactical sanity."""

from go9.engine.board import BLACK, EMPTY, WHITE, GoBoard, coord_to_pos
from go9.players.mcts import MCTSPlayer, _MCTSNode
from go9.players.random_player import RandomPlayer
from tests.test_board import _place_stones


def test_mcts_reproducibility_with_seed() -> None:
    board = GoBoard()
    p1 = MCTSPlayer(num_simulations=120, c=1.4, use_rave=False, seed=1234)
    p2 = MCTSPlayer(num_simulations=120, c=1.4, use_rave=False, seed=1234)

    res1 = p1.search(board)
    res2 = p2.search(board)
    assert res1.best_move == res2.best_move
    assert [(c.move, c.visits, c.win_rate) for c in res1.candidates] == [
        (c.move, c.visits, c.win_rate) for c in res2.candidates
    ]


def test_mcts_time_budget_and_root_hints() -> None:
    board = GoBoard()
    player = MCTSPlayer(num_simulations=None, time_limit_s=0.15, use_rave=True, seed=7)
    hints = player.get_hint(board, top_k=3)
    assert 1 <= len(hints) <= 3
    assert player.last_search_result is not None
    assert player.last_search_result.simulations_run >= 1
    assert hints[0].visits >= hints[-1].visits
    for h in hints:
        assert 0.0 <= h.win_rate <= 1.0


def test_mcts_backpropagation_and_amaf_counts() -> None:
    # Use a 3x3 board so the tree quickly reaches terminal/deep states and AMAF counts
    # can be verified directly for consistency.
    board = GoBoard(size=3, max_moves=20)
    player = MCTSPlayer(num_simulations=60, c=1.4, use_rave=True, rave_k=200.0, seed=99)
    res = player.search(board)

    assert res.simulations_run == 60
    total_child_visits = sum(c.visits for c in res.candidates)
    assert total_child_visits == 60
    # Every non-PASS expanded move was played at root at least as often in its own subtree,
    # so AMAF visits >= direct visits for every non-PASS child.
    for cand in res.candidates:
        if cand.move >= 0:
            assert cand.amaf_visits >= cand.visits
            assert cand.amaf_win_rate is not None
            assert 0.0 <= cand.amaf_win_rate <= 1.0


def test_rave_node_blending_formula() -> None:
    board = GoBoard(size=3, max_moves=15)
    root = _MCTSNode(board=board)
    # Create two synthetic children and verify select_child matches beta formula.
    m1 = coord_to_pos(0, 0, 3)
    m2 = coord_to_pos(1, 1, 3)
    c1 = _MCTSNode(board=board, move=m1, player=BLACK, parent=root)
    c2 = _MCTSNode(board=board, move=m2, player=BLACK, parent=root)
    root.children = [c1, c2]
    root.visits = 20

    # c1 has lower direct Q (0.2) but high AMAF Q (0.95) with small n=2.
    c1.visits = 2
    c1.wins = 0.4
    root.amaf_visits[m1] = 20
    root.amaf_wins[m1] = 19.0

    # c2 has higher direct Q (0.5) and low AMAF Q (0.1) with n=18.
    c2.visits = 18
    c2.wins = 9.0
    root.amaf_visits[m2] = 20
    root.amaf_wins[m2] = 2.0

    # With use_rave=False, c1 has larger UCB exploration term too? Check explicit c=0.0 first.
    assert root.select_child(c=0.0, use_rave=False, rave_k=300.0) is c2
    assert root.select_child(c=0.0, use_rave=True, rave_k=300.0) is c1


def test_mcts_captures_and_saves_atari_on_small_board() -> None:
    # 5x5 urgent capture: White (0,0)-(0,2) is in atari at (0,3) and threatens to connect
    # to White (1,3). Capturing at (0,3) secures the top area for Black.
    board_cap = GoBoard(size=5, max_moves=50)
    _place_stones(
        board_cap,
        black_coords=[(1, 0), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3)],
        white_coords=[
            (0, 0), (0, 1), (0, 2), (1, 3),
            (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 2), (4, 3), (4, 4),
        ],
    )
    board_cap.to_play = BLACK
    for use_rave in (False, True):
        agent = MCTSPlayer(num_simulations=400, komi=2.5, use_rave=use_rave, seed=42)
        assert agent.select_move(board_cap) == coord_to_pos(0, 3, 5)

    # 5x5 urgent save-atari: Black (0,0)-(0,1) is in atari at (0,2); playing (0,2) connects
    # to Black's right-side wall and flips the game.
    board_save = GoBoard(size=5, max_moves=50)
    _place_stones(
        board_save,
        black_coords=[(0, 0), (0, 1), (0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (1, 4)],
        white_coords=[(1, 0), (1, 1), (1, 2), (2, 2), (3, 1), (3, 2), (4, 1), (4, 2)],
    )
    board_save.to_play = BLACK
    for use_rave in (False, True):
        agent = MCTSPlayer(num_simulations=400, komi=0.5, use_rave=use_rave, seed=42)
        assert agent.select_move(board_save) == coord_to_pos(0, 2, 5)


def test_uct_beats_random_on_9x9() -> None:
    uct = MCTSPlayer(num_simulations=100, use_rave=False, seed=1)
    rnd = RandomPlayer(seed=2)
    # Play 4 games (2 Black, 2 White) as a quick functional sanity check.
    wins = 0
    for g in range(4):
        b = GoBoard(size=9, max_moves=200)
        uct_is_black = g % 2 == 0
        while not b.game_over:
            if (b.to_play == BLACK) == uct_is_black:
                mv = uct.select_move(b)
            else:
                mv = rnd.select_move(b)
            b.play(mv)
        from go9.engine.scoring import tromp_taylor_score

        sc = tromp_taylor_score(b, komi=7.0)
        if (sc.winner == BLACK and uct_is_black) or (sc.winner == WHITE and not uct_is_black):
            wins += 1
    assert wins >= 3
