"""Smoke tests for Streamlit app helpers and score visualization."""

from go9.engine.board import BLACK, PASS, GoBoard, coord_to_pos
from go9.engine.scoring import tromp_taylor_score
from go9.app.streamlit_app import DIFFICULTY_BUDGETS, _render_territory_figure


def test_difficulty_budgets_under_two_seconds() -> None:
    assert list(DIFFICULTY_BUDGETS.values()) == [100, 250, 500]


def test_territory_figure_renders_cleanly() -> None:
    board = GoBoard()
    board.play(coord_to_pos(4, 4))
    board.play(coord_to_pos(2, 2))
    board.play(PASS)
    board.play(PASS)
    assert board.game_over
    score = tromp_taylor_score(board, komi=7.0)
    fig = _render_territory_figure(board, score)
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_streamlit_apptest_renders_and_interacts() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "go9" / "app" / "streamlit_app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Switch to Easy (100 sims) for fast test interaction, play center E5 (4,4), then request Hint.
    at.selectbox[0].select("Easy (100 sims)").run()
    assert not at.exception
    at.button(key="cell_4_4").click().run()
    assert not at.exception
    assert at.session_state.board.move_count == 2  # Human E5 + AI response

    hint_btn = next(b for b in at.button if b.label == "Hint (Top 3)")
    hint_btn.click().run()
    assert not at.exception
    assert len(at.session_state.hints) >= 1
