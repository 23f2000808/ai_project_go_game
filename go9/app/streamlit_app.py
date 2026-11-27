"""Interactive 9x9 Go Opponent & Practice Tutor (Streamlit UI).

Run from the project root with:
    streamlit run go9/app/streamlit_app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from go9.engine.board import (
    BLACK,
    EMPTY,
    PASS,
    WHITE,
    GoBoard,
    coord_to_pos,
    opponent,
    pos_to_coord,
    pos_to_gtp,
)
from go9.engine.scoring import ScoreResult, tromp_taylor_score
from go9.players.mcts import MCTSPlayer, MoveStats

# Calibrated from Stage 5 latency benchmarks (<= 2.0s/move target on a laptop CPU).
DIFFICULTY_BUDGETS: dict[str, int] = {
    "Easy (100 sims)": 100,
    "Medium (250 sims)": 250,
    "Hard (500 sims)": 500,
}

STAR_POINTS: set[tuple[int, int]] = {(2, 2), (2, 6), (4, 4), (6, 2), (6, 6)}
COL_LABELS = "ABCDEFGHJ"


def _init_state() -> None:
    if "board" not in st.session_state:
        st.session_state.board = GoBoard(size=9, max_moves=200)
        st.session_state.human_color = BLACK
        st.session_state.difficulty = "Medium (250 sims)"
        st.session_state.use_rave = True
        st.session_state.komi = 7.0
        st.session_state.c_param = 1.4
        st.session_state.rave_k = 300.0
        st.session_state.hints: list[MoveStats] = []
        st.session_state.status_msg = "Your move! Click any empty intersection to place a Black stone."
        st.session_state.error_msg: Optional[str] = None
        st.session_state.resigned_by: Optional[int] = None
        st.session_state.move_log: list[str] = []
        st.session_state.last_ai_time_s: Optional[float] = None
        st.session_state.last_ai_sims: Optional[int] = None


def _build_ai() -> MCTSPlayer:
    sims = DIFFICULTY_BUDGETS[st.session_state.difficulty]
    return MCTSPlayer(
        num_simulations=sims,
        time_limit_s=2.5,
        c=float(st.session_state.c_param),
        use_rave=bool(st.session_state.use_rave),
        rave_k=float(st.session_state.rave_k),
        komi=float(st.session_state.komi),
    )


def _start_new_game(human_color: int) -> None:
    st.session_state.board = GoBoard(size=9, max_moves=200)
    st.session_state.human_color = human_color
    st.session_state.hints = []
    st.session_state.error_msg = None
    st.session_state.resigned_by = None
    st.session_state.move_log = []
    st.session_state.last_ai_time_s = None
    st.session_state.last_ai_sims = None

    if human_color == WHITE:
        _run_ai_turn()
    else:
        st.session_state.status_msg = "New game started. You play Black (first move)."


def _run_ai_turn() -> None:
    board: GoBoard = st.session_state.board
    if board.game_over or st.session_state.resigned_by is not None:
        return
    ai_color = opponent(st.session_state.human_color)
    if board.to_play != ai_color:
        return

    ai = _build_ai()
    algo_name = "UCT+RAVE" if ai.use_rave else "UCT"
    color_name = "Black" if ai_color == BLACK else "White"
    with st.spinner(f"AI ({algo_name}, {color_name}) is thinking..."):
        res = ai.search(board)
    board.play(res.best_move)
    st.session_state.last_ai_time_s = res.elapsed_s
    st.session_state.last_ai_sims = res.simulations_run
    st.session_state.move_log.append(f"{color_name}: {pos_to_gtp(res.best_move)}")
    st.session_state.hints = []

    if board.game_over:
        st.session_state.status_msg = f"AI played {pos_to_gtp(res.best_move)}. Game over!"
    else:
        st.session_state.status_msg = (
            f"AI played {pos_to_gtp(res.best_move)} ({res.simulations_run} sims in {res.elapsed_s:.2f}s). "
            "Your turn!"
        )


def _handle_human_move(move: int) -> None:
    board: GoBoard = st.session_state.board
    st.session_state.error_msg = None
    if board.game_over or st.session_state.resigned_by is not None:
        st.session_state.error_msg = "The game has already ended. Click 'New Game' to play again."
        return
    if board.to_play != st.session_state.human_color:
        st.session_state.error_msg = "Wait for the AI's turn to finish."
        return

    try:
        captured = board.play(move)
    except ValueError as exc:
        st.session_state.error_msg = f"Illegal move: {exc}"
        return

    human_name = "Black" if st.session_state.human_color == BLACK else "White"
    cap_note = f" (captured {len(captured)})" if captured else ""
    st.session_state.move_log.append(f"{human_name}: {pos_to_gtp(move)}{cap_note}")
    st.session_state.hints = []

    if board.game_over:
        st.session_state.status_msg = f"You played {pos_to_gtp(move)}. Game over!"
        return

    _run_ai_turn()


def _render_territory_figure(board: GoBoard, score: ScoreResult) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.0, 4.0), dpi=140)
    ax.set_facecolor("#deb86d")
    n = board.size
    for i in range(n):
        ax.plot([0, n - 1], [i, i], color="#4a3718", linewidth=0.9, zorder=1)
        ax.plot([i, i], [0, n - 1], color="#4a3718", linewidth=0.9, zorder=1)

    for r, c in STAR_POINTS:
        ax.scatter([c], [n - 1 - r], color="#3a2a10", s=24, zorder=2)

    for pos in range(board.num_intersections):
        r, c = pos_to_coord(pos, n)
        y = n - 1 - r
        val = board.grid[pos]
        terr = score.territory_map[pos]
        if val == BLACK:
            ax.scatter([c], [y], color="#111111", edgecolors="#444444", s=280, zorder=3)
        elif val == WHITE:
            ax.scatter([c], [y], color="#f8f8f8", edgecolors="#222222", s=280, zorder=3)
        elif terr == BLACK:
            ax.scatter([c], [y], color="#111111", marker="s", s=70, alpha=0.7, zorder=3)
        elif terr == WHITE:
            ax.scatter([c], [y], color="#ffffff", edgecolors="#333333", marker="s", s=70, alpha=0.85, zorder=3)

    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks(range(n))
    ax.set_xticklabels(list(COL_LABELS))
    ax.set_yticks(range(n))
    ax.set_yticklabels([str(i + 1) for i in range(n)])
    ax.set_title("Tromp-Taylor Territory Breakdown")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="9x9 Go MCTS + RAVE Tutor",
        page_icon="⚫",
        layout="wide",
    )
    _init_state()

    st.markdown(
        """
        <style>
        div.stButton > button.go-cell {
            height: 44px;
            min-height: 44px;
            padding: 0px;
            font-size: 18px;
            border-radius: 6px;
        }
        .board-wrap {
            background-color: #e6c37a;
            padding: 12px 14px;
            border-radius: 10px;
            border: 2px solid #8c6a2d;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("9x9 Go Opponent & Practice Tutor (UCT-MCTS + RAVE)")
    st.caption("CO401 Artificial Intelligence Mini-Project | Tezpur University")

    # Sidebar controls.
    with st.sidebar:
        st.header("Game Settings")
        chosen_color_label = st.radio(
            "Your Colour",
            options=["Black (Move First)", "White (Second)"],
            index=0 if st.session_state.human_color == BLACK else 1,
        )
        chosen_color = BLACK if chosen_color_label.startswith("Black") else WHITE

        st.session_state.difficulty = st.selectbox(
            "AI Difficulty",
            options=list(DIFFICULTY_BUDGETS.keys()),
            index=list(DIFFICULTY_BUDGETS.keys()).index(st.session_state.difficulty),
        )
        algo_choice = st.radio(
            "Search Algorithm",
            options=["UCT + RAVE", "Plain UCT"],
            index=0 if st.session_state.use_rave else 1,
        )
        st.session_state.use_rave = algo_choice == "UCT + RAVE"

        with st.expander("Advanced AI Parameters"):
            st.session_state.c_param = st.slider(
                "UCB1 Exploration (c)", 0.2, 3.0, float(st.session_state.c_param), 0.1
            )
            st.session_state.rave_k = st.slider(
                "RAVE Equivalence (k)", 50.0, 1000.0, float(st.session_state.rave_k), 50.0
            )
            st.session_state.komi = st.number_input(
                "Komi (White)", min_value=0.0, max_value=15.0, value=float(st.session_state.komi), step=0.5
            )

        if st.button("New Game", type="primary", use_container_width=True):
            _start_new_game(chosen_color)
            st.rerun()

        if chosen_color != st.session_state.human_color and st.session_state.board.move_count == 0:
            _start_new_game(chosen_color)
            st.rerun()

    board: GoBoard = st.session_state.board
    is_finished = board.game_over or st.session_state.resigned_by is not None

    col_board, col_info = st.columns([1.35, 1.0], gap="large")

    with col_board:
        turn_label = "Game Over" if is_finished else ("Black ⚫" if board.to_play == BLACK else "White ⚪")
        st.subheader(
            f"Board (Move {board.move_count}) — Turn: {turn_label}"
        )

        if st.session_state.error_msg:
            st.error(st.session_state.error_msg)
        else:
            st.info(st.session_state.status_msg)

        hint_map: dict[int, int] = {
            h.move: idx + 1 for idx, h in enumerate(st.session_state.hints) if h.move != PASS
        }
        hint_badges = {1: "1️⃣", 2: "2️⃣", 3: "3️⃣"}

        # Column headers A..J
        hdr_cols = st.columns([0.55] + [1.0] * 9, gap="small")
        hdr_cols[0].markdown("**#**")
        for c_idx, ch in enumerate(COL_LABELS):
            hdr_cols[c_idx + 1].markdown(
                f"<div style='text-align:center;font-weight:bold;'>{ch}</div>",
                unsafe_allow_html=True,
            )

        for r in range(9):
            row_cols = st.columns([0.55] + [1.0] * 9, gap="small")
            row_cols[0].markdown(
                f"<div style='text-align:center;padding-top:8px;font-weight:bold;'>{9 - r}</div>",
                unsafe_allow_html=True,
            )
            for c in range(9):
                pos = coord_to_pos(r, c, 9)
                val = board.grid[pos]
                is_last = board.last_move == pos
                gtp = pos_to_gtp(pos, 9)

                if val == BLACK:
                    label = "◆" if is_last else "⚫"
                    help_txt = f"{gtp}: Black stone" + (" (last move)" if is_last else "")
                elif val == WHITE:
                    label = "◇" if is_last else "⚪"
                    help_txt = f"{gtp}: White stone" + (" (last move)" if is_last else "")
                elif pos in hint_map:
                    rank = hint_map[pos]
                    label = hint_badges[rank]
                    h_stat = st.session_state.hints[rank - 1]
                    help_txt = f"{gtp}: Hint #{rank} ({h_stat.win_rate * 100:.1f}% win, {h_stat.visits} visits)"
                elif (r, c) in STAR_POINTS:
                    label = "✦"
                    help_txt = f"{gtp} (hoshi)"
                else:
                    label = "·"
                    help_txt = gtp

                if row_cols[c + 1].button(
                    label,
                    key=f"cell_{r}_{c}",
                    help=help_txt,
                    use_container_width=True,
                    disabled=is_finished,
                ):
                    _handle_human_move(pos)
                    st.rerun()

        # Action bar below the board.
        act1, act2, act3 = st.columns(3)
        with act1:
            if st.button("Pass", use_container_width=True, disabled=is_finished):
                _handle_human_move(PASS)
                st.rerun()
        with act2:
            if st.button("Hint (Top 3)", use_container_width=True, disabled=is_finished):
                st.session_state.error_msg = None
                if board.to_play != st.session_state.human_color:
                    st.session_state.error_msg = "Hints are available on your turn."
                else:
                    ai = _build_ai()
                    with st.spinner("Computing top 3 candidate moves..."):
                        t0 = time.perf_counter()
                        hints = ai.get_hint(board, top_k=3)
                        dt = time.perf_counter() - t0
                    st.session_state.hints = hints
                    st.session_state.status_msg = (
                        f"Computed top {len(hints)} hints in {dt:.2f}s. "
                        "Candidates are marked 1️⃣ 2️⃣ 3️⃣ on the board."
                    )
                st.rerun()
        with act3:
            if st.button("Resign", use_container_width=True, disabled=is_finished):
                st.session_state.resigned_by = st.session_state.human_color
                st.session_state.hints = []
                st.session_state.status_msg = "You resigned."
                st.rerun()

    with col_info:
        st.subheader("Match Telemetry")
        m1, m2, m3 = st.columns(3)
        m1.metric("Black Captures", board.captures[BLACK])
        m2.metric("White Captures", board.captures[WHITE])
        m3.metric("Passes", board.consecutive_passes)

        if st.session_state.last_ai_time_s is not None:
            st.caption(
                f"Last AI search: {st.session_state.last_ai_sims} simulations "
                f"in {st.session_state.last_ai_time_s:.3f} s"
            )

        if st.session_state.hints:
            st.subheader("Tutor Hints (Top 3 Moves)")
            hint_rows = []
            for idx, h in enumerate(st.session_state.hints, start=1):
                hint_rows.append(
                    {
                        "Rank": f"#{idx}",
                        "Move": h.gtp,
                        "Est. Win %": f"{h.win_rate * 100:.1f}%",
                        "Visits": h.visits,
                        "AMAF Win %": (
                            f"{h.amaf_win_rate * 100:.1f}%"
                            if h.amaf_win_rate is not None
                            else "-"
                        ),
                    }
                )
            st.table(hint_rows)
            st.caption(
                "Note: Win probabilities are Monte Carlo playout estimates from the active simulation budget, "
                "not exact game-theoretic values."
            )

        if is_finished:
            st.subheader("Final Score & Territory Breakdown")
            score = tromp_taylor_score(board, komi=float(st.session_state.komi))
            if st.session_state.resigned_by is not None:
                winner_color = opponent(st.session_state.resigned_by)
                winner_str = "Black" if winner_color == BLACK else "White"
                st.success(f"Result: {winner_str} wins by resignation!")
            else:
                st.success(
                    f"Result: {score.winner_name} wins by {abs(score.margin):.1f} points "
                    f"(B {score.black_score:.1f} vs W {score.white_score:.1f})"
                )

            st.table(
                [
                    {
                        "Player": "Black ⚫",
                        "Stones": score.black_stones,
                        "Territory": score.black_territory,
                        "Komi": 0.0,
                        "Total": score.black_score,
                    },
                    {
                        "Player": "White ⚪",
                        "Stones": score.white_stones,
                        "Territory": score.white_territory,
                        "Komi": score.komi,
                        "Total": score.white_score,
                    },
                ]
            )
            st.caption(f"Neutral intersections (dame): {score.neutral_empty}")
            fig = _render_territory_figure(board, score)
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

        with st.expander("Move History", expanded=False):
            if st.session_state.move_log:
                st.text("\n".join(f"{i + 1}. {m}" for i, m in enumerate(st.session_state.move_log)))
            else:
                st.caption("No moves played yet.")


if __name__ == "__main__":
    main()
