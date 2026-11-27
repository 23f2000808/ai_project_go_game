"""Generate the system architecture diagram for the CO401 technical report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def build_architecture_diagram(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 6.4), dpi=200)
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str,
        fc: str,
        ec: str,
    ) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=10.3,
            fontweight="bold",
            color="#1a202c",
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#2d3748",
        )

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        t: float = 0.5,
        dx: float = 0.0,
        dy: float = 0.0,
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=1.6, shrinkA=2, shrinkB=2),
        )
        if label:
            mx = x1 + t * (x2 - x1) + dx
            my = y1 + t * (y2 - y1) + dy
            ax.text(
                mx,
                my,
                label,
                ha="center",
                va="center",
                fontsize=7.7,
                color="#2d3748",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e0", lw=0.7),
            )

    ax.text(
        5.5,
        6.05,
        "System Architecture: 9x9 Go Opponent & Practice Tutor",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#1a202c",
    )

    # Top layer: UI and Experiments (wider center gap for label)
    draw_box(
        0.5,
        4.55,
        4.2,
        1.0,
        "Streamlit Web UI (go9/app/streamlit_app.py)",
        "9x9 Grid | Difficulty & UCT/RAVE Toggle\nTop-3 Hint Overlay | Territory Breakdown",
        "#ebf8ff",
        "#2b6cb0",
    )
    draw_box(
        6.3,
        4.55,
        4.2,
        1.0,
        "Experiment Suite (go9/experiments/)",
        "ProcessPoolExecutor Matchups -> CSVs\nMatplotlib Plots (results/*.png)",
        "#faf5ff",
        "#6b46c1",
    )

    # Middle layer: Players
    draw_box(
        0.5,
        2.45,
        4.2,
        1.25,
        "MCTS Search Engine (go9/players/mcts.py)",
        "4-Phase UCT + Switchable RAVE (AMAF)\nMoveStats (Visits, Win%, AMAF) & Time/Sim Cap",
        "#f0fff4",
        "#2f855a",
    )
    draw_box(
        6.3,
        2.45,
        4.2,
        1.25,
        "Baselines & Match Runner (go9/players/)",
        "RandomPlayer (Eye-Aware) | GreedyPlayer\nAlternating-Color Runner + 95% Wilson CI",
        "#fffaf0",
        "#c05621",
    )

    # Bottom layer: Rules & Scoring
    draw_box(
        1.0,
        0.35,
        3.8,
        1.15,
        "Go Rules Engine (go9/engine/board.py)",
        "Flat 81-Cell Grid | Cached Neighbors/Diags\nCaptures, Suicide, Zobrist Superko, Fast copy()",
        "#edf2f7",
        "#4a5568",
    )
    draw_box(
        6.2,
        0.35,
        3.8,
        1.15,
        "Area Scoring (go9/engine/scoring.py)",
        "Tromp-Taylor Flood Fill | Configurable Komi\nScoreResult & Territory Map",
        "#edf2f7",
        "#4a5568",
    )

    # Top arrows
    arrow(6.2, 5.05, 4.8, 5.05, "Calibrated\nBudgets", t=0.5, dy=0.25)

    # UI <-> MCTS
    arrow(1.9, 4.46, 1.9, 3.79, "select_move() / get_hint()", t=0.5, dx=-0.95)
    arrow(3.3, 3.79, 3.3, 4.46, "SearchResult / MoveStats", t=0.5, dx=0.95)

    # Experiments <-> Baselines/MCTS
    arrow(8.4, 4.46, 8.4, 3.79, "evaluate_matchup()", t=0.5, dx=0.82)
    arrow(6.2, 3.07, 4.8, 3.07, "Evaluates", t=0.5, dy=0.22)

    # Players -> Engine (non-overlapping label positions along diagonals)
    arrow(2.6, 2.36, 2.6, 1.59, "copy() / try_play()", t=0.5, dx=-0.82)
    arrow(3.9, 2.36, 6.9, 1.59, "Terminal Eval", t=0.28, dx=0.0, dy=0.18)
    arrow(7.1, 2.36, 4.1, 1.59, "is_legal() / groups", t=0.28, dx=0.0, dy=0.18)
    arrow(8.4, 2.36, 8.4, 1.59, "tromp_taylor_score()", t=0.5, dx=0.90)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    build_architecture_diagram(Path("report/architecture.png"))
    print("Saved report/architecture.png")
