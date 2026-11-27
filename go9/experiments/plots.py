"""Generate publication-quality Matplotlib figures from Stage 5 CSV results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_exp1_and_exp2(results_dir: Path) -> None:
    """Plot win rates vs simulation budget for UCT and UCT+RAVE against baselines."""
    exp1_path = results_dir / "exp1_uct_vs_baselines.csv"
    exp2_g_path = results_dir / "exp2_rave_vs_greedy.csv"
    exp2_h2h_path = results_dir / "exp2_uct_vs_rave.csv"

    if not exp1_path.exists():
        return

    exp1 = _read_csv(exp1_path)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)

    for opp, color, marker, label in (
        ("Random", "#2b6cb0", "o", "UCT vs Random"),
        ("Greedy", "#c53030", "s", "UCT vs Greedy"),
    ):
        sub = [r for r in exp1 if r["opponent"] == opp]
        xs = [int(r["simulations"]) for r in sub]
        ys = [float(r["win_rate_a"]) * 100 for r in sub]
        lows = [(float(r["win_rate_a"]) - float(r["ci95_low"])) * 100 for r in sub]
        highs = [(float(r["ci95_high"]) - float(r["win_rate_a"])) * 100 for r in sub]
        ax.errorbar(
            xs, ys, yerr=[lows, highs], label=label, color=color, marker=marker,
            linewidth=2, capsize=4, markersize=6
        )

    if exp2_g_path.exists():
        exp2g = _read_csv(exp2_g_path)
        xs = [int(r["simulations"]) for r in exp2g]
        ys = [float(r["win_rate_a"]) * 100 for r in exp2g]
        lows = [(float(r["win_rate_a"]) - float(r["ci95_low"])) * 100 for r in exp2g]
        highs = [(float(r["ci95_high"]) - float(r["win_rate_a"])) * 100 for r in exp2g]
        ax.errorbar(
            xs, ys, yerr=[lows, highs], label="UCT+RAVE vs Greedy",
            color="#2f855a", marker="^", linewidth=2, capsize=4, markersize=6,
            linestyle="-."
        )

    ax.axhline(50.0, color="#718096", linestyle=":", linewidth=1.2, label="50% parity")
    ax.set_xscale("log")
    ax.set_xticks(sorted({int(r["simulations"]) for r in exp1}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(-3, 105)
    ax.set_xlabel("Simulations per Move (log scale)")
    ax.set_ylabel("Win Rate (%) with 95% Wilson CI")
    ax.set_title("9x9 Go Agent Win Rate vs Simulation Budget")
    ax.legend(loc="lower right", frameon=True)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(results_dir / "fig1_winrate_vs_budget.png", dpi=180)
    plt.close(fig)

    if exp2_h2h_path.exists():
        h2h = _read_csv(exp2_h2h_path)
        fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
        xs = [int(r["simulations"]) for r in h2h]
        ys = [float(r["win_rate_a"]) * 100 for r in h2h]
        lows = [(float(r["win_rate_a"]) - float(r["ci95_low"])) * 100 for r in h2h]
        highs = [(float(r["ci95_high"]) - float(r["win_rate_a"])) * 100 for r in h2h]
        ax.errorbar(
            xs, ys, yerr=[lows, highs], color="#6b46c1", marker="D",
            linewidth=2, capsize=4, markersize=6, label="UCT+RAVE vs UCT"
        )
        ax.axhline(50.0, color="#718096", linestyle="--", linewidth=1.2, label="50% parity")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_ylim(0, 100)
        ax.set_xlabel("Equal Simulations per Move (log scale)")
        ax.set_ylabel("UCT+RAVE Win Rate (%) vs UCT")
        ax.set_title("Head-to-Head: UCT+RAVE vs Plain UCT at Equal Simulation Budgets")
        ax.legend(loc="best", frameon=True)
        _style_ax(ax)
        fig.tight_layout()
        fig.savefig(results_dir / "fig2_uct_vs_rave_h2h.png", dpi=180)
        plt.close(fig)


def plot_exp3_sensitivity(results_dir: Path) -> None:
    """Plot sensitivity curves for exploration constant c and RAVE k."""
    c_path = results_dir / "exp3_c_sensitivity.csv"
    k_path = results_dir / "exp3_k_sensitivity.csv"
    if not (c_path.exists() and k_path.exists()):
        return

    c_rows = _read_csv(c_path)
    k_rows = _read_csv(k_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=180)

    c_xs = [float(r["c"]) for r in c_rows]
    c_ys = [float(r["win_rate_a"]) * 100 for r in c_rows]
    c_lo = [(float(r["win_rate_a"]) - float(r["ci95_low"])) * 100 for r in c_rows]
    c_hi = [(float(r["ci95_high"]) - float(r["win_rate_a"])) * 100 for r in c_rows]
    ax1.errorbar(c_xs, c_ys, yerr=[c_lo, c_hi], marker="o", color="#2b6cb0", linewidth=2, capsize=4)
    ax1.axhline(50.0, color="#718096", linestyle=":", linewidth=1.1)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("UCB1 Exploration Constant (c)")
    ax1.set_ylabel("Win Rate vs Greedy (%)")
    ax1.set_title(f"Exploration Constant c Sensitivity ({c_rows[0]['simulations']} sims)")
    _style_ax(ax1)

    k_xs = [float(r["rave_k"]) for r in k_rows]
    k_ys = [float(r["win_rate_a"]) * 100 for r in k_rows]
    k_lo = [(float(r["win_rate_a"]) - float(r["ci95_low"])) * 100 for r in k_rows]
    k_hi = [(float(r["ci95_high"]) - float(r["win_rate_a"])) * 100 for r in k_rows]
    ax2.errorbar(k_xs, k_ys, yerr=[k_lo, k_hi], marker="s", color="#2f855a", linewidth=2, capsize=4)
    ax2.axhline(50.0, color="#718096", linestyle=":", linewidth=1.1)
    ax2.set_xscale("log")
    ax2.set_xticks(k_xs)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("RAVE Equivalence Parameter k (log scale)")
    ax2.set_ylabel("UCT+RAVE Win Rate vs UCT (%)")
    ax2.set_title(f"RAVE Parameter k Sensitivity ({k_rows[0]['simulations']} sims)")
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(results_dir / "fig3_parameter_sensitivity.png", dpi=180)
    plt.close(fig)


def plot_exp4_timing(results_dir: Path) -> None:
    """Plot average time per move vs simulation budget with the 2.0s UI target line."""
    t_path = results_dir / "exp4_timing.csv"
    if not t_path.exists():
        return
    rows = _read_csv(t_path)

    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
    for algo, color, marker in (("UCT", "#2b6cb0", "o"), ("UCT+RAVE", "#2f855a", "^")):
        sub = [r for r in rows if r["algorithm"] == algo]
        xs = [int(r["simulations"]) for r in sub]
        ys = [float(r["mean_time_s"]) for r in sub]
        stds = [float(r["std_time_s"]) for r in sub]
        ax.errorbar(
            xs, ys, yerr=stds, label=algo, color=color, marker=marker, linewidth=2, capsize=4
        )

    ax.axhline(2.0, color="#e53e3e", linestyle="--", linewidth=1.4, label="2.0 s interactive target")
    ax.set_xlabel("Simulations per Move")
    ax.set_ylabel("Average Wall Time per Move (s)")
    ax.set_title("Move Computation Latency vs Simulation Budget (Single Thread)")
    ax.legend(loc="upper left", frameon=True)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(results_dir / "fig4_move_time_vs_budget.png", dpi=180)
    plt.close(fig)


def generate_all_plots(results_dir: Path) -> None:
    """Generate all PNG figures into ``results_dir``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_exp1_and_exp2(results_dir)
    plot_exp3_sensitivity(results_dir)
    plot_exp4_timing(results_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PNG plots from CSV results.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    generate_all_plots(args.results_dir)
    print(f"Plots saved to {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
