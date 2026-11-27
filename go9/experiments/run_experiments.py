"""Reproducible parallel experiments for UCT and UCT+RAVE on 9x9 Go.

Saves CSV summaries to ``results/`` and can be run either in full mode
(default, >= 50 games per setting where feasible) or fast smoke mode (``--quick``).
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from go9.engine.board import BLACK, WHITE, GoBoard
from go9.engine.scoring import tromp_taylor_score
from go9.players.greedy_player import GreedyPlayer
from go9.players.match import wilson_ci
from go9.players.mcts import MCTSPlayer
from go9.players.random_player import RandomPlayer


@dataclass(frozen=True)
class PlayerSpec:
    """Serializable specification used to construct a player inside a worker process."""

    kind: str  # "random", "greedy", "mcts"
    label: str
    num_simulations: int = 250
    c: float = 1.4
    use_rave: bool = False
    rave_k: float = 300.0
    komi: float = 7.0


def _make_player(spec: PlayerSpec, seed: int) -> Any:
    if spec.kind == "random":
        return RandomPlayer(seed=seed, name=spec.label)
    if spec.kind == "greedy":
        return GreedyPlayer(seed=seed, name=spec.label)
    if spec.kind == "mcts":
        return MCTSPlayer(
            num_simulations=spec.num_simulations,
            c=spec.c,
            use_rave=spec.use_rave,
            rave_k=spec.rave_k,
            komi=spec.komi,
            seed=seed,
            name=spec.label,
        )
    raise ValueError(f"Unknown player kind: {spec.kind!r}")


def _run_single_match_game(
    args: tuple[PlayerSpec, PlayerSpec, int, int, float, int]
) -> dict[str, Any]:
    """Worker function for parallel match evaluation."""
    spec_a, spec_b, game_idx, max_moves, komi, base_seed = args
    seed_a = base_seed + game_idx * 101 + 1
    seed_b = base_seed + game_idx * 101 + 2
    player_a = _make_player(spec_a, seed_a)
    player_b = _make_player(spec_b, seed_b)

    a_is_black = (game_idx % 2) == 0
    board = GoBoard(size=9, max_moves=max_moves)
    time_a = 0.0
    time_b = 0.0
    moves_a = 0
    moves_b = 0

    while not board.game_over:
        a_turn = (board.to_play == BLACK) == a_is_black
        t0 = time.perf_counter()
        mv = player_a.select_move(board) if a_turn else player_b.select_move(board)
        dt = time.perf_counter() - t0
        if a_turn:
            time_a += dt
            moves_a += 1
        else:
            time_b += dt
            moves_b += 1
        board.play(mv)

    score = tromp_taylor_score(board, komi=komi)
    if score.winner == BLACK:
        outcome_a = 1.0 if a_is_black else 0.0
    elif score.winner == WHITE:
        outcome_a = 0.0 if a_is_black else 1.0
    else:
        outcome_a = 0.5

    margin_a = score.margin if a_is_black else -score.margin
    return {
        "outcome_a": outcome_a,
        "a_is_black": a_is_black,
        "margin_a": margin_a,
        "moves": board.move_count,
        "time_a": time_a,
        "moves_a": moves_a,
        "time_b": time_b,
        "moves_b": moves_b,
    }


def evaluate_matchup(
    spec_a: PlayerSpec,
    spec_b: PlayerSpec,
    num_games: int,
    workers: int,
    max_moves: int = 200,
    komi: float = 7.0,
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Run ``num_games`` alternating-colour games in parallel and aggregate stats."""
    tasks = [
        (spec_a, spec_b, idx, max_moves, komi, base_seed) for idx in range(num_games)
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_single_match_game, tasks))
    else:
        results = [_run_single_match_game(t) for t in tasks]

    wins_a = sum(1 for r in results if r["outcome_a"] == 1.0)
    wins_b = sum(1 for r in results if r["outcome_a"] == 0.0)
    draws = sum(1 for r in results if r["outcome_a"] == 0.5)
    eff_wins_a = sum(r["outcome_a"] for r in results)
    win_rate = eff_wins_a / num_games
    ci_low, ci_high = wilson_ci(eff_wins_a, num_games)

    wins_black = sum(1 for r in results if r["a_is_black"] and r["outcome_a"] == 1.0)
    wins_white = sum(
        1 for r in results if (not r["a_is_black"]) and r["outcome_a"] == 1.0
    )

    total_time_a = sum(r["time_a"] for r in results)
    total_moves_a = sum(r["moves_a"] for r in results)
    total_time_b = sum(r["time_b"] for r in results)
    total_moves_b = sum(r["moves_b"] for r in results)

    return {
        "player_a": spec_a.label,
        "player_b": spec_b.label,
        "num_games": num_games,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "win_rate_a": round(win_rate, 4),
        "ci95_low": round(ci_low, 4),
        "ci95_high": round(ci_high, 4),
        "wins_a_as_black": wins_black,
        "wins_a_as_white": wins_white,
        "avg_moves": round(sum(r["moves"] for r in results) / num_games, 2),
        "avg_margin_a": round(sum(r["margin_a"] for r in results) / num_games, 2),
        "avg_time_per_move_a_s": round(
            total_time_a / total_moves_a if total_moves_a else 0.0, 4
        ),
        "avg_time_per_move_b_s": round(
            total_time_b / total_moves_b if total_moves_b else 0.0, 4
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _games_for_budget(
    sims: int,
    base_games: int,
    games_map: dict[int, int] | None = None,
) -> int:
    if games_map and sims in games_map:
        return games_map[sims]
    return base_games


def run_exp1_uct_vs_baselines(
    results_dir: Path,
    budgets: list[int],
    num_games: int,
    workers: int,
    c: float = 1.4,
    games_map: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Experiment 1: UCT vs RandomPlayer and UCT vs GreedyPlayer across budgets."""
    rows: list[dict[str, Any]] = []
    rand_spec = PlayerSpec(kind="random", label="Random")
    greedy_spec = PlayerSpec(kind="greedy", label="Greedy")

    for i, sims in enumerate(budgets):
        g_count = _games_for_budget(sims, num_games, games_map)
        uct_spec = PlayerSpec(
            kind="mcts",
            label=f"UCT({sims})",
            num_simulations=sims,
            c=c,
            use_rave=False,
        )
        for j, opp_spec in enumerate((rand_spec, greedy_spec)):
            t0 = time.perf_counter()
            summary = evaluate_matchup(
                uct_spec,
                opp_spec,
                num_games=g_count,
                workers=workers,
                base_seed=10000 + i * 1000 + j * 500,
            )
            wall_s = round(time.perf_counter() - t0, 2)
            row = {"simulations": sims, "opponent": opp_spec.label, **summary, "wall_s": wall_s}
            rows.append(row)
            print(
                f"[Exp1] UCT({sims}) vs {opp_spec.label} (n={g_count}): "
                f"WR={row['win_rate_a']:.3f} [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] "
                f"({wall_s}s)",
                flush=True,
            )
            _write_csv(results_dir / "exp1_uct_vs_baselines.csv", rows)

    return rows


def run_exp2_uct_vs_rave(
    results_dir: Path,
    budgets: list[int],
    num_games: int,
    workers: int,
    c: float = 1.4,
    rave_k: float = 300.0,
    h2h_games_map: dict[int, int] | None = None,
    greedy_games_map: dict[int, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Experiment 2: UCT+RAVE vs UCT head-to-head and UCT+RAVE vs GreedyPlayer."""
    h2h_rows: list[dict[str, Any]] = []
    greedy_rows: list[dict[str, Any]] = []
    greedy_spec = PlayerSpec(kind="greedy", label="Greedy")

    for i, sims in enumerate(budgets):
        h2h_count = _games_for_budget(sims, num_games, h2h_games_map)
        greedy_count = _games_for_budget(sims, num_games, greedy_games_map)
        rave_spec = PlayerSpec(
            kind="mcts",
            label=f"UCT+RAVE({sims})",
            num_simulations=sims,
            c=c,
            use_rave=True,
            rave_k=rave_k,
        )
        uct_spec = PlayerSpec(
            kind="mcts",
            label=f"UCT({sims})",
            num_simulations=sims,
            c=c,
            use_rave=False,
        )

        t0 = time.perf_counter()
        h2h = evaluate_matchup(
            rave_spec,
            uct_spec,
            num_games=h2h_count,
            workers=workers,
            base_seed=20000 + i * 1000,
        )
        wall_h2h = round(time.perf_counter() - t0, 2)
        h2h_row = {"simulations": sims, "rave_k": rave_k, **h2h, "wall_s": wall_h2h}
        h2h_rows.append(h2h_row)
        print(
            f"[Exp2 H2H] UCT+RAVE({sims}) vs UCT({sims}) (n={h2h_count}): "
            f"WR={h2h_row['win_rate_a']:.3f} [{h2h_row['ci95_low']:.3f}, {h2h_row['ci95_high']:.3f}] "
            f"({wall_h2h}s)",
            flush=True,
        )

        t1 = time.perf_counter()
        vs_g = evaluate_matchup(
            rave_spec,
            greedy_spec,
            num_games=greedy_count,
            workers=workers,
            base_seed=25000 + i * 1000,
        )
        wall_g = round(time.perf_counter() - t1, 2)
        g_row = {"simulations": sims, "rave_k": rave_k, **vs_g, "wall_s": wall_g}
        greedy_rows.append(g_row)
        print(
            f"[Exp2 Greedy] UCT+RAVE({sims}) vs Greedy (n={greedy_count}): "
            f"WR={g_row['win_rate_a']:.3f} [{g_row['ci95_low']:.3f}, {g_row['ci95_high']:.3f}] "
            f"({wall_g}s)",
            flush=True,
        )
        _write_csv(results_dir / "exp2_uct_vs_rave.csv", h2h_rows)
        _write_csv(results_dir / "exp2_rave_vs_greedy.csv", greedy_rows)

    return h2h_rows, greedy_rows


def run_exp3_sensitivity(
    results_dir: Path,
    c_values: list[float],
    k_values: list[float],
    sims: int,
    num_games: int,
    workers: int,
    default_c: float = 1.4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Experiment 3: Sensitivity of exploration constant c and RAVE k."""
    greedy_spec = PlayerSpec(kind="greedy", label="Greedy")
    c_rows: list[dict[str, Any]] = []
    for i, c_val in enumerate(c_values):
        uct_spec = PlayerSpec(
            kind="mcts",
            label=f"UCT(c={c_val})",
            num_simulations=sims,
            c=c_val,
            use_rave=False,
        )
        t0 = time.perf_counter()
        summary = evaluate_matchup(
            uct_spec,
            greedy_spec,
            num_games=num_games,
            workers=workers,
            base_seed=30000 + i * 1000,
        )
        row = {"c": c_val, "simulations": sims, **summary, "wall_s": round(time.perf_counter() - t0, 2)}
        c_rows.append(row)
        print(
            f"[Exp3 c] c={c_val} ({sims} sims) vs Greedy: "
            f"WR={row['win_rate_a']:.3f} [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}]"
        )

    k_rows: list[dict[str, Any]] = []
    uct_ref = PlayerSpec(
        kind="mcts",
        label=f"UCT(c={default_c})",
        num_simulations=sims,
        c=default_c,
        use_rave=False,
    )
    for i, k_val in enumerate(k_values):
        rave_spec = PlayerSpec(
            kind="mcts",
            label=f"UCT+RAVE(k={int(k_val)})",
            num_simulations=sims,
            c=default_c,
            use_rave=True,
            rave_k=k_val,
        )
        t0 = time.perf_counter()
        summary = evaluate_matchup(
            rave_spec,
            uct_ref,
            num_games=num_games,
            workers=workers,
            base_seed=35000 + i * 1000,
        )
        row = {"rave_k": k_val, "simulations": sims, **summary, "wall_s": round(time.perf_counter() - t0, 2)}
        k_rows.append(row)
        print(
            f"[Exp3 k] k={int(k_val)} ({sims} sims) vs UCT: "
            f"WR={row['win_rate_a']:.3f} [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}]"
        )

    _write_csv(results_dir / "exp3_c_sensitivity.csv", c_rows)
    _write_csv(results_dir / "exp3_k_sensitivity.csv", k_rows)
    return c_rows, k_rows


def run_exp4_timing(
    results_dir: Path,
    budgets: list[int],
    positions_per_budget: int = 12,
) -> list[dict[str, Any]]:
    """Experiment 4: Single-thread wall-clock move time vs simulation budget."""
    # Generate representative positions (opening, early-mid, midgame, late-mid)
    # using a deterministic Greedy vs Greedy game.
    sample_boards: list[tuple[str, GoBoard]] = []
    b = GoBoard(size=9, max_moves=200)
    g1 = GreedyPlayer(seed=777)
    g2 = GreedyPlayer(seed=888)
    target_moves = {0, 8, 18, 28, 38, 50}
    while not b.game_over and b.move_count <= 55:
        if b.move_count in target_moves:
            sample_boards.append((f"move_{b.move_count}", b.copy()))
        mv = g1.select_move(b) if b.to_play == BLACK else g2.select_move(b)
        b.play(mv)

    # Repeat across seeds to reach positions_per_budget samples per budget.
    rows: list[dict[str, Any]] = []
    for use_rave in (False, True):
        algo = "UCT+RAVE" if use_rave else "UCT"
        for sims in budgets:
            timings: list[float] = []
            for rep in range(positions_per_budget):
                _, board = sample_boards[rep % len(sample_boards)]
                player = MCTSPlayer(
                    num_simulations=sims,
                    c=1.4,
                    use_rave=use_rave,
                    rave_k=300.0,
                    seed=40000 + sims + rep,
                )
                res = player.search(board)
                timings.append(res.elapsed_s)

            mean_s = statistics.mean(timings)
            std_s = statistics.stdev(timings) if len(timings) > 1 else 0.0
            max_s = max(timings)
            min_s = min(timings)
            row = {
                "algorithm": algo,
                "simulations": sims,
                "samples": len(timings),
                "mean_time_s": round(mean_s, 4),
                "std_time_s": round(std_s, 4),
                "min_time_s": round(min_s, 4),
                "max_time_s": round(max_s, 4),
                "sims_per_sec": round(sims / mean_s if mean_s > 0 else 0.0, 1),
            }
            rows.append(row)
            print(
                f"[Exp4] {algo} @ {sims} sims: mean={mean_s:.3f}s (std={std_s:.3f}s, "
                f"max={max_s:.3f}s, {row['sims_per_sec']} sims/s)"
            )

    _write_csv(results_dir / "exp4_timing.csv", rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 9x9 Go MCTS/RAVE experiments.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--games", type=int, default=50, help="Games per matchup.")
    parser.add_argument(
        "--sensitivity-games",
        type=int,
        default=50,
        help="Games per parameter setting in Exp 3.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 4) - 1),
        help="Parallel worker processes.",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[50, 100, 250, 500, 1000, 2000],
    )
    parser.add_argument(
        "--scale-high-budgets",
        action="store_true",
        help="Scale game counts with budget ({50:50, 100:30, 250:20, 500:10, 1000:10, 2000:8}) so all 6 budgets finish in ~25 min.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke experiment (8 games, smaller budgets).",
    )
    parser.add_argument(
        "--only",
        choices=["all", "exp1", "exp2", "exp3", "exp4"],
        default="all",
    )
    args = parser.parse_args()

    budgets = [50, 100, 250] if args.quick else args.budgets
    num_games = 8 if args.quick else args.games
    sens_games = 8 if args.quick else (20 if args.scale_high_budgets else args.sensitivity_games)
    sens_sims = 100 if args.quick else (150 if args.scale_high_budgets else 250)

    baseline_map = (
        {50: 50, 100: 30, 250: 20, 500: 10, 1000: 10, 2000: 8}
        if (args.scale_high_budgets and not args.quick)
        else None
    )
    h2h_map = (
        {50: 30, 100: 20, 250: 14, 500: 10, 1000: 8, 2000: 6}
        if (args.scale_high_budgets and not args.quick)
        else None
    )

    print(
        f"Running experiments: budgets={budgets}, games={num_games}, "
        f"sens_games={sens_games}, workers={args.workers}, scale_high={args.scale_high_budgets}",
        flush=True,
    )

    if args.only in ("all", "exp4"):
        run_exp4_timing(args.results_dir, budgets=budgets, positions_per_budget=6)
    if args.only in ("all", "exp1"):
        run_exp1_uct_vs_baselines(
            args.results_dir,
            budgets=budgets,
            num_games=num_games,
            workers=args.workers,
            games_map=baseline_map,
        )
    if args.only in ("all", "exp2"):
        run_exp2_uct_vs_rave(
            args.results_dir,
            budgets=budgets,
            num_games=num_games,
            workers=args.workers,
            h2h_games_map=h2h_map,
            greedy_games_map=baseline_map,
        )
    if args.only in ("all", "exp3"):
        run_exp3_sensitivity(
            args.results_dir,
            c_values=[0.3, 0.7, 1.0, 1.4, 2.0, 2.8],
            k_values=[50.0, 100.0, 300.0, 500.0, 1000.0],
            sims=sens_sims,
            num_games=sens_games,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
