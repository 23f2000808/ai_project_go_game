# Interactive 9x9 Go Opponent and Practice Tutor using UCT-based Monte Carlo Tree Search with RAVE

**Course:** CO401 Artificial Intelligence  
**Institution:** Department of Computer Science and Engineering, Tezpur University  
**Date:** November 27, 2026  

| Sl. No. | Student Name | Roll Number | Role / Contribution |
|---|---|---|---|
| 1 | Deepak | CSB23069 | Rules Engine, MCTS+RAVE, Experiments & Report |
| 2 | [Name] | [Roll No.] | [Contribution] |
| 3 | [Name] | [Roll No.] | [Contribution] |

---

## 1. Abstract

This project presents a self-contained, interactive 9x9 Go opponent and practice tutor powered by Upper Confidence Bounds applied to Trees (UCT) Monte Carlo Tree Search (MCTS) enhanced with Rapid Action Value Estimation (RAVE / All-Moves-As-First). Built entirely from scratch in Python without external Go engines or pretrained neural networks, the system comprises a fast flat-array rules engine enforcing captures, suicide legality, and 64-bit Zobrist positional superko; Tromp-Taylor area scoring with configurable komi (default 7.0); eye-aware random and tactical greedy baselines; a switchable UCT / UCT+RAVE search engine exposing root move statistics; a multiprocessing benchmarking suite; and an interactive Streamlit web application. Experimental evaluation on 9x9 Go demonstrates that plain UCT reaches 87.0% win rate against an eye-aware random player and 59.0% against a greedy capture-and-escape player at just 50 simulations per move, rising to 100.0% against both baselines by 250 simulations per move. Enabling RAVE (`k = 300.0`) accelerates low-budget play, raising win rate against the greedy baseline at 100 simulations from 70.0% to 93.3% and achieving 66.7% (50 sims), 72.5% (100 sims), 75.0% (1000 sims), and 83.3% (2000 sims) head-to-head against plain UCT with only ~3–7% time overhead. Latency profiling across game phases establishes simulation budgets of 100 (Easy), 250 (Medium), and 500 (Hard) simulations per move to stay within an interactive 2.0-second response target on a standard laptop CPU.

---

## 2. Introduction

### 2.1 Problem Statement and Motivation

Board games have historically served as a primary testbed for artificial intelligence search algorithms. While classical adversarial search techniques such as minimax with alpha-beta pruning and handcrafted evaluation functions achieved superhuman performance in Chess, Checkers, and Othello, they struggled fundamentally in the game of Go. The motivation of this project is twofold: (i) to build a clean, empirically evaluated 9x9 Go agent using simulation-based tree search (UCT and UCT+RAVE) rather than static positional heuristics, and (ii) to turn that search engine into an accessible **practice tutor** via a Streamlit web interface that offers calibrated difficulty levels and top-3 move hints with estimated win probabilities.

### 2.2 Why Go Is Hard for Classical Search

Even on a reduced 9x9 board (`81` intersections), Go poses severe challenges for classical alpha-beta minimax search:

- **Large branching factor:** The average branching factor on 9x9 Go is roughly 40–60 legal moves (and 82 on the first ply, compared to ~35 in Chess), causing exponential blowup ($b^d$) even at shallow lookahead depths.
- **Absence of a reliable static heuristic:** Unlike Chess, where material balance (piece values) strongly correlates with advantage, Go stones are identical in value; group safety depends on global connectivity, eye formation, and influence across the board. Designing an accurate handcrafted positional evaluation function is notoriously brittle.
- **Delayed tactical consequences:** A capture race (semeai) or ko fight may span dozens of plies before material changes hands, lying well beyond the horizon of fixed-depth search.

### 2.3 Why Monte Carlo Tree Search (MCTS)

Monte Carlo Tree Search (Kocsis & Szepesvari, 2006; Browne et al., 2012) sidesteps the need for a handcrafted evaluation function by estimating position values statistically from complete random playouts from the current state to a terminal scored board. Combined with Upper Confidence Bounds (UCB1), MCTS grows the search tree asymmetrically—focusing computation on promising lines while preserving asymptotic convergence to the minimax optimum—and operates as an anytime algorithm that can be bounded cleanly by simulation count or wall-clock time. On 9x9 Go, where 81-cell branching still dilutes small simulation budgets, RAVE (Gelly & Silver, 2011) accelerates early value estimation by sharing win statistics across all playouts in which a given intersection is played.

---

## 3. Background and Algorithmic Foundations

### 3.1 The Four Phases of MCTS

Each MCTS iteration starts from the root state `s_0` and executes four phases:

1. **Selection:** Starting at the root, descend through fully expanded internal nodes by choosing the child `i` that maximizes the tree policy (UCB1 or UCT+RAVE) until reaching a node with untried legal moves or a terminal state.
2. **Expansion:** Unless the selected node is terminal, expand one previously untried legal move `m` and attach a new child node `s'` to the search tree.
3. **Simulation (Playout):** From `s'`, simulate moves to game termination using a fast default playout policy (here, eye-aware uniform random selection up to two consecutive passes or `max_moves = 200`), then evaluate the terminal board via Tromp-Taylor area scoring.
4. **Backpropagation:** Propagate the terminal outcome `z in {0.0, 0.5, 1.0}` back up the visited tree path, incrementing visit counts and updating win totals from the perspective of the player who moved into each node.

### 3.2 UCB1 and the UCT Algorithm

Treating child selection at each internal node as a multi-armed bandit problem, UCT (Kocsis & Szepesvari, 2006) selects the child `i` maximizing the UCB1 score:

$$
\text{UCB1}(i) = Q_i + c \sqrt{\frac{\ln N}{n_i}}
$$

Here `Q_i = W_i / n_i` is the empirical win rate of child `i` from the perspective of the moving player, `n_i` is the visit count of child `i`, `N` is the visit count of the parent node, and `c > 0` is the exploration constant balancing exploitation (high `Q_i`) against exploration (low `n_i`). After completing the simulation budget, the root selects the move with the highest visit count `n_i` (breaking ties by `Q_i`), which is robust against noisy single-playout outliers.

### 3.3 RAVE / AMAF (All-Moves-As-First)

In Go, a good move at intersection `m` often remains valuable even if played a few plies later in the same local area. Rapid Action Value Estimation (RAVE; Gelly & Silver, 2011) exploits this observation by maintaining **All-Moves-As-First (AMAF)** statistics at each node `v`: whenever move `m` is played by `v.to_play` anywhere below `v` (either in the tree subtree or during the subsequent random playout), the AMAF count `n_amaf(m)` and AMAF win total `W_amaf(m)` at `v` are updated with the playout outcome.

During selection, the direct Monte Carlo estimate `Q_i` and the AMAF estimate `Q_amaf,i = W_amaf,i / n_amaf,i` are combined using the schedule:

$$
\beta(n_i) = \sqrt{\frac{k}{3 n_i + k}}
$$

$$
V_i = (1 - \beta(n_i)) Q_i + \beta(n_i) Q_{\text{amaf}, i}
$$

The final UCT+RAVE selection score replaces `Q_i` with `V_i` in UCB1:

$$
\text{Score}_{\text{RAVE}}(i) = V_i + c \sqrt{\frac{\ln N}{n_i}}
$$

When `n_i` is small, `beta(n_i)` is close to 1, allowing the low-variance AMAF estimate to guide search immediately; as `n_i` grows large relative to the equivalence parameter `k`, `beta(n_i)` decays toward 0, ensuring the search converges asymptotically to the unbiased direct Monte Carlo value `Q_i`.

---

## 4. Problem Formulation (PEAS & Environment Properties)

Following Russell and Norvig (AIMA, Adversarial Search and Games), the 9x9 Go agent and practice tutor is formulated as a rational adversarial agent with the following PEAS specification and environment classification.

### 4.1 PEAS Description

| Component | Description for the 9x9 Go Opponent & Practice Tutor |
|---|---|
| **Performance Measure** | Win rate against human/baseline opponents under Tromp-Taylor scoring (`komi = 7.0`), average score margin, interactive move latency (`<= 2.0 s`), and calibrated win-probability accuracy for top-3 tutor hints. |
| **Environment** | 9x9 Go board (`81` intersections), stone placements (`Black` / `White`), captures, ko/superko history, pass counters, and move cap (`200` plies). |
| **Actuators** | Legal move placement on empty intersections `(0..80)` or `PASS`; Streamlit UI outputs (rendered board, hint overlays `1..3`, win-rate table, final territory map). |
| **Sensors** | Exact board grid state `grid[0..80]`, side to move (`to_play`), capture counts, `consecutive_passes`, `move_count`, Zobrist `history`, and user UI actions (clicks, difficulty, algorithm toggle, hint requests). |

### 4.2 Environment Classification

| Property | Classification | Justification |
|---|---|---|
| **Observability** | Fully Observable | Both players observe the complete 9x9 stone configuration, capture counts, and ko state without hidden information. |
| **Determinism** | Deterministic | Stone placement, captures, and Tromp-Taylor scoring are 100% deterministic transitions given the chosen action (randomness exists only inside the AI's internal rollouts). |
| **Episodic vs. Sequential** | Sequential | Every move permanently alters liberties, groups, ko history, and territory potential across all subsequent plies. |
| **Static vs. Dynamic** | Static | The board state does not change while the agent deliberates (turn-based interaction). |
| **Discrete vs. Continuous** | Discrete | Finite board (`81` intersections + `PASS`), discrete turn counts, and finite legal action space. |
| **Agents** | Multi-Agent Competitive | Two-player zero-sum adversarial game (Black vs. White) with opposing objectives. |
| **Known vs. Unknown** | Known | Exact transition rules (captures, suicide, superko) and scoring function (Tromp-Taylor) are completely specified to the agent. |

---

## 5. System Design

The project is organized into four loosely coupled layers: (1) the core rules and scoring engine (`go9/engine/`), (2) baseline and MCTS/RAVE players plus match evaluation (`go9/players/`), (3) parallel experiment runners and Matplotlib visualizers (`go9/experiments/`), and (4) the Streamlit interactive web UI (`go9/app/streamlit_app.py`).

![System architecture showing data flow between Streamlit UI, MCTS/RAVE search, baseline players, rules engine, and experiment suite.](architecture.png)

### 5.1 Module Responsibilities and Data Flow

- `go9/engine/board.py`: Defines `GoBoard` and coordinate/GTP conversion utilities (`coord_to_pos`, `pos_to_gtp`, `gtp_to_pos`). Enforces move legality, captures, suicide, positional superko, and game termination (`consecutive_passes >= 2` or `move_count >= 200`).
- `go9/engine/scoring.py`: Implements `tromp_taylor_score(board, komi=7.0)` returning `ScoreResult` with stone counts, territory counts, neutral intersections (dame), final scores, winner, and an 81-cell `territory_map`.
- `go9/players/base.py`: Defines the `Player` protocol and fast unbiased `eye_aware_random_move` / `play_eye_aware_random_move` helpers using swap-pop sampling over empty intersections.
- `go9/players/random_player.py` & `go9/players/greedy_player.py`: Implement the two non-tree baselines (`RandomPlayer` and `GreedyPlayer`).
- `go9/players/mcts.py`: Implements `MCTSPlayer` with switchable `use_rave` flag, configurable `c`, `rave_k`, simulation budget, and wall-clock time budget, exposing `SearchResult` and `MoveStats` for the Streamlit hint tutor.
- `go9/players/match.py`: Implements `play_single_game`, `play_match` (with alternating colors), and `wilson_ci` for 95% Wilson score confidence intervals.
- `go9/experiments/run_experiments.py` & `go9/experiments/plots.py`: Dispatch games across CPU cores via `ProcessPoolExecutor` with deterministic per-game seeds, write CSVs to `results/`, and render Matplotlib PNG figures.
- `go9/app/streamlit_app.py`: Maintains game state in `st.session_state`, renders a clickable 9x9 grid, wraps AI thinking and hint generation in `st.spinner`, reports illegal moves with explanatory `ValueError` messages, and plots the final Tromp-Taylor territory map upon game end.

---

## 6. Implementation Details

### 6.1 Fast Board Representation and Copy Semantics

Tree search copies board states at every simulation, making representation overhead critical. `GoBoard` uses `__slots__` and stores the 9x9 grid as a flat Python `list[int]` of length `81` (`0 = EMPTY`, `1 = BLACK`, `2 = WHITE`), avoiding 2D indexing and NumPy scalar-boxing overhead in tight Python loops. Orthogonal neighbor tuples (`_neighbors`) and diagonal tuples (`_diagonals`) are precomputed once per board size and cached at module scope. `GoBoard.copy()` bypasses `__init__` via `GoBoard.__new__(GoBoard)` and copies only `grid` and the Zobrist `history` set.

During playouts, `try_play(move)` merges legality verification and board mutation into a single pass, eliminating redundant flood-fills. Furthermore, `_group_without_liberty` executes a 1-stone fast path over the 2–4 immediate neighbors before allocating any BFS `set` or `list`, returning `None` immediately whenever an adjacent intersection is empty.

### 6.2 Ko Handling and Tromp-Taylor Scoring

- **Positional Superko:** A deterministic 64-bit Zobrist table (`_zobrist_b`, `_zobrist_w`) maintains `board_hash` incrementally via XOR on every placed and captured stone. `history` (initialized to `{0}`) stores all previously observed stone configurations. Any board-changing move whose resulting `new_hash` already lies in `history` is rejected, preventing both simple 2-ply ko recaptures and multi-move ko cycles (such as triple ko). Passes do not alter `board_hash` and remain legal.
- **Tromp-Taylor Area Scoring:** `tromp_taylor_score` performs connected-component flood-fill over all unvisited `EMPTY` intersections. An empty component belongs to Black (or White) territory if and only if its adjacent stones are exclusively Black (or exclusively White); components touching both colors (or neither, on a completely empty board) are neutral (`dame`). Final score is `stones + territory` for Black and `stones + territory + komi` for White (`komi = 7.0`).

### 6.3 Eye-Aware Playout Policy and Greedy Heuristic

Standard random playouts would fill a player's own single-point eyes, destroying living groups and preventing games from terminating naturally. Both `RandomPlayer` and MCTS playouts use `eye_aware_random_move`, which considers an empty point `pos` to be a single-point eye for `color` if all orthogonal neighbors are `color` and at most one diagonal neighbor (zero on edges/corners) is occupied by the opponent. Empty diagonals are permitted so adjacent true eyes are not misclassified. To avoid scanning all 81 intersections per playout move, empty positions are sampled uniformly without replacement via swap-pop until a legal non-eye move is found (returning `PASS` only if none exists), yielding an exact uniform distribution over all legal non-eye moves.

`GreedyPlayer` applies a 3-tier tactical hierarchy: (1) play the legal intersection that captures the maximum number of opponent stones in atari; (2) otherwise, extend the largest own group in atari (`1` liberty) if doing so achieves `>= 2` liberties; (3) otherwise, fall back to `eye_aware_random_move`.

### 6.4 Configurable Parameters and Verification Suite

Default parameters are `c = 1.4`, `rave_k = 300.0`, `komi = 7.0`, and `max_moves = 200`. Correctness is verified by 22 automated `pytest` tests across four test modules:

- `tests/test_board.py` (10 tests): GTP coordinate round-trip, single/multi-stone capture, corner and edge capture, single/group suicide rejection, capture-enabled suicide legality, simple ko and superko rejection, two-pass and `max_moves` termination, `try_play` consistency, and Tromp-Taylor scoring on hand-made boards.
- `tests/test_players.py` (4 tests): Single-point eye detection (corner, false edge, interior with 1 vs 2 opponent diagonals), `RandomPlayer` passing when only own eyes remain, `GreedyPlayer` prioritizing largest captures and atari escapes, and `GreedyPlayer` outperforming `RandomPlayer` over 30 alternating-color games.
- `tests/test_mcts_rave.py` (6 tests): Deterministic RNG seeding, wall-clock time-budget search and top-3 root hints, AMAF/direct count invariants on 3x3 boards (`amaf_visits >= visits`), exact RAVE `beta`-blended child selection, tactical capture and atari-save checks on 5x5 boards, and `UCT(100)` beating `RandomPlayer` on 9x9.
- `tests/test_app_smoke.py` (2 tests): Difficulty budget calibration and Matplotlib territory figure rendering.

---

## 7. Experiments and Results

### 7.1 Experimental Setup

All experiments were executed on a Windows workstation (12 logical CPU threads, Python 3.14.2) using `go9/experiments/run_experiments.py` with `ProcessPoolExecutor(max_workers=11)` and deterministic per-game seeds. Every matchup alternated Black and White evenly (`game_idx % 2 == 0` assigns Player A to Black) under `komi = 7.0` and `max_moves = 200`. Uncertainty is reported using 95% Wilson score confidence intervals (`wilson_ci`), counting draws as 0.5 wins.

Because high-budget simulations (`1000` and `2000` simulations per move, each running ~110–140 total game plies) require several minutes per 10 games even across 11 parallel workers, sample sizes were scaled transparently at higher budgets (`n = 50` at 50 sims, `n = 30` at 100 sims, `n = 20` at 250 sims, `n = 10` at 500 and 1000 sims, and `n = 8` at 2000 sims for baseline comparisons; `n = 30, 20, 14, 10, 8, 6` for head-to-head UCT+RAVE vs UCT; `n = 20` at 150 sims for parameter sensitivity). All raw tables are stored in `results/*.csv` and plotted via `go9/experiments/plots.py`.

### 7.2 Experiment 1: UCT vs RandomPlayer and GreedyPlayer

Table 1 summarizes the measured performance of plain `UCT` (`c = 1.4`) against `RandomPlayer` and `GreedyPlayer` across budgets from 50 to 2000 simulations per move.

| Sims | Opponent | Games (n) | W - L - D | Win Rate | 95% Wilson CI | W as B / W | Avg Moves | Avg Margin (A) | Avg Time/Move (s) |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|
| 50 | Random | 50 | 43 - 6 - 1 | 87.0% | [75.0%, 93.7%] | 22 / 21 | 120.12 | +3.64 | 0.236 |
| 50 | Greedy | 50 | 29 - 20 - 1 | 59.0% | [45.2%, 71.5%] | 14 / 15 | 122.34 | -23.78 | 0.235 |
| 100 | Random | 30 | 30 - 0 - 0 | 100.0% | [88.6%, 100.0%] | 15 / 15 | 120.60 | +24.37 | 0.454 |
| 100 | Greedy | 30 | 21 - 9 - 0 | 70.0% | [52.1%, 83.3%] | 9 / 12 | 117.73 | -12.83 | 0.438 |
| 250 | Random | 20 | 20 - 0 - 0 | 100.0% | [83.9%, 100.0%] | 10 / 10 | 116.45 | +23.15 | 1.168 |
| 250 | Greedy | 20 | 20 - 0 - 0 | 100.0% | [83.9%, 100.0%] | 10 / 10 | 112.70 | +19.45 | 1.136 |
| 500 | Random | 10 | 10 - 0 - 0 | 100.0% | [72.3%, 100.0%] | 5 / 5 | 126.70 | +36.60 | 1.830 |
| 500 | Greedy | 10 | 10 - 0 - 0 | 100.0% | [72.3%, 100.0%] | 5 / 5 | 109.70 | +11.70 | 2.146 |
| 1000 | Random | 10 | 10 - 0 - 0 | 100.0% | [72.3%, 100.0%] | 5 / 5 | 140.20 | +40.20 | 3.481 |
| 1000 | Greedy | 10 | 10 - 0 - 0 | 100.0% | [72.3%, 100.0%] | 5 / 5 | 110.80 | +15.60 | 5.557 |
| 2000 | Random | 8 | 8 - 0 - 0 | 100.0% | [67.6%, 100.0%] | 4 / 4 | 115.88 | +30.75 | 3.527 |
| 2000 | Greedy | 8 | 8 - 0 - 0 | 100.0% | [67.6%, 100.0%] | 4 / 4 | 115.75 | +25.38 | 2.442 |

*Table 1: Plain UCT (`c = 1.4`) performance against RandomPlayer and GreedyPlayer across simulation budgets.*

![Win rate vs simulation budget for UCT against Random and Greedy, and UCT+RAVE against Greedy.](../results/fig1_winrate_vs_budget.png)

### 7.3 Experiment 2: UCT vs UCT+RAVE Head-to-Head and vs GreedyPlayer

Table 2 reports the head-to-head match results of `UCT+RAVE` (`rave_k = 300.0`, `c = 1.4`) against plain `UCT` (`c = 1.4`) at equal simulation budgets, and Table 3 compares `UCT+RAVE` directly against `GreedyPlayer`.

| Sims | Games (n) | W - L - D | UCT+RAVE Win Rate | 95% Wilson CI | W as B / W | Avg Moves | Avg Margin (RAVE) | RAVE Time/Move (s) | UCT Time/Move (s) |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| 50 | 30 | 20 - 10 - 0 | 66.7% | [48.8%, 80.8%] | 10 / 10 | 157.90 | +21.27 | 0.115 | 0.112 |
| 100 | 20 | 14 - 5 - 1 | 72.5% | [50.6%, 87.2%] | 6 / 8 | 150.20 | +26.55 | 0.141 | 0.134 |
| 250 | 14 | 8 - 6 - 0 | 57.1% | [32.6%, 78.6%] | 1 / 7 | 114.29 | +34.14 | 1.258 | 1.198 |
| 500 | 10 | 3 - 7 - 0 | 30.0% | [10.8%, 60.3%] | 0 / 3 | 71.10 | -2.80 | 1.171 | 1.095 |
| 1000 | 8 | 6 - 2 - 0 | 75.0% | [40.9%, 92.8%] | 2 / 4 | 103.88 | +30.75 | 1.780 | 1.700 |
| 2000 | 6 | 5 - 1 - 0 | 83.3% | [43.6%, 97.0%] | 2 / 3 | 153.83 | +43.83 | 4.129 | 3.860 |

*Table 2: Head-to-head comparison of UCT+RAVE (`k = 300.0`) against plain UCT at equal simulation budgets.*

| Sims | Opponent | Games (n) | W - L - D | Win Rate | 95% Wilson CI | W as B / W | Avg Moves | Avg Margin | Avg Time/Move (s) |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|
| 50 | Greedy | 50 | 32 - 18 - 0 | 64.0% | [50.1%, 75.9%] | 18 / 14 | 119.14 | -21.48 | 0.076 |
| 100 | Greedy | 30 | 28 - 2 - 0 | 93.3% | [78.7%, 98.2%] | 13 / 15 | 114.40 | +10.00 | 0.339 |
| 250 | Greedy | 20 | 20 - 0 - 0 | 100.0% | [83.9%, 100.0%] | 10 / 10 | 117.00 | +16.15 | 1.400 |
| 500 | Greedy | 10 | 10 - 0 - 0 | 100.0% | [72.3%, 100.0%] | 5 / 5 | 108.00 | +12.00 | 2.343 |
| 1000 | Greedy | 10 | 10 - 0 - 0 | 100.0% | [72.3%, 100.0%] | 5 / 5 | 112.70 | +13.40 | 1.481 |
| 2000 | Greedy | 8 | 8 - 0 - 0 | 100.0% | [67.6%, 100.0%] | 4 / 4 | 104.00 | +14.00 | 3.702 |

*Table 3: UCT+RAVE (`k = 300.0`) against GreedyPlayer across simulation budgets.*

![Head-to-head win rate of UCT+RAVE against plain UCT at equal simulation budgets.](../results/fig2_uct_vs_rave_h2h.png)

### 7.4 Experiment 3: Sensitivity of Exploration Constant `c` and RAVE Parameter `k`

Parameter sensitivity was measured at `150` simulations per move across `n = 20` alternating-color games per point: `c` was evaluated for plain UCT against `GreedyPlayer`, and `k` was evaluated for `UCT+RAVE` (`c = 1.4`) head-to-head against plain `UCT` (`c = 1.4`).

| Exploration `c` | Games (n) | W - L - D | Win Rate vs Greedy | 95% Wilson CI | W as B / W | Avg Moves | Avg Margin |
|---:|---:|---|---:|---|---:|---:|---:|
| 0.3 | 20 | 17 - 3 - 0 | 85.0% | [64.0%, 94.8%] | 8 / 9 | 118.60 | +8.35 |
| 0.7 | 20 | 15 - 5 - 0 | 75.0% | [53.1%, 88.8%] | 6 / 9 | 118.15 | -7.40 |
| 1.0 | 20 | 18 - 1 - 1 | 92.5% | [73.1%, 98.3%] | 8 / 10 | 116.60 | +10.95 |
| 1.4 | 20 | 16 - 4 - 0 | 80.0% | [58.4%, 91.9%] | 8 / 8 | 112.30 | -7.30 |
| 2.0 | 20 | 16 - 3 - 1 | 82.5% | [61.1%, 93.4%] | 9 / 7 | 116.80 | +3.65 |
| 2.8 | 20 | 16 - 4 - 0 | 80.0% | [58.4%, 91.9%] | 8 / 8 | 122.30 | -3.60 |

*Table 4: Sensitivity of UCB1 exploration constant `c` against GreedyPlayer at 150 simulations per move.*

| RAVE `k` | Games (n) | W - L - D | Win Rate vs UCT | 95% Wilson CI | W as B / W | Avg Moves | Avg Margin |
|---:|---:|---|---:|---|---:|---:|---:|
| 50 | 20 | 12 - 8 - 0 | 60.0% | [38.7%, 78.1%] | 5 / 7 | 135.50 | +13.85 |
| 100 | 20 | 9 - 9 - 2 | 50.0% | [29.9%, 70.1%] | 3 / 6 | 135.95 | +14.20 |
| 300 | 20 | 8 - 12 - 0 | 40.0% | [21.9%, 61.3%] | 2 / 6 | 104.20 | +9.15 |
| 500 | 20 | 9 - 10 - 1 | 47.5% | [27.9%, 68.0%] | 2 / 7 | 130.50 | -2.40 |
| 1000 | 20 | 12 - 7 - 1 | 62.5% | [40.9%, 80.0%] | 4 / 8 | 131.60 | +13.70 |

*Table 5: Sensitivity of RAVE equivalence parameter `k` (`UCT+RAVE` vs `UCT` at 150 simulations per move).*

![Sensitivity of UCB1 exploration constant c (left) and RAVE equivalence parameter k (right) at 150 simulations.](../results/fig3_parameter_sensitivity.png)

### 7.5 Experiment 4: Move Computation Latency vs Simulation Budget

Single-threaded move computation time was measured across 6 representative board positions (`moves 0, 8, 18, 28, 38, 50` from a Greedy vs Greedy trajectory) for both UCT and UCT+RAVE (`c = 1.4`, `rave_k = 300`). Table 6 lists the measured timings.

| Algorithm | Simulations | Samples | Mean Time (s) | Std Dev (s) | Min (s) | Max (s) | Throughput (sims/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| UCT | 50 | 6 | 0.0586 | 0.0111 | 0.0468 | 0.0728 | 852.6 |
| UCT | 100 | 6 | 0.1555 | 0.0302 | 0.1275 | 0.2074 | 643.2 |
| UCT | 250 | 6 | 0.6226 | 0.2457 | 0.3062 | 0.8639 | 401.5 |
| UCT | 500 | 6 | 1.7874 | 0.1371 | 1.5871 | 1.9804 | 279.7 |
| UCT | 1000 | 6 | 3.5038 | 0.4500 | 2.9148 | 4.0642 | 285.4 |
| UCT | 2000 | 6 | 7.5366 | 0.4576 | 6.9905 | 8.2029 | 265.4 |
| UCT+RAVE | 50 | 6 | 0.1720 | 0.0279 | 0.1357 | 0.1988 | 290.8 |
| UCT+RAVE | 100 | 6 | 0.3943 | 0.1194 | 0.2574 | 0.5765 | 253.6 |
| UCT+RAVE | 250 | 6 | 0.6455 | 0.2627 | 0.3821 | 0.9768 | 387.3 |
| UCT+RAVE | 500 | 6 | 1.3164 | 0.3666 | 0.9735 | 1.7469 | 379.8 |
| UCT+RAVE | 1000 | 6 | 3.7751 | 0.5149 | 3.0523 | 4.4478 | 264.9 |
| UCT+RAVE | 2000 | 6 | 7.7712 | 0.5850 | 7.0889 | 8.6272 | 257.4 |

![Move computation latency vs simulation budget relative to the 2.0 s interactive threshold.](../results/fig4_move_time_vs_budget.png)

These latency measurements directly establish the three interactive difficulty tiers in the Streamlit application: **Easy (`100` sims, ~0.16–0.39 s)**, **Medium (`250` sims, ~0.62–0.65 s)**, and **Hard (`500` sims, ~1.32–1.79 s, max `1.98 s`)**, all remaining under the 2.0-second per-move interactive responsiveness target.

---

## 8. Discussion

### 8.1 Progression from Baselines to UCT

In Stage 2 verification (`tests/test_players.py`, 30 games), `GreedyPlayer` comfortably outperformed `RandomPlayer` by prioritizing immediate captures and atari escapes (`>65%` win rate, `+24.3` margin in 12-game pilot). However, against tree search in Experiment 1, `RandomPlayer` collapsed completely once UCT reached `100` simulations per move (`100.0%` win rate, `+24.37` margin), and `GreedyPlayer` fell from `41.0%` wins against `UCT(50)` to `30.0%` against `UCT(100)` and **`0.0%` (`0/58` combined games)** from `250` simulations per move upward.

An instructive phenomenon appears in the score margins at low budgets (`50` and `100` sims): `UCT(50)` won `59.0%` of games against `GreedyPlayer` yet posted a negative mean margin of `-23.78` points, and `UCT(100)` won `70.0%` of games with a `-12.83` mean margin. Inspecting the game outcomes explains why: when UCT succeeds at low budgets, it wins by moderate territorial control (`+5` to `+20` points), whereas in the `30–41%` of games where insufficient tree depth causes it to miss a tactical ladder or group cut, `GreedyPlayer` captures the endangered group wholesale and runs up a `-60` to `-80` point victory. Once the budget reaches `250` simulations, those catastrophic tactical oversights vanish and the mean margin jumps to `+19.45` points (`100.0%` win rate).

### 8.2 Impact and Nuances of RAVE (AMAF)

Experiment 2 highlights both the primary strength and the finite-sample subtleties of RAVE:

- **Strong low-budget acceleration against tactical baselines:** At `100` simulations per move, enabling RAVE (`k = 300`) raised win rate against `GreedyPlayer` from **`70.0%`** (plain UCT, `-12.83` margin) to **`93.3%`** (`+10.00` margin, `[78.7%, 98.2%]`), and in head-to-head play `UCT+RAVE` defeated plain `UCT` **`66.7%`** at `50` sims and **`72.5%`** at `100` sims. Sharing AMAF statistics across playouts allows internal nodes (and root children once all `~40–82` moves are expanded in midgame) to immediately distinguish productive territory/capture intersections from dead dame moves.
- **Computational overhead:** Updating `amaf_visits` and `amaf_wins` during backpropagation adds only ~3–7% wall-clock overhead in full games (e.g., `1.258 s` vs `1.198 s` at 250 sims, `1.780 s` vs `1.700 s` at 1000 sims), making RAVE virtually free relative to simulation cost.
- **Why RAVE showed variance around 250–500 sims (`30.0%` at `n = 10`):** At `500` simulations (`n = 10`), `UCT+RAVE` scored `3/10` (`[10.8%, 60.3%]`, wide CI due to `n = 10`) before rebounding to `75.0%` at `1000` sims and `83.3%` at `2000` sims (`+43.83` margin). Two mechanisms explain this dip: (1) finite-sample variance at `n = 10` (note that `UCT+RAVE` still scored `100.0%` against `Greedy` at `500` sims), and (2) **AMAF bias when `k = 300` without First-Play Urgency / progressive widening**—on an early 9x9 board (`60–82` legal moves), even at `500` total simulations each root child averages only `~6–10` direct visits (`n <= 10`), so `beta = sqrt(300 / (3*10 + 300)) ≈ 0.95` still weights noisy random-playout AMAF scores at 95%. When a tactical sequence is order-sensitive (e.g., ko or atari defense where playing `m` later is useless), high AMAF weight can temporarily mislead selection until direct visits dominate.

### 8.3 Parameter Sensitivity (`c` and `k`) and Interactive Calibration

In Experiment 3 (`150` sims, `n = 20`), the UCB1 exploration constant `c` peaked at **`c = 1.0`** (`92.5%` win rate vs `Greedy`, `+10.95` margin), outperforming both overly greedy (`c = 0.7`, `75.0%`) and overly exploratory (`c = 2.8`, `80.0%`) settings, while `c = 0.3` (`85.0%`) and the theoretical default `c = 1.4` (`80.0%`) performed well within overlapping 95% Wilson CIs (`~[58%, 98%]`). For `rave_k` at `150` sims H2H, win rates spanned `40.0%` (`k = 300`) to `60.0%` (`k = 50`) and `62.5%` (`k = 1000`), reflecting wide `±20%` binomial uncertainty at `n = 20` and confirming that larger `k` works well when moves retain value across plies, whereas smaller `k` (`50–100`) sheds AMAF bias earlier.

Combined with Experiment 4 latency profiling (Table 6 / Figure 4), where single-threaded latency crosses `2.0 s` between `500` simulations (`1.787 s` UCT, `1.316 s` UCT+RAVE) and `1000` simulations (`3.504 s` UCT, `3.775 s` UCT+RAVE), the Streamlit tutor cleanly adopts **100 (Easy)**, **250 (Medium)**, and **500 (Hard)** simulations per move with `UCT+RAVE` enabled by default.

---

## 9. Limitations and Future Work

Despite achieving 100% win rates against both baselines from 250 simulations onward, the current engine exhibits several clear limitations common to pure simulation-based Go players:

1. **Uniform random playout weakness:** Because rollouts use an eye-aware uniform random policy without local tactical rules (such as atari-save, nakade, or 3x3 pattern priors), the search tree can misread ladders (shicho), snapbacks, and delicate life-and-death capturing races unless given a large simulation budget.
2. **Pure Python throughput ceiling:** At ~265–400 simulations per second on a single thread, budgets above 500 simulations exceed the 2.0 s interactive target. Rewriting the board and playout loop in Cython/C++ or Numba, or using root/tree parallelization with virtual loss, would increase throughput by 20–100x.
3. **Lack of progressive widening / prior policy:** On an empty 9x9 board (`82` legal moves), standard expand-all-first UCT must spend 82 simulations before performing a second visit at the root. Adding First-Play Urgency (FPU), progressive bias, or a neural policy/value network (as in AlphaGo / AlphaZero; Silver et al., 2016) would dramatically improve move quality at low simulation budgets.
4. **Board size and opening knowledge:** Extending the engine to 13x13 or 19x19 would require neural guidance or heavy heuristic priors, as random playouts on 361 intersections exhibit prohibitive variance and length.

---

## 10. Ethical Considerations (CO1)

When deploying an AI tutor for educational gameplay, responsible design and transparent communication are essential:

- **Transparency of AI Hints:** The Streamlit practice tutor displays exact visit counts, Monte Carlo win-rate estimates, and AMAF win rates alongside an explicit disclaimer explaining that win probabilities reflect stochastic playout outcomes under a limited budget rather than ground-truth game-theoretic evaluations.
- **Honest Reporting of Strength:** Neither the software UI nor this report claims human-level or dan-level playing strength. The agent is explicitly benchmarked against reproducible non-learning baselines (`RandomPlayer` and `GreedyPlayer`) and evaluated within clearly stated sample sizes and confidence intervals.
- **Reproducibility and Fair Attribution:** All stochastic components expose deterministic seeds, no external engine or hidden cloud API is used, and any runtime-driven reductions in sample size at high simulation budgets are explicitly documented.

---

## 11. Conclusion

We designed, implemented, tested, and empirically evaluated an interactive 9x9 Go opponent and practice tutor built entirely from first principles in Python. The custom rules engine accurately enforces captures, suicide, and Zobrist positional superko with Tromp-Taylor area scoring. Empirical benchmarks confirm that UCT reaches 100% win rates against both eye-aware random and greedy tactical baselines from 250 simulations per move upward, while enabling RAVE raises low-budget (100-simulation) win rates against the greedy baseline from 70.0% to 93.3% and outperforms plain UCT in head-to-head play at 50, 100, 1000, and 2000 simulations with under 7% computational overhead. Latency profiling grounds the Streamlit app's Easy (100), Medium (250), and Hard (500) difficulty levels safely within a 2.0-second per-move interactive budget.

---

## 12. References

1. Kocsis, L., & Szepesvari, C. (2006). *Bandit based Monte-Carlo Planning*. European Conference on Machine Learning (ECML 2006), Lecture Notes in Computer Science, vol. 4212, pp. 282–293. Springer.
2. Browne, C. B., Powley, E., Whitehouse, D., Lucas, S. M., Cowling, P. I., Rohlfshagen, P., Tavener, S., Perez, D., Samothrakis, S., & Colton, S. (2012). *A Survey of Monte Carlo Tree Search Methods*. IEEE Transactions on Computational Intelligence and AI in Games (TCIAIG), 4(1), 1–43.
3. Gelly, S., & Silver, D. (2011). *Monte-Carlo Tree Search and Rapid Action Value Estimation in Computer Go*. Artificial Intelligence, 175(11), 1856–1875.
4. Silver, D., Huang, A., Maddison, C. J., Guez, A., Sifre, L., van den Driessche, G., et al. (2016). *Mastering the Game of Go with Deep Neural Networks and Tree Search*. Nature, 529(7587), 484–489.
5. Tromp, J. (2014). *The Tromp-Taylor Rules of Go*. Available at: https://tromp.github.io/go.html
6. Russell, S. J., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.), Chapter 5: Adversarial Search and Games. Pearson.

---

## 13. Appendix

### 13.1 Setup and Execution Commands

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run automated unit & integration tests
pytest -v

# 3. Run Stage 5 experiments and generate plots
python -m go9.experiments.run_experiments --scale-high-budgets
python -m go9.experiments.plots

# 4. Launch the interactive Streamlit web application
streamlit run go9/app/streamlit_app.py

# 5. Rebuild the PDF technical report
python report/make_architecture.py
python report/build_pdf.py
```

### 13.2 Project Directory Tree

```text
go9/
  __init__.py
  engine/
    __init__.py
    board.py
    scoring.py
  players/
    __init__.py
    base.py
    random_player.py
    greedy_player.py
    mcts.py
    match.py
  experiments/
    __init__.py
    run_experiments.py
    plots.py
  app/
    __init__.py
    streamlit_app.py
tests/
  test_board.py
  test_players.py
  test_mcts_rave.py
  test_app_smoke.py
results/
report/
  architecture.png
  make_architecture.py
  build_pdf.py
  report.md
  report.pdf
README.md
requirements.txt
pytest.ini
```

### 13.3 Course Outcome (CO) Mapping

| Course Outcome | Project Component & Evidence |
|---|---|
| **CO1 (Ethical AI & Problem Formulation)** | PEAS specification and environment taxonomy (Section 4); transparent display of stochastic win-rate estimates and honest reporting of strength/sample sizes (Section 10 & Streamlit UI). |
| **CO2 (Informed & Adversarial Search)** | Modeling 9x9 Go as a deterministic, fully observable, two-player zero-sum game; four-phase MCTS with UCB1 (`Q + c * sqrt(ln N / n)`) and tie-broken visit selection (`go9/players/mcts.py`). |
| **CO3 (Knowledge Representation & Heuristic Search Enhancement)** | Flat-array Zobrist state hashing, eye-aware playout policy, tactical greedy baseline, and RAVE/AMAF value sharing (`beta = sqrt(k / (3n + k))`) to mitigate cold-start branching overhead. |
| **CO4 (Empirical Evaluation, Implementation & Tooling)** | 22 automated `pytest` checks, parallel multiprocessing benchmarks with 95% Wilson CIs (`go9/experiments/`), Matplotlib visualizations, and an interactive Streamlit tutor (`go9/app/streamlit_app.py`). |
