"""UCT-based Monte Carlo Tree Search with optional RAVE (MC-RAVE / AMAF) for 9x9 Go."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Optional

from go9.engine.board import BLACK, EMPTY, PASS, WHITE, GoBoard, opponent, pos_to_gtp
from go9.engine.scoring import tromp_taylor_score
from go9.players.base import play_eye_aware_random_move


@dataclass(frozen=True)
class MoveStats:
    """Root search statistics for a candidate move (used for move choice and hints)."""

    move: int
    gtp: str
    visits: int
    win_rate: float
    amaf_visits: int
    amaf_win_rate: Optional[float]


@dataclass(frozen=True)
class SearchResult:
    """Summary of an MCTS search from the root position."""

    best_move: int
    simulations_run: int
    elapsed_s: float
    root_win_rate: float
    candidates: list[MoveStats]


class _MCTSNode:
    """Internal search tree node storing UCT and optional RAVE (AMAF) statistics."""

    __slots__ = (
        "move",
        "player",
        "to_play",
        "parent",
        "children",
        "children_by_move",
        "untried_moves",
        "visits",
        "wins",
        "amaf_visits",
        "amaf_wins",
        "is_terminal",
    )

    def __init__(
        self,
        board: GoBoard,
        move: Optional[int] = None,
        player: Optional[int] = None,
        parent: Optional[_MCTSNode] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.move: Optional[int] = move
        # Player who played ``move`` to enter this node; None at root.
        self.player: Optional[int] = player
        self.to_play: int = board.to_play
        self.parent: Optional[_MCTSNode] = parent
        self.children: list[_MCTSNode] = []
        self.children_by_move: dict[int, _MCTSNode] = {}
        self.is_terminal: bool = board.game_over

        if self.is_terminal:
            self.untried_moves: list[int] = []
        else:
            moves = board.legal_moves(include_pass=True)
            if rng is not None:
                rng.shuffle(moves)
            self.untried_moves = moves

        self.visits: int = 0
        self.wins: float = 0.0
        # Keyed by move played by self.to_play at or below this node.
        self.amaf_visits: dict[int, int] = {}
        self.amaf_wins: dict[int, float] = {}

    def select_child(self, c: float, use_rave: bool, rave_k: float) -> _MCTSNode:
        """Select a child maximizing UCB1 (or UCT+RAVE blended value)."""
        log_n = math.log(self.visits)
        best_score = -1e18
        best_child: Optional[_MCTSNode] = None

        amaf_v = self.amaf_visits
        amaf_w = self.amaf_wins

        for child in self.children:
            n = child.visits
            q = child.wins / n

            if use_rave:
                n_amaf = amaf_v.get(child.move, 0)  # type: ignore[arg-type]
                if n_amaf > 0:
                    q_amaf = amaf_w[child.move] / n_amaf  # type: ignore[index]
                    beta = math.sqrt(rave_k / (3.0 * n + rave_k))
                    value = (1.0 - beta) * q + beta * q_amaf
                else:
                    value = q
            else:
                value = q

            score = value + c * math.sqrt(log_n / n)
            if score > best_score:
                best_score = score
                best_child = child

        assert best_child is not None
        return best_child


def _reward_for_player(winner: int, player: Optional[int]) -> float:
    """Return 1.0 for win, 0.5 for draw, 0.0 for loss from ``player``'s perspective."""
    if player is None:
        return 0.0
    if winner == player:
        return 1.0
    if winner == EMPTY:
        return 0.5
    return 0.0


class MCTSPlayer:
    """Monte Carlo Tree Search (UCT) player with switchable RAVE (MC-RAVE).

    Parameters
    ----------
    num_simulations:
        Maximum number of MCTS simulations per move. Set to None only if
        ``time_limit_s`` is provided.
    time_limit_s:
        Optional wall-clock budget in seconds per move.
    c:
        UCB1 exploration constant.
    use_rave:
        When True, enables Rapid Action Value Estimation (AMAF) blending.
    rave_k:
        RAVE equivalence parameter ``k`` in ``beta = sqrt(k / (3 * n + k))``.
    komi:
        Komi used for Tromp-Taylor evaluation at terminal playout states.
    seed:
        Optional RNG seed for reproducibility.
    """

    def __init__(
        self,
        num_simulations: Optional[int] = 500,
        time_limit_s: Optional[float] = None,
        c: float = 1.4,
        use_rave: bool = False,
        rave_k: float = 300.0,
        komi: float = 7.0,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        if num_simulations is None and time_limit_s is None:
            raise ValueError("Provide at least one of num_simulations or time_limit_s.")
        if num_simulations is not None and num_simulations <= 0:
            raise ValueError("num_simulations must be positive.")
        if time_limit_s is not None and time_limit_s <= 0:
            raise ValueError("time_limit_s must be positive.")

        self.num_simulations = num_simulations
        self.time_limit_s = time_limit_s
        self.c = float(c)
        self.use_rave = bool(use_rave)
        self.rave_k = float(rave_k)
        self.komi = float(komi)
        self.rng = random.Random(seed)
        if name is not None:
            self.name = name
        else:
            algo = "UCT+RAVE" if self.use_rave else "UCT"
            budget = (
                f"{num_simulations}"
                if num_simulations is not None
                else f"{time_limit_s:.1f}s"
            )
            self.name = f"{algo}({budget})"

        self.last_search_result: Optional[SearchResult] = None

    def _run_simulation(self, root: _MCTSNode, root_board: GoBoard) -> None:
        """Execute one 4-phase MCTS iteration: select, expand, simulate, backpropagate."""
        node = root
        board = root_board.copy()

        # 1. Selection: descend fully expanded non-terminal nodes via UCB1 / RAVE.
        while not node.is_terminal and not node.untried_moves:
            node = node.select_child(self.c, self.use_rave, self.rave_k)
            board.play(node.move)  # type: ignore[arg-type]

        # 2. Expansion: expand one untried move if the node is non-terminal.
        if not node.is_terminal and node.untried_moves:
            move = node.untried_moves.pop()
            mover = board.to_play
            board.play(move)
            child = _MCTSNode(
                board=board,
                move=move,
                player=mover,
                parent=node,
                rng=self.rng,
            )
            node.children.append(child)
            node.children_by_move[move] = child
            node = child

        # 3. Simulation: eye-aware random playout until game_over (two passes or max_moves).
        playout_black: set[int] = set()
        playout_white: set[int] = set()
        use_rave = self.use_rave
        rng = self.rng
        while not board.game_over:
            mover = board.to_play
            mv = play_eye_aware_random_move(board, rng)
            if use_rave and mv != PASS:
                if mover == BLACK:
                    playout_black.add(mv)
                else:
                    playout_white.add(mv)

        score = tromp_taylor_score(board, komi=self.komi)
        winner = score.winner

        # 4. Backpropagation: update UCT counts and (if enabled) AMAF statistics.
        seen_by_color: dict[int, set[int]] = {
            BLACK: playout_black,
            WHITE: playout_white,
        }
        curr: Optional[_MCTSNode] = node
        while curr is not None:
            curr.visits += 1
            if curr.player is not None:
                curr.wins += _reward_for_player(winner, curr.player)

            if self.use_rave and not curr.is_terminal:
                to_play = curr.to_play
                reward_to_play = _reward_for_player(winner, to_play)
                amaf_v = curr.amaf_visits
                amaf_w = curr.amaf_wins
                for m in seen_by_color[to_play]:
                    amaf_v[m] = amaf_v.get(m, 0) + 1
                    amaf_w[m] = amaf_w.get(m, 0.0) + reward_to_play

            if self.use_rave and curr.player is not None and curr.move is not None and curr.move != PASS:
                seen_by_color[curr.player].add(curr.move)

            curr = curr.parent

    def search(
        self,
        board: GoBoard,
        num_simulations: Optional[int] = None,
        time_limit_s: Optional[float] = None,
    ) -> SearchResult:
        """Run MCTS from ``board`` and return ``SearchResult`` with root statistics."""
        if board.game_over:
            raise ValueError("Cannot search from a terminal board state.")

        t0 = time.perf_counter()
        root = _MCTSNode(board=board, rng=self.rng)

        # Shortcut if PASS is the only legal move.
        if len(root.untried_moves) == 1 and root.untried_moves[0] == PASS:
            elapsed = time.perf_counter() - t0
            cand = MoveStats(
                move=PASS,
                gtp="PASS",
                visits=1,
                win_rate=0.5,
                amaf_visits=0,
                amaf_win_rate=None,
            )
            res = SearchResult(
                best_move=PASS,
                simulations_run=0,
                elapsed_s=elapsed,
                root_win_rate=0.5,
                candidates=[cand],
            )
            self.last_search_result = res
            return res

        sim_budget = self.num_simulations if num_simulations is None else num_simulations
        time_budget = self.time_limit_s if time_limit_s is None else time_limit_s

        sims = 0
        while True:
            self._run_simulation(root, board)
            sims += 1
            if sim_budget is not None and sims >= sim_budget:
                break
            if time_budget is not None and (time.perf_counter() - t0) >= time_budget:
                break

        elapsed = time.perf_counter() - t0

        candidates: list[MoveStats] = []
        for child in root.children:
            assert child.move is not None
            wr = child.wins / child.visits if child.visits > 0 else 0.0
            n_amaf = root.amaf_visits.get(child.move, 0)
            amaf_wr = (
                root.amaf_wins[child.move] / n_amaf if n_amaf > 0 else None
            )
            candidates.append(
                MoveStats(
                    move=child.move,
                    gtp=pos_to_gtp(child.move, board.size),
                    visits=child.visits,
                    win_rate=wr,
                    amaf_visits=n_amaf,
                    amaf_win_rate=amaf_wr,
                )
            )

        # Final move is the most visited child; break ties by win rate (and avoid PASS on tie).
        candidates.sort(
            key=lambda s: (s.visits, s.win_rate, s.move != PASS),
            reverse=True,
        )
        best = candidates[0]
        result = SearchResult(
            best_move=best.move,
            simulations_run=sims,
            elapsed_s=elapsed,
            root_win_rate=best.win_rate,
            candidates=candidates,
        )
        self.last_search_result = result
        return result

    def select_move(self, board: GoBoard) -> int:
        """Select the best move via MCTS search."""
        return self.search(board).best_move

    def get_hint(
        self,
        board: GoBoard,
        top_k: int = 3,
        num_simulations: Optional[int] = None,
    ) -> list[MoveStats]:
        """Return top ``top_k`` candidate moves with visit counts and win probabilities."""
        res = self.search(board, num_simulations=num_simulations)
        return res.candidates[:top_k]
