"""Fast 9x9 Go board representation and rules engine.

Rules implemented:
- 9x9 board (configurable size), Black plays first.
- Captures of opponent groups reduced to zero liberties.
- Suicide moves are illegal unless they capture at least one opponent stone.
- Ko is enforced via positional superko using deterministic 64-bit Zobrist hashes.
- Game ends after two consecutive passes or upon reaching ``max_moves`` (default 200).
"""

from __future__ import annotations

import random
from collections import deque
from typing import Optional

import numpy as np

EMPTY: int = 0
BLACK: int = 1
WHITE: int = 2
PASS: int = -1

DEFAULT_SIZE: int = 9
DEFAULT_MAX_MOVES: int = 200

_GTP_COLS = "ABCDEFGHJKLMNOPQRST"


def opponent(color: int) -> int:
    """Return the opposing stone color."""
    return WHITE if color == BLACK else BLACK


def coord_to_pos(row: int, col: int, size: int = DEFAULT_SIZE) -> int:
    """Convert 0-indexed (row, col) coordinates to flat board index."""
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"Coordinates ({row}, {col}) out of bounds for size {size}.")
    return row * size + col


def pos_to_coord(pos: int, size: int = DEFAULT_SIZE) -> tuple[int, int]:
    """Convert flat board index to 0-indexed (row, col) coordinates."""
    if pos == PASS:
        return (-1, -1)
    if not (0 <= pos < size * size):
        raise ValueError(f"Position {pos} out of bounds for size {size}.")
    return divmod(pos, size)


def pos_to_gtp(pos: int, size: int = DEFAULT_SIZE) -> str:
    """Convert flat board index (or PASS) to standard GTP notation (e.g. 'E5', 'PASS')."""
    if pos == PASS:
        return "PASS"
    row, col = pos_to_coord(pos, size)
    return f"{_GTP_COLS[col]}{size - row}"


def gtp_to_pos(label: str, size: int = DEFAULT_SIZE) -> int:
    """Parse a GTP coordinate string such as 'E5' or 'PASS' into a flat board index."""
    cleaned = label.strip().upper()
    if cleaned == "PASS":
        return PASS
    if len(cleaned) < 2 or cleaned[0] not in _GTP_COLS[:size]:
        raise ValueError(f"Invalid GTP coordinate: {label!r}")
    col = _GTP_COLS.index(cleaned[0])
    try:
        gtp_row = int(cleaned[1:])
    except ValueError as exc:
        raise ValueError(f"Invalid GTP coordinate: {label!r}") from exc
    row = size - gtp_row
    return coord_to_pos(row, col, size)


def _build_geometry(
    size: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Precompute orthogonal neighbor and diagonal neighbor index tables."""
    neighbors: list[tuple[int, ...]] = []
    diagonals: list[tuple[int, ...]] = []
    for r in range(size):
        for c in range(size):
            nb: list[int] = []
            if r > 0:
                nb.append((r - 1) * size + c)
            if r + 1 < size:
                nb.append((r + 1) * size + c)
            if c > 0:
                nb.append(r * size + (c - 1))
            if c + 1 < size:
                nb.append(r * size + (c + 1))
            neighbors.append(tuple(nb))

            dg: list[int] = []
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < size and 0 <= nc < size:
                    dg.append(nr * size + nc)
            diagonals.append(tuple(dg))
    return tuple(neighbors), tuple(diagonals)


def _build_zobrist(size: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Build deterministic 64-bit Zobrist hash tables for BLACK and WHITE stones."""
    rng = random.Random(20260401 + size)
    n = size * size
    black_keys = tuple(rng.getrandbits(64) for _ in range(n))
    white_keys = tuple(rng.getrandbits(64) for _ in range(n))
    return black_keys, white_keys


_GEOMETRY_CACHE: dict[
    int, tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]
] = {}
_ZOBRIST_CACHE: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}


def _get_geometry(
    size: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    cached = _GEOMETRY_CACHE.get(size)
    if cached is None:
        cached = _build_geometry(size)
        _GEOMETRY_CACHE[size] = cached
    return cached


def _get_zobrist(size: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    cached = _ZOBRIST_CACHE.get(size)
    if cached is None:
        cached = _build_zobrist(size)
        _ZOBRIST_CACHE[size] = cached
    return cached


class GoBoard:
    """Fast flat-array Go board supporting 9x9 rules and cheap MCTS cloning.

    Ko handling uses positional superko: no board-changing move may recreate any
    previously observed stone configuration (tracked via 64-bit Zobrist hashes).
    """

    __slots__ = (
        "size",
        "num_intersections",
        "_neighbors",
        "_diagonals",
        "_zobrist_b",
        "_zobrist_w",
        "grid",
        "to_play",
        "move_count",
        "consecutive_passes",
        "captures",
        "last_move",
        "ko_point",
        "max_moves",
        "game_over",
        "board_hash",
        "history",
    )

    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        max_moves: int = DEFAULT_MAX_MOVES,
    ) -> None:
        if size < 2 or size > 19:
            raise ValueError(f"Board size must be between 2 and 19, got {size}.")
        self.size: int = size
        self.num_intersections: int = size * size
        self._neighbors, self._diagonals = _get_geometry(size)
        self._zobrist_b, self._zobrist_w = _get_zobrist(size)
        self.grid: list[int] = [EMPTY] * self.num_intersections
        self.to_play: int = BLACK
        self.move_count: int = 0
        self.consecutive_passes: int = 0
        self.captures: dict[int, int] = {BLACK: 0, WHITE: 0}
        self.last_move: Optional[int] = None
        self.ko_point: Optional[int] = None
        self.max_moves: int = max_moves
        self.game_over: bool = False
        self.board_hash: int = 0
        self.history: set[int] = {0}

    def copy(self) -> GoBoard:
        """Return an independent fast shallow copy suitable for MCTS search."""
        clone = GoBoard.__new__(GoBoard)
        clone.size = self.size
        clone.num_intersections = self.num_intersections
        clone._neighbors = self._neighbors
        clone._diagonals = self._diagonals
        clone._zobrist_b = self._zobrist_b
        clone._zobrist_w = self._zobrist_w
        clone.grid = self.grid.copy()
        clone.to_play = self.to_play
        clone.move_count = self.move_count
        clone.consecutive_passes = self.consecutive_passes
        clone.captures = {BLACK: self.captures[BLACK], WHITE: self.captures[WHITE]}
        clone.last_move = self.last_move
        clone.ko_point = self.ko_point
        clone.max_moves = self.max_moves
        clone.game_over = self.game_over
        clone.board_hash = self.board_hash
        clone.history = self.history.copy()
        return clone

    def get_group_and_liberties(self, pos: int) -> tuple[list[int], set[int]]:
        """Return (group_positions, liberty_positions) for the stone at ``pos``."""
        grid = self.grid
        color = grid[pos]
        if color == EMPTY:
            return [], set()

        neighbors = self._neighbors
        visited: set[int] = {pos}
        group: list[int] = [pos]
        liberties: set[int] = set()
        queue = deque([pos])

        while queue:
            curr = queue.popleft()
            for nb in neighbors[curr]:
                val = grid[nb]
                if val == EMPTY:
                    liberties.add(nb)
                elif val == color and nb not in visited:
                    visited.add(nb)
                    group.append(nb)
                    queue.append(nb)
        return group, liberties

    def _group_without_liberty(self, start: int, ignore_pos: Optional[int] = None) -> Optional[list[int]]:
        """Return all stones in ``start``'s group if it has zero liberties, else None.

        If ``ignore_pos`` is given, that empty intersection is treated as occupied
        (used during legality checks before actually mutating the grid).
        """
        grid = self.grid
        color = grid[start]
        neighbors = self._neighbors

        # Fast path: if the starting stone itself has any empty neighbor, the group
        # definitely has a liberty (avoids allocating set/list in the common case).
        has_friendly = False
        for nb in neighbors[start]:
            if nb == ignore_pos:
                continue
            val = grid[nb]
            if val == EMPTY:
                return None
            if val == color:
                has_friendly = True

        if not has_friendly:
            return [start]

        visited: set[int] = {start}
        group: list[int] = [start]
        idx = 0
        while idx < len(group):
            curr = group[idx]
            idx += 1
            for nb in neighbors[curr]:
                if nb == ignore_pos:
                    continue
                val = grid[nb]
                if val == EMPTY:
                    return None
                if val == color and nb not in visited:
                    visited.add(nb)
                    group.append(nb)
        return group

    def _has_liberty_assuming_move(
        self, pos: int, color: int, captured: set[int]
    ) -> bool:
        """Check whether a newly placed ``color`` stone at ``pos`` has >= 1 liberty."""
        grid = self.grid
        neighbors = self._neighbors
        # Fast path: any empty or freshly captured neighbor immediately gives a liberty.
        for nb in neighbors[pos]:
            if grid[nb] == EMPTY or nb in captured:
                return True

        # Otherwise BFS through friendly neighbors.
        visited: set[int] = {pos}
        stack: list[int] = [pos]
        while stack:
            curr = stack.pop()
            for nb in neighbors[curr]:
                if nb == pos:
                    continue
                if nb in captured:
                    return True
                val = grid[nb]
                if val == EMPTY:
                    return True
                if val == color and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        return False

    def is_legal(self, move: int, color: Optional[int] = None) -> bool:
        """Return True if ``move`` (0..N-1 or PASS) is legal for ``color``."""
        if self.game_over:
            return False
        if move == PASS:
            return True
        if not (0 <= move < self.num_intersections):
            return False
        if self.grid[move] != EMPTY:
            return False

        player = self.to_play if color is None else color
        opp = opponent(player)
        grid = self.grid
        neighbors = self._neighbors

        # Quick path: if at least one neighbor is empty and no neighbor is opponent,
        # no captures can occur, so we only check positional superko in O(1).
        has_empty_nb = False
        has_opp_nb = False
        for nb in neighbors[move]:
            val = grid[nb]
            if val == EMPTY:
                has_empty_nb = True
            elif val == opp:
                has_opp_nb = True

        z_own = self._zobrist_b if player == BLACK else self._zobrist_w
        if not has_opp_nb:
            if not has_empty_nb:
                # Could still connect to a friendly group with external liberties.
                if not self._has_liberty_assuming_move(move, player, set()):
                    return False
            new_hash = self.board_hash ^ z_own[move]
            return new_hash not in self.history

        # Find any opponent groups that would be captured by playing at `move`.
        captured: set[int] = set()
        for nb in neighbors[move]:
            if grid[nb] == opp and nb not in captured:
                dead = self._group_without_liberty(nb, ignore_pos=move)
                if dead is not None:
                    captured.update(dead)

        if not captured and not has_empty_nb:
            if not self._has_liberty_assuming_move(move, player, captured):
                return False

        new_hash = self.board_hash ^ z_own[move]
        if captured:
            z_opp = self._zobrist_w if player == BLACK else self._zobrist_b
            for cap in captured:
                new_hash ^= z_opp[cap]
        return new_hash not in self.history

    def legal_moves(
        self, color: Optional[int] = None, include_pass: bool = True
    ) -> list[int]:
        """Return all legal moves for ``color`` (default: ``self.to_play``)."""
        if self.game_over:
            return []
        player = self.to_play if color is None else color
        moves = [
            pos
            for pos in range(self.num_intersections)
            if self.grid[pos] == EMPTY and self.is_legal(pos, player)
        ]
        if include_pass:
            moves.append(PASS)
        return moves

    def is_single_point_eye(self, pos: int, color: int) -> bool:
        """Return True if ``pos`` is a true-like single-point eye for ``color``.

        All orthogonal neighbors must belong to ``color``. To avoid filling false
        eyes, on the edge/corner zero diagonal neighbors may belong to the
        opponent, and in the interior at most one diagonal neighbor may belong to
        the opponent (empty diagonals are permitted so adjacent true eyes are
        not misclassified).
        """
        grid = self.grid
        if grid[pos] != EMPTY:
            return False
        for nb in self._neighbors[pos]:
            if grid[nb] != color:
                return False
        opp = opponent(color)
        diags = self._diagonals[pos]
        opp_diags = 0
        for dg in diags:
            if grid[dg] == opp:
                opp_diags += 1
        if len(diags) < 4:
            return opp_diags == 0
        return opp_diags <= 1

    def try_play(self, move: int) -> bool:
        """Attempt to play ``move`` in a single legality+commit pass.

        Returns True if the move was legal and played, or False without mutating
        the board if the move is illegal or the game is already over.
        """
        if self.game_over:
            return False

        player = self.to_play
        if move == PASS:
            self.last_move = PASS
            self.ko_point = None
            self.consecutive_passes += 1
            self.move_count += 1
            self.to_play = opponent(player)
            if self.consecutive_passes >= 2 or self.move_count >= self.max_moves:
                self.game_over = True
            return True

        if not (0 <= move < self.num_intersections):
            return False
        grid = self.grid
        if grid[move] != EMPTY:
            return False

        neighbors = self._neighbors
        opp = opponent(player)
        z_own = self._zobrist_b if player == BLACK else self._zobrist_w

        # Quick check of neighbors to avoid extra work when no opponent is adjacent.
        has_empty_nb = False
        has_opp_nb = False
        for nb in neighbors[move]:
            val = grid[nb]
            if val == EMPTY:
                has_empty_nb = True
            elif val == opp:
                has_opp_nb = True

        if not has_opp_nb:
            if not has_empty_nb and not self._has_liberty_assuming_move(move, player, set()):
                return False
            new_hash = self.board_hash ^ z_own[move]
            if new_hash in self.history:
                return False
            grid[move] = player
            self.board_hash = new_hash
            self.history.add(new_hash)
            self.last_move = move
            self.ko_point = None
            self.consecutive_passes = 0
            self.move_count += 1
            self.to_play = opp
            if self.move_count >= self.max_moves:
                self.game_over = True
            return True

        captured: list[int] = []
        captured_set: set[int] = set()
        for nb in neighbors[move]:
            if grid[nb] == opp and nb not in captured_set:
                dead = self._group_without_liberty(nb, ignore_pos=move)
                if dead is not None:
                    captured.extend(dead)
                    captured_set.update(dead)

        if not captured and not has_empty_nb:
            if not self._has_liberty_assuming_move(move, player, captured_set):
                return False

        new_hash = self.board_hash ^ z_own[move]
        if captured:
            z_opp = self._zobrist_w if player == BLACK else self._zobrist_b
            for cap in captured:
                new_hash ^= z_opp[cap]

        if new_hash in self.history:
            return False

        grid[move] = player
        for cap in captured:
            grid[cap] = EMPTY
        self.captures[player] += len(captured)
        self.board_hash = new_hash
        self.history.add(new_hash)
        self.last_move = move
        self.consecutive_passes = 0
        self.move_count += 1
        self.to_play = opp

        if len(captured) == 1:
            own_group_has_neighbor = any(grid[nb] == player for nb in neighbors[move])
            if not own_group_has_neighbor:
                libs = sum(1 for nb in neighbors[move] if grid[nb] == EMPTY)
                self.ko_point = captured[0] if libs == 1 else None
            else:
                self.ko_point = None
        else:
            self.ko_point = None

        if self.move_count >= self.max_moves:
            self.game_over = True
        return True

    def play(self, move: int) -> list[int]:
        """Play ``move`` for ``self.to_play`` and return list of captured positions.

        Raises ValueError if the game is already over or the move is illegal.
        """
        if self.game_over:
            raise ValueError("Cannot play a move after the game has ended.")

        player = self.to_play
        if move == PASS:
            self.last_move = PASS
            self.ko_point = None
            self.consecutive_passes += 1
            self.move_count += 1
            self.to_play = opponent(player)
            if self.consecutive_passes >= 2 or self.move_count >= self.max_moves:
                self.game_over = True
            return []

        if not (0 <= move < self.num_intersections):
            raise ValueError(f"Move {move} is out of board bounds.")
        if self.grid[move] != EMPTY:
            raise ValueError(f"Intersection {pos_to_gtp(move, self.size)} is occupied.")

        grid = self.grid
        neighbors = self._neighbors
        opp = opponent(player)

        captured: list[int] = []
        captured_set: set[int] = set()
        for nb in neighbors[move]:
            if grid[nb] == opp and nb not in captured_set:
                dead = self._group_without_liberty(nb, ignore_pos=move)
                if dead is not None:
                    captured.extend(dead)
                    captured_set.update(dead)

        if not captured and not self._has_liberty_assuming_move(move, player, captured_set):
            raise ValueError(
                f"Illegal suicide move at {pos_to_gtp(move, self.size)}."
            )

        z_own = self._zobrist_b if player == BLACK else self._zobrist_w
        z_opp = self._zobrist_w if player == BLACK else self._zobrist_b
        new_hash = self.board_hash ^ z_own[move]
        for cap in captured:
            new_hash ^= z_opp[cap]

        if new_hash in self.history:
            raise ValueError(
                f"Illegal ko/superko repetition at {pos_to_gtp(move, self.size)}."
            )

        # Commit move.
        grid[move] = player
        for cap in captured:
            grid[cap] = EMPTY
        self.captures[player] += len(captured)
        self.board_hash = new_hash
        self.history.add(new_hash)
        self.last_move = move
        self.consecutive_passes = 0
        self.move_count += 1
        self.to_play = opp

        # Track simple ko point for display/diagnostics if 1 stone captured by 1 stone.
        if len(captured) == 1:
            own_group_has_neighbor = any(grid[nb] == player for nb in neighbors[move])
            if not own_group_has_neighbor:
                # Check if the single placed stone itself has only 1 liberty (the captured point).
                libs = sum(1 for nb in neighbors[move] if grid[nb] == EMPTY)
                self.ko_point = captured[0] if libs == 1 else None
            else:
                self.ko_point = None
        else:
            self.ko_point = None

        if self.move_count >= self.max_moves:
            self.game_over = True

        return captured

    def to_numpy(self) -> np.ndarray:
        """Return a 2D (size, size) int8 NumPy array representation of the board."""
        return np.array(self.grid, dtype=np.int8).reshape((self.size, self.size))

    def ascii_str(self) -> str:
        """Return a human-readable ASCII diagram of the board."""
        cols = " ".join(_GTP_COLS[: self.size])
        lines = [f"   {cols}"]
        symbols = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        for r in range(self.size):
            row_label = f"{self.size - r:2d}"
            row_cells = " ".join(
                symbols[self.grid[r * self.size + c]] for c in range(self.size)
            )
            lines.append(f"{row_label} {row_cells} {row_label}")
        lines.append(f"   {cols}")
        return "\n".join(lines)
