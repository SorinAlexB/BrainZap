"""Two-player, zero-sum game search: minimax, alpha-beta, depth-limited search.

A game supplies: initial state, to_move(s), actions(s), result(s, a),
is_terminal(s), utility(s) (from MAX's point of view). MAX is the first player.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

# ---------------------------------------------------------------------------
# Tic-tac-toe
# ---------------------------------------------------------------------------

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),      # rows
         (0, 3, 6), (1, 4, 7), (2, 5, 8),      # columns
         (0, 4, 8), (2, 4, 6)]                 # diagonals


class TicTacToe:
    """State: a 9-character string read row by row, '.' for empty. X moves first.

    Utility is +1 if X has won, -1 if O has won, 0 for a draw (X is MAX).
    """

    initial = "." * 9
    max_player = "X"

    def to_move(self, s: str) -> str:
        return "X" if s.count("X") == s.count("O") else "O"

    def actions(self, s: str) -> list[int]:
        return [] if self.is_terminal(s) else [i for i, c in enumerate(s) if c == "."]

    def result(self, s: str, a: int) -> str:
        if s[a] != ".":
            raise ValueError(f"square {a} is taken")
        return s[:a] + self.to_move(s) + s[a + 1:]

    def winner(self, s: str) -> str | None:
        for i, j, k in LINES:
            if s[i] != "." and s[i] == s[j] == s[k]:
                return s[i]
        return None

    def is_terminal(self, s: str) -> bool:
        return self.winner(s) is not None or "." not in s

    def utility(self, s: str) -> int:
        w = self.winner(s)
        return 1 if w == "X" else -1 if w == "O" else 0


def show(s: str) -> str:
    return "\n".join(" ".join(s[r * 3:r * 3 + 3]) for r in range(3))


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

@dataclass
class Counter:
    nodes: int = 0  # every state visited, including terminal ones


def minimax_value(game, s, counter: Counter | None = None) -> float:
    """The value of state s for MAX under perfect play by both sides."""
    if counter is not None:
        counter.nodes += 1
    if game.is_terminal(s):
        return game.utility(s)
    values = (minimax_value(game, game.result(s, a), counter) for a in game.actions(s))
    return max(values) if game.to_move(s) == game.max_player else min(values)


def alphabeta_value(game, s, alpha: float = -math.inf, beta: float = math.inf,
                    counter: Counter | None = None, order: Callable | None = None) -> float:
    """Minimax value with alpha-beta pruning.

    alpha: the best value MAX can already guarantee on the path to s.
    beta:  the best value MIN can already guarantee on the path to s.
    When alpha >= beta the remaining children cannot affect the result.
    If the true value v lies strictly inside (alpha, beta) the result is exact;
    otherwise it is a bound on the same side as v.
    """
    if counter is not None:
        counter.nodes += 1
    if game.is_terminal(s):
        return game.utility(s)
    acts = game.actions(s)
    if order is not None:
        acts = order(game, s, acts)
    if game.to_move(s) == game.max_player:
        v = -math.inf
        for a in acts:
            v = max(v, alphabeta_value(game, game.result(s, a), alpha, beta, counter, order))
            if v >= beta:
                return v          # MIN above will never let play reach here
            alpha = max(alpha, v)
        return v
    v = math.inf
    for a in acts:
        v = min(v, alphabeta_value(game, game.result(s, a), alpha, beta, counter, order))
        if v <= alpha:
            return v              # MAX above will never let play reach here
        beta = min(beta, v)
    return v


def best_move(game, s, order: Callable | None = None):
    """A move that is optimal for the player to move (first such move in order)."""
    maximizing = game.to_move(s) == game.max_player
    best_a, best_v = None, -math.inf if maximizing else math.inf
    alpha, beta = -math.inf, math.inf
    acts = game.actions(s) if order is None else order(game, s, game.actions(s))
    for a in acts:
        v = alphabeta_value(game, game.result(s, a), alpha, beta, order=order)
        if maximizing and v > best_v:
            best_a, best_v, alpha = a, v, max(alpha, v)
        elif not maximizing and v < best_v:
            best_a, best_v, beta = a, v, min(beta, v)
    return best_a


def depth_limited_alphabeta(game, s, depth: int, evaluate: Callable, alpha=-math.inf,
                            beta=math.inf, counter: Counter | None = None) -> float:
    """Alpha-beta that stops `depth` plies down and returns evaluate(s) there."""
    if counter is not None:
        counter.nodes += 1
    if game.is_terminal(s):
        return game.utility(s)
    if depth == 0:
        return evaluate(s)
    maximizing = game.to_move(s) == game.max_player
    v = -math.inf if maximizing else math.inf
    for a in game.actions(s):
        child = depth_limited_alphabeta(game, game.result(s, a), depth - 1, evaluate,
                                        alpha, beta, counter)
        if maximizing:
            v = max(v, child)
            if v >= beta:
                return v
            alpha = max(alpha, v)
        else:
            v = min(v, child)
            if v <= alpha:
                return v
            beta = min(beta, v)
    return v


def open_lines_eval(s: str) -> float:
    """A heuristic evaluation for tic-tac-toe, scaled into (-1, 1):
    (lines X could still complete - lines O could still complete) / 9."""
    x_open = sum(1 for line in LINES if all(s[i] != "O" for i in line))
    o_open = sum(1 for line in LINES if all(s[i] != "X" for i in line))
    return (x_open - o_open) / 9


def center_corners_first(game, s, acts):
    """Move ordering for tic-tac-toe: centre, then corners, then edges."""
    rank = {4: 0, 0: 1, 2: 1, 6: 1, 8: 1, 1: 2, 3: 2, 5: 2, 7: 2}
    return sorted(acts, key=lambda a: rank[a])


# ---------------------------------------------------------------------------
# Players and matches
# ---------------------------------------------------------------------------

def perfect_player(game, s, rng=None):
    return best_move(game, s, order=center_corners_first)


def random_player(game, s, rng: random.Random):
    return rng.choice(game.actions(s))


def play(game, x_player, o_player, rng: random.Random) -> int:
    """Play one game; return the utility for X."""
    s = game.initial
    while not game.is_terminal(s):
        player = x_player if game.to_move(s) == "X" else o_player
        s = game.result(s, player(game, s, rng))
    return game.utility(s)


def can_lose_against_anyone(game, s, me: str, memo: dict | None = None) -> bool:
    """True if some sequence of opponent moves beats `me` when `me` always
    plays perfect_player's move. Explores every opponent reply."""
    if memo is None:
        memo = {}
    if s in memo:
        return memo[s]
    if game.is_terminal(s):
        u = game.utility(s)
        out = (u == -1) if me == "X" else (u == 1)
    elif game.to_move(s) == me:
        out = can_lose_against_anyone(game, game.result(s, perfect_player(game, s)), me, memo)
    else:
        out = any(can_lose_against_anyone(game, game.result(s, a), me, memo) for a in game.actions(s))
    memo[s] = out
    return out


# ---------------------------------------------------------------------------
# Explicit game trees (for hand examples and tests)
# ---------------------------------------------------------------------------

class TreeGame:
    """A game given as nested lists: a list is a choice node, a number a leaf.

    Levels alternate MAX, MIN, MAX, ... starting with MAX at the root.
    States are tuples of child indices (the path from the root).
    """

    max_player = "MAX"

    def __init__(self, tree):
        self.tree, self.initial = tree, ()
        self.leaves_seen: list[float] = []

    def _node(self, s):
        node = self.tree
        for i in s:
            node = node[i]
        return node

    def to_move(self, s):
        return "MAX" if len(s) % 2 == 0 else "MIN"

    def actions(self, s):
        node = self._node(s)
        return list(range(len(node))) if isinstance(node, list) else []

    def result(self, s, a):
        return s + (a,)

    def is_terminal(self, s):
        return not isinstance(self._node(s), list)

    def utility(self, s):
        v = self._node(s)
        self.leaves_seen.append(v)
        return v


def random_tree(b: int, d: int, rng: random.Random):
    """A uniform tree with branching b, depth d and distinct random leaf values."""
    if d == 0:
        return rng.random()
    return [random_tree(b, d - 1, rng) for _ in range(b)]
