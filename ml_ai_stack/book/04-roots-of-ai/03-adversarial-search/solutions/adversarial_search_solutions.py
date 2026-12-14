"""Reference solutions for the chapter 4.3 exercises.

Exercise 1 (by hand). Tree [[3, 5, 9], [2, 8, 7], [1, 6, 4]], MAX at the root.
The MIN nodes are worth 3, 2 and 1, so the root is worth 3 (play the first
move). Alpha-beta looks at 3, 5, 9 (alpha becomes 3), then at 2: that MIN node
is already worth at most 2 < 3, so 8 and 7 are pruned; then at 1, pruning 6
and 4. Leaves evaluated: 3, 5, 9, 2, 1 (5 of 9).
"""
from __future__ import annotations

import math
from functools import lru_cache

from adversarial_search import (
    Counter, TicTacToe, TreeGame, alphabeta_value, minimax_value,
)

HAND_TREE = [[3, 5, 9], [2, 8, 7], [1, 6, 4]]


def hand_tree_answer():
    """(minimax value, leaves seen by alpha-beta, in order)."""
    g = TreeGame(HAND_TREE)
    v = minimax_value(g, g.initial)
    g2 = TreeGame(HAND_TREE)
    alphabeta_value(g2, g2.initial)
    return v, g2.leaves_seen


def count_games_and_positions():
    """(complete games, distinct reachable boards, terminal boards) for tic-tac-toe."""
    g = TicTacToe()

    def games(s):
        if g.is_terminal(s):
            return 1
        return sum(games(g.result(s, a)) for a in g.actions(s))

    seen = set()
    stack = [g.initial]
    while stack:
        s = stack.pop()
        if s in seen:
            continue
        seen.add(s)
        stack.extend(g.result(s, a) for a in g.actions(s))
    return games(g.initial), len(seen), sum(g.is_terminal(s) for s in seen)


# The 8 symmetries of the square, as index permutations of a 3x3 board.
_ROT = (6, 3, 0, 7, 4, 1, 8, 5, 2)
_FLIP = (2, 1, 0, 5, 4, 3, 8, 7, 6)


def _compose(p, q):
    return tuple(p[q[i]] for i in range(9))


def symmetries():
    out, p = [], tuple(range(9))
    for _ in range(4):
        out.append(p)
        out.append(_compose(p, _FLIP))
        p = _compose(p, _ROT)
    return list(set(out))


def canonical(s: str) -> str:
    """Smallest string among the 8 rotations and reflections of the board."""
    return min("".join(s[p[i]] for i in range(9)) for p in symmetries())


def positions_up_to_symmetry() -> int:
    g = TicTacToe()
    seen = set()
    stack = [g.initial]
    while stack:
        s = stack.pop()
        c = canonical(s)
        if c in seen:
            continue
        seen.add(c)
        stack.extend(g.result(s, a) for a in g.actions(s))
    return len(seen)


def memo_minimax_calls():
    """Minimax with a transposition table keyed on the canonical board.
    Returns (value of the empty board, number of distinct positions evaluated)."""
    g = TicTacToe()

    @lru_cache(maxsize=None)
    def value(c: str) -> int:
        if g.is_terminal(c):
            return g.utility(c)
        vals = [value(canonical(g.result(c, a))) for a in g.actions(c)]
        return max(vals) if g.to_move(c) == "X" else min(vals)

    v = value(canonical(g.initial))
    return v, value.cache_info().currsize


def perfectly_ordered(tree, maximizing=True):
    """Return (value, tree with every node's children sorted best-first for the
    player who moves there)."""
    if not isinstance(tree, list):
        return tree, tree
    kids = [perfectly_ordered(t, not maximizing) for t in tree]
    kids.sort(key=lambda vt: vt[0], reverse=maximizing)
    value = kids[0][0]
    return value, [t for _, t in kids]


def knuth_moore_leaves(b: int, d: int) -> int:
    """Leaves alpha-beta evaluates on a perfectly ordered uniform tree."""
    return b ** math.ceil(d / 2) + b ** math.floor(d / 2) - 1


def leaves_evaluated(tree) -> int:
    g = TreeGame(tree)
    alphabeta_value(g, g.initial)
    return len(g.leaves_seen)


class Nim:
    """Normal-play Nim: take any positive number from one heap; whoever takes
    the last object wins. State: (sorted heaps tuple, player to move 0 or 1).
    Utility +1 if player 0 (MAX) wins."""

    max_player = 0

    def __init__(self, heaps):
        self.initial = (tuple(sorted(heaps)), 0)

    def to_move(self, s):
        return s[1]

    def actions(self, s):
        heaps, _ = s
        return [(i, k) for i, h in enumerate(heaps) for k in range(1, h + 1)]

    def result(self, s, a):
        heaps, p = s
        i, k = a
        new = list(heaps)
        new[i] -= k
        return (tuple(sorted(x for x in new if x > 0)), 1 - p)

    def is_terminal(self, s):
        return not s[0]

    def utility(self, s):
        # the player to move faces no objects: the previous player took the last one
        return 1 if s[1] == 1 else -1


def nim_first_player_wins(heaps) -> bool:
    """Bouton (1901): the player to move wins iff the XOR of the heap sizes is nonzero."""
    x = 0
    for h in heaps:
        x ^= h
    return x != 0


def nim_value_by_search(heaps) -> int:
    g = Nim(heaps)
    return alphabeta_value(g, g.initial)


def nodes_with_and_without_pruning(game, s):
    c1, c2 = Counter(), Counter()
    minimax_value(game, s, c1)
    alphabeta_value(game, s, counter=c2)
    return c1.nodes, c2.nodes


EXERCISE_NOTES = """
Exercise 2. 255,168 games, 5,478 boards, 958 of them terminal. Many move orders
reach the same board (X at 0, O at 4, X at 8 reaches the same board as X at 8, O at 4, X at 0),
and a game is a path, so the number of games counts every ordering separately.

Exercise 3. On random (unordered) trees alpha-beta evaluates more leaves, but
still far fewer than b^d: one random tree with b = 4, d = 5 needed 379 of 1,024 on the
unordered tree against 79 = 4^3 + 4^2 - 1 on the perfectly ordered one.

Exercise 4. 765 positions up to symmetry; the transposition-table minimax
evaluates all 765 and the value is still 0. A transposition table never changes
the value, because a position's value does not depend on how it was reached.
"""
