"""Monte Carlo tree search with the UCT selection rule, plus UCB1 for bandits.

Games use the interface of chapter 4.3: initial, to_move(s), actions(s),
result(s, a), is_terminal(s), and winner(s) returning the winning player or None.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache

# ---------------------------------------------------------------------------
# Tic-tac-toe (self-contained copy) and an exact solver to compare against
# ---------------------------------------------------------------------------

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class TicTacToe:
    """State: 9-character string, '.' empty, X moves first."""

    initial = "." * 9
    players = ("X", "O")

    def to_move(self, s):
        return "X" if s.count("X") == s.count("O") else "O"

    def winner(self, s):
        for i, j, k in LINES:
            if s[i] != "." and s[i] == s[j] == s[k]:
                return s[i]
        return None

    def is_terminal(self, s):
        return self.winner(s) is not None or "." not in s

    def actions(self, s):
        return [] if self.is_terminal(s) else [i for i, c in enumerate(s) if c == "."]

    def result(self, s, a):
        if s[a] != ".":
            raise ValueError("square taken")
        return s[:a] + self.to_move(s) + s[a + 1:]


_TTT = TicTacToe()


@lru_cache(maxsize=None)
def ttt_value(s: str) -> int:
    """Exact minimax value of a tic-tac-toe state for X: +1, 0 or -1."""
    if _TTT.is_terminal(s):
        w = _TTT.winner(s)
        return 1 if w == "X" else -1 if w == "O" else 0
    vals = [ttt_value(_TTT.result(s, a)) for a in _TTT.actions(s)]
    return max(vals) if _TTT.to_move(s) == "X" else min(vals)


def optimal_moves(s: str) -> list[int]:
    """All moves that keep the minimax value for the player to move."""
    v = ttt_value(s)
    return [a for a in _TTT.actions(s) if ttt_value(_TTT.result(s, a)) == v]


# ---------------------------------------------------------------------------
# Bandits: UCB1
# ---------------------------------------------------------------------------

def ucb1_score(mean: float, n_arm: int, n_total: int, c: float = math.sqrt(2)) -> float:
    """mean + c * sqrt(ln(n_total) / n_arm); infinite for an arm never tried."""
    if n_arm == 0:
        return math.inf
    return mean + c * math.sqrt(math.log(n_total) / n_arm)


def run_ucb1(probs: list[float], steps: int, rng: random.Random, c: float = math.sqrt(2)):
    """Play a Bernoulli bandit with UCB1. Return (pulls per arm, total reward)."""
    k = len(probs)
    pulls, wins = [0] * k, [0.0] * k
    total = 0.0
    for t in range(1, steps + 1):
        scores = [ucb1_score(wins[i] / pulls[i] if pulls[i] else 0.0, pulls[i], t, c) for i in range(k)]
        arm = max(range(k), key=lambda i: scores[i])
        r = 1.0 if rng.random() < probs[arm] else 0.0
        pulls[arm] += 1
        wins[arm] += r
        total += r
    return pulls, total


# ---------------------------------------------------------------------------
# MCTS
# ---------------------------------------------------------------------------

@dataclass
class MCTSNode:
    state: object
    parent: "MCTSNode | None"
    move: object            # the move that led here from the parent
    just_moved: str | None  # the player who made that move
    untried: list
    children: list = field(default_factory=list)
    visits: int = 0
    reward: float = 0.0     # total reward for `just_moved`: win 1, draw 0.5, loss 0

    def uct_child(self, c: float) -> "MCTSNode":
        """Child maximising Q + c * sqrt(ln N / n), Q = average reward for the mover."""
        log_n = math.log(self.visits)
        return max(self.children,
                   key=lambda ch: ch.reward / ch.visits + c * math.sqrt(log_n / ch.visits))


def other(game, player):
    a, b = game.players
    return b if player == a else a


def random_rollout(game, s, rng: random.Random):
    """Play uniformly random moves to the end. Return the winner or None."""
    while not game.is_terminal(s):
        s = game.result(s, rng.choice(game.actions(s)))
    return game.winner(s)


def reward_for(player, winner) -> float:
    if winner is None:
        return 0.5
    return 1.0 if winner == player else 0.0


def mcts(game, root_state, iterations: int, rng: random.Random, c: float = math.sqrt(2),
         rollout=random_rollout) -> MCTSNode:
    """Run MCTS from root_state. Returns the root node with its statistics.

    Each iteration: select with UCT down to a node with untried moves, expand
    one child, simulate to the end with `rollout`, and back the result up.
    """
    root = MCTSNode(root_state, None, None, other(game, game.to_move(root_state))
                    if not game.is_terminal(root_state) else None, list(game.actions(root_state)))
    for _ in range(iterations):
        node, s = root, root_state
        # 1. Selection
        while not node.untried and node.children:
            node = node.uct_child(c)
            s = node.state
        # 2. Expansion
        if node.untried:
            a = node.untried.pop(rng.randrange(len(node.untried)))
            mover = game.to_move(s)
            s = game.result(s, a)
            child = MCTSNode(s, node, a, mover, list(game.actions(s)))
            node.children.append(child)
            node = child
        # 3. Simulation
        winner = rollout(game, s, rng)
        # 4. Backpropagation
        while node is not None:
            node.visits += 1
            node.reward += reward_for(node.just_moved, winner)
            node = node.parent
    return root


def mcts_move(game, s, iterations: int, rng: random.Random, c: float = math.sqrt(2)):
    """The most-visited move at the root (more robust than the best average)."""
    root = mcts(game, s, iterations, rng, c)
    return max(root.children, key=lambda ch: ch.visits).move


def root_table(root: MCTSNode) -> list[tuple]:
    """(move, visits, average reward for the player to move at the root), most visited first."""
    rows = [(ch.move, ch.visits, ch.reward / ch.visits) for ch in root.children]
    return sorted(rows, key=lambda r: -r[1])


def make_mcts_player(iterations: int, c: float = math.sqrt(2)):
    def player(game, s, rng):
        return mcts_move(game, s, iterations, rng, c)
    return player


def random_player(game, s, rng):
    return rng.choice(game.actions(s))


def perfect_player(game, s, rng):
    """A minimax-optimal tic-tac-toe move (random among the optimal ones)."""
    return rng.choice(optimal_moves(s))


def play(game, x_player, o_player, rng):
    """Return the winner ('X', 'O') or None for a draw."""
    s = game.initial
    while not game.is_terminal(s):
        p = x_player if game.to_move(s) == "X" else o_player
        s = game.result(s, p(game, s, rng))
    return game.winner(s)
