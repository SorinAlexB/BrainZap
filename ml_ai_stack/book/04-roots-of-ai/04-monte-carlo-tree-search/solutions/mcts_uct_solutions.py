"""Reference solutions for the chapter 4.4 exercises.

Exercise 1 (by hand). After 20 pulls in total, arm A has mean 0.6 from 10
pulls, arm B mean 0.4 from 8 pulls, arm C mean 0.9 from 2 pulls. With
c = sqrt(2) and ln 20 = 2.996:
  A: 0.6 + sqrt(2 * 2.996 / 10) = 0.6 + 0.774 = 1.374
  B: 0.4 + sqrt(2 * 2.996 / 8)  = 0.4 + 0.865 = 1.265
  C: 0.9 + sqrt(2 * 2.996 / 2)  = 0.9 + 1.731 = 2.631
UCB1 pulls C: its mean is highest and it has been tried least. Even with mean
0.3 it would score 2.031 and still be chosen: few pulls means a large bonus.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from mcts_uct import TicTacToe, mcts, mcts_move, optimal_moves, run_ucb1, ttt_value, ucb1_score


def hand_scores():
    n = 20
    return {name: ucb1_score(mean, k, n) for name, mean, k in
            [("A", 0.6, 10), ("B", 0.4, 8), ("C", 0.9, 2)]}


def best_arm_share(probs, steps, seed):
    pulls, _ = run_ucb1(probs, steps, random.Random(seed))
    best = max(range(len(probs)), key=lambda i: probs[i])
    return pulls[best] / steps


class Nim:
    """Normal-play Nim for MCTS: whoever takes the last object wins.
    State: (sorted tuple of heap sizes, player to move)."""

    players = ("A", "B")

    def __init__(self, heaps):
        self.initial = (tuple(sorted(h for h in heaps if h)), "A")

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
        return (tuple(sorted(x for x in new if x)), "B" if p == "A" else "A")

    def is_terminal(self, s):
        return not s[0]

    def winner(self, s):
        if not s[0]:
            return "B" if s[1] == "A" else "A"  # the player who just moved took the last object
        return None


def nim_winning_moves(heaps):
    """Moves that leave a position with XOR 0 (Bouton's winning strategy)."""
    g = Nim(heaps)
    out = []
    for a in g.actions(g.initial):
        x = 0
        for h in g.result(g.initial, a)[0]:
            x ^= h
        if x == 0:
            out.append(a)
    return out


def exploration_sweep(cs=(0.0, 0.5, math.sqrt(2), 4.0), iterations=200, seeds=40):
    """Share of seeds for which MCTS picks an optimal move in the trap position."""
    g, s = TicTacToe(), "X...O...X"
    good = set(optimal_moves(s))
    return {c: sum(mcts_move(g, s, iterations, random.Random(k), c) in good for k in range(seeds)) / seeds
            for c in cs}


# ---------------------------------------------------------------------------
# AlphaZero-style search: PUCT selection, a prior, and a value function
# ---------------------------------------------------------------------------

@dataclass
class PNode:
    state: str
    prior: float
    children: dict = field(default_factory=dict)  # move -> PNode
    visits: int = 0
    value_sum: float = 0.0   # from the point of view of the player who moved INTO this node

    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0


def puct_search(game, root_state, iterations, prior_fn, value_fn, c_puct=1.5):
    """MCTS without rollouts. A leaf is scored by value_fn(state) in [-1, 1] for the
    player to move there; selection maximises Q + c_puct * P * sqrt(N) / (1 + n)."""
    root = PNode(root_state, 1.0)
    for _ in range(iterations):
        node, path = root, [root]
        while node.children:
            n_parent = node.visits
            node = max(node.children.values(),
                       key=lambda ch: ch.q() + c_puct * ch.prior * math.sqrt(n_parent) / (1 + ch.visits))
            path.append(node)
        s = node.state
        if game.is_terminal(s):
            w = game.winner(s)
            v = 0.0 if w is None else (1.0 if w == game.to_move(s) else -1.0)
        else:
            priors = prior_fn(s)
            for a in game.actions(s):
                node.children[a] = PNode(game.result(s, a), priors[a])
            v = value_fn(s)
        # v is for the player to move at the leaf; the player who moved into it gets -v
        for n in reversed(path):
            v = -v
            n.visits += 1
            n.value_sum += v
    return root


def uniform_prior(s):
    acts = [i for i, c in enumerate(s) if c == "."]
    return {a: 1 / len(acts) for a in acts}


def perfect_value(s):
    """An oracle 'value network': exact minimax value for the player to move."""
    v = ttt_value(s)
    return v if TicTacToe().to_move(s) == "X" else -v


def noisy_value(rng, sigma):
    def f(s):
        return max(-1.0, min(1.0, perfect_value(s) + rng.gauss(0, sigma)))
    return f


def puct_move(root):
    return max(root.children.items(), key=lambda kv: kv[1].visits)[0]


EXERCISE_NOTES = """
Exercise 3. With c = 0 the search exploits its first noisy estimates and can lock
onto a losing corner after a few lucky rollouts (70% correct in the sweep). With
c = 4 it spreads iterations almost evenly, so the tree stays shallow and the
estimates stay close to random-play averages (70% again). c = 0.5 was best here
(100%), and the textbook sqrt(2) gave 82.5%. The best c depends on the game and
the budget; it is a hyperparameter.

Exercise 4. Random rollouts in Nim are nearly uninformative: from almost any
position a random game is close to a coin flip, so every root move averages
about 0.5 and only deep, precise play reveals the winner. With heaps (3, 4, 5)
MCTS picks the winning move (take 2 from the heap of 3) in 3 of 20 seeds at
1,000 iterations and in only 2 of 20 at 20,000: more iterations barely help
while the rollouts stay random.
Alpha-beta does not sample; it solves the small tree exactly.

Exercise 5. With the exact value function, 20 iterations already put most visits
on edge squares, because each leaf's score is exact and no rollout noise must be
averaged away. With noise of standard deviation 0.5, 100 iterations still choose
an edge in every one of the tested seeds: averaging over visits cancels much of
the noise. This is why a good value network makes AlphaZero's search so
efficient compared with random rollouts.
"""
