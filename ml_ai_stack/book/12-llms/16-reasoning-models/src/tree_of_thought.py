"""Tree-of-thought search on a toy arithmetic puzzle (chapter 12.16, Step 8).

The puzzle is the "24 game": combine four numbers with + - * / (each number used once, any order) to reach a
target. A state is the tuple of numbers left. A *thought* is one step that replaces two numbers by the result of one
operation. A scripted proposer suggests k next steps and a scripted, noisy evaluator says whether a partial state
can still reach the target. Both count their calls, because calls are what test-time compute costs.
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache
from fractions import Fraction

State = tuple[Fraction, ...]
Move = tuple[int, int, str, Fraction]            # (index i, index j, operator, result)
TARGET = Fraction(24)


def legal_moves(state: State) -> list[Move]:
    """Every distinct next step: pick two numbers (i < j) and an operator; - and / in both orders; no division by 0."""
    out, seen = [], set()
    for i, j in itertools.combinations(range(len(state)), 2):
        a, b = state[i], state[j]
        options = [("+", a + b), ("*", a * b), ("-", a - b), ("r-", b - a)]
        if b != 0:
            options.append(("/", a / b))
        if a != 0:
            options.append(("r/", b / a))
        for op, val in options:
            key = (min(a, b), max(a, b), op if op in "+*" else (op, a, b), val)
            if key not in seen:
                seen.add(key)
                out.append((i, j, op, val))
    return out


def apply_move(state: State, move: Move) -> State:
    i, j, _, val = move
    rest = [x for k, x in enumerate(state) if k not in (i, j)]
    return tuple(rest + [val])


@lru_cache(maxsize=None)
def solvable(state: State, target: Fraction = TARGET) -> bool:
    """Exhaustive check: can the numbers still be combined into the target?"""
    if len(state) == 1:
        return state[0] == target
    return any(solvable(apply_move(state, m), target) for m in legal_moves(state))


def make_instances(n: int, seed: int = 0, size: int = 4) -> list[State]:
    """n solvable number tuples (integers 1 to 9)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = tuple(Fraction(rng.randint(1, 9)) for _ in range(size))
        if solvable(s):
            out.append(s)
    return out


class Proposer:
    """Suggests k distinct next steps. Each suggestion comes, with probability `skill`, from the moves that keep the
    puzzle solvable (when there are any) and otherwise from all legal moves: a noisy stand-in for a language model that
    often, but not always, has a good idea."""

    def __init__(self, k: int, rng: random.Random, skill: float = 0.5):
        self.k, self.rng, self.skill, self.calls = k, rng, skill, 0

    def propose(self, state: State) -> list[Move]:
        self.calls += 1
        moves = legal_moves(state)
        good = [m for m in moves if solvable(apply_move(state, m))]
        out: list[Move] = []
        for _ in range(100 * self.k):
            if len(out) >= min(self.k, len(moves)):
                break
            pool = good if good and self.rng.random() < self.skill else moves
            m = self.rng.choice(pool)
            if m not in out:
                out.append(m)
        return out


class Evaluator:
    """Says 1.0 ("sure") or 0.0 ("impossible") about a partial state. With probability `error` the verdict is flipped."""

    def __init__(self, error: float, rng: random.Random):
        self.error, self.rng, self.calls = error, rng, 0

    def score(self, state: State) -> float:
        self.calls += 1
        verdict = solvable(state)
        if self.rng.random() < self.error:
            verdict = not verdict
        return 1.0 if verdict else 0.0


def single_chain(state: State, proposer: Proposer) -> bool:
    """One chain of thought: take the first suggestion at every step. True if it ends at the target."""
    while len(state) > 1:
        state = apply_move(state, proposer.propose(state)[0])
    return state[0] == TARGET


def best_of_chains(state: State, proposer: Proposer, n: int) -> bool:
    """n independent chains and a free final check (the program compares the last number with the target)."""
    return any(single_chain(state, proposer) for _ in range(n))


def tree_of_thought(state: State, proposer: Proposer, evaluator: Evaluator, beam: int, rng: random.Random) -> bool:
    """Breadth-first search with a beam. At each level every state in the frontier is expanded by the proposer, all
    children are scored by the evaluator (except the last level, where the program checks the target for free), and
    the `beam` best-scored children (ties broken at random) form the next frontier. True if a leaf equals the target."""
    frontier = [state]
    while len(frontier[0]) > 2:
        children = []
        for s in frontier:
            for m in proposer.propose(s):
                c = apply_move(s, m)
                children.append((evaluator.score(c), rng.random(), c))
        children.sort(key=lambda t: (-t[0], t[1]))
        frontier = [c for _, _, c in children[:beam]]
    for s in frontier:                                          # last level: propose, check the result exactly
        if any(apply_move(s, m)[0] == TARGET for m in proposer.propose(s)):
            return True
    return False


def expected_calls(k: int, beam: int, depth: int) -> tuple[int, int]:
    """(proposer calls, evaluator calls) of `tree_of_thought` when every state has at least k legal moves and the
    frontier is always full. `depth` is the number of steps (3 for four numbers)."""
    proposals = 1 + beam * (depth - 1)
    evaluations = k * (1 + beam * (depth - 2))
    return proposals, evaluations
