"""Best-first search, greedy search and A*, with heuristics for mazes and the 8-puzzle.

This module is self-contained: it repeats the small problem classes from
chapter 4.1 so the chapter can be run on its own.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Callable, Hashable

State = Hashable

# ---------------------------------------------------------------------------
# Problems (same interface as chapter 4.1)
# ---------------------------------------------------------------------------

MOVES = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
TERRAIN_COST = {".": 1, "S": 1, "G": 1, "~": 5}


class GridMaze:
    """'#' wall, '.' floor (cost 1), '~' mud (cost 5), 'S' start, 'G' goal. State = (row, col)."""

    def __init__(self, rows: list[str]):
        self.rows = rows
        self.height, self.width = len(rows), len(rows[0])
        cells = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row)}
        starts = [p for p, ch in cells.items() if ch == "S"]
        goals = [p for p, ch in cells.items() if ch == "G"]
        if len(starts) != 1 or len(goals) != 1 or any(len(r) != self.width for r in rows):
            raise ValueError("need equal-length rows, exactly one S and one G")
        self.initial, self.goal = starts[0], goals[0]

    def cell(self, pos):
        r, c = pos
        if 0 <= r < self.height and 0 <= c < self.width:
            return self.rows[r][c]
        return "#"

    def actions(self, state):
        r, c = state
        return [a for a, (dr, dc) in MOVES.items() if self.cell((r + dr, c + dc)) != "#"]

    def result(self, state, action):
        dr, dc = MOVES[action]
        return (state[0] + dr, state[1] + dc)

    def is_goal(self, state):
        return state == self.goal

    def action_cost(self, state, action, next_state):
        return TERRAIN_COST[self.cell(next_state)]


GOAL_8 = (1, 2, 3, 4, 5, 6, 7, 8, 0)
BLANK_MOVES = {"Up": -3, "Down": 3, "Left": -1, "Right": 1}


class EightPuzzle:
    """A state is a 9-tuple read row by row with 0 for the blank; actions move the blank."""

    def __init__(self, initial, goal=GOAL_8):
        if sorted(initial) != list(range(9)) or sorted(goal) != list(range(9)):
            raise ValueError("a state must be a permutation of 0..8")
        self.initial, self.goal = tuple(initial), tuple(goal)

    def actions(self, state):
        row, col = divmod(state.index(0), 3)
        return [a for a, ok in (("Up", row > 0), ("Down", row < 2),
                                ("Left", col > 0), ("Right", col < 2)) if ok]

    def result(self, state, action):
        i = state.index(0)
        j = i + BLANK_MOVES[action]
        s = list(state)
        s[i], s[j] = s[j], s[i]
        return tuple(s)

    def is_goal(self, state):
        return state == self.goal

    def action_cost(self, state, action, next_state):
        return 1


def is_solvable(state, goal=GOAL_8) -> bool:
    """Inversion parity must match the goal's (see chapter 4.1)."""
    def inv(s):
        t = [x for x in s if x]
        return sum(t[i] > t[j] for i in range(8) for j in range(i + 1, 8))
    return inv(state) % 2 == inv(goal) % 2


def scramble(n_moves: int, rng, goal=GOAL_8):
    """Random walk of n_moves from the goal (never undoing the previous move)."""
    p = EightPuzzle(goal)
    s, prev = goal, None
    undo = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}
    for _ in range(n_moves):
        acts = [a for a in p.actions(s) if a != undo.get(prev)]
        prev = rng.choice(acts)
        s = p.result(s, prev)
    return s


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------

def misplaced_tiles(state, goal=GOAL_8) -> int:
    """h1: tiles (not the blank) that are not on their goal square."""
    return sum(1 for s, g in zip(state, goal) if s != 0 and s != g)


def manhattan(state, goal=GOAL_8) -> int:
    """h2: sum over tiles of |row - goal row| + |col - goal col|."""
    where = {t: divmod(i, 3) for i, t in enumerate(goal)}
    total = 0
    for i, t in enumerate(state):
        if t != 0:
            r, c = divmod(i, 3)
            gr, gc = where[t]
            total += abs(r - gr) + abs(c - gc)
    return total


def grid_manhattan(maze: GridMaze) -> Callable[[tuple[int, int]], int]:
    """Manhattan distance to the maze goal; admissible because each step costs >= 1."""
    gr, gc = maze.goal
    return lambda s: abs(s[0] - gr) + abs(s[1] - gc)


# ---------------------------------------------------------------------------
# Best-first search
# ---------------------------------------------------------------------------

@dataclass
class Node:
    state: State
    parent: "Node | None" = None
    action: str | None = None
    g: float = 0

    def path_actions(self) -> list[str]:
        node, out = self, []
        while node.parent is not None:
            out.append(node.action)
            node = node.parent
        return out[::-1]

    def path_states(self) -> list[State]:
        node, out = self, []
        while node is not None:
            out.append(node.state)
            node = node.parent
        return out[::-1]


@dataclass
class SearchResult:
    node: Node | None
    expanded: int
    generated: int

    @property
    def cost(self) -> float:
        return self.node.g if self.node else float("inf")

    @property
    def actions(self) -> list[str]:
        return self.node.path_actions() if self.node else []


def best_first_search(problem, f: Callable[[Node], float]) -> SearchResult:
    """Always expand the frontier node with the lowest f(node).

    A state is put back on the frontier whenever a cheaper path to it is found,
    so the search stays optimal for A* even if the heuristic is admissible but
    not consistent.
    """
    root = Node(problem.initial)
    tie = itertools.count()
    frontier = [(f(root), next(tie), root)]
    best_g = {root.state: 0}
    expanded = generated = 0
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.g > best_g[node.state]:
            continue  # stale entry
        if problem.is_goal(node.state):
            return SearchResult(node, expanded, generated)
        expanded += 1
        for a in problem.actions(node.state):
            s2 = problem.result(node.state, a)
            g2 = node.g + problem.action_cost(node.state, a, s2)
            generated += 1
            if g2 < best_g.get(s2, float("inf")):
                best_g[s2] = g2
                child = Node(s2, node, a, g2)
                heapq.heappush(frontier, (f(child), next(tie), child))
    return SearchResult(None, expanded, generated)


def uniform_cost_search(problem) -> SearchResult:
    """f(n) = g(n)."""
    return best_first_search(problem, lambda n: n.g)


def greedy_best_first_search(problem, h) -> SearchResult:
    """f(n) = h(n): rush toward the goal, ignore the cost so far."""
    return best_first_search(problem, lambda n: h(n.state))


def astar_search(problem, h) -> SearchResult:
    """f(n) = g(n) + h(n): cost so far plus estimated cost to go.

    Ties on f are broken in favour of the smaller h (the node closer to the
    goal). This changes which optimal path is found and how many nodes are
    expanded, never the cost.
    """
    def f(n):
        hn = h(n.state)
        return (n.g + hn, hn)
    return best_first_search(problem, f)


def weighted_astar_search(problem, h, w: float) -> SearchResult:
    """f(n) = g(n) + w*h(n) with w >= 1; cost is at most w times optimal
    when h is admissible. Ties broken toward smaller h, as in astar_search."""
    def f(n):
        hn = h(n.state)
        return (n.g + w * hn, hn)
    return best_first_search(problem, f)


def effective_branching_factor(expanded: int, depth: int, tol: float = 1e-9) -> float:
    """b* such that a uniform tree of depth `depth` has expanded + 1 nodes:
    expanded + 1 = 1 + b* + b*^2 + ... + b*^depth. Solved by bisection."""
    if depth <= 0:
        raise ValueError("depth must be positive")
    target = expanded + 1

    def total(b):
        return sum(b ** k for k in range(depth + 1))

    lo, hi = 0.0, max(1.0, float(expanded))
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def draw_path(maze: GridMaze, states) -> str:
    """Return the maze with the path marked: '*' on floor, '+' on mud."""
    grid = [list(r) for r in maze.rows]
    for r, c in states[1:-1]:
        grid[r][c] = "+" if grid[r][c] == "~" else "*"
    return "\n".join("".join(r) for r in grid)
