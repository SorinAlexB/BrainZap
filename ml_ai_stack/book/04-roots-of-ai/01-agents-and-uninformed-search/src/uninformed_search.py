"""Search problems and the four classic uninformed search algorithms.

A *problem* supplies an initial state, the actions available in a state, the
state an action leads to, a goal test, and the cost of each step. The
algorithms below know nothing else about the problem: that is what
"uninformed" means.
"""
from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Hashable, Iterable

State = Hashable


class Problem:
    """Interface for a search problem. Subclasses override the methods."""

    initial: State

    def actions(self, state: State) -> Iterable[str]:
        raise NotImplementedError

    def result(self, state: State, action: str) -> State:
        raise NotImplementedError

    def is_goal(self, state: State) -> bool:
        raise NotImplementedError

    def action_cost(self, state: State, action: str, next_state: State) -> float:
        return 1


# ---------------------------------------------------------------------------
# Two example problems
# ---------------------------------------------------------------------------

MOVES = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
TERRAIN_COST = {".": 1, "S": 1, "G": 1, "~": 5}  # '~' is mud: 5 times slower


class GridMaze(Problem):
    """A maze drawn as strings: '#' wall, '.' floor, '~' mud, 'S' start, 'G' goal.

    A state is a (row, col) pair. Entering a cell costs TERRAIN_COST[cell].
    """

    def __init__(self, rows: list[str]):
        self.rows = rows
        self.height, self.width = len(rows), len(rows[0])
        if any(len(r) != self.width for r in rows):
            raise ValueError("all rows must have the same length")
        cells = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row)}
        starts = [p for p, ch in cells.items() if ch == "S"]
        goals = [p for p, ch in cells.items() if ch == "G"]
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("need exactly one S and one G")
        self.initial, self.goal = starts[0], goals[0]

    def cell(self, pos: tuple[int, int]) -> str:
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


class EightPuzzle(Problem):
    """The 8-puzzle. A state is a 9-tuple read row by row; 0 is the blank.

    An action names the direction the *blank* moves.
    """

    def __init__(self, initial: tuple[int, ...], goal: tuple[int, ...] = GOAL_8):
        if sorted(initial) != list(range(9)) or sorted(goal) != list(range(9)):
            raise ValueError("a state must be a permutation of 0..8")
        self.initial, self.goal = tuple(initial), tuple(goal)

    def actions(self, state):
        i = state.index(0)
        row, col = divmod(i, 3)
        acts = []
        if row > 0:
            acts.append("Up")
        if row < 2:
            acts.append("Down")
        if col > 0:
            acts.append("Left")
        if col < 2:
            acts.append("Right")
        return acts

    def result(self, state, action):
        i = state.index(0)
        j = i + BLANK_MOVES[action]
        s = list(state)
        s[i], s[j] = s[j], s[i]
        return tuple(s)

    def is_goal(self, state):
        return state == self.goal


def inversions(state: tuple[int, ...]) -> int:
    """Number of pairs of tiles (ignoring the blank) that are out of order."""
    tiles = [t for t in state if t != 0]
    return sum(1 for i in range(len(tiles)) for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])


def is_solvable(state: tuple[int, ...], goal: tuple[int, ...] = GOAL_8) -> bool:
    """On a 3x3 board a move never changes inversion parity, so parity must match."""
    return inversions(state) % 2 == inversions(goal) % 2


# ---------------------------------------------------------------------------
# Search machinery
# ---------------------------------------------------------------------------

@dataclass
class Node:
    state: State
    parent: "Node | None" = None
    action: str | None = None
    path_cost: float = 0
    depth: int = 0

    def path_states(self) -> list[State]:
        node, out = self, []
        while node is not None:
            out.append(node.state)
            node = node.parent
        return out[::-1]

    def path_actions(self) -> list[str]:
        node, out = self, []
        while node.parent is not None:
            out.append(node.action)
            node = node.parent
        return out[::-1]


def expand(problem: Problem, node: Node):
    """Yield the child nodes of `node`."""
    s = node.state
    for a in problem.actions(s):
        s2 = problem.result(s, a)
        cost = node.path_cost + problem.action_cost(s, a, s2)
        yield Node(s2, node, a, cost, node.depth + 1)


@dataclass
class SearchResult:
    """What a search returns. `node` is None when no solution was found."""
    node: Node | None
    expanded: int = 0          # nodes taken off the frontier and expanded
    max_frontier: int = 0      # largest frontier size seen (a memory measure)
    cutoff: bool = False       # depth-limited search hit its limit somewhere
    extra: dict = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return self.node is not None

    @property
    def cost(self) -> float:
        return self.node.path_cost if self.node else float("inf")

    @property
    def actions(self) -> list[str]:
        return self.node.path_actions() if self.node else []


def breadth_first_search(problem: Problem) -> SearchResult:
    """FIFO frontier, goal test when a node is generated. Fewest actions."""
    root = Node(problem.initial)
    if problem.is_goal(root.state):
        return SearchResult(root)
    frontier = deque([root])
    reached = {root.state}
    expanded, max_frontier = 0, 1
    while frontier:
        node = frontier.popleft()
        expanded += 1
        for child in expand(problem, node):
            if problem.is_goal(child.state):
                return SearchResult(child, expanded, max_frontier)
            if child.state not in reached:
                reached.add(child.state)
                frontier.append(child)
        max_frontier = max(max_frontier, len(frontier))
    return SearchResult(None, expanded, max_frontier)


def uniform_cost_search(problem: Problem) -> SearchResult:
    """Priority queue on path cost g(n), goal test when a node is popped. Cheapest path."""
    root = Node(problem.initial)
    counter = itertools.count()  # tie-breaker so heapq never compares Nodes
    frontier = [(0, next(counter), root)]
    best_cost = {root.state: 0}
    expanded, max_frontier = 0, 1
    while frontier:
        g, _, node = heapq.heappop(frontier)
        if g > best_cost[node.state]:
            continue  # a stale entry: a cheaper path to this state was found later
        if problem.is_goal(node.state):
            return SearchResult(node, expanded, max_frontier)
        expanded += 1
        for child in expand(problem, node):
            if child.path_cost < best_cost.get(child.state, float("inf")):
                best_cost[child.state] = child.path_cost
                heapq.heappush(frontier, (child.path_cost, next(counter), child))
        max_frontier = max(max_frontier, len(frontier))
    return SearchResult(None, expanded, max_frontier)


def _on_path(node: Node, state: State) -> bool:
    """True if `state` already appears among node's ancestors (or node itself)."""
    while node is not None:
        if node.state == state:
            return True
        node = node.parent
    return False


def depth_limited_search(problem: Problem, limit: float = float("inf")) -> SearchResult:
    """Depth-first tree search with a depth limit. Remembers only the current paths.

    Children that would revisit a state on their own path are skipped (a cycle
    check), but different paths to the same state are explored separately.
    """
    frontier = [Node(problem.initial)]  # LIFO stack
    expanded, max_frontier, cutoff = 0, 1, False
    while frontier:
        node = frontier.pop()
        if problem.is_goal(node.state):
            return SearchResult(node, expanded, max_frontier, cutoff)
        if node.depth >= limit:
            cutoff = True
            continue
        expanded += 1
        children = [c for c in expand(problem, node) if not _on_path(node, c.state)]
        frontier.extend(reversed(children))  # so the first action is tried first
        max_frontier = max(max_frontier, len(frontier))
    return SearchResult(None, expanded, max_frontier, cutoff)


def depth_first_search(problem: Problem) -> SearchResult:
    """Depth-first search with no depth limit (complete on finite state spaces)."""
    return depth_limited_search(problem, float("inf"))


def iterative_deepening_search(problem: Problem, max_depth: int = 100) -> SearchResult:
    """Depth-limited search with limit 0, 1, 2, ... until a solution is found.

    `expanded` counts expansions summed over all iterations.
    """
    total, peak = 0, 0
    for limit in range(max_depth + 1):
        r = depth_limited_search(problem, limit)
        total += r.expanded
        peak = max(peak, r.max_frontier)
        if r.found or not r.cutoff:
            return SearchResult(r.node, total, peak, r.cutoff, {"depth_limit": limit})
    return SearchResult(None, total, peak, True, {"depth_limit": max_depth})


def is_valid_solution(problem: Problem, actions: list[str]) -> bool:
    """Replay `actions` from the initial state and check each is legal and the goal is reached."""
    s = problem.initial
    for a in actions:
        if a not in problem.actions(s):
            return False
        s = problem.result(s, a)
    return problem.is_goal(s)


def draw_path(maze: GridMaze, states: list[tuple[int, int]]) -> str:
    """Return the maze with the path marked: '*' on floor, '+' on mud."""
    grid = [list(r) for r in maze.rows]
    for r, c in states[1:-1]:
        grid[r][c] = "+" if grid[r][c] == "~" else "*"
    return "\n".join("".join(r) for r in grid)


# ---------------------------------------------------------------------------
# Agents: the smallest example of the perceive-act loop
# ---------------------------------------------------------------------------

def reflex_vacuum_agent(percept: tuple[str, str]) -> str:
    """A simple reflex agent for the two-square vacuum world.

    The percept is (location, status) with location 'A' or 'B' and status
    'Dirty' or 'Clean'. The rule looks only at the current percept.
    """
    location, status = percept
    if status == "Dirty":
        return "Suck"
    return "Right" if location == "A" else "Left"


def run_vacuum_world(agent, dirt: dict[str, bool], location: str = "A", steps: int = 4):
    """Run `agent` in the two-square world. Return (trace, score).

    Score: +1 for every clean square after each step (a performance measure
    that rewards a clean floor, not activity).
    """
    dirt = dict(dirt)
    trace, score = [], 0
    for _ in range(steps):
        percept = (location, "Dirty" if dirt[location] else "Clean")
        action = agent(percept)
        if action == "Suck":
            dirt[location] = False
        elif action == "Right":
            location = "B"
        elif action == "Left":
            location = "A"
        score += sum(not d for d in dirt.values())
        trace.append((percept, action))
    return trace, score
