"""Reference solutions for the chapter 4.2 exercises.

Exercise 1 (which heuristics are admissible for the mud maze?). Every step
moves one cell and costs at least 1, so reaching the goal needs at least
|dr| + |dc| steps and costs at least that much.
(a) Manhattan |dr| + |dc|: admissible (the argument above).
(b) 5 * Manhattan: not admissible. Next to the goal on floor it says 5, the
    true cost is 1.
(c) Euclidean sqrt(dr^2 + dc^2): admissible, it is <= Manhattan.
(d) max(|dr|, |dc|): admissible, it is <= Manhattan.
(e) h = 0: admissible; A* then is uniform-cost search.
Manhattan dominates (c), (d) and (e), so it is the best of the admissible ones.

Exercise 2. effective_branching_factor(100, 6) is about 1.91 (see the tests).
"""
from __future__ import annotations

from collections import deque

from heuristic_search import GOAL_8, EightPuzzle, Node, astar_search, manhattan, weighted_astar_search


def reachable_states(problem) -> list:
    """Every state reachable from problem.initial (breadth-first)."""
    seen = {problem.initial}
    q = deque([problem.initial])
    while q:
        s = q.popleft()
        for a in problem.actions(s):
            t = problem.result(s, a)
            if t not in seen:
                seen.add(t)
                q.append(t)
    return list(seen)


def is_consistent_on(problem, h, states) -> bool:
    """Check h(s) <= c(s, a, s') + h(s') for every action from every given state,
    and h(goal) == 0 for goal states."""
    for s in states:
        if problem.is_goal(s) and h(s) != 0:
            return False
        for a in problem.actions(s):
            t = problem.result(s, a)
            if h(s) > problem.action_cost(s, a, t) + h(t):
                return False
    return True


def patchy_manhattan(state) -> int:
    """Admissible but NOT consistent: Manhattan distance, except 0 whenever the
    blank is in the centre. Never overestimates (it is <= Manhattan), but next to
    a centre-blank state it can drop by more than the cost of one move."""
    return 0 if state[4] == 0 else manhattan(state)


def weighted_astar_table(start, weights=(1.0, 1.5, 2.0, 5.0)):
    """[(w, cost, expanded)] for weighted A* with the Manhattan heuristic."""
    p = EightPuzzle(start)
    out = []
    for w in weights:
        r = weighted_astar_search(p, manhattan, w)
        out.append((w, r.cost, r.expanded))
    return out


def ida_star(problem, h):
    """Iterative-deepening A*: depth-first search bounded by f = g + h; the
    bound grows to the smallest f that exceeded it. Memory is the current path only.

    Returns (list of actions, cost, total expansions) or (None, inf, expansions).
    """
    expanded = 0

    def dfs(node, path_states, bound):
        nonlocal expanded
        f = node.g + h(node.state)
        if f > bound:
            return None, f
        if problem.is_goal(node.state):
            return node, f
        expanded += 1
        smallest = float("inf")
        for a in problem.actions(node.state):
            s2 = problem.result(node.state, a)
            if s2 in path_states:
                continue
            child = Node(s2, node, a, node.g + problem.action_cost(node.state, a, s2))
            path_states.add(s2)
            found, t = dfs(child, path_states, bound)
            path_states.discard(s2)
            if found is not None:
                return found, t
            smallest = min(smallest, t)
        return None, smallest

    root = Node(problem.initial)
    bound = h(root.state)
    while True:
        found, t = dfs(root, {root.state}, bound)
        if found is not None:
            return found.path_actions(), found.g, expanded
        if t == float("inf"):
            return None, float("inf"), expanded
        bound = t


def astar_cost(start) -> float:
    return astar_search(EightPuzzle(start), manhattan).cost


__all__ = ["reachable_states", "is_consistent_on", "patchy_manhattan", "weighted_astar_table",
           "ida_star", "astar_cost", "GOAL_8"]

# Written answers for exercises 3 to 5.
EXERCISE_NOTES = """
Exercise 3. A* in this chapter re-opens a state whenever it finds a cheaper path
to it, so the optimality proof only needs admissibility: some node on an optimal
path, with its optimal g, is always on the frontier and has f <= C*. Consistency
is what lets an implementation skip re-opening.

Exercise 4. On the 18-move puzzle A* with h2 already expands only 158 nodes, so
a weight saves little (124 at w = 1.5) and w = 5 even costs more (254 nodes) and
returns a 26-move plan. On the 31-move puzzle w = 1.5 cuts 6,744 expansions to
581 at no loss (still 31), and w = 5 needs only 269 but returns 45 moves, within
the bound 5 * 31. Weighting pays when the heuristic is weak relative to the
problem's depth, so that plain A* explores many nodes with equal-looking f.

Exercise 5. IDA* stores only the current path, so memory is O(d) for the
recursive version that keeps just the path (O(b*d) if each level also stores its
list of children). The price is re-expanding
nodes in every round and having no memory of states reached by other paths.
"""
