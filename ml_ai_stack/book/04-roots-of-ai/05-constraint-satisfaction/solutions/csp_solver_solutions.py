"""Reference solutions for the chapter 4.5 exercises.

Exercise 1 (by hand). Domains X, Y, Z in {1, 2, 3}, constraints X < Y and Y < Z.
  Arc (X, Y): X = 3 has no larger Y, delete it.          X = {1, 2}
  Arc (Y, X): Y = 1 has no smaller X, delete it.          Y = {2, 3}
  Arc (Y, Z): Y = 3 has no larger Z, delete it.           Y = {2}
  Y shrank, so (X, Y) is rechecked: X = 2 needs Y > 2.    X = {1}
  Arc (Z, Y): Z must exceed 2.                            Z = {3}
AC-3 alone leaves X = {1}, Y = {2}, Z = {3}: the unique solution, no search needed.
The order of the queue changes the order of deletions, never the final domains
(arc consistency has a unique largest arc-consistent set of domains).

Exercise 3. Static order without inference needs 113, 261, 10,052 and 199,635
assignments for n = 8, 12, 16, 20; MRV with forward checking needs 75, 153, 44
and 145. The naive count jumps around (n = 19 needs only 2,545) because
chronological backtracking returns the first solution in lexicographic order,
and how much of the tree lies before that solution depends on n in an
irregular way. MRV with forward checking is not better for every n either
(n = 11 and 13 are exceptions), but it stays small. 8-queens has 92 solutions.

Exercise 4. Courses are vertices, "shares a student" is an edge, slots are
colours: exam timetabling is graph colouring. Math, physics and art share
student ann, so they form a triangle and need three slots.

Exercise 5 (why the forward pass never backtracks). After the backward pass,
every arc (parent, child) is consistent: each value left for the parent has a
supporting value in the child's domain. Revising (parent, child) only shrinks
the parent's domain, and the parent is processed after all its children, so
later revisions never delete a child's supporting values. In the forward pass
the parent is assigned first, with a value from its revised domain, so the
child has at least one consistent value; and the child has no other assigned
neighbour, because in a tree its only earlier neighbour is its parent. The
whole procedure is O(n d^2): n - 1 arcs, each revised once at cost d^2.
"""
from __future__ import annotations

import itertools
from collections import deque

from csp_solver import (
    CSP, SearchLimit, backtracking_search, different, forward_checking, map_coloring,
    n_queens, no_inference, order_as_is, revise, select_first,
)


# ---------------------------------------------------------------- exercise 1

def chain_csp() -> CSP:
    """X < Y < Z over {1, 2, 3}."""
    order = {"X": 0, "Y": 1, "Z": 2}

    def less(A, a, B, b):
        return a < b if order[A] < order[B] else a > b

    return CSP(["X", "Y", "Z"], {v: [1, 2, 3] for v in "XYZ"},
               {"X": ["Y"], "Y": ["X", "Z"], "Z": ["Y"]}, less)


def ac3_by_hand() -> dict:
    return {"X": [1], "Y": [2], "Z": [3]}


# ---------------------------------------------------------------- exercise 2

def chromatic_number(adjacency: dict) -> int:
    """Smallest number of colours for which the map-colouring CSP has a solution."""
    for k in range(1, len(adjacency) + 1):
        if backtracking_search(map_coloring(adjacency, list(range(k)))) is not None:
            return k
    return 0  # empty map


def chromatic_number_brute_force(adjacency: dict) -> int:
    """Try every colouring: only for tiny maps, used to test the CSP version."""
    regions = list(adjacency)
    for k in range(1, len(regions) + 1):
        for colours in itertools.product(range(k), repeat=len(regions)):
            c = dict(zip(regions, colours))
            if all(c[a] != c[b] for a in regions for b in adjacency[a]):
                return k
    return 0


# ---------------------------------------------------------------- exercise 3

def queens_assignments(n: int, select=select_first, inference=no_inference,
                       limit: int | None = None) -> int | None:
    """Assignments backtracking needs for n-queens, or None if it hits `limit`."""
    csp = n_queens(n)
    try:
        backtracking_search(csp, select, order_as_is, inference, limit=limit)
    except SearchLimit:
        return None
    return csp.stats["assignments"]


def count_all_queens(n: int) -> int:
    """Number of solutions of n-queens, by exhaustive backtracking with forward checking."""
    csp = n_queens(n)
    count = 0

    def recurse(assignment, domains):
        nonlocal count
        if len(assignment) == n:
            count += 1
            return
        var = len(assignment)                    # columns in order
        for value in domains[var]:
            if csp.consistent(var, value, assignment):
                assignment[var] = value
                ok, nd = forward_checking(csp, var, value, assignment, domains)
                if ok:
                    recurse(assignment, nd)
                del assignment[var]

    recurse({}, csp.copy_domains())
    return count


# ---------------------------------------------------------------- exercise 4

def exam_timetable(enrolment: dict, slots: list) -> dict | None:
    """Give each course a slot so that no student has two exams in one slot.

    enrolment maps student -> list of courses. Returns {course: slot} or None.
    """
    courses = sorted({c for cs in enrolment.values() for c in cs})
    clash = {c: set() for c in courses}
    for cs in enrolment.values():
        for a, b in itertools.permutations(cs, 2):
            clash[a].add(b)
    csp = CSP(courses, {c: list(slots) for c in courses},
              {c: sorted(clash[c]) for c in courses}, different)
    return backtracking_search(csp)


# ---------------------------------------------------------------- exercise 5

def tree_csp_solve(csp: CSP, root=None) -> dict | None:
    """Solve a CSP whose constraint graph is a tree (or forest) with no backtracking.

    1. Order the variables so every parent comes before its children (BFS).
    2. Backward pass: for each child, from the last to the first, make the arc
       (parent, child) consistent.
    3. Forward pass: give each variable, in order, any value consistent with its parent.
    Raises ValueError if the graph has a cycle.
    """
    domains = csp.copy_domains()
    order, parent, seen = [], {}, set()
    starts = [root] if root is not None else []
    starts += [v for v in csp.variables if v != root]
    for s in starts:
        if s in seen:
            continue
        seen.add(s)
        parent[s] = None
        queue = deque([s])
        while queue:
            x = queue.popleft()
            order.append(x)
            for y in csp.neighbors[x]:
                if y == parent[x]:
                    continue
                if y in seen:
                    raise ValueError("constraint graph has a cycle")
                seen.add(y)
                parent[y] = x
                queue.append(y)
    for x in reversed(order):
        p = parent[x]
        if p is not None:
            revise(csp, domains, p, x)
            if not domains[p]:
                return None
    if any(not domains[v] for v in order):
        return None
    assignment = {}
    for x in order:
        p = parent[x]
        options = [v for v in domains[x] if p is None or csp.constraint(p, assignment[p], x, v)]
        # arc consistency of (p, x) guarantees options is non-empty
        assignment[x] = options[0]
    return assignment
