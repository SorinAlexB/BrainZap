"""Binary constraint satisfaction: backtracking, forward checking, AC-3, MAC, min-conflicts.

A CSP has variables, a domain (list of values) per variable, a neighbour list
per variable, and one function constraint(A, a, B, b) that says whether A = a
and B = b may hold together. Every constraint here is binary (it involves two
variables); map colouring, Sudoku and n-queens all fit.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Hashable

Var = Hashable


@dataclass
class CSP:
    variables: list
    domains: dict            # var -> list of values
    neighbors: dict          # var -> list of vars that share a constraint with it
    constraint: Callable     # (A, a, B, b) -> bool
    stats: dict = field(default_factory=lambda: {"assignments": 0, "backtracks": 0})

    def copy_domains(self) -> dict:
        return {v: list(d) for v, d in self.domains.items()}

    def consistent(self, var, value, assignment: dict) -> bool:
        """Does var = value agree with every assigned neighbour?"""
        return all(self.constraint(var, value, n, assignment[n])
                   for n in self.neighbors[var] if n in assignment)

    def conflicts(self, var, value, assignment: dict) -> int:
        """How many assigned neighbours does var = value disagree with?"""
        return sum(1 for n in self.neighbors[var]
                   if n in assignment and not self.constraint(var, value, n, assignment[n]))

    def is_solution(self, assignment: dict | None) -> bool:
        return (assignment is not None
                and len(assignment) == len(self.variables)
                and all(assignment[v] in self.domains[v] for v in self.variables)
                and all(self.constraint(v, assignment[v], n, assignment[n])
                        for v in self.variables for n in self.neighbors[v]))


def different(A, a, B, b) -> bool:
    return a != b


# ---------------------------------------------------------------------------
# Example problems
# ---------------------------------------------------------------------------

AUSTRALIA = {
    "WA": ["NT", "SA"],
    "NT": ["WA", "SA", "Q"],
    "SA": ["WA", "NT", "Q", "NSW", "V"],
    "Q": ["NT", "SA", "NSW"],
    "NSW": ["Q", "SA", "V"],
    "V": ["SA", "NSW"],
    "T": [],
}


def map_coloring(adjacency: dict, colors: list) -> CSP:
    """Colour regions so that neighbours differ."""
    variables = list(adjacency)
    return CSP(variables, {v: list(colors) for v in variables},
               {v: list(n) for v, n in adjacency.items()}, different)


def sudoku_peers(cell: int) -> list[int]:
    """The 20 cells sharing a row, column or 3x3 box with `cell` (0..80)."""
    r, c = divmod(cell, 9)
    br, bc = 3 * (r // 3), 3 * (c // 3)
    peers = {r * 9 + j for j in range(9)} | {i * 9 + c for i in range(9)}
    peers |= {(br + i) * 9 + bc + j for i in range(3) for j in range(3)}
    peers.discard(cell)
    return sorted(peers)


def sudoku(grid: str) -> CSP:
    """Sudoku from an 81-character string read row by row; '.' or '0' is blank."""
    grid = grid.replace("\n", "").replace(" ", "")
    if len(grid) != 81:
        raise ValueError("a Sudoku grid needs 81 cells")
    domains = {i: ([int(ch)] if ch in "123456789" else list(range(1, 10)))
               for i, ch in enumerate(grid)}
    return CSP(list(range(81)), domains, {i: sudoku_peers(i) for i in range(81)}, different)


def show_sudoku(cells: dict | str) -> str:
    """A 9x9 grid as text, from an assignment {cell: digit} or an 81-character string."""
    if isinstance(cells, dict):
        chars = [str(cells.get(i, ".")) for i in range(81)]
    else:
        chars = list(cells.replace("\n", "").replace("0", "."))
    rows = []
    for r in range(9):
        row = chars[r * 9:(r + 1) * 9]
        rows.append(" ".join("".join(row[k:k + 3]) for k in (0, 3, 6)))
    return "\n".join(rows)


def queens_ok(A, a, B, b) -> bool:
    """Queens in columns A and B, rows a and b, do not attack each other."""
    return a != b and abs(a - b) != abs(A - B)


def n_queens(n: int) -> CSP:
    """One variable per column, its value is the queen's row."""
    cols = list(range(n))
    return CSP(cols, {c: list(range(n)) for c in cols},
               {c: [d for d in cols if d != c] for c in cols}, queens_ok)


# ---------------------------------------------------------------------------
# Arc consistency
# ---------------------------------------------------------------------------

def revise(csp: CSP, domains: dict, X, Y) -> bool:
    """Remove values of X that have no supporting value in Y. True if X's domain shrank."""
    removed = False
    for x in list(domains[X]):
        if not any(csp.constraint(X, x, Y, y) for y in domains[Y]):
            domains[X].remove(x)
            removed = True
    return removed


def ac3(csp: CSP, domains: dict | None = None, queue=None) -> tuple[bool, dict]:
    """Make every arc (X, Y) consistent. Returns (False, domains) if a domain empties.

    Works on (and returns) `domains`, a dict of lists; defaults to a copy of csp.domains.
    `queue` is the list of arcs to start from; defaults to every arc.
    """
    if domains is None:
        domains = csp.copy_domains()
    if queue is None:
        queue = deque((X, Y) for X in csp.variables for Y in csp.neighbors[X])
    else:
        queue = deque(queue)
    while queue:
        X, Y = queue.popleft()
        if revise(csp, domains, X, Y):
            if not domains[X]:
                return False, domains
            for Z in csp.neighbors[X]:
                if Z != Y:
                    queue.append((Z, X))
    return True, domains


# ---------------------------------------------------------------------------
# Backtracking search: variable order, value order, inference
# ---------------------------------------------------------------------------

def select_first(csp, assignment, domains):
    """Static order: the first unassigned variable in csp.variables."""
    return next(v for v in csp.variables if v not in assignment)


def select_mrv(csp, assignment, domains):
    """Minimum remaining values: the variable with fewest values still consistent with
    the assignment; ties broken by the most unassigned neighbours (degree)."""
    def key(v):
        legal = sum(1 for x in domains[v] if csp.consistent(v, x, assignment))
        return legal, -sum(n not in assignment for n in csp.neighbors[v])
    return min((v for v in csp.variables if v not in assignment), key=key)


def order_as_is(csp, var, assignment, domains):
    return list(domains[var])


def order_lcv(csp, var, assignment, domains):
    """Least constraining value: first the value that rules out fewest neighbour values."""
    def ruled_out(value):
        return sum(1 for n in csp.neighbors[var] if n not in assignment
                   for y in domains[n] if not csp.constraint(var, value, n, y))
    return sorted(domains[var], key=ruled_out)


def no_inference(csp, var, value, assignment, domains):
    return True, domains


def forward_checking(csp, var, value, assignment, domains):
    """After var = value, delete inconsistent values from unassigned neighbours."""
    new = {v: list(d) for v, d in domains.items()}
    new[var] = [value]
    for n in csp.neighbors[var]:
        if n not in assignment:
            new[n] = [y for y in new[n] if csp.constraint(var, value, n, y)]
            if not new[n]:
                return False, new
    return True, new


def mac(csp, var, value, assignment, domains):
    """Maintaining arc consistency: run AC-3 starting from the arcs into var."""
    new = {v: list(d) for v, d in domains.items()}
    new[var] = [value]
    return ac3(csp, new, [(n, var) for n in csp.neighbors[var] if n not in assignment])


class SearchLimit(Exception):
    """Raised when backtracking tries more assignments than allowed."""


def backtracking_search(csp: CSP, select=select_mrv, order=order_as_is, inference=forward_checking,
                        domains: dict | None = None, limit: int | None = None):
    """Depth-first search over partial assignments. Returns a solution dict or None.

    csp.stats counts assignments tried and backtracks (dead ends). With `limit`,
    raises SearchLimit after that many assignments.
    """
    csp.stats = {"assignments": 0, "backtracks": 0}
    if domains is None:
        domains = csp.copy_domains()

    def recurse(assignment, domains):
        if len(assignment) == len(csp.variables):
            return dict(assignment)
        var = select(csp, assignment, domains)
        for value in order(csp, var, assignment, domains):
            if not csp.consistent(var, value, assignment):
                continue
            csp.stats["assignments"] += 1
            if limit is not None and csp.stats["assignments"] > limit:
                raise SearchLimit
            assignment[var] = value
            ok, new_domains = inference(csp, var, value, assignment, domains)
            if ok:
                result = recurse(assignment, new_domains)
                if result is not None:
                    return result
            del assignment[var]
        csp.stats["backtracks"] += 1
        return None

    return recurse({}, domains)


def count_solutions(csp: CSP, limit: int = 2) -> int:
    """Number of solutions, stopping once `limit` are found (2 is enough to test uniqueness)."""
    found = 0

    def recurse(assignment, domains):
        nonlocal found
        if found >= limit:
            return
        if len(assignment) == len(csp.variables):
            found += 1
            return
        var = select_mrv(csp, assignment, domains)
        for value in list(domains[var]):
            if csp.consistent(var, value, assignment):
                assignment[var] = value
                ok, nd = forward_checking(csp, var, value, assignment, domains)
                if ok:
                    recurse(assignment, nd)
                del assignment[var]

    recurse({}, csp.copy_domains())
    return found


# ---------------------------------------------------------------------------
# Local search
# ---------------------------------------------------------------------------

def min_conflicts(csp: CSP, max_steps: int, rng: random.Random):
    """Start from a random complete assignment; repeatedly pick a conflicted variable
    and give it the value with fewest conflicts (ties at random).

    Returns (solution or None, steps used).
    """
    current = {v: rng.choice(csp.domains[v]) for v in csp.variables}
    conflicted = {v for v in csp.variables if csp.conflicts(v, current[v], current)}
    for step in range(max_steps):
        if not conflicted:
            return current, step
        var = rng.choice(sorted(conflicted))
        scores = {val: csp.conflicts(var, val, current) for val in csp.domains[var]}
        best = min(scores.values())
        current[var] = rng.choice([val for val, s in scores.items() if s == best])
        # only var and its neighbours can change status
        for v in [var, *csp.neighbors[var]]:
            if csp.conflicts(v, current[v], current):
                conflicted.add(v)
            else:
                conflicted.discard(v)
    return (current, max_steps) if not conflicted else (None, max_steps)
