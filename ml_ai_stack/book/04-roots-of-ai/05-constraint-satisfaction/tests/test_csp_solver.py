import itertools
import random

import pytest

from csp_solver import (
    AUSTRALIA, CSP, SearchLimit, ac3, backtracking_search, count_solutions, forward_checking,
    mac, map_coloring, min_conflicts, n_queens, no_inference, order_as_is, order_lcv, select_first,
    select_mrv, sudoku, sudoku_peers,
)
from csp_solver_solutions import (
    ac3_by_hand, chain_csp, chromatic_number, chromatic_number_brute_force, count_all_queens,
    exam_timetable, queens_assignments, tree_csp_solve,
)

EASY = ("003020600900305001001806400008102900700000008006708200"
        "002609500800203009005010300")
HARD = ("800000000003600000070090200050007000000045700000100030"
        "001000068008500010090000400")


def brute_force_solutions(csp):
    sols = []
    for values in itertools.product(*(csp.domains[v] for v in csp.variables)):
        a = dict(zip(csp.variables, values))
        if csp.is_solution(a):
            sols.append(a)
    return sols


def random_binary_csp(rng, n=5, d=3, p_edge=0.5, p_allow=0.6):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p_edge]
    allowed = {(i, j): {(a, b) for a in range(d) for b in range(d) if rng.random() < p_allow}
               for i, j in pairs}
    nbrs = {i: [] for i in range(n)}
    for i, j in pairs:
        nbrs[i].append(j)
        nbrs[j].append(i)

    def ok(A, a, B, b):
        return (a, b) in allowed[(A, B)] if (A, B) in allowed else (b, a) in allowed[(B, A)]

    return CSP(list(range(n)), {i: list(range(d)) for i in range(n)}, nbrs, ok)


def test_peers_and_map():
    assert len(sudoku_peers(0)) == 20 and all(len(sudoku_peers(c)) == 20 for c in range(81))
    assert 80 not in sudoku_peers(0) and 10 in sudoku_peers(0) and 72 in sudoku_peers(0)
    aus = map_coloring(AUSTRALIA, ["r", "g", "b"])
    assert aus.is_solution(backtracking_search(aus))
    assert backtracking_search(map_coloring(AUSTRALIA, ["r", "g"])) is None


@pytest.mark.parametrize("seed", range(40))
def test_all_search_variants_agree_with_brute_force(seed):
    csp = random_binary_csp(random.Random(seed))
    truth = brute_force_solutions(csp)
    for sel, order, inf in [(select_first, order_as_is, no_inference), (select_mrv, order_lcv, forward_checking),
                            (select_mrv, order_as_is, mac)]:
        sol = backtracking_search(csp, sel, order, inf)
        assert (sol is None) == (not truth)
        if sol is not None:
            assert csp.is_solution(sol)
    assert count_solutions(csp, limit=10**4) == len(truth)


@pytest.mark.parametrize("seed", range(40))
def test_ac3_removes_only_values_outside_every_solution(seed):
    csp = random_binary_csp(random.Random(100 + seed), n=6, d=4)
    truth = brute_force_solutions(csp)
    ok, dom = ac3(csp)
    for sol in truth:
        assert all(sol[v] in dom[v] for v in csp.variables)
    if not ok:
        assert not truth
    else:  # result is arc-consistent
        for X in csp.variables:
            for Y in csp.neighbors[X]:
                assert all(any(csp.constraint(X, x, Y, y) for y in dom[Y]) for x in dom[X])


def test_sudoku_easy_by_propagation_hard_by_search():
    ok, dom = ac3(sudoku(EASY))
    assert ok and all(len(v) == 1 for v in dom.values())
    csp = sudoku(HARD)
    assert count_solutions(csp) == 1
    s1 = backtracking_search(sudoku(HARD), select_mrv, order_as_is, mac)
    s2 = backtracking_search(sudoku(HARD), select_mrv, order_lcv, forward_checking)
    assert sudoku(HARD).is_solution(s1) and s1 == s2
    with pytest.raises(SearchLimit):
        backtracking_search(sudoku(HARD), select_first, order_as_is, no_inference, limit=20_000)
    with pytest.raises(ValueError):
        sudoku("123")


def test_sudoku_matches_milp():
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    idx = lambda r, c, v: 81 * r + 9 * c + v
    rows = []
    for a in range(9):
        for b in range(9):
            rows += [[idx(a, b, v) for v in range(9)], [idx(a, c, b) for c in range(9)],
                     [idx(r, a, b) for r in range(9)],
                     [idx(3 * (a // 3) + i, 3 * (a % 3) + j, b) for i in range(3) for j in range(3)]]
    A = np.zeros((len(rows), 729))
    for k, cols in enumerate(rows):
        A[k, cols] = 1
    lower = np.zeros(729)
    for cell, ch in enumerate(HARD):
        if ch != "0":
            lower[idx(*divmod(cell, 9), int(ch) - 1)] = 1
    res = milp(np.zeros(729), constraints=LinearConstraint(A, 1, 1), integrality=np.ones(729),
               bounds=Bounds(lower, 1))
    x = res.x.reshape(9, 9, 9).round().astype(int)
    theirs = {9 * r + c: int(x[r, c].argmax()) + 1 for r in range(9) for c in range(9)}
    assert theirs == backtracking_search(sudoku(HARD), select_mrv, order_as_is, mac)


def test_min_conflicts_queens():
    for n in (8, 30, 60):
        q = n_queens(n)
        sol, steps = min_conflicts(q, 5000, random.Random(n))
        assert q.is_solution(sol) and steps < 5000
    # 3-queens has no solution: local search runs out of steps
    assert min_conflicts(n_queens(3), 200, random.Random(0)) == (None, 200)


def test_exercise_1_ac3_chain():
    ok, dom = ac3(chain_csp())
    assert ok and dom == ac3_by_hand()


def test_exercise_2_chromatic_number():
    maps = {
        "australia": AUSTRALIA,
        "triangle": {"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B"]},
        "c5": {i: [(i - 1) % 5, (i + 1) % 5] for i in range(5)},
        "k4": {i: [j for j in range(4) if j != i] for i in range(4)},
        "path": {0: [1], 1: [0, 2], 2: [1]},
    }
    expected = {"australia": 3, "triangle": 3, "c5": 3, "k4": 4, "path": 2}
    for name, adj in maps.items():
        assert chromatic_number(adj) == chromatic_number_brute_force(adj) == expected[name]


def test_exercise_3_queens():
    assert count_all_queens(8) == 92
    assert [count_all_queens(n) for n in range(1, 7)] == [1, 0, 0, 2, 10, 4]
    for n in (8, 12, 16):
        naive = queens_assignments(n)
        smart = queens_assignments(n, select_mrv, forward_checking)
        assert smart < naive
    assert queens_assignments(30, limit=10_000) is None


def test_exercise_4_timetable():
    enrolment = {"ann": ["math", "physics", "art"], "bob": ["math", "chem"],
                 "cat": ["physics", "chem"], "dan": ["art", "history"]}
    tt = exam_timetable(enrolment, ["mon", "tue", "wed"])
    assert tt is not None and set(tt) == {"math", "physics", "art", "chem", "history"}
    for courses in enrolment.values():
        assert len({tt[c] for c in courses}) == len(courses)
    # math, physics, art form a triangle: two slots are not enough
    assert exam_timetable(enrolment, ["mon", "tue"]) is None


def random_tree_csp(rng, n=8, d=3):
    nbrs = {i: [] for i in range(n)}
    allowed = {}
    for i in range(1, n):
        p = rng.randrange(i)
        nbrs[i].append(p)
        nbrs[p].append(i)
        allowed[(p, i)] = {(a, b) for a in range(d) for b in range(d) if rng.random() < 0.4}

    def ok(A, a, B, b):
        return (a, b) in allowed[(A, B)] if (A, B) in allowed else (b, a) in allowed[(B, A)]

    return CSP(list(range(n)), {i: list(range(d)) for i in range(n)}, nbrs, ok)


@pytest.mark.parametrize("seed", range(60))
def test_exercise_5_tree_csp(seed):
    csp = random_tree_csp(random.Random(seed))
    ref = backtracking_search(csp)
    sol = tree_csp_solve(csp)
    assert (sol is None) == (ref is None)
    if sol is not None:
        assert csp.is_solution(sol)


def test_exercise_5_rejects_cycles():
    tri = map_coloring({"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B"]}, [1, 2, 3])
    with pytest.raises(ValueError):
        tree_csp_solve(tri)
