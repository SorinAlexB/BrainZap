"""Reference solutions for the chapter 1.5 exercises.

Exercise 1. Counting each region of the Venn diagram once:
|A u B u C| = |A| + |B| + |C| - |A n B| - |A n C| - |B n C| + |A n B n C|.
An element in all three is added 3 times, subtracted 3 times, added once.

Exercise 2 (written).
(a) There is a batch that contains no positive example.
(b) For every learning rate, some run does not diverge.
(c) There exists eps > 0 such that for every N there is an n >= N with
    |a_n - L| >= eps.

Exercise 3(b). Monomials of degree exactly j in k variables: C(j + k - 1, k - 1).
Summing j = 0..d gives C(d + k, k) (hockey-stick identity). For k = 100,
d = 3 that is C(103, 3) = 176,851 features: polynomial features explode.

Exercise 4. "At least two" leaves (T,T,F), (T,F,T), (F,T,T), (T,T,T).
(T,F,T) breaks A -> B; (F,T,T) and (T,T,T) run both B and C. The only schedule
is A and B, not C: [(True, True, False)], as `job_schedules` confirms.
Brute force tries all 2^n assignments, which is fine for
20 variables (about a million) and hopeless for 100. (General satisfiability
is NP-complete; practical SAT solvers are much smarter than brute force.)

Exercise 5.
(a) A k-subset of {1..n} either contains n (then the rest is a (k-1)-subset of
{1..n-1}: C(n-1, k-1) ways) or does not (a k-subset of {1..n-1}: C(n-1, k)
ways). The cases do not overlap and cover everything, so the counts add.
(c) Base n = 0: C(0, 0) = 1 = 2^0. Step: assume sum_k C(n, k) = 2^n. By Pascal's
rule, sum_k C(n+1, k) = sum_k C(n, k-1) + sum_k C(n, k) = 2^n + 2^n = 2^(n+1).
Part (a) proved Pascal's rule for 1 <= k <= n-1 only; with the convention
C(n, -1) = C(n, n+1) = 0 it also holds at the ends: k = 0 gives 1 = 0 + 1 and
k = n + 1 gives 1 = 1 + 0. So it applies to every term of the sum.
(Equivalently: each subset of an (n+1)-set is a subset of the first n
elements, with or without the last one.)
"""
from __future__ import annotations

from itertools import product
from math import comb
from typing import Any, Callable, Iterator, Sequence


def union_size_3(a: set, b: set, c: set) -> int:
    """|A u B u C| by inclusion-exclusion."""
    return (len(a) + len(b) + len(c)
            - len(a & b) - len(a & c) - len(b & c)
            + len(a & b & c))


def multisets_count(k: int, d: int) -> int:
    """Ways to put d identical items into k boxes: C(d + k - 1, k - 1)."""
    if k == 0:
        return 1 if d == 0 else 0
    return comb(d + k - 1, k - 1)


def n_poly_features(k: int, d: int) -> int:
    """Number of monomials of degree 0..d in k variables (= C(k + d, d))."""
    return sum(multisets_count(k, j) for j in range(d + 1))


def satisfying_assignments(f: Callable[..., bool], n: int) -> list[tuple[bool, ...]]:
    """Every assignment of n booleans that makes f true (2^n evaluations)."""
    return [vals for vals in product([False, True], repeat=n) if f(*vals)]


def job_schedules() -> list[tuple[bool, bool, bool]]:
    """Solutions (A, B, C) of the exercise-4 puzzle."""
    def ok(a: bool, b: bool, c: bool) -> bool:
        a_implies_b = (not a) or b
        not_both_b_c = not (b and c)
        at_least_two = (a + b + c) >= 2
        return a_implies_b and not_both_b_c and at_least_two
    return satisfying_assignments(ok, 3)


def k_subsets(items: Sequence[Any], k: int) -> Iterator[tuple[Any, ...]]:
    """All k-element subsets as tuples, by Pascal's rule on the last item."""
    n = len(items)
    if k == 0:
        yield ()
        return
    if k > n:
        return
    *rest, last = items
    yield from k_subsets(rest, k)                 # subsets without the last item
    for s in k_subsets(rest, k - 1):              # subsets with it
        yield s + (last,)
