"""Functional-correctness checking for code answers, the idea behind pass@k (chapter 12.19).

WARNING: exec runs whatever source it is given. This chapter only runs strings
written in the chapter itself. Never exec model output outside a real sandbox
(a container or VM without network and with resource limits).
"""
from __future__ import annotations

from typing import Any, Sequence


def passes_tests(source: str, func_name: str, cases: Sequence[tuple[tuple, Any]]) -> bool:
    """True if running `source` defines func_name and it returns the expected value for every case.

    Any exception (syntax error, wrong signature, runtime error) counts as a failure.
    """
    namespace: dict[str, Any] = {}
    try:
        exec(source, namespace)
        fn = namespace[func_name]
        return all(fn(*args) == expected for args, expected in cases)
    except Exception:
        return False


# A miniature benchmark: each problem has hidden test cases and four candidate implementations,
# the first of which is correct. They stand in for samples from a model.
PROBLEMS = {
    "is_even": {
        "cases": [((0,), True), ((3,), False), ((10,), True), ((-2,), True), ((-7,), False)],
        "candidates": [
            "def f(n):\n    return n % 2 == 0",
            "def f(n):\n    return n % 2 == 1",                       # wrong: inverted
            "def f(n):\n    return n > 0 and n % 2 == 0",             # wrong: fails for 0 and negatives
            "def f(n)\n    return n % 2 == 0",                        # syntax error
        ],
    },
    "second_largest": {
        "cases": [(([1, 2, 3],), 2), (([5, 5, 1],), 5), (([9, 4],), 4), (([3, 8, 8, 2],), 8)],
        "candidates": [
            "def f(xs):\n    s = sorted(xs)\n    return s[-2]",
            "def f(xs):\n    return sorted(set(xs))[-2]",              # wrong: removes duplicates
            "def f(xs):\n    return max(xs)",                           # wrong
            "def f(xs):\n    s = sorted(xs, reverse=True)\n    return s[1]",
        ],
    },
    "count_vowels": {
        "cases": [(("hello",), 2), (("xyz",), 0), (("AEIOU",), 5), (("",), 0)],
        "candidates": [
            "def f(s):\n    return sum(c in 'aeiou' for c in s.lower())",
            "def f(s):\n    return sum(c in 'aeiou' for c in s)",     # wrong: ignores capitals
            "def f(s):\n    return len(s)",                              # wrong
            "def f(s):\n    return sum(1 for c in s.lower() if c in 'aeiouy')",   # wrong: counts y
        ],
    },
}
