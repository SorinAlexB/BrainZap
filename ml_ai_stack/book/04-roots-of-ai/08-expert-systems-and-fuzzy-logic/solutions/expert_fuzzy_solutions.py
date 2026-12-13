"""Reference solutions for the chapter 4.8 exercises.

Exercise 1 (by hand). combine(0.5, 0.4) = 0.5 + 0.4 * 0.5 = 0.7.
combine(0.5, -0.2) = (0.5 - 0.2) / (1 - min(0.5, 0.2)) = 0.3 / 0.8 = 0.375.
A rule with CF 0.8 whose premises have CFs 0.9 and 0.6 contributes 0.8 * min(0.9, 0.6) = 0.48.

Exercise 2 (by hand). At temp 17: cool = (20 - 17) / 10 = 0.3, warm = (17 - 10) / 10 = 0.7,
hot = 0. At humidity 40: dry = (50 - 40) / 20 = 0.5, humid = (40 - 30) / 20 = 0.5.
Firing strengths of the four fan rules: [0.3, min(0.7, 0.5), min(0.7, 0.5), 0] = [0.3, 0.5, 0.5, 0].

Exercise 5 (algebra). For x, y in [0, 1]: 1 - (x + y(1 - x)) = (1 - x)(1 - y). So with
u = 1 - x, v = 1 - y the combined value has 1 - c = u v, which is commutative and
associative (a product), and 1 - c stays above 0 whenever u, v > 0, so c < 1 unless
some evidence is already certain. For two negatives the same holds with signs flipped.
"""
from __future__ import annotations

import itertools
import random
from functools import reduce

from expert_rules import Rule, combine_cf
from fuzzy_mamdani import (FuzzyRule, MamdaniSystem, sugeno_infer, trapezoidal,
                           triangular)


def rule_contribution(rule_cf: float, premise_cfs: list[float]) -> float:
    return rule_cf * min(premise_cfs)


def fan_system() -> MamdaniSystem:
    temp = {"cool": trapezoidal(0, 0, 10, 20), "warm": triangular(10, 20, 30),
            "hot": trapezoidal(20, 30, 40, 40)}
    hum = {"dry": trapezoidal(0, 0, 30, 50), "humid": trapezoidal(30, 50, 100, 100)}
    speed = {"slow": triangular(0, 0, 50), "medium": triangular(25, 50, 75),
             "fast": triangular(50, 100, 100)}
    rules = [FuzzyRule((("temp", "cool"),), "slow"),
             FuzzyRule((("temp", "warm"), ("hum", "dry")), "medium"),
             FuzzyRule((("temp", "warm"), ("hum", "humid")), "fast"),
             FuzzyRule((("temp", "hot"),), "fast")]
    return MamdaniSystem({"temp": temp, "hum": hum}, (0, 100), speed, rules)


def fan_firing(temp: float, hum: float) -> list[float]:
    return fan_system().firing_strengths({"temp": temp, "hum": hum})


def needed_evidence(rules: list[Rule], hypothesis: str) -> set[str]:
    """Facts that can influence `hypothesis`: conditions, followed backward through
    rules, that no rule concludes (so they must be asked of the user)."""
    concluded = {r.conclusion for r in rules}
    needed, seen, stack = set(), set(), [hypothesis]
    while stack:
        h = stack.pop()
        if h in seen:
            continue
        seen.add(h)
        for r in rules:
            if r.conclusion == h:
                for c in r.conditions:
                    if c in concluded:
                        stack.append(c)
                    else:
                        needed.add(c)
    return needed


def sugeno_fan(temp: float, hum: float) -> float:
    return sugeno_infer(fan_firing(temp, hum), [17, 50, 83, 83])


def mamdani_vs_sugeno_gap() -> float:
    """Largest absolute difference over a temperature sweep at humidity 60."""
    fan = fan_system()
    return max(abs(fan.infer({"temp": t, "hum": 60}) - sugeno_fan(t, 60)) for t in range(0, 41))


def associativity_gap(n: int = 2000, seed: int = 0) -> float:
    """Largest spread of the result over all orders of four random CFs in (-1, 1)."""
    rng = random.Random(seed)
    worst = 0.0
    for _ in range(n):
        xs = [rng.uniform(-0.99, 0.99) for _ in range(4)]
        vals = [reduce(combine_cf, p) for p in itertools.permutations(xs)]
        worst = max(worst, max(vals) - min(vals))
    return worst
