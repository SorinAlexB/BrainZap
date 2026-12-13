"""A small rule-based expert system with MYCIN-style certainty factors.

A certainty factor (CF) is a number in [-1, 1]: +1 means "certainly true",
-1 "certainly false", 0 "no evidence either way". A rule says that when all its
conditions hold, its conclusion gains evidence of strength `cf`.
"""
from __future__ import annotations

from dataclasses import dataclass

THRESHOLD = 0.2            # MYCIN treated a premise as true only above this CF


def combine_cf(a: float, b: float) -> float:
    """Combine two certainty factors for the same hypothesis (Shortliffe & Buchanan 1975).

    Both positive: a + b(1 - a). Both negative: a + b(1 + a).
    Opposite signs: (a + b) / (1 - min(|a|, |b|)); certain evidence for and against
    (+1 with -1) cancels to 0. The operation is commutative and associative.
    """
    if a >= 0 and b >= 0:
        return a + b * (1 - a)
    if a <= 0 and b <= 0:
        return a + b * (1 + a)
    denom = 1 - min(abs(a), abs(b))
    return 0.0 if denom == 0 else (a + b) / denom


@dataclass(frozen=True)
class Rule:
    name: str
    conditions: tuple[str, ...]
    conclusion: str
    cf: float


def parse_rules(lines: list[str]) -> list[Rule]:
    """Rules written as 'R1: a & b => c (0.8)'."""
    rules = []
    for line in lines:
        name, rest = line.split(":", 1)
        body, cf_part = rest.rsplit("(", 1)
        conds, concl = body.split("=>")
        rules.append(Rule(name.strip(), tuple(c.strip() for c in conds.split("&")),
                          concl.strip(), float(cf_part.strip().rstrip(")"))))
    return rules


def infer(rules: list[Rule], evidence: dict[str, float], max_rounds: int = 100) -> dict[str, float]:
    """Certainty factor of every hypothesis the rules can reach.

    Each round, the CF of a hypothesis is recomputed from scratch by combining the
    contributions of all rules whose premises are currently believed (premise
    CF = minimum over conditions, which must exceed THRESHOLD; contribution =
    rule CF x premise CF). This is repeated until nothing changes, so that every
    piece of evidence is counted once, however many rounds it takes to arrive.
    """
    beliefs = dict(evidence)
    for _ in range(max_rounds):
        contributions: dict[str, list[float]] = {}
        for r in rules:
            premise = min((beliefs.get(c, 0.0) for c in r.conditions), default=1.0)
            if premise > THRESHOLD:
                contributions.setdefault(r.conclusion, []).append(r.cf * premise)
        new = dict(evidence)
        for h, cs in contributions.items():
            total = 0.0
            for c in cs:                         # combine_cf is commutative and associative
                total = combine_cf(total, c)
            new[h] = combine_cf(new[h], total) if h in evidence else total
        if all(abs(new.get(k, 0.0) - beliefs.get(k, 0.0)) < 1e-12 for k in set(new) | set(beliefs)):
            return new
        beliefs = new
    raise RuntimeError("rules did not settle; they may contain a cycle")


def explain(rules: list[Rule], beliefs: dict[str, float], hypothesis: str, depth: int = 0) -> list[str]:
    """Lines that say how a hypothesis got its CF: which rules fired and with what strength."""
    pad = "  " * depth
    lines = [f"{pad}{hypothesis}: CF {beliefs.get(hypothesis, 0.0):.3f}"]
    for r in rules:
        if r.conclusion != hypothesis:
            continue
        premise = min(beliefs.get(c, 0.0) for c in r.conditions)
        if premise > THRESHOLD:
            lines.append(f"{pad}  by {r.name} (rule CF {r.cf:+.2f} x premise {premise:.2f} = {r.cf * premise:+.3f})")
            for c in r.conditions:
                if any(rr.conclusion == c for rr in rules):
                    lines.extend(explain(rules, beliefs, c, depth + 2))
    return lines
