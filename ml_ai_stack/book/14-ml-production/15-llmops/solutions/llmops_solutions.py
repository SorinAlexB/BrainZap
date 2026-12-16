"""Solutions to the exercises of chapter 14.15 LLMOps."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmops import PromptRegistry, PromptVersion, paired_gate  # noqa: E402


def changed_fields(a: PromptVersion, b: PromptVersion) -> list[str]:
    """Exercise 1: what differs between two versions, as a reviewer would want to read it."""
    out = [f for f in ("template", "model") if getattr(a, f) != getattr(b, f)]
    for k in sorted(set(a.params) | set(b.params)):
        if a.params.get(k) != b.params.get(k):
            out.append(f"params.{k}")
    return out


def promote_if_passes(reg: PromptRegistry, name: str, number: int, baseline: list[float],
                      candidate: list[float], alias: str = "staging", **gate_kw) -> dict:
    """Exercise 2: the alias moves only when the gate passes; the gate result is returned either way."""
    g = paired_gate(baseline, candidate, **gate_kw)
    if g["pass"]:
        reg.set_alias(name, alias, number)
    return g


def category_gate(baseline: list[float], candidate: list[float], categories: list[str],
                  **gate_kw) -> dict:
    """Exercise 3: gate the whole set and every category; pass only if all of them pass."""
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(categories):
        groups.setdefault(c, []).append(i)
    per = {c: paired_gate([baseline[i] for i in idx], [candidate[i] for i in idx], **gate_kw)
           for c, idx in sorted(groups.items())}
    overall = paired_gate(baseline, candidate, **gate_kw)
    failing = [c for c, g in per.items() if not g["pass"]]
    return {"overall": overall, "per_category": per, "failing": failing,
            "pass": overall["pass"] and not failing}


def allocate_sampling(traffic: dict[str, int], budget: int, floor: int) -> dict[str, float]:
    """Exercise 4: per-feature sampling rates that spend `budget` judge calls a day, give every
    feature at least min(floor, its traffic) samples, and split the rest by traffic."""
    base = {f: min(floor, n) for f, n in traffic.items()}
    left = budget - sum(base.values())
    if left < 0:
        raise ValueError("budget too small for the floor")
    spare = {f: n - base[f] for f, n in traffic.items()}
    total_spare = sum(spare.values())
    rates = {}
    for f, n in traffic.items():
        extra = left * spare[f] / total_spare if total_spare else 0.0
        rates[f] = min(1.0, (base[f] + extra) / n) if n else 0.0
    return rates


def cheapest_threshold_for_accuracy(difficulty, target: float, small_cost: float, large_cost: float,
                                    grid: int = 101) -> tuple[float, dict] | None:
    """Scan escalation thresholds from 0 to 1 and return the cheapest one whose cascade
    reaches `target` accuracy, with its result; None if no threshold reaches it."""
    from llmops import cascade
    best = None
    for k in range(grid):
        th = k / (grid - 1)
        r = cascade(difficulty, th, small_cost, large_cost)
        if r["accuracy"] >= target and (best is None or r["cost"] < best[1]["cost"]):
            best = (th, r)
    return best
