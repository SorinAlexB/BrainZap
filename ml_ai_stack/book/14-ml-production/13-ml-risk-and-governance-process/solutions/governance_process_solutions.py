"""Solutions for chapter 14.13."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ml_governance import CONSIDERATIONS, TIERS, RiskRegister, validate_raci


class KindRegister(RiskRegister):
    """A register whose risk kinds are chosen by the organisation."""

    def __init__(self, kinds: tuple[str, ...]):
        super().__init__()
        self.kinds = tuple(kinds)

    def add(self, model: str, kind: str, probability: int, impact: int, note: str = "") -> None:
        if kind not in self.kinds:
            raise ValueError(f"unknown risk kind {kind!r}")
        for name, v in (("probability", probability), ("impact", impact)):
            if not isinstance(v, int) or not 1 <= v <= 5:
                raise ValueError(f"{name} must be an integer from 1 to 5")
        self.rows.setdefault(model, {})[kind] = (probability, impact, note)

    def unassessed(self, model: str) -> list[str]:
        return [k for k in self.kinds if k not in self.rows[model]]


NEEDS = {"lineage", "card", "metrics", "approvals", "check"}


def load_policy(text: str) -> dict:
    """Parse a YAML policy into the shape of ml_governance.POLICY, or raise ValueError listing every problem."""
    raw = yaml.safe_load(text) or {}
    problems: list[str] = []
    policy: dict = {}
    for tier in TIERS:
        if tier not in raw:
            problems.append(f"tier {tier} missing")
            continue
        policy[tier] = {}
        for c in CONSIDERATIONS:
            cell = raw[tier].get(c)
            if cell is None:
                problems.append(f"{tier}: consideration {c!r} missing")
                continue
            needs = cell.get("needs")
            if needs is not None and (not needs or needs[0] not in NEEDS):
                problems.append(f"{tier}/{c}: unknown requirement {needs!r}")
                continue
            policy[tier][c] = (cell["measure"], tuple(needs) if needs else None)
    if problems:
        raise ValueError("; ".join(problems))
    return policy


GIVEN_RACI = {
    "frame the business question": {"sme": "AR", "data_scientist": "C"},
    "build the model": {"data_scientist": "AR", "data_engineer": "R", "ml_architect": "C"},
    "validate the model": {"risk_manager": "A", "data_engineer": "R", "sme": "I"},
    "approve for production": {"risk_manager": "AR", "devops": "I"},
    "deploy": {"devops": "AR", "software_engineer": "R"},
    "monitor in production": {"devops": "R", "data_scientist": "A"},
    "retire the model": {"ml_architect": "AR", "sme": "C"},
}


def violating_activities(matrix: dict) -> set[str]:
    """Activities named in any problem reported by validate_raci."""
    return {p.split(":")[0] for p in validate_raci(matrix)}


def repeated_refusals(log: list[dict], k: int) -> list[tuple[str, int]]:
    counts = Counter(e["actor"] for e in log if e["action"].endswith(".denied"))
    return sorted(((a, n) for a, n in counts.items() if n >= k), key=lambda t: (-t[1], t[0]))
