"""LLMOps building blocks: a versioned prompt registry with aliases, a paired release
gate, deterministic sampling of production traffic for online evaluation, and a
response cache keyed on everything that changes the answer."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from math import comb


def content_id(obj: dict) -> str:
    """Short, stable id of a JSON-serialisable object: the same content always gets the same id."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- prompt registry
@dataclass
class PromptVersion:
    name: str
    number: int
    template: str
    model: str
    params: dict
    id: str


@dataclass
class PromptRegistry:
    """Prompts are versioned like models: immutable versions, movable aliases
    ("production", "staging"), and an alias history for one-step rollback."""
    versions: dict[str, list[PromptVersion]] = field(default_factory=dict)
    aliases: dict[tuple[str, str], list[int]] = field(default_factory=dict)

    def register(self, name: str, template: str, model: str, params: dict | None = None) -> PromptVersion:
        params = dict(params or {})
        cid = content_id({"template": template, "model": model, "params": params})
        existing = self.versions.setdefault(name, [])
        for v in existing:
            if v.id == cid:
                return v                                   # same content: same version
        v = PromptVersion(name, len(existing) + 1, template, model, params, cid)
        existing.append(v)
        return v

    def set_alias(self, name: str, alias: str, number: int) -> None:
        if not 1 <= number <= len(self.versions.get(name, [])):
            raise KeyError(f"{name} has no version {number}")
        self.aliases.setdefault((name, alias), []).append(number)

    def get(self, name: str, alias: str) -> PromptVersion:
        history = self.aliases.get((name, alias))
        if not history:
            raise KeyError(f"no alias {alias!r} for {name}")
        return self.versions[name][history[-1] - 1]

    def rollback(self, name: str, alias: str) -> PromptVersion:
        history = self.aliases.get((name, alias), [])
        if len(history) < 2:
            raise ValueError("nothing to roll back to")
        history.pop()
        return self.get(name, alias)


def render(template: str, **values: str) -> str:
    """Fill {placeholders}; a missing value is an error, not an empty string."""
    needed = set(re.findall(r"{(\w+)}", template))
    missing = needed - values.keys()
    if missing:
        raise KeyError(f"missing values: {sorted(missing)}")
    return template.format(**values)


# ---------------------------------------------------------------- release gate
def sign_test_p(wins: int, losses: int) -> float:
    """One-sided sign test: probability of at most `wins` wins out of wins + losses
    if each non-tied item were a fair coin. Small means the candidate is worse."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(wins + 1)) / 2 ** n


def paired_gate(baseline: list[float], candidate: list[float], max_mean_drop: float = 0.01,
                alpha: float = 0.05) -> dict:
    """Compare per-item scores of the same eval set under two versions. Block the release if
    the mean drops by more than `max_mean_drop`, or if the candidate loses significantly
    more items than it wins (sign test)."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("need the same non-empty eval set for both versions")
    wins = sum(c > b for b, c in zip(baseline, candidate))
    losses = sum(c < b for b, c in zip(baseline, candidate))
    drop = sum(baseline) / len(baseline) - sum(candidate) / len(candidate)
    p = sign_test_p(wins, losses)
    passed = drop <= max_mean_drop and p >= alpha
    return {"wins": wins, "losses": losses, "ties": len(baseline) - wins - losses,
            "mean_drop": drop, "p_worse": p, "pass": passed}


# ---------------------------------------------------------------- online evaluation
def should_sample(trace_id: str, rate: float) -> bool:
    """Deterministic sampling: the same trace is always in or out, whichever service asks,
    so the judge, the logs and the feedback refer to the same requests."""
    h = int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


# ---------------------------------------------------------------- response cache
@dataclass
class ResponseCache:
    """Exact-match cache. The key includes the prompt version and the model, so a new
    prompt or model never serves answers produced by the old one."""
    ttl_s: float
    store: dict[str, tuple[float, str]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    @staticmethod
    def key(prompt_id: str, model: str, user_input: str) -> str:
        return content_id({"p": prompt_id, "m": model, "u": " ".join(user_input.lower().split())})

    def get(self, key: str, now: float) -> str | None:
        item = self.store.get(key)
        if item and now - item[0] <= self.ttl_s:
            self.hits += 1
            return item[1]
        self.misses += 1
        return None

    def put(self, key: str, value: str, now: float) -> None:
        self.store[key] = (now, value)
