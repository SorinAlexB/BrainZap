"""LLMOps building blocks: a versioned prompt registry with aliases, a paired release
gate, deterministic sampling of production traffic for online evaluation, and a
response cache keyed on everything that changes the answer."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from math import comb, log

import numpy as np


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


# ---------------------------------------------------------------- semantic cache
def make_query_stream(n: int, n_intents: int = 40, seed: int = 0, dim: int = 16, paraphrase_noise: float = 0.15,
                      trap_frac: float = 0.15, trap_shift: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Unit-length query embeddings and the answer each one needs. Most queries are paraphrases
    of a popular intent (same answer, a little noise). A `trap_frac` share are near
    misses: close to an intent in embedding space but needing a different answer
    ("cancel my order" versus "cancel my subscription")."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_intents, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    popularity = 1 / np.arange(1, n_intents + 1)
    intents = rng.choice(n_intents, size=n, p=popularity / popularity.sum())
    emb = centres[intents] + paraphrase_noise * rng.normal(size=(n, dim)) / np.sqrt(dim)
    answers = intents.copy()
    trap = rng.random(n) < trap_frac
    emb[trap] += trap_shift * rng.normal(size=(trap.sum(), dim)) / np.sqrt(dim)
    answers[trap] = n_intents + np.arange(trap.sum())           # each trap needs its own answer
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb, answers


def semantic_cache_replay(emb: np.ndarray, answers: np.ndarray, threshold: float) -> dict:
    """Replay a stream through a cache that returns the stored answer of the most similar
    earlier query when cosine similarity >= threshold, and stores every miss. Reports the
    hit rate and the share of hits that served a wrong answer."""
    keys: list[np.ndarray] = []
    vals: list[int] = []
    hits = wrong = 0
    for e, a in zip(emb, answers):
        if keys:
            sims = np.array(keys) @ e
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                hits += 1
                wrong += vals[j] != a
                continue
        keys.append(e)
        vals.append(int(a))
    return {"hit_rate": hits / len(answers), "wrong_share": float(wrong / hits) if hits else 0.0}


# ---------------------------------------------------------------- cascades
def cascade(difficulty: np.ndarray, threshold: float, small_cost: float, large_cost: float,
            small_skill: float = 0.55, large_skill: float = 0.9, seed: int = 0) -> dict:
    """Send every query to the small model first. Its self-reported confidence falls with
    difficulty; below `threshold` the query escalates to the large model, paying for both
    calls. Returns accuracy, cost per query and the escalation rate."""
    rng = np.random.default_rng(seed)
    u = rng.random(len(difficulty))
    small_ok = u < np.clip(1 - difficulty / small_skill / 2, 0, 1)
    large_ok = u < np.clip(1 - difficulty / large_skill / 2, 0, 1)
    confidence = np.clip(1 - difficulty + 0.1 * rng.normal(size=len(difficulty)), 0, 1)
    escalate = confidence < threshold
    correct = np.where(escalate, large_ok, small_ok)
    cost = small_cost + escalate * large_cost
    return {"accuracy": float(correct.mean()), "cost": float(cost.mean()), "escalated": float(escalate.mean())}


# ---------------------------------------------------------------- drift
def psi(expected: dict[str, int], actual: dict[str, int], eps: float = 1e-4) -> float:
    """Population stability index between two category counts:
    Σ (a − e) × ln(a / e) over category shares. Rule of thumb: < 0.1 stable,
    0.1 to 0.25 worth a look, > 0.25 a real shift."""
    cats = set(expected) | set(actual)
    ne, na = sum(expected.values()), sum(actual.values())
    total = 0.0
    for c in cats:
        e = max(expected.get(c, 0) / ne, eps)
        a = max(actual.get(c, 0) / na, eps)
        total += (a - e) * log(a / e)
    return total


# ---------------------------------------------------------------- spend control
@dataclass
class TenantBudget:
    """Per-tenant guard in the gateway: a token bucket for requests per minute, and a
    monthly dollar cap that turns requests away (or down to a cheaper model) when spent."""
    rate_per_min: float
    burst: float
    monthly_usd: float
    tokens: float = -1.0
    last: float = 0.0
    spent: float = 0.0

    def admit(self, now_s: float, est_cost_usd: float) -> str:
        if self.tokens < 0:
            self.tokens = self.burst
        self.tokens = min(self.burst, self.tokens + (now_s - self.last) * self.rate_per_min / 60)
        self.last = now_s
        if self.spent + est_cost_usd > self.monthly_usd:
            return "over_budget"
        if self.tokens < 1:
            return "rate_limited"
        self.tokens -= 1
        self.spent += est_cost_usd
        return "ok"
