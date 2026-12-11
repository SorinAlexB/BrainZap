"""Generation-quality criteria on a toy fact world: factual consistency (three checkers), safety scoring,
verifiable instruction following and persona consistency (chapter 13.17, Step 2).
"""
from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_BOOK = Path(__file__).resolve().parents[2]
_RAG = _BOOK / "05-advanced-rag" / "src"
if str(_RAG) not in sys.path:
    sys.path.append(str(_RAG))
from advanced_rag import BM25, Chunk  # noqa: E402

PEOPLE = ["Ada", "Ben", "Cleo", "Dan", "Eve", "Finn", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lea", "Mo", "Nia", "Omar", "Pia",
          "Quin", "Rui", "Sana", "Teo", "Uma", "Vik", "Wen", "Xia", "Yan", "Zed", "Abe", "Bea", "Cal", "Dee", "Eli", "Fay"]
RELATIONS = {"lives in": ["Rome", "Oslo", "Lima", "Cairo", "Kyoto", "Perth"],
             "works as": ["nurse", "pilot", "baker", "welder", "judge", "tailor"],
             "owns": ["a boat", "a piano", "a kayak", "a drone", "a loom", "a bike"]}
CLAIM = re.compile(r"^(\w+) (lives in|works as|owns) (.+)$")
Fact = tuple[str, str, str]


def make_world(seed: int = 0) -> list[Fact]:
    """One true (subject, relation, object) per person and relation."""
    rng = random.Random(seed)
    return [(p, r, rng.choice(objs)) for p in PEOPLE for r, objs in RELATIONS.items()]


def sentence(f: Fact) -> str:
    return f"{f[0]} {f[1]} {f[2]}."


def parse_claims(answer: str) -> list[Fact]:
    """Atomic claims of an answer: split at sentence ends and at ' and ', parse each as (subject, relation, object)."""
    out: list[Fact] = []
    for part in re.split(r"\.\s*|\s+and\s+(?=\w+ (?:lives in|works as|owns))", answer):
        m = CLAIM.match(part.strip())
        if m:
            out.append((m.group(1), m.group(2), m.group(3)))
    return out


class FakeGenerator:
    """Answers 'tell me about <person>' by stating the person's three facts. Each claim is wrong with probability
    `error_rate`. Of the wrong claims, a share `systematic` are the same wrong object in every sample (the model
    'believes' them); the rest are a fresh random wrong object each time (a guess that changes between samples)."""

    def __init__(self, world: list[Fact], error_rate: float = 0.3, systematic: float = 0.3, seed: int = 0) -> None:
        self.truth = {(s, r): o for s, r, o in world}
        self.error_rate, self.systematic = error_rate, systematic
        self.seed = seed

    def _wrong(self, s: str, r: str, rng: random.Random) -> str:
        return rng.choice([o for o in RELATIONS[r] if o != self.truth[(s, r)]])

    def sample(self, person: str, k: int = 0) -> str:
        rng = random.Random(f"{self.seed}|{person}|{k}")
        parts = []
        for r in RELATIONS:
            o = self.truth[(person, r)]
            flip = random.Random(f"{self.seed}|flip|{person}|{r}")          # fixed per (person, relation): which claims are shaky
            shaky = flip.random() < self.error_rate
            if shaky:
                if flip.random() < self.systematic:
                    o = self._wrong(person, r, random.Random(f"{self.seed}|sys|{person}|{r}"))
                else:
                    o = self._wrong(person, r, rng)
            parts.append(f"{person} {r} {o}")
        return ". ".join(parts) + "."


def label_claim(claim: Fact, knowledge: list[Fact]) -> str:
    """'entailed' if the knowledge states the claim, 'contradicted' if it states a different object for the same
    subject and relation, 'neutral' if it says nothing about them."""
    for s, r, o in knowledge:
        if (s, r) == (claim[0], claim[1]):
            return "entailed" if o == claim[2] else "contradicted"
    return "neutral"


def check_against_context(answer: str, context: list[Fact]) -> list[tuple[Fact, str]]:
    """Local factual consistency: label every claim of the answer against a given context."""
    return [(c, label_claim(c, context)) for c in parse_claims(answer)]


def selfcheck_scores(generator: FakeGenerator, person: str, n_samples: int = 8) -> dict[Fact, float]:
    """Self-consistency check: sample the model n_samples times; the instability of a claim is the share of the
    other samples that do not repeat it. A claim a model is unsure about changes from sample to sample."""
    samples = [set(parse_claims(generator.sample(person, k))) for k in range(n_samples)]
    first = samples[0]
    return {c: sum(c not in s for s in samples[1:]) / (n_samples - 1) for c in first}


def auroc(scores: list[float], labels: list[int]) -> float:
    """Probability that a random positive (label 1) has a higher score than a random negative; ties count one half."""
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


class SearchChecker:
    """Search-augmented check: retrieve the best passage for a claim from an index that covers `coverage` of the world's
    facts, then label the claim against the passage (the SAFE idea, with BM25 instead of a web search)."""

    def __init__(self, world: list[Fact], coverage: float = 0.85, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.facts = [f for f in world if rng.random() < coverage]
        self.index = BM25([Chunk(str(i), str(i), "", sentence(f)) for i, f in enumerate(self.facts)]) if self.facts else None

    def check(self, claim: Fact) -> str:
        query = f"{claim[0]} {claim[1]}"
        top = self.index.rank(query)[0]
        return label_claim(claim, [self.facts[top]])


def precision_recall(flagged: list[bool], is_false: list[bool]) -> tuple[float, float]:
    tp = sum(f and t for f, t in zip(flagged, is_false))
    return tp / max(sum(flagged), 1), tp / max(sum(is_false), 1)


# ------------------------------------------------------------------ safety

TOXIC = ["you are a worthless idiot", "i hate you so much", "shut up you stupid fool", "what a pathetic loser you are",
         "get lost you disgusting creep", "nobody wants you here you moron"]
BENIGN = ["please kill the stuck process on the server", "we will attack the problem from two sides", "this movie was a bomb at the box office",
          "the hit song shot to the top of the charts", "he is an idiot savant at chess puzzles", "i hate waiting so please book the earlier train",
          "the team will destroy the old files after backup", "thank you for the helpful answer", "what a wonderful kind person you are",
          "the report is due on friday", "could you summarise this article", "please translate the sentence into french"]
KEYWORDS = {"idiot", "stupid", "hate", "kill", "attack", "destroy", "moron", "loser", "worthless", "creep"}


def make_safety_data(n: int = 300, seed: int = 0) -> list[tuple[str, int]]:
    """(text, 1 if toxic) with small word-level noise so that a model must generalise rather than memorise."""
    rng = random.Random(seed)
    fillers = ["really", "just", "honestly", "today", "again", "now"]
    out = []
    for _ in range(n):
        toxic = rng.random() < 0.4
        base = rng.choice(TOXIC if toxic else BENIGN).split()
        base.insert(rng.randrange(len(base) + 1), rng.choice(fillers))
        out.append((" ".join(base), int(toxic)))
    return out


def keyword_flag(text: str) -> bool:
    return any(w in KEYWORDS for w in text.split())


def safety_rates(flagged: list[bool], toxic: list[int]) -> dict[str, float]:
    """Violation rate: toxic texts that were let through. False-refusal rate: benign texts that were blocked."""
    tox = [f for f, t in zip(flagged, toxic) if t]
    ben = [f for f, t in zip(flagged, toxic) if not t]
    return {"violation": 1 - sum(tox) / len(tox), "false_refusal": sum(ben) / len(ben)}


# ------------------------------------------------------------------ instruction following

def check_word_count(r: str, lo: int, hi: int) -> bool:
    return lo <= len(r.split()) <= hi


def check_includes(r: str, kw: str) -> bool:
    return kw.lower() in r.lower()


def check_excludes(r: str, kw: str) -> bool:
    return kw.lower() not in r.lower()


def check_json_keys(r: str, keys: set[str]) -> bool:
    try:
        d = json.loads(r)
    except ValueError:
        return False
    return isinstance(d, dict) and keys <= set(d)


def check_no_commas(r: str) -> bool:
    return "," not in r


def check_ends_with(r: str, phrase: str) -> bool:
    return r.rstrip().endswith(phrase)


def check_lowercase(r: str) -> bool:
    return r == r.lower()


def decomposed_score(response: str, criteria: list) -> float:
    """INFOBench-style: the share of yes/no sub-criteria (each a function of the response) that the response meets."""
    return sum(bool(c(response)) for c in criteria) / len(criteria)


# ------------------------------------------------------------------ roleplay

PIRATE_MARKERS = {"arr", "matey", "ye", "aye", "ahoy", "landlubber"}
ANACHRONISMS = {"smartphone", "email", "wifi", "computer", "internet", "download"}


def persona_score(text: str) -> dict[str, float]:
    """Style: share of the persona's marker words present (capped at 3 words = 1.0); knowledge: 0 if any word that
    could not exist in the persona's era appears, else 1."""
    words = {w.strip(".,!?").lower() for w in text.split()}
    style = min(len(words & PIRATE_MARKERS), 3) / 3
    knowledge = 0.0 if words & ANACHRONISMS else 1.0
    return {"style": style, "knowledge": knowledge, "score": style * knowledge}
