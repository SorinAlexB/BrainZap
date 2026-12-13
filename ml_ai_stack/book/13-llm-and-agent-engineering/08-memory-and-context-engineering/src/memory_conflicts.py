"""Conflicting memories for chapter 13.8: facts with timestamps that contradict each other, and four ways to store and read
them. A fake reader stands in for the model that answers from the stored facts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLOTS = {"city": ["Paris", "Lyon", "Oslo", "Porto", "Turin", "Graz"],
         "employer": ["Acme", "Birch", "Corvid", "Delta", "Ember", "Fjord"],
         "pet": ["a cat", "a dog", "a parrot", "a rabbit", "a gecko", "a ferret"]}
TEMPLATES = {"city": ("moved to {v}", "is visiting {v} for a week"), "employer": ("started working at {v}", "is helping out at {v} for a week"),
             "pet": ("now has {v}", "is looking after {v} for a week")}


@dataclass(frozen=True)
class Fact:
    slot: str
    value: str
    day: int
    text: str
    temporary: bool = False


def make_probe_set(n_people: int = 60, seed: int = 0) -> tuple[list[list[Fact]], list[dict]]:
    """For each person and each of three slots: an initial fact; with probability 0.5 a later fact that contradicts it. A
    later fact is a real change 70 percent of the time and a temporary one ('visiting Lyon for a week') 30 percent of the
    time: then the older value is still the current one. Questions ask for the current value or the one before."""
    rng = np.random.default_rng(seed)
    people, questions = [], []
    for p in range(n_people):
        facts, per_slot = [], {}
        for slot, values in SLOTS.items():
            first = str(rng.choice(values))
            facts.append(Fact(slot, first, int(rng.integers(0, 10)), f"Person {p} " + TEMPLATES[slot][0].format(v=first)))
            per_slot[slot] = {"current": first, "before": None, "conflict": False}
            if rng.random() < 0.5:
                second = str(rng.choice([v for v in values if v != first]))
                temporary = rng.random() < 0.3
                facts.append(Fact(slot, second, int(rng.integers(20, 40)), f"Person {p} " + TEMPLATES[slot][1 if temporary else 0].format(v=second), temporary))
                per_slot[slot]["conflict"] = True
                if not temporary:
                    per_slot[slot].update(current=second, before=first)
        people.append(facts)
        for slot, info in per_slot.items():
            questions.append({"person": p, "slot": slot, "kind": "current", "answer": info["current"], "conflict": info["conflict"]})
            if info["before"] is not None:
                questions.append({"person": p, "slot": slot, "kind": "before", "answer": info["before"], "conflict": True})
    return people, questions


# ---------------------------------------------------------------- strategies: what is stored

def store_all_undated(facts: list[Fact]) -> list[Fact]:
    """No conflict handling: everything is kept and the reader sees no dates. Retrieval order has nothing to do with time,
    so the facts come back in an arbitrary order (here: alphabetical by value)."""
    return sorted(facts, key=lambda f: f.value)


def store_newest_wins(facts: list[Fact]) -> list[Fact]:
    """One fact per slot: the latest by day replaces earlier ones."""
    best: dict[str, Fact] = {}
    for f in sorted(facts, key=lambda f: f.day):
        best[f.slot] = f
    return list(best.values())


def store_keep_both(facts: list[Fact]) -> list[Fact]:
    """Keep every fact with its date, oldest first."""
    return sorted(facts, key=lambda f: f.day)


STRATEGIES = {"no conflict handling": store_all_undated, "newest wins": store_newest_wins,
              "keep both with dates": store_keep_both, "ask the user": store_keep_both}


# ---------------------------------------------------------------- the reader

def read(stored: list[Fact], slot: str, kind: str, dated: bool) -> str | None:
    """A stand-in for the model that answers from what is in its context.
    Undated facts: it takes the first one it sees. Dated facts: it reads the dates and the wording, so 'is visiting ... for a
    week' is recognised as not a change of residence. For 'before' it needs two permanent facts."""
    mine = [f for f in stored if f.slot == slot]
    if not mine:
        return None
    if not dated:
        return mine[0].value
    permanent = [f for f in mine if not f.temporary]
    if kind == "current":
        return permanent[-1].value if permanent else mine[-1].value
    return permanent[-2].value if len(permanent) >= 2 else None


def evaluate(strategy: str, people: list[list[Fact]], questions: list[dict]) -> dict[str, float]:
    """Accuracy on current and 'before' questions, and the number of questions put to the user per 100 questions.
    'Ask the user' stops when the stored facts for a slot disagree and the question is about the present: the user then
    answers correctly, at the price of an interruption."""
    store = STRATEGIES[strategy]
    dated = strategy in ("keep both with dates", "ask the user", "newest wins")
    ok = {"current": [], "before": []}
    asked = 0
    for q in questions:
        stored = store(people[q["person"]])
        slot_facts = [f for f in stored if f.slot == q["slot"]]
        if strategy == "ask the user" and q["kind"] == "current" and len({f.value for f in slot_facts}) > 1:
            asked += 1
            ok["current"].append(True)
            continue
        ok[q["kind"]].append(read(stored, q["slot"], q["kind"], dated) == q["answer"])
    return {"current": float(np.mean(ok["current"])), "before": float(np.mean(ok["before"])) if ok["before"] else float("nan"),
            "asked_per_100": 100 * asked / len(questions)}
