"""Detecting benchmark contamination by n-gram overlap (chapter 12.19)."""
from __future__ import annotations

import random
from typing import Iterable


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """All sequences of n consecutive lowercase words (punctuation attached to words is kept)."""
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def build_index(training_docs: Iterable[str], n: int) -> set[tuple[str, ...]]:
    """The set of every word n-gram that occurs in the training documents."""
    index: set[tuple[str, ...]] = set()
    for doc in training_docs:
        index |= word_ngrams(doc, n)
    return index


def overlap_fraction(item: str, index: set[tuple[str, ...]], n: int) -> float:
    """Share of the item's n-grams that also occur in the training data (0 if the item is shorter than n)."""
    grams = word_ngrams(item, n)
    return len(grams & index) / len(grams) if grams else 0.0


def flag_contaminated(items: list[str], index: set[tuple[str, ...]], n: int, threshold: float = 0.0) -> list[bool]:
    """An item is flagged when its overlap fraction is above the threshold (default: any shared n-gram)."""
    return [overlap_fraction(it, index, n) > threshold for it in items]


NAMES = ["Maria", "Omar", "Lena", "Ravi", "Chen", "Ana", "Tomas", "Ivy"]
THINGS = ["apples", "pencils", "stickers", "marbles", "coins", "books"]
PLACES = ["at the market", "from a shop", "at the fair", "online", "after school"]
KIN = ["a brother", "a sister", "a cousin", "a friend"]


def make_problem(rng: random.Random) -> str:
    """A templated word problem; different draws share the template but not the numbers."""
    a, b, c = rng.randint(100, 999), rng.randint(100, 999), rng.randint(2, 99)
    name, thing, place, kin = (rng.choice(NAMES), rng.choice(THINGS), rng.choice(PLACES), rng.choice(KIN))
    return (f"{name} has {a} {thing} and buys {b} more {place}, then gives {c} to {kin}. "
            f"How many {thing} does {name} have now?")


def light_edit(text: str, rate: float, rng: random.Random) -> str:
    """Replace each word independently with probability `rate` by a filler word (a crude paraphrase)."""
    return " ".join("well" if rng.random() < rate else w for w in text.split())
