"""Reference solutions for the chapter 17.1 exercises.

Exercise 1 (written). XOR needs b <= 0, w1 + b > 0, w2 + b > 0 and
w1 + w2 + b <= 0. Adding the middle two gives w1 + w2 + 2b > 0, hence
w1 + w2 + b > -b >= 0, which contradicts the last inequality.

Exercise 5 (written). Ideas: backpropagation, convolutions, attention.
Data and compute: ImageNet, GPUs, web-scale text. Expectations: waves of
funding and disappointment. AlexNet (2012) combined older ideas (convolutions,
backpropagation) with ImageNet-scale labelled data and GPU training, so data
and compute did most of the new work; the Transformer (2017) was mainly a new
idea, which then scaled because it parallelises well on accelerators.
"""
from __future__ import annotations

import numpy as np

from aihistory import TIMELINE, Event, perceptron_train, perceptron_predict


def citation_keys_unique_and_sorted(events: list[Event] | None = None) -> bool:
    """True if years never decrease and every event has a non-empty source key."""
    ev = events if events is not None else TIMELINE
    years = [e.year for e in ev]
    return years == sorted(years) and all(e.source for e in ev)


def count_separable_boolean_functions(n_inputs: int = 2, max_epochs: int = 200) -> int:
    """How many of the 2**(2**n) Boolean functions of n inputs a perceptron learns.

    A function counts as learned if training reaches an epoch with no mistakes.
    For n = 2 the answer is 14: every function except XOR and XNOR. For n = 3 it is 104 (the known number of linearly separable Boolean functions of three inputs).
    """
    from itertools import product

    X = np.array(list(product([0, 1], repeat=n_inputs)))
    learned = 0
    for table in product([0, 1], repeat=len(X)):
        _, _, hist = perceptron_train(X, np.array(table), max_epochs=max_epochs)
        if hist[-1] == 0:
            learned += 1
    return learned


def mistake_bound(points, direction) -> float:
    """Novikoff bound (R^2 + 1) / gamma^2 for a perceptron with bias.

    `direction` is a unit vector separating the points through the origin.
    """
    points = np.asarray(points, dtype=float)
    direction = np.asarray(direction, dtype=float)
    R2 = (np.linalg.norm(points, axis=1) ** 2).max()
    gamma = np.abs(points @ direction).min()
    return float((R2 + 1.0) / gamma ** 2)


def eliza_reply(text: str) -> str:
    """A tiny ELIZA-style responder: first matching rule wins, pronouns swapped."""
    import re

    swap = {"i": "you", "my": "your", "am": "are", "me": "you", "you": "I", "your": "my"}
    rules = [
        (r"i feel (.*)", "Why do you feel {0}?"),
        (r"i am (.*)", "How long have you been {0}?"),
        (r"my (.*)", "Tell me more about your {0}."),
    ]
    cleaned = text.lower().strip(" .!?")
    for pattern, template in rules:
        m = re.fullmatch(pattern, cleaned)
        if m:
            reflected = " ".join(swap.get(w, w) for w in m.group(1).split())
            return template.format(reflected)
    return "Please go on."
