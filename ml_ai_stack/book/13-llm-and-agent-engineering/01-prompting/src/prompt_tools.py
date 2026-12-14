"""Prompt tools for chapter 13.1: a hill-climbing prompt search that counts its model calls, and versioned prompt
templates with a catalogue. The search is a tiny version of what prompt-optimisation tools do."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from prompting import LABELS, Message, evaluate, parse_strict

# Extra worked examples that are in neither DEV nor TEST (the four in prompting.EXAMPLES are the first four).
EXTRA_EXAMPLES = [
    ("I was charged for a plan I cancelled.", "billing"),
    ("The export button throws an error.", "technical"),
    ("Please change the email on my profile.", "account"),
    ("My order has not been delivered yet.", "shipping"),
]

PARAPHRASES = [
    "You are a support triage assistant. Classify the ticket into exactly one label: {labels}. Reply with only the label.",
    "You triage customer support tickets. Pick exactly one label: {labels}. Reply with only the label.",
    "Classify the customer ticket. Allowed labels: {labels}. Output only the label, nothing else.",
    "Read the ticket and assign one category. Categories: {labels}. Respond with only the label.",
    "Label this support ticket as {labels}. Write only the label.",
]


@dataclass(frozen=True)
class PromptConfig:
    """One point in the search space: which paraphrase, which order of the labels, which examples are included."""
    paraphrase: int = 0
    rotation: int = 0                       # the label list is rotated by this many places
    examples: tuple[int, ...] = ()          # indices into the pool of worked examples

    def neighbours(self, n_examples: int) -> list["PromptConfig"]:
        out = [PromptConfig(p, self.rotation, self.examples) for p in range(len(PARAPHRASES)) if p != self.paraphrase]
        out += [PromptConfig(self.paraphrase, r, self.examples) for r in range(len(LABELS)) if r != self.rotation]
        for i in range(n_examples):
            ex = tuple(sorted(set(self.examples) ^ {i}))
            out.append(PromptConfig(self.paraphrase, self.rotation, ex))
        return out


def build_messages(cfg: PromptConfig, ticket: str, pool: list[tuple[str, str]]) -> list[Message]:
    labels = list(LABELS[cfg.rotation:]) + list(LABELS[:cfg.rotation])
    system = PARAPHRASES[cfg.paraphrase].format(labels=", ".join(labels))
    msgs: list[Message] = [{"role": "system", "content": system}]
    for i in cfg.examples:
        msgs += [{"role": "user", "content": f"<ticket>{pool[i][0]}</ticket>"}, {"role": "assistant", "content": pool[i][1]}]
    return msgs + [{"role": "user", "content": f"<ticket>{ticket}</ticket>"}]


@dataclass
class SearchResult:
    best: PromptConfig
    dev_accuracy: float
    start_dev_accuracy: float
    model_calls: int
    steps: int
    history: list[float] = field(default_factory=list)


def hill_climb(model, dev, pool, budget_calls: int, start: PromptConfig | None = None) -> SearchResult:
    """Greedy search: at each step score every one-change neighbour on the dev set and move to the best if it is strictly
    better. Every dev evaluation costs len(dev) model calls; the search stops at a local optimum or when the next step would
    exceed `budget_calls`. The test set is never touched here."""
    cur = start or PromptConfig()
    calls_before = model.calls
    cur_acc = evaluate(lambda t: build_messages(cur, t, pool), model, dev).accuracy
    start_acc, hist, steps = cur_acc, [cur_acc], 0
    while True:
        cands = cur.neighbours(len(pool))
        if (model.calls - calls_before) + len(cands) * len(dev) > budget_calls:
            break
        scored = [(evaluate(lambda t, c=c: build_messages(c, t, pool), model, dev).accuracy, c) for c in cands]
        best_acc, best = max(scored, key=lambda x: x[0])
        if best_acc <= cur_acc:
            break
        cur, cur_acc, steps = best, best_acc, steps + 1
        hist.append(cur_acc)
    return SearchResult(cur, cur_acc, start_acc, model.calls - calls_before, steps, hist)


# ---------------------------------------------------------------- versioned prompt templates

@dataclass(frozen=True)
class PromptTemplate:
    """A prompt that can be named, versioned, found again and checked. The version is a hash of everything that
    changes behaviour: the text, the output schema and the model it was written for."""
    name: str
    text: str
    model: str
    output_schema: str
    created: str

    @property
    def version(self) -> str:
        payload = json.dumps({"text": self.text, "model": self.model, "schema": self.output_schema}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:8]

    def render(self, **values: str) -> str:
        return self.text.format(**values)


class PromptCatalogue:
    def __init__(self) -> None:
        self._items: dict[str, list[PromptTemplate]] = {}

    def register(self, t: PromptTemplate) -> str:
        versions = self._items.setdefault(t.name, [])
        if all(v.version != t.version for v in versions):
            versions.append(t)
        return t.version

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        versions = self._items[name]
        if version is None:
            return versions[-1]
        return next(v for v in versions if v.version == version)

    def versions(self, name: str) -> list[str]:
        return [v.version for v in self._items[name]]
