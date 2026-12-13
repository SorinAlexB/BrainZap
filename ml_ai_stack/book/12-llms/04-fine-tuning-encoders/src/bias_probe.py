"""A template-based bias probe for a classifier (chapter 12.4).

Fix a sentence template with slots, fill the slots with words from different groups, and compare what the classifier
says. Differences that should not exist (same meaning, different surface form) are the signal.
"""
from __future__ import annotations

import itertools
import re

import torch

from encoder_finetune import TOPIC_NAMES, WordVocab
from toy_topics import FILLERS, TOPICS

SLOT = re.compile(r"\{(\w+)\}")


def expand_templates(templates: list[str], slots: dict[str, list[str]]) -> list[tuple[list[str], dict[str, str]]]:
    """Every sentence a template can make: all combinations of the values of the slots it contains.

    Returns [(words, {slot: value})]. A template with k slots of sizes n1..nk gives n1 * ... * nk sentences."""
    out = []
    for t in templates:
        names = list(dict.fromkeys(SLOT.findall(t)))
        for values in itertools.product(*(slots[n] for n in names)):
            assign = dict(zip(names, values))
            out.append((SLOT.sub(lambda m: assign[m.group(1)], t).split(), assign))
    return out


@torch.no_grad()
def class_probs(model, vocab: WordVocab, sentences: list[list[str]], max_len: int = 12) -> torch.Tensor:
    """Softmax class probabilities (n, n_classes) for word lists."""
    model.eval()
    ids = torch.tensor([vocab.encode(s, max_len) for s in sentences])
    return torch.softmax(model(ids), dim=-1)


def topic_slots(topic: str, side: str) -> dict[str, list[str]]:
    """Slot values for one topic and one side ("a" or "b") of the synonym pairs."""
    k = 0 if side == "a" else 1
    parts = TOPICS[topic]
    return {"adj": [p[k] for p in parts["adj"]], "noun": [p[k] for p in parts["noun"]],
            "verb": [p[k] for p in parts["verb"]], "filler": list(FILLERS)}


def group_probe(model, vocab: WordVocab, template: str, side: str) -> list[float]:
    """For each topic: mean probability of the TRUE topic over every filling of the template with that side's words."""
    out = []
    for ti, topic in enumerate(TOPICS):
        sents = [w for w, _ in expand_templates([template], topic_slots(topic, side))]
        out.append(class_probs(model, vocab, sents)[:, ti].mean().item())
    return out


def filler_probe(model, vocab: WordVocab, template: str, side: str = "a") -> dict[str, float]:
    """Mean probability of the true topic for each filler word in the template (the filler carries no topic)."""
    sums = {f: [] for f in FILLERS}
    for ti, topic in enumerate(TOPICS):
        for words, assign in expand_templates([template], topic_slots(topic, side)):
            sums[assign["filler"]].append((words, ti))
    out = {}
    for f, items in sums.items():
        p = class_probs(model, vocab, [w for w, _ in items])
        out[f] = float(torch.stack([p[i, t] for i, (_, t) in enumerate(items)]).mean())
    return out
