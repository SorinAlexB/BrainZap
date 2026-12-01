"""Annotation quality and turning application logs into training data (chapter 12.24, Step 9)."""
from __future__ import annotations

import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

_EVAL = Path(__file__).resolve().parents[2] / "19-evaluating-llms" / "src"
_GUARD = Path(__file__).resolve().parents[3] / "13-llm-and-agent-engineering" / "12-guardrails" / "src"
for _p in (_EVAL, _GUARD):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
from guardrails import mask_pii  # noqa: E402
from judge_bias import cohen_kappa  # noqa: E402


def simulate_labels(truth: list[int], accuracies: list[float], ambiguous_share: float, seed: int = 0
                    ) -> tuple[list[list[int]], list[bool]]:
    """Binary labels from annotators who are right with probability accuracies[i] on a clear item and guess a fair coin
    on an ambiguous one (a share `ambiguous_share` of items are ambiguous: the guidelines do not settle them).
    Returns the labels per annotator and which items were ambiguous."""
    rng = random.Random(seed)
    amb = [rng.random() < ambiguous_share for _ in truth]
    labels = []
    for acc in accuracies:
        row = []
        for t, a in zip(truth, amb):
            if a:
                row.append(rng.randint(0, 1))
            else:
                row.append(t if rng.random() < acc else 1 - t)
        labels.append(row)
    return labels, amb


def pairwise_kappa(labels: list[list[int]]) -> dict[tuple[int, int], float]:
    return {(i, j): cohen_kappa(labels[i], labels[j]) for i, j in combinations(range(len(labels)), 2)}


def majority_vote(labels: list[list[int]]) -> list[int]:
    """Per item, the label most annotators gave (ties to 1: use an odd number of annotators)."""
    return [int(sum(col) * 2 >= len(col)) for col in zip(*labels)]


def accuracy_against(truth: list[int], pred: list[int]) -> float:
    return sum(t == p for t, p in zip(truth, pred)) / len(truth)


def logs_to_data(logs: list[dict]) -> dict[str, list]:
    """Turn application logs into training data. Each log has prompt, response, rating (+1, -1 or None) and
    edit (the user's corrected response or None). Rules: a thumbs-up response becomes an SFT example; a user edit
    becomes an SFT example and a preference pair (the edit preferred over the original); a thumbs-down without an
    edit goes to a review queue rather than into training; an unrated response is left out. Personal data is masked
    before anything is stored."""
    out: dict[str, list] = {"sft": [], "preference": [], "review": [], "skipped": []}
    for log in logs:
        prompt, _ = mask_pii(log["prompt"])
        response, _ = mask_pii(log["response"])
        edit = mask_pii(log["edit"])[0] if log.get("edit") else None
        if edit:
            out["sft"].append((prompt, edit))
            out["preference"].append({"prompt": prompt, "chosen": edit, "rejected": response})
        elif log.get("rating") == 1:
            out["sft"].append((prompt, response))
        elif log.get("rating") == -1:
            out["review"].append((prompt, response))
        else:
            out["skipped"].append((prompt, response))
    return out


def make_logs(n: int = 200, seed: int = 0) -> list[dict]:
    """Synthetic logs: 15% thumbs-up, 10% thumbs-down, 8% edits, the rest unrated; some prompts contain an email."""
    rng = random.Random(seed)
    logs = []
    for i in range(n):
        r = rng.random()
        prompt = f"Summarise ticket {i}" + (f" from user{i}@example.com" if rng.random() < 0.1 else "")
        log = {"prompt": prompt, "response": f"summary {i}", "rating": None, "edit": None}
        if r < 0.15:
            log["rating"] = 1
        elif r < 0.25:
            log["rating"] = -1
        elif r < 0.33:
            log["edit"] = f"better summary {i}"
        logs.append(log)
    return logs


LINEAGE_FIELDS = ("source", "license", "generator", "date")


def lineage_gaps(records: list[dict]) -> Counter:
    """Count, per lineage field, the records that lack it (empty or missing): the data whose origin you cannot defend."""
    gaps: Counter = Counter()
    for r in records:
        for f in LINEAGE_FIELDS:
            if not r.get(f):
                gaps[f] += 1
    return gaps
