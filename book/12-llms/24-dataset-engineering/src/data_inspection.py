"""Inspecting an instruction dataset: planted problems and the checks that find them (chapter 12.24, Step 2).

A row is a dict with the fields id, task, input, prompt, response, source and annotator. The response should be
TASKS[task](input) from chapter 12.12; the generator below breaks that in known ways, so every check can be tested
against the ground truth of what was planted.
"""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

_SFT = Path(__file__).resolve().parents[2] / "12-instruction-tuning" / "src"
if str(_SFT) not in sys.path:
    sys.path.append(str(_SFT))
from sft import LETTERS, TASKS  # noqa: E402

SPECIAL_TOKENS = ("<|im_end|>", "<|endoftext|>", "<s>", "</s>", "[INST]")
PHRASINGS = {
    "reverse": ["Reverse the string {x}.", "Write {x} backwards.", "What do you get by reversing {x}?"],
    "upper": ["Convert {x} to capital letters.", "Uppercase this: {x}", "Give {x} in upper case."],
    "sort": ["Sort the letters of {x} alphabetically.", "Put the characters of {x} in alphabetical order.", "Alphabetise {x}."],
    "first": ["What is the first letter of {x}?", "Return only the first character of {x}.", "Give the initial letter of {x}."],
}
SOURCES = ("forum", "docs", "synthetic")
ANNOTATORS = ("ann_a", "ann_b", "ann_c")


def make_raw_set(n: int = 300, seed: int = 0, n_dup: int = 10, n_leak: int = 8, n_empty: int = 6, n_long: int = 5,
                 bad_annotator: str = "ann_c", bad_rate: float = 0.4) -> tuple[list[dict], dict[str, set[int]]]:
    """n rows plus the ids of every planted problem, by kind: duplicate (the second copy), leak (a special token in
    the response), empty (a blank response), long (a response far longer than the rest) and wrong (annotator
    bad_annotator answered incorrectly in a share bad_rate of their rows)."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        task = rng.choice(sorted(TASKS))
        x = "".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 8)))
        rows.append({"id": i, "task": task, "input": x, "prompt": rng.choice(PHRASINGS[task]).format(x=x),
                     "response": TASKS[task](x), "source": rng.choice(SOURCES), "annotator": rng.choice(ANNOTATORS)})
    planted: dict[str, set[int]] = {"duplicate": set(), "leak": set(), "empty": set(), "long": set(), "wrong": set()}
    for r in rows:                                                        # wrong answers first, on the bad annotator
        if r["annotator"] == bad_annotator and rng.random() < bad_rate:
            wrong = TASKS[rng.choice([t for t in sorted(TASKS) if TASKS[t](r["input"]) != r["response"]] or ["first"])](r["input"])
            if wrong != r["response"]:
                r["response"] = wrong
                planted["wrong"].add(r["id"])
    free = [r for r in rows if r["id"] not in planted["wrong"]]
    rng.shuffle(free)
    take = lambda k: [free.pop() for _ in range(k)]                      # noqa: E731
    for r in take(n_leak):
        r["response"] += " " + rng.choice(SPECIAL_TOKENS)
        planted["leak"].add(r["id"])
    for r in take(n_empty):
        r["response"] = rng.choice(["", " ", "\n"])
        planted["empty"].add(r["id"])
    for r in take(n_long):
        r["response"] = (r["response"] + " ") * 30
        planted["long"].add(r["id"])
    clean = [r for r in rows if not any(r["id"] in ids for ids in planted.values())]
    for r in take(n_dup):                                                # copy an earlier, unaffected row
        src = rng.choice([q for q in clean if q["id"] < r["id"]] or [clean[0]])
        r.update({k: src[k] for k in ("task", "input", "prompt", "response")})
        for ids in planted.values():
            ids.discard(r["id"])
        planted["duplicate"].add(r["id"])
    return rows, planted


def length_histogram(lengths: list[int], edges: list[int]) -> list[int]:
    """Counts in [edges[i], edges[i+1]) with an open last bin."""
    counts = [0] * len(edges)
    for n in lengths:
        for i in range(len(edges) - 1, -1, -1):
            if n >= edges[i]:
                counts[i] += 1
                break
    return counts


def special_token_leaks(rows: list[dict]) -> set[int]:
    return {r["id"] for r in rows if any(t in r["prompt"] or t in r["response"] for t in SPECIAL_TOKENS)}


def empty_responses(rows: list[dict]) -> set[int]:
    return {r["id"] for r in rows if not r["response"].strip()}


def outliers_by_length(rows: list[dict], factor: float = 5.0) -> set[int]:
    """Responses longer than `factor` times the median response length (median of the non-empty ones)."""
    lengths = sorted(len(r["response"]) for r in rows if r["response"].strip())
    med = lengths[len(lengths) // 2]
    return {r["id"] for r in rows if len(r["response"]) > factor * max(med, 1)}


def exact_duplicates(rows: list[dict]) -> set[int]:
    """Ids of every row after the first that repeats an earlier (prompt, response) pair exactly."""
    seen, dup = set(), set()
    for r in rows:
        key = (r["prompt"], r["response"])
        if key in seen:
            dup.add(r["id"])
        seen.add(key)
    return dup


def wrong_by_verification(rows: list[dict]) -> set[int]:
    """Rows whose response differs from what the task function gives (a check that is only possible for tasks
    with a known answer; for open-ended data it is replaced by a judge or by human review)."""
    return {r["id"] for r in rows if r["response"].strip() and "<" not in r["response"] and " " not in r["response"].strip()
            and r["response"] != TASKS[r["task"]](r["input"])}


def error_rate_by(rows: list[dict], key: str, bad_ids: set[int]) -> dict[str, float]:
    """Share of rows flagged in bad_ids, grouped by a field such as annotator or source."""
    tot, bad = Counter(), Counter()
    for r in rows:
        tot[r[key]] += 1
        bad[r[key]] += r["id"] in bad_ids
    return {k: bad[k] / tot[k] for k in sorted(tot)}


def find_problems(rows: list[dict]) -> dict[str, set[int]]:
    return {"duplicate": exact_duplicates(rows), "leak": special_token_leaks(rows), "empty": empty_responses(rows),
            "long": outliers_by_length(rows), "wrong": wrong_by_verification(rows)}
