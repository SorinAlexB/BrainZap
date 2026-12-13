"""Edit-distance similarity and lexical metrics against a known quality (chapter 12.19, Step 7b)."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Sequence

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[2] / "03-encoder-models-bert" / "src",
           _HERE.parents[3] / "01-cs-foundations" / "09-dynamic-programming" / "src"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from dynprog import edit_distance  # noqa: E402  (chapter 1.9)
from toy_topics import SYNONYM, TOPIC_NAMES, TOPICS, WORD_TOPIC, sentence  # noqa: E402

from text_overlap_metrics import bleu, rouge_l, rouge_n  # noqa: E402

POS = {w: pos for t in TOPICS.values() for pos, pairs in t.items() for pair in pairs for w in pair}


def edit_similarity(a: Sequence, b: Sequence) -> float:
    """1 - edit distance / length of the longer sequence: 1 for equal sequences, 0 when nothing is shared."""
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - edit_distance(a, b) / longest


def fuzzy_match(prediction: str, gold: str, threshold: float = 0.8) -> bool:
    """Accept a prediction whose character-level edit similarity to the gold answer reaches the threshold."""
    return edit_similarity(prediction.strip().lower(), gold.strip().lower()) >= threshold


def other_topic_word(word: str, rng: random.Random) -> str:
    """A content word of the same part of speech from a different topic: it changes the meaning."""
    topic = WORD_TOPIC[word]
    pool = [w for t in TOPICS if t != topic for pair in TOPICS[t][POS[word]] for w in pair]
    return rng.choice(pool)


def make_candidate(ref: Sequence[str], rng: random.Random, p_syn: float, p_wrong: float) -> tuple[list[str], float]:
    """Edit each content word: swap in its synonym (meaning kept), a word of another topic (meaning lost) or
    keep it. Returns the candidate and its meaning quality, the share of content words whose meaning survived."""
    out, kept, content = [], 0, 0
    for w in ref:
        if w not in SYNONYM:
            out.append(w)
            continue
        content += 1
        r = rng.random()
        if r < p_wrong:
            out.append(other_topic_word(w, rng))
        else:
            kept += 1
            out.append(SYNONYM[w] if r < p_wrong + p_syn else w)
    return out, kept / content


def metric_scores(cand: Sequence[str], ref: Sequence[str]) -> dict[str, float]:
    return {"BLEU (smoothed)": bleu(cand, [ref], smooth=True), "ROUGE-1 F": rouge_n(cand, ref, 1)["f"],
            "ROUGE-L F": rouge_l(cand, ref)["f"], "word edit similarity": edit_similarity(cand, ref),
            "char edit similarity": edit_similarity(" ".join(cand), " ".join(ref))}


def rank_correlations(n_refs: int = 60, per_ref: int = 8, seed: int = 0) -> dict[str, float]:
    """Mean per-reference Spearman correlation between each metric and the meaning quality of 8 candidates
    whose edits are drawn at random (synonym and wrong-word rates vary from candidate to candidate)."""
    rng = random.Random(seed)
    rows: dict[str, list[float]] = {}
    for _ in range(n_refs):
        ref = sentence(rng, rng.choice(TOPIC_NAMES), side="a")
        cands = [make_candidate(ref, rng, rng.random(), rng.random() * 0.6) for _ in range(per_ref)]
        quality = [q for _, q in cands]
        if len(set(quality)) < 2:
            continue
        scores = [metric_scores(c, ref) for c, _ in cands]
        for name in scores[0]:
            vals = [s[name] for s in scores]
            if len(set(vals)) > 1:
                rows.setdefault(name, []).append(float(spearmanr(vals, quality)[0]))
    return {k: float(np.mean(v)) for k, v in rows.items()}
