"""Data audits and counterfactual tests for text (chapter 16.2, Steps 7 and 8). All data are synthetic; the
"identity terms" are invented placeholders (id0 ... id3), not real groups."""
from __future__ import annotations

import numpy as np
import pandas as pd

IDENTITY = ["id0", "id1", "id2", "id3"]
TOXIC_WORDS = [f"bad{i}" for i in range(8)]
NEUTRAL_WORDS = [f"w{i}" for i in range(60)]
PLACEHOLDER = "idX"
VOCAB = TOXIC_WORDS + NEUTRAL_WORDS + IDENTITY + [PLACEHOLDER]
_INDEX = {t: i for i, t in enumerate(VOCAB)}


def slice_audit(df: pd.DataFrame, group: str, label: str, split: str, min_count: int = 30, max_gap: float = 0.15):
    """Count and label rate of every group in every split. A slice is flagged when it has fewer than `min_count`
    rows ("few rows") or its label rate differs from the split's overall rate by more than `max_gap` ("rate gap")."""
    rows = []
    for sp, part in df.groupby(split):
        overall = part[label].mean()
        for g, sub in part.groupby(group):
            flags = []
            if len(sub) < min_count:
                flags.append("few rows")
            if abs(sub[label].mean() - overall) > max_gap:
                flags.append("rate gap")
            rows.append({"split": sp, "group": g, "n": len(sub), "label_rate": float(sub[label].mean()),
                         "overall_rate": float(overall), "flags": ", ".join(flags)})
    return pd.DataFrame(rows)


def make_comments(n: int, seed: int, identity_toxic_rate: float = 0.35):
    """Short comments as token lists. Toxic comments contain several 'bad' words. Identity terms are unrelated to
    toxicity in truth, but in this sample id0 appears in `identity_toxic_rate` of toxic comments and only in 3% of
    others (it is mentioned in toxic comments more often than in civil ones), while id1-id3 appear at 5% in both."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    comments = []
    for i in range(n):
        toks = list(rng.choice(NEUTRAL_WORDS, int(rng.integers(5, 12))))
        if y[i]:
            toks += list(rng.choice(TOXIC_WORDS, int(rng.integers(1, 4))))
            if rng.random() < 0.15:                      # a share of toxic comments carry no visible bad word
                toks = [t for t in toks if t not in TOXIC_WORDS]
        elif rng.random() < 0.04:                        # a few civil comments quote a bad word
            toks.append(str(rng.choice(TOXIC_WORDS)))
        if rng.random() < (identity_toxic_rate if y[i] else 0.03):
            toks.append("id0")
        for t in IDENTITY[1:]:
            if rng.random() < 0.05:
                toks.append(t)
        rng.shuffle(toks)
        comments.append([str(t) for t in toks])
    return comments, y


def bag(comments) -> np.ndarray:
    """Multi-hot over VOCAB."""
    X = np.zeros((len(comments), len(VOCAB)))
    for i, c in enumerate(comments):
        for t in c:
            X[i, _INDEX[t]] = 1.0
    return X


def swap_term(comment, old: str, new: str):
    return [new if t == old else t for t in comment]


def counterfactual_gap(predict_proba, comments, terms=IDENTITY) -> float:
    """Mean absolute change in the predicted probability when the identity term in a comment is replaced by each of
    the other terms. Only comments that contain exactly one identity term are used."""
    diffs = []
    for term in terms:
        rows = [c for c in comments if sum(t in terms for t in c) == 1 and term in c]
        if not rows:
            continue
        base = predict_proba(bag(rows))
        for other in terms:
            if other != term:
                diffs.append(np.abs(predict_proba(bag([swap_term(c, term, other) for c in rows])) - base))
    return float(np.mean(np.concatenate(diffs)))


def ablate_identity(comments, terms=IDENTITY, placeholder: str = PLACEHOLDER):
    """Replace every identity term by one shared placeholder."""
    return [[placeholder if t in terms else t for t in c] for c in comments]


def augment_with_swaps(comments, y, terms=IDENTITY):
    """Add, for each comment with exactly one identity term, one copy per other term, with the same label."""
    out_c, out_y = list(comments), list(y)
    for c, label in zip(comments, y):
        present = [t for t in c if t in terms]
        if len(present) == 1:
            for other in terms:
                if other != present[0]:
                    out_c.append(swap_term(c, present[0], other))
                    out_y.append(label)
    return out_c, np.array(out_y)


def apply_label_policy(labels, disallowed: set, neutral: str):
    """Post-process predicted labels: any label on the disallowed list is replaced by the neutral one."""
    return [neutral if l in disallowed else l for l in labels]
