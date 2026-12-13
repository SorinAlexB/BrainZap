import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import fairness_text as ft
from fairness_solutions import slice_audit_pairs


def test_slice_audit_flags_the_planted_small_slice_and_rate_gap():
    rng = np.random.default_rng(0)
    rows = []
    for g, n, rate in [("a", 400, 0.3), ("b", 400, 0.3), ("c", 12, 0.3), ("d", 400, 0.8)]:
        for sp in ("train", "test"):
            rows.append(pd.DataFrame({"g": g, "y": (rng.random(n) < rate).astype(int), "sp": sp}))
    audit = ft.slice_audit(pd.concat(rows), "g", "y", "sp", min_count=30, max_gap=0.25)
    flags = audit.set_index(["split", "group"])["flags"]
    assert "few rows" in flags[("train", "c")] and "few rows" in flags[("test", "c")]
    assert "rate gap" in flags[("train", "d")]
    assert flags[("train", "a")] == ""


def test_slice_audit_counts_and_rates_by_hand():
    df = pd.DataFrame({"g": ["a", "a", "b"], "y": [1, 0, 1], "sp": ["train"] * 3})
    t = ft.slice_audit(df, "g", "y", "sp", min_count=2, max_gap=1.0).set_index("group")
    assert t.loc["a", "n"] == 2 and t.loc["a", "label_rate"] == 0.5 and t.loc["b", "flags"] == "few rows"


def test_swap_and_ablation_and_policy():
    assert ft.swap_term(["w0", "id0"], "id0", "id2") == ["w0", "id2"]
    assert ft.ablate_identity([["id1", "w1", "id3"]]) == [[ft.PLACEHOLDER, "w1", ft.PLACEHOLDER]]
    assert ft.apply_label_policy(["a", "bad", "c"], {"bad"}, "other") == ["a", "other", "c"]
    assert ft.bag([["w0", "w0", "id1"]]).sum() == 2


def _fit(c, y):
    m = LogisticRegression(max_iter=2000).fit(ft.bag(c), y)
    return m, (lambda X: m.predict_proba(X)[:, 1])


def test_augmentation_cuts_the_swap_gap_by_at_least_half():
    tr_c, tr_y = ft.make_comments(4000, 0)
    te_c, _ = ft.make_comments(2000, 1, identity_toxic_rate=0.03)
    _, p0 = _fit(tr_c, tr_y)
    ac, ay = ft.augment_with_swaps(tr_c, tr_y)
    m1, p1 = _fit(ac, ay)
    g0, g1 = ft.counterfactual_gap(p0, te_c), ft.counterfactual_gap(p1, te_c)
    assert g0 > 0.08 and g1 < g0 / 2
    te_c2, te_y2 = ft.make_comments(2000, 1, identity_toxic_rate=0.03)
    assert m1.score(ft.bag(te_c2), te_y2) > 0.88


def test_augment_adds_three_copies_per_single_term_comment():
    c, y = [["w0", "id0"], ["w1"], ["w2", "id1", "id2"]], [1, 0, 1]
    ac, ay = ft.augment_with_swaps(c, y)
    assert len(ac) == 3 + 3 and list(ay[3:]) == [1, 1, 1]


def test_exercise_solutions():
    df = pd.DataFrame({"g": ["a", "b"] * 2, "y": [1, 1, 1, 0], "sp": ["train", "train", "test", "test"]})
    out = slice_audit_pairs(df, "g", "y", "sp").set_index("g")
    assert not out.loc["a", "flag"] and out.loc["b", "flag"]
