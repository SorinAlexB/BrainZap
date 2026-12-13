"""Defining a credit label ("bad") inside a fixed outcome window, and a two-stage funnel (chapter 15.14, step 4)."""
from __future__ import annotations

import numpy as np


def make_loans(n: int = 20_000, months: int = 36, bad_rate: float = 0.08, seed: int = 0):
    """Loans originated uniformly over `months`; a share `bad_rate` eventually goes 90+ days past due, with the delay
    from origination to that event (in months) drawn from a gamma distribution (mean 9 months, long right tail)."""
    r = np.random.default_rng(seed)
    origination = r.uniform(0, months, n)
    ever_bad = r.random(n) < bad_rate
    months_to_bad = r.gamma(shape=4.0, scale=2.25, size=n)
    return origination, ever_bad, months_to_bad


def window_label_stats(origination, ever_bad, months_to_bad, today: float, window: float) -> dict[str, float]:
    """With the label 'bad = 90+ DPD within `window` months of origination', only loans at least `window` months old have a
    final label. Returns how many are labelled, the bad rate among them, and the share of ALL eventual bads that a
    window this short would call good (the fidelity cost of a short window)."""
    age = today - origination
    labelled = age >= window
    bad_in_window = ever_bad & (months_to_bad <= window)
    missed = (ever_bad & ~(months_to_bad <= window))
    return {"labelled_loans": int(labelled.sum()),
            "bad_rate_labelled": float(bad_in_window[labelled].mean()),
            "eventual_bads_missed": float(missed[labelled].sum() / max(ever_bad[labelled].sum(), 1))}


def funnel(prescreen: np.ndarray, underwriting: np.ndarray, is_bad: np.ndarray, keep_share: float, approve_share: float):
    """Two stages. Stage 1 (cheap score, available for every applicant) keeps the best `keep_share`; stage 2 (the costly full
    underwriting score) approves the best `approve_share` of the whole applicant pool among the kept. Returns the bad rate
    among approvals and the share of applicants that needed the costly stage."""
    n = len(is_bad)
    kept = np.argsort(prescreen)[: int(keep_share * n)]          # lower score = lower risk
    n_app = int(approve_share * n)
    approved = kept[np.argsort(underwriting[kept])[:n_app]]
    return {"bad_rate_approved": float(is_bad[approved].mean()), "underwritten_share": keep_share}
