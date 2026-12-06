"""Solutions to the exercises of chapter 15.14. Written answers are in the docstrings."""
from __future__ import annotations

import math

import numpy as np

from ml_sysdesign import capacity_plan, window_positive_rate


def expected_cost_threshold(c_fp: float, c_fn: float) -> float:
    """Exercise 1: the probability above which flagging has lower expected cost.

    Flag when p * c_fn > (1 - p) * c_fp, i.e. p > c_fp / (c_fp + c_fn). With c_fp = 5 and
    c_fn = 200 this is 5 / 205 = 0.0244. Doubling c_fn lowers the threshold (flag more),
    doubling c_fp raises it. The rule is only right for calibrated probabilities.
    """
    return c_fp / (c_fp + c_fn)


def window_needed(true_rate: float, mean_delay_days: float, target_share: float) -> float:
    """Exercise 2: the smallest window W (days) whose labelled share of positives reaches
    `target_share`, found by bisection on window_positive_rate / true_rate.

    The share 1 - (d/W)(1 - e^(-W/d)) rises with W, from 0 toward 1. For d = 10 and a target of
    90%, W is about 100 days: waiting for labels costs months of freshness when delays are long.
    """
    lo, hi = 1e-6, 1e6
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if window_positive_rate(true_rate, mean_delay_days, mid) / true_rate < target_share:
            lo = mid
        else:
            hi = mid
    return hi


def servers_for_peak(daily_requests: float, peak_factor: float, service_time_s: float,
                     cores: int, utilisation: float) -> int:
    """Exercise 3: server count, using capacity_plan.

    A service handling 50M requests a day, peak factor 4, 25 ms per request, 4 cores, 50%
    utilisation: average 578.7 QPS, peak 2,315 QPS, 57.9 requests in flight, 2 usable per
    server, so 29 servers. If the target utilisation were 80% the count would fall to 19,
    but with less room for bursts and slow requests (15.11).
    """
    return int(capacity_plan(daily_requests, peak_factor, service_time_s, cores, utilisation)["servers"])


def two_stage_cost_ratio(n_items: int, n_candidates: int, retrieval_cost: float = 1.0,
                         ranker_cost: float = 50.0) -> float:
    """Exercise 4: cost of the funnel divided by the cost of ranking everything.

    Funnel: n_items cheap dot products plus n_candidates ranker calls; exhaustive: n_items ranker
    calls. For 20,000 items, 1,000 candidates and a ranker 50 times dearer than a dot product the
    ratio is (20000 + 50000) / (1,000,000) = 0.07: 14 times cheaper in this model.
    """
    funnel = n_items * retrieval_cost + n_candidates * ranker_cost
    return funnel / (n_items * ranker_cost)


def exploration_share_needed(n_new: int, rounds: int, slots: int, p_seen_at_least: float = 0.95) -> float:
    """Exercise 5: smallest epsilon so that each specific new item is shown at least once with
    probability `p_seen_at_least`. Each slot picks a given new item with probability
    epsilon / n_new, so P(shown at least once) = 1 - (1 - epsilon / n_new) ** (rounds * slots).
    Solving (and using n_new * (1 - (1 - p)^(1/n)) as the exact form of epsilon): for 100 new
    items, 1,000 rounds and 5 slots, 95% needs epsilon of about 0.06. One show is still far too
    little to estimate a click rate of a few percent, so the real need is larger.
    """
    n = rounds * slots
    return n_new * (1.0 - (1.0 - p_seen_at_least) ** (1.0 / n))


def parity_report(offline: np.ndarray, online: np.ndarray, tol: float = 1e-9) -> dict[str, float]:
    """Exercise 6: summarise a feature parity check: share of rows that differ, and the mean
    and max absolute difference on those rows. A parity check that only reports one number
    hides whether a few rows are very wrong or all rows are slightly off."""
    offline, online = np.asarray(offline, float), np.asarray(online, float)
    diff = np.abs(offline - online)
    bad = diff > tol
    return {"share_different": float(bad.mean()),
            "mean_abs_diff": float(diff[bad].mean()) if bad.any() else 0.0,
            "max_abs_diff": float(diff.max()) if len(diff) else 0.0}


# ---------------------------------------------------------------- exercises 7-9 (steps 4 and 8)
from credit_labels import make_loans, window_label_stats  # noqa: E402
from tenant_fleet import holdout_score, run_switching  # noqa: E402


def shortest_window(max_missed: float = 0.10, min_labelled: int = 8000, today: float = 36.0):
    """Exercise 7. The shortest whole-month window with at most `max_missed` of eventual bads called good and at least
    `min_labelled` labelled loans, or None. Missed share falls with the window and labelled loans fall too, so the
    answer is the first window that meets the first condition if the second still holds. With the chapter's
    simulation the answer is 16 months. If none existed, evaluate later (a larger `today`) or collect more loans."""
    orig, bad, mtb = make_loans()
    for w in range(1, 31):
        s = window_label_stats(orig, bad, mtb, today, w)
        if s["eventual_bads_missed"] <= max_missed and s["labelled_loans"] >= min_labelled:
            return w
    return None


def frozen_but_stale(fleet, holdouts: dict, floor: float) -> list[str]:
    """Exercise 8. Frozen tenants whose current model scores below `floor` on their latest holdout. Report them, do not
    retrain: freezing is the client's decision (a human-in-command switch), so the system's job is to tell them the model is
    stale, not to override the control."""
    return [tid for tid, r in fleet.t.items()
            if r["state"] == "freeze" and r["topk"] is not None and holdout_score(r["topk"], holdouts[tid]) < floor]


def discount_table(gammas, seeds: int = 10):
    """Exercise 9. (gamma, share on the best arm after the switch, share on the best arm in a stable world).
    A stable world is simulated by a switch time beyond the horizon, so `after` is then the share over the last 3,000
    steps measured from step 1,000 with no change. Lower gamma recovers faster but wastes pulls when nothing changes;
    for one change a year a value near 0.999 is a reasonable compromise."""
    rows = []
    for g in gammas:
        sw = np.mean([run_switching(g, 4000, 1000, s)["share_best_after_switch"] for s in range(seeds)])
        st = np.mean([_stable_share(g, s) for s in range(seeds)])
        rows.append((g, float(sw), float(st)))
    return rows


def _stable_share(gamma: float, seed: int, steps: int = 4000) -> float:
    from tenant_fleet import DiscountedThompson
    r = np.random.default_rng(seed + 1)
    b = DiscountedThompson(2, gamma, seed)
    hits = 0
    for t in range(steps):
        arm = b.choose()
        b.update(arm, int(r.random() < (0.10, 0.05)[arm]))
        hits += (arm == 0) and t >= 1000
    return hits / (steps - 1000)
