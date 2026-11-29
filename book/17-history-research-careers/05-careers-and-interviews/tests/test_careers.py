import math
import random
from collections import Counter

import duckdb
import numpy as np
import pytest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from careers_map import (PORTFOLIO_ITEMS, ROLES, PortfolioProject, load_chapters,
                         portfolio_gaps, study_plan, validate_roles)
from careers_solutions import (MedianStream, ab_power, rank_roles, weighted_reservoir)
from interview_problems import (SECOND_HIGHEST_SQL, ab_sample_size, expected_tosses,
                                reservoir_sample, top_k_frequent)


# --- careers map ---------------------------------------------------------------------

def test_roadmap_loads_and_roles_are_valid():
    ch = load_chapters()
    assert len(ch) >= 18 and "06-classical-ml" in ch
    assert validate_roles(ch) == []


def test_study_plan_orders_by_book_and_reviews_completed_parts():
    ch = load_chapters()
    plan = study_plan("machine learning engineer", {"01-cs-foundations"}, ch)
    assert plan[:3] == ["06-classical-ml", "08-deep-learning-core", "14-ml-production"]
    assert "01-cs-foundations/10-software-engineering-for-ml" in plan
    assert study_plan("data analyst", set(ch), ch)[0].startswith("01-cs-foundations/")


def test_portfolio_gaps():
    p = PortfolioProject("churn", {"problem_statement", "baseline", "tests"})
    gaps = portfolio_gaps(p)
    assert "baseline" not in gaps and "variance_reported" in gaps
    assert len(gaps) == len(PORTFOLIO_ITEMS) - 3
    assert portfolio_gaps(PortfolioProject("full", set(PORTFOLIO_ITEMS))) == []
    with pytest.raises(ValueError):
        portfolio_gaps(PortfolioProject("bad", {"nonsense"}))


def test_rank_roles():
    ranked = rank_roles({"03-probability-and-statistics", "05-data-science", "01-cs-foundations"})
    assert ranked[0] == ("data analyst", 1.0)
    assert {n for n, _ in ranked} == set(ROLES)


# --- interview problems --------------------------------------------------------------

def test_top_k_frequent_matches_counter():
    rng = random.Random(0)
    items = [rng.choice("abcdefghij") for _ in range(500)]
    for k in (1, 3, 10, 20):
        assert top_k_frequent(items, k) == [x for x, _ in Counter(items).most_common(k)]
    assert top_k_frequent([], 3) == []


def test_reservoir_sample_is_uniform():
    rng = np.random.default_rng(0)
    n, k, trials = 10, 3, 20000
    counts = Counter()
    for _ in range(trials):
        counts.update(reservoir_sample(range(n), k, rng))
    freqs = np.array([counts[i] for i in range(n)]) / trials
    assert np.abs(freqs - k / n).max() < 0.015
    assert sorted(reservoir_sample(range(2), 5, rng)) == [0, 1]


def test_drawing_j_from_zero_to_k_over_represents_late_items():
    # The classic mistake: j in 0..k instead of 0..i. Each new item then enters
    # with fixed probability k/(k+1), so late items are over-represented.
    def wrong(stream, k, rng):
        res = []
        for i, x in enumerate(stream):
            if i < k:
                res.append(x)
            else:
                j = int(rng.integers(0, k + 1))
                if j < k:
                    res[j] = x
        return res

    rng = np.random.default_rng(0)
    n, k, trials = 10, 3, 20000
    counts = Counter()
    for _ in range(trials):
        counts.update(wrong(range(n), k, rng))
    freqs = np.array([counts[i] for i in range(n)]) / trials
    assert freqs[0] < 0.2 and freqs[-1] > 0.6
    assert freqs[-1] > 4 * freqs[0]
    # last item enters with probability k/(k+1) exactly
    assert abs(freqs[-1] - k / (k + 1)) < 0.015


def test_ab_sample_size_known_values_and_scaling():
    assert ab_sample_size(0.10, 0.02) == 3841
    assert ab_sample_size(0.10, 0.01) == pytest.approx(4 * ab_sample_size(0.10, 0.02), rel=0.04)
    es = proportion_effectsize(0.12, 0.10)
    ref = NormalIndPower().solve_power(effect_size=es, alpha=0.05, power=0.8)
    assert ab_sample_size(0.10, 0.02) == pytest.approx(ref, rel=0.01)
    with pytest.raises(ValueError):
        ab_sample_size(0.10, 0.0)


def test_ab_sample_size_achieves_requested_power_by_simulation():
    rng = np.random.default_rng(1)
    p1, p2 = 0.10, 0.12
    n = ab_sample_size(p1, p2 - p1)
    rejects = 0
    trials = 1500
    for _ in range(trials):
        x1, x2 = rng.binomial(n, p1), rng.binomial(n, p2)
        pooled = (x1 + x2) / (2 * n)
        z = (x2 / n - x1 / n) / math.sqrt(2 * pooled * (1 - pooled) / n)
        rejects += abs(z) > 1.96
    assert abs(rejects / trials - 0.8) < 0.04


def test_expected_tosses_known_values_and_simulation():
    assert expected_tosses("H") == pytest.approx(2.0)
    assert expected_tosses("HH") == pytest.approx(6.0)
    assert expected_tosses("HT") == pytest.approx(4.0)
    assert expected_tosses("HHH") == pytest.approx(14.0)
    rng = np.random.default_rng(0)
    for pat in ("HH", "HTH"):
        total = 0
        for _ in range(4000):
            seq = ""
            while not seq.endswith(pat):
                seq += "HT"[rng.integers(0, 2)]
            total += len(seq)
        assert total / 4000 == pytest.approx(expected_tosses(pat), rel=0.06)


def test_second_highest_sql():
    con = duckdb.connect()
    con.execute("CREATE TABLE employees(name VARCHAR, department VARCHAR, salary INTEGER)")
    con.execute("INSERT INTO employees VALUES ('a','x',100),('b','x',90),('c','x',90),('d','x',80),"
                "('e','y',70),('f','y',70),('g','y',60),('h','z',50)")
    assert con.execute(SECOND_HIGHEST_SQL).fetchall() == [("x", "b", 90), ("x", "c", 90), ("y", "g", 60)]


# --- exercise solutions --------------------------------------------------------------

def test_median_stream_matches_statistics():
    import statistics
    rng = random.Random(0)
    ms, seen = MedianStream(), []
    for _ in range(200):
        x = rng.randint(0, 50)
        ms.add(x)
        seen.append(x)
        assert ms.median() == pytest.approx(statistics.median(seen))
    with pytest.raises(ValueError):
        MedianStream().median()


def test_ab_power_inverts_sample_size():
    n = ab_sample_size(0.10, 0.02)
    assert 0.8 <= ab_power(n, 0.10, 0.12) < 0.802
    assert ab_power(n // 4, 0.10, 0.12) < 0.45
    assert ab_power(n, 0.10, 0.12) == pytest.approx(ab_power(n, 0.12, 0.10), abs=0.01)


def test_weighted_reservoir_k1_probability_proportional_to_weight():
    rng = np.random.default_rng(0)
    w = [1.0, 2.0, 7.0]
    counts = Counter(weighted_reservoir("abc", w, 1, rng)[0] for _ in range(20000))
    freqs = np.array([counts[c] for c in "abc"]) / 20000
    assert np.abs(freqs - np.array(w) / sum(w)).max() < 0.012
    out = weighted_reservoir(range(100), [1.0] * 100, 5, rng)
    assert len(out) == 5 and len(set(out)) == 5
    with pytest.raises(ValueError):
        weighted_reservoir("ab", [1.0, 0.0], 1, rng)
