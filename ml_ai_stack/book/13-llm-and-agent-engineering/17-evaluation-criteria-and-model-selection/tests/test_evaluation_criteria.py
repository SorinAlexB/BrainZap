import random

import numpy as np
import pytest

from benchmark_selection import (BENCHMARKS, average_tracks, clean_subset_report, corr_matrix, greedy_subset, saturation_table,
                                 simulate_scores)
from eval_pipeline import (Method, StochasticJudge, automatable_tickets, criteria_report, eval_cost_share, method_mix_report,
                           metric_correlation, rerun_spread, simulate_dialogues)
from generation_quality import (PEOPLE, FakeGenerator, SearchChecker, auroc, check_against_context, check_ends_with,
                                check_excludes, check_includes, check_json_keys, check_lowercase, check_no_commas,
                                check_word_count, decomposed_score, keyword_flag, label_claim, make_safety_data,
                                make_world, parse_claims, persona_score, precision_recall, safety_rates, selfcheck_scores)
from model_selection import (best_under_budget, drift_report, filter_hard, hard_label_operating_point, make_catalogue,
                             pareto_front, pareto_front_bruteforce, simulate_classifier, threshold_for_precision)


# ---- benchmarks
def test_correlation_matrix_is_symmetric_with_unit_diagonal_and_greedy_drops_duplicates():
    s, a = simulate_scores()
    c = corr_matrix(s)
    assert np.allclose(c, c.T) and np.allclose(np.diag(c), 1.0) and c.shape == (8, 8)
    kept = greedy_subset(c, 0.9)
    names = [BENCHMARKS[i] for i in kept]
    assert "reading" in names and not {"reading_v2", "reading_v3", "reading_v4"} & set(names)
    lang_all, reason_all = average_tracks(s, a, list(range(8)))
    lang_sub, reason_sub = average_tracks(s, a, kept)
    assert abs(lang_all - reason_all) > abs(lang_sub - reason_sub)       # the duplicates tilt the average toward language


def test_saturation_shrinks_the_spread():
    rows = saturation_table()
    spreads = [r[2] for r in rows]
    assert all(b < a for a, b in zip(spreads, spreads[1:])) and spreads[-1] < 0.01 and rows[-1][1] < 0.98


def test_clean_subset_report():
    r = clean_subset_report([True, True, True, False, False], [True, True, True, False, False])
    assert r == {"all": 0.6, "clean": 0.0, "contaminated": 1.0}


# ---- generation quality
def test_claim_parser_and_labels():
    ans = "Ada lives in Rome. Ada works as nurse and Ada owns a boat."
    assert parse_claims(ans) == [("Ada", "lives in", "Rome"), ("Ada", "works as", "nurse"), ("Ada", "owns", "a boat")]
    ctx = [("Ada", "lives in", "Rome"), ("Ada", "works as", "pilot")]
    assert [l for _, l in check_against_context(ans, ctx)] == ["entailed", "contradicted", "neutral"]
    assert label_claim(("Zed", "owns", "x"), ctx) == "neutral"


def test_selfcheck_flags_the_unstable_claim_but_not_the_stable_error():
    w = make_world()
    g = FakeGenerator(w, error_rate=0.3, systematic=0.3, seed=0)
    truth = {(s, r): o for s, r, o in w}
    scores, labels, syst = [], [], []
    for p in PEOPLE:
        for c, inst in selfcheck_scores(g, p).items():
            scores.append(inst)
            labels.append(int(c[2] != truth[(c[0], c[1])]))
    assert 0.6 < auroc(scores, labels) < 0.95
    stable_wrong = [s for s, l in zip(scores, labels) if l and s == 0.0]
    assert len(stable_wrong) > 0                                           # a consistent wrong claim gets instability 0
    assert auroc([0.9, 0.1], [1, 0]) == 1.0 and auroc([0.5, 0.5], [1, 0]) == 0.5


def test_search_checker_catches_false_claims_with_no_false_alarms():
    w = make_world()
    g = FakeGenerator(w)
    truth = {(s, r): o for s, r, o in w}
    sc = SearchChecker(w, coverage=0.85)
    flagged, false = [], []
    for p in PEOPLE:
        for c in parse_claims(g.sample(p, 0)):
            flagged.append(sc.check(c) == "contradicted")
            false.append(c[2] != truth[(c[0], c[1])])
    prec, rec = precision_recall(flagged, false)
    assert prec == 1.0 and 0.5 < rec < 1.0


def test_safety_scorer_beats_keywords_on_false_refusals():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    tr, te = make_safety_data(300, 0), make_safety_data(300, 1)
    v = TfidfVectorizer()
    clf = LogisticRegression(C=10).fit(v.fit_transform([t for t, _ in tr]), [y for _, y in tr])
    y = [y for _, y in te]
    kw = safety_rates([keyword_flag(t) for t, _ in te], y)
    ml = safety_rates(list(clf.predict_proba(v.transform([t for t, _ in te]))[:, 1] > 0.5), y)
    assert kw["false_refusal"] > 0.2 and ml["false_refusal"] < kw["false_refusal"] and ml["violation"] < 0.1


def test_instruction_following_checks_and_decomposed_score():
    assert check_word_count("a b c", 2, 4) and not check_word_count("a", 2, 4)
    assert check_includes("Hello World", "world") and check_excludes("hello", "bye")
    assert check_json_keys('{"a": 1, "b": 2}', {"a"}) and not check_json_keys("[1]", {"a"}) and not check_json_keys("{bad", {"a"})
    assert check_no_commas("no commas here") and not check_no_commas("a, b")
    assert check_ends_with("done. Thanks!  ", "Thanks!") and check_lowercase("abc") and not check_lowercase("aBc")
    resp = "thanks for asking, here you go"
    assert decomposed_score(resp, [check_lowercase, check_no_commas, lambda r: check_word_count(r, 1, 10)]) == pytest.approx(2 / 3)


def test_persona_score():
    assert persona_score("Arr matey, ye be sailing") == {"style": 1.0, "knowledge": 1.0, "score": 1.0}
    assert persona_score("Arr matey, check your email")["score"] == 0.0
    assert persona_score("Hello there")["score"] == 0.0


# ---- model selection
def test_pareto_front_matches_brute_force_and_filters_apply():
    cat = make_catalogue()
    assert sorted(m.name for m in pareto_front(cat)) == sorted(m.name for m in pareto_front_bruteforce(cat))
    assert len(pareto_front(cat)) < len(cat)
    flt = filter_hard(cat, commercial=True, min_context=32_000, need_on_prem=True)
    assert flt and all(m.commercial_use and m.context >= 32_000 and m.on_prem for m in flt)
    assert best_under_budget(cat, 0.0, 0.0) is None
    for m in pareto_front(flt):
        assert not any(o.quality >= m.quality and o.cost <= m.cost and o.latency <= m.latency and o is not m and
                       (o.quality > m.quality or o.cost < m.cost or o.latency < m.latency) for o in flt)


def test_probabilities_give_a_precision_a_hard_label_cannot():
    p, y = simulate_classifier()
    t, prec, rec = threshold_for_precision(p, y, 0.9)
    hp, hr = hard_label_operating_point(p, y)
    assert prec >= 0.9 > hp and t > 0.5 and rec > 0.2


def test_silent_drift_is_detected_only_after_the_change():
    rows = drift_report(change_month=7, months=10)
    assert not any(r["flag"] for r in rows if r["month"] < 7) and all(r["flag"] for r in rows if r["month"] >= 7)


# ---- evaluation pipeline
def test_turn_and_task_scores_differ_and_cost_arithmetic():
    turn, task = simulate_dialogues()
    assert 0.85 < turn < 0.92 and task < turn
    assert task < simulate_dialogues(recover=0.95)[1]
    mid, low, high = automatable_tickets(246, 300, 20000)
    assert low < mid < high and mid == pytest.approx(16400)
    rows = method_mix_report([Method("a", 1.0, 0.0001, 0.6, 0.03), Method("b", 0.05, 0.01, 0.9, 0.05), Method("c", 0.005, 1.5, 1.0, 0.0)])
    assert [r["cost"] for r in rows] == pytest.approx([10.0, 50.0, 750.0]) and rows[2]["half_width"] > rows[0]["half_width"]
    assert rows[2]["bias"] == 0.0 and rows[1]["bias"] > 0 > rows[0]["bias"]
    assert eval_cost_share(10, 90) == pytest.approx(0.1)


def test_judge_rerun_variance_vanishes_at_temperature_zero():
    rng = np.random.default_rng(0)
    q = list(np.clip(rng.normal(0.7, 0.15, 200), 0, 1))
    m0, s0 = rerun_spread(q, 0.0)
    m7, s7 = rerun_spread(q, 0.7)
    assert s0 == 0.0 and s7 > 0.005
    assert criteria_report(["Paris", "I think Paris"], ["Paris", "Paris"])["all criteria"] == 0.5
    assert metric_correlation([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert StochasticJudge(0.0).score(0.4) == 0.4
