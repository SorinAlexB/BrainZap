import math
import random

import numpy as np
import pytest
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from llm_evals import (Criterion, bootstrap_ci, cohen_kappa, exact_match, extract_final_number,
                       fake_model, fake_pairwise_judge, fake_pointwise_judge, make_golden_set, normal_ci,
                       mean_over_tasks, normalize_answer, paired_bootstrap_diff, pass_at_k, pass_hat_k, regression_gate, rubric_score, run_eval,
                       swap_consistency, token_f1, trajectory_metrics)
from llm_evals_solutions import (cluster_bootstrap_ci, debiased_pairwise, mcnemar_exact, pass_hat_k_brute,
                                 pass_hat_k_product, required_n)

GOLD = make_golden_set()
EXT = lambda p, r: exact_match(extract_final_number(p) or "", r)  # noqa: E731
S1 = run_eval(fake_model("v1"), GOLD, EXT)
S2 = run_eval(fake_model("v2"), GOLD, EXT)


def test_normalization_and_em():
    assert normalize_answer("  The  Eiffel Tower! ") == "eiffel tower"
    assert exact_match("the eiffel tower.", ["Eiffel Tower"]) == 1.0
    assert exact_match("Paris", ["London", "paris"]) == 1.0
    assert exact_match("Paris, France", ["Paris"]) == 0.0


def test_token_f1_hand_values():
    assert token_f1("The answer is 57.", ["57"]) == pytest.approx(0.5)
    assert token_f1("57", ["57"]) == 1.0
    assert token_f1("red blue", ["blue green"]) == pytest.approx(0.5)
    assert token_f1("a a b", ["a b b"]) == pytest.approx(2 / 3)
    assert token_f1("", [""]) == 1.0 and token_f1("x", ["y"]) == 0.0


def test_golden_set_and_models_are_deterministic():
    assert make_golden_set() == GOLD and len(GOLD) == 200
    assert all(str(eval(ex.question[8:-1])) == ex.references[0] for ex in GOLD)
    assert np.array_equal(run_eval(fake_model("v2"), GOLD, EXT), S2)
    assert extract_final_number("It costs 1,250 dollars") == "1250"


def test_rubric():
    r = [Criterion("x", 2, lambda a, e: True), Criterion("y", 1, lambda a, e: False)]
    score, verdicts = rubric_score("ans", GOLD[0], r)
    assert score == pytest.approx(2 / 3) and verdicts == {"x": True, "y": False}


def test_judge_biases_are_detected():
    pairs = [(e.question, fake_model("v1")(e.question), fake_model("v2")(e.question), e.references[0]) for e in GOLD]
    r = swap_consistency(fake_pairwise_judge, pairs)
    assert 0 < r["consistent"] < 1 and r["first_slot_won_both"] > 0
    unbiased = lambda q, a, b, ref: fake_pairwise_judge(q, a, b, ref, position_bias=0, verbosity_bias=0, noise=0)  # noqa: E731
    # Without biases or noise, a pair with exactly one correct answer is judged
    # consistently; ties (both right or both wrong) still go to the first slot.
    one_right = [p for p in pairs if (extract_final_number(p[1]) == p[3]) != (extract_final_number(p[2]) == p[3])]
    assert one_right and swap_consistency(unbiased, one_right)["consistent"] == 1.0


@pytest.mark.parametrize("a,b", [([1, 0, 1, 1, 0, 1], [1, 0, 0, 1, 0, 1]), ([0, 1, 2, 2, 1], [0, 2, 2, 1, 1]),
                                 (["x", "y", "x"], ["x", "x", "x"])])
def test_kappa_matches_sklearn(a, b):
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_pointwise_judge_returns_binary():
    v = [fake_pointwise_judge(e.question, fake_model("v2")(e.question), e.references[0]) for e in GOLD]
    assert set(v) <= {0, 1}


def test_bootstrap_ci_properties():
    m, lo, hi = bootstrap_ci(S2, seed=1)
    assert lo < m < hi and m == pytest.approx(0.9)
    nm, nlo, nhi = normal_ci(S2)
    assert abs(lo - nlo) < 0.01 and abs(hi - nhi) < 0.01
    m, lo, hi = bootstrap_ci(np.ones(50))
    assert m == lo == hi == 1.0


def test_paired_ci_narrower_than_unpaired():
    rng = np.random.default_rng(0)
    hard = rng.random(500) < 0.3                        # shared difficulty makes errors correlated
    old = (~hard | (rng.random(500) < 0.2)).astype(float)
    new = (~hard | (rng.random(500) < 0.3)).astype(float)
    _, plo, phi = paired_bootstrap_diff(new, old)
    _, alo, ahi = bootstrap_ci(old)
    _, blo, bhi = bootstrap_ci(new)
    assert (phi - plo) < (ahi - alo) + (bhi - blo)


def test_regression_gate():
    ids = [e.id for e in GOLD]
    g = regression_gate(S2, S1, ids)
    assert not g.passed and len(g.regressions) == int(((S1 == 1) & (S2 == 0)).sum())
    assert regression_gate(S1, S1, ids).passed
    strict = regression_gate(S2, S1, ids, tolerance=1.0, max_regressions=0)
    assert not strict.passed and "regressed" in strict.reason
    better = np.ones(200)
    assert regression_gate(better, S1, ids).passed


def test_trajectory_metrics():
    traces = [{"success": True, "cost": 1.0, "steps": [{"tool": "a", "valid_args": True}]},
              {"success": False, "cost": 3.0, "steps": [{"tool": "zzz", "valid_args": True},
                                                        {"tool": "a", "valid_args": False}]}]
    m = trajectory_metrics(traces, {"a"})
    assert m == {"success_rate": 0.5, "mean_steps": 1.5, "invalid_tool_rate": 1 / 3,
                 "invalid_args_rate": 1 / 3, "mean_cost": 2.0}


# ---------------------------------------------------------- solutions

def test_required_n():
    assert required_n(0.9, 0.02) == 865
    n = required_n(0.9, 0.042)
    assert abs(1.96 * math.sqrt(0.09 / n) - 0.042) < 0.001


def test_mcnemar_matches_scipy():
    b, c, p = mcnemar_exact(S2, S1)
    assert b == int(((S1 == 1) & (S2 == 0)).sum()) and c == int(((S1 == 0) & (S2 == 1)).sum())
    assert p == pytest.approx(binomtest(min(b, c), b + c, 0.5).pvalue)
    assert mcnemar_exact(S1, S1) == (0, 0, 1.0)


def test_debiased_judge_is_order_invariant():
    flip = {"a": "b", "b": "a", "tie": "tie"}
    for e in GOLD[:60]:
        a, b = fake_model("v1")(e.question), fake_model("v2")(e.question)
        r = e.references[0]
        assert debiased_pairwise(fake_pairwise_judge, e.question, a, b, r) == \
            flip[debiased_pairwise(fake_pairwise_judge, e.question, b, a, r)]


def test_cluster_bootstrap_is_wider_for_correlated_clusters():
    rng = np.random.default_rng(0)
    easy = rng.random(40) < 0.5
    clusters = np.repeat(np.arange(40), 5)
    p = np.where(easy[clusters], 0.95, 0.5)
    scores = (rng.random(200) < p).astype(float)
    _, clo, chi = cluster_bootstrap_ci(scores, clusters)
    _, lo, hi = bootstrap_ci(scores)
    assert (chi - clo) > (hi - lo)
    same = cluster_bootstrap_ci(scores, np.arange(200), seed=0)
    assert same[0] == pytest.approx(scores.mean())


def test_pass_hat_k_matches_brute_force_over_subsets():
    for outcomes in ([True] * 5, [True, True, True, True, False], [True, False, False, True, False], [False] * 5):
        n, c = len(outcomes), sum(outcomes)
        for k in range(1, n + 1):
            assert pass_hat_k(n, c, k) == pytest.approx(pass_hat_k_brute(outcomes, k))
            assert pass_hat_k_product(n, c, k) == pytest.approx(pass_hat_k(n, c, k))


def test_pass_hat_k_worked_example_and_edges():
    assert pass_hat_k(5, 4, 3) == pytest.approx(0.4)
    assert pass_hat_k(10, 7, 3) == pytest.approx(35 / 120)
    assert pass_hat_k(5, 5, 5) == 1.0 and pass_hat_k(5, 4, 5) == 0.0 and pass_hat_k(5, 3, 1) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        pass_hat_k(3, 4, 1)
    with pytest.raises(ValueError):
        pass_hat_k(3, 2, 4)


def test_pass_hat_k_is_unbiased_for_p_to_the_k():
    n, k, p = 6, 3, 0.7
    expected = sum(math.comb(n, c) * p ** c * (1 - p) ** (n - c) * pass_hat_k(n, c, k) for c in range(n + 1))
    assert expected == pytest.approx(p ** k)
    expected_at = sum(math.comb(n, c) * p ** c * (1 - p) ** (n - c) * pass_at_k(n, c, k) for c in range(n + 1))
    assert expected_at == pytest.approx(1 - (1 - p) ** k)


def test_pass_at_k_matches_chapter_12_19_values_and_task_average():
    assert pass_at_k(5, 2, 3) == pytest.approx(0.9) and pass_at_k(10, 2, 10) == 1.0
    runs = {"a": [True] * 5, "b": [True] * 4 + [False], "c": [True, False, False, True, False], "d": [False] * 5}
    assert mean_over_tasks(pass_hat_k, runs, 3) == pytest.approx((1 + 0.4 + 0 + 0) / 4)
    pooled = 11 / 20
    assert mean_over_tasks(pass_hat_k, runs, 3) != pytest.approx(pooled ** 3, abs=0.05)


# ---- judges as instruments, and agent failure types

def test_scores_from_different_judges_cannot_be_mixed_or_compared():
    from judge_instruments import FriendlyRatingJudge, JudgeMismatch, PassFailJudge, ScoreRecord, compare, mean_score
    a = PassFailJudge().score("What is 1 + 1?", "2", "2")
    b = FriendlyRatingJudge().score("What is 1 + 1?", "2", "2")
    assert a.judge != b.judge and str(a.judge) == "judge-small|strict-v1|pass/fail"
    with pytest.raises(JudgeMismatch):
        mean_score([a, b])
    with pytest.raises(JudgeMismatch):
        compare(a, b)
    assert compare(ScoreRecord(0.5, a.judge), ScoreRecord(0.75, a.judge)) == pytest.approx(0.25)
    assert mean_score([a, a]).judge == a.judge


def test_judges_with_different_scales_rank_verbose_vs_terse_differently():
    from judge_instruments import FriendlyRatingJudge, PassFailJudge, mean_score
    golden = make_golden_set(n=120, seed=0)
    v1, v2 = fake_model("v1"), fake_model("v2")
    pf = [mean_score([PassFailJudge().score(e.question, m(e.question), e.references[0]) for e in golden]).value for m in (v1, v2)]
    fr = [mean_score([FriendlyRatingJudge().score(e.question, m(e.question), e.references[0]) for e in golden]).value for m in (v1, v2)]
    assert abs(pf[0] - pf[1]) < 0.08 and fr[0] - fr[1] > 0.5


def test_spot_check_interval_matches_the_formula_and_shrinks_with_sample():
    import math
    from judge_instruments import spot_check_plan
    p1, p5 = spot_check_plan(100_000, 0.01, 0.002), spot_check_plan(100_000, 0.05, 0.002)
    assert p1["judged"] == 1000 and p1["cost"] == pytest.approx(2.0)
    assert p1["half_width"] == pytest.approx(1.959964 * math.sqrt(0.8 * 0.2 / 1000))
    assert p5["half_width"] < p1["half_width"] / 2


def test_interval_covers_the_true_rate_about_95_percent_of_the_time():
    import math
    rng = random.Random(0)
    n, p, hits = 1000, 0.8, 0
    for _ in range(400):
        phat = sum(rng.random() < p for _ in range(n)) / n
        hits += abs(phat - p) <= 1.959964 * math.sqrt(phat * (1 - phat) / n)
    assert 0.92 < hits / 400 < 0.98


def test_stronger_judge_agrees_more_and_has_higher_kappa():
    from judge_instruments import judge_vs_truth
    golden = make_golden_set(n=150, seed=1)
    qa = [(e.question, m(e.question), e.references[0]) for e in golden for m in (fake_model("v1"), fake_model("v2"))]
    truth = [int(extract_final_number(a) == r) for _, a, r in qa]
    weak, strong = judge_vs_truth(0.2, 0.5, qa, truth), judge_vs_truth(0.03, 0.05, qa, truth)
    assert strong["kappa"] > weak["kappa"] + 0.3 and strong["agreement"] > weak["agreement"]


def _fake_result(trace, stop="final_answer", answer="The total is 40.00 USD."):
    from types import SimpleNamespace
    return SimpleNamespace(trace=trace, stop_reason=stop, answer=answer, input_tokens=100, output_tokens=20)


def test_failure_classifier_on_hand_made_trajectories():
    from agent_failures import classify_run
    names = {"lookup_order", "convert_currency", "calculate"}
    task = "What is the total of order 1001 in USD?"
    gold = "The total is 40.00 USD."
    t = lambda tool, args, **kw: {"kind": "tool", "tool": tool, "args": args, **kw}
    cases = {
        "invalid_tool": _fake_result([t("find_order", {"order_id": 1001}, is_error=True), t("lookup_order", {"order_id": 1001})]),
        "invalid_params": _fake_result([t("lookup_order", {"order_id": "1001"}, is_error=True), t("lookup_order", {"order_id": 1001})]),
        "wrong_value": _fake_result([t("lookup_order", {"order_id": 1002}), t("lookup_order", {"order_id": 1001})]),
        "goal_failure": _fake_result([t("lookup_order", {"order_id": 1001})], answer="The total is 41.00 USD."),
        "over_budget": _fake_result([t("lookup_order", {"order_id": 1001})], stop="repeated_action", answer=None),
        "reflection_error": _fake_result([t("lookup_order", {"order_id": 1001}, is_error=True)], answer="The total is 0.00 USD."),
    }
    for label, result in cases.items():
        assert label in classify_run(result, task, gold, names)["labels"], label
    clean = classify_run(_fake_result([t("lookup_order", {"order_id": 1001})]), task, gold, names)
    assert clean["labels"] == set() and clean["steps"] == ["ok"]


def test_scripted_minimum_and_failure_report_shape():
    from agent_failures import TYPES, failure_report, run_suite, scripted_steps
    from agent_loop import make_tools
    assert scripted_steps("What is the total of order 1001 in USD?") == 2
    assert scripted_steps("What is the total of orders 1001 and 1002 in EUR?") == 5
    assert scripted_steps("What is the total of orders 1001 and 1009 in USD?") == 3
    rep = failure_report(run_suite(30, seed=1), {t.name for t in make_tools()})
    assert set(rep["run_rates"]) == set(TYPES) and 0 < rep["success"] <= 1 and rep["tokens_per_task"] > 0
