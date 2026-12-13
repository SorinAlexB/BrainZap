import numpy as np

from regression_mean import reliability, select_top, shrinkage_prediction, skill_luck_seasons


def test_seasons_correlate_with_rho():
    s1, s2 = skill_luck_seasons(200_000, 2.0, 3.0, seed=1)
    assert abs(np.corrcoef(s1, s2)[0, 1] - reliability(2.0, 3.0)) < 0.01


def test_selected_group_falls_back_by_rho():
    sd_s, sd_l, mu = 2.0, 3.0, 10.0
    s1, s2 = skill_luck_seasons(100_000, sd_s, sd_l, mean=mu, seed=2)
    top1, top2 = select_top(s1, s2, 0.05)
    pred = shrinkage_prediction(top1.mean(), mu, reliability(sd_s, sd_l))
    se = top2.std(ddof=1) / np.sqrt(len(top2))
    assert abs(top2.mean() - pred) < 2 * se
    assert top2.mean() < top1.mean() and top2.mean() > mu


def test_no_luck_means_no_regression():
    s1, s2 = skill_luck_seasons(1000, 1.0, 1e-9, seed=3)
    t1, t2 = select_top(s1, s2, 0.1)
    assert abs(t1.mean() - t2.mean()) < 1e-6
    assert reliability(1.0, 0.0) == 1.0


def test_pure_luck_goes_all_the_way_back():
    s1, s2 = skill_luck_seasons(100_000, 1e-9, 1.0, mean=5.0, seed=4)
    t1, t2 = select_top(s1, s2, 0.05)
    assert abs(t2.mean() - 5.0) < 0.02 and t1.mean() > 7.0


def test_untreated_worst_group_improves_without_any_treatment():
    s1, s2 = skill_luck_seasons(50_000, 1.0, 1.0, seed=5)
    worst = s1 <= np.quantile(s1, 0.05)
    assert (s2[worst] - s1[worst]).mean() > 1.0


def test_select_top_size():
    s1, s2 = skill_luck_seasons(1000, 1.0, 1.0, seed=6)
    t1, t2 = select_top(s1, s2, 0.05)
    assert len(t1) == len(t2) == 50
