import numpy as np

from lift_gains import cutoff_for_budget, gains_curve, lift_table, uplift_by_bin


def test_random_scores_have_lift_near_one():
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=20000) < 0.1).astype(int)
    lt = lift_table(y, rng.uniform(size=20000))
    assert np.all(np.abs(lt["lift"] - 1) < 0.2)


def test_perfect_ranking_top_decile_lift_is_min_of_ten_and_inverse_base_rate():
    y = np.r_[np.ones(300), np.zeros(700)]    # base rate 0.3 -> max top-decile lift = 1/0.3 = 3.33
    lt = lift_table(y, y + 0.0)
    assert np.isclose(lt["lift"][0], 1 / 0.3)
    y2 = np.r_[np.ones(30), np.zeros(970)]    # base rate 0.03 -> the top decile holds every positive: lift = 10
    assert np.isclose(lift_table(y2, y2 + 0.0)["lift"][0], 10.0)


def test_gains_curve_endpoints_and_monotone():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=500) < 0.2).astype(int)
    fx, fy = gains_curve(y, rng.normal(size=500) + y)
    assert (fx[0], fy[0]) == (0.0, 0.0) and (fx[-1], fy[-1]) == (1.0, 1.0)
    assert np.all(np.diff(fx) > 0) and np.all(np.diff(fy) >= 0)
    assert fy.mean() > fx.mean()


def test_lift_table_cumulative_gain_and_counts():
    rng = np.random.default_rng(2)
    y = (rng.uniform(size=1003) < 0.2).astype(int)
    lt = lift_table(y, rng.normal(size=1003) + 2 * y, 10)
    assert lt["n"].sum() == 1003 and np.isclose(lt["cum_gain"][-1], 1.0)
    assert np.isclose((lt["lift"] * lt["n"]).sum() / 1003, 1.0)
    assert lt["lift"][0] > lt["lift"][-1]


def test_cutoff_respects_budget():
    s = np.random.default_rng(3).normal(size=200)
    for b in (1, 20, 100):
        assert (s >= cutoff_for_budget(s, b)).sum() == b
    assert (np.array([1.0, 1.0, 1.0, 0.5]) >= cutoff_for_budget(np.array([1.0, 1.0, 1.0, 0.5]), 2)).sum() <= 2


def test_uplift_sign_recovered():
    rng = np.random.default_rng(4)
    n = 40000
    x = rng.normal(size=n)
    treated = rng.uniform(size=n) < 0.5
    effect = np.where(x > 0, 0.15, -0.05)     # helps the high-score half, hurts the rest
    y = (rng.uniform(size=n) < 0.3 + treated * effect).astype(int)
    u = uplift_by_bin(x, treated, y, 2)["uplift"]
    assert u[0] > 0.1 and u[1] < 0.0
