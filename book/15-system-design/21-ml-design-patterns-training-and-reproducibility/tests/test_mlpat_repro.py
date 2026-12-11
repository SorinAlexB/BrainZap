import numpy as np
import pandas as pd
import pytest
import torch
from scipy.interpolate import RegularGridInterpolator

from mlpat_bridged import (NEW_CATS, eval_sd_by_size, fit_linear, make_trips, rmse, static_bridge_vector,
                           to_matrix_probabilistic, to_matrix_static, to_matrix_union)
from mlpat_ckpt_extra import (best_checkpoint, bce, fine_tune, make_drift_task, small_net, train_with_checkpoints,
                              virtual_epoch_loop)
from mlpat_overfit import (eval_u, fit_1d, fit_pinn_decay, fit_to_table, logistic_map_after, make_grid,
                           predict_1d, predict_table, projectile_range)
from mlpat_repro_solutions import (bridge_vector, expected_checkpoints, lyapunov_logistic, merged_variance,
                                   naive_error, sampled_and_train_share, steps_for)
from mlpat_splitkey import (check_split_key, key_hash, naive_sample_then_split, repeatable_sample_split,
                            split_by_key, whole_row_split)
from mlpat_windowed import (BucketedWindow, Welford, WindowedScorer, make_delay_stream, naive_variance_from_sums,
                            window_state)

torch.set_num_threads(1)


def test_projectile_hand_value_and_grid_fit():
    assert projectile_range(np.array([10.0]), np.array([45.0]))[0] == pytest.approx(100 / 9.81)
    x, y = make_grid(11, 9)
    net = fit_to_table(x, y, hidden=48, steps=3000)
    assert np.abs(predict_table(net, x) - y).max() < 0.03 * y.max()


def test_lookup_table_is_exact_on_grid():
    x, y = make_grid(21, 17)
    lookup = RegularGridInterpolator((np.linspace(5, 45, 21), np.linspace(5, 85, 17)), y.reshape(21, 17))
    assert np.allclose(lookup(x), y)


def test_chaotic_map_is_much_harder_off_grid_than_stable_map():
    grid = np.linspace(0.05, 0.95, 120)
    off = np.random.default_rng(1).uniform(0.05, 0.95, 300)
    errs = {}
    for r in (2.8, 3.9):
        net = fit_1d(grid, logistic_map_after(grid, r), steps=2500)
        errs[r] = np.sqrt(np.mean((predict_1d(net, off) - logistic_map_after(off, r)) ** 2))
    assert errs[3.9] > 10 * errs[2.8]
    assert lyapunov_logistic(2.8) == pytest.approx(np.log(0.8), abs=0.01)
    assert lyapunov_logistic(3.9) > 0.3


def test_physics_informed_network_inside_and_outside():
    net = fit_pinn_decay(steps=1500)
    t = np.linspace(0, 2, 101)
    assert np.abs(eval_u(net, t) - np.exp(-t)).max() < 1e-2
    assert abs(eval_u(net, np.array([5.0]))[0] - np.exp(-5.0)) > 0.002          # unbounded-domain failure


def test_virtual_epochs_independent_of_data_and_batch():
    for n_rows in (500, 20000):
        for batch in (7, 64, 333):
            seen, steps, ck = virtual_epoch_loop(n_rows, 10_000, 1_000, batch)
            assert seen == 10_000 and ck == expected_checkpoints(10_000, 1_000) == 10
            assert steps == steps_for(10_000, batch)


def test_fine_tune_copies_and_best_checkpoint_selection():
    x, y = make_drift_task(100, 0, 0)
    xv, yv = make_drift_task(1000, 0, 1)
    saved, final = train_with_checkpoints(x, y, xv, yv, epochs=100, every=10)
    assert len(saved) == 10
    ep, loss, net = best_checkpoint(saved)
    assert loss == min(s[1] for s in saved) and loss == pytest.approx(bce(net, xv, yv), abs=1e-6)
    before = [p.clone() for p in net.parameters()]
    xn, yn = make_drift_task(40, 35, 2)
    tuned = fine_tune(net, xn, yn, 20, 1e-3)
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters()))     # the original is untouched
    assert bce(tuned, xn, yn) < bce(net, xn, yn)
    assert small_net()(torch.zeros(1, 6)).shape == (1, 1)


def test_weight_decay_flattens_validation_curve():
    x, y = make_drift_task(120, 0, 0)
    xv, yv = make_drift_task(1500, 0, 1)
    gaps = []
    for wd in (0.0, 1e-2):
        saved, _ = train_with_checkpoints(x, y, xv, yv, epochs=200, every=10, weight_decay=wd)
        gaps.append(saved[-1][1] - best_checkpoint(saved)[1])
    assert gaps[1] < gaps[0] / 3


def test_split_key_checks_and_group_integrity():
    df = pd.DataFrame({"patient": [f"p{i % 400}" for i in range(4000)], "y": np.random.default_rng(0).normal(size=4000)})
    rep = check_split_key(df, "patient", "y", 10, features=["age"])
    assert rep["enough_distinct"] and not rep["key_in_features"] and max(rep["ks"].values()) < 0.15
    s = split_by_key(df, "patient")
    assert (df.assign(s=s).groupby("patient")["s"].nunique() == 1).all()
    bad = check_split_key(df.assign(site=[f"s{i % 12}" for i in range(4000)]), "site", "y", 10, features=["site"])
    assert not bad["enough_distinct"] and bad["key_in_features"]


def test_whole_row_hash_keeps_duplicates_together_and_separator_matters():
    d = pd.DataFrame({"a": ["x", "y", "x", "z"] * 300, "b": [1, 2, 1, 3] * 300})
    assert whole_row_split(d).groupby([d["a"], d["b"]]).nunique().eq(1).all()
    assert key_hash("ab\x1fc") != key_hash("a\x1fbc")
    assert key_hash("abc") == key_hash("abc")


def test_naive_sampling_bug_and_correct_version():
    ids = [f"row{i}" for i in range(150_000)]
    kept_bad, train_bad = naive_sample_then_split(ids)
    kept, train = repeatable_sample_split(ids)
    assert len(train_bad) == len(kept_bad) > 1000
    assert abs(len(train) / len(kept) - 0.8) < 0.03
    kept2, train2 = repeatable_sample_split(ids + [f"row{i}" for i in range(150_000, 200_000)])
    assert set(kept) <= set(kept2) and set(train) <= set(train2)
    h = np.random.default_rng(0).integers(0, 2**40, 300_000)
    assert sampled_and_train_share(h)[1] == 1.0


def test_bridge_vectors_static_equals_probabilistic_mean():
    new = make_trips(20000, "new", 9)
    b = static_bridge_vector(new["payment"])
    assert b.sum() == pytest.approx(1.0) and b[NEW_CATS.index("cash")] == 0 and b[NEW_CATS.index("gift")] == 0
    old = make_trips(20000, "old", 3)
    prob = to_matrix_probabilistic(old, b, 0)[(old["payment"] == "card").to_numpy()][:, 1:]
    assert np.abs(prob.mean(axis=0) - b).max() < 0.01
    assert set(np.unique(prob)) <= {0.0, 1.0}
    assert bridge_vector({"debit": 20, "credit": 30, "gift": 5}, ("debit", "credit")) == {"debit": 0.4, "credit": 0.6}


def test_bridged_model_beats_new_data_only_and_old_collapsed_model():
    test = make_trips(3000, "new", 2)
    b = static_bridge_vector(make_trips(20000, "new", 9)["payment"])
    Xt, yt = to_matrix_static(test, b), test["tip"].to_numpy()
    new_only, bridged = [], []
    for s in range(15):
        nw, od = make_trips(10, "new", 100 + s), make_trips(2000, "old", 200 + s)
        new_only.append(rmse(fit_linear(to_matrix_static(nw, b), nw["tip"]), Xt, yt))
        X = np.vstack([to_matrix_static(od, b), to_matrix_static(nw, b)])
        bridged.append(rmse(fit_linear(X, np.r_[od["tip"], nw["tip"]]), Xt, yt))
    assert np.mean(bridged) < np.mean(new_only)
    assert to_matrix_union(test).shape == (3000, 6)


def test_evaluation_noise_shrinks_with_size():
    err = np.random.default_rng(0).normal(0, 1, 5000) ** 2
    sds = eval_sd_by_size(err, [10, 100, 1000])
    assert sds[10] > sds[100] > sds[1000]


def test_window_state_matches_pandas_rolling_and_scorer_uses_latest_state():
    s = make_delay_stream(400, 2.0, 0)
    ser = s.set_index(pd.to_timedelta(s["t"], unit="m"))["delay"]
    rolled = ser.rolling("120min").agg(["count", "mean", "std"])
    for i in (400, 600, 700):
        assert np.allclose(window_state(s, s["t"].iloc[i]), rolled.iloc[i].to_numpy())
    sc = WindowedScorer()
    for c in np.arange(120, 400.1, 10):
        sc.refit(s, c)
    assert sc.latest(305.0) == sc.state[300.0]
    n, mu, sd = sc.state[300.0]
    assert sc.score(305.0, mu + 2 * sd) == pytest.approx(2.0)


def test_welford_equals_numpy_and_merge_equals_concatenation():
    x = np.random.default_rng(0).normal(5, 2, 1000)
    w = Welford()
    for v in x:
        w.update(v)
    assert w.variance(0) == pytest.approx(np.var(x)) and w.variance(1) == pytest.approx(np.var(x, ddof=1))
    assert merged_variance([x[:300], x[300:301], x[301:]]) == pytest.approx(np.var(x, ddof=1))
    assert Welford().merge(w).n == 1000


def test_bucketed_window_equals_scan_and_evicts():
    s = make_delay_stream(300, 3.0, 1)
    bw = BucketedWindow(120.0, 10.0)
    for t, x in zip(s["t"], s["delay"]):
        bw.add(t, x)
    st = bw.stats(280.0)
    n, mu, sd = window_state(s, 280.0)
    assert st.n == n and st.mean == pytest.approx(mu) and np.sqrt(st.variance()) == pytest.approx(sd)
    assert len(bw.buckets) <= 13 + 2


def test_running_sum_variance_fails_with_large_offset():
    x = 1e9 + np.random.default_rng(0).normal(size=20000)
    assert abs(naive_variance_from_sums(x) - np.var(x)) > 10
    assert naive_error(0.0) < 1e-6 < naive_error(1e9)
