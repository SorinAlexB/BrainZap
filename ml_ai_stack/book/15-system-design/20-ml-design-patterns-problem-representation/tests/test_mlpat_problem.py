import numpy as np
import pytest
import torch
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from mlpat_cascade import (HurdleModel, bucket_of, cross_fitted_segments, fit_segment_models, make_heavy_tail,
                           make_rainfall, make_returns, rmse, routed_predict, upstream_reader)
from mlpat_labelbias import (HardSharedPair, SoftSharedPair, expected_watch_of_top, fit_pair, make_catalogue,
                             make_related_tasks, simulate_impressions)
from mlpat_multilabel import (alone_fraction, conditional_cooccurrence, f1_per_label, fit_multilabel,
                              frequency_thresholds, macro_f1, make_tagging, per_label_thresholds,
                              predict_label_probs, top_k_predictions, vote_tags)
from mlpat_neutral import (agreement_weight, binary_accuracy_cap, likert_to_classes, majority_label,
                           make_arbitrary_region, neutral_label, threshold_labels)
from mlpat_problem_solutions import (bias_init, bma_weights, hurdle_predictions, max_param_gap, quantile_coverage,
                                     starting_loss, weighted_class_ratio)
from mlpat_rebalance_more import (ar1_residual_flags, balanced_bagging_scores, downsample_with_weights, fit_ar1,
                                  initial_and_early_loss, kmeans_distance_scores, make_rare_binary, prior_entropy)
from mlpat_reframing import (bin_centres, bin_edges, bounded_output, conditional_std_bimodal, expected_value,
                             fit_bin_classifier, fit_linear_quantile, fit_mean_logvar, fit_regressor,
                             make_bimodal, make_heteroscedastic, nearest_station, make_stations, pinball_loss,
                             predict_probs, to_bins)

torch.set_num_threads(1)


def test_pinball_hand_example_and_median_is_half_mae():
    assert pinball_loss(np.array([1.0, 3.0]), np.array([2.0, 2.0]), 0.9) == pytest.approx(0.5)
    y, q = np.array([1.0, 4.0, 2.0]), np.array([2.0, 2.0, 5.0])
    assert pinball_loss(y, q, 0.5) == pytest.approx(0.5 * np.mean(np.abs(y - q)))


def test_pinball_is_minimised_at_the_quantile():
    y = np.random.default_rng(0).normal(size=20000)
    grid = np.linspace(-2, 2, 81)
    best = grid[np.argmin([pinball_loss(y, np.full_like(y, g), 0.9) for g in grid])]
    assert abs(best - np.quantile(y, 0.9)) < 0.1


def test_linear_quantile_matches_sklearn_and_coverage():
    x, y = make_heteroscedastic(2000, 0)
    xt, yt = make_heteroscedastic(4000, 1)
    lines = {}
    for tau in (0.1, 0.9):
        a, b = fit_linear_quantile(x, y, tau)
        sk = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(x[:, None], y)
        assert abs(a - sk.intercept_) < 0.08 and abs(b - sk.coef_[0]) < 0.08
        lines[tau] = a + b * xt
    assert abs(quantile_coverage(yt, lines[0.1], lines[0.9]) - 0.8) < 0.05


def test_gradient_boosting_quantile_agrees_with_pinball_ranking():
    x, y = make_heteroscedastic(2000, 0)
    gb = GradientBoostingRegressor(loss="quantile", alpha=0.9, n_estimators=60, max_depth=2, random_state=0).fit(x[:, None], y)
    xt, yt = make_heteroscedastic(4000, 1)
    assert abs(np.mean(yt < gb.predict(xt[:, None])) - 0.9) < 0.05


def test_bins_and_expected_value_hand_example():
    e = bin_edges(0, 4, 4)
    assert list(to_bins(np.array([-1.0, 0.5, 3.9, 10.0]), e)) == [0, 0, 3, 3]
    assert np.allclose(bin_centres(e), [0.5, 1.5, 2.5, 3.5])
    assert expected_value(np.array([[0.5, 0.5, 0, 0]]), e)[0] == pytest.approx(1.0)


def test_reframing_classifier_mass_on_modes_regressor_in_gap():
    x, y = make_bimodal(1500, 0)
    xt, yt = make_bimodal(1500, 1)
    reg = fit_regressor(x, y, epochs=200)
    with torch.no_grad():
        pr = reg(torch.tensor(xt, dtype=torch.float32)[:, None])[:, 0].numpy()
    edges = bin_edges(-3.5, 3.5, 14)
    P = predict_probs(fit_bin_classifier(x, y, edges, epochs=200), xt)
    c = bin_centres(edges)
    assert np.allclose(P.sum(axis=1), 1, atol=1e-4)
    assert np.all(np.abs(pr) < 1.0)                                  # the regressor sits in the empty gap
    assert P[:, np.abs(c) < 1.0].sum(axis=1).mean() < 0.01          # the classifier puts almost no mass there
    floor = np.sqrt(np.mean(conditional_std_bimodal(xt) ** 2))
    assert abs(np.sqrt(np.mean((pr - yt) ** 2)) - floor) < 0.1       # MSE regression reaches the floor, no better


def test_bounded_output_stays_inside_range():
    z = torch.randn(1000) * 100
    out = bounded_output(z, 1.0, 5.0)
    assert out.min() >= 1.0 and out.max() <= 5.0
    assert bounded_output(torch.tensor([0.0]), 1.0, 5.0).item() == pytest.approx(3.0)


def test_nll_head_recovers_sigma():
    x, y = make_heteroscedastic(3000, 0)
    net = fit_mean_logvar(x, y)
    g = np.linspace(0.2, 1.8, 8)
    with torch.no_grad():
        out = net(torch.tensor(g, dtype=torch.float32)[:, None]).numpy()
    assert np.max(np.abs(np.exp(out[:, 1] / 2) - (0.5 + g))) < 0.12


def test_regress_then_nearest_station_beats_direct_classification_with_few_rows():
    F, L, C, S = make_stations(40, 200, 10, seed=0)
    Ft, Lt, Ct, _ = make_stations(40, 1500, 10, seed=100)
    mu, sd = F.mean(0), F.std(0)
    from mlpat_reframing import fit_multi
    ft = torch.tensor((Ft - mu) / sd, dtype=torch.float32)
    net_c = fit_multi((F - mu) / sd, C, "classify", epochs=300)
    net_r = fit_multi((F - mu) / sd, L, "regress", epochs=300)
    with torch.no_grad():
        acc_c = (net_c(ft).argmax(1).numpy() == Ct).mean()
        acc_r = (nearest_station(net_r(ft).numpy(), S) == Ct).mean()
    assert acc_r > acc_c


def test_watch_time_label_beats_click_label():
    cat = make_catalogue(3000, 0)
    imp = simulate_impressions(cat, np.arange(1000), 50, 1)
    f = cat["X"][imp["item"]]
    click = GradientBoostingRegressor(max_depth=3, n_estimators=60, random_state=0).fit(f, imp["click"])
    watch = GradientBoostingRegressor(max_depth=3, n_estimators=60, random_state=0).fit(f, imp["minutes"])
    fresh = {k: v[1000:] for k, v in cat.items()}
    assert expected_watch_of_top(fresh, watch.predict(fresh["X"]), 50) > 2 * expected_watch_of_top(fresh, click.predict(fresh["X"]), 50)


def test_soft_sharing_penalty_hand_example_and_limit():
    m = SoftSharedPair(2)
    assert m.tie_penalty().item() > 0
    for pa, pb in zip(m.a.parameters(), m.b.parameters()):
        pb.data.copy_(pa.data)
    assert m.tie_penalty().item() == 0.0
    assert max_param_gap(100.0) < max_param_gap(0.0) / 3
    x, ya, yb = make_related_tasks(10, 0)
    pa, pb = HardSharedPair(2)(torch.tensor(x, dtype=torch.float32))
    assert pa.shape == pb.shape == (10,)


def test_multilabel_thresholds_beat_half_in_macro_f1_and_election_is_never_alone():
    x, y = make_tagging(6000, 0)
    xt, yt = make_tagging(3000, 1)
    net = fit_multilabel(x[:3000], y[:3000], epochs=200)
    pv, pt = predict_label_probs(net, x[3000:4500]), predict_label_probs(net, xt)
    fixed = macro_f1(yt, (pt >= 0.5) * 1.0)
    tuned = macro_f1(yt, (pt >= per_label_thresholds(y[3000:4500], pv)) * 1.0)
    assert tuned > fixed
    assert macro_f1(yt, (pt >= frequency_thresholds(y[:3000], pv)) * 1.0) > fixed
    assert not np.allclose(pt.sum(axis=1), 1)
    assert alone_fraction(yt)[5] == 0.0
    assert conditional_cooccurrence(yt)[5, 1] == 1.0
    assert top_k_predictions(pt, 2).sum(axis=1).tolist() == [2.0] * len(pt)


def test_vote_tags_and_f1_hand_example():
    votes = np.array([[1, 0, 1], [1, 1, 0], [1, 0, 1]])
    assert vote_tags(votes, 2).tolist() == [1, 0, 1] and vote_tags(votes, 3).tolist() == [1, 0, 0]
    y = np.array([[1.0, 0.0], [1.0, 1.0]])
    p = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert f1_per_label(y, p).tolist() == pytest.approx([2 / 3, 1.0])


def test_cascade_trained_on_predicted_segments_wins_end_to_end():
    tr, te = make_returns(3000, 0), make_returns(4000, 100)
    route = LogisticRegression(max_iter=500).fit(tr["signals"], tr["seg"]).predict(te["signals"])
    m_true = fit_segment_models(tr["x"], tr["days"], tr["seg"])
    m_pred = fit_segment_models(tr["x"], tr["days"], cross_fitted_segments(tr["signals"], tr["seg"]))
    assert rmse(routed_predict(m_pred, te["x"], route), te["days"]) < rmse(routed_predict(m_true, te["x"], route), te["days"])
    assert rmse(routed_predict(m_true, te["x"], te["seg"]), te["days"]) < 1.5          # known condition: near the noise floor
    one = HistGradientBoostingRegressor(random_state=0).fit(np.c_[tr["x"], tr["seg"]], tr["days"])
    assert rmse(one.predict(np.c_[te["x"], te["seg"]]), te["days"]) < 2.0              # one model with the condition as a feature


def test_upstream_model_training_on_its_outputs():
    amount = np.random.default_rng(0).uniform(0, 100, 3000)
    y = 0.5 * amount
    reads = upstream_reader(amount, 1, 0)
    reads_te = upstream_reader(amount, 1, 5)
    on_truth = LinearRegression().fit(amount[:, None], y)
    on_reads = LinearRegression().fit(reads[:, None], y)
    assert rmse(on_reads.predict(reads_te[:, None]), y) < rmse(on_truth.predict(reads_te[:, None]), y)
    reads2 = upstream_reader(amount, 2, 0)
    reads2_te = upstream_reader(amount, 2, 5)
    retrained = LinearRegression().fit(reads2[:, None], y)
    assert rmse(retrained.predict(reads2_te[:, None]), y) < rmse(on_reads.predict(reads2_te[:, None]), y)


def test_hurdle_beats_single_regressor_on_dry_days():
    tr, te = make_rainfall(3000, 0), make_rainfall(3000, 1)
    dry = te["mm"] == 0
    single = HistGradientBoostingRegressor(random_state=0).fit(tr["x"], tr["mm"]).predict(te["x"])
    hurdle = HurdleModel("true").fit(tr["x"], tr["wet"], tr["mm"]).predict(te["x"])
    assert np.mean(np.abs(hurdle[dry])) < np.mean(np.abs(single[dry]))
    assert np.mean(np.abs(hurdle - te["mm"])) < np.mean(np.abs(single - te["mm"]))
    assert np.all(hurdle >= 0)


def test_bucket_of_edges():
    assert bucket_of(np.array([-1.0, 0.0, 35.0, 35.1]), 0, 35).tolist() == [0, 1, 1, 2]
    x, y = make_heavy_tail(4000, 0)
    assert 0.02 < np.mean(y > 35) < 0.07


def test_neutral_class_accuracy_cap_and_three_class():
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr, te = make_arbitrary_region(4000, 0), make_arbitrary_region(4000, 1)
    cap = binary_accuracy_cap(0.1, 0.1)
    assert cap == pytest.approx(0.6)
    b = HistGradientBoostingClassifier(random_state=0).fit(tr["u"][:, None], tr["binary"])
    assert abs(np.mean(b.predict(te["u"][:, None]) == te["binary"]) - cap) < 0.03
    t = HistGradientBoostingClassifier(random_state=0).fit(tr["u"][:, None], tr["three"])
    assert np.mean(t.predict(te["u"][:, None]) == te["three"]) > 0.95


def test_neutral_helpers_hand_examples():
    assert threshold_labels(np.array([10, 39, 40, 59, 60]), 40, 60).tolist() == [0, 0, 2, 2, 1]
    assert likert_to_classes(np.array([1, 4, 5, 6, 7, 10])).tolist() == [0, 0, 1, 1, 2, 2]
    votes = np.array([5, 4, 3, 2, 1, 0])
    assert neutral_label(votes).tolist() == [0, 0, 2, 2, 1, 1]
    assert majority_label(votes).tolist() == [0, 0, 0, 1, 1, 1]
    assert agreement_weight(votes).tolist() == pytest.approx([1.0, 0.6, 0.2, 0.2, 0.6, 1.0])


def test_bias_init_gives_prior_entropy_loss():
    x, y = make_rare_binary(8000, 0.01, 0)
    first, early = initial_and_early_loss(x, y, True)
    base_first, base_early = initial_and_early_loss(x, y, False)
    assert first == pytest.approx(prior_entropy(y.mean()), abs=1e-4)
    assert base_first == pytest.approx(np.log(2), abs=1e-4)
    assert early < base_early
    assert starting_loss(0.01, bias_init(0.01)) == pytest.approx(prior_entropy(0.01))
    assert starting_loss(0.01, 0.0) == pytest.approx(np.log(2))


def test_downsample_with_weights_restores_ratio():
    x, y = make_rare_binary(40000, 0.02, 0)
    xd, yd, w = downsample_with_weights(x, y, 0.1, 0)
    assert len(yd) < 0.2 * len(y)
    assert (w * yd).sum() / (w * (1 - yd)).sum() == pytest.approx(y.mean() / (1 - y.mean()), rel=0.1)
    assert weighted_class_ratio(0.1, 20, 980) == pytest.approx(20 / 980)


def test_balanced_bagging_beats_single_downsample():
    x, y = make_rare_binary(20000, 0.01, 0)
    xt, yt = make_rare_binary(30000, 0.01, 99)
    tree = DecisionTreeClassifier(max_depth=4, random_state=0)
    rng = np.random.default_rng(1000)
    pos = np.flatnonzero(y == 1)
    idx = np.r_[pos, rng.choice(np.flatnonzero(y == 0), len(pos), replace=False)]
    single = average_precision_score(yt, tree.fit(x[idx], y[idx]).predict_proba(xt)[:, 1])
    bag = average_precision_score(yt, balanced_bagging_scores(tree, x, y, xt, 10, 0))
    assert bag > single


def test_ar1_residual_detector_finds_injected_spikes():
    rng = np.random.default_rng(0)
    e = rng.normal(size=3000)
    s = np.zeros(3000)
    for t in range(1, 3000):
        s[t] = 0.8 * s[t - 1] + e[t]
    phi, sigma = fit_ar1(s[:1500])
    assert phi == pytest.approx(0.8, abs=0.05)
    stream = s[1500:].copy()
    spikes = np.array([100, 400, 900, 1300])
    stream[spikes] += 8
    flags = ar1_residual_flags(stream, phi, sigma, 4.0)
    assert flags[spikes].all() and flags.sum() <= 2 * len(spikes) + 2


def test_kmeans_distance_scores_find_outliers():
    rng = np.random.default_rng(1)
    centres = np.array([[0, 0], [6, 0], [3, 5]])
    normal = centres[rng.integers(3, size=1000)] + rng.normal(0, 0.7, (1000, 2))
    test = np.vstack([centres[rng.integers(3, size=300)] + rng.normal(0, 0.7, (300, 2)), rng.uniform(-3, 9, (20, 2))])
    labels = np.r_[np.zeros(300), np.ones(20)]
    assert roc_auc_score(labels, kmeans_distance_scores(normal, test, 3)) > 0.9


def test_exercise_helpers():
    assert quantile_coverage(np.array([1.0, 2, 3]), np.array([0.0, 0, 0]), np.array([2.5, 2.5, 2.5])) == pytest.approx(2 / 3)
    assert bma_weights(np.array([100.0, 102.0, 110.0])).round(4).tolist() == [0.7275, 0.2676, 0.0049]
    assert hurdle_predictions(np.array([0.3, 0.8]), np.array([10.0, 10.0]), "mean").tolist() == [3.0, 8.0]
    assert hurdle_predictions(np.array([0.3, 0.8]), np.array([10.0, 10.0]), "route").tolist() == [0.0, 10.0]
