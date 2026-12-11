import math

import numpy as np
import pytest
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from scipy.stats import norm

from dp_mechanisms import (dp_sgd_epsilon, empirical_delta, empirical_epsilon,
                           gaussian_delta, gaussian_epsilon, gaussian_mechanism,
                           gaussian_sigma_classic, laplace_mechanism,
                           randomized_response, randomized_response_estimate,
                           rdp_sampled_gaussian)
from private_learning import (accuracy, add_bias, auc_from_scores, clip_rows,
                              example_losses, fedavg, local_update,
                              membership_advantage, membership_auc,
                              partition_iid, partition_label_skew,
                              per_example_grads, train_dpsgd, train_sgd)
from privacy_solutions import (dp_fedavg_aggregate, laplace_scale_for_mean,
                               max_queries, rr_flip_epsilon, rr_flip_estimate,
                               sigma_for_epsilon, tpr_at_fpr)


@pytest.fixture(scope="module")
def digits():
    X, y = load_digits(return_X_y=True)
    X = add_bias(X / 16)
    return train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)


# --- mechanisms ---------------------------------------------------------------

@pytest.mark.parametrize("eps", [0.5, 1.0, 2.0])
def test_laplace_empirical_epsilon_matches(eps):
    rng = np.random.default_rng(0)
    a = laplace_mechanism(0.0, 1.0, eps, rng, 300_000)
    b = laplace_mechanism(1.0, 1.0, eps, rng, 300_000)
    est = empirical_epsilon(a, b, np.linspace(-1, 2, 13))
    assert abs(est - eps) < 0.08 * max(eps, 1)


def test_laplace_noise_scale():
    rng = np.random.default_rng(1)
    noise = laplace_mechanism(0.0, 2.0, 0.5, rng, 200_000)
    assert abs(noise.std() - math.sqrt(2) * 4.0) < 0.1


def test_gaussian_delta_matches_monte_carlo():
    rng = np.random.default_rng(0)
    sigma, eps = 1.5, 1.0
    a = gaussian_mechanism(0.0, sigma, rng, 400_000)
    b = gaussian_mechanism(1.0, sigma, rng, 400_000)
    exact = gaussian_delta(eps, sigma)
    est = empirical_delta(b, a, eps, np.linspace(-3, 5, 161))
    assert abs(est - exact) < 0.003


def test_gaussian_delta_is_max_over_sets_in_closed_form():
    sigma, eps = 1.2, 0.7
    t = np.linspace(-6, 8, 20001)
    direct = norm.sf(t, loc=1, scale=sigma) - math.exp(eps) * norm.sf(t, loc=0, scale=sigma)
    assert abs(direct.max() - gaussian_delta(eps, sigma)) < 1e-6


def test_classic_calibration_is_safe_but_loose():
    sigma = gaussian_sigma_classic(1.0, 0.5, 1e-5)
    assert gaussian_delta(0.5, sigma) < 1e-5 / 100
    assert gaussian_epsilon(1e-5, sigma) < 0.5


def test_gaussian_epsilon_inverts_delta():
    for sigma in (0.8, 2.0, 5.0):
        eps = gaussian_epsilon(1e-5, sigma)
        assert gaussian_delta(eps, sigma) == pytest.approx(1e-5, rel=1e-3)


def test_classic_calibration_rejects_large_epsilon():
    with pytest.raises(ValueError):
        gaussian_sigma_classic(1.0, 2.0, 1e-5)


def test_randomized_response_probabilities_and_estimator():
    rng = np.random.default_rng(0)
    yes = np.ones(200_000, dtype=bool)
    no = np.zeros(200_000, dtype=bool)
    p_yes = randomized_response(yes, rng).mean()
    p_no = randomized_response(no, rng).mean()
    assert abs(p_yes - 0.75) < 0.005 and abs(p_no - 0.25) < 0.005
    assert abs(math.log(p_yes / p_no) - math.log(3)) < 0.03
    truth = rng.random(200_000) < 0.3
    est = randomized_response_estimate(randomized_response(truth, rng))
    assert abs(est - 0.3) < 0.01


# --- accountant -----------------------------------------------------------------

def test_rdp_edge_cases_and_monotonicity():
    assert rdp_sampled_gaussian(0.0, 1.0, 8) == 0.0
    assert rdp_sampled_gaussian(1.0, 2.0, 8) == pytest.approx(8 / (2 * 4.0))
    vals = [rdp_sampled_gaussian(q, 1.5, 8) for q in (0.01, 0.05, 0.2, 0.5, 1.0)]
    assert vals == sorted(vals)
    assert rdp_sampled_gaussian(0.2, 1.5, 8) < rdp_sampled_gaussian(0.2, 1.0, 8)


def test_rdp_matches_numeric_definition():
    # Renyi divergence of order alpha between (1-q)N(0,s^2)+qN(1,s^2) and N(0,s^2)
    q, s, alpha = 0.1, 1.3, 4
    x = np.linspace(-15, 15, 600_001)
    p0 = norm.pdf(x, 0, s)
    mix = (1 - q) * p0 + q * norm.pdf(x, 1, s)
    integral = np.trapezoid(mix ** alpha / p0 ** (alpha - 1), x)
    assert math.log(integral) / (alpha - 1) == pytest.approx(
        rdp_sampled_gaussian(q, s, alpha), rel=1e-4)


def test_accountant_is_an_upper_bound_on_exact_composition():
    sigma, steps, delta = 4.0, 25, 1e-5
    exact = gaussian_epsilon(delta, sigma / math.sqrt(steps))
    assert dp_sgd_epsilon(1.0, sigma, steps, delta) >= exact
    assert dp_sgd_epsilon(1.0, sigma, steps, delta) < 1.5 * exact


def test_epsilon_trends():
    base = dp_sgd_epsilon(0.05, 1.0, 100, 1e-5)
    assert dp_sgd_epsilon(0.05, 2.0, 100, 1e-5) < base
    assert dp_sgd_epsilon(0.05, 1.0, 400, 1e-5) > base
    assert dp_sgd_epsilon(0.01, 1.0, 100, 1e-5) < base


# --- DP-SGD pieces ---------------------------------------------------------------

def test_per_example_grads_match_autograd(digits):
    Xtr, _, ytr, _ = digits
    rng = np.random.default_rng(0)
    W = rng.normal(size=(10, Xtr.shape[1])) * 0.1
    G = per_example_grads(W, Xtr[:6], ytr[:6])
    for i in range(6):
        Wt = torch.tensor(W, requires_grad=True)
        logits = torch.tensor(Xtr[i:i + 1]) @ Wt.T
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(ytr[i:i + 1]))
        loss.backward()
        np.testing.assert_allclose(G[i], Wt.grad.numpy(), atol=1e-10)


def test_clip_rows_bounds_norm_and_leaves_small_alone():
    rng = np.random.default_rng(0)
    G = rng.normal(size=(20, 3, 4))
    G[0] *= 1e-3
    C = 1.0
    out = clip_rows(G, C)
    norms = np.sqrt((out ** 2).sum(axis=(1, 2)))
    assert (norms <= C + 1e-9).all()
    np.testing.assert_allclose(out[0], G[0])
    big = np.sqrt((G ** 2).sum(axis=(1, 2))) > C
    np.testing.assert_allclose(norms[big], C)


def test_dpsgd_without_noise_or_clipping_is_full_batch_gd(digits):
    Xtr, _, ytr, _ = digits
    X, y = Xtr[:50], ytr[:50]
    rng = np.random.default_rng(0)
    W = train_dpsgd(X, y, 10, 5, 0.3, lot_size=50, clip=1e9, sigma=0.0, rng=rng)
    ref = np.zeros((10, X.shape[1]))
    for _ in range(5):
        ref -= 0.3 * per_example_grads(ref, X, y).mean(axis=0)
    np.testing.assert_allclose(W, ref, atol=1e-12)


def test_dpsgd_learns_with_moderate_noise(digits):
    Xtr, Xte, ytr, yte = digits
    W = train_dpsgd(Xtr, ytr, 10, 150, 2.0, 64, 1.0, 1.0, np.random.default_rng(0))
    assert accuracy(W, Xte, yte) > 0.85


# --- membership inference ----------------------------------------------------------

def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    pos = rng.integers(0, 5, 40).astype(float)
    neg = rng.integers(0, 5, 60).astype(float)
    ref = roc_auc_score(np.r_[np.ones(40), np.zeros(60)], np.r_[pos, neg])
    assert auc_from_scores(pos, neg) == pytest.approx(ref)


def test_untrained_model_leaks_nothing_and_overfit_model_leaks(digits):
    Xtr, Xte, ytr, yte = digits
    Xm, ym = Xtr[:100], ytr[:100]
    W0 = np.zeros((10, Xtr.shape[1]))
    assert membership_auc(W0, Xm, ym, Xte, yte) == pytest.approx(0.5)
    W = train_sgd(Xm, ym, 10, 300, 0.5, 20, np.random.default_rng(1))
    assert membership_auc(W, Xm, ym, Xte, yte) > 0.6
    assert membership_advantage(W, Xm, ym, Xte, yte) > 0.2
    assert (example_losses(W, Xm, ym) < example_losses(W, Xte, yte).mean()).mean() > 0.5


# --- federated averaging --------------------------------------------------------------

def test_partitions_cover_and_are_disjoint(digits):
    _, _, ytr, _ = digits
    rng = np.random.default_rng(0)
    for parts in (partition_iid(len(ytr), 20, rng), partition_label_skew(ytr, 20, 2, rng)):
        allidx = np.sort(np.concatenate(parts))
        np.testing.assert_array_equal(allidx, np.arange(len(ytr)))
    skew = partition_label_skew(ytr, 20, 2, rng)
    assert max(len(set(ytr[p])) for p in skew) <= 4


def test_fedavg_one_full_batch_epoch_equals_centralized_gd_step(digits):
    Xtr, _, ytr, _ = digits
    X, y = Xtr[:200], ytr[:200]
    rng = np.random.default_rng(0)
    parts = partition_iid(200, 7, rng)  # unequal sizes: weights matter
    W, _ = fedavg(X, y, parts, 10, rounds=1, epochs=1, lr=0.5, batch=None,
                  frac=1.0, rng=rng)
    ref = -0.5 * per_example_grads(np.zeros((10, X.shape[1])), X, y).mean(axis=0)
    np.testing.assert_allclose(W, ref, atol=1e-12)


def test_fedavg_single_client_equals_local_training(digits):
    Xtr, _, ytr, _ = digits
    X, y = Xtr[:100], ytr[:100]
    W, _ = fedavg(X, y, [np.arange(100)], 10, 1, 3, 0.2, 10, 1.0, np.random.default_rng(4))
    # fedavg draws the client choice first, then the local shuffles
    rng = np.random.default_rng(4)
    rng.choice(1, size=1, replace=False)
    ref = local_update(np.zeros((10, X.shape[1])), X, y, 3, 0.2, 10, rng)
    np.testing.assert_allclose(W, ref, atol=1e-12)


def test_fedavg_iid_approaches_centralized(digits):
    Xtr, Xte, ytr, yte = digits
    rng = np.random.default_rng(0)
    parts = partition_iid(len(Xtr), 20, rng)
    W, hist = fedavg(Xtr, ytr, parts, 10, 15, 5, 0.1, 10, 1.0, rng,
                     eval_fn=lambda W: accuracy(W, Xte, yte))
    assert len(hist) == 15 and hist[-1] > 0.9


# --- solutions -----------------------------------------------------------------------------

def test_solution_laplace_scale_for_mean():
    assert laplace_scale_for_mean(100, 0, 10, 0.5) == pytest.approx(0.2)


def test_solution_rr_flip():
    assert rr_flip_epsilon(0.75) == pytest.approx(math.log(3))
    rng = np.random.default_rng(0)
    truth = rng.random(100_000) < 0.4
    reports = np.where(rng.random(100_000) < 0.8, truth, ~truth)
    assert abs(rr_flip_estimate(reports, 0.8) - 0.4) < 0.01
    with pytest.raises(ValueError):
        rr_flip_epsilon(0.5)


def test_solution_max_queries():
    assert max_queries(1.0, 5.0) == 3
    # check the claim: 3 queries at eps 1/3 have std sqrt(2)*3 = 4.24 <= 5, 4 do not
    assert math.sqrt(2) * 3 <= 5 < math.sqrt(2) * 4


def test_solution_sigma_for_epsilon():
    s = sigma_for_epsilon(0.05, 100, 1e-5, 3.0)
    assert dp_sgd_epsilon(0.05, s, 100, 1e-5) <= 3.0
    assert dp_sgd_epsilon(0.05, s * 0.97, 100, 1e-5) > 3.0


def test_solution_tpr_at_fpr(digits):
    Xtr, Xte, ytr, yte = digits
    W = train_sgd(Xtr[:100], ytr[:100], 10, 300, 0.5, 20, np.random.default_rng(1))
    lm = example_losses(W, Xtr[:100], ytr[:100])
    ln = example_losses(W, Xte, yte)
    assert tpr_at_fpr(lm, ln, 0.01) <= tpr_at_fpr(lm, ln, 0.5)
    assert 0 <= tpr_at_fpr(lm, ln, 0.01) <= 1
    # the guarantee: the threshold used keeps FPR <= target, and the TPR is the brute-force optimum
    for target in (0.01, 0.05, 0.3):
        got = tpr_at_fpr(lm, ln, target)
        best = max((lm < t).mean() for t in np.r_[np.unique(ln), np.inf] if (ln < t).mean() <= target)
        assert np.isclose(got, best)
        k = int(np.floor(target * len(ln) + 1e-9))
        t = np.sort(ln)[k]
        assert (ln < t).mean() <= target


def test_solution_dp_fedavg_aggregate():
    rng = np.random.default_rng(0)
    W = np.zeros((2, 3))
    clients = [rng.normal(size=(2, 3)) for _ in range(5)]
    plain = dp_fedavg_aggregate(W, clients, 1e9, 0.0, rng)
    np.testing.assert_allclose(plain, np.mean(clients, axis=0))
    clipped = dp_fedavg_aggregate(W, clients, 0.1, 0.0, rng)
    assert np.linalg.norm(clipped - W) <= 0.1 + 1e-12


# ---------- retention, k-anonymity and a linkage attack
def test_retention_leaves_nothing_older_than_cutoff_and_is_idempotent():
    from data_retention import apply_retention, make_event_db
    conn = make_event_db(3000, 365, seed=1)
    total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    first = apply_retention(conn, today=364, keep_days=60)
    assert conn.execute("SELECT COUNT(*) FROM events WHERE day < 304").fetchone()[0] == 0
    assert first["deleted"] + first["kept"] == total
    assert conn.execute("SELECT SUM(n) FROM daily_counts").fetchone()[0] == first["deleted"]
    assert apply_retention(conn, 364, 60)["deleted"] == 0
    later = apply_retention(conn, today=380, keep_days=60)          # the cutoff moves, more rows roll up
    assert later["deleted"] > 0
    assert conn.execute("SELECT SUM(n) FROM daily_counts").fetchone()[0] == first["deleted"] + later["deleted"]


def test_generalised_table_is_k_anonymous_and_linkage_succeeds_before_fails_after():
    from data_retention import generalise, generalise_until_k, k_of, linkage_attack, make_people
    people = make_people(1200, seed=2)
    assert k_of(people) == 1
    raw = linkage_attack(people, people)
    assert raw["re_identified"] > 0.5 * len(people) and raw["correct"] == raw["re_identified"]
    for k in (2, 5, 20):
        released, (zd, band) = generalise_until_k(people, k)
        assert k_of(released) >= k
        assert linkage_attack(released, generalise(people, zd, band))["re_identified"] == 0
    with pytest.raises(ValueError):
        generalise_until_k(people, 10_000)
    assert generalise(people[:1], 3, 10)[0]["zip"] == people[0]["zip"][:3]
