import itertools

import numpy as np
import pytest

from hmm_scratch import (backward, baum_welch, brute_force, casino_hmm, check_params, forward,
                         forward_log, joint_log_prob, posteriors, sample, viterbi)
from hmm_solutions import (fit_gaussian_hmm, gaussian_hmm_forward, impossible_posterior_example,
                           prob_two_sixes, sample_posterior_paths)


def random_hmm(K, M, rng):
    return rng.dirichlet(np.ones(K)), rng.dirichlet(np.ones(K), size=K), rng.dirichlet(np.ones(M), size=K)


@pytest.mark.parametrize("seed", range(5))
def test_forward_backward_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    pi, A, B = random_hmm(3, 4, rng)
    _, x = sample(pi, A, B, 7, rng)
    ll_bf, gamma_bf, _, _ = brute_force(pi, A, B, x)
    gamma, xi, ll = posteriors(pi, A, B, x)
    assert ll == pytest.approx(ll_bf, abs=1e-10)
    assert forward_log(pi, A, B, x) == pytest.approx(ll_bf, abs=1e-10)
    np.testing.assert_allclose(gamma, gamma_bf, atol=1e-10)
    np.testing.assert_allclose(xi.sum(axis=2), gamma[:-1], atol=1e-10)   # xi marginalizes to gamma


@pytest.mark.parametrize("seed", range(5))
def test_viterbi_matches_brute_force(seed):
    rng = np.random.default_rng(10 + seed)
    pi, A, B = random_hmm(3, 3, rng)
    _, x = sample(pi, A, B, 8, rng)
    _, _, best, best_lp = brute_force(pi, A, B, x)
    path, lp = viterbi(pi, A, B, x)
    assert lp == pytest.approx(best_lp, abs=1e-10)
    assert joint_log_prob(pi, A, B, path, x) == pytest.approx(best_lp, abs=1e-10)


def test_scaling_handles_long_sequences():
    pi, A, B = casino_hmm()
    _, x = sample(pi, A, B, 3000, np.random.default_rng(0))
    _, c, ll = forward(pi, A, B, x)
    assert np.isfinite(ll) and ll < -3000
    assert ll == pytest.approx(forward_log(pi, A, B, x), rel=1e-12)
    beta = backward(A, B, x, c)
    assert np.all(np.isfinite(beta))


def test_baum_welch_monotone_and_recovers_emissions():
    pi, A, B = casino_hmm()
    _, x = sample(pi, A, B, 1500, np.random.default_rng(1))
    init = (np.array([0.5, 0.5]), np.array([[0.8, 0.2], [0.2, 0.8]]),
            np.vstack([np.full(6, 1 / 6), [0.15] * 5 + [0.25]]))
    pi_h, A_h, B_h, hist = baum_welch(x, 2, 6, n_iter=150, init=init)
    assert np.all(np.diff(hist) >= -1e-8)
    assert hist[-1] >= forward(pi, A, B, x)[2] - 5          # near or above the truth's likelihood
    assert abs(B_h[1, 5] - 0.5) < 0.08
    check_params(pi_h, A_h, B_h)
    # random restarts are also monotone
    for s in range(2):
        assert np.all(np.diff(baum_welch(x[:400], 2, 6, n_iter=30, seed=s)[3]) >= -1e-8)


def test_check_params_rejects_bad_input():
    pi, A, B = casino_hmm()
    with pytest.raises(ValueError):
        check_params(pi, A.T * 2, B)
    with pytest.raises(ValueError):
        check_params(pi, A, B[:, :3])


def test_exercise_two_sixes_and_ffbs():
    pi, A, B = casino_hmm()
    x = np.array([5, 5])
    assert prob_two_sixes() == pytest.approx(np.exp(forward(pi, A, B, x)[2]))
    assert prob_two_sixes() == pytest.approx(0.1319444, abs=1e-6)
    rng = np.random.default_rng(2)
    pi3, A3, B3 = random_hmm(2, 3, rng)
    _, x5 = sample(pi3, A3, B3, 5, rng)
    paths = sample_posterior_paths(pi3, A3, B3, x5, 20_000, seed=3)
    ll = forward(pi3, A3, B3, x5)[2]
    for z in itertools.product(range(2), repeat=5):
        exact = np.exp(joint_log_prob(pi3, A3, B3, np.array(z), x5) - ll)
        freq = np.mean(np.all(paths == z, axis=1))
        assert abs(freq - exact) < 4 * np.sqrt(exact * (1 - exact) / 20_000) + 1e-3


def test_exercise_impossible_posterior_path():
    pi, A, B, x = impossible_posterior_example()
    gamma, _, _ = posteriors(pi, A, B, x)
    post_path = gamma.argmax(axis=1)
    assert A[post_path[0], post_path[1]] == 0
    vpath, lp = viterbi(pi, A, B, x)
    assert np.isfinite(lp) and A[vpath[0], vpath[1]] > 0


def test_exercise_gaussian_hmm():
    rng = np.random.default_rng(4)
    A = np.array([[0.97, 0.03], [0.05, 0.95]])
    z = [0]
    for _ in range(1199):
        z.append(rng.choice(2, p=A[z[-1]]))
    z = np.array(z)
    y = rng.normal(0, np.where(z == 0, 0.5, 2.0))
    init = (np.array([0.5, 0.5]), np.array([[0.9, 0.1], [0.1, 0.9]]), np.array([0.1, -0.1]), np.array([0.8, 1.5]))
    (pi_h, A_h, mu_h, sd_h), hist = fit_gaussian_hmm(y, init, n_iter=80)
    assert np.all(np.diff(hist) >= -1e-8)
    np.testing.assert_allclose(np.sort(sd_h), [0.5, 2.0], atol=0.15)
    assert gaussian_hmm_forward(pi_h, A_h, mu_h, sd_h, y)[2] == pytest.approx(hist[-1], abs=1.0)
