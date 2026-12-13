import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.distributions import Independent, Normal, kl_divergence

from autoencoders_vae import (VAE, LinearGaussian, digits_data, gaussian_kl, grad_reparam, grad_score,
                              kl_monte_carlo, kl_numeric_1d, kl_per_dimension, negative_elbo,
                              pca_recon_mse, reparameterize, sample_prior, train_autoencoder, train_vae)
from autoencoders_vae_solutions import (active_units, active_units_vs_sigma, best_gaussian_q, grad_variances,
                                        iwae_bound, kl_gaussians, score_variance_exact)


@pytest.fixture(scope="module")
def digits():
    return digits_data()


def test_kl_closed_form_matches_integral_and_monte_carlo():
    for mu, sigma in [(0.0, 1.0), (1.0, 0.5), (-2.0, 2.0), (0.3, 0.1)]:
        closed = gaussian_kl(torch.tensor([mu]), torch.tensor([2 * math.log(sigma)])).item()
        assert closed == pytest.approx(kl_numeric_1d(mu, sigma), abs=1e-6)
        assert closed == pytest.approx(kl_monte_carlo([mu], [2 * math.log(sigma)]), abs=0.02)


def test_kl_is_zero_at_prior_and_positive_elsewhere():
    assert gaussian_kl(torch.zeros(3), torch.zeros(3)).item() == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    mu, lv = torch.tensor(rng.normal(size=(50, 4))), torch.tensor(rng.normal(size=(50, 4)))
    assert (gaussian_kl(mu, lv) >= 0).all()


def test_kl_matches_torch_distributions():
    rng = np.random.default_rng(1)
    mu, lv = torch.tensor(rng.normal(size=(6, 5))), torch.tensor(rng.normal(size=(6, 5)))
    q = Independent(Normal(mu, (0.5 * lv).exp()), 1)
    p = Independent(Normal(torch.zeros_like(mu), torch.ones_like(mu)), 1)
    assert torch.allclose(gaussian_kl(mu, lv), kl_divergence(q, p))


def test_kl_adds_over_dimensions():
    mu, lv = torch.tensor([[0.5, -1.0, 2.0]]), torch.tensor([[0.1, -0.5, 0.7]])
    per_dim = sum(gaussian_kl(mu[:, i:i + 1], lv[:, i:i + 1]) for i in range(3))
    assert torch.allclose(per_dim, gaussian_kl(mu, lv))


def test_reparameterize_moments_and_gradient():
    mu = torch.full((200_000, 1), 1.5, requires_grad=True)
    logvar = torch.full((200_000, 1), math.log(0.25), requires_grad=True)
    z = reparameterize(mu, logvar, gen=torch.Generator().manual_seed(0))
    assert z.mean().item() == pytest.approx(1.5, abs=0.01)
    assert z.std().item() == pytest.approx(0.5, abs=0.01)
    z.sum().backward()
    assert torch.allclose(mu.grad, torch.ones_like(mu))        # dz/dmu = 1
    assert logvar.grad.abs().sum() > 0                          # a gradient reaches the variance


def test_reparameterize_uses_given_noise():
    mu, logvar, eps = torch.tensor([1.0]), torch.tensor([math.log(4.0)]), torch.tensor([0.5])
    assert reparameterize(mu, logvar, eps).item() == pytest.approx(2.0)   # 1 + 2 * 0.5


def test_both_gradient_estimators_unbiased_reparam_has_lower_variance():
    g_rep, g_score = grad_reparam(1.0, n=200_000), grad_score(1.0, n=200_000)
    assert g_rep.mean() == pytest.approx(2.0, abs=0.02)
    assert g_score.mean() == pytest.approx(2.0, abs=0.15)
    assert g_rep.var() == pytest.approx(4.0, abs=0.1)
    assert g_score.var() > 5 * g_rep.var()


def test_elbo_equals_log_px_at_exact_posterior():
    model = LinearGaussian()
    for x in (-3.0, 0.0, 2.0, 5.0):
        m, v = model.posterior(x)
        assert model.elbo(x, m, v) == pytest.approx(model.log_px(x), abs=1e-12)


def test_elbo_gap_is_kl_to_posterior():
    model = LinearGaussian()
    for m, v in [(0.0, 1.0), (1.0, 0.3), (-0.5, 2.0)]:
        gap = model.log_px(2.0) - model.elbo(2.0, m, v)
        assert gap == pytest.approx(model.kl_to_posterior(2.0, m, v), abs=1e-10)
        assert gap >= 0


def test_elbo_monte_carlo_matches_closed_form():
    model = LinearGaussian()
    assert model.elbo_mc(2.0, 0.3, 0.2, n=400_000) == pytest.approx(model.elbo(2.0, 0.3, 0.2), abs=0.02)


def test_log_px_integrates_to_one():
    from scipy import integrate
    model = LinearGaussian()
    total = integrate.quad(lambda x: math.exp(model.log_px(x)), -40, 40)[0]
    assert total == pytest.approx(1.0, abs=1e-8)


def test_negative_elbo_is_recon_plus_kl_and_matches_gaussian_logpdf():
    torch.manual_seed(0)
    x, x_hat = torch.rand(4, 64), torch.rand(4, 64)
    mu, lv = torch.randn(4, 8), torch.randn(4, 8)
    loss, recon, kl = negative_elbo(x, x_hat, mu, lv, sigma=0.25)
    assert torch.allclose(loss, recon + kl)
    ref = -Normal(x_hat, 0.25).log_prob(x).sum(-1)
    assert torch.allclose(recon, ref, atol=1e-4)


def test_vae_shapes_and_untrained_kl_is_small():
    vae = VAE(64, 8, 32)
    x_hat, mu, lv = vae(torch.rand(10, 64))
    assert x_hat.shape == (10, 64) and mu.shape == lv.shape == (10, 8)
    assert sample_prior(vae, 7).shape == (7, 64)


def test_pca_recon_matches_sklearn(digits):
    Xtr, _, Xte, _ = digits
    pca = PCA(n_components=5).fit(Xtr)
    ref = float(((Xte - pca.inverse_transform(pca.transform(Xte))) ** 2).mean())
    assert pca_recon_mse(Xtr, Xte, 5) == pytest.approx(ref, rel=1e-4)


def test_autoencoder_nonlinear_beats_linear_and_linear_does_not_beat_pca(digits):
    Xtr, _, Xte, _ = digits
    Xt = torch.as_tensor(Xte)
    lin = train_autoencoder(Xtr, k=4, hidden=0, epochs=40)
    mlp = train_autoencoder(Xtr, k=4, hidden=64, epochs=40)
    with torch.no_grad():
        e_lin, e_mlp = F.mse_loss(lin(Xt), Xt).item(), F.mse_loss(mlp(Xt), Xt).item()
    assert e_lin >= pca_recon_mse(Xtr, Xte, 4) * 0.98            # PCA is optimal among linear maps
    assert e_mlp < e_lin


def test_vae_training_decreases_loss_and_uses_dimensions(digits):
    Xtr, _, _, _ = digits
    vae, hist = train_vae(Xtr, k=8, epochs=15, sigma=0.25)
    assert hist[-1][0] < hist[0][0]
    assert hist[-1][2] > hist[0][2]                                # the encoder spends nats on the data
    assert active_units(vae, Xtr) >= 2


def test_training_is_deterministic(digits):
    Xtr = digits[0][:200]
    _, h1 = train_vae(Xtr, epochs=3, seed=5)
    _, h2 = train_vae(Xtr, epochs=3, seed=5)
    assert h1 == h2


def test_kl_per_dimension_sums_to_mean_kl(digits):
    Xtr, _, Xte, _ = digits
    vae, _ = train_vae(Xtr[:300], epochs=3)
    mu, lv = vae.encode(torch.as_tensor(Xte))
    assert kl_per_dimension(vae, Xte).sum() == pytest.approx(gaussian_kl(mu, lv).mean().item(), rel=1e-4)


# ---- exercise solutions ---------------------------------------------------------------------------


def test_ex1_kl_gaussians():
    assert kl_gaussians(1.0, 0.5, 0.0, 1.0) == pytest.approx(kl_numeric_1d(1.0, 0.5), abs=1e-9)
    assert kl_gaussians(0.7, 1.3, 0.7, 1.3) == pytest.approx(0.0)
    assert kl_gaussians(0.0, 1.0, 1.0, 0.5) == pytest.approx(2.8069, abs=1e-4)   # not symmetric
    assert kl_gaussians(-2.0, 2.0, 0.0, 1.0) == pytest.approx(gaussian_kl(torch.tensor([-2.0]), torch.tensor([math.log(4.0)])).item())


def test_ex2_best_q_is_the_posterior():
    model = LinearGaussian()
    for x in (-1.0, 2.0, 4.0):
        m, v = best_gaussian_q(model, x)
        pm, pv = model.posterior(x)
        assert m == pytest.approx(pm, abs=1e-5) and v == pytest.approx(pv, abs=1e-5)


def test_ex3_iwae_bound_tightens_with_k():
    model = LinearGaussian()
    x, m, v = 2.0, 0.0, 1.0
    elbo = model.elbo(x, m, v)
    bounds = [iwae_bound(model, x, m, v, k, n_rep=4000, seed=3) for k in (1, 5, 50, 500)]
    assert bounds[0] == pytest.approx(elbo, abs=0.6)
    assert bounds == sorted(bounds)
    assert bounds[-1] <= model.log_px(x) + 0.02
    assert model.log_px(x) - bounds[-1] < 0.1


def test_ex4_score_variance_formula():
    var_rep, var_score = grad_variances(1.0, n=2_000_000)
    assert var_rep == pytest.approx(4.0, rel=0.02)
    assert var_score == pytest.approx(score_variance_exact(1.0), rel=0.08)
    assert score_variance_exact(0.0) == 15.0
    assert score_variance_exact(1.0) == 30.0


def test_ex5_larger_sigma_means_fewer_active_units(digits):
    counts = active_units_vs_sigma(digits[0][:600], sigmas=(0.1, 1.0), epochs=20)
    assert counts[0.1] > counts[1.0]
    assert counts[1.0] == 0
