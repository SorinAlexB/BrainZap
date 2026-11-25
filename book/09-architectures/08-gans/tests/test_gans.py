import math

import numpy as np
import pytest
import torch

from gan_toy import (d_loss, g_loss_minimax, g_loss_nonsaturating, gan_value, gaussian_pdf,
                     gradient_penalty, js_divergence, make_mlp, mmd2_rbf, mode_report,
                     optimal_discriminator, ring_centers, ring_of_gaussians, sample, train_gan)
from gan_solutions import (dstar_shifted_gaussians, frechet_distance, generator_logit_grads,
                           point_mass_divergences, train_linear_gan)

torch.set_num_threads(1)
X = np.linspace(-10, 10, 20001)
DX = X[1] - X[0]


@pytest.mark.parametrize("mu,sigma", [(2.0, 0.5), (0.0, 1.0), (-1.0, 2.0)])
def test_value_at_optimal_discriminator_is_jsd(mu, sigma):
    p, q = gaussian_pdf(X, 0, 1), gaussian_pdf(X, mu, sigma)
    v = gan_value(optimal_discriminator(p, q), p, q, DX)
    assert v == pytest.approx(-math.log(4) + 2 * js_divergence(p, q, DX), abs=1e-5)


def test_optimal_discriminator_beats_perturbations():
    p, q = gaussian_pdf(X, 0, 1), gaussian_pdf(X, 1.5, 0.7)
    d = optimal_discriminator(p, q)
    best = gan_value(d, p, q, DX)
    rng = np.random.default_rng(0)
    for _ in range(20):
        other = np.clip(d + 0.05 * rng.standard_normal(d.shape), 1e-6, 1 - 1e-6)
        assert gan_value(other, p, q, DX) < best


def test_jsd_matches_scipy_and_bounds():
    from scipy.spatial.distance import jensenshannon
    p, q = gaussian_pdf(X, 0, 1), gaussian_pdf(X, 3, 1)
    jsd = js_divergence(p, q, DX)
    assert jsd == pytest.approx(jensenshannon(p, q) ** 2, rel=1e-6)
    assert 0 < jsd < math.log(2)
    assert js_divergence(p, p, DX) == pytest.approx(0, abs=1e-12)


def test_losses_match_bce_and_autograd():
    g = torch.Generator().manual_seed(0)
    r, f = torch.randn(7, 1, generator=g), torch.randn(7, 1, generator=g)
    bce = torch.nn.BCEWithLogitsLoss()
    assert d_loss(r, f).item() == pytest.approx((bce(r, torch.ones_like(r)) + bce(f, torch.zeros_like(f))).item(), rel=1e-6)
    assert g_loss_nonsaturating(f).item() == pytest.approx(bce(f, torch.ones_like(f)).item(), rel=1e-6)
    assert g_loss_minimax(f).item() == pytest.approx(-bce(f, torch.zeros_like(f)).item(), rel=1e-6)
    # stable for extreme logits
    assert torch.isfinite(g_loss_nonsaturating(torch.tensor([-200.0])))


def test_gradient_penalty_zero_for_unit_slope_linear_critic():
    critic = torch.nn.Linear(2, 1)
    with torch.no_grad():
        critic.weight.copy_(torch.tensor([[0.6, 0.8]]))   # ||w|| = 1
    real, fake = torch.randn(64, 2), torch.randn(64, 2)
    assert gradient_penalty(critic, real, fake).item() == pytest.approx(0, abs=1e-10)
    with torch.no_grad():
        critic.weight.mul_(2)                              # ||w|| = 2 -> penalty (2-1)^2
    assert gradient_penalty(critic, real, fake).item() == pytest.approx(1, abs=1e-6)


def test_ring_data_and_metrics():
    data = ring_of_gaussians(4000, generator=torch.Generator().manual_seed(0))
    covered, hq, counts = mode_report(data, ring_centers(), std=0.1)
    assert covered == 8 and hq > 0.97 and sum(counts) == round(hq * 4000)
    collapsed = ring_centers()[[0]].repeat(4000, 1)
    assert mode_report(collapsed, ring_centers(), std=0.1)[0] == 1
    other = ring_of_gaussians(2000, generator=torch.Generator().manual_seed(1))
    assert mmd2_rbf(data[:2000], other) < 0.01 < mmd2_rbf(collapsed[:2000], other)


def test_gan_learns_the_ring():
    sampler = lambda n, g: ring_of_gaussians(n, generator=g)   # noqa: E731
    res = train_gan(sampler, steps=1500, seed=0)
    fake = sample(res.generator, 4000)
    covered, hq, _ = mode_report(fake, ring_centers(), std=0.1)
    assert covered == 8 and hq > 0.6
    real = ring_of_gaussians(2000, generator=torch.Generator().manual_seed(7))
    assert mmd2_rbf(fake[:2000], real) < 0.08


def test_wgan_critic_estimates_w1():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    critic = make_mlp(1, 64, 1)
    opt = torch.optim.Adam(critic.parameters(), lr=1e-3, betas=(0.5, 0.9))
    for _ in range(400):
        p, q = torch.randn(256, 1, generator=g), 1.5 + torch.randn(256, 1, generator=g)
        loss = critic(q).mean() - critic(p).mean() + 10 * gradient_penalty(critic, p, q, g)
        opt.zero_grad(); loss.backward(); opt.step()
    p, q = torch.randn(20000, 1, generator=g), 1.5 + torch.randn(20000, 1, generator=g)
    with torch.no_grad():
        est = (critic(p).mean() - critic(q).mean()).item()
    assert est == pytest.approx(1.5, rel=0.15)


def test_train_gan_rejects_unknown_loss():
    with pytest.raises(ValueError):
        train_gan(lambda n, g: ring_of_gaussians(n, generator=g), steps=1, loss="hinge")


# ---------------------------------------------------------------- solutions

@pytest.mark.parametrize("s", [0.5, 1.0, -2.0])
def test_ex1_dstar_closed_form(s):
    expected = optimal_discriminator(gaussian_pdf(X, 0, 1), gaussian_pdf(X, s, 1))
    mask = np.abs(X) < 6
    assert np.allclose(dstar_shifted_gaussians(X[mask], s), expected[mask], atol=1e-9)


def test_ex2_point_masses():
    assert point_mass_divergences(0.0) == (0.0, 0.0)
    for t in [0.01, 1.0, -5.0]:
        jsd, w1 = point_mass_divergences(t)
        assert jsd == pytest.approx(math.log(2)) and w1 == pytest.approx(abs(t))


@pytest.mark.parametrize("logit", [-8.0, -1.0, 0.0, 3.0])
def test_ex3_logit_grads_match_autograd(logit):
    l1 = torch.tensor([logit], dtype=torch.float64, requires_grad=True)
    g_loss_minimax(l1).backward()
    l2 = torch.tensor([logit], dtype=torch.float64, requires_grad=True)
    g_loss_nonsaturating(l2).backward()
    mm, ns = generator_logit_grads(logit)
    assert mm == pytest.approx(l1.grad.item(), rel=1e-9)
    assert ns == pytest.approx(l2.grad.item(), rel=1e-9)
    if logit == 0.0:
        assert mm == ns


def test_ex4_frechet_distance():
    assert frechet_distance(1.0, 4.0, -2.0, 1.0) == pytest.approx(9 + (2 - 1) ** 2)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((3, 3))
    cov = A @ A.T + np.eye(3)
    mu = rng.standard_normal(3)
    assert frechet_distance(mu, cov, mu, cov) == pytest.approx(0, abs=1e-8)
    # diagonal covariances: sum over coordinates of (m1-m2)^2 + (s1-s2)^2
    d1, d2 = np.array([1.0, 4.0, 9.0]), np.array([4.0, 1.0, 1.0])
    expected = np.sum((np.sqrt(d1) - np.sqrt(d2)) ** 2)
    assert frechet_distance(np.zeros(3), np.diag(d1), np.zeros(3), np.diag(d2)) == pytest.approx(expected)


def test_ex5_linear_gan_collapses():
    a, b = train_linear_gan(lr=0.002, steps=4000, seed=0)
    assert b == pytest.approx(3.0, abs=0.15)   # the mean is learned
    assert abs(a) < 0.05                        # the spread collapses (true value 0.5)
