import math

import numpy as np
import pytest
import torch

from ddpm_toy import (EpsNet, cosine_schedule, ddim_sample, ddpm_sample, forward_chain, gaussian_eps_oracle,
                      linear_schedule, mmd2_rbf, posterior_coefficients, q_sample, time_embedding, train_ddpm)
from diffusion_solutions import (first_step_below, guided_eps_fn, mixture_eps_oracle, predict_x0,
                                 score_autograd, snr)

# A short schedule whose alpha_bar_T is close to 0, so sampler tests run fast.
SHORT = linear_schedule(T=200, beta_1=1e-4, beta_T=0.1)


def test_schedules_match_formulas():
    lin = linear_schedule()
    assert lin.T == 1000 and lin.betas[0] == 0 and lin.alpha_bars[0] == 1
    np.testing.assert_allclose(lin.betas[1:].numpy(), np.linspace(1e-4, 0.02, 1000))
    np.testing.assert_allclose(lin.alpha_bars.numpy(), np.cumprod(1 - lin.betas.numpy()))
    cos = cosine_schedule()
    t = np.arange(1001)
    f = np.cos((t / 1000 + 0.008) / 1.008 * np.pi / 2) ** 2
    # Agrees with the formula except at the very end, where beta is clamped at 0.999.
    np.testing.assert_allclose(cos.alpha_bars[:990].numpy(), (f / f[0])[:990], rtol=1e-10)
    assert torch.all(cos.betas <= 0.999)


def test_closed_form_matches_step_by_step_chain():
    x0 = torch.tensor([1.5, -0.5], dtype=torch.float64).repeat(20_000, 1)
    chain = forward_chain(x0, SHORT, keep=[20, 100], generator=torch.Generator().manual_seed(0))
    for t, xt in chain.items():
        ab = SHORT.alpha_bars[t].item()
        np.testing.assert_allclose(xt.mean(0).numpy(), math.sqrt(ab) * np.array([1.5, -0.5]), atol=0.03)
        np.testing.assert_allclose(xt.var(0).numpy(), [1 - ab] * 2, rtol=0.05)


def test_q_sample_is_the_closed_form():
    x0 = torch.randn(5, 2, dtype=torch.float64)
    eps = torch.randn(5, 2, dtype=torch.float64)
    t = torch.tensor([1, 10, 50, 100, 200])
    ab = SHORT.alpha_bars[t][:, None]
    torch.testing.assert_close(q_sample(x0, t, eps, SHORT), ab.sqrt() * x0 + (1 - ab).sqrt() * eps)
    torch.testing.assert_close(predict_x0(q_sample(x0, t[:1].repeat(5), eps, SHORT), eps,
                                          SHORT.alpha_bars[1].item()), x0)


@pytest.mark.parametrize("t", [2, 300, 999])
def test_posterior_matches_gaussian_conditioning(t):
    s = linear_schedule()
    ab_t, ab_p, a_t = s.alpha_bars[t].item(), s.alpha_bars[t - 1].item(), s.alphas[t].item()
    # Joint of (x_{t-1}, x_t) given x_0 = 0.7; condition on x_t = -0.4 with the Schur complement.
    x0, xt = 0.7, -0.4
    cov = np.array([[1 - ab_p, math.sqrt(a_t) * (1 - ab_p)], [math.sqrt(a_t) * (1 - ab_p), 1 - ab_t]])
    mean = math.sqrt(ab_p) * x0 + cov[0, 1] / cov[1, 1] * (xt - math.sqrt(ab_t) * x0)
    var = cov[0, 0] - cov[0, 1] ** 2 / cov[1, 1]
    c0, ct, v = posterior_coefficients(s, t)
    assert c0 * x0 + ct * xt == pytest.approx(mean, rel=1e-10)
    assert v == pytest.approx(var, rel=1e-10)
    # The posterior mean written with eps instead of x_0 (the DDPM sampler's formula).
    eps = (xt - math.sqrt(ab_t) * x0) / math.sqrt(1 - ab_t)
    b = s.betas[t].item()
    assert (xt - b / math.sqrt(1 - ab_t) * eps) / math.sqrt(a_t) == pytest.approx(mean, rel=1e-10)


def test_oracle_is_minus_scaled_score():
    mu = torch.tensor([2.0, -1.0], dtype=torch.float64)
    cov = torch.tensor([[1.0, 0.8], [0.8, 0.9]], dtype=torch.float64)
    oracle = gaussian_eps_oracle(mu, cov, SHORT)
    x = torch.randn(7, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    for t in [1, 50, 200]:
        ab = SHORT.alpha_bars[t].item()
        ours = oracle(x, torch.full((7,), t))
        torch.testing.assert_close(ours, -math.sqrt(1 - ab) * score_autograd(mu, cov, ab, x))


def test_samplers_recover_gaussian_with_exact_denoiser():
    mu = torch.tensor([2.0, -1.0], dtype=torch.float64)
    cov = torch.tensor([[1.0, 0.8], [0.8, 0.9]], dtype=torch.float64)
    oracle = gaussian_eps_oracle(mu, cov, SHORT)
    g = torch.Generator().manual_seed(0)
    for s in (ddpm_sample(oracle, SHORT, 10_000, generator=g, dtype=torch.float64),
              ddim_sample(oracle, SHORT, 10_000, n_steps=200, generator=g, dtype=torch.float64)):
        np.testing.assert_allclose(s.mean(0).numpy(), mu.numpy(), atol=0.05)
        np.testing.assert_allclose(torch.cov(s.T).numpy(), cov.numpy(), atol=0.06)


def test_mixture_oracle_reduces_to_gaussian_and_samples_modes():
    x = torch.linspace(-3, 3, 11, dtype=torch.float64)[:, None]
    t = torch.full((11,), 40)
    one = mixture_eps_oracle([1.0], [0.5], [0.7], SHORT)(x, t)
    ref = gaussian_eps_oracle(torch.tensor([0.5], dtype=torch.float64),
                              torch.tensor([[0.49]], dtype=torch.float64), SHORT)(x, t)
    torch.testing.assert_close(one, ref)
    f = mixture_eps_oracle([0.3, 0.7], [-2.0, 1.5], [0.3, 0.5], SHORT)
    s = ddpm_sample(f, SHORT, 10_000, dim=1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    assert ((s + 2).abs() < 0.9).double().mean().item() == pytest.approx(0.3, abs=0.02)
    assert ((s - 1.5).abs() < 1.5).double().mean().item() == pytest.approx(0.7, abs=0.02)


def test_guidance_sharpens_class():
    g = torch.Generator().manual_seed(0)
    s0 = ddpm_sample(guided_eps_fn(0.0, SHORT), SHORT, 10_000, dim=1, generator=g, dtype=torch.float64)
    s3 = ddpm_sample(guided_eps_fn(3.0, SHORT), SHORT, 10_000, dim=1, generator=g, dtype=torch.float64)
    assert s0.mean().item() == pytest.approx(1.0, abs=0.03)
    assert s0.std().item() == pytest.approx(0.5, abs=0.03)
    assert s3.mean().item() > 1.15 and s3.std().item() < 0.47
    assert (s3 < 0).double().mean().item() < (s0 < 0).double().mean().item()


def test_snr_crossings():
    assert first_step_below(linear_schedule()) == 260
    assert first_step_below(cosine_schedule()) == 497
    assert torch.all(torch.diff(snr(linear_schedule())[1:]) < 0)


def test_network_shapes_and_training_reduces_loss():
    emb = time_embedding(torch.tensor([1, 500]), dim=32)
    assert emb.shape == (2, 32) and torch.all(emb.abs() <= 1)
    torch.manual_seed(0)
    data = torch.randn(256, 2) * 0.3 + torch.tensor([1.0, -1.0])
    model = EpsNet(hidden=32)
    assert model(data[:4], torch.tensor([1, 2, 3, 4])).shape == (4, 2)
    losses = train_ddpm(model, data, SHORT, steps=300, batch=128, lr=3e-3, seed=0)
    assert np.mean(losses[-50:]) < np.mean(losses[:50])


def test_mmd_zero_for_same_sample_positive_otherwise():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(300, 2, generator=g)
    assert mmd2_rbf(a, a) == pytest.approx(0.0, abs=1e-6)
    assert mmd2_rbf(a, a + 2.0) > 0.1
