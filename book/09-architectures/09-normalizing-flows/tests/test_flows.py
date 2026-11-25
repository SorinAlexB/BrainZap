import math

import numpy as np
import pytest
import torch
from scipy import stats

from flows_scratch import (AffineCoupling, PlanarFlow, RealNVP, logdet_bruteforce,
                           std_normal_logpdf, train_flow)
from flows_solutions import (additive_coupling, additive_coupling_inverse, affine_flow_log_prob,
                             exact_trace, fit_affine_flow, hutchinson_trace, lognormal_pdf,
                             planar_fold_points)

torch.set_num_threads(1)


def random_coupling(mask, seed=0, scale=0.3):
    torch.manual_seed(seed)
    layer = AffineCoupling(torch.tensor(mask), hidden=16)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, scale)
    return layer


def test_std_normal_logpdf_matches_scipy():
    z = torch.randn(10, 3, dtype=torch.float64)
    ref = stats.multivariate_normal(np.zeros(3), np.eye(3)).logpdf(z.numpy())
    assert np.allclose(std_normal_logpdf(z).numpy(), ref)


@pytest.mark.parametrize("mask", [[1.0, 0.0], [0.0, 1.0]])
def test_coupling_logdet_and_inverse(mask):
    layer = random_coupling(mask)
    x = torch.randn(16, 2)
    y, ld = layer(x)
    assert torch.allclose(ld, logdet_bruteforce(layer, x), atol=1e-5)
    assert torch.allclose(layer.inverse(y), x, atol=1e-5)
    keep = int(mask.index(1.0))
    assert torch.equal(y[:, keep], x[:, keep])


def test_new_coupling_is_identity():
    layer = AffineCoupling(torch.tensor([1.0, 0.0]))
    x = torch.randn(5, 2)
    y, ld = layer(x)
    assert torch.equal(y, x) and torch.all(ld == 0)


def test_realnvp_density_and_training():
    from sklearn.datasets import make_moons
    X, _ = make_moons(1500, noise=0.05, random_state=1)
    X = torch.tensor((X - X.mean(0)) / X.std(0), dtype=torch.float32)
    torch.manual_seed(0)
    flow = RealNVP(n_layers=6, hidden=32)
    losses = train_flow(flow, X[:1000], steps=600, seed=0)
    assert np.mean(losses[-50:]) < losses[0] - 0.8
    gauss = torch.distributions.MultivariateNormal(X[:1000].mean(0), torch.cov(X[:1000].T))
    with torch.no_grad():
        flow_nll = -flow.log_prob(X[1000:]).mean().item()
        gauss_nll = -gauss.log_prob(X[1000:]).mean().item()
        assert flow_nll < gauss_nll - 0.5
        xs = torch.linspace(-4, 4, 301)
        grid = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)
        total = flow.log_prob(grid).exp().sum().item() * (xs[1] - xs[0]).item() ** 2
    assert total == pytest.approx(1.0, abs=0.01)
    pts = X[:4]
    assert torch.allclose(flow(pts)[1], logdet_bruteforce(flow, pts), atol=1e-4)
    with torch.no_grad():
        assert torch.allclose(flow.inverse(flow(X)[0]), X, atol=1e-4)
        s = flow.sample(2000, generator=torch.Generator().manual_seed(0))
    near = (torch.cdist(s, X).min(1).values < 0.25).float().mean().item()
    assert near > 0.9


def test_planar_logdet_and_constraint():
    for seed in range(3):
        torch.manual_seed(seed)
        f = PlanarFlow(2)
        with torch.no_grad():
            f.u.copy_(-3 * f.w)          # raw u violates w.u >= -1
        assert (f.w @ f.u_hat()).item() >= -1
        z = torch.randn(8, 2)
        assert torch.allclose(f(z)[1], logdet_bruteforce(f, z), atol=1e-5)


# ---------------------------------------------------------------- solutions

def test_ex1_lognormal():
    x = np.array([0.1, 0.7, 1.0, 3.0, 10.0])
    for mu, sigma in [(0.0, 1.0), (1.0, 0.5)]:
        ref = stats.lognorm(s=sigma, scale=math.exp(mu)).pdf(x)
        assert np.allclose(lognormal_pdf(x, mu, sigma), ref, rtol=1e-12)


def test_ex2_additive_coupling_volume_preserving():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
    mask = torch.tensor([0.0, 1.0])
    fn = lambda v: additive_coupling(v, net, mask)   # noqa: E731
    x = torch.randn(6, 2)
    assert torch.allclose(logdet_bruteforce(fn, x), torch.zeros(6), atol=1e-6)
    assert torch.allclose(additive_coupling_inverse(fn(x), net, mask), x, atol=1e-6)


def test_ex3_affine_flow_is_gaussian_mle():
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([1.0, -2.0, 0.5], [[2, 0.3, 0], [0.3, 1, 0.2], [0, 0.2, 0.5]], 500)
    A, c = fit_affine_flow(X)
    ref = stats.multivariate_normal(X.mean(0), np.cov(X.T, bias=True)).logpdf(X)
    assert np.allclose(affine_flow_log_prob(X, A, c), ref)
    # MLE: perturbing A lowers the average log-likelihood
    base = affine_flow_log_prob(X, A, c).mean()
    assert affine_flow_log_prob(X, A * 1.05, c).mean() < base


def test_ex4_planar_fold():
    pts = planar_fold_points()
    assert len(set(round(p, 6) for p in pts)) == 3
    for z in pts:
        assert z - 2 * math.tanh(z) == pytest.approx(0, abs=1e-10)
    assert pts[2] == pytest.approx(1.915, abs=1e-3)


def test_ex5_hutchinson():
    torch.manual_seed(0)
    W = torch.randn(5, 5, dtype=torch.float64)
    fn = lambda x: torch.tanh(x @ W.T)   # noqa: E731
    x = torch.randn(3, 5, dtype=torch.float64)
    exact = exact_trace(fn, x)
    J = torch.stack([torch.autograd.functional.jacobian(lambda v: fn(v[None])[0], xi) for xi in x])
    assert torch.allclose(exact, torch.diagonal(J, dim1=1, dim2=2).sum(1))
    est = hutchinson_trace(fn, x, n_probes=4000, seed=1)
    assert torch.allclose(est, exact, atol=0.15)
    # standard error shrinks like 1/sqrt(n)
    few = torch.stack([hutchinson_trace(fn, x, 4, seed=s) for s in range(200)])
    many = torch.stack([hutchinson_trace(fn, x, 64, seed=s) for s in range(200)])
    ratio = (few.std(0) / many.std(0)).mean().item()
    assert 2.5 < ratio < 6.0          # sqrt(64 / 4) = 4
    # diagonal Jacobian: zero variance with Rademacher probes
    diag = lambda x: torch.sin(x)     # noqa: E731
    assert torch.allclose(hutchinson_trace(diag, x, 1, seed=3), exact_trace(diag, x))
