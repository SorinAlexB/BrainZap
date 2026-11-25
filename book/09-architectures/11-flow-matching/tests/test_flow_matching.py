import math

import numpy as np
import pytest
import torch
from scipy import stats
from sklearn.datasets import make_moons

from flow_matching_toy import (VelocityNet, cfm_loss, divergence, euler_sample,
                               gaussian_velocity_oracle, interpolate, log_prob_ode, midpoint_sample,
                               mmd2_rbf, near_data, straightness, train_cfm)
from flow_matching_solutions import (brute_force_pairing_cost, empirical_velocity, gaussian_flow_1d,
                                     gaussian_x0_posterior_mean, ot_conditional_field, ot_pairing,
                                     ot_path, ot_path_velocity, reflow_velocity_1d, train_cfm_ot,
                                     velocity_from_eps)

MU = torch.tensor([2.0, -1.0], dtype=torch.float64)
COV = torch.tensor([[1.0, 0.8], [0.8, 0.9]], dtype=torch.float64)


def moons(n=1000, seed=0):
    X, _ = make_moons(n, noise=0.05, random_state=seed)
    X = (X - X.mean(0)) / X.std(0)
    return torch.tensor(X, dtype=torch.float32)


def test_interpolate_endpoints():
    x0, x1 = torch.randn(5, 2), torch.randn(5, 2)
    assert torch.allclose(interpolate(x0, x1, torch.zeros(5)), x0)
    assert torch.allclose(interpolate(x0, x1, torch.ones(5)), x1)


def test_oracle_endpoint_values():
    v = gaussian_velocity_oracle(MU, COV)
    x = torch.randn(7, 2, dtype=torch.float64)
    assert torch.allclose(v(x, torch.zeros(7, dtype=torch.float64)), MU - x)
    assert torch.allclose(v(x, torch.ones(7, dtype=torch.float64)), x)


def test_oracle_satisfies_covariance_ode():
    """For a linear field v = mu + A_t (x - t mu): dC/dt = A C + C A^T and d(mean)/dt = mu."""
    v = gaussian_velocity_oracle(MU, COV)
    eye = torch.eye(2, dtype=torch.float64)
    for t in [0.1, 0.4, 0.8]:
        c = (1 - t) ** 2 * eye + t ** 2 * COV
        dc = -2 * (1 - t) * eye + 2 * t * COV
        # Recover A_t from the field by evaluating it at basis points.
        tt = torch.full((3,), t, dtype=torch.float64)
        pts = torch.stack([t * MU, t * MU + eye[0], t * MU + eye[1]])
        out = v(pts, tt)
        assert torch.allclose(out[0], MU)
        a = torch.stack([out[1] - MU, out[2] - MU], dim=1)
        assert torch.allclose(a @ c + c @ a.T, dc, atol=1e-12)


def test_oracle_flow_reaches_target_distribution():
    v = gaussian_velocity_oracle(MU, COV)
    z = torch.randn(40_000, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    s = midpoint_sample(v, z, 50)
    assert torch.allclose(s.mean(0), MU, atol=0.03)
    assert torch.allclose(torch.cov(s.T), COV, atol=0.03)


def test_one_euler_step_returns_the_mean():
    v = gaussian_velocity_oracle(MU, COV)
    z = torch.randn(100, 2, dtype=torch.float64)
    assert torch.allclose(euler_sample(v, z, 1), MU.expand(100, 2))


def test_cfm_minus_fm_is_constant():
    g = torch.Generator().manual_seed(1)
    n = 200_000
    v = gaussian_velocity_oracle(MU, COV)
    x0 = torch.randn(n, 2, generator=g, dtype=torch.float64)
    x1 = MU + torch.randn(n, 2, generator=g, dtype=torch.float64) @ torch.linalg.cholesky(COV).T
    t = torch.rand(n, generator=g, dtype=torch.float64)
    xt = interpolate(x0, x1, t)
    target = v(xt, t)
    diffs = []
    for f in [v, lambda x, t: torch.zeros_like(x), lambda x, t: 2 * x + 1]:
        diffs.append(cfm_loss(f, x0, x1, t).item() - ((f(xt, t) - target) ** 2).sum(-1).mean().item())
    assert max(diffs) - min(diffs) < 0.03


def test_divergence_matches_jacobian_trace():
    torch.manual_seed(0)
    net = VelocityNet(hidden=16).double()
    x = torch.randn(5, 2, dtype=torch.float64)
    t = torch.rand(5, dtype=torch.float64)
    _, div = divergence(net, x, t)
    for i in range(5):
        jac = torch.autograd.functional.jacobian(lambda xx: net(xx[None], t[i:i + 1])[0], x[i])
        assert div[i].item() == pytest.approx(torch.trace(jac).item(), abs=1e-10)


def test_log_prob_ode_matches_gaussian_density():
    v = gaussian_velocity_oracle(MU, COV)
    x = torch.tensor([[2.0, -1.0], [0.0, 0.0], [3.0, 0.5], [1.0, -2.0]], dtype=torch.float64)
    ref = stats.multivariate_normal(MU.numpy(), COV.numpy()).logpdf(x.numpy())
    assert np.allclose(log_prob_ode(v, x, 60).numpy(), ref, atol=1e-5)


def test_straightness_zero_for_constant_field():
    z = torch.randn(50, 2)
    assert straightness(lambda x, t: torch.ones_like(x), z) == pytest.approx(0.0, abs=1e-10)
    assert straightness(gaussian_velocity_oracle(MU, COV), z.double()) > 0.01


def test_training_learns_moons():
    data = moons()
    torch.manual_seed(0)
    model = VelocityNet(hidden=64)
    losses = train_cfm(model, data, steps=600, batch=256, lr=3e-3, seed=0)
    assert np.mean(losses[-100:]) < np.mean(losses[:50])
    model.eval()
    z = torch.randn(500, 2, generator=torch.Generator().manual_seed(1))
    s = euler_sample(model, z, 50)
    assert near_data(s, data) > 0.6
    assert mmd2_rbf(s, data) < mmd2_rbf(z, data)


def test_reflow_noise_pairs_are_used():
    data = torch.randn(64, 2)
    noise = torch.randn(64, 2)
    model = VelocityNet(hidden=8)
    losses = train_cfm(model, data, steps=3, batch=8, noise=noise)
    assert len(losses) == 3 and all(math.isfinite(l) for l in losses)


# ---------------------------------------------------------------- solutions

def test_ex1_ot_path():
    torch.manual_seed(0)
    x0, x1 = torch.randn(6, 2, dtype=torch.float64), torch.randn(6, 2, dtype=torch.float64)
    t = torch.rand(6, dtype=torch.float64) * 0.9
    for s in [0.0, 0.01, 0.3]:
        h = 1e-6
        fd = (ot_path(x0, x1, t + h, s) - ot_path(x0, x1, t - h, s)) / (2 * h)
        u = ot_path_velocity(x0, x1, t, s)
        assert torch.allclose(fd, u, atol=1e-8)
        assert torch.allclose(ot_conditional_field(ot_path(x0, x1, t, s), x1, t, s), u)
    assert torch.allclose(ot_path_velocity(x0, x1, t, 0.0), x1 - x0)


def test_ex2_velocity_from_eps():
    v = gaussian_velocity_oracle(MU, COV)
    x = torch.randn(10, 2, dtype=torch.float64)
    t = torch.rand(10, dtype=torch.float64) * 0.9 + 0.05
    eps = gaussian_x0_posterior_mean(MU, COV, x, t)
    assert torch.allclose(velocity_from_eps(x, t, eps), v(x, t))


def test_ex3_empirical_field_memorises():
    pts = moons(200)
    v = empirical_velocity(pts)
    z = torch.randn(300, 2, generator=torch.Generator().manual_seed(0))
    s = euler_sample(v, z, 200)
    assert (torch.cdist(s, pts).min(1).values < 0.01).float().mean() > 0.95


def test_ex3_empirical_field_is_posterior_average():
    pts = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    v = empirical_velocity(pts)
    x = torch.tensor([[0.0, 0.3]])
    t = torch.tensor([0.5])
    # Symmetric point: equal weights, so v = (mean(a) - x) / (1 - t).
    assert torch.allclose(v(x, t), (pts.mean(0) - x) / 0.5)


def test_ex4_ot_pairing_is_optimal():
    g = torch.Generator().manual_seed(0)
    for _ in range(5):
        x0, x1 = torch.randn(6, 2, generator=g), torch.randn(6, 2, generator=g)
        p = ot_pairing(x0, x1)
        assert sorted(p.tolist()) == list(range(6))
        cost = ((x0 - x1[p]) ** 2).sum().item()
        assert cost == pytest.approx(brute_force_pairing_cost(x0, x1), rel=1e-5)


def test_ex4_ot_coupling_straightens():
    data = moons(800)
    torch.manual_seed(0)
    m_ind = VelocityNet(hidden=32)
    train_cfm(m_ind, data, steps=300, batch=128, lr=3e-3, seed=0)
    torch.manual_seed(0)
    m_ot = VelocityNet(hidden=32)
    train_cfm_ot(m_ot, data, steps=300, batch=128, lr=3e-3, seed=0)
    z = torch.randn(300, 2, generator=torch.Generator().manual_seed(1))
    assert straightness(m_ot, z) < 0.3 * straightness(m_ind, z)


def test_ex5_exact_1d_flow_and_reflow():
    m, s = 1.5, 0.4
    v, traj = gaussian_flow_1d(m, s)
    z = torch.linspace(-2, 2, 9, dtype=torch.float64)[:, None]
    # trajectory solves the ODE: compare its time derivative with the field
    for t in [0.2, 0.5, 0.9]:
        h = 1e-6
        dxdt = (traj(z, t + h) - traj(z, t - h)) / (2 * h)
        tt = torch.full((9,), t, dtype=torch.float64)
        assert torch.allclose(dxdt, v(traj(z, t), tt), atol=1e-7)
    assert torch.allclose(midpoint_sample(v, z, 200), m + s * z, atol=1e-5)
    assert torch.allclose(euler_sample(v, z, 1), torch.full_like(z, m))
    assert torch.allclose(euler_sample(reflow_velocity_1d(m, s), z, 1), m + s * z)
    # the exact path is curved: its midpoint is off the chord
    assert not torch.allclose(traj(z, 0.5), 0.5 * (z + m + s * z))
