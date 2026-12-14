import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.signal import cont2discrete, dlsim

import ssm_scratch as ss
from ssm_solutions import (dc_gain, half_life_steps, output_at_rate, scalar_zoh, selective_kernel,
                           spectral_radius_euler_vs_zoh)


@pytest.fixture(scope="module")
def system():
    rng = np.random.default_rng(0)
    n = 4
    a = -np.diag([1.0, 2.0, 3.0, 4.0]) + 0.3 * rng.standard_normal((n, n))
    assert np.linalg.eigvals(a).real.max() < 0
    return a, rng.standard_normal((n, 1)), rng.standard_normal((1, n))


def test_zoh_matches_scipy(system):
    a, b, c = system
    ad, bd, *_ = cont2discrete((a, b, c, np.zeros((1, 1))), 0.1, method="zoh")
    abar, bbar = ss.discretize_zoh(a, b, 0.1)
    assert np.allclose(abar, ad, atol=1e-12) and np.allclose(bbar, bd, atol=1e-12)


def test_bilinear_matches_scipy(system):
    a, b, c = system
    ad, bd, *_ = cont2discrete((a, b, c, np.zeros((1, 1))), 0.1, method="bilinear")
    abar, bbar = ss.discretize_bilinear(a, b, 0.1)
    assert np.allclose(abar, ad, atol=1e-12) and np.allclose(bbar, bd, atol=1e-12)


def test_zoh_is_exact_for_piecewise_constant_input(system):
    a, b, _ = system
    delta, u = 0.25, [1.0, -2.0, 0.5, 3.0]
    x = np.zeros(4)
    for uk in u:
        sol = solve_ivp(lambda t, x: a @ x + b[:, 0] * uk, (0, delta), x, rtol=1e-11, atol=1e-13)
        x = sol.y[:, -1]
    abar, bbar = ss.discretize_zoh(a, b, delta)
    xd = np.zeros((4, 1))
    for uk in u:
        xd = abar @ xd + bbar * uk
    assert np.allclose(xd[:, 0], x, atol=1e-8)


def test_euler_one_step_error_is_second_order(system):
    a, b, _ = system
    errs = []
    for delta in (0.02, 0.01):
        abar, _ = ss.discretize_zoh(a, b, delta)
        ae, _ = ss.discretize_euler(a, b, delta)
        errs.append(np.abs(abar - ae).max())
    assert 3.5 < errs[0] / errs[1] < 4.5   # error per step is O(delta^2), so halving delta divides it by about 4


def test_recurrence_equals_convolution(system):
    a, b, c = system
    abar, bbar = ss.discretize_zoh(a, b, 0.1)
    u = np.random.default_rng(1).standard_normal(100)
    y_rec = ss.ssm_recurrent(abar, bbar, c, u, d=0.5)
    k = ss.ssm_kernel(abar, bbar, c, 100)
    assert np.allclose(y_rec, ss.causal_conv_direct(k, u) + 0.5 * u, atol=1e-10)
    assert np.allclose(y_rec, ss.causal_conv_fft(k, u) + 0.5 * u, atol=1e-10)


def test_recurrence_matches_scipy_dlsim(system):
    a, b, c = system
    abar, bbar = ss.discretize_zoh(a, b, 0.1)
    u = np.random.default_rng(2).standard_normal(50)
    # dlsim reads y_k from the state before u_k is applied, so C becomes C Abar and D becomes C Bbar
    _, y, _ = dlsim((abar, bbar, c @ abar, c @ bbar, 0.1), u[:, None])
    assert np.allclose(y[:, 0], ss.ssm_recurrent(abar, bbar, c, u), atol=1e-10)


def test_fft_and_direct_convolution_edge_cases():
    k = np.array([1.0, 0.5, 0.25])
    assert np.allclose(ss.causal_conv_fft(k, np.array([2.0])), [2.0])
    u = np.array([1.0, 0, 0, 0, 0])
    assert np.allclose(ss.causal_conv_fft(np.ones(5), u), np.ones(5))
    assert np.allclose(ss.causal_conv_direct(np.ones(5), u), np.ones(5))


def test_hippo_legs_structure():
    a, b = ss.hippo_legs(6)
    assert np.allclose(np.sort(np.linalg.eigvals(a).real), -np.arange(6, 0, -1))
    assert np.allclose(np.triu(a, 1), 0) and np.allclose(b[:, 0], np.sqrt(2 * np.arange(6) + 1))
    assert a[2, 0] == pytest.approx(-np.sqrt(5 * 1))


def test_diagonal_ssm_modes_agree_and_stable():
    torch.manual_seed(0)
    m = ss.DiagonalSSM(3, 5)
    u = torch.randn(2, 40, 3)
    assert torch.allclose(m(u), m.recurrent(u), atol=1e-5)
    abar, _ = m.discrete()
    assert (abar > 0).all() and (abar < 1).all()


def test_diagonal_ssm_kernel_matches_dense_kernel():
    torch.manual_seed(0)
    m = ss.DiagonalSSM(1, 3)
    abar, bbar = m.discrete()
    k_dense = ss.ssm_kernel(np.diag(abar[0].detach().numpy().astype(float)), bbar[0].detach().numpy()[:, None].astype(float),
                            m.c[0].detach().numpy()[None, :].astype(float), 20)
    assert np.allclose(m.kernel(20)[0].detach().numpy(), k_dense, atol=1e-5)


def test_diagonal_ssm_is_causal():
    torch.manual_seed(0)
    m = ss.DiagonalSSM(2, 4)
    u = torch.randn(1, 30, 2)
    u2 = u.clone()
    u2[:, 20:] += 1.0
    assert torch.allclose(m(u)[:, :20], m(u2)[:, :20], atol=1e-6)


def test_diagonal_ssm_learns_a_filter():
    torch.manual_seed(0)
    j = torch.arange(64.0)
    kt = 0.8 * 0.95 ** j - 0.5 * 0.7 ** j
    m = ss.DiagonalSSM(1, 8, delta_range=(0.01, 0.5))
    opt = torch.optim.Adam(m.parameters(), lr=0.02)
    for _ in range(400):
        u = torch.randn(16, 64, 1)
        target = torch.fft.irfft(torch.fft.rfft(kt, 128) * torch.fft.rfft(u.transpose(1, 2), 128), 128)[..., :64].transpose(1, 2)
        loss = ((m(u) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 1e-2


@pytest.mark.parametrize("length", [1, 2, 7, 64, 100])
def test_parallel_scan_equals_sequential(length):
    g = torch.Generator().manual_seed(length)
    a, b = torch.rand(length, 3, 2, generator=g), torch.randn(length, 3, 2, generator=g)
    assert torch.allclose(ss.linear_scan_parallel(a, b), ss.linear_scan_sequential(a, b), atol=1e-5)


def test_scan_known_values():
    a, b = torch.tensor([2.0, 2.0, 2.0]), torch.tensor([1.0, 1.0, 1.0])
    assert ss.linear_scan_parallel(a, b).tolist() == [1.0, 3.0, 7.0]


def test_selective_ssm_parallel_equals_sequential():
    g = torch.Generator().manual_seed(0)
    u, delta = torch.randn(37, 3, generator=g), torch.rand(37, 3, generator=g) + 0.01
    a, b, c = -torch.rand(3, 4, generator=g) - 0.1, torch.randn(37, 4, generator=g), torch.randn(37, 4, generator=g)
    assert torch.allclose(ss.selective_ssm(u, delta, a, b, c), ss.selective_ssm(u, delta, a, b, c, parallel=True), atol=1e-5)


def test_selective_memory_holds_flagged_value_across_gaps():
    g = torch.Generator().manual_seed(0)
    length = 64
    u = torch.randn(length, generator=g)
    f = (torch.rand(length, generator=g) < 0.1).float()
    f[0] = 1
    delta = torch.where(f > 0, torch.tensor(20.0), torch.tensor(1e-6))[:, None]
    y = ss.selective_ssm(u[:, None], delta, -torch.ones(1, 1), (f / 20)[:, None], torch.ones(length, 1))[:, 0]
    expected, cur = [], 0.0
    for t in range(length):
        cur = u[t].item() if f[t] > 0 else cur
        expected.append(cur)
    assert torch.allclose(y, torch.tensor(expected), atol=1e-3)


# ------------------------------------------------------------ exercise solutions

def test_scalar_zoh_and_half_life():
    abar, bbar = scalar_zoh(2.0, 0.1)
    assert abar == pytest.approx(np.exp(-0.2)) and bbar == pytest.approx((1 - np.exp(-0.2)) / 2)
    assert abar ** half_life_steps(2.0, 0.1) == pytest.approx(0.5)
    assert half_life_steps(2.0, 0.05) == pytest.approx(2 * half_life_steps(2.0, 0.1))


@pytest.mark.parametrize("delta", [0.01, 0.1, 1.0, 5.0])
def test_dc_gain_independent_of_delta(delta):
    assert dc_gain(2.0, delta, c=3.0) == pytest.approx(1.5)


def test_euler_unstable_zoh_stable():
    euler, zoh = spectral_radius_euler_vs_zoh(5.0, 0.5)
    assert euler > 1 > zoh
    euler, zoh = spectral_radius_euler_vs_zoh(5.0, 0.1)
    assert euler < 1 and zoh < 1


def test_step_size_is_a_resolution_knob():
    a, b, c = np.array([[-1.0, 2.0], [-2.0, -1.0]]), np.array([[1.0], [0.0]]), np.array([[1.0, 1.0]])
    coarse = output_at_rate(a, b, c, 0.02, 2.0, 0.5)
    fine = output_at_rate(a, b, c, 0.01, 2.0, 0.5)
    assert np.abs(coarse - fine[1::2]).max() < 0.02


def test_selective_kernel_matches_impulse_response():
    a, b, c = -torch.tensor([0.5, 1.0, 2.0]), torch.tensor([1.0, -1.0, 0.5]), torch.tensor([0.3, 0.2, -0.4])
    length, delta = 12, 0.3
    u = torch.zeros(length, 1)
    u[0] = 1.0
    d = torch.full((length, 1), delta)
    y = ss.selective_ssm(u, d, a[None, :], b.expand(length, 3), c.expand(length, 3))[:, 0]
    assert torch.allclose(y, selective_kernel(delta, a, b, c, length), atol=1e-6)
