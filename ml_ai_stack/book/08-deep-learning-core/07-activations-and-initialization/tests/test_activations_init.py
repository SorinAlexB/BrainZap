import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from activations_init import (ACTIVATIONS, calculate_gain, d_gelu, dead_fraction, deep_relu_mlp,
                              digits_standardized, gelu, gelu_tanh, glorot_normal, glorot_uniform, he_normal,
                              he_uniform, lecun_normal, second_moment_gain, signal_propagation,
                              torch_default_linear_bound, train_sgd)
from init_solutions import (default_shrink_per_layer, hidden_unit_spread, leaky_relu_second_moment,
                            norm_spread, orthogonal, uniform_bound)

TORCH_FNS = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu, "leaky_relu": F.leaky_relu,
             "elu": F.elu, "gelu": F.gelu, "silu": F.silu}


@pytest.mark.parametrize("name", list(TORCH_FNS))
def test_activation_and_derivative_match_torch(name):
    z = torch.linspace(-8, 8, 1601, dtype=torch.float64, requires_grad=True)
    out = TORCH_FNS[name](z)
    (grad,) = torch.autograd.grad(out.sum(), z)
    f, df = ACTIVATIONS[name]
    zn = z.detach().numpy()
    np.testing.assert_allclose(f(zn), out.detach().numpy(), atol=1e-14)
    np.testing.assert_allclose(df(zn), grad.numpy(), atol=1e-14)


def test_gelu_tanh_and_finite_difference():
    z = np.linspace(-5, 5, 501)
    ref = F.gelu(torch.tensor(z), approximate="tanh").numpy()
    np.testing.assert_allclose(gelu_tanh(z), ref, atol=1e-14)
    h = 1e-6
    np.testing.assert_allclose(d_gelu(z), (gelu(z + h) - gelu(z - h)) / (2 * h), atol=1e-8)


def test_gains_match_torch():
    for nl in ["linear", "sigmoid", "tanh", "relu", "selu", "conv2d"]:
        assert calculate_gain(nl) == pytest.approx(nn.init.calculate_gain(nl))
    for a in [None, 0.01, 0.2, math.sqrt(5)]:
        assert calculate_gain("leaky_relu", a) == pytest.approx(nn.init.calculate_gain("leaky_relu", a))
    with pytest.raises(ValueError):
        calculate_gain("nope")


def test_initializer_moments_and_bounds():
    rng = np.random.default_rng(0)
    m, n = 400, 600
    W = glorot_uniform(m, n, rng)
    a = math.sqrt(6 / (m + n))
    assert W.shape == (m, n) and np.abs(W).max() <= a
    assert W.std() == pytest.approx(math.sqrt(2 / (m + n)), rel=0.01)
    assert glorot_normal(m, n, rng).std() == pytest.approx(math.sqrt(2 / (m + n)), rel=0.01)
    assert he_normal(m, n, rng).std() == pytest.approx(math.sqrt(2 / m), rel=0.01)
    Wu = he_uniform(m, n, rng)
    assert np.abs(Wu).max() <= math.sqrt(6 / m) and Wu.std() == pytest.approx(math.sqrt(2 / m), rel=0.01)
    assert lecun_normal(m, n, rng).std() == pytest.approx(math.sqrt(1 / m), rel=0.01)


def test_torch_default_linear_bound():
    torch.manual_seed(0)
    lin = nn.Linear(300, 200)
    b = torch_default_linear_bound(300)
    assert lin.weight.abs().max().item() <= b
    assert lin.weight.abs().max().item() > 0.99 * b
    assert lin.weight.std().item() == pytest.approx(b / math.sqrt(3), rel=0.02)


def test_second_moments_closed_forms():
    fwd, bwd = second_moment_gain("relu")
    assert fwd == pytest.approx(0.5, abs=3e-3) and bwd == pytest.approx(0.5, abs=3e-3)
    fwd, _ = second_moment_gain("linear")
    assert fwd == pytest.approx(1.0, abs=5e-3)
    _, bwd = second_moment_gain("sigmoid")
    assert bwd < 0.0625                              # sigma' <= 1/4 everywhere


def test_signal_propagation_matches_theory():
    n = 256
    act_he, grad_he = signal_propagation("relu", math.sqrt(2 / n), depth=30, width=n)
    assert 0.5 < act_he[-1] < 2 and 0.5 < grad_he[0] < 2
    act_lc, grad_lc = signal_propagation("relu", 1 / math.sqrt(n), depth=30, width=n)
    # second moment halves per layer: log2(rms) falls by 1/2 per layer
    slope = np.polyfit(np.arange(30), np.log2(act_lc), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.05)
    assert grad_lc[0] < 1e-3
    act_lin, _ = signal_propagation("linear", 1 / math.sqrt(n), depth=30, width=n)
    assert 0.5 < act_lin[-1] < 2


def test_dead_fraction():
    H = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    assert dead_fraction(H) == pytest.approx(1 / 3)
    assert dead_fraction(np.zeros((4, 5))) == 1.0


def test_he_init_trains_deep_network_default_does_not():
    X_tr, _, y_tr, _ = digits_standardized()
    losses = {}
    for init in ["default", "he"]:
        model = deep_relu_mlp(depth=10, width=64, init=init)
        losses[init] = train_sgd(model, X_tr, y_tr, epochs=4, lr=0.01)[-1]
    assert losses["default"] > 2.29
    assert losses["he"] < 1.0


def test_exercise_1():
    assert uniform_bound(math.sqrt(2 / (30 + 50))) == pytest.approx(math.sqrt(6 / 80))
    assert uniform_bound(math.sqrt(1 / (3 * 64))) == pytest.approx(torch_default_linear_bound(64))
    for a in [0.01, 0.2]:
        z = np.random.default_rng(1).normal(size=1_000_000)
        mc = np.mean(np.where(z > 0, z, a * z) ** 2)
        assert leaky_relu_second_moment(a) == pytest.approx(mc, abs=4e-3)


def test_exercise_2_symmetry():
    assert hidden_unit_spread(0.0) == 0.0
    assert hidden_unit_spread(0.3) == 0.0
    assert hidden_unit_spread(None) > 0.5


def test_exercise_3_default_shrink():
    assert default_shrink_per_layer() == pytest.approx(1 / math.sqrt(6), rel=0.05)
    assert default_shrink_per_layer(bias=True) > 0.6


def test_exercise_4_orthogonal():
    rng = np.random.default_rng(0)
    Q = orthogonal(50, rng)
    np.testing.assert_allclose(Q.T @ Q, np.eye(50), atol=1e-12)
    assert norm_spread("orthogonal") == pytest.approx(1.0, abs=1e-10)
    assert norm_spread("gaussian") > 2.0
    w = torch.empty(64, 64, dtype=torch.float64)
    nn.init.orthogonal_(w)
    np.testing.assert_allclose((w.T @ w).numpy(), np.eye(64), atol=1e-12)


# ---------- SELU, PReLU, RReLU, Mish ----------

def test_selu_and_mish_match_torch_and_derivatives_are_right():
    import torch
    from activations_init import d_mish, d_selu, mish, selu
    z = np.linspace(-5, 5, 41)
    zt = torch.tensor(z, requires_grad=True)
    for f, df, tf in [(selu, d_selu, torch.selu), (mish, d_mish, torch.nn.functional.mish)]:
        out = tf(zt)
        (g,) = torch.autograd.grad(out.sum(), zt)
        assert np.allclose(f(z), out.detach().numpy(), atol=1e-12)
        assert np.allclose(df(z), g.numpy(), atol=1e-10)


def test_selu_fixed_point_and_fifty_layers():
    from activations_init import layer_moments, selu
    z = np.random.default_rng(0).normal(size=2_000_000)
    assert abs(selu(z).mean()) < 0.01 and abs(selu(z).var() - 1) < 0.01
    m, v = layer_moments("selu", lambda n: 1 / np.sqrt(n), depth=50, width=256)
    assert np.all(np.abs(m) < 0.1) and np.all(np.abs(v - 1) < 0.2)
    m2, v2 = layer_moments("relu", lambda n: np.sqrt(2 / n), depth=50, width=256)
    assert abs(m2[-1]) > 0.5                                             # ReLU's mean is not 0


def test_alpha_dropout_keeps_moments_plain_dropout_does_not():
    from activations_init import alpha_dropout, selu
    rng = np.random.default_rng(0)
    x = selu(rng.normal(size=1_000_000))
    y = alpha_dropout(x, 0.1, rng)
    assert abs(y.mean()) < 0.01 and abs(y.var() - 1) < 0.01
    plain = np.where(rng.random(x.shape) >= 0.1, x, 0.0) / 0.9
    assert plain.var() > 1.08
    assert np.array_equal(alpha_dropout(x, 0.0, rng), x)


def test_prelu_slope_gets_a_gradient_and_matches_torch():
    import torch
    from activations_init import d_prelu_slope, prelu
    z = np.array([-2.0, -1.0, 0.5, 3.0])
    layer = torch.nn.PReLU(init=0.3).double()
    out = layer(torch.tensor(z))
    out.sum().backward()
    assert layer.weight.grad.item() != 0.0
    assert np.isclose(layer.weight.grad.item(), d_prelu_slope(z).sum())
    assert np.allclose(prelu(z, 0.3), out.detach().numpy())


def test_rrelu_random_in_training_fixed_in_eval():
    from activations_init import rrelu
    z = -np.ones(1000)
    train = rrelu(z, np.random.default_rng(0))
    assert -1 / 3 <= train.min() and train.max() <= -1 / 8 and train.std() > 0.03
    assert np.allclose(rrelu(z), -(1 / 8 + 1 / 3) / 2)
    assert np.array_equal(rrelu(np.array([2.0]), np.random.default_rng(0)), [2.0])
