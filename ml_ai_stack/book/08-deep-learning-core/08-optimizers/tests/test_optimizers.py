import math

import numpy as np
import pytest
import torch

from optimizers_scratch import (SGD, Adagrad, Adam, AdamW, RMSprop, compare_with_torch, quadratic, rotated_quadratic,
                                run, steps_to_tolerance, weight_decay_demo)
from optimizers_solutions import Adamax, ema_bias, first_adam_step, nesterov_sutskever, path_gap, steps_until_within

CASES = {
    "sgd": (lambda p: SGD(p, lr=0.1), lambda p: torch.optim.SGD(p, lr=0.1)),
    "momentum": (lambda p: SGD(p, lr=0.05, momentum=0.9), lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9)),
    "nesterov_l2": (lambda p: SGD(p, lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-3),
                    lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-3)),
    "adagrad": (lambda p: Adagrad(p, lr=0.05), lambda p: torch.optim.Adagrad(p, lr=0.05)),
    "rmsprop": (lambda p: RMSprop(p, lr=1e-3, momentum=0.9), lambda p: torch.optim.RMSprop(p, lr=1e-3, momentum=0.9)),
    "adam_l2": (lambda p: Adam(p, lr=1e-3, weight_decay=1e-2), lambda p: torch.optim.Adam(p, lr=1e-3, weight_decay=1e-2)),
    "adamw": (lambda p: AdamW(p, lr=1e-3, weight_decay=1e-2), lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=1e-2)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_torch_step_for_step(name):
    ours, theirs = CASES[name]
    assert compare_with_torch(ours, theirs, steps=30) < 1e-12


def test_sgd_one_step_and_validation():
    p = np.array([1.0, 2.0])
    SGD([p], lr=0.1).step([np.array([1.0, -1.0])])
    np.testing.assert_allclose(p, [0.9, 2.1])
    with pytest.raises(ValueError):
        SGD([p], lr=0.1, nesterov=True)                  # Nesterov needs momentum
    with pytest.raises(ValueError):
        SGD([p], lr=0.1).step([])                        # one gradient per parameter


def test_adam_first_step_is_lr_regardless_of_scale():
    for g in (1e-3, 1.0, 1e3):
        p = np.zeros(1)
        Adam([p], lr=1e-3).step([np.array([g])])
        assert abs(-p[0] - 1e-3) < 1e-7


def test_adam_bias_correction_matters():
    p = np.zeros(1)
    Adam([p], lr=1e-3, bias_correction=False).step([np.array([1.0])])
    assert -p[0] == pytest.approx(1e-3 * 0.1 / math.sqrt(1e-3), rel=1e-6)


def test_adamw_decays_idle_weight_by_exact_factor():
    w = np.array([1.0])
    opt = AdamW([w], lr=0.01, weight_decay=0.1)
    for _ in range(100):
        opt.step([np.zeros(1)])
    assert w[0] == pytest.approx((1 - 0.01 * 0.1) ** 100)


def test_weight_decay_demo_l2_vs_decoupled():
    l2 = weight_decay_demo(decoupled=False)
    dec = weight_decay_demo(decoupled=True)
    assert abs(l2[1]) < 1e-3 and l2[0] > 0.8             # L2 in Adam: noisy weight barely decays
    assert dec[0] == pytest.approx(dec[1], abs=0.02)     # AdamW: both decay alike
    assert dec[1] == pytest.approx((1 - 0.001) ** 1000)


def test_quadratic_and_rotation_keep_eigenvalues():
    f, g = quadratic([10.0, 1.0])
    assert f(np.array([1.0, 1.0])) == 5.5
    np.testing.assert_allclose(g(np.array([1.0, 2.0])), [10.0, 2.0])
    f2, g2 = rotated_quadratic([10.0, 1.0], np.pi / 6)
    eps = 1e-6
    x = np.array([0.3, -0.7])
    num = np.array([(f2(x + eps * e) - f2(x - eps * e)) / (2 * eps) for e in np.eye(2)])
    np.testing.assert_allclose(num, g2(x), atol=1e-6)
    # rotation preserves the quadratic's minimum value on the unit circle range [1/2, 10/2]
    vals = [f2(np.array([math.cos(a), math.sin(a)])) for a in np.linspace(0, math.pi, 400)]
    assert min(vals) == pytest.approx(0.5, abs=1e-3) and max(vals) == pytest.approx(5.0, abs=1e-3)


def test_momentum_beats_gd_on_ill_conditioned_valley():
    kappa = 100
    f, g = quadratic([kappa, 1.0])
    gd = steps_to_tolerance(lambda p: SGD(p, lr=2 / (kappa + 1)), f, g, [1.0, -0.5], tol=1e-8, max_steps=20000)
    nes = steps_to_tolerance(lambda p: SGD(p, lr=1 / kappa, momentum=0.9, nesterov=True), f, g, [1.0, -0.5],
                             tol=1e-8, max_steps=20000)
    assert gd > 4 * nes


def test_steps_to_tolerance_reports_divergence():
    f, g = quadratic([1.0])
    assert steps_to_tolerance(lambda p: SGD(p, lr=3.0), f, g, [1.0], max_steps=500) == 501


def test_run_shape_and_start():
    _, g = quadratic([1.0, 2.0])
    path = run(lambda p: SGD(p, lr=0.1), g, [1.0, 1.0], 5)
    assert path.shape == (6, 2) and np.all(path[0] == 1.0)


# --- exercise solutions ---------------------------------------------------------------

def test_ema_warmup():
    assert ema_bias(0.9, 1) == pytest.approx(0.1)
    assert steps_until_within(0.9, 0.01) == 44
    assert steps_until_within(0.999, 0.01) == 4603


def test_first_adam_step_formula():
    for g in (0.5, 3.0):
        assert first_adam_step(g) == pytest.approx(1e-3 * g / (abs(g) + 1e-8))


def test_adamax_matches_torch():
    d = compare_with_torch(lambda p: Adamax(p), lambda p: torch.optim.Adamax(p), steps=100)
    assert d < 1e-12


def test_nesterov_sutskever_equals_torch_style():
    _, grad = quadratic([10.0, 1.0])
    lr, beta = 0.05, 0.9
    ours = nesterov_sutskever(grad, [1.0, 1.0], lr, beta, 30)
    # PyTorch's iterates are phi_t; start from phi_0 = x0 (v = 0 so phi_0 = theta_0)
    path = run(lambda p: SGD(p, lr=lr, momentum=beta, nesterov=True), grad, [1.0, 1.0], 30)
    np.testing.assert_allclose(ours, path, atol=1e-10)


def test_path_gap_adam_scale_invariant_sgd_not():
    assert all(path_gap("adam", c) < 1e-4 for c in (1e-3, 1.0, 1e3))
    assert path_gap("sgd", 0.1) > 0.1
    assert path_gap("adam", 1e-9) > 0.05


# ---------- Adamax and NAdam in the scratch module ----------

def test_scratch_adamax_matches_torch_20_steps():
    from optimizers_scratch import Adamax as ScratchAdamax
    d = compare_with_torch(lambda p: ScratchAdamax(p), lambda p: torch.optim.Adamax(p), steps=20)
    assert d < 1e-6


def test_scratch_nadam_matches_torch_20_steps_and_float32_state_is_the_gap():
    from optimizers_scratch import NAdam
    d32 = compare_with_torch(lambda p: NAdam(p), lambda p: torch.optim.NAdam(p), steps=20)
    assert d32 < 1e-6
    torch.set_default_dtype(torch.float64)
    try:
        d64 = compare_with_torch(lambda p: NAdam(p), lambda p: torch.optim.NAdam(p), steps=20)
    finally:
        torch.set_default_dtype(torch.float32)
    assert d64 < 1e-12 < d32


def test_adamax_u_is_a_decaying_maximum_and_needs_no_bias_correction():
    from optimizers_scratch import Adamax as ScratchAdamax
    p = [np.zeros(1)]
    opt = ScratchAdamax(p, betas=(0.9, 0.999), eps=0.0)
    opt.step([np.array([5.0])])
    assert opt.u[0][0] == 5.0                              # one step: u equals |g|, not (1 - beta2) |g|
    opt.step([np.array([0.1])])
    assert np.isclose(opt.u[0][0], 0.999 * 5.0)            # a big gradient decays only by beta2 per step


def test_nadam_first_step_formula():
    from optimizers_scratch import NAdam
    p = [np.zeros(1)]
    opt = NAdam(p, lr=0.1, eps=0.0)
    g = 2.0
    opt.step([np.array([g])])
    mu1 = 0.9 * (1 - 0.5 * 0.96 ** 0.004)
    mu2 = 0.9 * (1 - 0.5 * 0.96 ** 0.008)
    m, denom = 0.1 * g, abs(g)                              # v_hat_1 = g^2
    expected = -0.1 * ((1 - mu1) / (1 - mu1) * g + mu2 / (1 - mu1 * mu2) * m) / denom
    assert np.isclose(p[0][0], expected)
