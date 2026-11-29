import numpy as np
import pytest
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from adversarial import (accuracy, cross_entropy, fgsm, input_gradient, pgd, project_linf,
                         robust_accuracy, softmax, train_softmax)
from adversarial_solutions import (linear_flip_bound, min_eps_bisection, noise_vs_adversarial,
                                   pgd_l2, robust_curve, targeted_pgd)
from adversarial_torch import accuracy_torch, fgsm_torch, pgd_torch, train_torch

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def data():
    d = load_digits()
    X, y = d.data / 16.0, d.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    W, b = train_softmax(X_tr, y_tr, k=10)
    return X_tr, X_te, y_tr, y_te, W, b


def test_softmax_rows_sum_to_one_and_stable():
    p = softmax(np.array([[1000.0, 1000.0, -1000.0], [0.0, 1.0, 2.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[0], [0.5, 0.5, 0.0])


def test_input_gradient_matches_finite_differences(data):
    _, X_te, _, y_te, W, b = data
    x, y = X_te[:3], y_te[:3]
    g = input_gradient(W, b, x, y)
    h = 1e-6
    for i in [0, 20, 36, 63]:
        e = np.zeros(64)
        e[i] = h
        num = (cross_entropy(W, b, x + e, y) - cross_entropy(W, b, x - e, y)) / (2 * h)
        assert np.allclose(g[:, i], num, atol=1e-6)


def test_input_gradient_matches_autograd(data):
    _, X_te, _, y_te, W, b = data
    xt = torch.tensor(X_te[:10], dtype=torch.float64, requires_grad=True)
    loss = torch.nn.functional.cross_entropy(xt @ torch.tensor(W) + torch.tensor(b),
                                             torch.tensor(y_te[:10]), reduction="sum")
    (g,) = torch.autograd.grad(loss, xt)
    assert np.allclose(g.numpy(), input_gradient(W, b, X_te[:10], y_te[:10]), atol=1e-12)


def test_classifier_is_accurate(data):
    _, X_te, _, y_te, W, b = data
    assert accuracy(W, b, X_te, y_te) > 0.93


def test_fgsm_and_pgd_respect_budget_and_box(data):
    _, X_te, _, y_te, W, b = data
    g = lambda Z, t: input_gradient(W, b, Z, t)  # noqa: E731
    for X_adv in (fgsm(X_te, y_te, g, 0.1), pgd(X_te, y_te, g, 0.1, 0.025, 10, np.random.default_rng(0))):
        assert np.abs(X_adv - X_te).max() <= 0.1 + 1e-12
        assert X_adv.min() >= 0 and X_adv.max() <= 1


def test_project_linf_is_idempotent_and_closest():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (5, 8))
    Z = X + rng.normal(0, 0.5, X.shape)
    P = project_linf(Z, X, 0.1)
    assert np.allclose(project_linf(P, X, 0.1), P)
    inside = np.abs(Z - X) <= 0.1
    assert np.allclose(P[inside & (Z >= 0) & (Z <= 1)], Z[inside & (Z >= 0) & (Z <= 1)])


def test_fgsm_raises_loss_and_beats_random_noise(data):
    _, X_te, _, y_te, W, b = data
    g = lambda Z, t: input_gradient(W, b, Z, t)  # noqa: E731
    X_f = fgsm(X_te, y_te, g, 0.1)
    assert cross_entropy(W, b, X_f, y_te).mean() > cross_entropy(W, b, X_te, y_te).mean()
    rng = np.random.default_rng(0)
    noisy = np.clip(X_te + 0.1 * rng.choice([-1.0, 1.0], X_te.shape), 0, 1)
    assert accuracy(W, b, X_f, y_te) < accuracy(W, b, noisy, y_te) - 0.15


def test_pgd_at_least_as_strong_as_fgsm(data):
    _, X_te, _, y_te, W, b = data
    g = lambda Z, t: input_gradient(W, b, Z, t)  # noqa: E731
    for eps in (0.05, 0.1, 0.2):
        assert robust_accuracy(W, b, X_te, y_te, eps) <= accuracy(W, b, fgsm(X_te, y_te, g, eps), y_te) + 0.01


def test_adversarial_training_improves_robust_accuracy(data):
    X_tr, X_te, y_tr, y_te, W, b = data
    W_a, b_a = train_softmax(X_tr, y_tr, k=10, adv_eps=0.1, adv_steps=3, epochs=150)
    assert robust_accuracy(W_a, b_a, X_te, y_te, 0.1) > robust_accuracy(W, b, X_te, y_te, 0.1) + 0.03


def test_torch_attacks_and_training():
    d = load_digits()
    X = torch.tensor(d.data[:600] / 16.0, dtype=torch.float32)
    y = torch.tensor(d.target[:600])
    m = train_torch(X, y, epochs=30)
    assert accuracy_torch(m, X, y) > 0.95
    x_f, x_p = fgsm_torch(m, X, y, 0.1), pgd_torch(m, X, y, 0.1, steps=10)
    for xa in (x_f, x_p):
        assert (xa - X).abs().max().item() <= 0.1 + 1e-6
    assert accuracy_torch(m, x_p, y) < accuracy_torch(m, X, y) - 0.2


def test_ex2_pgd_l2_budget_and_monotone(data):
    _, X_te, _, y_te, W, b = data
    X_adv = pgd_l2(W, b, X_te, y_te, 1.0)
    assert np.linalg.norm(X_adv - X_te, axis=1).max() <= 1.0 + 1e-9
    accs = [accuracy(W, b, pgd_l2(W, b, X_te, y_te, e), y_te) for e in (0.25, 0.5, 1.0, 2.0)]
    assert all(a >= b_ - 1e-9 for a, b_ in zip(accs, accs[1:]))
    assert accs[-1] < 0.3


def test_ex3_targeted_attack_succeeds_more_with_larger_eps(data):
    _, X_te, _, y_te, W, b = data
    mask = y_te != 0
    X, t = X_te[mask][:100], np.zeros(100, dtype=int)
    rates = [np.mean((targeted_pgd(W, b, X, t, e) @ W + b).argmax(1) == 0) for e in (0.1, 0.2, 0.3)]
    assert rates[0] < rates[1] < rates[2] or rates[2] == 1.0
    assert rates[2] > 0.5


def test_ex4_noise_std_formula_and_sqrt_d_growth():
    rng = np.random.default_rng(0)
    w = rng.normal(size=64)
    adv, std, pred = noise_vs_adversarial(w, 0.1)
    assert np.isclose(std, pred, rtol=0.03)
    assert np.isclose(adv, 0.1 * np.abs(w).sum())
    ratios = []
    for d in (100, 10000):
        w = rng.normal(size=d)
        ratios.append(np.abs(w).sum() / np.linalg.norm(w))
    assert np.isclose(ratios[1] / ratios[0], 10.0, rtol=0.1)
    assert np.isclose(ratios[1], np.sqrt(2 * 10000 / np.pi), rtol=0.03)


def test_ex5_robust_curve_and_bisection(data):
    _, X_te, _, y_te, W, b = data
    curve = robust_curve(W, b, X_te, y_te, [0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
    assert all(a >= b_ - 1e-9 for a, b_ in zip(curve, curve[1:]))
    assert curve[-1] == 0.0
    pred = (X_te @ W + b).argmax(1)
    idx = np.flatnonzero(pred == y_te)[:10]
    for i in idx:
        bound = linear_flip_bound(W, b, X_te[i], y_te[i])
        found = min_eps_bisection(W, b, X_te[i], y_te[i])
        assert found >= bound - 1e-4
        assert found <= 1.6 * bound + 1e-3  # measured ratios 1.09-1.51: the bound ignores the [0, 1] clip
