import math
import random

import numpy as np
import pytest
import torch

from autograd_fuzz import random_program, run_program
from autograd_solutions import (abs_value, compare_with_torch, jacobian_forward, jacobian_reverse,
                                overwrite_bug_demo, sin_value, tensor_max)
from scalar_autograd import Dual, ScalarMLP, Value, forward_mode_gradient, topological_order
from tensor_autograd import Tensor, _unbroadcast, cross_entropy


def _t(x):
    return torch.tensor(x, dtype=torch.float64, requires_grad=True)


@pytest.mark.parametrize("seed", range(0, 300, 30))
def test_random_programs_match_torch(seed):
    for s in range(seed, seed + 30):
        prog = random_program(5, 30, s)
        xs = [random.Random(s).uniform(-2, 2) for _ in range(5)]
        ours = [Value(x) for x in xs]
        out = run_program(prog, ours)
        out.backward()
        theirs = [_t(x) for x in xs]
        o = run_program(prog, theirs)
        o.backward()
        assert out.data == pytest.approx(o.item(), abs=1e-12)
        for a, b in zip(ours, theirs):
            assert a.grad == pytest.approx(0.0 if b.grad is None else b.grad.item(), abs=1e-10)


def test_value_reuse_accumulates():
    a = Value(3.0)
    (a * a * a + a).backward()          # 3a^2 + 1
    assert a.grad == pytest.approx(28.0)


def test_backward_twice_gives_same_grads():
    a, b = Value(0.5), Value(2.0)
    f = (a * b + b) * a.tanh()
    f.backward()
    first = (a.grad, b.grad)
    f.backward()
    assert (a.grad, b.grad) == first


def test_deep_graph_no_recursion_error():
    x = Value(0.1)
    y = x
    for _ in range(5000):
        y = y * 1.0001 + 0.0
    y.backward()
    assert x.grad == pytest.approx(1.0001 ** 5000, rel=1e-9)
    assert len(topological_order(y)) > 10_000


def test_dual_numbers_match_reverse_mode():
    f = lambda x, y: (x * y).exp() / (1 + y * y) - (x * x + 1).log() * (x - y).tanh()
    xv, yv = Value(0.3), Value(1.7)
    f(xv, yv).backward()
    np.testing.assert_allclose(forward_mode_gradient(f, [0.3, 1.7]), [xv.grad, yv.grad], atol=1e-12)
    d = Dual(2.0, 1.0) / Dual(4.0)
    assert (d.val, d.dot) == (0.5, 0.25)


def test_pow_rejects_value_exponent():
    with pytest.raises(TypeError):
        Value(2.0) ** Value(3.0)


def test_scalar_mlp_learns():
    net = ScalarMLP([2, 4, 1], seed=1)
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [-1, 1, 1, -1]
    losses = []
    for _ in range(150):
        loss = sum(((ys - net(x)) ** 2 for x, ys in zip(X, y)), Value(0.0))
        loss.backward()
        for p in net.parameters():
            p.data -= 0.05 * p.grad
        losses.append(loss.data)
    assert losses[-1] < 0.1 * losses[0]


def test_unbroadcast():
    g = np.ones((4, 2, 3))
    assert _unbroadcast(g, (3,)).tolist() == [8.0, 8.0, 8.0]
    assert _unbroadcast(g, (2, 1)).shape == (2, 1)
    assert _unbroadcast(g, (1, 2, 3)).sum() == 24


def test_tensor_ops_match_torch():
    rng = np.random.default_rng(0)
    A, B, c = rng.normal(size=(4, 3)), rng.normal(size=(3, 5)), rng.normal(size=(1, 5))
    ta, tb, tc = Tensor(A), Tensor(B), Tensor(c)
    out = (((ta @ tb + tc).tanh() * 2 - tc).sigmoid() ** 2 / (tc.exp() + 1)).log().sum(axis=0).mean()
    out = out + (ta.T.reshape(12).relu() ** 3).sum() * 0.1 + (1 - ta).mean() + (2 / (tb * tb + 1)).sum()
    out.backward()
    A_, B_, c_ = _t(A), _t(B), _t(c)
    o = (((A_ @ B_ + c_).tanh() * 2 - c_).sigmoid() ** 2 / (c_.exp() + 1)).log().sum(0).mean()
    o = o + (A_.T.reshape(12).relu() ** 3).sum() * 0.1 + (1 - A_).mean() + (2 / (B_ * B_ + 1)).sum()
    o.backward()
    assert float(out.data) == pytest.approx(o.item(), abs=1e-12)
    for ours, theirs in [(ta, A_), (tb, B_), (tc, c_)]:
        np.testing.assert_allclose(ours.grad, theirs.grad.numpy(), atol=1e-12)


def test_cross_entropy_and_logsumexp():
    rng = np.random.default_rng(1)
    Z, y = rng.normal(size=(6, 4)) * 30, rng.integers(0, 4, 6)
    tz = Tensor(Z)
    loss = cross_entropy(tz, y)
    loss.backward()
    Zt = _t(Z)
    lt = torch.nn.functional.cross_entropy(Zt, torch.tensor(y))
    lt.backward()
    assert float(loss.data) == pytest.approx(lt.item(), abs=1e-12)
    np.testing.assert_allclose(tz.grad, Zt.grad.numpy(), atol=1e-12)


def test_tensor_backward_needs_scalar():
    with pytest.raises(ValueError):
        Tensor(np.ones(3)).backward()
    with pytest.raises(ValueError):
        Tensor(np.ones(3)) @ Tensor(np.ones((3, 2)))


def test_sin_and_abs():
    for x in [-1.3, 0.4, 2.5]:
        v = Value(x)
        (sin_value(v) * abs_value(v)).backward()
        t = _t(x)
        (torch.sin(t) * torch.abs(t)).backward()
        assert v.grad == pytest.approx(t.grad.item(), abs=1e-12)
    v = Value(0.0)
    abs_value(v).backward()
    t = _t(0.0)
    torch.abs(t).backward()
    assert v.grad == t.grad.item() == 0.0


def test_overwrite_bug():
    correct, buggy = overwrite_bug_demo()
    assert correct == 7.0 and buggy != 7.0


def test_jacobians():
    x = [0.7, -1.2, 0.4]
    expected = torch.autograd.functional.jacobian(
        lambda v: torch.stack([v[0] * v[1] + torch.sin(v[2]), v[0] ** 2 * v[2]]),
        torch.tensor(x, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(jacobian_forward(x), expected, atol=1e-12)
    np.testing.assert_allclose(jacobian_reverse(x), expected, atol=1e-12)


def test_tensor_max():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(5, 4))
    for axis in (0, 1):
        ta = Tensor(A)
        (tensor_max(ta, axis) * Tensor(np.arange(A.shape[1 - axis]) + 1.0)).sum().backward()
        At = _t(A)
        (torch.amax(At, dim=axis) * (torch.arange(A.shape[1 - axis]) + 1.0)).sum().backward()
        np.testing.assert_allclose(ta.grad, At.grad.numpy(), atol=1e-12)


def test_step_for_step_with_torch():
    assert compare_with_torch(10) < 1e-12
