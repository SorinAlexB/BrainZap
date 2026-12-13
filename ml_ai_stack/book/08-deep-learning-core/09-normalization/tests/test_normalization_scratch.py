import numpy as np
import pytest
import torch
import torch.nn as nn

from normalization_scratch import (BatchNorm, batchnorm_backward, batchnorm_forward, layernorm_backward,
                                   layernorm_forward, max_rel_error, numerical_grad, rmsnorm_backward,
                                   rmsnorm_forward)
from norm_solutions import (fold_batchnorm, groupnorm_backward, groupnorm_forward, weight_scale_invariance)


def tt(a, grad=False):
    return torch.tensor(a, dtype=torch.float64, requires_grad=grad)


def make(rng, shape, c_axis=1):
    c = shape[c_axis]
    return rng.normal(1.0, 2.0, size=shape), rng.normal(1, 0.3, c), rng.normal(size=c)


@pytest.mark.parametrize("shape", [(8, 4), (3, 4, 5, 5)])
def test_batchnorm_gradcheck(shape):
    rng = np.random.default_rng(0)
    x, g, b = make(rng, shape)
    w = rng.normal(size=shape)

    def loss(x_, g_, b_):
        return float((w * batchnorm_forward(x_, g_, b_)[0] ** 2).sum())

    out, cache = batchnorm_forward(x, g, b)
    dx, dg, db = batchnorm_backward(2 * w * out, cache)
    assert max_rel_error(dx, numerical_grad(lambda a: loss(a, g, b), x)) < 1e-5
    assert max_rel_error(dg, numerical_grad(lambda a: loss(x, a, b), g)) < 1e-5
    assert max_rel_error(db, numerical_grad(lambda a: loss(x, g, a), b)) < 1e-5
    np.testing.assert_allclose(dx.sum(axis=tuple(a for a in range(dx.ndim) if a != 1)), 0, atol=1e-10)


def test_layernorm_gradcheck_3d():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 6))
    g, b, w = rng.normal(1, 0.3, 6), rng.normal(size=6), rng.normal(size=x.shape)

    def loss(x_, g_, b_):
        return float((w * layernorm_forward(x_, g_, b_)[0] ** 2).sum())

    out, cache = layernorm_forward(x, g, b)
    dx, dg, db = layernorm_backward(2 * w * out, cache)
    assert max_rel_error(dx, numerical_grad(lambda a: loss(a, g, b), x)) < 1e-5
    assert max_rel_error(dg, numerical_grad(lambda a: loss(x, a, b), g)) < 1e-5
    assert max_rel_error(db, numerical_grad(lambda a: loss(x, g, a), b)) < 1e-5


def test_rmsnorm_gradcheck():
    rng = np.random.default_rng(2)
    x, g, w = rng.normal(size=(4, 6)), rng.normal(1, 0.3, 6), rng.normal(size=(4, 6))
    out, cache = rmsnorm_forward(x, g)
    dx, dg = rmsnorm_backward(2 * w * out, cache)
    assert max_rel_error(dx, numerical_grad(lambda a: float((w * rmsnorm_forward(a, g)[0] ** 2).sum()), x)) < 1e-5
    assert max_rel_error(dg, numerical_grad(lambda a: float((w * rmsnorm_forward(x, a)[0] ** 2).sum()), g)) < 1e-5


@pytest.mark.parametrize("shape,cls", [((16, 5), nn.BatchNorm1d), ((4, 5, 3, 3), nn.BatchNorm2d)])
def test_batchnorm_matches_torch_train_and_eval(shape, cls):
    rng = np.random.default_rng(3)
    x, g, b = make(rng, shape)
    dout = rng.normal(size=shape)
    tx, tm = tt(x, True), cls(5, dtype=torch.float64)
    with torch.no_grad():
        tm.weight.copy_(tt(g)); tm.bias.copy_(tt(b))
    tout = tm(tx); tout.backward(tt(dout))
    ours = BatchNorm(5); ours.gamma, ours.beta = g.copy(), b.copy()
    out = ours.forward(x); dx, dg, db = ours.backward(dout)
    np.testing.assert_allclose(out, tout.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(dg, tm.weight.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(db, tm.bias.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(ours.running_mean, tm.running_mean.numpy(), atol=1e-12)
    np.testing.assert_allclose(ours.running_var, tm.running_var.numpy(), atol=1e-12)
    tm.eval(); ours.training = False
    xn = rng.normal(size=shape)
    np.testing.assert_allclose(ours.forward(xn), tm(tt(xn)).detach().numpy(), atol=1e-12)


def test_batchnorm_single_example():
    bn = BatchNorm(3)
    with pytest.raises(ValueError):
        bn.forward(np.ones((1, 3)))
    bn.training = False
    assert bn.forward(np.ones((1, 3))).shape == (1, 3)
    with pytest.raises(RuntimeError):
        BatchNorm(3).backward(np.ones((2, 3)))


def test_layernorm_and_rmsnorm_match_torch():
    rng = np.random.default_rng(4)
    x, g, b, d = rng.normal(size=(7, 10)), rng.normal(1, 0.3, 10), rng.normal(size=10), rng.normal(size=(7, 10))
    tl, ml = tt(x, True), nn.LayerNorm(10, dtype=torch.float64)
    with torch.no_grad():
        ml.weight.copy_(tt(g)); ml.bias.copy_(tt(b))
    ml(tl).backward(tt(d))
    out, cache = layernorm_forward(x, g, b); dx, dg, db = layernorm_backward(d, cache)
    np.testing.assert_allclose(out, ml(tt(x)).detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(dx, tl.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(dg, ml.weight.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(db, ml.bias.grad.numpy(), atol=1e-12)
    tr, mr = tt(x, True), nn.RMSNorm(10, eps=1e-6, dtype=torch.float64)
    with torch.no_grad():
        mr.weight.copy_(tt(g))
    mr(tr).backward(tt(d))
    out, cache = rmsnorm_forward(x, g, 1e-6); dx, dg = rmsnorm_backward(d, cache)
    np.testing.assert_allclose(out, mr(tt(x)).detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(dx, tr.grad.numpy(), atol=1e-12)


def test_properties_shift_invariance_and_layer_independence():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(8, 4)); ones, zeros = np.ones(4), np.zeros(4)
    np.testing.assert_allclose(batchnorm_forward(x + 7.0, ones, zeros)[0], batchnorm_forward(x, ones, zeros)[0], atol=1e-9)
    x2 = x.copy(); x2[1:] = rng.normal(size=(7, 4))
    assert not np.allclose(batchnorm_forward(x, ones, zeros)[0][0], batchnorm_forward(x2, ones, zeros)[0][0])
    np.testing.assert_allclose(layernorm_forward(x, ones, zeros)[0][0], layernorm_forward(x2, ones, zeros)[0][0])


def test_numerical_grad_restores_input():
    x = np.arange(6.0).reshape(2, 3)
    before = x.copy()
    g = numerical_grad(lambda a: float((a ** 2).sum()), x)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_allclose(g, 2 * x, atol=1e-6)


# ---- solutions ----

def test_weight_scale_invariance():
    diff, ratio = weight_scale_invariance(10.0)
    assert diff < 1e-9
    assert ratio == pytest.approx(0.1, rel=1e-6)


def test_fold_batchnorm():
    rng = np.random.default_rng(6)
    bn = BatchNorm(4); bn.gamma, bn.beta = rng.normal(1, .3, 4), rng.normal(size=4)
    for _ in range(5):
        bn.forward(rng.normal(2, 3, size=(32, 4)))
    bn.training = False
    W, b, x = rng.normal(size=(5, 4)), rng.normal(size=4), rng.normal(size=(10, 5))
    W2, b2 = fold_batchnorm(W, b, bn.gamma, bn.beta, bn.running_mean, bn.running_var)
    np.testing.assert_allclose(x @ W2 + b2, bn.forward(x @ W + b), atol=1e-12)


def test_groupnorm_matches_torch_and_gradcheck():
    rng = np.random.default_rng(7)
    x, g, b = rng.normal(size=(2, 6, 3, 3)), rng.normal(1, .3, 6), rng.normal(size=6)
    w = rng.normal(size=x.shape)
    out, cache = groupnorm_forward(x, 3, g, b)
    dx, dg, db = groupnorm_backward(2 * w * out, cache)
    loss = lambda a, g_, b_: float((w * groupnorm_forward(a, 3, g_, b_)[0] ** 2).sum())
    assert max_rel_error(dx, numerical_grad(lambda a: loss(a, g, b), x)) < 1e-5
    assert max_rel_error(dg, numerical_grad(lambda a: loss(x, a, b), g)) < 1e-5
    tm = nn.GroupNorm(3, 6, dtype=torch.float64)
    with torch.no_grad():
        tm.weight.copy_(tt(g)); tm.bias.copy_(tt(b))
    np.testing.assert_allclose(out, tm(tt(x)).detach().numpy(), atol=1e-12)
    # one group = layer norm over (C, H, W); C groups = instance norm
    ones, zeros = np.ones(6), np.zeros(6)
    one = groupnorm_forward(x, 1, ones, zeros)[0].reshape(2, -1)
    np.testing.assert_allclose(one, layernorm_forward(x.reshape(2, -1), np.ones(54), np.zeros(54))[0], atol=1e-12)
    with pytest.raises(ValueError):
        groupnorm_forward(x, 4, g, b)
