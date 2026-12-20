import copy

import pytest
import torch
from torch import nn

from deep_theory import (NTKParamMLP, accuracy, bce_loss, count_linear_regions, empirical_ntk, fit, hvp, interpolate,
                         kernel_change, loss_barrier, mlp, n_params, relative_change, sawtooth, shallow_relu_lstsq,
                         tent_network, toy_classification, top_hessian_eigenvalue, train_gd)


def test_tent_network_is_sawtooth_and_doubles_pieces():
    x = torch.linspace(0, 1, 1001).unsqueeze(1)
    for d in [1, 3, 5]:
        net = tent_network(d)
        assert torch.allclose(net(x), sawtooth(x, d), atol=1e-5)
        assert count_linear_regions(net, 0, 1) == 2 ** d


def test_shallow_regions_bounded_by_width():
    for seed in range(3):
        torch.manual_seed(seed)
        assert count_linear_regions(mlp([1, 10, 1]), -5, 5) <= 11


def test_shallow_lstsq_improves_with_width():
    x = torch.linspace(0, 1, 1024).unsqueeze(1)
    y = sawtooth(x, 4)
    errs = [shallow_relu_lstsq(x, y, w)[0] for w in (4, 32, 256)]
    assert errs[0] > errs[1] > errs[2]


def test_power_iteration_on_a_quadratic():
    A = torch.diag(torch.tensor([5.0, 2.0, 1.0]))
    lin = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        lin.weight[:] = torch.tensor([[1.0, -1.0, 0.5]])
    loss = lambda: 0.5 * lin.weight[0] @ A @ lin.weight[0]
    assert top_hessian_eigenvalue(lin, loss, iters=100) == pytest.approx(5.0, rel=1e-3)
    v = torch.tensor([1.0, 0.0, 0.0])
    assert torch.allclose(hvp(loss, list(lin.parameters()), v), torch.tensor([5.0, 0.0, 0.0]))


def test_interpolation_endpoints_and_barrier_zero_for_same_model():
    torch.manual_seed(0)
    a, b = mlp([2, 4, 1]), mlp([2, 4, 1])
    x = torch.randn(5, 2)
    assert torch.allclose(interpolate(a, b, 0.0)(x), a(x)) and torch.allclose(interpolate(a, b, 1.0)(x), b(x))
    xs, ys = toy_classification(64)
    assert loss_barrier(a, copy.deepcopy(a), xs, ys)[0] == pytest.approx(0.0, abs=1e-6)


def test_wider_ntk_network_moves_less():
    X = torch.nn.functional.normalize(torch.randn(10, 2, generator=torch.Generator().manual_seed(0)), dim=1)
    Y = X[:, :1]
    moves = []
    for w in (16, 1024):
        net = NTKParamMLP(2, w)
        start, K0 = copy.deepcopy(net), empirical_ntk(net, X)
        opt = torch.optim.SGD(net.parameters(), 0.5)
        for _ in range(100):
            loss = ((net(X) - Y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        moves.append((relative_change(start, net), kernel_change(K0, empirical_ntk(net, X))))
    assert moves[1][0] < moves[0][0] and moves[1][1] < moves[0][1]
