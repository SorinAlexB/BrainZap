import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from deep_theory_solutions import (hessian_trace, max_regions_shallow, permute_hidden, sam_step,
                                   sawtooth_shallow_units)
from deep_theory import bce_loss, mlp, toy_classification


def test_counts():
    assert max_regions_shallow(10) == 11
    assert sawtooth_shallow_units(5) == 31


def test_hutchinson_trace_on_quadratic():
    A = torch.diag(torch.tensor([5.0, 2.0, 1.0]))
    lin = nn.Linear(3, 1, bias=False)
    loss = lambda: 0.5 * lin.weight[0] @ A @ lin.weight[0]
    assert hessian_trace(lin, loss, n_samples=10) == pytest.approx(8.0)


def test_permutation_keeps_function():
    torch.manual_seed(0)
    m = mlp([2, 6, 1])
    x = torch.randn(7, 2)
    assert torch.allclose(permute_hidden(m, torch.randperm(6))(x), m(x), atol=1e-6)


def test_sam_reduces_loss():
    torch.manual_seed(0)
    xs, ys = toy_classification(128)
    m = mlp([2, 16, 1], act=nn.Tanh)
    opt = torch.optim.SGD(m.parameters(), 0.5)
    first = sam_step(m, lambda: bce_loss(m, xs, ys), opt)
    for _ in range(200):
        last = sam_step(m, lambda: bce_loss(m, xs, ys), opt)
    assert last < first
