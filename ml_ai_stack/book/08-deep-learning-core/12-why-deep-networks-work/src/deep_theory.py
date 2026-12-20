"""Why deep networks work, measured on small problems: linear regions of ReLU networks, depth separation
with Telgarsky's sawtooth, universal approximation by width, Hessian sharpness by power iteration, the
edge of stability, linear mode connectivity, and the lazy (neural tangent kernel) regime. Chapter 8.12."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn


def mlp(widths: list[int], act=nn.ReLU) -> nn.Sequential:
    layers = []
    for a, b in zip(widths, widths[1:]):
        layers += [nn.Linear(a, b), act()]
    return nn.Sequential(*layers[:-1])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_linear_regions(model: nn.Module, lo: float = -1.0, hi: float = 1.0, n: int = 20001, tol: float = 1e-4) -> int:
    """Number of linear pieces of a scalar function of one input on [lo, hi]: evaluate it on a fine grid and
    count the places where the slope changes. Two kinks closer than the grid spacing count as one."""
    x = torch.linspace(lo, hi, n, dtype=torch.float64).unsqueeze(1)
    y = copy.deepcopy(model).double()(x).squeeze(1)
    slope = (y[1:] - y[:-1]) / (x[1, 0] - x[0, 0])
    change = (slope[1:] - slope[:-1]).abs() > tol * (1 + slope.abs().max())
    # a kink between grid points bends two neighbouring slopes: merge adjacent flags
    starts = change & ~torch.cat([torch.tensor([False]), change[:-1]])
    return int(starts.sum()) + 1


def tent_network(depth: int) -> nn.Sequential:
    """Telgarsky's construction: the tent map t(x) = 2 relu(x) - 4 relu(x - 1/2) on [0, 1], composed `depth`
    times, is a sawtooth with 2^depth linear pieces using only 2 ReLUs per layer."""
    layers = []
    for _ in range(depth):
        l1 = nn.Linear(1, 2)
        l2 = nn.Linear(2, 1)
        with torch.no_grad():
            l1.weight[:] = torch.tensor([[1.0], [1.0]])
            l1.bias[:] = torch.tensor([0.0, -0.5])
            l2.weight[:] = torch.tensor([[2.0, -4.0]])
            l2.bias[:] = 0.0
        layers += [l1, nn.ReLU(), l2]
    return nn.Sequential(*layers)


def sawtooth(x: torch.Tensor, depth: int) -> torch.Tensor:
    for _ in range(depth):
        x = torch.where(x < 0.5, 2 * x, 2 - 2 * x)
    return x


def fit(model: nn.Module, x, y, steps: int = 3000, lr: float = 3e-3, seed: int = 0) -> float:
    """Full-batch Adam on mean squared error; returns the final training MSE."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr)
    for _ in range(steps):
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(((model(x) - y) ** 2).mean())


# ---------------------------------------------------------------- curvature
def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def hvp(loss_fn, params, v):
    """Hessian-vector product by double backpropagation: H v = d/dθ (∇L · v)."""
    loss = loss_fn()
    grads = torch.autograd.grad(loss, params, create_graph=True)
    g = torch.cat([x.reshape(-1) for x in grads])
    hv = torch.autograd.grad(g @ v, params)
    return torch.cat([x.reshape(-1) for x in hv])


def top_hessian_eigenvalue(model, loss_fn, iters: int = 50, seed: int = 0) -> float:
    """Power iteration on the Hessian of the loss with respect to all parameters (the 'sharpness')."""
    params = [p for p in model.parameters()]
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(sum(p.numel() for p in params), generator=g)
    v /= v.norm()
    lam = 0.0
    for _ in range(iters):
        hv = hvp(loss_fn, params, v)
        lam = float(v @ hv)
        v = hv / (hv.norm() + 1e-12)
    return lam


def toy_classification(n: int = 512, seed: int = 0):
    """Two interleaved spirals in 2-D, labels 0/1, a problem that needs a nonlinear boundary."""
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(n, generator=g) * 3 * math.pi + 0.5
    lab = torch.arange(n) % 2
    r = t / (3 * math.pi)
    ang = t + lab * math.pi
    x = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], 1) + 0.03 * torch.randn(n, 2, generator=g)
    return x, lab.float()


def bce_loss(model, x, y):
    return nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), y)


def train_gd(model, x, y, lr: float, steps: int, batch: int | None = None, seed: int = 0, track_every: int = 0):
    """Plain (S)GD on cross-entropy. batch=None is full-batch gradient descent. With track_every > 0, also
    returns (step, loss, sharpness) measured on the full data every track_every steps."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr)
    hist = []
    for s in range(steps):
        if batch is None:
            xb, yb = x, y
        else:
            idx = torch.randint(0, len(x), (batch,), generator=g)
            xb, yb = x[idx], y[idx]
        loss = bce_loss(model, xb, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if track_every and (s + 1) % track_every == 0:
            hist.append((s + 1, float(bce_loss(model, x, y).detach()),
                         top_hessian_eigenvalue(model, lambda: bce_loss(model, x, y), iters=20)))
    return hist


@torch.no_grad()
def accuracy(model, x, y) -> float:
    return float(((model(x).squeeze(1) > 0).float() == y).float().mean())


# ---------------------------------------------------------------- mode connectivity
@torch.no_grad()
def interpolate(m_a, m_b, alpha: float):
    m = copy.deepcopy(m_a)
    for p, pa, pb in zip(m.parameters(), m_a.parameters(), m_b.parameters()):
        p.copy_((1 - alpha) * pa + alpha * pb)
    return m


@torch.no_grad()
def loss_barrier(m_a, m_b, x, y, n: int = 11) -> tuple[float, list[float]]:
    """Losses along the straight line between two parameter vectors, and the barrier: the highest loss on
    the path minus the mean of the two end losses."""
    ls = [float(bce_loss(interpolate(m_a, m_b, a), x, y)) for a in np.linspace(0, 1, n)]
    return max(ls) - (ls[0] + ls[-1]) / 2, ls


# ---------------------------------------------------------------- lazy regime
def relative_change(model_init, model_trained) -> float:
    """||θ - θ0|| / ||θ0||: how far training moved the weights."""
    a, b = flat_params(model_init), flat_params(model_trained)
    return float((b - a).norm() / a.norm())


def empirical_ntk(model, x) -> torch.Tensor:
    """K[i, j] = ∇θ f(x_i) · ∇θ f(x_j) for a scalar-output model: the neural tangent kernel at the current
    parameters."""
    rows = []
    for xi in x:
        model.zero_grad()
        model(xi.unsqueeze(0)).sum().backward()
        rows.append(torch.cat([p.grad.reshape(-1).clone() for p in model.parameters()]))
    J = torch.stack(rows)
    return J @ J.T


def kernel_change(K0, K1) -> float:
    return float((K1 - K0).norm() / K0.norm())


class NTKParamMLP(nn.Module):
    """A one-hidden-layer network in the NTK parameterisation: f(x) = (1/sqrt(m)) v · relu(W x), with
    standard-normal weights, so the kernel has a finite limit as the width m grows."""

    def __init__(self, d_in: int, width: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(torch.randn(width, d_in, generator=g))
        self.v = nn.Parameter(torch.randn(width, generator=g))
        self.m = width

    def forward(self, x):
        return (torch.relu(x @ self.W.T) @ self.v / math.sqrt(self.m)).unsqueeze(1)


def shallow_relu_lstsq(x: torch.Tensor, y: torch.Tensor, width: int, seed: int = 0, lo: float = 0.0, hi: float = 1.0):
    """The best one-hidden-layer ReLU network with `width` units whose kinks sit at random points of
    [lo, hi]: hidden units relu(±(x - b_i)), output weights by least squares. Returns (mse, predict_fn).
    A shallow network can only bend where it has a unit, so it needs one unit per kink of the target."""
    g = torch.Generator().manual_seed(seed)
    b = (lo + (hi - lo) * torch.rand(width, generator=g)).double()
    s = torch.where(torch.rand(width, generator=g) < 0.5, -1.0, 1.0).double()

    def feats(z):
        z = z.double()
        return torch.cat([torch.relu(s * (z - b)), torch.ones_like(z), z], 1)
    w = torch.linalg.lstsq(feats(x), y.double(), driver="gelsd").solution
    pred = lambda z: (feats(z) @ w).float()
    return float(((pred(x) - y) ** 2).mean()), pred
