"""SGD, momentum, Nesterov, AdaGrad, RMSprop, Adam, AdamW, Adamax and NAdam from scratch (chapter 8.8).

Each optimizer holds a list of NumPy parameter arrays and updates them in place
when `step(grads)` is called with one gradient array per parameter. The update
rules follow torch.optim exactly (same defaults, same placement of eps, same
weight-decay convention), so the two can be compared step for step.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

Array = np.ndarray


class Optimizer:
    def __init__(self, params: Sequence[Array], lr: float):
        self.params = list(params)
        self.lr = lr
        self.t = 0                                    # number of steps taken

    def step(self, grads: Sequence[Array]) -> None:
        if len(grads) != len(self.params):
            raise ValueError("need one gradient per parameter")
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self._update(i, p, np.asarray(g, dtype=p.dtype))

    def _update(self, i: int, p: Array, g: Array) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """p -= lr * d, with d = g (+ momentum buffer, optionally Nesterov).

    weight_decay adds weight_decay * p to the gradient (L2 regularization).
    The momentum buffer starts as the first gradient, as in PyTorch.
    """

    def __init__(self, params, lr: float, momentum: float = 0.0, dampening: float = 0.0,
                 nesterov: bool = False, weight_decay: float = 0.0):
        super().__init__(params, lr)
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum needs momentum > 0 and dampening = 0")
        self.momentum, self.dampening, self.nesterov, self.weight_decay = momentum, dampening, nesterov, weight_decay
        self.buf: list[Array | None] = [None] * len(self.params)

    def _update(self, i, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        if self.momentum:
            if self.buf[i] is None:
                self.buf[i] = g.copy()
            else:
                self.buf[i] = self.momentum * self.buf[i] + (1 - self.dampening) * g
            g = g + self.momentum * self.buf[i] if self.nesterov else self.buf[i]
        p -= self.lr * g


class Adagrad(Optimizer):
    """Divide each coordinate's step by the root of its summed squared gradients."""

    def __init__(self, params, lr: float = 0.01, eps: float = 1e-10, weight_decay: float = 0.0):
        super().__init__(params, lr)
        self.eps, self.weight_decay = eps, weight_decay
        self.sum_sq = [np.zeros_like(p) for p in self.params]

    def _update(self, i, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        self.sum_sq[i] += g * g
        p -= self.lr * g / (np.sqrt(self.sum_sq[i]) + self.eps)


class RMSprop(Optimizer):
    """Divide each coordinate's step by the root of an exponential moving average of g^2."""

    def __init__(self, params, lr: float = 0.01, alpha: float = 0.99, eps: float = 1e-8,
                 momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__(params, lr)
        self.alpha, self.eps, self.momentum, self.weight_decay = alpha, eps, momentum, weight_decay
        self.sq = [np.zeros_like(p) for p in self.params]
        self.buf = [np.zeros_like(p) for p in self.params]

    def _update(self, i, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        self.sq[i] = self.alpha * self.sq[i] + (1 - self.alpha) * g * g
        d = g / (np.sqrt(self.sq[i]) + self.eps)
        if self.momentum:
            self.buf[i] = self.momentum * self.buf[i] + d
            d = self.buf[i]
        p -= self.lr * d


class Adam(Optimizer):
    """Adam with bias correction. decoupled=True gives AdamW.

    Adam:  weight_decay is L2: weight_decay * p is added to the gradient.
    AdamW: p is first multiplied by (1 - lr * weight_decay), then the Adam step
           uses the raw gradient.
    """

    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0, decoupled: bool = False,
                 bias_correction: bool = True):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.weight_decay, self.decoupled = eps, weight_decay, decoupled
        self.bias_correction = bias_correction
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def _update(self, i, p, g):
        if self.weight_decay:
            if self.decoupled:
                p *= 1 - self.lr * self.weight_decay
            else:
                g = g + self.weight_decay * p
        self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
        self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
        m_hat, v_hat = self.m[i], self.v[i]
        if self.bias_correction:
            m_hat = m_hat / (1 - self.b1 ** self.t)
            v_hat = v_hat / (1 - self.b2 ** self.t)
        p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class Adamax(Optimizer):
    """Adam with the second moment replaced by an exponentially weighted infinity norm.

    u <- max(beta2 * u, |g| + eps); step = lr * m / ((1 - beta1^t) * u). u needs no bias
    correction: a maximum started at 0 is already at the scale of the gradient after one step.
    """

    def __init__(self, params, lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.weight_decay = eps, weight_decay
        self.m = [np.zeros_like(p) for p in self.params]
        self.u = [np.zeros_like(p) for p in self.params]

    def _update(self, i, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
        self.u[i] = np.maximum(self.b2 * self.u[i], np.abs(g) + self.eps)
        p -= self.lr / (1 - self.b1 ** self.t) * self.m[i] / self.u[i]


class NAdam(Optimizer):
    """Adam with Nesterov momentum on the first moment (Dozat 2016), PyTorch's form.

    The momentum coefficient follows a schedule mu_t = beta1 * (1 - 0.5 * 0.96^(t * psi)),
    psi = momentum_decay. The step combines the current gradient, weighted for the
    look-ahead, with the momentum buffer evaluated one step ahead (mu_(t+1)).
    """

    def __init__(self, params, lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0, momentum_decay: float = 4e-3):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.weight_decay, self.psi = eps, weight_decay, momentum_decay
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.mu_product = 1.0
        self._mu_t = self._mu_next = 0.0

    def step(self, grads):
        # the schedule is shared by all parameters, so advance it once per step
        t = self.t + 1
        self._mu_t = self.b1 * (1 - 0.5 * 0.96 ** (t * self.psi))
        self._mu_next = self.b1 * (1 - 0.5 * 0.96 ** ((t + 1) * self.psi))
        self.mu_product *= self._mu_t
        super().step(grads)

    def _update(self, i, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
        self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
        denom = np.sqrt(self.v[i] / (1 - self.b2 ** self.t)) + self.eps
        p -= self.lr * (1 - self._mu_t) / (1 - self.mu_product) * g / denom
        p -= self.lr * self._mu_next / (1 - self.mu_product * self._mu_next) * self.m[i] / denom


def AdamW(params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
          weight_decay: float = 0.01) -> Adam:
    """AdamW with PyTorch's defaults (note weight_decay defaults to 0.01, Adam's to 0)."""
    return Adam(params, lr, betas, eps, weight_decay, decoupled=True)


# --- test problems -------------------------------------------------------------------

def quadratic(scales: Sequence[float]) -> tuple[Callable[[Array], float], Callable[[Array], Array]]:
    """f(x) = 0.5 * sum_i scales_i * x_i^2 and its gradient. Condition number max/min."""
    a = np.asarray(scales, dtype=float)
    return (lambda x: float(0.5 * np.sum(a * x * x))), (lambda x: a * x)


def steps_to_tolerance(make_opt: Callable[[list[Array]], Optimizer], f, grad, x0: Sequence[float],
                       tol: float = 1e-6, max_steps: int = 10_000) -> int:
    """Number of steps until f(x) < tol (max_steps + 1 if never; stops early on divergence)."""
    x = np.array(x0, dtype=float)
    opt = make_opt([x])
    for k in range(1, max_steps + 1):
        opt.step([grad(x)])
        val = f(x)
        if val < tol:
            return k
        if not np.isfinite(val) or val > 1e12:
            break
    return max_steps + 1


def run(make_opt: Callable[[list[Array]], Optimizer], grad, x0: Sequence[float], steps: int) -> Array:
    """Path of x over `steps` steps, shape (steps + 1, dim)."""
    x = np.array(x0, dtype=float)
    opt = make_opt([x])
    path = [x.copy()]
    for _ in range(steps):
        opt.step([grad(x)])
        path.append(x.copy())
    return np.array(path)


# --- a small MLP whose gradients come from PyTorch autograd ------------------------

def init_mlp_params(sizes: Sequence[int], seed: int = 0) -> list[Array]:
    """[W1, b1, W2, b2, ...] with He-normal weights (in, out) and zero biases, float64."""
    rng = np.random.default_rng(seed)
    params: list[Array] = []
    for m, n in zip(sizes[:-1], sizes[1:]):
        params += [rng.normal(0.0, np.sqrt(2.0 / m), size=(m, n)), np.zeros(n)]
    return params


def mlp_loss_and_grads(params: Sequence[Array], X: Array, y: Array) -> tuple[float, list[Array]]:
    """Cross-entropy of a ReLU MLP (logits = last layer) and its gradients, via torch autograd."""
    import torch
    import torch.nn.functional as F

    ts = [torch.tensor(p, requires_grad=True) for p in params]
    h = torch.as_tensor(X, dtype=torch.float64)
    for k in range(0, len(ts), 2):
        h = h @ ts[k] + ts[k + 1]
        if k < len(ts) - 2:
            h = torch.relu(h)
    loss = F.cross_entropy(h, torch.as_tensor(y))
    grads = torch.autograd.grad(loss, ts)
    return loss.item(), [g.numpy() for g in grads]


def mlp_accuracy(params: Sequence[Array], X: Array, y: Array) -> float:
    h = np.asarray(X, dtype=float)
    for k in range(0, len(params), 2):
        h = h @ params[k] + params[k + 1]
        if k < len(params) - 2:
            h = np.maximum(h, 0.0)
    return float(np.mean(h.argmax(1) == y))


def train_mlp(make_opt: Callable[[list[Array]], Optimizer], X: Array, y: Array, sizes: Sequence[int],
              epochs: int = 5, batch_size: int = 64, seed: int = 0) -> tuple[list[Array], list[float]]:
    """Mini-batch training with a scratch optimizer. Returns (params, loss per step)."""
    params = init_mlp_params(sizes, seed)
    opt = make_opt(params)
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for i in range(0, len(y), batch_size):
            idx = perm[i:i + batch_size]
            loss, grads = mlp_loss_and_grads(params, X[idx], y[idx])
            opt.step(grads)
            losses.append(loss)
    return params, losses


# --- step-for-step comparison with torch.optim -------------------------------------

def digits_data(n: int = 512, seed: int = 0) -> tuple[Array, Array]:
    """The first n digits images (standardized, float64) and labels, in a fixed shuffled order."""
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    idx = np.random.default_rng(seed).permutation(len(y))[:n]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    return X[idx], y[idx]


def compare_with_torch(make_scratch: Callable[[list[Array]], Optimizer], make_torch: Callable[[list], object],
                       steps: int = 100, sizes: Sequence[int] = (64, 32, 10), batch_size: int = 64,
                       seed: int = 0) -> float:
    """Train the same MLP twice from the same start, once with a scratch optimizer and once with
    a torch.optim optimizer, on the same mini-batches. Returns the largest absolute difference
    between the two sets of parameters after `steps` steps (float64)."""
    import torch

    X, y = digits_data(seed=seed)
    ours = init_mlp_params(sizes, seed)
    theirs = [torch.tensor(p.copy(), requires_grad=True) for p in ours]
    opt_ours, opt_theirs = make_scratch(ours), make_torch(theirs)
    n_batches = len(y) // batch_size
    for k in range(steps):
        idx = slice((k % n_batches) * batch_size, (k % n_batches + 1) * batch_size)
        _, grads = mlp_loss_and_grads(ours, X[idx], y[idx])
        opt_ours.step(grads)
        _, grads_t = mlp_loss_and_grads([t.detach().numpy() for t in theirs], X[idx], y[idx])
        for t, g in zip(theirs, grads_t):
            t.grad = torch.tensor(g)
        opt_theirs.step()
    return max(float(np.abs(p - t.detach().numpy()).max()) for p, t in zip(ours, theirs))


def weight_decay_demo(decoupled: bool, steps: int = 1000, lr: float = 1e-2, weight_decay: float = 0.1,
                      size: float = 10.0) -> Array:
    """Two weights start at 1. The data loss gives weight 0 a gradient that alternates
    +size, -size, ... (zero on average) and weight 1 no gradient at all. Returns both
    weights after `steps` steps of Adam with L2 (decoupled=False) or AdamW (decoupled=True)."""
    w = np.array([1.0, 1.0])
    opt = Adam([w], lr=lr, weight_decay=weight_decay, decoupled=decoupled)
    for k in range(steps):
        opt.step([np.array([size * (-1.0) ** k, 0.0])])
    return w


def rotated_quadratic(scales: Sequence[float], angle: float) -> tuple[Callable[[Array], float],
                                                                    Callable[[Array], Array]]:
    """f(x) = 0.5 x^T A x in 2D with eigenvalues `scales`, eigenvectors rotated by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    A = R @ np.diag(np.asarray(scales, dtype=float)) @ R.T
    return (lambda x: float(0.5 * x @ A @ x)), (lambda x: A @ x)
