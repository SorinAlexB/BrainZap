"""Tools for training and debugging a small PyTorch network (chapter 8.11).

Everything here works on the 8x8 digits data and tiny MLPs, so each experiment
runs in well under a second. The functions are the recipe from the chapter:
overfit one batch, a learning-rate range test, a warmup-plus-cosine schedule,
gradient-norm monitoring and clipping, and a loop with switches that reproduce
the classic bugs on purpose.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------- data and models

def digits_tensors(n_train: int = 1000, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shuffled digits scaled to [0, 1]: (X_train, y_train, X_val, y_val), float32 and int64."""
    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(X))
    X, y = X[order] / 16.0, y[order]
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.int64)
    return Xt[:n_train], yt[:n_train], Xt[n_train:], yt[n_train:]


def make_mlp(hidden: Sequence[int] = (64,), p_drop: float = 0.0, seed: int = 0, n_in: int = 64, n_out: int = 10) -> nn.Sequential:
    """A ReLU MLP; dropout (if p_drop > 0) goes after each hidden activation."""
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    width = n_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        if p_drop > 0:
            layers.append(nn.Dropout(p_drop))
        width = h
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """(cross-entropy loss, accuracy) in eval mode; restores the previous mode afterwards."""
    was_training = model.training
    model.eval()
    logits = model(X)
    model.train(was_training)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


# ---------------------------------------------------------------- gradient norms

def global_grad_norm(params: Sequence[torch.Tensor]) -> float:
    """sqrt of the sum of squared gradient entries over all parameters that have a gradient."""
    total = sum(float((p.grad.double() ** 2).sum()) for p in params if p.grad is not None)
    return math.sqrt(total)


def clip_global_norm(params: Sequence[torch.Tensor], max_norm: float, eps: float = 1e-6) -> float:
    """Scale all gradients by min(1, max_norm / (norm + eps)); return the norm before clipping.

    This is the rule of `torch.nn.utils.clip_grad_norm_`: the direction of the
    gradient is kept, only its length is capped.
    """
    norm = global_grad_norm(params)
    scale = min(1.0, max_norm / (norm + eps))
    if scale < 1.0:
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)
    return norm


def update_ratio(model: nn.Module, lr: float) -> dict[str, float]:
    """lr * ||grad|| / ||weight|| per weight matrix: how big one SGD step is relative to the weights.

    Call after backward(). Values around 1e-3 are typical for a healthy run;
    1e-6 means the layer is barely learning, 1e-1 means it is being rewritten.
    """
    out = {}
    for name, p in model.named_parameters():
        if p.grad is not None and p.ndim > 1:
            out[name] = lr * p.grad.norm().item() / p.norm().item()
    return out


# ---------------------------------------------------------------- schedules

def warmup_cosine(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 0.0) -> float:
    """Learning rate at `step` (0-based): linear warmup to base_lr, then cosine decay to min_lr.

    During warmup lr = base_lr * (step + 1) / warmup_steps, so the first step is
    not exactly zero. After it, with progress p in [0, 1] over the remaining
    steps, lr = min_lr + (base_lr - min_lr) * (1 + cos(pi p)) / 2.
    """
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    p = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * p))


# ---------------------------------------------------------------- training loop

def fit(model: nn.Module, opt: torch.optim.Optimizer, X: torch.Tensor, y: torch.Tensor, steps: int,
        batch_size: int | None = None, seed: int = 0, loss_fn: Callable = F.cross_entropy,
        schedule: Callable[[int], float] | None = None, clip: float | None = None,
        shuffle: bool = True, zero_grad: bool = True, Xval: torch.Tensor | None = None,
        yval: torch.Tensor | None = None, val_every: int = 0) -> dict[str, list]:
    """Train for `steps` mini-batch steps and return per-step histories.

    batch_size None means full batch. `zero_grad=False` and `shuffle=False`
    exist only to reproduce bugs. The history holds `loss`, `grad_norm`
    (before clipping), `lr`, and, if validation data is given, `val_loss` and
    `val_acc` every `val_every` steps.
    """
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    bs = n if batch_size is None else batch_size
    hist: dict[str, list] = {"loss": [], "grad_norm": [], "lr": [], "val_step": [], "val_loss": [], "val_acc": []}
    order, pos = torch.arange(n), 0
    model.train()
    for t in range(steps):
        if pos == 0 or pos + bs > n:
            order = torch.randperm(n, generator=g) if shuffle else torch.arange(n)
            pos = 0
        idx = order[pos:pos + bs]
        pos += bs
        if schedule is not None:
            for group in opt.param_groups:
                group["lr"] = schedule(t)
        if zero_grad:
            opt.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        hist["grad_norm"].append(global_grad_norm(list(model.parameters())))
        if clip is not None:
            clip_global_norm(list(model.parameters()), clip)
        opt.step()
        hist["loss"].append(loss.item())
        hist["lr"].append(opt.param_groups[0]["lr"])
        if val_every and Xval is not None and (t + 1) % val_every == 0:
            vl, va = evaluate(model, Xval, yval)
            hist["val_step"].append(t + 1)
            hist["val_loss"].append(vl)
            hist["val_acc"].append(va)
    return hist


# ---------------------------------------------------------------- learning-rate range test

def lr_range_test(make_model: Callable[[], nn.Module], make_opt: Callable[[list, float], torch.optim.Optimizer],
                  X: torch.Tensor, y: torch.Tensor, lr_min: float = 1e-5, lr_max: float = 10.0, steps: int = 100,
                  batch_size: int = 64, beta: float = 0.9, stop_factor: float = 4.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Raise the learning rate geometrically from lr_min to lr_max, one value per mini-batch.

    Returns (lrs, smoothed_losses). Smoothing is an EMA with bias correction.
    The sweep stops early once the smoothed loss exceeds `stop_factor` times
    the best value seen (or is not finite).
    """
    model = make_model()
    opt = make_opt(list(model.parameters()), lr_min)
    g = torch.Generator().manual_seed(seed)
    lrs, smooth, ema, best = [], [], 0.0, float("inf")
    for t in range(steps):
        lr = lr_min * (lr_max / lr_min) ** (t / (steps - 1))
        for group in opt.param_groups:
            group["lr"] = lr
        idx = torch.randint(0, len(X), (batch_size,), generator=g)
        opt.zero_grad()
        loss = F.cross_entropy(model(X[idx]), y[idx])
        loss.backward()
        opt.step()
        ema = beta * ema + (1 - beta) * loss.item()
        s = ema / (1 - beta ** (t + 1))
        lrs.append(lr)
        smooth.append(s)
        best = min(best, s)
        if not math.isfinite(s) or s > stop_factor * best:
            break
    return np.array(lrs), np.array(smooth)


def suggest_lr(lrs: np.ndarray, losses: np.ndarray, back_off: float = 10.0) -> float:
    """The learning rate at the lowest smoothed loss, divided by `back_off` (a rule of thumb)."""
    return float(lrs[int(np.argmin(losses))] / back_off)


# ---------------------------------------------------------------- bug reproductions

def softmax_before_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The classic bug: cross_entropy already applies log-softmax, so this applies softmax twice."""
    return F.cross_entropy(F.softmax(logits, dim=1), target)


def best_possible_double_softmax_loss(n_classes: int) -> float:
    """Lowest value of cross_entropy(softmax(z), y): z puts 1 on the true class and 0 elsewhere.

    Probabilities lie in [0, 1], so the largest logit the second softmax can
    see is 1 and the smallest is 0, giving log(1 + (C - 1) / e).
    """
    return math.log(1.0 + (n_classes - 1) / math.e)


def regression_data(n: int = 200, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """y = 3 x1 - 2 x2 + 1 plus noise of scale 0.1, with y of shape (n,)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 2, generator=g)
    y = 3 * X[:, 0] - 2 * X[:, 1] + 1 + 0.1 * torch.randn(n, generator=g)
    return X, y


def fit_regression(shape_bug: bool, steps: int = 300, lr: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Linear regression with MSE. With shape_bug the targets stay (n,) while predictions are (n, 1).

    Returns (final training loss as the loss function reports it, true mean squared error against y).
    """
    X, y = regression_data(seed=seed)
    torch.manual_seed(seed)
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(steps):
            opt.zero_grad()
            pred = model(X)                              # shape (n, 1)
            target = y if shape_bug else y.unsqueeze(1)  # (n,) broadcasts against (n, 1) to (n, n)
            loss = F.mse_loss(pred, target)
            loss.backward()
            opt.step()
    with torch.no_grad():
        true_mse = F.mse_loss(model(X).squeeze(1), y).item()
    return loss.item(), true_mse
