"""Learning-rate schedules as plain functions of the step (chapter 8.11), checked against torch.optim.lr_scheduler.

Every function takes the 0-based step t (the number of scheduler steps taken so far) and returns the
learning rate used for the t-th optimizer step. `Plateau` is a small stateful class because its rate
depends on the validation history, not on t.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence


def exponential_decay(t: int, lr0: float, gamma: float) -> float:
    """lr0 * gamma^t  (torch ExponentialLR)."""
    return lr0 * gamma ** t


def power_decay(t: int, lr0: float, s: float, c: float = 1.0) -> float:
    """lr0 / (1 + t / s)^c  (Geron's power scheduling; torch needs LambdaLR for it)."""
    return lr0 / (1.0 + t / s) ** c


def step_decay(t: int, lr0: float, step_size: int, gamma: float) -> float:
    """lr0 * gamma^floor(t / step_size)  (torch StepLR)."""
    return lr0 * gamma ** (t // step_size)


def piecewise_constant(t: int, boundaries: Sequence[int], values: Sequence[float]) -> float:
    """values[i] while boundaries[i-1] <= t < boundaries[i]; len(values) == len(boundaries) + 1."""
    if len(values) != len(boundaries) + 1:
        raise ValueError("need one more value than boundaries")
    return values[sum(t >= b for b in boundaries)]


def cosine_restarts(t: int, lr_max: float, T_0: int, T_mult: int = 1, eta_min: float = 0.0) -> float:
    """SGDR (Loshchilov and Hutter 2017): cosine decay from lr_max to eta_min over a cycle of T_0 steps,
    then restart; each cycle is T_mult times longer than the one before. torch CosineAnnealingWarmRestarts."""
    T_i, T_cur = T_0, t
    while T_cur >= T_i:
        T_cur -= T_i
        T_i *= T_mult
    return eta_min + (lr_max - eta_min) * 0.5 * (1.0 + math.cos(math.pi * T_cur / T_i))


def restart_steps(total: int, T_0: int, T_mult: int = 1) -> list[int]:
    """Steps at which a restart happens (the lr jumps back to lr_max)."""
    out, start, T = [], 0, T_0
    while start + T < total:
        start += T
        out.append(start)
        T *= T_mult
    return out


def one_cycle(t: int, total_steps: int, max_lr: float, pct_start: float = 0.3, div_factor: float = 25.0,
              final_div_factor: float = 1e4) -> float:
    """1cycle (Smith 2018), torch OneCycleLR with cosine annealing and two phases:
    lr rises from max_lr/div_factor to max_lr over the first pct_start of the run, then falls
    to (max_lr/div_factor)/final_div_factor."""
    initial = max_lr / div_factor
    final = initial / final_div_factor
    end1 = pct_start * total_steps - 1
    end2 = total_steps - 1
    cos_anneal = lambda a, b, p: b + (a - b) / 2.0 * (math.cos(math.pi * p) + 1.0)
    if t <= end1:
        return cos_anneal(initial, max_lr, t / end1)
    return cos_anneal(max_lr, final, (t - end1) / (end2 - end1))


def one_cycle_momentum(t: int, total_steps: int, pct_start: float = 0.3, base_momentum: float = 0.85,
                       max_momentum: float = 0.95) -> float:
    """Momentum moves opposite to the learning rate: max_momentum -> base_momentum -> max_momentum."""
    end1 = pct_start * total_steps - 1
    end2 = total_steps - 1
    cos_anneal = lambda a, b, p: b + (a - b) / 2.0 * (math.cos(math.pi * p) + 1.0)
    if t <= end1:
        return cos_anneal(max_momentum, base_momentum, t / end1)
    return cos_anneal(base_momentum, max_momentum, (t - end1) / (end2 - end1))


class Plateau:
    """Performance scheduling: multiply the rate by `factor` once the validation loss has not improved
    for more than `patience` epochs (torch ReduceLROnPlateau, mode="min", relative threshold).

    "Improved" means loss < best * (1 - threshold). After a cut, `cooldown` epochs pass before
    bad epochs are counted again. The rate never goes below min_lr, and a cut smaller than eps is skipped.
    """

    def __init__(self, lr: float, factor: float = 0.1, patience: int = 10, threshold: float = 1e-4,
                 cooldown: int = 0, min_lr: float = 0.0, eps: float = 1e-8):
        self.lr, self.factor, self.patience = lr, factor, patience
        self.threshold, self.cooldown, self.min_lr, self.eps = threshold, cooldown, min_lr, eps
        self.best = math.inf
        self.bad_epochs = 0
        self.cooldown_counter = 0

    def step(self, val_loss: float) -> float:
        if val_loss < self.best * (1.0 - self.threshold):
            self.best, self.bad_epochs = val_loss, 0
        else:
            self.bad_epochs += 1
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.bad_epochs = 0
        if self.bad_epochs > self.patience:
            new_lr = max(self.lr * self.factor, self.min_lr)
            if self.lr - new_lr > self.eps:
                self.lr = new_lr
            self.cooldown_counter = self.cooldown
            self.bad_epochs = 0
        return self.lr


def torch_trace(make_scheduler: Callable, steps: int, lr: float = 0.1, momentum: bool = False):
    """Record the lr (and momentum, if the scheduler cycles it) that a torch scheduler sets for each step.

    make_scheduler(optimizer) returns the scheduler. The first value is the rate before any scheduler.step().
    """
    import torch

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=lr, momentum=0.9 if momentum else 0.0)
    sched = make_scheduler(opt)
    lrs, moms = [], []
    for _ in range(steps):
        lrs.append(opt.param_groups[0]["lr"])
        moms.append(opt.param_groups[0].get("momentum", 0.0))
        opt.step()
        sched.step()
    return lrs, moms


def train_with_schedule(name: str, steps: int = 300, base: float = 0.03, seed: int = 0, batch_size: int = 64,
                        epoch_len: int = 10):
    """Train the 64-64-64-10 digits MLP with Adam under the named schedule; return (train loss of the
    last 10 steps, validation loss, validation accuracy, final lr).

    names: "constant", "exponential", "power", "step", "plateau", "restarts", "one_cycle", "warmup_cosine".
    "plateau" checks the validation loss every `epoch_len` steps (an "epoch" here), the rest are functions of the step.
    """
    import numpy as np
    import torch

    from training_recipes import digits_tensors, evaluate, fit, make_mlp, warmup_cosine

    Xtr, ytr, Xva, yva = digits_tensors()
    model = make_mlp((64, 64), seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=base)
    funcs = {
        "constant": lambda t: base,
        "exponential": lambda t: exponential_decay(t, base, 0.99),
        "power": lambda t: power_decay(t, base, 30.0),
        "step": lambda t: step_decay(t, base, 100, 0.2),
        "restarts": lambda t: cosine_restarts(t, base, 50, 2),
        "one_cycle": lambda t: one_cycle(t, steps, base),
        "warmup_cosine": lambda t: warmup_cosine(t, steps, 30, base),
    }
    if name == "plateau":
        sched = Plateau(base, factor=0.3, patience=2)
        hist_loss = []
        for e in range(steps // epoch_len):
            h = fit(model, opt, Xtr, ytr, steps=epoch_len, batch_size=batch_size, seed=seed * 1000 + e)
            hist_loss += h["loss"]
            new = sched.step(evaluate(model, Xva, yva)[0])
            for g in opt.param_groups:
                g["lr"] = new
        train_loss, final_lr = float(np.mean(hist_loss[-10:])), sched.lr
    else:
        h = fit(model, opt, Xtr, ytr, steps=steps, batch_size=batch_size, seed=seed, schedule=funcs[name])
        train_loss, final_lr = float(np.mean(h["loss"][-10:])), h["lr"][-1]
    vl, va = evaluate(model, Xva, yva)
    return train_loss, vl, va, final_lr
