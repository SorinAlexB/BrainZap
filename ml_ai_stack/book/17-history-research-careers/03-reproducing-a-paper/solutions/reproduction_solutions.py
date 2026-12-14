"""Reference solutions for the chapter 17.3 exercises.

Exercise 2 (written). If the baseline gets default settings and the new method
gets a tuned grid, the comparison measures tuning effort, not the method. Part of
a published gain is often just this. Give each method the same tuning budget
(here: the same number of validation runs), choose on validation data, and only
then touch the test set once.

Exercise 6 (written): a plan to reproduce one claim of Ioffe and Szegedy (2015),
'batch normalization lets a network train with a larger learning rate'.
Claim: with batch norm, a learning rate that makes the plain network diverge or
stall still trains well. Hypotheses: H0 no difference in the largest stable
learning rate; H1 it is larger with batch norm. Protocol: the same MLP on digits
with and without nn.BatchNorm1d, learning rates on a log grid from 1e-3 to 10,
5 seeds each, 'stable' = final training loss below the loss of the constant
predictor. Success criterion, fixed in advance: the largest stable learning rate
with batch norm is at least 3 times the plain one for the majority of seeds.
Deviations to record: digits instead of ImageNet, MLP instead of Inception, no
additional tricks from the paper. Report: a table of loss by learning rate,
seeds as columns, and the failures, not only the successes.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from reproduce import Config, MLP, evaluate, mc_dropout_probs, deterministic_probs


def seeds_needed(std: float, half_width: float, z: float = 1.96) -> int:
    """Seeds n so that the normal-approximation interval for a mean has half-width
    `half_width`, given a seed-to-seed standard deviation `std`."""
    return math.ceil((z * std / half_width) ** 2)


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def early_stopping_run(cfg: Config, data: dict, seed: int) -> dict[str, float]:
    """Train for cfg.epochs, evaluate on validation data after every epoch, and
    report the test accuracy of the epoch with the best validation accuracy
    (ties: the earliest)."""
    torch.manual_seed(seed)
    model = MLP(cfg)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    X, y = data["train"]
    best_val, best_test, best_epoch = -1.0, 0.0, 0
    for epoch in range(cfg.epochs):
        model.train()
        order = torch.randperm(len(X))
        for i in range(0, len(X), cfg.batch_size):
            idx = order[i:i + cfg.batch_size]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_acc, _ = evaluate(model, *data["val"])
        if val_acc > best_val:
            best_val, best_test, best_epoch = val_acc, evaluate(model, *data["test"])[0], epoch + 1
    return {"val_acc": best_val, "test_acc": best_test, "epoch": best_epoch}


def mc_agreement(model: MLP, X: torch.Tensor, sample_counts: list[int], seed: int = 0) -> list[float]:
    """For each k in `sample_counts`, the fraction of inputs on which the argmax of the
    k-sample Monte-Carlo average equals the argmax of the weight-scaled network."""
    det = deterministic_probs(model, X).argmax(1)
    return [float((mc_dropout_probs(model, X, k, seed).argmax(1) == det).float().mean())
            for k in sample_counts]
