"""Reference solutions for the chapter 8.11 exercises.

Exercise 1. A uniform prediction gives probability 1/K to the true class, so the
cross-entropy is ln K. Multiplying the last layer's weights by 10 multiplies the
logits by about 10, so the initial prediction is confidently wrong on most
examples: the loss is far above ln K (the "too confident" failure). A network
stuck at ln K, by contrast, starts right and then fails to move.

Exercise 2. Linear decay reaches exactly 0 at the end; cosine decays slowly at
first and last and fastest in the middle, which keeps the rate high for longer and
then settles gently. In practice the two perform within noise of each other for
most tasks, so the choice rarely matters more than the peak rate and the length.

Exercise 3. Correct loss: passes. softmax before cross_entropy: the loss has a
floor of log(1 + (K - 1)/e) = 1.46 for K = 10, so look at the loss function's
inputs. Learning rate 1e-6: the loss barely moves from ln K, so look at the
learning rate and at whether the optimizer holds the parameters.

Exercise 4. backward() adds into .grad. After m micro-batch backward() calls
without zero_grad in between, .grad holds the sum of m gradients, exactly as when
zero_grad is forgotten across steps. The sum of m micro-batch mean-losses'
gradients is m times the mean gradient over the m micro-batches, so each loss is
divided by m to get the gradient of the full-batch mean (when the micro-batches
have equal size). If the last one is smaller, dividing by m weights its examples
too much; weight each micro-batch loss by its share of the examples instead.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from training_recipes import evaluate, fit


def expected_initial_loss(n_classes: int) -> float:
    return math.log(n_classes)


def initial_loss_ok(model: nn.Module, X: torch.Tensor, y: torch.Tensor, n_classes: int, tol: float = 1.2) -> bool:
    loss = evaluate(model, X, y)[0]
    target = expected_initial_loss(n_classes)
    return target / tol <= loss <= target * tol


def warmup_linear(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    last = max(1, total_steps - 1 - warmup_steps)
    return base_lr * max(0.0, 1.0 - (step - warmup_steps) / last)


def overfit_one_batch(make_model: Callable[[], nn.Module], loss_fn: Callable, X: torch.Tensor, y: torch.Tensor,
                      lr: float, steps: int = 200) -> float:
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    hist = fit(model, opt, X, y, steps=steps, loss_fn=loss_fn)
    return hist["loss"][-1]


def accumulated_step(model: nn.Module, opt: torch.optim.Optimizer, X: torch.Tensor, y: torch.Tensor,
                     micro_batches: int, scale: bool = True) -> None:
    """One optimizer step from `micro_batches` equal chunks of (X, y), accumulating gradients."""
    opt.zero_grad()
    for xb, yb in zip(X.chunk(micro_batches), y.chunk(micro_batches)):
        loss = F.cross_entropy(model(xb), yb)
        (loss / micro_batches if scale else loss).backward()
    opt.step()
