"""Training patterns: Rebalancing and Checkpoints (chapter 15.15)."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------- Rebalancing

def make_imbalanced(n: int = 20000, positive_rate: float = 0.02, seed: int = 0):
    """Two Gaussian blobs in 2-D with only a small fraction of positives."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < positive_rate).astype(int)
    X = rng.normal(0, 1, (n, 2)) + 1.8 * y[:, None]
    return X, y


def downsample_majority(X: np.ndarray, y: np.ndarray, seed: int = 0):
    """Keep every minority example and an equal number of randomly chosen majority examples."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = np.concatenate([pos, rng.choice(neg, size=len(pos), replace=False)])
    rng.shuffle(keep)
    return X[keep], y[keep]


def upsample_minority(X: np.ndarray, y: np.ndarray, seed: int = 0):
    """Repeat minority examples (sampling with replacement) until the classes are the same size."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
    keep = np.concatenate([np.arange(len(y)), extra])
    rng.shuffle(keep)
    return X[keep], y[keep]


def balanced_class_weights(y: np.ndarray) -> dict[int, float]:
    """Weight n / (k * n_c) for each of k classes: every class gets the same total weight."""
    n, classes = len(y), np.unique(y)
    return {int(c): float(n / (len(classes) * np.sum(y == c))) for c in classes}


def prior_correct(p: np.ndarray, train_rate: float, true_rate: float) -> np.ndarray:
    """Map probabilities from a model trained at positive rate `train_rate` back to `true_rate`.

    Resampling multiplies the odds of the positive class by a constant factor, so we undo it:
    odds_true = odds_model * [true_rate / (1 - true_rate)] / [train_rate / (1 - train_rate)].
    """
    odds = p / (1 - p)
    odds = odds * (true_rate / (1 - true_rate)) / (train_rate / (1 - train_rate))
    return odds / (1 + odds)


# ----------------------------------------------------------------- Checkpoints

@dataclass
class TrainState:
    """Everything needed to continue training exactly: weights, momentum, step and the data-order RNG."""
    w: np.ndarray
    velocity: np.ndarray
    step: int = 0
    rng_state: dict = field(default_factory=dict)


def init_state(n_features: int, seed: int) -> TrainState:
    rng = np.random.default_rng(seed)
    return TrainState(np.zeros(n_features), np.zeros(n_features), 0, rng.bit_generator.state)


def train_steps(state: TrainState, X: np.ndarray, y: np.ndarray, n_steps: int, lr: float = 0.5,
                momentum: float = 0.9, batch: int = 32) -> TrainState:
    """Mini-batch SGD with momentum for logistic regression; mutates and returns `state`."""
    rng = np.random.default_rng()
    rng.bit_generator.state = state.rng_state
    for _ in range(n_steps):
        i = rng.integers(0, len(y), batch)
        p = 1 / (1 + np.exp(-X[i] @ state.w))
        grad = X[i].T @ (p - y[i]) / batch
        state.velocity = momentum * state.velocity - lr * grad
        state.w = state.w + state.velocity
        state.step += 1
    state.rng_state = rng.bit_generator.state
    return state


def save_checkpoint(state: TrainState, path: Path) -> None:
    """Write the state atomically: write a temporary file, then rename it over the target."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    tmp.replace(path)


def load_checkpoint(path: Path) -> TrainState:
    """Read a checkpoint written by save_checkpoint (only load files you wrote yourself: pickle is not safe)."""
    with open(path, "rb") as f:
        return pickle.load(f)
