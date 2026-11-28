"""Regularization for deep networks (chapter 8.10): dropout, label smoothing, early stopping,
data augmentation and a tiny training harness for the digits data.

The NumPy functions (dropout, smoothed cross-entropy, shifts) have explicit
forward/backward passes; the harness uses PyTorch only to compare regularizers.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------- dropout

def dropout_forward(x: Array, p: float, rng: np.random.Generator, training: bool = True):
    """Inverted dropout: zero each entry with probability p and scale the survivors by 1/(1-p).

    Returns (out, scaled_mask). In evaluation mode the input is returned unchanged,
    which is correct because E[out] = x already holds in training mode.
    """
    if not 0.0 <= p < 1.0:
        raise ValueError("p must satisfy 0 <= p < 1")
    if not training or p == 0.0:
        return x, np.ones_like(x)
    mask = (rng.random(x.shape) >= p) / (1.0 - p)
    return x * mask, mask


def dropout_backward(dout: Array, mask: Array) -> Array:
    """Gradient of dropout: the same scaled mask multiplies the upstream gradient."""
    return dout * mask


# ------------------------------------------------------ label smoothing

def log_softmax(z: Array) -> Array:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def smoothed_targets(y: Array, num_classes: int, eps: float) -> Array:
    """(1 - eps) * one_hot(y) + eps / K for each row."""
    q = np.full((len(y), num_classes), eps / num_classes)
    q[np.arange(len(y)), y] += 1.0 - eps
    return q


def smoothed_cross_entropy(logits: Array, y: Array, eps: float = 0.1):
    """Mean cross-entropy against smoothed targets. Returns (loss, dlogits).

    loss = mean_i  -sum_k q_ik log softmax(z_i)_k,   dlogits = (softmax - q) / N.
    With eps = 0 this is the ordinary cross-entropy.
    """
    n, k = logits.shape
    logp = log_softmax(logits)
    q = smoothed_targets(y, k, eps)
    loss = float(-(q * logp).sum() / n)
    return loss, (np.exp(logp) - q) / n


# --------------------------------------------------------- early stopping

@dataclass
class EarlyStopping:
    """Stop when the validation loss has not improved by `min_delta` for `patience` epochs.

    Keeps a deep copy of the best state (any object, e.g. a model's state_dict).
    """
    patience: int = 10
    min_delta: float = 0.0
    best: float = float("inf")
    best_epoch: int = -1
    best_state: object = None
    bad_epochs: int = 0
    epoch: int = field(default=-1)

    def step(self, val_loss: float, state: object = None) -> bool:
        """Record one epoch. Returns True when training should stop."""
        self.epoch += 1
        if val_loss < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = val_loss, self.epoch, 0
            self.best_state = copy.deepcopy(state)
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


# ------------------------------------------------------------ augmentation

def random_shift(images: Array, rng: np.random.Generator, max_shift: int = 1) -> Array:
    """Shift each (H, W) image by a random integer offset in [-max_shift, max_shift]^2, filling with 0.

    images has shape (N, H, W). The label of a digit does not change under a small shift.
    """
    n, h, w = images.shape
    pad = np.pad(images, ((0, 0), (max_shift, max_shift), (max_shift, max_shift)))
    out = np.empty_like(images)
    dy = rng.integers(0, 2 * max_shift + 1, size=n)
    dx = rng.integers(0, 2 * max_shift + 1, size=n)
    for i in range(n):
        out[i] = pad[i, dy[i]:dy[i] + h, dx[i]:dx[i] + w]
    return out


# ------------------------------------------------------------ harness

def digits_small(n_train: int = 100, n_val: int = 300, seed: int = 0):
    """Digits as (N, 8, 8) images in [0, 1] split into small train, validation and the rest as test."""
    from sklearn.datasets import load_digits
    d = load_digits()
    imgs, y = d.images / 16.0, d.target
    perm = np.random.default_rng(seed).permutation(len(y))
    tr, va, te = perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
    return (imgs[tr], y[tr]), (imgs[va], y[va]), (imgs[te], y[te])


def train_digits(*, optimizer: str = "adam", lr: float = 3e-3, weight_decay: float = 0.0, dropout: float = 0.0,
                 label_smoothing: float = 0.0, augment: bool = False, early_stopping: int | None = None,
                 epochs: int = 100, batch: int = 25, width: int = 128, seed: int = 0, data=None):
    """Train a 64-width-width-10 MLP on a small digits split; return a dict of final metrics.

    optimizer is "adam" (weight_decay = L2 penalty) or "adamw" (decoupled decay).
    With early_stopping=k the best-validation-loss weights are restored after k bad epochs.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    (xtr, ytr), (xva, yva), (xte, yte) = data if data is not None else digits_small()
    flat = lambda a: torch.tensor(a.reshape(len(a), -1), dtype=torch.float32)
    Xva, Xte = flat(xva), flat(xte)
    Yva, Yte = torch.tensor(yva), torch.tensor(yte)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Dropout(dropout),
                        nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 10))
    cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.Adam
    opt = cls(net.parameters(), lr=lr, weight_decay=weight_decay)
    stopper = EarlyStopping(patience=early_stopping) if early_stopping else None
    ran = 0
    for epoch in range(epochs):
        imgs = random_shift(xtr, rng) if augment else xtr
        X, Y = flat(imgs), torch.tensor(ytr)
        net.train()
        for idx in torch.randperm(len(Y), generator=torch.Generator().manual_seed(seed * 1000 + epoch)).split(batch):
            opt.zero_grad()
            F.cross_entropy(net(X[idx]), Y[idx], label_smoothing=label_smoothing).backward()
            opt.step()
        ran += 1
        if stopper is not None:
            net.eval()
            with torch.no_grad():
                if stopper.step(F.cross_entropy(net(Xva), Yva).item(), net.state_dict()):
                    break
    if stopper is not None:
        net.load_state_dict(stopper.best_state)
    net.eval()
    with torch.no_grad():
        Xtr_, Ytr_ = flat(xtr), torch.tensor(ytr)
        train_loss = F.cross_entropy(net(Xtr_), Ytr_).item()
        train_acc = (net(Xtr_).argmax(1) == Ytr_).float().mean().item()
        test_acc = (net(Xte).argmax(1) == Yte).float().mean().item()
        test_loss = F.cross_entropy(net(Xte), Yte).item()
        shifted = flat(random_shift(xte, np.random.default_rng(12345)))
        test_acc_shifted = (net(shifted).argmax(1) == Yte).float().mean().item()
        wnorm = float(sum((m.weight ** 2).sum() for m in net if isinstance(m, nn.Linear)).sqrt())
    return {"train_loss": train_loss, "train_acc": train_acc, "test_acc": test_acc, "test_loss": test_loss, "test_acc_shifted": test_acc_shifted,
            "weight_norm": wnorm, "epochs_run": ran, "best_epoch": stopper.best_epoch if stopper else None}
