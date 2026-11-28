"""Tools for a small, honest paper reproduction: the experiment (dropout in an
MLP on scikit-learn's digits), seeded repeated runs, variance reporting, paired
comparisons and a deviation log. Everything runs on one CPU thread."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

N_CLASSES = 10


@dataclass(frozen=True)
class Config:
    """One experimental condition. `drop_hidden` is the probability of dropping a
    hidden unit (so the retention probability is 1 - drop_hidden); `drop_input` is
    the same for input pixels."""
    hidden: tuple[int, ...] = (256, 256)
    drop_hidden: float = 0.0
    drop_input: float = 0.0
    weight_decay: float = 0.0
    lr: float = 0.05
    momentum: float = 0.9
    epochs: int = 50
    batch_size: int = 50


def make_split(split_seed: int = 0, n_train: int = 400, n_val: int = 300):
    """Stratified train / validation / test split of the 1797 digits, pixels scaled
    to [0, 1]. A small training set makes overfitting visible."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.4, random_state=split_seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, train_size=n_train, test_size=n_val, random_state=split_seed, stratify=y_rest)
    t = lambda a, dt: torch.tensor(a, dtype=dt)
    return {k: (t(a, torch.float32), t(b, torch.long)) for k, (a, b) in
            {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}.items()}


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        layers: list[nn.Module] = [nn.Dropout(cfg.drop_input)]
        width = 64
        for h in cfg.hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(cfg.drop_hidden)]
            width = h
        layers.append(nn.Linear(width, N_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """(accuracy, mean cross-entropy) with dropout off."""
    model.eval()
    logits = model(X)
    return float((logits.argmax(1) == y).float().mean()), float(nn.functional.cross_entropy(logits, y))


def train_model(cfg: Config, data: dict, seed: int) -> MLP:
    """Train with SGD + momentum. `seed` controls initialisation, batch order and dropout masks."""
    torch.manual_seed(seed)
    model = MLP(cfg)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    X, y = data["train"]
    for _ in range(cfg.epochs):
        model.train()
        order = torch.randperm(len(X))
        for i in range(0, len(X), cfg.batch_size):
            idx = order[i:i + cfg.batch_size]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def run(cfg: Config, data: dict, seed: int) -> dict[str, float]:
    """Train one model and return its train/val/test accuracy and test loss."""
    model = train_model(cfg, data, seed)
    out = {}
    for name in ("train", "val", "test"):
        acc, loss = evaluate(model, *data[name])
        out[f"{name}_acc"] = acc
        if name == "test":
            out["test_loss"] = loss
    return out


def run_seeds(cfg: Config, data: dict, seeds, key: str = "test_acc") -> np.ndarray:
    """Metric `key` for each seed."""
    return np.array([run(cfg, data, s)[key] for s in seeds])


# --- reporting ------------------------------------------------------------------

def summarize(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean, sample standard deviation, and a 95% percentile-bootstrap interval for the mean."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return {"n": len(x), "mean": float(x.mean()), "std": float(x.std(ddof=1)),
            "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5))}


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Compare conditions run with the same seeds. Reports the mean paired
    difference (a - b), its t-based 95% interval and the paired t-test p-value."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    t_crit = stats.t.ppf(0.975, n - 1)
    p = float(stats.ttest_rel(a, b).pvalue)
    return {"mean_diff": float(d.mean()), "ci_low": float(d.mean() - t_crit * se),
            "ci_high": float(d.mean() + t_crit * se), "p_value": p, "wins": int((d > 0).sum()), "n": n}


@dataclass
class Deviation:
    item: str
    paper: str
    ours: str
    why: str
    expected_effect: str


@dataclass
class ReproductionReport:
    """A reproduction written down: claims, results, deviations."""
    paper: str
    claims: list[str] = field(default_factory=list)
    results: dict[str, str] = field(default_factory=dict)       # claim -> verdict text
    deviations: list[Deviation] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [f"# Reproduction of {self.paper}", "", "## Claims and outcomes", ""]
        for c in self.claims:
            lines.append(f"- **{c}**: {self.results.get(c, 'not tested')}")
        lines += ["", "## Deviations from the paper", "", "| Item | Paper | Ours | Why | Expected effect |", "| --- | --- | --- | --- | --- |"]
        for d in self.deviations:
            lines.append(f"| {d.item} | {d.paper} | {d.ours} | {d.why} | {d.expected_effect} |")
        return "\n".join(lines)


# --- Monte-Carlo model averaging vs weight scaling --------------------------------

@torch.no_grad()
def mc_dropout_probs(model: MLP, X: torch.Tensor, n_samples: int, seed: int = 0) -> torch.Tensor:
    """Average predicted class probabilities over `n_samples` random thinned
    networks (dropout left on)."""
    torch.manual_seed(seed)
    model.train()
    total = torch.zeros(len(X), N_CLASSES)
    for _ in range(n_samples):
        total += model(X).softmax(dim=1)
    model.eval()
    return total / n_samples


@torch.no_grad()
def deterministic_probs(model: MLP, X: torch.Tensor) -> torch.Tensor:
    """Predicted probabilities of the single network with dropout off. torch's dropout
    is 'inverted' (it rescales at training time), so this is the paper's test-time
    weight-scaling rule."""
    model.eval()
    return model(X).softmax(dim=1)
