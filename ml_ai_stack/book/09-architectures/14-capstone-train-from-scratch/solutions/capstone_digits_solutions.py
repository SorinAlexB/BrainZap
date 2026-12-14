"""Reference solutions for the chapter 9.14 exercises.

Exercise 1 (written). With p = 0.97 and margin 0.01 the normal formula n >= z^2 p (1 - p) / margin^2 gives
about 1,118 images, roughly three times our 360. At n = 360 the half-width is about 0.0176.

Exercise 2 (written). The baseline's test score is a reference value reported next to the model's, not a
choice: once the logistic regression's C is fixed on validation data, looking at its test accuracy changes no
decision. Tuning C on the test set would be the leak.

Exercise 3 (written). Validation accuracy keeps rising with every doubling of the data (about 0.93 at 50 images to
about 0.99 at the full 1,078 in our run) and has not flattened, so the project is data-limited at 300 images: more
labelled data or better augmentation is a better next step than a bigger model.

Exercise 4 (written). A model trained without shifts has never seen an object that is off-centre, so it
degrades quickly with the shift; the model trained with 1-pixel shifts is flat for shifts up to 1 pixel and
drops beyond what it was trained on (see the numbers in the test).

Exercise 5 (written). Dividing all logits by one positive T does not change their order, so the argmax and the
accuracy are unchanged; only the probabilities change.

Exercise 6 (written). The standard error of the per-seed differences uses the SAME seeds for both settings, which
cancels part of the seed noise (initialization and batch order are shared). A mean gain more than about two standard
errors from zero is distinguishable; the rule of the chapter (0.5 points) is a threshold on the mean, the standard
error says whether that mean can be trusted.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from capstone_digits import Config, Split, evaluate, expected_calibration_error, split_digits, train


# Exercise 1 -------------------------------------------------------------------

def required_test_size(p: float, margin: float, z: float = 1.96) -> int:
    """Smallest n with z * sqrt(p (1 - p) / n) <= margin."""
    if not 0 < p < 1 or margin <= 0:
        raise ValueError("need 0 < p < 1 and margin > 0")
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


# Exercise 2 -------------------------------------------------------------------

def baseline_scores(split: Split) -> dict[str, float]:
    """Majority-class validation accuracy; best logistic regression on validation; its test accuracy."""
    Xtr, Xva, Xte = (t.flatten(1).numpy() for t in (split.Xtr, split.Xva, split.Xte))
    ytr, yva, yte = split.ytr.numpy(), split.yva.numpy(), split.yte.numpy()
    out = {"majority_val": float(DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).score(Xva, yva))}
    best = max(((LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr), C) for C in (0.01, 0.1, 1, 10)),
               key=lambda mc: mc[0].score(Xva, yva))
    out["logreg_C"], out["logreg_val"] = best[1], float(best[0].score(Xva, yva))
    out["logreg_test"] = float(best[0].score(Xte, yte))
    return out


# Exercise 3 -------------------------------------------------------------------

def learning_curve(sizes=(50, 100, 200, 400, 1078), seeds=(0, 1, 2)) -> dict[int, tuple[float, float]]:
    """size -> (mean, std) of validation accuracy of the final configuration over seeds."""
    out = {}
    for n in sizes:
        split = split_digits(0, n_train=None if n >= 1078 else n)
        accs = [evaluate(train(split, Config(lr=1e-2, schedule=False, shift=1, seed=s))[0], split.Xva, split.yva)[1]
                for s in seeds]
        out[n] = (float(np.mean(accs)), float(np.std(accs)))
    return out


# Exercise 4 -------------------------------------------------------------------

def shift_images(X: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Move every image by (dy, dx); vacated pixels take the image's own minimum value."""
    n, _, h, w = X.shape
    fill = X.amin(dim=(1, 2, 3), keepdim=True)
    out = fill.expand(n, 1, h, w).clone()
    ys, yd = (slice(max(-dy, 0), h - max(dy, 0)), slice(max(dy, 0), h - max(-dy, 0)))
    xs, xd = (slice(max(-dx, 0), w - max(dx, 0)), slice(max(dx, 0), w - max(-dx, 0)))
    out[:, :, yd, xd] = X[:, :, ys, xs]
    return out


def shift_accuracy(model, X: torch.Tensor, y: torch.Tensor, dy: int, dx: int) -> float:
    return evaluate(model, shift_images(X, dy, dx), y)[1]


# Exercise 5 -------------------------------------------------------------------

def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """The T > 0 minimising cross-entropy of softmax(logits / T)."""
    res = minimize_scalar(lambda t: F.cross_entropy(logits / math.exp(t), y).item(), bounds=(-3, 3), method="bounded")
    return float(math.exp(res.x))


@torch.no_grad()
def temperature_report(model, split: Split) -> dict[str, float]:
    model.eval()
    T = fit_temperature(model(split.Xva), split.yva)
    out = {"T": T}
    logits = model(split.Xte)
    for name, scale in (("before", 1.0), ("after", T)):
        p = (logits / scale).softmax(1)
        out[f"ece_{name}"] = expected_calibration_error(p.numpy(), split.yte.numpy())
        out[f"nll_{name}"] = F.nll_loss(p.log(), split.yte).item()
        out[f"acc_{name}"] = float((p.argmax(1) == split.yte).float().mean())
    return out


# Exercise 6 -------------------------------------------------------------------

def paired_seed_gain(cfg_a: dict, cfg_b: dict, split: Split, seeds=range(5)) -> tuple[float, float]:
    """Mean and standard error of per-seed validation-accuracy differences (b minus a), same seeds for both."""
    diffs = []
    for s in seeds:
        a = evaluate(train(split, Config(seed=s, **cfg_a))[0], split.Xva, split.yva)[1]
        b = evaluate(train(split, Config(seed=s, **cfg_b))[0], split.Xva, split.yva)[1]
        diffs.append(b - a)
    d = np.array(diffs)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
