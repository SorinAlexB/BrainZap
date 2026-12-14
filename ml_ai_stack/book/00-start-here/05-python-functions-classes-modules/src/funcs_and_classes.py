"""Functions, generators and classes used in chapter 0.5.

Run it as a script to see the `if __name__ == "__main__":` block at the bottom:

    python book/00-start-here/05-python-functions-classes-modules/src/funcs_and_classes.py
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence


def batches(items: Sequence, size: int) -> Iterator[list]:
    """Yield consecutive chunks of `size` items; the last chunk may be shorter."""
    if size < 1:
        raise ValueError("size must be at least 1")
    for start in range(0, len(items), size):
        yield list(items[start:start + size])


class RunningStats:
    """Mean and variance of a stream of numbers, updated one value at a time.

    Uses Welford's (1962) update, which avoids the precision loss of the
    textbook formula mean(x**2) - mean(x)**2.
    """

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self._m2 = 0.0  # sum of squared differences from the current mean

    def add(self, x: float) -> None:
        """Include one more value."""
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self._m2 += delta * (x - self.mean)

    def update(self, xs) -> "RunningStats":
        """Include every value of an iterable; returns self so calls can be chained."""
        for x in xs:
            self.add(x)
        return self

    def variance(self, ddof: int = 0) -> float:
        """Divide the squared differences by n - ddof (ddof=1 gives the sample variance)."""
        if self.n - ddof <= 0:
            raise ValueError("not enough values")
        return self._m2 / (self.n - ddof)

    def std(self, ddof: int = 0) -> float:
        """Standard deviation: the square root of the variance."""
        return math.sqrt(self.variance(ddof))

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return f"RunningStats(n={self.n}, mean={self.mean:.4g})"


class Model:
    """The smallest useful model interface: fit on data, then predict."""

    def fit(self, X, y) -> "Model":
        raise NotImplementedError

    def predict(self, X) -> list:
        raise NotImplementedError

    def score(self, X, y) -> float:
        """Fraction of exact matches between predictions and y."""
        preds = self.predict(X)
        return sum(p == t for p, t in zip(preds, y)) / len(y)


class MajorityClassifier(Model):
    """Always predicts the most common label seen in fit (ties: smallest label)."""

    def fit(self, X, y) -> "MajorityClassifier":
        counts: dict = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        self.label_ = min(counts, key=lambda lab: (-counts[lab], lab))
        return self

    def predict(self, X) -> list:
        return [self.label_ for _ in X]


class MeanRegressor(Model):
    """Always predicts the mean of the training targets."""

    def fit(self, X, y) -> "MeanRegressor":
        self.mean_ = RunningStats().update(y).mean
        return self

    def predict(self, X) -> list:
        return [self.mean_ for _ in X]

    def score(self, X, y) -> float:
        """R squared, as scikit-learn's regressors report: 1 - SS_residual / SS_total.

        Overrides the parent's accuracy, which makes no sense for real numbers.
        """
        preds = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((t - p) ** 2 for p, t in zip(preds, y))
        ss_tot = sum((t - y_mean) ** 2 for t in y)
        if ss_tot == 0:
            raise ValueError("R squared is undefined when every target is equal")
        return 1 - ss_res / ss_tot


if __name__ == "__main__":
    stats = RunningStats().update([2, 4, 4, 4, 5, 5, 7, 9])
    print(stats, "std", stats.std())
