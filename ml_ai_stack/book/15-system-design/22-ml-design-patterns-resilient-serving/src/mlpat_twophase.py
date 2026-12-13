"""Two-Phase Predictions: a cheap on-device gate and a heavy cloud model; offline queues (chapter 15.22)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def make_events(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic sensor events. 2 cheap features (columns 0-1, available on the device) and 8 detailed ones
    (columns 2-9, only the cloud model uses them). About 6% are real events; real events raise the cheap features
    a little and the detailed ones in a pattern that needs a non-linear model to read."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.06).astype(int)
    x = rng.normal(size=(n, 10))
    x[:, :2] += 1.1 * y[:, None]
    detail = x[:, 2:6]
    x[:, 2] += 1.8 * y * np.sign(x[:, 3])                 # sign interaction: invisible to a linear model on its own
    x[:, 4] += 1.5 * y * (detail[:, 3] ** 2 - 1)
    return x, y


@dataclass
class TwoPhase:
    gate: LogisticRegression
    heavy: MLPClassifier
    cost_device: float = 0.1
    cost_cloud: float = 1.0

    @staticmethod
    def fit(x: np.ndarray, y: np.ndarray, seed: int = 0) -> "TwoPhase":
        gate = LogisticRegression(max_iter=500).fit(x[:, :2], y)
        heavy = MLPClassifier((32, 16), max_iter=300, random_state=seed).fit(x, y)
        return TwoPhase(gate, heavy)

    def gate_scores(self, x: np.ndarray) -> np.ndarray:
        return self.gate.predict_proba(x[:, :2])[:, 1]

    def decide(self, x: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
        """Returns (final decision, boolean 'sent to the cloud'). Events the gate keeps are answered 'no event'."""
        sent = self.gate_scores(x) >= threshold
        out = np.zeros(len(x), dtype=int)
        if sent.any():
            out[sent] = self.heavy.predict(x[sent])
        return out, sent

    def report(self, x: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, float]:
        out, sent = self.decide(x, threshold)
        tp = int(((out == 1) & (y == 1)).sum())
        return {"sent": float(sent.mean()), "recall": tp / max(int(y.sum()), 1),
                "precision": tp / max(int(out.sum()), 1),
                "cost": float(len(x) * self.cost_device + sent.sum() * self.cost_cloud)}


@dataclass
class OfflineQueue:
    """Requests made while the network is down are queued and replayed, in order and once each, on reconnect.
    Answers are cached by request key so that a repeated request costs nothing."""
    send: object                                   # callable(key, x) -> answer
    online: bool = True
    queue: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)      # every key actually sent to the cloud

    def request(self, key: str, x: np.ndarray):
        if key in self.cache:
            return self.cache[key]
        if not self.online:
            self.queue.append((key, x))
            return None
        return self._send(key, x)

    def _send(self, key, x):
        self.calls.append(key)
        self.cache[key] = self.send(key, x)
        return self.cache[key]

    def reconnect(self) -> int:
        self.online = True
        pending, self.queue = self.queue, []
        for key, x in pending:
            if key not in self.cache:
                self._send(key, x)
        return len(pending)


def estimate_gate_recall_from_sample(gate_scores: np.ndarray, truth_for_sample: np.ndarray, sample_idx: np.ndarray,
                                     threshold: float) -> float:
    """Recall of the gate estimated from a random sample of events whose true label was obtained anyway
    (for example by always sending a small random share of events to the cloud and to labelling)."""
    s = gate_scores[sample_idx] >= threshold
    pos = truth_for_sample == 1
    return float((s & pos).sum() / max(pos.sum(), 1))
