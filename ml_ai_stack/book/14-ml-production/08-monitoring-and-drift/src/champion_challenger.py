"""Champion and challenger in production (chapter 14.8, step 9).

paired_t_test    t test on per-request loss differences (both models scored on the same requests)
welch_t_test     unpaired Welch t test (A/B split: different requests in each arm)
simulate_power   share of simulated experiments that reach p < 0.05, paired shadow versus A/B split
ShadowRunner     answers with the champion, runs the challenger off the response path and logs both
"""
from __future__ import annotations

import hashlib
import math
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

import numpy as np
from scipy import stats


def paired_t_test(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[float, float, float]:
    """Return (mean difference a - b, t, two-sided p) for losses of two models on the same n requests."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    return float(d.mean()), float(t), float(2 * stats.t.sf(abs(t), n - 1))


def welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Return (mean difference a - b, t, two-sided p) with the Welch-Satterthwaite degrees of freedom."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(a.mean() - b.mean()), float(t), float(2 * stats.t.sf(abs(t), df))


def simulate_losses(n: int, effect: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Per-request losses of a champion and a challenger on the same n requests.

    Every request has a difficulty d (gamma distributed: a few requests are very hard for both models). The
    champion's loss is d plus small model-specific noise; the challenger's is d - effect plus its own noise.
    """
    d = rng.gamma(shape=2.0, scale=1.0, size=n)
    return d + rng.normal(0, 0.2, n), d - effect + rng.normal(0, 0.2, n)


def simulate_power(n_requests: int, effect: float, reps: int = 400, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """(paired power, A/B power) when `n_requests` requests are available in total.

    Shadow mode scores every request with both models and pairs the losses. An A/B split sends n/2 requests to each
    model, and the arms contain different requests, so the difficulty differences between requests stay in the noise.
    """
    rng = np.random.default_rng(seed)
    paired = ab = 0
    for _ in range(reps):
        a, b = simulate_losses(n_requests, effect, rng)
        paired += paired_t_test(a, b)[2] < alpha
        half = n_requests // 2
        ab += welch_t_test(a[:half], b[half:])[2] < alpha        # arm A sees the first half, arm B the second half
    return paired / reps, ab / reps


class ShadowRunner:
    """Serve the champion; run the challenger on a sampled share of requests without affecting the response.

    * the champion's answer is returned before the challenger is called (the challenger runs in a worker thread);
    * every challenger exception is caught and logged, never raised to the caller;
    * `side_effect` (charge a card, send an email, write to a database) is called once per request, with the
      champion's answer only; the challenger is only ever given the request and must be a pure function;
    * a request is shadowed when a hash of its id falls below `sample_rate`, so the choice is deterministic and
      reproducible, and the same request is shadowed in a rerun.
    Both outputs are logged with the same request id and the model ids.
    """

    def __init__(self, champion: Callable[[Any], Any], challenger: Callable[[Any], Any], sample_rate: float = 1.0,
                 side_effect: Callable[[str, Any], None] | None = None, champion_id: str = "champion",
                 challenger_id: str = "challenger"):
        self.champion, self.challenger = champion, challenger
        self.sample_rate = sample_rate
        self.side_effect = side_effect or (lambda rid, out: None)
        self.ids = (champion_id, challenger_id)
        self.log: list[dict[str, Any]] = []
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending: list[Future] = []

    def sampled(self, request_id: str) -> bool:
        h = int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) / 2 ** 32
        return h < self.sample_rate

    def handle(self, request_id: str, request: Any) -> Any:
        out = self.champion(request)
        self.side_effect(request_id, out)
        if self.sampled(request_id):
            self._pending.append(self._pool.submit(self._shadow, request_id, request, out))
        return out

    def _shadow(self, request_id: str, request: Any, champion_out: Any) -> None:
        record = {"request_id": request_id, "champion": self.ids[0], "challenger": self.ids[1],
                  "champion_output": champion_out, "challenger_output": None, "challenger_error": None}
        try:
            record["challenger_output"] = self.challenger(request)
        except Exception as exc:          # the challenger must never break serving
            record["challenger_error"] = f"{type(exc).__name__}: {exc}"
        self.log.append(record)

    def drain(self) -> list[dict[str, Any]]:
        """Wait for the shadow calls started so far and return the log (in tests and at shutdown)."""
        for f in self._pending:
            f.result()
        self._pending.clear()
        return self.log
