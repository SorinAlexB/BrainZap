"""Arena-style pairwise evaluation: simulated votes, online Elo and the Bradley-Terry maximum likelihood (chapter 12.19,
Step 9). The Bradley-Terry loss is the one of the reward-model chapter (12.14)."""
from __future__ import annotations

import sys
from pathlib import Path

_RLHF_SRC = Path(__file__).resolve().parents[2] / "14-rlhf" / "src"
if str(_RLHF_SRC) not in sys.path:
    sys.path.append(str(_RLHF_SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rlhf import bradley_terry_loss  # noqa: E402

ELO_SCALE = 400.0 / np.log(10)          # one unit of Bradley-Terry score equals this many Elo points


def expected_score(delta: float, scale: float = 400.0) -> float:
    """Elo's expected score of a player rated `delta` points above the opponent: 1 / (1 + 10^(-delta / 400))."""
    return 1.0 / (1.0 + 10.0 ** (-delta / scale))


def simulate_votes(skills: np.ndarray, n_votes: int, seed: int = 0) -> np.ndarray:
    """Blind pairwise votes. A random pair of models is shown and the voter prefers model i with probability
    sigmoid(skill_i - skill_j). Returns an array (n_votes, 2) of (winner, loser) model indices."""
    rng = np.random.default_rng(seed)
    k = len(skills)
    out = np.empty((n_votes, 2), dtype=int)
    for t in range(n_votes):
        i, j = rng.choice(k, size=2, replace=False)
        i_wins = rng.random() < 1.0 / (1.0 + np.exp(-(skills[i] - skills[j])))
        out[t] = (i, j) if i_wins else (j, i)
    return out


def online_elo(votes: np.ndarray, n_models: int, k_factor: float = 32.0, start: float = 1000.0) -> np.ndarray:
    """Process votes in order; after each, move both ratings by K times (actual score - expected score)."""
    r = np.full(n_models, start)
    for w, l in votes:
        e = expected_score(r[w] - r[l])
        r[w] += k_factor * (1.0 - e)
        r[l] -= k_factor * (1.0 - e)
    return r


def bradley_terry(votes: np.ndarray, n_models: int, steps: int = 60) -> np.ndarray:
    """Maximum-likelihood Bradley-Terry scores (natural log scale, mean zero) by L-BFGS on the 12.14 loss."""
    w, l = torch.tensor(votes[:, 0]), torch.tensor(votes[:, 1])
    r = torch.zeros(n_models, requires_grad=True)
    opt = torch.optim.LBFGS([r], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = bradley_terry_loss(r[w], r[l]) + 1e-4 * (r ** 2).sum()           # tiny ridge keeps the scores finite
        loss.backward()
        return loss

    opt.step(closure)
    out = r.detach().numpy()
    return out - out.mean()


def bootstrap_intervals(votes: np.ndarray, n_models: int, reps: int = 100, seed: int = 0, level: float = 0.95
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Percentile intervals of the Bradley-Terry scores from refitting on resampled votes."""
    rng = np.random.default_rng(seed)
    fits = np.stack([bradley_terry(votes[rng.integers(0, len(votes), len(votes))], n_models) for _ in range(reps)])
    a = (1 - level) / 2
    return np.quantile(fits, a, axis=0), np.quantile(fits, 1 - a, axis=0)


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall's rank correlation between two score vectors (no tie handling needed for continuous scores)."""
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)
