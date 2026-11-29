"""Solutions to the exercises of chapter 12.17."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from distill_toy import kl_soft, soft_probs


def soft_grad(z: torch.Tensor, v: torch.Tensor, T: float) -> torch.Tensor:
    """Exercise 1. Gradient of KL(softmax(v/T) || softmax(z/T)) with respect to z, one example: (q - p) / T.

    For v = (2, 1, 0), z = 0, T = 2: p = softmax((1, .5, 0)) = (.506, .307, .186), q = (1/3, 1/3, 1/3),
    gradient = (q - p) / 2 = (-.087, .013, .074). The student should raise logit 0 and lower logit 2.
    """
    return (soft_probs(z, T) - soft_probs(v, T)) / T


def soft_ce_floor(v: torch.Tensor, T: float) -> float:
    """Exercise 2. The entropy of the teacher's soft distribution: the minimum of H(p, q) over q.

    For v = (4, 1, 0, 0) the floor is about 0.36 nats at T = 1 and about 1.29 nats at T = 4. The floor is
    above zero because the teacher itself is uncertain; a student at the floor is a perfect imitation.
    """
    p = soft_probs(v, T)
    return float(-(p * p.log()).sum())


def smoothed_loss(logits: torch.Tensor, labels: torch.Tensor, eps: float) -> torch.Tensor:
    """Exercise 3. Soft cross-entropy with target (1 - eps) * onehot + eps / K.

    The 'teacher' is a mixture of the label and the uniform distribution, which carries no information
    about which wrong classes are similar: it regularises (it caps the confidence) but has no dark knowledge.
    """
    K = logits.shape[-1]
    target = (1 - eps) * F.one_hot(labels, K).float() + eps / K
    return -(target * F.log_softmax(logits, -1)).sum(-1).mean()


def temperature_for_top_prob(v: torch.Tensor, target: float, lo: float = 1e-3, hi: float = 1e3) -> float:
    """Exercise 4. Bisection on T: the top probability decreases from 1 (T -> 0) to 1/K (T -> infinity)."""
    for _ in range(100):
        mid = (lo * hi) ** 0.5
        if soft_probs(v, mid).max().item() > target:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


def gradient_variance(n_samples: int, n_trials: int, seed: int = 0) -> tuple[float, float]:
    """Exercise 5. Mean squared error of the hard-label and the soft-target estimators of the gradient of the
    sequence KL (two tokens, vocabulary 3) with respect to the student's logits."""
    torch.manual_seed(seed)
    V = 3
    tf, ts = torch.randn(V), torch.randn(V, V)                      # teacher logits: first token, second given first
    zf0, zs0 = torch.randn(V), torch.randn(V, V)                    # student logits
    pf, ps = torch.softmax(tf, 0), torch.softmax(ts, 1)

    def exact_grad():
        zf, zs = zf0.clone().requires_grad_(True), zs0.clone().requires_grad_(True)
        q1, q2 = torch.log_softmax(zf, 0), torch.log_softmax(zs, 1)
        kl = (pf * (pf.log() - q1)).sum() + (pf[:, None] * ps * (ps.log() - q2)).sum()
        return torch.autograd.grad(kl, (zf, zs))

    g_exact = torch.cat([g.flatten() for g in exact_grad()])
    gen = torch.Generator().manual_seed(seed + 1)
    err_hard = err_soft = 0.0
    for _ in range(n_trials):
        a = torch.multinomial(pf, n_samples, replacement=True, generator=gen)
        b = torch.multinomial(ps[a], 1, generator=gen).squeeze(1)
        out = []
        for kind in ("hard", "soft"):
            zf, zs = zf0.clone().requires_grad_(True), zs0.clone().requires_grad_(True)
            q1, q2 = torch.log_softmax(zf, 0), torch.log_softmax(zs, 1)
            if kind == "hard":
                loss = -(q1[a] + q2[a, b]).mean()
            else:
                first = (pf * (pf.log() - q1)).sum()
                second = (ps[a] * (ps[a].log() - q2[a])).sum(1).mean()
                loss = first + second
            g = torch.cat([x.flatten() for x in torch.autograd.grad(loss, (zf, zs))])
            out.append(((g - g_exact) ** 2).sum().item())
        err_hard += out[0] / n_trials
        err_soft += out[1] / n_trials
    return err_hard, err_soft


def digits_example_temperature(target: float = 0.5) -> float:
    """Exercise 4, digits part. Rebuilds the README's teacher and returns the temperature at which the example image of
    Step 1 (the first correctly classified transfer-set image) gets top probability `target`. About 5.23 for 0.5 (top probability 0.63 at T = 4 and 0.34 at T = 8)."""
    from sklearn.datasets import load_digits

    from distill_toy import fit_classifier, make_mlp

    X, y = load_digits(return_X_y=True)
    X, y = torch.tensor(X / 16.0, dtype=torch.float32), torch.tensor(y)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    t_idx, s_idx = perm[:900], perm[900:1350]
    xt, yt, xs, ys = X[t_idx], y[t_idx], X[s_idx], y[s_idx]
    teacher = make_mlp(64, (128, 128), 10, seed=0)
    fit_classifier(teacher, xt, lambda logits, ix: F.cross_entropy(logits, yt[ix]), epochs=40, seed=0)
    with torch.no_grad():
        v = teacher(xs)
    i = int((v.argmax(1) == ys).nonzero()[0])
    return temperature_for_top_prob(v[i], target)
