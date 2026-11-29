"""Reference solutions for the chapter 17.2 exercises.

Exercise 1 (written part). 87.5% on 400 examples has a 95% Wilson interval of about
[83.9, 90.4], which contains 85.5%, so the gap alone is plausible noise (an unpaired
view; the paired tests of the chapter need per-example outputs).

Exercise 2 (written). First pass of Keshav (2007), five Cs: category (what type
of paper), context (what it builds on), correctness (do the assumptions look
valid), contributions (what is new), clarity (is it well written). A good
answer names the paper's claimed contribution in one sentence and says which
table or figure would have to show it.

Exercise 4 (written part). With p = 0.9 and 2000 simulated experiments the
Wilson interval covers the true p in about 0.954 of experiments at n = 20 and
0.961 at n = 2000 (seed 0), close to 95% in both cases; the binomial is discrete,
so coverage wobbles around the nominal level rather than matching it exactly.

Exercise 5 (written part). With seed sd 0.5 the simulated advantage is about 0.43
for k = 3 and 0.52 for k = 4, so k = 4 is the smallest. Checks that catch it: ask
how many runs were done, whether the baseline got the same budget, and look for
means with standard deviations.

Exercise 6 (written). Pass 1 gives the claim and the structure in 5 to 10
minutes. Pass 2 reads the figures and tables with the text. Pass 3 asks, for
each step, "would I have done it this way, and what happens if the assumption
fails". The output of each pass is a few lines of notes, not a summary of
everything.
"""
from __future__ import annotations

import numpy as np

from paperstats import best_of_k_inflation, mcnemar_exact, wilson_interval  # noqa: F401


def reported_ci(accuracy_percent: float, n: int) -> tuple[float, float]:
    """95% Wilson interval, in percent, for a reported accuracy on n test examples."""
    k = round(accuracy_percent / 100 * n)
    lo, hi = wilson_interval(k, n)
    return 100 * lo, 100 * hi


def mcnemar_from_arrays(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Exact McNemar p-value computed from per-example correctness arrays."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    return mcnemar_exact(int((a & ~b).sum()), int((~a & b).sum()))


def best_of_k_simulation(k: int, sd: float = 0.5, repeats: int = 20000, seed: int = 1) -> float:
    """From-scratch simulation: average of max of k N(0, sd^2) draws (the gain over a typical seed)."""
    rng = np.random.default_rng(seed)
    return float(np.mean([rng.normal(0.0, sd, size=k).max() for _ in range(repeats)]))


def best_of_k_closed_form(k: int, sd: float = 0.5) -> float:
    """Expected maximum of k normals, E[max] = sd * integral of k x phi(x) Phi(x)^(k-1) dx."""
    from scipy.integrate import quad
    from scipy.stats import norm
    val, _ = quad(lambda x: k * x * norm.pdf(x) * norm.cdf(x) ** (k - 1), -10, 10)
    return sd * val


def wilson_coverage(p: float, n: int, trials: int = 2000, seed: int = 0) -> float:
    """Fraction of simulated experiments whose Wilson interval contains the true p."""
    rng = np.random.default_rng(seed)
    ks = rng.binomial(n, p, size=trials)
    hits = 0
    for k in ks:
        lo, hi = wilson_interval(int(k), n)
        hits += lo <= p <= hi
    return hits / trials
