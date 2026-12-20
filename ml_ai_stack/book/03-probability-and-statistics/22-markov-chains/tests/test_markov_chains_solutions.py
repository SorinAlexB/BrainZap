import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from markov_chains_solutions import bigram_chain, improve_funnel, mean_return_time, thinned_poisson
from markov_chains import simulate_chain

F = np.array([[.3, .5, 0, 0, 0, .2], [.3, .2, .3, 0, 0, .2], [0, .3, .1, .4, 0, .2],
              [0, 0, .2, 0, .6, .2], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]])


def test_bigram_chain():
    chars, P = bigram_chain("abababac")
    assert np.allclose(P.sum(1), 1) and P[chars.index("b"), chars.index("a")] == 1


def test_kac():
    P = np.array([[0.9, 0.1], [0.5, 0.5]])
    x = simulate_chain(P, 1, 200000, seed=3)
    returns = np.diff(np.flatnonzero(x == 1))
    assert returns.mean() == pytest.approx(mean_return_time(P, 1), rel=0.05)


def test_improve_funnel():
    assert improve_funnel(F, 2, 3, 5, 0.1) > improve_funnel(F, 2, 3, 5, 0.0)


def test_thinning():
    t = thinned_poisson(lambda s: 1 + np.sin(s) ** 2, 2.0, 4000, seed=1)
    assert len(t) / 4000 == pytest.approx(1.5, rel=0.03)
