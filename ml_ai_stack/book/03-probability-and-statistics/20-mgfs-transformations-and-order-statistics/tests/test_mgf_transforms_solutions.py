import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from mgf_transforms_solutions import (binomial_mgf, chi_square_from_normals, expected_best_of_n_normal,
                                      gumbel_max_sample, max_uniform_mean)
from mgf_transforms import moments_from_mgf


def test_binomial_mgf_moments():
    m = moments_from_mgf(lambda t: binomial_mgf(t, 10, 0.3), 2)
    assert m[0] == pytest.approx(3.0, abs=1e-2) and m[1] - m[0] ** 2 == pytest.approx(2.1, abs=1e-2)


def test_best_of_n():
    assert max_uniform_mean(9) == 0.9
    assert expected_best_of_n_normal(2) == pytest.approx(1 / np.sqrt(np.pi), abs=0.01)


def test_gumbel_and_chi2():
    logits = np.log(np.array([0.2, 0.3, 0.5]))
    s = gumbel_max_sample(logits, 60000)
    assert np.bincount(s) / len(s) == pytest.approx([0.2, 0.3, 0.5], abs=0.01)
    c = chi_square_from_normals(4, 50000)
    assert c.mean() == pytest.approx(4, rel=0.02) and c.var() == pytest.approx(8, rel=0.05)
