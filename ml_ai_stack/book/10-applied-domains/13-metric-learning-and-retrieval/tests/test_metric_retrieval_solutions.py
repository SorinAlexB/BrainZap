import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from metric_retrieval_solutions import (ahash, contrastive_loss, k_reciprocal, open_set_far, pair_far_for,
                                        recall_at_k_curve)
from metric_retrieval import identity_prototypes


def test_contrastive_loss():
    a = torch.tensor([[1.0, 0], [1.0, 0]])
    b = torch.tensor([[1.0, 0], [-1.0, 0]])
    assert contrastive_loss(a, b, torch.tensor([True, False])).item() == 0.0
    assert contrastive_loss(a, b, torch.tensor([False, True])).item() == pytest.approx((0.25 + 4) / 2)


def test_open_set_far():
    assert open_set_far(0.01, 25) == pytest.approx(0.2222, abs=1e-4)
    assert open_set_far(pair_far_for(0.01, 1000), 1000) == pytest.approx(0.01)


def test_recall_at_k_curve_is_monotone():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(40, 8))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    r = recall_at_k_curve(z, np.repeat(np.arange(10), 4))
    assert list(r.values()) == sorted(r.values())


def test_ahash():
    p = identity_prototypes(2, seed=1)
    assert ahash(p[0]).shape == (64,)
    assert (ahash(p[0]) == ahash(3 * p[0] + 2)).all()


def test_k_reciprocal():
    s = np.array([[1, .9, .1, .8], [.9, 1, .2, .1], [.1, .2, 1, .7], [.8, .1, .7, 1]])
    assert sorted(k_reciprocal(s, 0, 2).tolist()) == [1, 3]
    assert k_reciprocal(s, 1, 1).tolist() == [0]
