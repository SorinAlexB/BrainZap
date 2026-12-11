import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from merging_solutions import (dare_monte_carlo, dare_variance, exercise1_by_hand, exercise2_midpoints,
                               linear_midpoint_length, merged_weight, merged_weight_concatenated, ties_by_hand)
from model_merging import ties_merge


def test_exercise1():
    r = exercise1_by_hand()
    assert r["tau_A"] == [1.0, 0.0, -2.0] and r["tau_B"] == [0.0, 2.0, 0.0]
    assert r["average"] == [1.5, 3.0, 2.0] and r["arithmetic"] == r["average"]


def test_exercise2():
    lin, sph = exercise2_midpoints()
    assert lin == pytest.approx(3 * math.cos(math.pi / 4)) and sph == 3.0
    a, b = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 3.0])
    assert linear_midpoint_length(3.0, math.pi / 2) == pytest.approx(((a + b) / 2).norm().item())


def test_ties_by_hand_matches_library():
    vs = [torch.tensor([4.0, 1.0, 0.0, -2.0]), torch.tensor([-1.0, 2.0, 0.0, -4.0]), torch.tensor([-1.0, 3.0, 5.0, 2.0])]
    assert ties_by_hand() == [4.0, 2.5, 5.0, -3.0]
    assert ties_merge(vs, keep=0.5).tolist() == ties_by_hand()


def test_merged_weight_is_order_free_and_matches_concatenation():
    g = torch.Generator().manual_seed(0)
    W = torch.randn(6, 5, generator=g)
    ad = [(torch.randn(6, 2, generator=g), torch.randn(2, 5, generator=g), 4.0),
          (torch.randn(6, 3, generator=g), torch.randn(3, 5, generator=g), 6.0)]
    out = merged_weight(W, ad)
    assert torch.allclose(out, merged_weight(W, ad[::-1]), atol=1e-6)
    assert torch.allclose(out, merged_weight_concatenated(W, ad), atol=1e-5)
    assert not torch.allclose(out, W)


@pytest.mark.parametrize("p", [0.5, 0.9])
def test_dare_variance_matches_monte_carlo(p):
    mean, var = dare_monte_carlo(2.0, p)
    assert mean == pytest.approx(2.0, abs=0.06)
    assert var == pytest.approx(dare_variance(2.0, p), rel=0.05)
