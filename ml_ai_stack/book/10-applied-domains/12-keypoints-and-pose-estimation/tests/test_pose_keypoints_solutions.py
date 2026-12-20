import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from pose_keypoints_solutions import all_lifts, flip_index, oks_distance, pck_normalised, soft_argmax_torch
from pose_keypoints import gaussian_heatmap, oks, random_3d_arms


def test_oks_distance():
    d = oks_distance(400, 0.1, 0.5)
    pred = np.array([[d, 0.0]])
    assert oks(pred, np.zeros((1, 2)), 400, np.array([0.1])) == pytest.approx(0.5)
    assert oks_distance(1600, 0.1, 0.5) == pytest.approx(2 * d)


def test_pck_normalised():
    true = np.zeros((2, 2, 2))
    pred = true + [[[1.0, 0]], [[3.0, 0]]]
    assert pck_normalised(pred, true, np.array([4.0, 4.0]), 0.5) == 0.5


def test_soft_argmax_torch_is_differentiable_and_sharpens():
    hm = torch.tensor(gaussian_heatmap(16, 16, 5.4, 9.2, 1.0), dtype=torch.float32)[None, None].requires_grad_()
    xy = soft_argmax_torch(hm, beta=50.0)
    assert xy[0, 0].tolist() == pytest.approx([5.4, 9.2], abs=0.5)
    xy.sum().backward()
    assert hm.grad.abs().sum() > 0
    assert abs(soft_argmax_torch(hm.detach(), beta=1.0)[0, 0, 0] - 5.4) > 0.5


def test_all_lifts_project_to_same_2d():
    A = random_3d_arms(1, seed=4)[0]
    lifts = all_lifts(A[:, :2])
    assert len(lifts) == 4
    assert all(np.allclose(l[:, :2], A[:, :2]) for l in lifts)
    assert min(np.abs(l - A).max() for l in lifts) < 1e-9


def test_flip_index():
    names = ["nose", "left_eye", "right_eye", "left_wrist", "right_wrist"]
    assert flip_index(names) == [0, 2, 1, 4, 3]
