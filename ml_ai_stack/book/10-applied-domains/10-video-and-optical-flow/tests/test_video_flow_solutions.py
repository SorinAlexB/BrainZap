import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from video_flow_solutions import forward_backward_error, frame_difference_clips, lk_window, normal_flow, storage_tb
from video_flow import FrameAverage, fit_video, moving_digit_clips, smooth_texture, video_accuracy, warp_by_flow


def test_normal_flow():
    assert normal_flow(2, 0, -1) == (0.5, 0.0)
    u, v = normal_flow(1, 1, -2)
    assert u == pytest.approx(1) and v == pytest.approx(1)


def test_storage():
    assert storage_tb(200, 30, 720, 1280, 15, 100) == pytest.approx(214.99, rel=1e-3)


def test_lk_window():
    rng = np.random.default_rng(0)
    Ix, Iy = rng.normal(size=50), rng.normal(size=50)
    It = -(Ix * 0.7 + Iy * -0.2)
    u, v = lk_window(Ix, Iy, It)
    assert u == pytest.approx(0.7) and v == pytest.approx(-0.2)
    assert lk_window(Ix, np.zeros(50), It) is None


def test_difference_input_lets_frame_average_see_direction():
    torch.set_num_threads(1)
    xtr, dtr, _ = moving_digit_clips(800, seed=0)
    xte, dte, _ = moving_digit_clips(200, seed=1)
    m = fit_video(FrameAverage(), frame_difference_clips(xtr), dtr, epochs=12)
    assert frame_difference_clips(xtr).shape[2] == 5
    assert video_accuracy(m, frame_difference_clips(xte), dte) > 0.9


def test_forward_backward():
    I0 = smooth_texture(48, seed=2)
    I1 = warp_by_flow(I0, np.full_like(I0, 1.5), np.full_like(I0, 1.0))
    assert np.mean(forward_backward_error(I0, I1)[8:-8, 8:-8]) < 0.2
    I2 = I1.copy()
    I2[16:32, 16:32] = 1.0 - I2[16:32, 16:32]        # a patch that was not there before
    err = forward_backward_error(I0, I2)
    assert err[20:28, 20:28].mean() > 3 * err[8:12, 36:40].mean()
