import numpy as np
import pytest
import torch

from video_flow import (C3D, FrameAverage, R2Plus1D, endpoint_error, frame_difference, horn_schunck,
                        image_derivatives, iterative_lk, lucas_kanade, moving_digit_clips, moving_square_scene,
                        n_params, precision_recall, pyramid_lk, rotation_flow, running_background, smooth_texture,
                        warp_by_flow)

I0 = smooth_texture(48, seed=3)


def test_warp_by_integer_flow_is_a_shift():
    I1 = warp_by_flow(I0, np.full_like(I0, 2.0), np.zeros_like(I0))
    assert np.allclose(I1[:, 2:], I0[:, :-2], atol=1e-6)


def test_derivatives_of_a_ramp():
    ramp = np.tile(np.arange(10.0), (8, 1))
    Ix, Iy, It = image_derivatives(ramp, ramp + 1)
    assert np.allclose(Ix, 1) and np.allclose(Iy, 0) and np.allclose(It, 1)


def test_lucas_kanade_iterative_and_pyramid_recover_translation():
    U, V = np.full_like(I0, 0.6), np.full_like(I0, -0.3)
    I1 = warp_by_flow(I0, U, V)
    assert endpoint_error(*iterative_lk(I0, I1, iters=10, sigma=4.0), U, V) < 0.05
    U2, V2 = np.full_like(I0, 3.0), np.full_like(I0, 2.0)
    I2 = warp_by_flow(I0, U2, V2)
    assert endpoint_error(*pyramid_lk(I0, I2), U2, V2) < 0.2


def test_aperture_problem_on_an_edge():
    edge = np.tile(np.clip(np.linspace(-3, 3, 48), 0, 1), (48, 1))
    moved = warp_by_flow(edge, np.full_like(edge, 0.5), np.full_like(edge, 0.5))
    _, _, lam = lucas_kanade(edge, moved)
    assert np.abs(lam).max() < 1e-10
    uh, vh = horn_schunck(edge, moved, alpha=0.1)
    assert abs(np.median(uh[:, 18:30]) - 0.5) < 0.05 and abs(np.median(vh[:, 18:30])) < 1e-6


def test_rotation_flow_is_zero_at_centre_and_tangential():
    U, V = rotation_flow(9, 10)
    assert abs(U[4, 4]) < 1e-12 and abs(V[4, 4]) < 1e-12
    assert V[4, 8] > 0 and abs(U[4, 8]) < abs(V[4, 8])


def test_motion_detection_helpers():
    vid, masks = moving_square_scene(frames=10)
    p, r = precision_recall(np.abs(vid[6] - np.median(vid, 0)) > 0.15, masks[6])
    assert p > 0.95 and r > 0.95
    assert frame_difference(vid[0], vid[0], 0.1).sum() == 0
    assert running_background(vid, 1.0)[-1] == pytest.approx(vid[-1])


def test_clips_and_models():
    x, d, g = moving_digit_clips(20, seed=0)
    assert x.shape == (20, 1, 6, 16, 16) and set(d.tolist()) <= {0, 1, 2, 3}
    assert torch.all(x.sum((1, 3, 4)) > 0)                 # the digit is inside every frame
    for m in (FrameAverage(), C3D(), R2Plus1D()):
        assert m(x).shape == (20, 4)
    fa = FrameAverage()
    perm = torch.randperm(6, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(fa(x), fa(x[:, :, perm]), atol=1e-6)    # blind to frame order
    assert n_params(R2Plus1D()) < n_params(C3D())
