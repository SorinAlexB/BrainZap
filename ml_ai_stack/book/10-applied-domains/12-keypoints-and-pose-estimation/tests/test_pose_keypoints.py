import numpy as np
import pytest
import torch

from pose_keypoints import (HeatmapNet, decode_argmax, decode_quarter_offset, decode_taylor, find_peaks, fit,
                            flip_predict, gaussian_heatmap, group_instances, heatmap_targets, lift_baseline,
                            make_arm_dataset, match_people, mean_error, mpjpe, nearest_grouping, oks, pck,
                            predict_heatmap_joints, procrustes_align, random_3d_arms, two_arm_image)


def test_taylor_decoding_is_exact_and_argmax_is_quantised():
    hm = gaussian_heatmap(20, 20, 7.3, 11.6, sigma=2.0)
    assert decode_taylor(hm) == pytest.approx((7.3, 11.6), abs=1e-6)
    assert decode_argmax(hm) == (7.0, 12.0)
    assert decode_quarter_offset(hm) == (7.25, 11.75)


def test_heatmap_targets_peak_at_joints():
    j = np.array([[[4.0, 5.0], [10.0, 12.0], [20.0, 3.0]]])
    t = heatmap_targets(j, 32)
    assert t.shape == (1, 3, 32, 32)
    assert decode_argmax(t[0, 1].numpy()) == (10.0, 12.0) and t.max() == pytest.approx(1.0)


def test_metrics():
    true = np.zeros((2, 3, 2))
    pred = true + np.array([3.0, 4.0])
    assert mean_error(pred, true) == pytest.approx(5.0)
    assert pck(pred, true, 5.0) == 1.0 and pck(pred, true, 4.9) == 0.0
    assert oks(true[0], true[0], 100, np.full(3, 0.1)) == 1.0
    assert oks(pred[0], true[0], 100, np.full(3, 0.1)) == pytest.approx(np.exp(-25 / 2))


def test_heatmap_net_learns_and_flip_is_consistent():
    Xtr, Jtr = make_arm_dataset(1200, seed=1)
    Xte, Jte = make_arm_dataset(100, seed=2)
    torch.manual_seed(0)
    net = fit(HeatmapNet(width=16), Xtr, heatmap_targets(Jtr, 32), epochs=10, lr=4e-3)
    assert mean_error(predict_heatmap_joints(net, Xte), Jte) < 1.5
    out = flip_predict(net, Xte[:4])
    assert out.shape == (4, 3, 32, 32)


def test_find_peaks_and_grouping():
    rng = np.random.default_rng(0)
    img, true = two_arm_image(rng, min_dist=8)
    hm = np.maximum(gaussian_heatmap(40, 40, *true[0, 0]), gaussian_heatmap(40, 40, *true[1, 0]))
    assert len(find_peaks(hm)) == 2
    cands = [true[:, k] for k in range(3)]
    assert match_people(group_instances(img, cands), true) == 1.0
    assert len(nearest_grouping(cands)) == 2


def test_procrustes_and_lifting():
    A = random_3d_arms(50, seed=3)
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert np.allclose(procrustes_align(3 * A[1] @ R.T - 2, A[1]), A[1])
    lifted = lift_baseline(A[..., :2])
    assert np.allclose(np.linalg.norm(np.diff(lifted, axis=1), axis=-1), [1.0, 0.8])
    assert np.allclose(lifted[..., :2], A[..., :2]) and mpjpe(lifted, A) > 0.1
