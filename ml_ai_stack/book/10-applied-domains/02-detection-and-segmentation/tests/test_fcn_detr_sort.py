import itertools

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_digits

from boxes_and_masks import box_iou
from fully_conv import (DigitNet, macs_fcn, macs_per_window, macs_sliding, make_canvas, sliding_scores,
                        to_fully_convolutional, train_digitnet)
from set_prediction import (brute_force_cost, fit_free_queries, hungarian, matching_cost, pairwise_giou, set_loss)
from sort_tracking import (KalmanBox, Sort, associate, count_id_switches, make_scenario, run_tracker, to_box, to_z)


# ---------------------------------------------------------------- FCN

def test_fcn_equals_the_classifier_on_every_crop():
    torch.manual_seed(0)
    net = DigitNet().double().eval()
    fcn = to_fully_convolutional(net).double().eval()
    img = torch.randn(1, 20, 22, dtype=torch.float64)
    with torch.no_grad():
        m = fcn(img[None])[0]
        s = sliding_scores(net, img)
    assert m.shape == (10, 13, 15) and torch.allclose(m, s, atol=1e-10)
    # in float32 the equality holds to rounding error
    net32 = DigitNet().eval()
    with torch.no_grad():
        assert torch.allclose(to_fully_convolutional(net32)(img.float()[None])[0], sliding_scores(net32, img.float()), atol=1e-4)


def test_fcn_on_an_8x8_input_is_the_original_classifier():
    net = DigitNet().eval()
    x = torch.randn(3, 1, 8, 8)
    with torch.no_grad():
        assert torch.allclose(to_fully_convolutional(net)(x).flatten(1), net(x), atol=1e-5)


def test_fcn_shares_weights_not_copies_semantics():
    net = DigitNet()
    fcn = to_fully_convolutional(net)
    assert fcn[1].weight.shape == (10, 16, 4, 4)
    assert torch.equal(fcn[1].weight.view(10, -1), net.head[1].weight)


def count_macs(model, x):
    """Multiplies of all Conv2d and Linear layers in one forward pass, counted by hooks."""
    total, handles = [0], []

    def hook(mod, inp, out):
        if isinstance(mod, torch.nn.Conv2d):
            total[0] += (out.numel() // out.shape[0]) * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
        else:
            total[0] += mod.in_features * mod.out_features
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            handles.append(m.register_forward_hook(hook))
    model(x)
    for h in handles:
        h.remove()
    return total[0]


def test_mac_counts_match_a_direct_count_and_fcn_is_cheaper():
    net = DigitNet()
    assert count_macs(net, torch.zeros(1, 1, 8, 8)) == macs_per_window(net)
    fcn = to_fully_convolutional(net)
    assert count_macs(fcn, torch.zeros(1, 1, 24, 24)) == macs_fcn(net, 24, 24) < macs_sliding(net, 24, 24)
    assert macs_sliding(net, 24, 24) / macs_fcn(net, 24, 24) > 4


def test_trained_fcn_finds_pasted_digits():
    X, y = load_digits(return_X_y=True)
    X = X / 16
    net = train_digitnet(X[:1400], y[:1400], epochs=30)
    pos = [(1, 2), (12, 13)]
    canvas = make_canvas(X[1500:1502], pos, 24)
    with torch.no_grad():
        m = to_fully_convolutional(net)(canvas[None])[0]
    assert [int(m[:, r, c].argmax()) for r, c in pos] == [int(v) for v in y[1500:1502]]


# ---------------------------------------------------------------- set prediction

def rand_boxes(n, g):
    xy = torch.rand(n, 2, generator=g)
    return torch.cat([xy, xy + 0.05 + torch.rand(n, 2, generator=g) * 0.4], 1)


def test_giou_equals_iou_for_nested_boxes_and_is_negative_for_far_boxes():
    outer = torch.tensor([[0.0, 0, 10, 10]])
    inner = torch.tensor([[2.0, 2, 5, 6], [0, 0, 5, 10]])
    iou = box_iou(outer.numpy(), inner.numpy())[0]
    assert np.allclose(pairwise_giou(outer, inner)[0].numpy(), iou)
    far = torch.tensor([[100.0, 100, 110, 110]])
    assert pairwise_giou(outer, far).item() < 0 and pairwise_giou(outer, far).item() > -1
    assert abs(pairwise_giou(outer, outer).item() - 1) < 1e-6
    touching = torch.tensor([[10.0, 0, 20, 10]])
    assert abs(pairwise_giou(outer, touching).item()) < 1e-6          # adjacent: IoU 0, enclosing box = union


@pytest.mark.parametrize("n,t", [(2, 1), (4, 3), (5, 5), (6, 3), (6, 6)])
def test_hungarian_equals_brute_force(n, t):
    g = torch.Generator().manual_seed(n * 10 + t)
    for _ in range(10):
        cost = torch.randn(n, t, generator=g)
        q, tt = hungarian(cost)
        assert len(set(q.tolist())) == t and sorted(tt.tolist()) == list(range(t))
        assert abs(cost[q, tt].sum().item() - brute_force_cost(cost)) < 1e-5


def test_matching_cost_prefers_the_right_query():
    labels = torch.tensor([1, 0])
    tboxes = torch.tensor([[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.9, 0.9]])
    boxes = tboxes[[1, 0]] + 0.01                     # query 0 sits on target 1, query 1 on target 0
    logits = torch.tensor([[5.0, 0, -5], [0, 5.0, -5]])   # query 0 says class 0, query 1 says class 1
    q, t = hungarian(matching_cost(logits, boxes, labels, tboxes))
    assert dict(zip(q.tolist(), t.tolist())) == {0: 1, 1: 0}


def test_set_loss_is_permutation_invariant_and_unmatched_queries_target_no_object():
    g = torch.Generator().manual_seed(0)
    logits, boxes = torch.randn(5, 4, generator=g), rand_boxes(5, g)
    labels, tboxes = torch.tensor([0, 2]), rand_boxes(2, g)
    base = set_loss(logits, boxes, labels, tboxes)
    perm = torch.randperm(5, generator=g)
    assert torch.allclose(base, set_loss(logits[perm], boxes[perm], labels, tboxes), atol=1e-6)
    # a perfect prediction for every target and "no object" elsewhere has a small loss
    good_logits = torch.full((5, 4), -10.0)
    good_logits[:, 3] = 10.0
    good_logits[0, 3], good_logits[0, 0] = -10.0, 10.0
    good_logits[1, 3], good_logits[1, 2] = -10.0, 10.0
    good_boxes = rand_boxes(5, g)
    good_boxes[0], good_boxes[1] = tboxes[0], tboxes[1]
    assert set_loss(good_logits, good_boxes, labels, tboxes) < 1e-3 < base


def test_duplicate_queries_are_penalised_so_nms_is_not_needed():
    labels, tboxes = torch.tensor([1]), torch.tensor([[0.2, 0.2, 0.6, 0.6]])
    one = torch.tensor([[-9.0, 9.0, -9.0, -9.0], [-9.0, -9.0, -9.0, 9.0]])
    dup = torch.tensor([[-9.0, 9.0, -9.0, -9.0], [-9.0, 9.0, -9.0, -9.0]])
    boxes = tboxes.repeat(2, 1)
    assert set_loss(dup, boxes, labels, tboxes) > set_loss(one, boxes, labels, tboxes) + 1.0


def test_free_queries_train_to_one_box_per_target():
    labels, tboxes = torch.tensor([0, 2]), torch.tensor([[0.1, 0.1, 0.4, 0.5], [0.5, 0.5, 0.9, 0.8]])
    logits, boxes = fit_free_queries(labels, tboxes, 4, 3, steps=300)
    pred = logits.argmax(-1).tolist()
    assert sorted(pred) == [0, 2, 3, 3]
    for c, tb in ((0, tboxes[0]), (2, tboxes[1])):
        assert (boxes[pred.index(c)] - tb).abs().max() < 0.05


# ---------------------------------------------------------------- SORT

def test_kalman_predict_and_update_match_a_hand_computation():
    kf = KalmanBox(np.array([0.0, 0.0, 4.0, 2.0]), q=0.0, r=1.0)         # centre (2, 1), size (4, 2), velocity 0
    assert np.allclose(kf.x, [2, 1, 4, 2, 0, 0])
    kf.x[4:] = [1.0, 0.5]
    kf.P = np.diag([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    pred = kf.predict()
    assert np.allclose(kf.x, [3, 1.5, 4, 2, 1, 0.5]) and np.allclose(pred, to_box(kf.x))
    # P after predict (q = 0): cx variance 1 + 2 = 3, covariance with vx = 2
    assert np.isclose(kf.P[0, 0], 3.0) and np.isclose(kf.P[0, 4], 2.0) and np.isclose(kf.P[4, 4], 2.0)
    # update with z = (4, 2, 4, 2): innovation (1, 0.5, 0, 0); S = P_xx + 1 = 4 for cx; K for cx = 3/4, for vx = 2/4
    kf.update(np.array([2.0, 1.0, 6.0, 3.0]))
    assert np.allclose(kf.x[:2], [3 + 0.75 * 1, 1.5 + 0.75 * 0.5]) and np.allclose(kf.x[4:], [1 + 0.5 * 1, 0.5 + 0.5 * 0.5])
    assert np.isclose(kf.P[0, 0], 3 * (1 - 0.75))                         # (1 - K) P = 0.75


def test_to_z_roundtrip():
    b = np.array([1.0, 2, 7, 5])
    assert np.allclose(to_box(np.append(to_z(b), [0, 0])), b)


def test_association_picks_the_best_overlaps_and_rejects_weak_ones():
    pred = np.array([[0.0, 0, 10, 10], [50, 50, 60, 60]])
    det = np.array([[51.0, 50, 61, 60], [1, 0, 11, 10], [100, 100, 110, 110]])
    matches, up, ud = associate(pred, det, 0.3)
    assert sorted(matches) == [(0, 1), (1, 0)] and up == [] and ud == [2]
    assert associate(pred, np.zeros((0, 4)))[1] == [0, 1]


def test_clean_scenario_has_no_id_switches():
    gt, dets = make_scenario(40, 0)
    sw, n_ids = count_id_switches(gt, run_tracker(dets))
    assert sw == 0 and n_ids == 3


def test_track_survives_a_two_frame_dropout_but_not_a_long_one():
    gt, dets = make_scenario(40, 0, occlusion=(15, 16))
    out = run_tracker(dets)
    assert count_id_switches(gt, out) == (0, 3)
    gt, dets = make_scenario(40, 0, occlusion=(15, 19))
    sw, n_ids = count_id_switches(gt, run_tracker(dets))
    assert sw >= 1 and n_ids > 3
    gt, dets = make_scenario(40, 0, occlusion=(15, 19))
    assert count_id_switches(gt, run_tracker(dets, Sort(max_misses=6)))[0] == 0     # more patience bridges it


def test_track_birth_needs_min_hits_and_death_after_max_misses():
    s = Sort(min_hits=3, max_misses=2)
    box = np.array([[0.0, 0, 10, 10]])
    for f in range(1, 7):
        out = s.step(box)
        assert len(out) == (1 if f >= 1 else 0)
    assert len(s.tracks) == 1
    for _ in range(2):
        s.step(np.zeros((0, 4)))
    assert len(s.tracks) == 1
    s.step(np.zeros((0, 4)))
    assert len(s.tracks) == 0
    # a detection that appears late and only once is not reported once the warm-up frames are over
    out = s.step(box)
    assert out == [] and len(s.tracks) == 1
