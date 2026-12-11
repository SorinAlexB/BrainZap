import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score

from boxes_and_masks import (TinyUNet, average_precision, box_iou, decode_boxes, dice,
                             encode_boxes, fake_detector, label_anchors, make_anchors,
                             make_shapes, mask_iou, match_detections, mean_average_precision,
                             nms, precision_recall, random_scene, train_segmenter)
from detection_solutions import (giou, iou_by_pixels, soft_dice_loss, soft_nms_linear,
                                 switches_vs_patience, xywh_to_xyxy)

torch.set_num_threads(1)


def random_int_boxes(rng, n, size=60):
    xy = rng.integers(0, size - 10, (n, 2))
    wh = rng.integers(1, 20, (n, 2))
    return np.concatenate([xy, np.minimum(xy + wh, size)], axis=1)


def test_iou_matches_pixel_counting():
    rng = np.random.default_rng(0)
    a, b = random_int_boxes(rng, 30), random_int_boxes(rng, 30)
    ours = box_iou(a, b)
    for i in range(30):
        for j in range(30):
            assert ours[i, j] == pytest.approx(iou_by_pixels(a[i], b[j]), abs=1e-12)
            assert iou_by_pixels(a[i], b[j]) == pytest.approx(ours[i, j])


def test_iou_properties():
    rng = np.random.default_rng(1)
    a = random_int_boxes(rng, 20).astype(float)
    iou = box_iou(a, a)
    assert np.allclose(np.diag(iou), 1.0)
    assert np.allclose(iou, iou.T)
    assert (iou >= 0).all() and (iou <= 1 + 1e-12).all()
    assert box_iou([0, 0, 4, 4], [2, 2, 6, 6])[0, 0] == pytest.approx(1 / 7)
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10])[0, 0] == pytest.approx(1 / 3)


def brute_nms(boxes, scores, thr):
    """Independent reference: scan boxes by score; keep one if it overlaps no kept box above thr."""
    kept = []
    for i in sorted(range(len(scores)), key=lambda k: -scores[k]):
        if all(box_iou(boxes[i], boxes[k])[0, 0] <= thr for k in kept):
            kept.append(i)
    return kept


def test_nms_matches_reference_and_invariants():
    rng = np.random.default_rng(2)
    for _ in range(30):
        b = random_int_boxes(rng, 25, size=40).astype(float)
        s = rng.random(25)
        for thr in (0.3, 0.5, 0.7):
            keep = nms(b, s, thr)
            assert keep.tolist() == brute_nms(b, s, thr)
            iou = box_iou(b[keep], b[keep])
            assert (iou[~np.eye(len(keep), dtype=bool)] <= thr).all()


def test_anchors_shapes_and_areas():
    a = make_anchors(3, 4, stride=8, sizes=(16.0, 32.0), ratios=(0.5, 1.0, 2.0))
    assert a.shape == (3 * 4 * 6, 4)
    w, h = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    assert np.allclose((w * h)[:6], [256, 256, 256, 1024, 1024, 1024])
    assert np.allclose((h / w)[:3], [0.5, 1.0, 2.0])
    centres = (a[:, :2] + a[:, 2:]) / 2
    assert np.allclose(centres[0], [4, 4]) and np.allclose(centres[-1], [28, 20])


def test_encode_decode_roundtrip():
    rng = np.random.default_rng(3)
    anchors = make_anchors(4, 4, 16, sizes=(24.0,))
    gt = anchors + rng.normal(0, 3, anchors.shape)
    gt[:, 2:] = np.maximum(gt[:, 2:], gt[:, :2] + 1)
    assert np.allclose(decode_boxes(encode_boxes(gt, anchors), anchors), gt)
    assert np.allclose(encode_boxes(anchors, anchors), 0)


def test_label_anchors_every_gt_gets_one():
    anchors = make_anchors(4, 4, 16, sizes=(16.0,))
    gt = np.array([[1.0, 1.0, 6.0, 30.0], [40.0, 40.0, 60.0, 50.0]])   # awkward shapes
    labels, matched = label_anchors(anchors, gt)
    iou = box_iou(anchors, gt)
    for g in range(2):
        assert labels[iou[:, g].argmax()] == 1 and matched[iou[:, g].argmax()] == g
    assert set(np.unique(labels)) <= {-1, 0, 1}
    forced = set(iou.argmax(0).tolist())
    low = [k for k in np.flatnonzero(iou.max(1) < 0.3) if k not in forced]
    assert (labels[low] == 0).all()
    assert (labels[iou.max(1) >= 0.7] == 1).all()


def test_match_detections_counts_duplicates_as_fp():
    gt = np.array([[0, 0, 10, 10]])
    det = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [50, 50, 60, 60]])
    s, tp = match_detections(det, [0.9, 0.8, 0.95], gt)
    assert s.tolist() == [0.95, 0.9, 0.8]
    assert tp.tolist() == [False, True, False]


def test_ap_perfect_and_known_values():
    assert average_precision(np.array([True, True, True]), 3) == pytest.approx(1.0)
    # TP, FP, TP with 2 gt: precision 1, 1/2, 2/3; recall .5, .5, 1
    tp = np.array([True, False, True])
    assert average_precision(tp, 2, "raw") == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert average_precision(tp, 2, "all-point") == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    # smoothing matters: tp = T, F, T, T with 3 gt
    # precision 1, 1/2, 2/3, 3/4; recall 1/3, 1/3, 2/3, 1
    tp = np.array([True, False, True, True])
    assert average_precision(tp, 3, "raw") == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)
    assert average_precision(tp, 3, "all-point") == pytest.approx((1 + 3 / 4 + 3 / 4) / 3)
    tp = np.array([True, False, False, True])
    assert average_precision(tp, 2, "101-point") == pytest.approx((51 * 1.0 + 50 * 0.5) / 101)


def test_raw_ap_matches_sklearn_after_rescaling():
    rng = np.random.default_rng(4)
    for _ in range(20):
        tp = rng.random(40) < 0.6
        n_gt = int(tp.sum()) + int(rng.integers(0, 10))
        sk = average_precision_score(tp.astype(int), np.arange(40, 0, -1))
        assert average_precision(tp, n_gt, "raw") == pytest.approx(sk * tp.sum() / n_gt)
        assert average_precision(tp, n_gt, "all-point") >= average_precision(tp, n_gt, "raw") - 1e-12


def test_map_perfect_detector_and_nms_helps():
    rng = np.random.default_rng(5)
    gts = [random_scene(rng, 3) for _ in range(10)]
    perfect = [{"boxes": g["boxes"], "scores": np.ones(3), "labels": g["labels"]} for g in gts]
    assert mean_average_precision(perfect, gts) == pytest.approx(1.0)
    raw = [fake_detector(g, rng, miss_prob=0.0, n_false=0) for g in gts]
    assert mean_average_precision(raw, gts) < 1.0


def test_precision_recall_monotone_recall():
    p, r = precision_recall(np.array([True, False, True, True, False]), 4)
    assert np.all(np.diff(r) >= 0) and r[-1] == 0.75
    assert p.tolist() == pytest.approx([1, 0.5, 2 / 3, 0.75, 0.6])


def test_mask_metrics():
    a = np.zeros((4, 4), bool); a[:2] = True
    b = np.zeros((4, 4), bool); b[1:3] = True
    assert mask_iou(a, b) == pytest.approx(4 / 12)
    assert dice(a, b) == pytest.approx(2 * 4 / 16)
    i = mask_iou(a, b)
    assert dice(a, b) == pytest.approx(2 * i / (1 + i))
    assert mask_iou(np.zeros(3), np.zeros(3)) == 1.0


def test_unet_shapes_and_learning():
    torch.manual_seed(0)
    net = TinyUNet()
    x, y = make_shapes(64, seed=0)
    assert net(x).shape == (64, 2, 32, 32)
    hist = train_segmenter(net, x, y, epochs=4)
    assert hist[-1] < hist[0]


def test_xywh_and_giou():
    assert xywh_to_xyxy([[1, 2, 3, 4]]).tolist() == [[1, 2, 4, 6]]
    rng = np.random.default_rng(6)
    a, b = random_int_boxes(rng, 15).astype(float), random_int_boxes(rng, 15).astype(float)
    g, i = giou(a, b), box_iou(a, b)
    assert (g <= i + 1e-12).all() and (g > -1).all()
    assert np.allclose(np.diag(giou(a, a)), 1)
    near = giou([0, 0, 1, 1], [2, 0, 3, 1])[0, 0]
    far = giou([0, 0, 1, 1], [20, 0, 21, 1])[0, 0]
    assert far < near < 0


def test_soft_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], float)
    keep, final = soft_nms_linear(boxes, [0.9, 0.8, 0.7], iou_threshold=0.3)
    assert keep.tolist() == [0, 2, 1]
    o = box_iou(boxes[0], boxes[1])[0, 0]
    assert final.tolist() == pytest.approx([0.9, 0.7, 0.8 * (1 - o)])


def test_soft_dice_loss_values_and_gradient():
    t = torch.tensor([1.0, 1.0, 0.0, 0.0])
    hard = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert soft_dice_loss(hard, t).item() == pytest.approx(1 - dice(hard.numpy() > 0, t.numpy() > 0), abs=1e-5)
    p = torch.tensor([0.7, 0.2, 0.4, 0.1], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda q: soft_dice_loss(q, t.double()), (p,))


def test_soft_nms_on_chapter_example():
    boxes = np.array([[10, 10, 50, 50], [12, 11, 52, 49], [8, 12, 48, 52],
                      [60, 60, 90, 90], [62, 58, 91, 88]], dtype=float)
    keep, final = soft_nms_linear(boxes, [0.9, 0.8, 0.7, 0.85, 0.6])
    assert keep.tolist() == [0, 3, 2, 4, 1]
    assert np.round(final, 4).tolist() == [0.9, 0.85, 0.1244, 0.1229, 0.0282]


def test_switches_vs_patience_bridges_a_five_frame_gap_only_with_enough_patience():
    res = switches_vs_patience(range(1, 9))
    assert all(res[m] >= 1 for m in range(1, 5)) and all(res[m] == 0 for m in range(5, 9))
