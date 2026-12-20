import pytest
import torch

from dl_generalisation import (acc, apply_masks, corrupt_labels, digits, double_descent_curve, gd_least_squares,
                               lottery_ticket, magnitude_masks, min_norm_fit, net, random_relu_features, train)

XTR, YTR, XTE, YTE = digits()


def test_digits_split():
    assert XTR.shape == (1000, 64) and len(XTE) == 797 and float(XTR.max()) <= 1.0


def test_corrupt_labels_changes_exactly_flipped():
    y = torch.arange(1000) % 10
    noisy, flip = corrupt_labels(y, 0.3)
    assert torch.all((noisy != y) == flip)
    assert 0.25 < flip.float().mean() < 0.35


def test_memorises_random_labels_and_generalises_on_real():
    shuffled = YTR[torch.randperm(1000, generator=torch.Generator().manual_seed(1))][:300]
    m = net(256)
    train(m, XTR[:300], shuffled, epochs=60, lr=3e-3)
    assert acc(m, XTR[:300], shuffled) > 0.95 and acc(m, XTE, YTE) < 0.2
    m = net(256)
    train(m, XTR[:300], YTR[:300], epochs=20)
    assert acc(m, XTE, YTE) > 0.85


def test_gd_from_zero_is_min_norm():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(10, 40, generator=g, dtype=torch.float64)
    b = torch.randn(10, generator=g, dtype=torch.float64)
    assert torch.allclose(gd_least_squares(A, b, lr=0.05, steps=4000), torch.linalg.pinv(A) @ b, atol=1e-8)


def test_double_descent_peaks_near_threshold():
    noisy, _ = corrupt_labels(YTR[:200], 0.2)
    curve = {p: e for p, e, _, _ in double_descent_curve(XTR[:200], noisy, XTE, YTE, [30, 210, 5000])}
    assert curve[210] > curve[30] and curve[210] > curve[5000]


def test_masks_hit_sparsity_and_stay_applied():
    m = net(64)
    masks = magnitude_masks(m, 0.9)
    kept = sum(float(v.sum()) for v in masks.values()) / sum(v.numel() for v in masks.values())
    assert kept == pytest.approx(0.1, abs=0.01)
    train(m, XTR[:200], YTR[:200], epochs=2, masks=masks)
    for n, p in m.named_parameters():
        if n in masks:
            assert torch.all(p[masks[n] == 0] == 0)
