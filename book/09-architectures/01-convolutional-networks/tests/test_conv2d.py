import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conv2d_scratch import (conv2d_im2col, conv2d_loops, conv_output_size, conv_params, im2col,
                            max_pool2d, receptive_field)
from conv2d_solutions import conv2d_weight_grad, same_padding, separable_vs_full_params, sobel_edges
from digits_cnn import DigitsCNN, accuracy, count_params, load_digit_tensors, train_classifier

CASES = [  # (H, W, k, stride, padding, dilation)
    (5, 5, 3, 1, 0, 1), (7, 9, 3, 2, 1, 1), (8, 8, 5, 1, 2, 1),
    (9, 7, 3, 2, 1, 2), (6, 6, 1, 1, 0, 1), (10, 11, 4, 3, 2, 1),
]


@pytest.mark.parametrize("h,w,k,s,p,d", CASES)
def test_conv_matches_torch(h, w, k, s, p, d):
    rng = np.random.default_rng(h * 100 + w)
    x = rng.normal(size=(2, 3, h, w))
    wt = rng.normal(size=(4, 3, k, k))
    b = rng.normal(size=4)
    ref = F.conv2d(torch.tensor(x), torch.tensor(wt), torch.tensor(b), stride=s, padding=p, dilation=d).numpy()
    np.testing.assert_allclose(conv2d_loops(x, wt, b, s, p, d), ref, atol=1e-10)
    np.testing.assert_allclose(conv2d_im2col(x, wt, b, s, p, d), ref, atol=1e-10)


@pytest.mark.parametrize("h,w,k,s,p,d", CASES)
def test_output_size_formula(h, w, k, s, p, d):
    out = F.conv2d(torch.zeros(1, 1, h, w), torch.zeros(1, 1, k, k), stride=s, padding=p, dilation=d)
    assert out.shape[2:] == (conv_output_size(h, k, s, p, d), conv_output_size(w, k, s, p, d))


def test_output_size_rejects_too_big_kernel():
    with pytest.raises(ValueError):
        conv_output_size(3, 5)


def test_im2col_matches_unfold():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 6, 7))
    ref = F.unfold(torch.tensor(x), kernel_size=3, stride=2, padding=1, dilation=1).numpy()
    np.testing.assert_allclose(im2col(x, 3, 3, stride=2, padding=1), ref)


def test_max_pool_matches_torch():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 3, 8, 9))
    for k, s in [(2, None), (3, 2), (3, 1)]:
        ref = F.max_pool2d(torch.tensor(x), k, s).numpy()
        np.testing.assert_allclose(max_pool2d(x, k, s), ref)


def empirical_receptive_field(layers):
    """Measure the receptive field with autograd: which inputs change the centre output?"""
    x = torch.zeros(1, 1, 101, 101, requires_grad=True)
    h = x
    for k, s in layers:
        h = F.conv2d(h, torch.ones(1, 1, k, k), stride=s)
    i, j = h.shape[2] // 2, h.shape[3] // 2
    h[0, 0, i, j].backward()
    rows = torch.nonzero(x.grad[0, 0].abs().sum(1)).flatten()
    return int(rows.max() - rows.min() + 1)


@pytest.mark.parametrize("layers", [[(3, 1)], [(3, 1), (3, 1)], [(3, 1)] * 3, [(5, 2), (3, 2), (3, 1)],
                                    [(3, 2), (3, 2), (3, 2)], [(7, 2), (3, 2), (3, 1), (3, 1)]])
def test_receptive_field_formula_matches_autograd(layers):
    assert receptive_field(layers)[0] == empirical_receptive_field(layers)


def test_conv_params_matches_torch():
    layer = torch.nn.Conv2d(16, 32, 3)
    assert conv_params(16, 32, 3) == sum(p.numel() for p in layer.parameters()) == 4640


def test_digits_cnn_shapes_and_params():
    model = DigitsCNN()
    assert model(torch.zeros(5, 1, 8, 8)).shape == (5, 10)
    assert count_params(model) == conv_params(1, 16, 3) + conv_params(16, 32, 3) + 512 * 10 + 10


def test_digits_cnn_learns_quickly():
    X_tr, y_tr, X_te, y_te = load_digit_tensors()
    torch.manual_seed(0)
    model = DigitsCNN()
    losses = train_classifier(model, X_tr, y_tr, epochs=4)
    assert losses[-1] < losses[0]
    assert accuracy(model, X_te, y_te) > 0.9


# ---- exercise solutions -------------------------------------------------------------------

@pytest.mark.parametrize("k,d", [(1, 1), (3, 1), (5, 1), (3, 2), (7, 3)])
def test_same_padding_keeps_size(k, d):
    p = same_padding(k, d)
    assert conv_output_size(11, k, 1, p, d) == 11


def test_sobel_finds_vertical_edge():
    img = np.zeros((6, 6))
    img[:, 3:] = 1.0
    gx, gy = sobel_edges(img)
    assert gx.shape == (4, 4)
    assert np.all(np.abs(gy) < 1e-12)          # no horizontal edges
    assert np.abs(gx[:, 1:3]).min() > 0        # columns that straddle the edge respond
    assert np.all(gx[:, 0] == 0) and np.all(gx[:, 3] == 0)


def test_separable_params():
    full, sep = separable_vs_full_params(64, 128, 3)
    assert full == 64 * 128 * 9 and sep == 64 * 9 + 64 * 128


def test_weight_grad_matches_autograd():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 3, 7, 6))
    w = rng.normal(size=(4, 3, 3, 3))
    for s, p in [(1, 0), (2, 1)]:
        out_shape = conv2d_im2col(x, w, stride=s, padding=p).shape
        g = rng.normal(size=out_shape)
        wt = torch.tensor(w, requires_grad=True)
        (F.conv2d(torch.tensor(x), wt, stride=s, padding=p) * torch.tensor(g)).sum().backward()
        np.testing.assert_allclose(conv2d_weight_grad(x, g, w.shape, s, p), wt.grad.numpy(), atol=1e-10)
