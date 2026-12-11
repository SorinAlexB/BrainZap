import copy

import numpy as np
import torch
import torch.nn.functional as F

from dino_mae import (DINOHead, TinyMAE, dino_loss, ema_update, entropy, local_crop, patchify, random_patch_mask,
                      train_dino, train_mae)
from embeddings_repr import digits_split


def test_ema_update_formula():
    torch.manual_seed(0)
    s, t = DINOHead(8), DINOHead(8, seed=1)
    before = [p.clone() for p in t.parameters()]
    sp = [p.clone() for p in s.parameters()]
    ema_update(t, s, 0.9)
    for pb, ps, pt in zip(before, sp, t.parameters()):
        assert torch.allclose(pt, 0.9 * pb + 0.1 * ps, atol=1e-6)
    ema_update(t, s, 1.0)                                          # momentum 1 leaves the teacher unchanged
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(t.parameters(), [0.9 * pb + 0.1 * p for pb, p in zip(before, sp)]))


def test_teacher_gets_no_gradient_and_loss_skips_same_view_pairs():
    torch.manual_seed(0)
    s_out = [torch.randn(5, 7, requires_grad=True) for _ in range(4)]
    t_out = [torch.randn(5, 7, requires_grad=True) for _ in range(2)]
    loss = dino_loss(s_out, t_out, torch.zeros(7))
    loss.backward()
    assert all(t.grad is None for t in t_out)
    assert all(s.grad is not None for s in s_out)
    # teacher view i is paired with every student view j != i (the same view is skipped)
    n = sum(1 for i in range(2) for j in range(4) if j != i)
    manual = sum((-F.softmax(t_out[i] / 0.04, -1) * F.log_softmax(s_out[j] / 0.1, -1)).sum(-1).mean()
                 for i in range(2) for j in range(4) if j != i) / n
    assert torch.allclose(loss, manual, atol=1e-5)


def test_centering_prevents_the_one_prototype_collapse():
    X_pool, *_ = digits_split()
    _, _, with_c = train_dino(X_pool, epochs=15, use_centering=True)
    _, _, without_c = train_dino(X_pool, epochs=15, use_centering=False)
    assert with_c[-1]["mean_entropy"] > 3.5                        # prototypes stay in use (max ln 64 = 4.16)
    assert without_c[-1]["mean_entropy"] < with_c[-1]["mean_entropy"] - 1.0


def test_local_crop_shape_and_content():
    x = torch.arange(64.0).view(1, 64).repeat(3, 1)
    out = local_crop(x, torch.Generator().manual_seed(0), size=5)
    assert out.shape == (3, 64)
    assert out.min() >= 0 and out.max() <= 63                      # bilinear resize of a window stays inside the range
    full = local_crop(x, torch.Generator().manual_seed(0), size=8)
    assert torch.allclose(full, x, atol=1e-4)                      # an 8x8 window of an 8x8 image is the image


def test_mask_keeps_exactly_25_percent_and_is_random():
    gen = torch.Generator().manual_seed(0)
    mask = random_patch_mask(16, 0.75, gen, batch=500)
    assert mask.shape == (500, 16) and bool((mask.sum(1) == 12).all())
    assert abs(float((~mask).float().mean()) - 0.25) < 1e-9
    assert len({tuple(r.tolist()) for r in mask}) > 100            # many different masks
    freq = mask.float().mean(0)                                    # each patch is hidden about 75% of the time
    assert torch.allclose(freq, torch.full((16,), 0.75), atol=0.08)


def test_patchify_roundtrip_layout():
    x = torch.arange(64.0).view(1, 64)
    p = patchify(x, 2)
    assert p.shape == (1, 16, 4)
    assert p[0, 0].tolist() == [0, 1, 8, 9] and p[0, 1].tolist() == [2, 3, 10, 11] and p[0, 4].tolist() == [16, 17, 24, 25]


def test_mae_loss_only_on_masked_patches_and_encoder_sees_only_visible():
    torch.manual_seed(0)
    m = TinyMAE().eval()
    x = torch.rand(6, 64)
    mask = random_patch_mask(16, 0.75, torch.Generator().manual_seed(1), 6)
    pred, target, loss = m(x, mask)
    assert pred.shape == target.shape == (6, 16, 4)
    assert torch.allclose(loss, ((pred - target) ** 2).mean(-1)[mask].mean())
    # changing a HIDDEN patch's pixels changes nothing about the predictions: the model never sees them
    x2 = x.clone().view(6, 4, 2, 4, 2)
    hidden = mask[0].nonzero()[0, 0].item()
    r, c = divmod(hidden, 4)
    x2[0, r, :, c, :] += 1.0
    pred2, _, _ = m(x2.view(6, 64), mask)
    assert torch.allclose(pred[0], pred2[0], atol=1e-6)


def test_mae_training_beats_mean_pixel_baseline():
    X_pool, _, X_test, _ = digits_split()
    mae, hist = train_mae(X_pool, epochs=25)
    xt = torch.tensor(X_test)
    mask = random_patch_mask(16, 0.75, torch.Generator().manual_seed(2), len(xt))
    _, _, loss = mae.eval()(xt, mask)
    baseline = ((patchify(xt) - patchify(torch.tensor(X_pool)).mean()) ** 2)[mask].mean()
    assert hist[-1] < hist[0] and loss < 0.7 * baseline
