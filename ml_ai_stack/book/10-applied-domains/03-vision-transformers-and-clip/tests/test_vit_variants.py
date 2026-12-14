import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from vit_variants import (DistilViT, SRAttention, WindowAttention, attention_macs, full_attention_with_mask,
                          hard_distillation_loss, patch_merging, pyramid_shapes, shift_augment, shifted_window_mask,
                          swin_macs, window_allowed_matrix, window_partition, window_reverse)

torch.set_num_threads(1)


def test_window_partition_reverse_is_the_identity_and_windows_are_blocks():
    x = torch.randn(2, 8, 12, 5)
    w = window_partition(x, 4)
    assert w.shape == (2 * 2 * 3, 4, 4, 5)
    assert torch.equal(window_reverse(w, 4, 8, 12), x)
    assert torch.equal(w[0], x[0, :4, :4]) and torch.equal(w[1], x[0, :4, 4:8]) and torch.equal(w[3], x[0, 4:8, :4])


@pytest.mark.parametrize("shift", [0, 1, 2, 3])
def test_window_attention_equals_full_attention_with_a_block_mask(shift):
    torch.manual_seed(shift)
    wa = WindowAttention(8, 2, 4, shift).eval()
    x = torch.randn(2, 8, 8, 8)
    allowed = window_allowed_matrix(8, 8, 4, shift)
    with torch.no_grad():
        assert torch.allclose(wa(x), full_attention_with_mask(x, wa.qkv, wa.proj, 2, allowed), atol=1e-6)


def test_block_mask_structure():
    a0 = window_allowed_matrix(8, 8, 4, 0)
    assert a0.sum().item() == 4 * 16 * 16 and torch.equal(a0, a0.T) and a0.diagonal().all()
    a2 = window_allowed_matrix(8, 8, 4, 2)
    # windows: 16*16 + 2 * (2 * 8*8) + 4 * 4*4 = 576 pairs, fewer than 1024 because wrapped strips are cut off
    assert a2.sum().item() == 256 + 2 * 128 + 64 and a2.diagonal().all()


def test_shifted_window_mask_matches_the_labelled_regions():
    m = shifted_window_mask(8, 8, 4, 2)
    assert m.shape == (4, 16, 16) and m[0].all()                 # the first window lies in the unwrapped interior
    assert not m[3].all() and m[3].diagonal().all()              # the last window mixes wrapped and unwrapped cells
    assert m[3].sum() == 4 * 4 * 4 and m[1].sum() == 2 * 8 * 8      # four 2x2 groups; two 4x2 groups


def test_shifted_windows_let_information_cross_window_borders():
    torch.manual_seed(0)
    x = torch.randn(1, 8, 8, 8)
    x2 = x.clone()
    x2[0, 2, 3] += 1.0                                            # a cell in window (0, 0)
    for shift, crosses in ((0, False), (2, True)):
        wa = WindowAttention(8, 2, 4, shift).eval()
        with torch.no_grad():
            diff = (wa(x2) - wa(x)).abs().sum(-1)[0]
        in_other_window = diff[0:4, 4:8].sum() + diff[4:8].sum()
        assert (in_other_window > 1e-6) == crosses


def test_window_attention_cost_formulas_match_counted_flops():
    n_h = n_w = 16
    c = 8
    x = torch.randn(1, n_h, n_w, c)
    for m, shift in ((None, 0), (4, 0)):
        if m is None:
            layer = SRAttention(c, 2, 1)
        else:
            layer = WindowAttention(c, 2, m, shift)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            layer(x)
        macs = fc.get_total_flops() // 2
        proj_attn = swin_macs(n_h, n_w, c, m)
        # SRAttention counts q (1), kv (2) and output (1) projections: 4 n c^2, so the same formula applies
        assert macs == proj_attn


def test_spatial_reduction_attention():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 8, 16)
    full = SRAttention(16, 4, 1)
    ref = nn.MultiheadAttention(16, 4, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([full.q.weight, full.kv.weight]))
        ref.in_proj_bias.copy_(torch.cat([full.q.bias, full.kv.bias]))
        ref.out_proj.weight.copy_(full.proj.weight)
        ref.out_proj.bias.copy_(full.proj.bias)
        t = x.reshape(2, 64, 16)
        assert torch.allclose(full(x).reshape(2, 64, 16), ref(t, t, t)[0], atol=1e-5)
    sr = SRAttention(16, 4, 2)
    assert sr(x).shape == x.shape
    for r in (1, 2, 4):
        layer = SRAttention(16, 4, r)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            layer(x)
        attn_macs = attention_macs(64, 64 // (r * r), 16) * 2                      # batch of 2
        proj = 2 * (64 * 16 * 16 * 2 + (64 // (r * r)) * 16 * 32)                  # q, output; kv on the reduced map
        sr_conv = 0 if r == 1 else 2 * (64 // (r * r)) * 16 * 16 * r * r
        assert fc.get_total_flops() // 2 == attn_macs + proj + sr_conv


def test_patch_merging_and_pyramid():
    x = torch.arange(2 * 4 * 4 * 3, dtype=torch.float32).view(2, 4, 4, 3)
    red = nn.Linear(12, 6, bias=False)
    y = patch_merging(x, red)
    assert y.shape == (2, 2, 2, 6)
    manual = torch.cat([x[:, 0, 0], x[:, 1, 0], x[:, 0, 1], x[:, 1, 1]], -1)
    assert torch.allclose(y[:, 0, 0], red(manual))
    assert pyramid_shapes(224, 224) == [(56, 56, 32), (28, 28, 64), (14, 14, 128), (7, 7, 256)]


def test_distilvit_two_heads_and_losses():
    torch.manual_seed(0)
    m = DistilViT(depth=1)
    x = torch.randn(5, 1, 8, 8)
    a, d = m(x)
    assert a.shape == d.shape == (5, 10) and m.pos.shape[1] == 16 + 2
    teacher = torch.randn(5, 10)
    y = torch.randint(0, 10, (5,))
    loss = hard_distillation_loss(a, d, y, teacher)
    assert torch.allclose(loss, 0.5 * F.cross_entropy(a, y) + 0.5 * F.cross_entropy(d, teacher.argmax(1)))
    loss.backward()
    assert m.dist.grad.abs().sum() > 0 and m.head_dist.weight.grad.abs().sum() > 0
    # the [DIST] head does not receive gradient from the true labels' loss alone
    m.zero_grad()
    F.cross_entropy(a := m(x)[0], y).backward()
    assert m.head_dist.weight.grad is None or m.head_dist.weight.grad.abs().sum() == 0


def test_shift_augment_is_a_circular_shift():
    x = torch.arange(64.0).view(1, 1, 8, 8)
    y = shift_augment(x, torch.Generator().manual_seed(0))
    assert torch.equal(y.flatten().sort().values, x.flatten().sort().values) and not torch.equal(y, x)
