import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from transformer_tiny import (BOS, VOCAB, DecoderLayer, EncoderLayer, LayerNorm, Seq2SeqTransformer,
                              count_parameters, reversal_accuracy, reversal_batch, sinusoidal_positions,
                              to_torch_transformer, train_reversal)
from transformer_solutions import (ADD_BOS, PLUS, addition_accuracy, addition_batch, decode_sum,
                                   label_smoothed_ce, noam_lr, pe_shift_matrix, train_addition,
                                   transformer_param_count)


def test_positions_first_pair_and_relative_dot():
    pe = sinusoidal_positions(40, 16).double()
    assert torch.allclose(pe[:, 0], torch.sin(torch.arange(40.0)).double(), atol=1e-6)
    assert torch.allclose(pe[:, 1], torch.cos(torch.arange(40.0)).double(), atol=1e-6)
    dots = torch.stack([pe[p] @ pe[p + 5] for p in range(30)])
    assert torch.allclose(dots, dots[0].expand(30), atol=1e-5)
    assert torch.allclose(pe[3] @ pe[3], torch.tensor(8.0, dtype=torch.float64), atol=1e-5)


def test_layernorm_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 10, dtype=torch.float64) * 3 + 1
    ln = LayerNorm(10).double()
    with torch.no_grad():
        ln.weight.normal_()
        ln.bias.normal_()
    ref = nn.LayerNorm(10).double()
    ref.load_state_dict(ln.state_dict())
    assert torch.allclose(ln(x), ref(x), atol=1e-12)


@pytest.mark.parametrize("norm_first", [False, True])
def test_layers_match_torch(norm_first):
    torch.manual_seed(1)
    E, H, FF = 16, 4, 24
    x = torch.randn(2, 5, E, dtype=torch.float64)
    z = torch.randn(2, 7, E, dtype=torch.float64)
    ref_enc = nn.TransformerEncoderLayer(E, H, FF, dropout=0.0, batch_first=True, norm_first=norm_first)
    ref_dec = nn.TransformerDecoderLayer(E, H, FF, dropout=0.0, batch_first=True, norm_first=norm_first)
    ref_enc, ref_dec = ref_enc.double().eval(), ref_dec.double().eval()
    enc, dec = EncoderLayer(E, H, FF, norm_first).double(), DecoderLayer(E, H, FF, norm_first).double()
    enc.load_state_dict(ref_enc.state_dict())
    dec.load_state_dict(ref_dec.state_dict())
    mask = nn.Transformer.generate_square_subsequent_mask(7, dtype=torch.float64)
    assert torch.allclose(enc(x), ref_enc(x), atol=1e-12)
    assert torch.allclose(dec(z, x), ref_dec(z, x, tgt_mask=mask, tgt_is_causal=True), atol=1e-12)


def test_padding_mask_matches_torch():
    torch.manual_seed(2)
    E, H, FF = 8, 2, 16
    x = torch.randn(2, 6, E, dtype=torch.float64)
    pad = torch.tensor([[False] * 6, [False] * 4 + [True] * 2])
    ref = nn.TransformerEncoderLayer(E, H, FF, dropout=0.0, batch_first=True).double().eval()
    enc = EncoderLayer(E, H, FF).double()
    enc.load_state_dict(ref.state_dict())
    ours, theirs = enc(x, key_padding_mask=pad), ref(x, src_key_padding_mask=pad)
    assert torch.allclose(ours[~pad], theirs[~pad], atol=1e-12)


def test_full_model_matches_nn_transformer_and_count():
    torch.manual_seed(0)
    ours = Seq2SeqTransformer(VOCAB).double().eval()
    ref = to_torch_transformer(ours).eval()
    src, tgt_in, _ = reversal_batch(3, 8, torch.Generator().manual_seed(1))
    mask = nn.Transformer.generate_square_subsequent_mask(8, dtype=torch.float64)
    with torch.no_grad():
        a = ours(src, tgt_in)
        b = ours.out(ref(ours._embed(ours.src_embed, src), ours._embed(ours.tgt_embed, tgt_in),
                         tgt_mask=mask, tgt_is_causal=True))
    assert torch.allclose(a, b, atol=1e-12)
    assert count_parameters(ours) == transformer_param_count(VOCAB, 64, 128, 2) == 169_803
    with pytest.raises(ValueError):
        to_torch_transformer(Seq2SeqTransformer(VOCAB, norm_first=False))


def test_decoder_is_causal():
    torch.manual_seed(0)
    model = Seq2SeqTransformer(VOCAB, d_model=32, n_heads=4, d_ff=64, n_layers=2).eval()
    src, tgt_in, _ = reversal_batch(3, 8, torch.Generator().manual_seed(4))
    with torch.no_grad():
        base = model(src, tgt_in)
        for pos in range(1, 8):
            edited = tgt_in.clone()
            edited[:, pos] = (edited[:, pos] + 3) % 10
            diff = (model(src, edited) - base).abs().amax(dim=(0, 2))
            assert torch.all(diff[:pos] == 0)
            assert diff[pos] > 0


def test_reversal_batch_and_short_training():
    src, tgt_in, tgt = reversal_batch(5, 6, torch.Generator().manual_seed(0))
    assert torch.equal(tgt, src.flip(1))
    assert torch.all(tgt_in[:, 0] == BOS) and torch.equal(tgt_in[:, 1:], tgt[:, :-1])
    model, losses = train_reversal(steps=250, length=5, seed=0)
    assert losses[0] > 2.0 and sum(losses[-20:]) / 20 < 0.5
    tok_acc, _ = reversal_accuracy(model, n=200, length=5)
    assert tok_acc > 0.6   # chance is 0.1


def test_param_count_paper_base_model():
    n = transformer_param_count(37000, 512, 2048, 6, shared_embeddings=True)
    assert n == 63_084_544
    assert abs(n - 65e6) / 65e6 < 0.04


def test_pe_shift_matrix_rotates_positions():
    pe = sinusoidal_positions(64, 16).double()
    for k in (1, 5, 17):
        M = pe_shift_matrix(k, 16)
        assert torch.allclose((M @ pe[: 64 - k].T).T, pe[k:], atol=1e-5)
        assert torch.allclose(M.T @ M, torch.eye(16, dtype=torch.float64), atol=1e-12)


def test_noam_schedule_peak_and_lambda_lr():
    rates = [noam_lr(s) for s in range(1, 20_001)]
    assert max(range(len(rates)), key=rates.__getitem__) + 1 == 4000
    assert math.isclose(noam_lr(4000), 512 ** -0.5 * 4000 ** -0.5)
    assert math.isclose(noam_lr(16_000), noam_lr(4000) / 2)
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: noam_lr(i + 1))
    for s in range(1, 6):
        assert math.isclose(opt.param_groups[0]["lr"], noam_lr(s))
        opt.step()
        sched.step()


def test_label_smoothing_matches_torch_and_floor():
    torch.manual_seed(0)
    logits = torch.randn(20, 11, dtype=torch.float64)
    target = torch.randint(0, 11, (20,))
    for eps in (0.0, 0.1, 0.3):
        ref = F.cross_entropy(logits, target, label_smoothing=eps)
        assert torch.allclose(label_smoothed_ce(logits, target, eps), ref, atol=1e-12)
    q = torch.full((1, 11), 0.1 / 11, dtype=torch.float64)
    q[0, 4] += 0.9
    best = label_smoothed_ce(q.log(), torch.tensor([4]), 0.1)
    assert abs(best.item() - 0.5140) < 1e-4


def test_addition_data_and_short_training():
    src, tgt_in, tgt = addition_batch(50, 3, torch.Generator().manual_seed(0))
    a = src[:, 0] * 100 + src[:, 1] * 10 + src[:, 2]
    b = src[:, 4] * 100 + src[:, 5] * 10 + src[:, 6]
    assert torch.all(src[:, 3] == PLUS)
    assert torch.equal(decode_sum(tgt), a + b)
    assert torch.all(tgt_in[:, 0] == ADD_BOS) and torch.equal(tgt_in[:, 1:], tgt[:, :-1])
    model, losses = train_addition(steps=200, digits=2, batch=64, lr=2e-3)
    assert sum(losses[-20:]) / 20 < 0.6 * losses[0]
    assert 0.0 <= addition_accuracy(model, n=100, digits=2) <= 1.0
