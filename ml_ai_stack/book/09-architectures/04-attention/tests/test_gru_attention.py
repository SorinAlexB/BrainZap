import numpy as np
import torch

from attention_core import additive_scores
from gru_attention import (AdditiveAttention, Seq2SeqGRU, reversal_accuracy_gru, reversal_data, train_reversal_gru)


def test_attention_weights_sum_to_one_and_score_shape():
    torch.manual_seed(0)
    att = AdditiveAttention(8, 6, att_dim=5)
    s, enc = torch.randn(3, 4, 8), torch.randn(3, 9, 6)
    scores = att.scores(s, enc)
    assert scores.shape == (3, 4, 9)                              # (B, T_dec, T_enc)
    ctx, w = att(s, enc)
    assert w.shape == (3, 4, 9) and ctx.shape == (3, 4, 6)
    assert torch.allclose(w.sum(-1), torch.ones(3, 4), atol=1e-6) and bool((w >= 0).all())
    assert torch.allclose(ctx, torch.einsum("bij,bjd->bid", w, enc), atol=1e-6)


def test_additive_scores_match_the_numpy_formula():
    torch.manual_seed(1)
    att = AdditiveAttention(8, 6, att_dim=5)
    torch.nn.init.zeros_(att.W_h.bias)                       # the NumPy reference has no bias term
    s, enc = torch.randn(1, 4, 8), torch.randn(1, 7, 6)
    ours = att.scores(s, enc)[0].detach().numpy()
    ref = additive_scores(s[0].numpy(), enc[0].numpy(), att.W_s.weight.detach().numpy(),
                          att.W_h.weight.detach().numpy(), att.v.weight.detach().numpy()[0])
    assert np.allclose(ours, ref, atol=1e-5)


def test_forward_shapes_with_and_without_attention():
    src, tgt_in, tgt = reversal_data(5, 7, torch.Generator().manual_seed(0))
    assert torch.equal(tgt, src.flip(1)) and tgt_in[0, 0] == 10 and torch.equal(tgt_in[:, 1:], tgt[:, :-1])
    for att in (False, True):
        m = Seq2SeqGRU(att, hidden=16)
        logits, w = m(src, tgt_in)
        assert logits.shape == (5, 7, 11)
        assert (w.shape == (5, 7, 7)) if att else (w is None)
        toks, _ = m.greedy_decode(src, 7)
        assert toks.shape == (5, 7)


def test_greedy_decode_matches_teacher_forcing_when_fed_its_own_output():
    torch.manual_seed(0)
    m = Seq2SeqGRU(True, hidden=16).eval()
    src, _, _ = reversal_data(4, 6, torch.Generator().manual_seed(2))
    toks, _ = m.greedy_decode(src, 6)
    tgt_in = torch.cat([torch.full((4, 1), 10), toks[:, :-1]], dim=1)
    with torch.no_grad():
        logits, _ = m(src, tgt_in)
    assert torch.equal(logits.argmax(-1), toks)


def test_attention_beats_no_attention_at_length_20():
    accs = {}
    for att in (False, True):
        model, _ = train_reversal_gru(att, 20, steps=900, seed=0)
        accs[att] = reversal_accuracy_gru(model, 20, n=500)[0]
    assert accs[True] > accs[False] + 0.2


def test_trained_attention_is_peaked_near_the_antidiagonal():
    model, _ = train_reversal_gru(True, 6, steps=600, seed=0)
    src, _, _ = reversal_data(200, 6, torch.Generator().manual_seed(9))
    _, w = model.greedy_decode(src, 6)
    mean_w = w.mean(0)                                             # (T_dec, T_enc)
    peaks = mean_w.argmax(1)
    assert all(abs(int(p) - (5 - i)) <= 1 for i, p in enumerate(peaks))
