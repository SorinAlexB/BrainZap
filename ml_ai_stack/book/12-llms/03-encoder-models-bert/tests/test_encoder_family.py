import math

import pytest
import torch

from bert_mini import BertConfig, MaskedLM
from encoder_family import (AlbertEncoder, AlbertMLM, DisentangledAttention, Discriminator, block_params, electra_corrupt,
                            electra_losses, encoder_params, train_electra)
from toy_topics import WordVocab, corpus

torch.set_num_threads(1)


@pytest.mark.parametrize("h,layers", [(16, 2), (64, 4), (32, 6)])
def test_bert_parameter_formula(h, layers):
    cfg = BertConfig(vocab_size=50, max_len=12, d_model=h, n_heads=4, n_layers=layers)
    from bert_mini import Encoder
    enc = Encoder(cfg)
    assert sum(p.numel() for p in enc.parameters()) == encoder_params(50, 12, h, layers)
    assert block_params(h) == sum(p.numel() for p in enc.blocks[0].parameters())


@pytest.mark.parametrize("e,shared", [(8, True), (8, False), (16, True)])
def test_albert_parameter_formula_equals_the_counted_parameters(e, shared):
    cfg = BertConfig(vocab_size=50, max_len=12, d_model=32, n_heads=4, n_layers=4)
    enc = AlbertEncoder(cfg, e, shared)
    assert sum(p.numel() for p in enc.parameters()) == encoder_params(50, 12, 32, 4, e=e, shared=shared)


def test_albert_sharing_and_factorisation_save_parameters():
    big = encoder_params(30_000, 512, 768, 12)
    fact = encoder_params(30_000, 512, 768, 12, e=128)
    shared = encoder_params(30_000, 512, 768, 12, e=128, shared=True)
    assert fact < big and shared < fact
    assert big - fact == (30_000 + 512) * (768 - 128) - 128 * 768 - 768
    assert shared == fact - 11 * block_params(768)


def test_albert_shared_blocks_are_one_module_applied_repeatedly():
    cfg = BertConfig(vocab_size=30, max_len=8, d_model=16, n_heads=2, n_layers=3)
    torch.manual_seed(0)
    enc = AlbertEncoder(cfg, 8, shared=True)
    assert len(enc.blocks) == 1
    ids = torch.randint(1, 30, (2, 8))
    out = enc(ids)
    # manual unrolling with the one block gives the same output
    x = enc.up(enc.tok(ids) + enc.pos(torch.arange(8)))
    for _ in range(3):
        x = enc.blocks[0](x, ids == 0)
    assert torch.allclose(out, enc.ln(x), atol=1e-6)
    mlm = AlbertMLM(cfg, 8)
    assert mlm(ids).shape == (2, 8, 30)


def test_electra_labels_are_one_exactly_where_the_sample_differs():
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 20, (6, 10))
    chosen = torch.rand(6, 10, generator=g) < 0.4
    logits = torch.randn(6, 10, 20, generator=g)
    corrupted, labels = electra_corrupt(ids, logits, chosen, g)
    assert torch.equal(labels, (corrupted != ids).float())
    assert (labels[~chosen] == 0).all() and torch.equal(corrupted[~chosen], ids[~chosen])
    # a generator that always proposes the original token produces no replaced labels
    peaked = torch.full((6, 10, 20), -1e4)
    peaked.scatter_(-1, ids[..., None], 1e4)
    _, labels2 = electra_corrupt(ids, peaked, chosen, g)
    assert labels2.sum() == 0
    # a generator that never proposes the original token labels every chosen position replaced
    anti = torch.zeros(6, 10, 20)
    anti.scatter_(-1, ids[..., None], -1e4)
    _, labels3 = electra_corrupt(ids, anti, chosen, g)
    assert torch.equal(labels3.bool(), chosen)


def test_electra_trains_and_discriminator_beats_the_majority_class():
    vocab = WordVocab()
    sents, _ = corpus(300, seed=0)
    ids = torch.tensor([vocab.encode(s, 12) for s in sents])
    special = [vocab.pad, vocab.cls, vocab.sep, vocab.mask, vocab.unk]
    torch.manual_seed(0)
    gen = MaskedLM(BertConfig(len(vocab), 12, 32, 2, 1))
    disc = Discriminator(BertConfig(len(vocab), 12, 32, 2, 1))
    g = torch.Generator().manual_seed(1)
    _, _, d0, acc0, frac = electra_losses(gen, disc, ids, vocab.mask, special, g)
    hist = train_electra(gen, disc, ids, vocab.mask, special, steps=120)
    assert hist[-1][1] < hist[0][1] and hist[-1][2] > 1 - frac.item() + 0.0 - 0.02
    assert 0.05 < frac.item() < 0.2


def test_disentangled_attention_matches_an_explicit_loop():
    torch.manual_seed(0)
    att = DisentangledAttention(8, 2, max_rel=3).eval()
    x = torch.randn(2, 6, 8)
    s = att.scores(x)
    dh = 4
    for b in range(2):
        for hd in range(2):
            sl = slice(hd * dh, (hd + 1) * dh)
            qc, kc = att.qc(x[b])[:, sl], att.kc(x[b])[:, sl]
            qr, kr = att.qr(att.rel.weight)[:, sl], att.kr(att.rel.weight)[:, sl]
            for i in range(6):
                for j in range(6):
                    d_ij = min(max(i - j, -3), 2) + 3
                    d_ji = min(max(j - i, -3), 2) + 3
                    ref = (qc[i] @ kc[j] + qc[i] @ kr[d_ij] + kc[j] @ qr[d_ji]) / math.sqrt(3 * dh)
                    assert torch.allclose(s[b, hd, i, j], ref, atol=1e-5)


def test_disentangled_attention_without_position_terms_is_standard_attention():
    torch.manual_seed(1)
    att = DisentangledAttention(8, 2, max_rel=3).eval()
    for lin in (att.qr, att.kr):
        lin.weight.data.zero_(); lin.bias.data.zero_()
    x = torch.randn(2, 5, 8)
    s = att.scores(x) * math.sqrt(3 * 4)
    q = att.qc(x).view(2, 5, 2, 4).transpose(1, 2)
    k = att.kc(x).view(2, 5, 2, 4).transpose(1, 2)
    assert torch.allclose(s, q @ k.transpose(-2, -1), atol=1e-5)
    assert att(x).shape == x.shape


def test_scores_depend_on_relative_not_absolute_position():
    torch.manual_seed(2)
    att = DisentangledAttention(8, 2, max_rel=3).eval()
    tok = torch.randn(1, 1, 8)
    x = tok.expand(1, 7, 8).contiguous()                       # identical content everywhere
    s = att.scores(x)[0, 0]
    for off in range(-2, 3):                                   # constant along each diagonal (Toeplitz) inside the clip range
        diag = torch.diagonal(s, off)
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-5)
