import copy

import pytest
import torch

from low_label_embed import (BertConfig, CrossEncoder, Encoder, SentenceEncoder, TSDAE, WordVocab, delete_tokens,
                             neighbour_pairs, pair_ids, random_pairs, train_bi_encoder_cosine, train_cross_encoder,
                             train_simcse, train_tsdae)
from low_label_solutions import (decoder_memory_shape, deletion_rate, keeps_one_token, mixed_pairs, simcse_loss_pair)
from sbert_objectives import encode_words, make_sts
from toy_topics import corpus

VOCAB = WordVocab()
CFG = BertConfig(vocab_size=len(VOCAB), max_len=24, d_model=16, n_heads=2, n_layers=1, dropout=0.1)
SENTS, _ = corpus(300, seed=0)
IDS = encode_words(SENTS, VOCAB)


def test_pair_ids_layout():
    ids = pair_ids([["the", "soup"]], [["the", "broth"]], VOCAB)
    assert ids.shape == (1, 24)
    row = ids[0].tolist()
    assert row[0] == VOCAB.cls and row.count(VOCAB.sep) == 2 and row[7:] == [0] * 17


def test_delete_tokens_ratio_special_tokens_and_minimum():
    g = torch.Generator().manual_seed(0)
    out = delete_tokens(IDS, 0.6, g)
    assert out.shape == IDS.shape
    assert deletion_rate(IDS, out) == pytest.approx(0.6, abs=0.06)
    assert (out[:, 0] == VOCAB.cls).all()                                  # [CLS] stays first
    assert ((out == VOCAB.sep).sum(1) == 1).all()                          # [SEP] never deleted
    heavy = delete_tokens(IDS, 0.999, torch.Generator().manual_seed(1))
    assert keeps_one_token(IDS, heavy)


def test_decoder_memory_is_one_vector():
    model = TSDAE(Encoder(CFG), "cls")
    assert decoder_memory_shape(model, IDS[:5]) == (5, 1, 16)
    assert model(IDS[:5], IDS[:5]).shape == (5, IDS.shape[1], len(VOCAB))


def test_tsdae_trains_and_mean_pooling_option():
    torch.manual_seed(0)
    for pooling in ["mean", "cls"]:
        model = TSDAE(Encoder(CFG), pooling)
        losses = train_tsdae(model, IDS, steps=40, batch=32)
        assert sum(losses[-5:]) < sum(losses[:5])
    with pytest.raises(AssertionError):
        TSDAE(Encoder(CFG), "max")


def test_tied_output_layer_uses_encoder_embeddings():
    model = TSDAE(Encoder(CFG), "cls")
    names = [n for n, _ in model.named_parameters()]
    assert not any(n.startswith("out") or n.startswith("head") for n in names)      # no separate output matrix
    before = model(IDS[:2], IDS[:2]).detach().clone()
    model.encoder.tok.weight.data[VOCAB.stoi["soup"]] += 5.0
    assert not torch.allclose(before, model(IDS[:2], IDS[:2]))


def test_cross_encoder_silver_scores_in_unit_interval():
    a, b, y = make_sts(40, seed=2)
    ce = CrossEncoder(Encoder(CFG))
    train_cross_encoder(ce, pair_ids(a, b, VOCAB), torch.tensor(y, dtype=torch.float32), steps=10, batch=16)
    s = ce.score(pair_ids(a, b, VOCAB))
    assert s.shape == (40,) and (s >= 0).all() and (s <= 1).all()


def test_samplers():
    pairs = random_pairs(50, 100, seed=0)
    assert len(pairs) == 100 and all(i != j for i, j in pairs)
    emb = torch.randn(30, 8)
    nn_pairs = neighbour_pairs(emb, 3)
    assert len(nn_pairs) == 90 and all(i != j for i, j in nn_pairs)
    mixed = mixed_pairs(emb, 40, 3)
    keys = [(min(i, j), max(i, j)) for i, j in mixed]
    assert len(keys) == len(set(keys))
    assert {(min(i, j), max(i, j)) for i, j in nn_pairs} <= set(keys)


def test_simcse_requires_dropout_and_eval_views_are_identical():
    with pytest.raises(AssertionError):
        train_simcse(SentenceEncoder(Encoder(BertConfig(vocab_size=len(VOCAB), max_len=24, d_model=16, n_heads=2,
                                                       n_layers=1, dropout=0.0))), IDS, steps=1)
    torch.manual_seed(0)
    model = SentenceEncoder(Encoder(CFG))
    on, off = simcse_loss_pair(model, IDS[:32])
    assert on > off                                   # identical views are easier to match
    train_simcse(model, IDS, steps=5, batch=32)


def test_bi_encoder_cosine_training_runs():
    a, b, y = make_sts(40, seed=3)
    m = SentenceEncoder(Encoder(CFG))
    losses = train_bi_encoder_cosine(m, encode_words(a, VOCAB), encode_words(b, VOCAB), torch.tensor(y, dtype=torch.float32), steps=30, batch=20)
    assert losses[-1] < losses[0]
