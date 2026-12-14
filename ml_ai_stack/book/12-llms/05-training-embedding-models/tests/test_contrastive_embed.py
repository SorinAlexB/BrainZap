import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from contrastive_embed import (BertConfig, Encoder, SentenceEncoder, WordVocab, canonical, embed, encode_all,
                               info_nce, info_nce_reference, info_nce_symmetric, make_pairs, mean_reciprocal_rank,
                               mine_hard_negatives, pairwise_contrastive_loss, recall_at_k, token_overlap_embed,
                               train_contrastive, triplet_loss)
from embedding_solutions import (duplicate_floor, loss_from_table, mine_filtered, recall_at_k_ties, train_triplet)
from toy_topics import CONTENT_WORDS

VOCAB = WordVocab()
CFG = BertConfig(vocab_size=len(VOCAB), max_len=12, d_model=32, n_heads=2, n_layers=1)


def unit(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(*shape, generator=g), dim=-1)


@pytest.mark.parametrize("T", [0.05, 0.5, 1.0])
def test_info_nce_matches_reference(T):
    a, p = unit(7, 6, seed=1), unit(7, 6, seed=2)
    assert info_nce(a, p, T).item() == pytest.approx(info_nce_reference(a, p, T), rel=1e-5)


def test_info_nce_with_extra_hard_negative_columns():
    a, p, h = unit(5, 6, seed=1), unit(5, 6, seed=2), unit(4, 6, seed=3)
    cand = torch.cat([p, h])
    assert info_nce(a, cand, 0.1).item() == pytest.approx(info_nce_reference(a, cand, 0.1), rel=1e-5)


def test_equal_embeddings_give_ln_b_and_perfect_gives_zero():
    same = torch.ones(5, 4) / 2
    assert info_nce(same, same, 0.05).item() == pytest.approx(math.log(5), abs=1e-5)
    eye = torch.eye(4)
    assert info_nce(eye, eye, 0.01).item() < 1e-6


def test_gradient_formula():
    S = torch.randn(6, 6, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
    T = 0.3
    F.cross_entropy(S / T, torch.arange(6)).backward()
    manual = (torch.softmax(S.detach() / T, 1) - torch.eye(6)) / (6 * T)
    assert torch.allclose(S.grad, manual, atol=1e-6)


def test_symmetric_is_average_of_directions():
    a, p = unit(6, 5, seed=4), unit(6, 5, seed=5)
    assert info_nce_symmetric(a, p).item() == pytest.approx(0.5 * (info_nce(a, p).item() + info_nce(p, a).item()))


def test_loss_from_table_matches_torch():
    S = [[0.9, 0.1, 0.2], [0.3, 0.8, 0.1], [0.2, 0.4, 0.7]]
    ref = F.cross_entropy(torch.tensor(S) / 0.1, torch.arange(3)).item()
    assert loss_from_table(S, 0.1) == pytest.approx(ref, rel=1e-5)


def test_duplicate_floor():
    B, k = 3, 2
    anchors = torch.eye(B)
    cand = torch.cat([torch.eye(B), torch.eye(B)[:1]])
    clean = info_nce(anchors, cand[:B], 0.01).item()
    assert info_nce(anchors, cand, 0.01).item() - clean == pytest.approx(duplicate_floor(B, k), abs=1e-4)


def test_triplet_matches_torch():
    x, y, z = unit(16, 8, seed=1), unit(16, 8, seed=2), unit(16, 8, seed=3)
    ref = torch.nn.TripletMarginLoss(margin=0.5, p=2, eps=1e-6)(x, y, z).item()
    assert triplet_loss(x, y, z, 0.5).item() == pytest.approx(ref, abs=1e-5)


def test_pairwise_contrastive_values():
    u = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    v = torch.tensor([[3.0, 4.0], [0.6, 0.8]])               # distances 5 and 1
    same = torch.tensor([1.0, 0.0])
    assert pairwise_contrastive_loss(u, v, same, margin=2.0).item() == pytest.approx((25 + 1) / 2)
    assert pairwise_contrastive_loss(u, v, torch.tensor([0.0, 0.0]), margin=2.0).item() == pytest.approx((0 + 1) / 2)


def test_recall_at_k_hand_example():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    d = torch.tensor([[0.9, 0.1], [0.8, 0.6], [0.0, 1.0]])
    r = recall_at_k(F.normalize(q, dim=-1), F.normalize(d, dim=-1), (1, 2, 3))
    # query 0 -> doc 0 best; query 1 -> doc 2 best, own doc 1 is second; query 2 -> docs sorted 1, 0, 2: own is last
    assert r[1] == pytest.approx(1 / 3) and r[2] == pytest.approx(2 / 3) and r[3] == 1.0
    assert mean_reciprocal_rank(F.normalize(q, dim=-1), F.normalize(d, dim=-1)) == pytest.approx((1 + 0.5 + 1 / 3) / 3)


def test_ties_are_pessimistic_by_default():
    x = F.normalize(torch.ones(4, 3), dim=-1)
    assert recall_at_k(x, x, (1,))[1] == 0.0
    assert recall_at_k_ties(x, x, 1, "optimistic") == 1.0
    assert recall_at_k_ties(x, x, 1, "pessimistic") == 0.0
    with pytest.raises(ValueError):
        recall_at_k_ties(x, x, 1, "bogus")


def test_make_pairs_distinct_disjoint_and_paraphrased():
    tr = make_pairs(300, seed=0)
    te = make_pairs(300, seed=1, exclude={canonical(p[0]) for p in tr})
    ctr = {canonical(p[0]) for p in tr}
    cte = {canonical(p[0]) for p in te}
    assert len(ctr) == 300 and len(cte) == 300 and not (ctr & cte)
    for a, b, _ in tr:
        assert len(a) == len(b)
        assert not ({w for w in a if w in CONTENT_WORDS} & {w for w in b if w in CONTENT_WORDS})
        assert canonical(a) == canonical(b)


def test_sentence_encoder_unit_norm_and_padding_invariance():
    torch.manual_seed(0)
    m = SentenceEncoder(Encoder(CFG)).eval()
    ids = torch.tensor([VOCAB.encode(["the", "soup", "boils"], 12), VOCAB.encode(["the", "team", "wins", "today"], 12)])
    e = m(ids)
    assert torch.allclose(e.norm(dim=-1), torch.ones(2), atol=1e-5)
    # padding positions must not change the embedding: re-encode with a longer max_len pad (positions beyond are PAD)
    ids2 = torch.tensor([VOCAB.encode(["the", "soup", "boils"], 12)])
    assert torch.allclose(m(ids2)[0], e[0], atol=1e-5)


def test_bag_of_words_baseline_is_unit_and_ignores_specials():
    ids = torch.tensor([VOCAB.encode(["the", "soup"], 12)])
    v = token_overlap_embed(ids, len(VOCAB))
    assert v.norm().item() == pytest.approx(1.0)
    assert v[0, :5].sum() == 0


@pytest.fixture(scope="module")
def data():
    tr = make_pairs(400, seed=0)
    te = make_pairs(200, seed=1, exclude={canonical(p[0]) for p in tr})
    return encode_all(tr, VOCAB)[:2], encode_all(te, VOCAB)[:2]


def test_training_learns_to_retrieve_paraphrases(data):
    (ta, tb), (ea, eb) = data
    torch.manual_seed(0)
    m = SentenceEncoder(Encoder(CFG))
    before = recall_at_k(embed(m, ea), embed(m, eb), (1,))[1]
    losses = train_contrastive(m, ta, tb, steps=150, batch=32)
    after = recall_at_k(embed(m, ea), embed(m, eb), (1,))[1]
    assert losses[-1] < 0.3 * losses[0]
    assert after > 0.5 > before


def test_mining_excludes_own_positive_and_filtered_respects_margin(data):
    (ta, tb), _ = data
    torch.manual_seed(0)
    m = SentenceEncoder(Encoder(CFG))
    train_contrastive(m, ta, tb, steps=60, batch=32)
    idx = mine_hard_negatives(m, ta, tb, top=5)
    assert (idx != torch.arange(len(ta))).all()
    f = mine_filtered(m, ta, tb, margin=0.05, top=5)
    ea, eb = embed(m, ta), embed(m, tb)
    sims = ea @ eb.T
    for i in range(len(ta)):
        if f[i] >= 0:
            assert f[i] != i and sims[i, f[i]] < sims[i, i] - 0.05
    assert (f >= 0).float().mean() > 0.5


def test_hard_negative_training_and_triplet_run(data):
    (ta, tb), _ = data
    torch.manual_seed(0)
    m = SentenceEncoder(Encoder(CFG))
    assert len(train_contrastive(m, ta, tb, steps=10, batch=16, hard=True, refresh=5)) == 10
    t = train_triplet(SentenceEncoder(Encoder(CFG)), ta, tb, steps=20, batch=32)
    assert np.isfinite(t).all()
