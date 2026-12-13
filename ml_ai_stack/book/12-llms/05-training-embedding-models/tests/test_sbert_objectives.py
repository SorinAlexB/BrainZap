import numpy as np
import pytest
import torch
from scipy.stats import pearsonr, spearmanr
from torch.nn import functional as F

from contrastive_embed import BertConfig, Encoder, SentenceEncoder, WordVocab, canonical
from sbert_objectives import (SoftmaxHead, concept_jaccard, cosine_similarity_loss, cross_encoder_passes, encode_words,
                              make_nli, make_sts, margin_mse_loss, pearson, role_swap, spearman,
                              static_sentence_embedder, train_nli_objective)

VOCAB = WordVocab()
CFG = BertConfig(vocab_size=len(VOCAB), max_len=12, d_model=16, n_heads=2, n_layers=1)


def test_cross_encoder_pair_count():
    assert cross_encoder_passes(10_000) == 49_995_000
    assert cross_encoder_passes(2) == 1


def test_softmax_head_input_width_is_three_d():
    head = SoftmaxHead(16)
    assert head.linear.in_features == 48 and head.linear.out_features == 3
    u, v = torch.randn(5, 16), torch.randn(5, 16)
    f = head.features(u, v)
    assert f.shape == (5, 48) and torch.equal(f[:, 32:], (u - v).abs())


def test_cosine_loss_zero_when_cosine_equals_label():
    u = F.normalize(torch.randn(6, 8), dim=-1)
    assert cosine_similarity_loss(u, u, torch.ones(6)).item() == pytest.approx(0.0, abs=1e-6)
    w = torch.zeros(1, 8); w[0, 0] = 1.0
    z = torch.zeros(1, 8); z[0, 1] = 1.0
    assert cosine_similarity_loss(w, z, torch.zeros(1)).item() == pytest.approx(0.0, abs=1e-7)
    assert cosine_similarity_loss(w, z, torch.ones(1)).item() == pytest.approx(1.0)


def test_margin_mse_zero_when_gaps_match():
    assert margin_mse_loss(torch.tensor([0.9]), torch.tensor([0.4]), torch.tensor([0.5])).item() == pytest.approx(0.0, abs=1e-7)


def test_spearman_and_pearson_match_scipy_with_ties():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, 200).astype(float)
    y = x + rng.normal(size=200)
    assert spearman(x, y) == pytest.approx(spearmanr(x, y)[0], abs=1e-9)
    assert pearson(x, y) == pytest.approx(pearsonr(x, y)[0], abs=1e-9)


def test_nli_contradiction_swaps_roles_and_entailment_keeps_meaning():
    for ex in make_nli(40, seed=3):
        assert canonical(ex["contra"]) != canonical(ex["premise"])
        assert sorted(canonical(ex["contra"])) == sorted(canonical(ex["premise"]))      # same words, other roles
        assert canonical(ex["entail"]) == canonical(ex["premise"])
        assert concept_jaccard(ex["premise"], ex["entail"]) == 1.0


def test_role_swap_needs_two_different_nouns():
    assert role_swap(["the", "today"]) is None


def test_sts_gold_in_unit_interval_with_paraphrases_at_one():
    a, b, gold = make_sts(120, seed=2)
    assert gold.min() >= 0 and gold.max() <= 1 and (gold == 1).any() and (gold == 0).any()


def test_each_objective_runs_and_lowers_loss():
    nli = make_nli(64, seed=0)
    ids = {k: encode_words([x[k] for x in nli], VOCAB) for k in ["premise", "entail", "contra", "neutral"]}
    for obj in ["softmax", "cosine", "mnr"]:
        torch.manual_seed(0)
        losses = train_nli_objective(SentenceEncoder(Encoder(CFG)), ids, obj, steps=40, batch=32, seed=0)
        assert np.mean(losses[-5:]) < np.mean(losses[:5])
    with pytest.raises(ValueError):
        train_nli_objective(SentenceEncoder(Encoder(CFG)), ids, "nope", steps=1)


def test_static_embedder_returns_unit_vectors():
    from toy_topics import corpus
    sents, _ = corpus(200, seed=0)
    emb = static_sentence_embedder(sents, VOCAB, dim=8)
    out = emb(encode_words(sents[:4], VOCAB))
    assert out.shape == (4, 8) and torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_mini_mteb_returns_four_metrics_in_range():
    from contrastive_embed import make_pairs
    from mini_mteb import TASKS, rank_by_task, run_mini_mteb, subject_concept
    from toy_topics import corpus
    model = SentenceEncoder(Encoder(CFG)).eval()
    sents, topics = corpus(120, seed=5)
    scores = run_mini_mteb(lambda x: model(x), VOCAB, make_pairs(60, seed=1), make_sts(60, seed=1), sents, topics)
    assert set(scores) == set(TASKS)
    assert all(-1.0 <= v <= 1.0 for v in scores.values())
    assert 0 <= scores["retrieval"] <= 1 and 0 <= scores["classification"] <= 1
    order = rank_by_task({"a": {t: 0.1 for t in TASKS}, "b": {t: 0.9 for t in TASKS}})
    assert all(o == ["b", "a"] for o in order.values())
