import numpy as np
import pytest
import torch

from metric_retrieval import (ArcFaceHead, Embedder, average_precision, dhash, embed, equal_error_rate, hamming,
                              identify, identity_prototypes, make_identities, pair_scores, pk_batches,
                              query_expansion, retrieval_metrics, roc_points, split_gallery_probe, tar_at_far,
                              train_embedder, triplet_loss_batch_hard)


def test_identities_are_disjoint_and_balanced():
    x, y = make_identities(5, 4, seed=0, offset=100)
    assert x.shape == (20, 1, 16, 16) and y.tolist() == sorted([100, 101, 102, 103, 104] * 4)


def test_verification_metrics_on_perfect_and_random_scores():
    same = np.array([True, True, False, False, False, False])
    assert equal_error_rate(np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.0]), same) == 0.0
    tar, thr = tar_at_far(np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.0]), same, 0.0)
    assert tar == 1.0 and thr == pytest.approx(0.8)
    far, tar, _ = roc_points(np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.0]), same)
    assert far[-1] == 1.0 and tar[-1] == 1.0


def test_average_precision_and_retrieval():
    assert average_precision(np.array([1, 0, 1, 0])) == pytest.approx((1 + 2 / 3) / 2)
    z = np.eye(4)[[0, 0, 1, 1]].astype(float)
    y = np.array([0, 0, 1, 1])
    assert retrieval_metrics(z, y, z, y, exclude_self=True) == (1.0, 1.0)
    q = query_expansion(z, z, top=2)
    assert np.allclose(np.linalg.norm(q, axis=1), 1)


def test_triplet_loss_zero_when_separated_and_positive_when_not():
    z = torch.tensor([[1.0, 0], [1, 0.01], [-1, 0], [-1, 0.01]])
    y = torch.tensor([0, 0, 1, 1])
    assert triplet_loss_batch_hard(z, y).item() == 0.0
    assert triplet_loss_batch_hard(z, torch.tensor([0, 1, 0, 1])).item() > 1.0


def test_arcface_margin_lowers_true_logit():
    head = ArcFaceHead(4, 3, s=10, m=0.5)
    z = torch.randn(5, 4)
    y = torch.tensor([0, 1, 2, 0, 1])
    plain, margin = head(z), head(z, y)
    idx = torch.arange(5)
    assert (margin[idx, y] < plain[idx, y]).all()
    other = torch.ones_like(plain, dtype=torch.bool)
    other[idx, y] = False
    assert torch.allclose(margin[other], plain[other])


def test_pk_batches_and_identify():
    y = torch.tensor(np.repeat(np.arange(8), 5))
    b = next(pk_batches(y, 4, 3, np.random.default_rng(0)))
    assert len(b) == 12 and len(np.unique(y[b].numpy())) == 4
    zg = np.eye(3)
    assert identify(zg, np.array([7, 8, 9]), np.array([[0.9, 0.1, 0], [0.3, 0.3, 0.3]]), threshold=0.5).tolist() == [7, -1]
    g, p = split_gallery_probe(np.repeat(np.arange(3), 4), n_gallery=1)
    assert len(g) == 3 and len(p) == 9


def test_short_training_beats_chance_on_unseen_identities():
    xtr, ytr = make_identities(40, 12, seed=0)
    xte, yte = make_identities(10, 6, seed=1)
    model = train_embedder(xtr, ytr, "arcface", epochs=6)
    z = embed(model, xte)
    s, same = pair_scores(z, yte.numpy())
    assert equal_error_rate(s, same) < 0.3


def test_dhash_survives_brightness_change():
    p = identity_prototypes(2, seed=3)
    assert hamming(dhash(p[0]), dhash(p[0] * 2 + 1)) == 0
    assert hamming(dhash(p[0]), dhash(p[1])) > 10
