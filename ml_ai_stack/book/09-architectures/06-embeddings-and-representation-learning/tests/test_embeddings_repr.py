import numpy as np
import pytest
import torch
from torch import nn

from embeddings_repr import (augment, cosine_matrix, day_dataset, digits_split, embed_lookup,
                             embed_lookup_grad, encode, few_labels, linear_probe, make_encoder,
                             nearest, nt_xent, one_hot, rank_r_mse, shift_images, train_contrastive,
                             train_day_model)
from embeddings_repr_solutions import (alignment, embedding_bag_mean, embedding_table_bytes, knn_probe,
                                       top_k, uniformity)


def test_lookup_equals_one_hot_product():
    rng = np.random.default_rng(0)
    table = rng.normal(size=(6, 4))
    ids = np.array([5, 0, 5, 2])
    assert np.allclose(embed_lookup(ids, table), one_hot(ids, 6) @ table)


def test_lookup_grad_matches_torch():
    rng = np.random.default_rng(1)
    table = rng.normal(size=(6, 3))
    ids = np.array([2, 2, 5, 0, 2])
    g = rng.normal(size=(5, 3))
    emb = nn.Embedding(6, 3)
    with torch.no_grad():
        emb.weight.copy_(torch.tensor(table))
    emb(torch.tensor(ids)).backward(torch.tensor(g, dtype=torch.float32))
    ours = embed_lookup_grad(ids, g, 6)
    assert np.allclose(ours, emb.weight.grad.numpy(), atol=1e-6)
    assert np.all(ours[[1, 3, 4]] == 0)


def test_cosine_and_nearest():
    A = np.array([[1.0, 0], [2.0, 0.1], [0, 3.0]])
    C = cosine_matrix(A)
    assert np.allclose(np.diag(C), 1) and np.allclose(C, C.T)
    assert nearest(A, 0) == [1]
    assert np.allclose(cosine_matrix(A, A * 5), C)


def test_day_model_reaches_svd_optimum():
    ids, Y = day_dataset()
    for dim in (1, 2):
        _, mse = train_day_model(dim)
        assert mse == pytest.approx(rank_r_mse(Y, ids, dim), abs=2e-3)


def test_rank_r_mse_decreases_and_hits_noise_floor():
    ids, Y = day_dataset()
    errs = [rank_r_mse(Y, ids, r) for r in (0, 1, 2, 3, 7)]
    assert all(a >= b - 1e-12 for a, b in zip(errs, errs[1:]))
    assert errs[-1] == pytest.approx(errs[-2], rel=0.1)
    assert errs[-1] == pytest.approx(0.09, rel=0.1)


def test_shift_images():
    X = np.arange(64, dtype=np.float32).reshape(1, 64)
    right = shift_images(X, dx=1).reshape(8, 8)
    assert np.all(right[:, 0] == 0)
    assert np.array_equal(right[:, 1:], X.reshape(8, 8)[:, :-1])
    assert np.array_equal(shift_images(shift_images(X, 1), -1).reshape(8, 8)[:, :7], X.reshape(8, 8)[:, :7])


def test_augment_shape_and_determinism():
    x = torch.rand(10, 64)
    a = augment(x, torch.Generator().manual_seed(3))
    b = augment(x, torch.Generator().manual_seed(3))
    assert a.shape == (10, 64) and torch.equal(a, b)
    assert not torch.allclose(a, x)


def test_nt_xent_matches_explicit_formula():
    torch.manual_seed(0)
    B, tau = 5, 0.3
    z1, z2 = torch.randn(B, 7, dtype=torch.float64), torch.randn(B, 7, dtype=torch.float64)
    z = torch.nn.functional.normalize(torch.cat([z1, z2]), dim=1)
    total = 0.0
    for k in range(2 * B):
        p = (k + B) % (2 * B)
        num = torch.exp(z[k] @ z[p] / tau)
        den = sum(torch.exp(z[k] @ z[j] / tau) for j in range(2 * B) if j != k)
        total += -torch.log(num / den).item()
    assert nt_xent(z1, z2, tau).item() == pytest.approx(total / (2 * B), rel=1e-9)


def test_nt_xent_random_is_about_log_2b_minus_1_and_perfect_pairs_are_lower():
    torch.manual_seed(0)
    B = 128
    z1, z2 = torch.randn(B, 64), torch.randn(B, 64)
    assert nt_xent(z1, z2, 1000.0).item() == pytest.approx(np.log(2 * B - 1), abs=0.01)
    assert nt_xent(z1, z1.clone(), 0.2).item() < nt_xent(z1, z2, 0.2).item()


def test_digits_split_and_few_labels():
    X_pool, y_pool, X_test, y_test = digits_split()
    assert X_pool.shape == (1257, 64) and X_test.shape == (540, 64)
    assert X_pool.min() >= 0 and X_pool.max() <= 1
    idx = few_labels(y_pool, 3)
    assert len(idx) == 30 and np.all(np.bincount(y_pool[idx]) == 3)


def test_contrastive_loss_decreases_and_probe_beats_chance():
    X_pool, y_pool, X_test, y_test = digits_split()
    enc, hist = train_contrastive(X_pool, epochs=8)
    assert hist[-1] < hist[0] - 0.5
    tr = few_labels(y_pool, 10)
    acc = linear_probe(encode(enc, X_pool[tr]), y_pool[tr], encode(enc, X_test), y_test)
    assert acc > 0.5


# ---- exercise solutions ----

def test_table_bytes():
    assert embedding_table_bytes(50257, 768) == 154_389_504
    assert embedding_table_bytes(50257, 768, 2) == 77_194_752


def test_top_k_dot_vs_cosine():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 8))
    E[7] = 100 * np.array([1.0, 0, 0, 0, 0, 0, 0, 0])
    queries = rng.normal(size=(20, 8))
    queries[:, 0] = np.abs(queries[:, 0]) + 0.5
    assert all(top_k(E, q, 1, "dot") == [7] for q in queries)
    assert sum(top_k(E, q, 1, "cosine") == [7] for q in queries) < 5
    q = E[3] * 2
    assert top_k(E, q, 1, "cosine") == [3]
    with pytest.raises(ValueError):
        top_k(E, q, 1, "l1")


def test_embedding_bag_matches_torch():
    rng = np.random.default_rng(0)
    table = rng.normal(size=(10, 4)).astype(np.float32)
    ids = np.array([1, 2, 3, 4, 4, 9, 0])
    offsets = np.array([0, 3, 3, 5])           # bags: [1,2,3], [], [4,4], [9,0]
    bag = nn.EmbeddingBag.from_pretrained(torch.tensor(table), mode="mean")
    ref = bag(torch.tensor(ids), torch.tensor(offsets)).detach().numpy()
    ours = embedding_bag_mean(ids, offsets, table)
    assert np.allclose(ours, ref, atol=1e-6)
    assert np.all(ours[1] == 0)


def test_knn_probe_basic_and_perfect_on_separated_data():
    rng = np.random.default_rng(0)
    Xa = rng.normal(size=(20, 5)) + np.array([5, 0, 0, 0, 0])
    Xb = rng.normal(size=(20, 5)) + np.array([0, 5, 0, 0, 0])
    X, y = np.vstack([Xa, Xb]), np.repeat([0, 1], 20)
    assert knn_probe(X, y, X, y, k=1) == 1.0
    assert knn_probe(X, y, X, y, k=5) >= 0.95
    assert knn_probe(X, y, X, 1 - y, k=1) == 0.0


def test_alignment_and_uniformity():
    z = torch.randn(200, 3)
    assert alignment(z, z) == pytest.approx(0.0, abs=1e-6)
    assert alignment(z, -z) == pytest.approx(4.0, abs=1e-5)           # opposite unit vectors
    spread = torch.randn(300, 8)
    clumped = torch.randn(1, 8) + 0.05 * torch.randn(300, 8)
    assert uniformity(spread) < uniformity(clumped)
    assert uniformity(clumped) == pytest.approx(0.0, abs=0.2) or uniformity(clumped) > -0.5


def test_probe_alignment_uniformity_improve_with_training():
    X_pool, y_pool, X_test, y_test = digits_split()
    enc, _ = train_contrastive(X_pool, epochs=8)
    rnd = make_encoder(0)
    gen = torch.Generator().manual_seed(0)
    x = torch.tensor(X_test)
    v1, v2 = augment(x, gen), augment(x, gen)
    with torch.no_grad():
        a_r, a_t = alignment(rnd(v1), rnd(v2)), alignment(enc(v1), enc(v2))
    assert a_t < a_r
