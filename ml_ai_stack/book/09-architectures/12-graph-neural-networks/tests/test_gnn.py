import networkx as nx
import pytest
import torch

import gnn_scratch as gs
from gnn_solutions import energy_after_k, gin_layer, k_hop_reach, mean_aggregate_dense, path_propagation


@pytest.fixture(scope="module")
def karate():
    a, y = gs.karate_club()
    ei = gs.edge_index_from_adj(a)
    ei_sl, w = gs.gcn_edge_weights(ei, len(a))
    return a, y, ei, ei_sl, w


def test_karate_graph_size(karate):
    a, y, ei, _, _ = karate
    assert a.shape == (34, 34) and torch.equal(a, a.T)
    assert int(a.sum()) == 156 == ei.shape[1]
    assert int(y.sum()) == 17 and a.diag().sum() == 0


def test_sum_message_passing_equals_adjacency_product(karate):
    a, _, ei, _, _ = karate
    h = torch.randn(34, 5, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(gs.message_passing(h, ei), a @ h, atol=1e-6)


def test_mean_and_max_aggregation(karate):
    a, _, ei, _, _ = karate
    h = torch.randn(34, 3, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(gs.message_passing(h, ei, aggr="mean"), mean_aggregate_dense(a, h), atol=1e-6)
    mx = gs.message_passing(h, ei, aggr="max")
    for v in (0, 11, 33):
        nbrs = a[v].nonzero().flatten()
        assert torch.equal(mx[v], h[nbrs].max(0).values)


def test_isolated_node_gets_zeros():
    ei = torch.tensor([[0], [1]])
    h = torch.ones(3, 2)
    for aggr in ("sum", "mean", "max"):
        out = gs.message_passing(h, ei, aggr=aggr)
        assert torch.equal(out[0], torch.zeros(2)) and torch.equal(out[2], torch.zeros(2))
        assert torch.equal(out[1], torch.ones(2))


def test_edge_weights_match_dense_normalisation(karate):
    a, _, _, ei_sl, w = karate
    dense = torch.zeros(34, 34)
    dense[ei_sl[1], ei_sl[0]] = w  # row = receiver, column = sender
    assert torch.allclose(dense, gs.gcn_norm_dense(a), atol=1e-6)


def test_gcn_layer_equals_dense_formula(karate):
    a, _, _, ei_sl, w = karate
    torch.manual_seed(0)
    layer = gs.GCNLayer(6, 4)
    h = torch.randn(34, 6)
    dense = gs.gcn_norm_dense(a) @ h @ layer.lin.weight.T + layer.bias
    assert torch.allclose(layer(h, ei_sl, w), dense, atol=1e-5)


def test_normalisation_matches_networkx_laplacian():
    g = nx.karate_club_graph()
    a, _ = gs.karate_club()
    # networkx normalised Laplacian is I - D^{-1/2} A D^{-1/2} (no self-loops added)
    lap = torch.tensor(nx.normalized_laplacian_matrix(g, nodelist=range(34), weight=None).toarray(), dtype=torch.float32)
    d_inv_sqrt = a.sum(1).rsqrt()
    assert torch.allclose(lap, torch.eye(34) - d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :], atol=1e-5)


def test_permutation_equivariance(karate):
    a, _, _, _, _ = karate
    torch.manual_seed(0)
    h = torch.randn(34, 4)
    layer = gs.GCNLayer(4, 3)
    perm = torch.randperm(34)
    a_p = a[perm][:, perm]
    ei_p = gs.edge_index_from_adj(a_p)
    ei_p, w_p = gs.gcn_edge_weights(ei_p, 34)
    ei, w = gs.gcn_edge_weights(gs.edge_index_from_adj(a), 34)
    assert torch.allclose(layer(h, ei, w)[perm], layer(h[perm], ei_p, w_p), atol=1e-5)


def test_gcn_learns_karate_from_two_labels(karate):
    a, y, _, ei_sl, w = karate
    torch.manual_seed(0)
    x = torch.eye(34)
    model = gs.GCN([34, 8, 2])
    losses = gs.train_node_classifier(model, (x, ei_sl, w), y, torch.tensor([0, 33]), steps=200, lr=0.05)
    acc = (model(x, ei_sl, w).argmax(1) == y).float().mean().item()
    assert losses[-1] < 0.1 * losses[0]
    assert acc >= 0.9


def test_energy_decreases_and_limit(karate):
    a, _, _, _, _ = karate
    h = torch.randn(34, 3, generator=torch.Generator().manual_seed(2))
    e = [energy_after_k(a, h, k) for k in (0, 1, 2, 5, 20, 200)]
    assert all(x >= y - 1e-6 for x, y in zip(e, e[1:]))
    assert e[-1] < 1e-3 * e[0]
    a_hat = gs.gcn_norm_dense(a)
    hk = torch.linalg.matrix_power(a_hat, 500) @ h
    assert torch.allclose(hk, gs.smoothing_limit(a, h), atol=1e-4)
    assert abs(gs.dirichlet_energy(gs.smoothing_limit(a, h), a)) < 1e-4


def test_dirichlet_energy_edge_formula(karate):
    a, _, _, _, _ = karate
    h = torch.randn(34, 2, generator=torch.Generator().manual_seed(3))
    at = a + torch.eye(34)
    x = h / at.sum(1, keepdim=True).sqrt()
    diff = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    assert gs.dirichlet_energy(h, a) == pytest.approx(0.5 * (at * diff).sum().item(), rel=1e-4)


# ------------------------------------------------------------ exercise solutions

def test_path_propagation():
    a = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float32)
    assert torch.allclose(path_propagation(), gs.gcn_norm_dense(a), atol=1e-6)


def test_k_hop_reach_matches_networkx(karate):
    a, _, _, _, _ = karate
    g = nx.karate_club_graph()
    dist = dict(nx.all_pairs_shortest_path_length(g))
    for k in (1, 2, 3):
        r = k_hop_reach(a, k)
        for u in range(34):
            for v in range(34):
                assert bool(r[u, v]) == (dist[u][v] <= k)


def test_gin_sum_distinguishes_what_mean_cannot():
    # node 0 has two neighbours with feature 1; node 3 has one neighbour with feature 1
    ei = torch.tensor([[1, 2, 4], [0, 0, 3]])
    h = torch.ones(5, 1)
    mean = gs.message_passing(h, ei, aggr="mean")
    assert mean[0].item() == mean[3].item() == 1.0
    mlp = torch.nn.Identity()
    out = gin_layer(h, ei, mlp)
    assert out[0].item() == 3.0 and out[3].item() == 2.0


def test_gin_layer_is_permutation_equivariant(karate):
    a, _, ei, _, _ = karate
    torch.manual_seed(0)
    mlp = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.ReLU(), torch.nn.Linear(5, 2))
    h = torch.randn(34, 3)
    perm = torch.randperm(34)
    ei_p = gs.edge_index_from_adj(a[perm][:, perm])
    assert torch.allclose(gin_layer(h, ei, mlp, 0.3)[perm], gin_layer(h[perm], ei_p, mlp, 0.3), atol=1e-5)
