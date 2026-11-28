"""Reference solutions for the chapter 9.12 exercises.

Exercise 1 (by hand). Path graph 0 - 1 - 2. Adding self-loops gives degrees
d~ = (2, 3, 2). The propagation matrix A_hat = D~^{-1/2} (A + I) D~^{-1/2} has
entry 1/sqrt(d~_u d~_v) wherever (A + I)_uv = 1:
    A_hat = [[1/2,       1/sqrt(6), 0       ],
             [1/sqrt(6), 1/3,       1/sqrt(6)],
             [0,         1/sqrt(6), 1/2     ]]
Rows do not sum to 1 (the symmetric normalisation is not row-stochastic).
`path_propagation` builds it.

Exercise 3 (written part). After k layers, node v's output depends on exactly
the nodes within k hops of v, because each layer adds one hop. Nodes whose
distance to v is larger than k cannot influence it.

Exercise 4 (written part). Mean of the neighbour features (1, 1) and mean of
(1) are both 1, so a mean aggregator cannot tell a node with two identical
neighbours from a node with one. Sum gives 2 versus 1.

Exercise 5 (written part). Write A_hat = I - L with eigenpairs (lambda_i, v_i),
lambda_i in (-1, 1] for a connected graph with self-loops. For H = sum_i v_i c_i^T,
energy(A_hat^k H) = sum_i (1 - lambda_i) lambda_i^(2k) ||c_i||^2. Each term is
non-increasing in k because lambda_i^2 <= 1 and 1 - lambda_i >= 0, and every
term except lambda = 1 (where 1 - lambda = 0) decays to 0 since |lambda| < 1.
"""
from __future__ import annotations

import torch

from gnn_scratch import dirichlet_energy, gcn_norm_dense, message_passing


def path_propagation() -> torch.Tensor:
    """A_hat for the 3-node path graph 0 - 1 - 2, built by hand-derived formula."""
    s = 6 ** -0.5
    return torch.tensor([[0.5, s, 0.0], [s, 1 / 3, s], [0.0, s, 0.5]])


def mean_aggregate_dense(a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Mean over neighbours as a matrix product D^{-1} A H; isolated nodes give zeros."""
    deg = a.sum(1, keepdim=True).clamp(min=1)
    return (a / deg) @ h


def k_hop_reach(a: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean (n, n) matrix, True at (u, v) when v is within k hops of u (u itself included)."""
    step = (a + torch.eye(len(a), dtype=a.dtype)) > 0
    reach = torch.eye(len(a), dtype=torch.bool)
    for _ in range(k):
        reach = (reach.float() @ step.float()) > 0
    return reach


def gin_layer(h: torch.Tensor, edge_index: torch.Tensor, mlp: torch.nn.Module, eps: float = 0.0) -> torch.Tensor:
    """Graph Isomorphism Network layer: MLP((1 + eps) h_v + sum of neighbour features)."""
    return mlp((1 + eps) * h + message_passing(h, edge_index, aggr="sum"))


def energy_after_k(a: torch.Tensor, h: torch.Tensor, k: int) -> float:
    """Dirichlet energy of A_hat^k H, computed by applying A_hat k times."""
    a_hat = gcn_norm_dense(a)
    for _ in range(k):
        h = a_hat @ h
    return dirichlet_energy(h, a)
