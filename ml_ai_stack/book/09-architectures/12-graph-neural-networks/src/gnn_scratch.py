"""Graph neural networks from scratch: message passing and GCN (chapter 9.12).

A graph with n nodes is stored two ways:
- a dense adjacency matrix A (n x n, symmetric, 0/1, no self-loops), and
- an edge index: a (2, m) integer tensor whose column (u, v) means "u sends a
  message to v". Every undirected edge appears once in each direction.
Node features are an (n, f) tensor H, one row per node.
"""
from __future__ import annotations

import networkx as nx
import torch
import torch.nn as nn


# ---------------------------------------------------------------- graph data

def karate_club() -> tuple[torch.Tensor, torch.Tensor]:
    """Zachary's karate club: unweighted adjacency (34 x 34) and faction labels (0 = Mr. Hi, 1 = Officer)."""
    g = nx.karate_club_graph()
    a = torch.tensor(nx.to_numpy_array(g, nodelist=range(34), weight=None), dtype=torch.float32)
    y = torch.tensor([0 if g.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(34)])
    return a, y


def edge_index_from_adj(a: torch.Tensor) -> torch.Tensor:
    """(2, m) tensor of directed edges (source, target) for every nonzero a[u, v]."""
    src, dst = torch.nonzero(a, as_tuple=True)
    return torch.stack([src, dst])


def gcn_norm_dense(a: torch.Tensor) -> torch.Tensor:
    """Kipf and Welling's propagation matrix D~^{-1/2} (A + I) D~^{-1/2}."""
    a_tilde = a + torch.eye(len(a), dtype=a.dtype)
    d_inv_sqrt = a_tilde.sum(1).rsqrt()
    return d_inv_sqrt[:, None] * a_tilde * d_inv_sqrt[None, :]


def gcn_edge_weights(edge_index: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Add self-loops to an edge index and return (edge_index, weights 1/sqrt(d~_u d~_v))."""
    loops = torch.arange(n).repeat(2, 1)
    ei = torch.cat([edge_index, loops], dim=1)
    deg = torch.zeros(n).index_add_(0, ei[1], torch.ones(ei.shape[1]))
    w = (deg[ei[0]] * deg[ei[1]]).rsqrt()
    return ei, w


# ---------------------------------------------------------------- message passing

def message_passing(h: torch.Tensor, edge_index: torch.Tensor, weight: torch.Tensor | None = None,
                    aggr: str = "sum") -> torch.Tensor:
    """out[v] = AGG over edges (u -> v) of weight_uv * h[u]. aggr is 'sum', 'mean' or 'max'.

    Nodes with no incoming edge get zeros.
    """
    src, dst = edge_index
    msg = h[src] if weight is None else weight[:, None] * h[src]
    n = h.shape[0]
    if aggr in ("sum", "mean"):
        out = torch.zeros(n, h.shape[1], dtype=h.dtype).index_add_(0, dst, msg)
        if aggr == "mean":
            count = torch.zeros(n, dtype=h.dtype).index_add_(0, dst, torch.ones(len(dst), dtype=h.dtype))
            out = out / count.clamp(min=1)[:, None]
        return out
    if aggr == "max":
        out = torch.full((n, h.shape[1]), float("-inf"), dtype=h.dtype)
        out = out.scatter_reduce(0, dst[:, None].expand_as(msg), msg, reduce="amax")
        return torch.where(torch.isinf(out), torch.zeros_like(out), out)
    raise ValueError(f"unknown aggregation {aggr!r}")


class GCNLayer(nn.Module):
    """One graph convolution: H' = A_hat H W + b, computed by message passing on the edge list."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return message_passing(self.lin(h), edge_index, weight) + self.bias


class GCN(nn.Module):
    """A stack of GCN layers with ReLU (and optional dropout) between them."""

    def __init__(self, dims: list[int], dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList(GCNLayer(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = nn.functional.dropout(h, self.dropout, self.training)
            h = layer(h, edge_index, weight)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
        return h


def train_node_classifier(model: nn.Module, inputs: tuple, y: torch.Tensor, train_idx: torch.Tensor,
                          steps: int = 200, lr: float = 0.01, weight_decay: float = 5e-4) -> list[float]:
    """Full-batch training with cross-entropy on the labelled nodes only.

    `inputs` is the tuple passed to the model, e.g. (x, edge_index, weight) for a GCN.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []
    model.train()
    for _ in range(steps):
        logits = model(*inputs)
        loss = nn.functional.cross_entropy(logits[train_idx], y[train_idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


# ---------------------------------------------------------------- smoothing

def dirichlet_energy(h: torch.Tensor, a: torch.Tensor) -> float:
    """tr(H^T (I - A_hat) H): how much normalised features differ across edges (self-loops included).

    Equals 1/2 sum_{u,v} A~_uv || h_u / sqrt(d~_u) - h_v / sqrt(d~_v) ||^2.
    """
    lap = torch.eye(len(a), dtype=h.dtype) - gcn_norm_dense(a).to(h.dtype)
    return torch.trace(h.T @ lap @ h).item()


def smoothing_limit(a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """lim_k A_hat^k H for a connected graph: projection onto u = sqrt(d~) / ||sqrt(d~)||."""
    d = (a + torch.eye(len(a), dtype=a.dtype)).sum(1).to(h.dtype)
    u = d.sqrt() / d.sqrt().norm()
    return u[:, None] * (u @ h)[None, :]
