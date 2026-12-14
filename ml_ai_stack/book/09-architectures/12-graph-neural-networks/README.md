# 9.12 Graph neural networks

> Track: **Deep** · Time: ~80 min · Prerequisites: [9.4 Attention](../04-attention/README.md), [8.3 Backpropagation by hand](../../08-deep-learning-core/03-backpropagation-by-hand/README.md), [2.3 Matrices and linear maps](../../02-math-foundations/03-matrices-and-linear-maps/README.md), [2.7 Eigenvalues and eigenvectors](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: write message passing on an edge list, build a graph convolutional layer and prove it equals the dense matrix formula Â H W, train it to label the karate-club graph from two labelled nodes, and explain why stacking many layers over-smooths and why sum aggregation is more expressive than mean.

**Origin.** Neural networks for graph-structured data were first formulated by Gori, Monfardini and Scarselli (2005) and developed in Scarselli et al. (2009). The convolutional form used today comes from Kipf and Welling (2017), who simplified a spectral method into a one-line propagation rule. Gilmer et al. (2017) unified many variants as "message passing neural networks"; Hamilton et al. (2017, GraphSAGE), Veličković et al. (2018, graph attention) and Xu et al. (2019, GIN) are the other models you meet most often.

## Why this matters

Images are grids and text is a sequence, but molecules, road maps, citation networks, social networks and knowledge bases are graphs: a set of things with pairwise relations and no natural order. A convolution needs a grid and an RNN needs a sequence, so neither applies. A graph neural network (GNN) is the layer that does: it lets every node update its features from its neighbours' features, in a way that does not depend on how you happened to number the nodes. If you skip the details, the first time a GNN gets worse as you make it deeper, or cannot tell two obviously different graphs apart, you will not know why.

## Intuition

Take the karate-club network: 34 people, an edge when two of them interacted outside class. The club split into two factions. Suppose you know the faction of only two people, the instructor (node 0) and the administrator (node 33), and the people themselves carry no features beyond their identity. Can you label the other 32?

The answer a GNN gives is the answer a person would: your faction is probably your friends' faction. A GNN layer makes that precise. Every node sends its current feature vector to its neighbours; every node averages (or sums) what it receives, mixes it with its own, and applies a learned linear map and a nonlinearity. After one layer a node knows about its neighbours, after two layers about neighbours of neighbours, after k layers about everything within k hops.

```mermaid
flowchart LR
    A((a)) -->|h_a| V((v))
    B((b)) -->|h_b| V
    C((c)) -->|h_c| V
    V --> N["h_v' = f(h_v, aggregate of h_a, h_b, h_c)"]
```

Two requirements shape everything that follows. The result must not depend on node numbering (renumbering the nodes should only renumber the outputs), and the same weights must work on a node with 2 neighbours and a node with 50.

## The idea, precisely

A graph has n nodes, an adjacency matrix A in {0,1}^(n×n) (symmetric here, no self-loops), and a feature matrix H in R^(n×f) whose row h_v is the feature vector of node v. N(v) is the set of neighbours of v and d_v = |N(v)| its degree.

**Message passing** (Gilmer et al. 2017). One layer computes, for every node v,

```text
m_v  = AGG over u in N(v) of  message(h_u, h_v)
h_v' = update(h_v, m_v)
```

AGG must be unchanged by reordering its inputs: sum, mean and max qualify. That single property makes the layer permutation equivariant: if you renumber the nodes with a permutation P, the output rows are permuted the same way (we test this below).

**The GCN layer** (Kipf and Welling 2017). Add a self-loop to every node, Ã = A + I, let d̃_v = 1 + d_v be the new degrees and D̃ the diagonal matrix of d̃. Define

```text
Â = D̃^(-1/2) Ã D̃^(-1/2),    so  Â_uv = 1 / sqrt(d̃_u d̃_v)  if u = v or u ~ v, else 0
H' = σ(Â H W + b)
```

W in R^(f×f') is the learned weight matrix and σ a nonlinearity such as ReLU. Read it node by node:

```text
h_v' = σ( Σ over u in N(v) ∪ {v}  (1 / sqrt(d̃_u d̃_v))  W^T h_u  +  b )
```

Each neighbour's message is its transformed feature scaled by 1/sqrt(d̃_u d̃_v). The scaling matters: with a plain sum, high-degree nodes would produce huge features. Dividing by both degrees (not just the receiver's) keeps Â symmetric, which gives it real eigenvalues, used below.

Kipf and Welling reached this rule from spectral graph theory. A filter on the normalized Laplacian L = I − D^(-1/2) A D^(-1/2), truncated to first order in a Chebyshev expansion, becomes θ (I + D^(-1/2) A D^(-1/2)) x. That matrix has eigenvalues in [0, 2], and repeated application could blow up or vanish, so they replaced it with Â, the "renormalization trick": adding self-loops before normalizing. You do not need the spectral derivation to use the layer; the node-by-node reading above is the whole algorithm.

**Why it smooths.** The Dirichlet energy of features H on the self-looped graph is

```text
E(H) = tr(Hᵀ (I − Â) H) = ½ Σ_{u,v} Ã_uv || h_u / sqrt(d̃_u) − h_v / sqrt(d̃_v) ||²
```

It is zero only when degree-normalized features agree across every edge. Â has largest eigenvalue 1, with eigenvector proportional to sqrt(d̃); on a connected graph every other eigenvalue lies in (−1, 1), because the self-loops rule out the eigenvalue −1. So Âᵏ H converges to the projection of H onto that one direction: every node's feature becomes a scalar multiple of one vector, and the information that distinguished nodes is gone. This is **over-smoothing**, and it is why GCNs for node tasks are usually only 2 to 4 layers deep.

**Expressiveness.** Mean and max aggregation lose the *count* of neighbours with identical features, sum keeps it. Xu et al. (2019) showed that message-passing GNNs can distinguish at most the graphs that the 1-dimensional Weisfeiler-Leman colour-refinement test distinguishes, and that a sum-aggregation layer with an injective update (the GIN layer, `MLP((1 + ε) h_v + Σ h_u)`) reaches that limit.

**Attention on graphs** (Veličković et al. 2018). Instead of fixed weights 1/sqrt(d̃_u d̃_v), a graph attention layer computes a score e_uv = LeakyReLU(aᵀ [W h_u ‖ W h_v]) for each edge, a softmax of the scores over the neighbours of v gives weights α_uv, and h_v' = σ(Σ_u α_uv W h_u). This is the attention of [9.4](../04-attention/README.md) restricted to the edges of the graph.

## Build it

The same code lives in [`src/gnn_scratch.py`](src/gnn_scratch.py); we write the core inline.

### Step 1: a graph as an edge list

We keep two views of the graph: the dense adjacency matrix, used as ground truth, and an **edge index**, a 2×m tensor whose column (u, v) means "u sends to v". Every undirected edge appears twice.

```python
import networkx as nx
import torch

import gnn_scratch as gs

torch.manual_seed(0)
a, y = gs.karate_club()              # (34, 34) adjacency, faction labels
n = len(a)
edge_index = gs.edge_index_from_adj(a)
print("nodes", n, "| undirected edges", int(a.sum().item() // 2), "| edge_index shape", tuple(edge_index.shape))
print("faction sizes", torch.bincount(y).tolist())
print("degree of node 0 and 33:", int(a[0].sum()), int(a[33].sum()))
```

Expected output:

```text
nodes 34 | undirected edges 78 | edge_index shape (2, 156)
faction sizes [17, 17]
degree of node 0 and 33: 16 17
```

### Step 2: message passing with an edge list

For every edge (u, v), take h[u]; add it into row v. `index_add_` does exactly that scatter-add. Summing over incoming edges is the matrix product A H, and we check it.

```python
def propagate(h, edge_index, weight=None):
    """out[v] = sum over edges (u -> v) of weight * h[u]."""
    src, dst = edge_index
    msg = h[src] if weight is None else weight[:, None] * h[src]
    return torch.zeros_like(h).index_add_(0, dst, msg)

h = torch.randn(n, 4)
print("sum aggregation equals A @ H:", torch.allclose(propagate(h, edge_index), a @ h, atol=1e-6))
```

Expected output:

```text
sum aggregation equals A @ H: True
```

The cost is one pass over the m edges, O(m·f), instead of the O(n²·f) of the dense product. For a social network with a million nodes and a hundred friends each, that is the difference between possible and impossible; the dense matrix would not fit in memory.

### Step 3: the normalization Â

First by hand on the path 0 - 1 - 2. With self-loops the degrees are (2, 3, 2), so Â_00 = 1/2, Â_01 = 1/sqrt(6), Â_11 = 1/3. Then the same thing on the karate graph, and its eigenvalues.

```python
path = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float32)
print(gs.gcn_norm_dense(path))

a_hat = gs.gcn_norm_dense(a)
eig = torch.linalg.eigvalsh(a_hat)
print("largest 3 eigenvalues:", [round(v, 4) for v in eig[-3:].tolist()], "| smallest:", round(eig[0].item(), 4))

edge_index_sl, w = gs.gcn_edge_weights(edge_index, n)      # add self-loops, weights 1/sqrt(d_u d_v)
print("edges with self-loops:", edge_index_sl.shape[1], "= 156 + 34")
```

Expected output:

```text
tensor([[0.5000, 0.4082, 0.0000],
        [0.4082, 0.3333, 0.4082],
        [0.0000, 0.4082, 0.5000]])
largest 3 eigenvalues: [0.7741, 0.8961, 1.0] | smallest: -0.4201
edges with self-loops: 190 = 156 + 34
```

The top eigenvalue is exactly 1 and the others are strictly inside (−1, 1), as claimed.

### Step 4: a GCN layer equals Â H W

Now the layer: transform every node with W first (a dense matmul, cost n·f·f'), then propagate along the edges with the weights from step 3. Compare with the formula.

```python
class GCNLayer(torch.nn.Module):
    def __init__(self, f_in, f_out):
        super().__init__()
        self.lin = torch.nn.Linear(f_in, f_out, bias=False)
        self.bias = torch.nn.Parameter(torch.zeros(f_out))

    def forward(self, h, edge_index, weight):
        return propagate(self.lin(h), edge_index, weight) + self.bias

layer = GCNLayer(6, 3)
with torch.no_grad():
    layer.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
h = torch.randn(n, 6)
dense = a_hat @ h @ layer.lin.weight.T + layer.bias        # Â H W + b, W = weight.T in PyTorch's convention
print("edge-list layer equals dense formula:", torch.allclose(layer(h, edge_index_sl, w), dense, atol=1e-5))

# renumbering the nodes only renumbers the output rows
perm = torch.randperm(n)
ei_p, w_p = gs.gcn_edge_weights(gs.edge_index_from_adj(a[perm][:, perm]), n)
print("permutation equivariant:", torch.allclose(layer(h, edge_index_sl, w)[perm], layer(h[perm], ei_p, w_p), atol=1e-5))
```

Expected output:

```text
edge-list layer equals dense formula: True
permutation equivariant: True
```

### Step 5: classify the karate club from two labels

Node features are one-hot identities (`torch.eye(34)`), so the model can only learn from the structure. We train a 2-layer GCN, 34 → 8 → 2, with the cross-entropy computed on nodes 0 and 33 only, and evaluate on all 34. This is **semi-supervised** learning: the unlabelled nodes take part in the forward pass, because messages flow through them, but not in the loss.

```python
x = torch.eye(n)
train_idx = torch.tensor([0, 33])
torch.manual_seed(0)
model = gs.GCN([n, 8, 2])
losses = gs.train_node_classifier(model, (x, edge_index_sl, w), y, train_idx, steps=200, lr=0.05)
pred = model(x, edge_index_sl, w).argmax(1)
print(f"loss {losses[0]:.3f} -> {losses[-1]:.4f}")
print(f"accuracy on all 34 nodes: {(pred == y).float().mean():.3f}   wrong nodes: {(pred != y).nonzero().flatten().tolist()}")

# the same network without the graph: an MLP sees only each node's own one-hot row
torch.manual_seed(0)
mlp = torch.nn.Sequential(torch.nn.Linear(n, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
gs.train_node_classifier(mlp, (x,), y, train_idx, steps=200, lr=0.05)
print(f"MLP accuracy on all 34 nodes: {(mlp(x).argmax(1) == y).float().mean():.3f}")
```

Expected output:

```text
loss 0.697 -> 0.0017
accuracy on all 34 nodes: 0.971   wrong nodes: [8]
MLP accuracy on all 34 nodes: 0.529
```

One wrong node out of 34 from two labels. Node 8 is the usual casualty: it has neighbours in both factions, so the structure alone is ambiguous. The MLP is near chance: with identity features, an unlabelled node's input is a one-hot vector that the training never touched, so the MLP has nothing to generalize from. The graph is the only reason the GCN works. Results vary a little with the seed (five other seeds we tried gave between 0.94 and 1.0 on this graph).

### Step 6: over-smoothing

Apply Â repeatedly to random features and measure the Dirichlet energy, then compare to the closed-form limit from [The idea, precisely](#the-idea-precisely).

```python
h0 = torch.randn(n, 3, generator=torch.Generator().manual_seed(2))
hk = h0
print("k   energy")
for k in range(0, 51):
    if k in (0, 1, 2, 5, 10, 20, 50):
        print(f"{k:<3} {gs.dirichlet_energy(hk, a):.4f}")
    hk = a_hat @ hk

limit = gs.smoothing_limit(a, h0)
print("Â^500 H matches the closed-form limit:", (torch.linalg.matrix_power(a_hat, 500) @ h0 - limit).abs().max().item() < 1e-4)
print("rows of the limit are proportional to sqrt(degree + 1):", torch.allclose(limit[:, 0] / limit[0, 0], (a.sum(1) + 1).sqrt() / (a[0].sum() + 1).sqrt(), atol=1e-4))
```

Expected output:

```text
k   energy
0   80.5107
1   6.9941
2   1.6218
5   0.2657
10  0.0676
20  0.0072
50  0.0000
Â^500 H matches the closed-form limit: True
rows of the limit are proportional to sqrt(degree + 1): True
```

After 50 smoothing steps the energy is below 10⁻⁴: all 34 nodes carry the same feature direction, scaled by sqrt(d̃). No later layer can tell them apart by structure. Real GNNs add residual connections, normalization or skip links to fight this, but those are remedies beyond what this chapter covers.

### Step 7: sum, mean and max see different things

Node A has two neighbours and node B has one, and all their neighbours have the same feature, 1.

```python
ei = torch.tensor([[1, 2, 4], [0, 0, 3]])        # 1->0, 2->0 and 4->3
ones = torch.ones(5, 1)
for aggr in ("sum", "mean", "max"):
    out = gs.message_passing(ones, ei, aggr=aggr)
    print(f"{aggr:<5} node 0 (two neighbours): {out[0].item():.0f}   node 3 (one neighbour): {out[3].item():.0f}")
```

Expected output:

```text
sum   node 0 (two neighbours): 2   node 3 (one neighbour): 1
mean  node 0 (two neighbours): 1   node 3 (one neighbour): 1
max   node 0 (two neighbours): 1   node 3 (one neighbour): 1
```

Only sum separates them. That is the whole content of the GIN argument at its smallest scale. The price: sums grow with degree, so features can become large without normalization; mean and max trade away counting for scale invariance.

## Use it

The libraries for graph learning (PyTorch Geometric, DGL) are not installed here, and are not needed: their `GCNConv` is the layer you just wrote, with sparse kernels and batching of many graphs. What we can compare against are two standard tools. NetworkX computes the normalized Laplacian; PyTorch has sparse matrices.

```python
g = nx.karate_club_graph()
lap = torch.tensor(nx.normalized_laplacian_matrix(g, nodelist=range(n), weight=None).toarray(), dtype=torch.float32)
d_inv_sqrt = a.sum(1).rsqrt()
print("networkx Laplacian = I - D^-1/2 A D^-1/2:", torch.allclose(lap, torch.eye(n) - d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :], atol=1e-5))

sparse_a_hat = torch.sparse_coo_tensor(edge_index_sl, w, (n, n)).coalesce()   # (row = sender, col = receiver)
via_sparse = torch.sparse.mm(sparse_a_hat.t(), h)
print("torch.sparse Â H equals dense Â H:", torch.allclose(via_sparse, a_hat @ h, atol=1e-5))
```

Expected output:

```text
networkx Laplacian = I - D^-1/2 A D^-1/2: True
torch.sparse Â H equals dense Â H: True
```

(Â is symmetric, so the transpose only matters for directed graphs: messages travel from the sender in row u to the receiver in column v, hence `.t()`.)

On large graphs, nobody feeds the whole graph to one layer. Mini-batch methods such as GraphSAGE sample a fixed number of neighbours per node per layer, because the k-hop neighbourhood of a node can be a large fraction of the graph after a few hops.

## Common mistakes

- **Forgetting self-loops.** Without Ã = A + I, a node's own features never reach its output (the layer is only a function of neighbours). Check that the diagonal of your propagation matrix is nonzero.
- **Normalizing by the wrong axis.** Dividing by the receiver's degree only gives a row-stochastic mean, which is a different (valid) layer, not Kipf and Welling's. Mixing the two silently changes the model; test against the dense matrix.
- **Going deep because deep worked elsewhere.** Accuracy of plain GCNs on node classification typically drops beyond a few layers; Step 6 shows the mechanism. Treat depth as a hyperparameter and start at 2.
- **Computing the loss on unlabelled nodes, or leaking labels.** Index the logits by the training nodes before the loss. Evaluating on the nodes whose labels you trained on tells you nothing.
- **Edge direction.** In an edge index (u, v) means u sends to v. For undirected graphs both directions must be present, otherwise information flows one way only.
- **Assuming a GNN can tell any two graphs apart.** Two nodes with the same colour-refinement history get identical embeddings no matter how you train; a regular graph with all-equal features gives every node the same output.

## Summary

- A GNN layer lets each node aggregate its neighbours' features with an order-independent function (sum, mean, max), then update; the layer is permutation equivariant.
- The GCN layer is H' = σ(Â H W + b) with Â = D̃^(-1/2)(A + I)D̃^(-1/2); implemented on an edge list it costs O(m f), and it equals the dense formula exactly.
- k layers see k hops, so on the karate club two labels are enough to propagate faction information; with identity features and no graph the same network is at chance.
- Repeated application of Â drives features to a single direction (over-smoothing); the Dirichlet energy falls monotonically to 0 on a connected graph.
- Sum aggregation counts neighbours, mean and max do not; message-passing GNNs are bounded by the 1-WL test, and GIN reaches that bound.
- Attention on graphs replaces the fixed weights with learned, softmax-normalized weights over neighbours.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

1. Gori, M., Monfardini, G., Scarselli, F. (2005). A new model for learning in graph domains. Proc. IJCNN 2005.
2. Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., Monfardini, G. (2009). The graph neural network model. IEEE Transactions on Neural Networks 20(1), 61-80.
3. Kipf, T. N., Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR 2017. arXiv:1609.02907.
4. Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., Dahl, G. E. (2017). Neural message passing for quantum chemistry. ICML 2017. arXiv:1704.01212.
5. Hamilton, W. L., Ying, R., Leskovec, J. (2017). Inductive representation learning on large graphs. NeurIPS 2017. arXiv:1706.02216.
6. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. (2018). Graph attention networks. ICLR 2018. arXiv:1710.10903.
7. Xu, K., Hu, W., Leskovec, J., Jegelka, S. (2019). How powerful are graph neural networks? ICLR 2019. arXiv:1810.00826.
8. Zachary, W. W. (1977). An information flow model for conflict and fission in small groups. Journal of Anthropological Research 33(4), 452-473.
