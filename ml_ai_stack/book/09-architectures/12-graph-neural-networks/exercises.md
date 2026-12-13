# Exercises: 9.12 Graph neural networks

Solutions are in [`solutions/gnn_solutions.py`](solutions/gnn_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: Â by hand.** For the path graph 0 - 1 - 2, write the GCN propagation matrix Â = D̃^(-1/2)(A + I)D̃^(-1/2) exactly (with square roots). Do the rows sum to 1? Implement it as `path_propagation()` and check it against `gcn_norm_dense`.
2. **Easy: mean as a matrix.** Write `mean_aggregate_dense(a, h)` that computes the mean of neighbour features using a matrix product with D^(-1) A, and check it equals `message_passing(..., aggr="mean")`. What should a node with no neighbours receive?
3. **Medium: receptive field.** Write `k_hop_reach(a, k)` returning an n×n boolean matrix that is True at (u, v) when v is within k hops of u (u itself included). Check it against shortest-path lengths from NetworkX. Explain in one sentence why a k-layer GNN output at node u depends on exactly those nodes.
4. **Medium: a GIN layer.** Implement `gin_layer(h, edge_index, mlp, eps)` = MLP((1 + ε) h_v + Σ_{u in N(v)} h_u). Build a tiny graph where a mean aggregator gives the same output for two nodes but your layer does not, and check the layer is permutation equivariant.
5. **Hard: monotone smoothing.** Write `energy_after_k(a, h, k)` for the Dirichlet energy of Âᵏ H. Show it never increases with k. Hint: expand H in the eigenvectors of Â and use that every eigenvalue λ satisfies |λ| ≤ 1; the energy is Σ (1 − λ) λ^(2k) ||c||². Verify numerically on the karate graph and explain what limit it reaches.
