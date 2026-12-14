# 6.16 Manifold learning: t-SNE and UMAP

> Track: **Deep** · Time: ~75 min · Prerequisites: [6.15 Principal component analysis](../15-pca/README.md), [3.14 Information theory: entropy, cross-entropy, KL](../../03-probability-and-statistics/14-information-theory/README.md), [2.15 Optimization and gradient descent](../../02-math-foundations/15-gradient-descent/README.md)
>
> You will be able to: explain the manifold hypothesis, implement classical MDS, Isomap and exact t-SNE (perplexity calibration, Student-t similarities, KL gradient, early exaggeration) and match scikit-learn, describe how UMAP differs, and read a t-SNE or UMAP plot without over-interpreting it.

**Origin.** Hinton and Roweis introduced stochastic neighbor embedding (SNE) in 2002; van der Maaten and Hinton replaced its Gaussian output kernel with a heavy-tailed Student-t in t-SNE (2008), and van der Maaten made it scale with Barnes-Hut approximations in 2014. UMAP was introduced by McInnes, Healy and Melville in 2018. The older distance-preserving methods are classical multidimensional scaling (Torgerson 1952) and Isomap (Tenenbaum, de Silva and Langford 2000, *Science*), which replaced straight-line distances with distances measured along the data ([references](#references)).

## Why this matters

You will see t-SNE and UMAP plots everywhere: single-cell biology, word and image embeddings, the hidden layers of neural networks. They are the best tools we have for *looking* at high-dimensional data, and they routinely mislead people. Cluster sizes in these plots carry no meaning, distances between clusters carry little, and the picture changes with the perplexity and the random seed. If you know what objective the method optimizes, you know which features of the plot to trust (who is next to whom) and which to ignore.

## Intuition

The **manifold hypothesis** says that high-dimensional real data (images, sounds, sentences) lie near a much lower-dimensional curved surface, a manifold. The 64 pixels of a handwritten "3" can vary in many ways, but realistic 3s vary along a few: slant, thickness, size.

PCA (chapter 6.15) finds the best flat plane through the data. If the surface is curved, like a rolled-up sheet of paper, a flat projection lays distant parts of the sheet on top of each other. Nonlinear methods instead try to keep **neighbours** together: two points that are close on the sheet should be close in the picture, even if the sheet has to be stretched or torn to lay it flat.

t-SNE does this with probabilities:

1. In the original space, turn distances into "how likely is j to be i's neighbour" probabilities, using a Gaussian around each point whose width adapts to the local density.
2. In a 2D picture, define similar probabilities with a heavier-tailed bell curve.
3. Move the 2D points until the two sets of probabilities match, as measured by the KL divergence.

Because only neighbour probabilities are matched, local structure is preserved and global geometry is largely given up.

Isomap makes a different trade. It keeps the idea of preserving distances but measures them along the surface: walk from neighbour to neighbour and add up the steps. Then it finds the flat picture whose straight-line distances best match those walking distances.

## The idea, precisely

### Older relatives: classical MDS and Isomap

**Classical multidimensional scaling (MDS)** starts from a matrix of squared distances D²ᵢⱼ and finds coordinates that reproduce them. If the distances come from centered points x₁..xₙ, then D²ᵢⱼ = ‖xᵢ‖² + ‖xⱼ‖² − 2 xᵢ·xⱼ. Double centering removes the first two terms: with J = I − 11ᵀ/n,

```text
B = −½ J D² J     has entries  B_ij = x_i · x_j   (the Gram matrix of the centered points)
```

The top k eigenvectors of B, each scaled by the square root of its eigenvalue, are coordinates whose distances best match D (Torgerson 1952). For Euclidean distances this is **exactly PCA** ([6.15](../15-pca/README.md)): B = X Xᵀ has the same nonzero eigenvalues as XᵀX, and the scaled eigenvectors are the PCA scores. Classical MDS is therefore only a new method when D is not the plain Euclidean distance. (Metric MDS, which scikit-learn's `MDS` implements, instead minimizes the "stress" Σ (dᵢⱼ − ‖yᵢ − yⱼ‖)² by iterative majorization, SMACOF; it can handle any dissimilarity matrix but has local minima.)

**Isomap** uses that freedom ([Tenenbaum et al. 2000](#references)):

1. Build a graph that connects each point to its k nearest neighbours, with the Euclidean distance as edge length.
2. Replace every pairwise distance by the length of the **shortest path** through the graph, an estimate of the **geodesic** distance along the manifold.
3. Run classical MDS on the squared geodesic distances.

On a rolled-up sheet, two points on neighbouring layers of the roll are close in a straight line but far apart along the sheet; the graph path must unroll the sheet to get from one to the other, so Isomap recovers the flat sheet. The choice of k is delicate. If k is too small the graph falls apart into pieces and some distances are infinite; if k is too large, an edge can jump across the gap between two layers (a "short circuit") and the unrolling fails. All-pairs shortest paths cost O(n³) with Floyd-Warshall (roughly O(n²(k + log n)) with Dijkstra from every point on a sparse graph) and the eigendecomposition is O(n³) as well, so Isomap is for thousands of points, not millions.

### High-dimensional similarities and perplexity

For points x₁..xₙ, the conditional probability that i picks j as a neighbour is

```text
p_{j|i} = exp(-‖x_i - x_j‖² / 2σ_i²) / Σ_{k≠i} exp(-‖x_i - x_k‖² / 2σ_i²),     p_{i|i} = 0
```

Each σᵢ is chosen so that the distribution p_{·|i} has a fixed **perplexity**, exp(H(Pᵢ)), where H(Pᵢ) = −Σⱼ p_{j|i} log p_{j|i} is its entropy in nats. Perplexity is a smooth "effective number of neighbours": a uniform distribution over k points has perplexity k. Points in dense regions get small σᵢ, points in sparse regions large σᵢ, so every point has about the same number of effective neighbours. σᵢ is found by bisection, because the entropy increases monotonically with σᵢ. Typical perplexities are 5 to 50.

The conditional probabilities are symmetrized into a joint distribution:

```text
p_ij = (p_{j|i} + p_{i|j}) / (2n)          Σ_{i≠j} p_ij = 1
```

which guarantees that every point, even an outlier, gets total probability at least 1/(2n).

### Low-dimensional similarities: why Student-t

In the embedding y₁..yₙ (usually 2D), t-SNE uses a Student-t distribution with one degree of freedom (a Cauchy kernel):

```text
q_ij = (1 + ‖y_i - y_j‖²)⁻¹ / Σ_{k≠l} (1 + ‖y_k - y_l‖²)⁻¹
```

The reason is the **crowding problem**. In 10 dimensions a point can have many neighbours all at the same moderate distance; in 2D there is not enough room to place them all equally far. With a Gaussian in 2D (the original SNE) moderately distant points get squashed together. The Cauchy kernel's heavy tail lets moderate distances in the data become large distances in the map, which separates clusters cleanly.

### Objective and gradient

t-SNE minimizes the Kullback-Leibler divergence (chapter 3.14)

```text
C = KL(P ‖ Q) = Σ_{i≠j} p_ij log(p_ij / q_ij)
```

KL is asymmetric in a useful way: a pair with large p_ij (true neighbours) but small q_ij (placed far apart) costs a lot, while a pair placed close together without being true neighbours costs little. So the map works hardest to keep neighbours together. The gradient has a simple form ([van der Maaten and Hinton 2008](#references), Appendix A):

```text
∂C/∂y_i = 4 Σ_j (p_ij - q_ij) (y_i - y_j) (1 + ‖y_i - y_j‖²)⁻¹
```

Read it as springs: if j is a closer neighbour in the data than in the map (p_ij > q_ij), it pulls i toward it; otherwise it pushes i away.

### Optimization tricks

The objective is non-convex, so the result depends on the start and the schedule. The recipe scikit-learn uses (from [van der Maaten 2014](#references); the 2008 paper used a factor 4 for 50 iterations and a learning rate of 100):

- Start from tiny random positions (or from PCA, scikit-learn's default since version 1.2).
- **Early exaggeration**: multiply all p_ij by 12 for the first 250 iterations. Attractions dominate, clusters form tight groups and move freely past each other.
- Momentum 0.5, then 0.8, and per-coordinate adaptive gains (increase a coordinate's step when the gradient changes sign relative to the last update, shrink it otherwise).
- A learning rate of max(n/(4·12), 50), scikit-learn's `learning_rate="auto"` (50 for our 500 digits).

Exact t-SNE costs O(n²) per iteration. The Barnes-Hut variant (scikit-learn's default `method="barnes_hut"`) approximates the repulsive forces with a quadtree in O(n log n) ([van der Maaten 2014](#references)).

### UMAP in brief

UMAP (Uniform Manifold Approximation and Projection) has the same goal and a similar shape, with different choices ([McInnes et al. 2018](#references)):

- **Graph.** Build a k-nearest-neighbour graph (`n_neighbors`, default 15). For point i, let ρᵢ be the distance to its nearest neighbour; edge weights are exp(−(d_ij − ρᵢ)/σᵢ), with σᵢ set so the weights sum to log₂ k. Subtracting ρᵢ guarantees each point is fully connected to its nearest neighbour.
- **Symmetrize** with a fuzzy union, w_ij = a + b − a·b, where a and b are the two directed weights.
- **Embedding similarity** 1/(1 + α‖yᵢ − yⱼ‖^(2β)), with α, β fitted from `min_dist`, which controls how tightly points may pack.
- **Loss**: a fuzzy cross-entropy with an attractive term for edges and a repulsive term for non-edges, optimized by stochastic gradient descent with negative sampling (it never needs the full n × n matrix).
- **Initialization** from a spectral embedding of the graph, which tends to keep more of the global layout than a random start.

In practice UMAP is faster on large datasets, can embed new points with `transform`, and often (not always) preserves more global structure. Its plots need the same caution as t-SNE's.

## Build it

The code is in [`src/tsne_scratch.py`](src/tsne_scratch.py) (t-SNE and a neighbourhood score) and [`src/isomap_scratch.py`](src/isomap_scratch.py) (classical MDS, k-nearest-neighbour graph, Floyd-Warshall, Isomap).

### Step 1: perplexity sets a per-point bandwidth

The first code block pins the math libraries to one thread; it has to run before NumPy is imported, so restart the notebook kernel if you imported NumPy earlier. t-SNE adds up many floating-point terms, and the order of a multithreaded sum depends on the number of threads, so on a multi-core machine the last digits (and, for an unstable optimizer, sometimes the second digit) would differ from the output shown.

Eight 1D points: a tight group at 0, 0.1, 0.2, 0.3 and a loose group at 10, 13, 16, 19. With the same perplexity, the bisection should give the tight group a much smaller σ.

```python
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"  # must come before NumPy and scikit-learn are imported

import numpy as np
from tsne_scratch import sq_dists, conditional_probabilities

x = np.array([0.0, 0.1, 0.2, 0.3, 10.0, 13.0, 16.0, 19.0])[:, None]
P, sigma = conditional_probabilities(sq_dists(x), perplexity=2.0, return_sigma=True)
for i in range(len(x)):
    p = P[i][P[i] > 0]
    print(f"x = {x[i, 0]:4}: sigma {sigma[i]:5.3f}, perplexity {np.exp(-np.sum(p * np.log(p))):.4f}")
print("row of x = 0.0:", P[0].round(3))
print("row of x = 10.0:", P[4].round(3))
```

Expected output:

```text
x =  0.0: sigma 0.116, perplexity 2.0000
x =  0.1: sigma 0.031, perplexity 2.0000
x =  0.2: sigma 0.031, perplexity 2.0000
x =  0.3: sigma 0.116, perplexity 2.0000
x = 10.0: sigma 3.024, perplexity 2.0000
x = 13.0: sigma 0.707, perplexity 2.0000
x = 16.0: sigma 0.707, perplexity 2.0000
x = 19.0: sigma 3.467, perplexity 2.0000
row of x = 0.0: [0.    0.727 0.236 0.036 0.    0.    0.    0.   ]
row of x = 10.0: [0.005 0.006 0.007 0.007 0.    0.781 0.178 0.015]
```

Every row has perplexity 2, about two effective neighbours, but the bandwidths differ by more than an order of magnitude: σ is about 0.03 to 0.12 where points are 0.1 apart and 0.7 to 3.5 where they are 3 apart. The bandwidth adapted to the local density. (The innermost points of each group, which have two close neighbours on either side, get the smallest σ.)

### Step 2: check the gradient

```python
from tsne_scratch import joint_probabilities, kl_divergence, kl_gradient

rng = np.random.default_rng(0)
Xs = rng.normal(size=(30, 5))
Ps = joint_probabilities(Xs, perplexity=5.0)
Ys = rng.normal(size=(30, 2))
g = kl_gradient(Ps, Ys)
eps, num = 1e-6, np.zeros_like(Ys)
for i in range(Ys.shape[0]):
    for d in range(2):
        Yp, Ym = Ys.copy(), Ys.copy()
        Yp[i, d] += eps
        Ym[i, d] -= eps
        num[i, d] = (kl_divergence(Ps, Yp) - kl_divergence(Ps, Ym)) / (2 * eps)
print(f"P sums to {Ps.sum():.6f}, symmetric: {np.allclose(Ps, Ps.T)}")
print("analytic gradient matches finite differences (max error < 1e-6):", bool(np.abs(g - num).max() < 1e-6))
```

Expected output:

```text
P sums to 1.000000, symmetric: True
analytic gradient matches finite differences (max error < 1e-6): True
```

### Step 3: embed handwritten digits

500 random digits (64 pixels each). We compare t-SNE with a 2D PCA projection using the fraction of each point's 10 nearest neighbours in pixel space that are still among its 10 nearest neighbours in 2D.

```python
from sklearn.datasets import load_digits
from tsne_scratch import tsne, knn_preservation, pca_2d

Xd, yd = load_digits(return_X_y=True)
idx = np.random.default_rng(0).choice(len(Xd), 500, replace=False)
Xd, yd = Xd[idx], yd[idx]

Y_ours, kl_ours = tsne(Xd, perplexity=30, n_iter=1000, seed=0)
Y_pca = pca_2d(Xd)
print(f"t-SNE final KL: {kl_ours:.4f}")
print(f"10-NN preserved, t-SNE: {knn_preservation(Xd, Y_ours, 10):.3f}")
print(f"10-NN preserved, PCA:   {knn_preservation(Xd, Y_pca, 10):.3f}")
```

Expected output:

```text
t-SNE final KL: 0.4498
10-NN preserved, t-SNE: 0.664
10-NN preserved, PCA:   0.243
```

t-SNE keeps two thirds of every point's neighbourhood in just two dimensions; the best flat projection keeps a quarter. (`pca_2d` in `src/tsne_scratch.py` is a three-line SVD projection, the same as `PCA(n_components=2)` up to the signs of the axes.)

How well do the ten digit classes separate? A simple check: classify each point by its nearest neighbour in the 2D map.

```python
def one_nn_accuracy(Y, labels):
    D = sq_dists(Y)
    np.fill_diagonal(D, np.inf)
    return float(np.mean(labels[np.argmin(D, axis=1)] == labels))

print(f"1-NN accuracy of digit labels in 2D: t-SNE {one_nn_accuracy(Y_ours, yd):.3f}, PCA {one_nn_accuracy(Y_pca, yd):.3f}")
```

Expected output:

```text
1-NN accuracy of digit labels in 2D: t-SNE 0.970, PCA 0.582
```

### Step 4: what a t-SNE map does not show

Three Gaussian clusters in 10 dimensions: A (spread 1) at the origin, C (spread 1) 20 units away, and B (spread 10) 100 units away.

```python
rng = np.random.default_rng(0)
A = rng.normal(0, 1, (100, 10))
B = rng.normal(0, 10, (100, 10)) + np.r_[100, np.zeros(9)]
C = rng.normal(0, 1, (100, 10)) + np.r_[20, np.zeros(9)]
X3 = np.vstack([A, B, C])
Y3, _ = tsne(X3, perplexity=30, seed=0)

spread = lambda Z: np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean())
groups = {"A": slice(0, 100), "B": slice(100, 200), "C": slice(200, 300)}
for g, s in groups.items():
    print(f"cluster {g}: spread in data {spread(X3[s]):6.2f}, in t-SNE map {spread(Y3[s]):5.2f}")
center = lambda Z, s: Z[s].mean(0)
for a, b in [("A", "C"), ("A", "B")]:
    d_data = np.linalg.norm(center(X3, groups[a]) - center(X3, groups[b]))
    d_map = np.linalg.norm(center(Y3, groups[a]) - center(Y3, groups[b]))
    print(f"distance {a}-{b}: in data {d_data:6.1f}, in map {d_map:5.1f}")
```

Expected output:

```text
cluster A: spread in data   3.07, in t-SNE map  3.34
cluster B: spread in data  32.20, in t-SNE map  3.29
cluster C: spread in data   3.10, in t-SNE map  3.30
distance A-C: in data   20.1, in map  47.2
distance A-B: in data  100.5, in map  46.2
```

Cluster B is ten times wider than A in the data and the same size in the map, because perplexity calibration gives every point the same effective number of neighbours regardless of density. C is five times closer to A than B is, yet the map puts both at about the same distance. Neighbourhoods are preserved; sizes and between-cluster distances are not.

### Step 5: unrolling a Swiss roll with MDS, Isomap and t-SNE

A Swiss roll is a flat sheet rolled into a spiral in 3D. `make_swiss_roll` also returns `t`, the position along the roll, which is the one true coordinate of the sheet's long direction. We can score an embedding by how well one of its axes ranks the points by `t` (Spearman rank correlation, 1 when the ordering is exactly recovered), and by the neighbourhood score `knn_preservation` from Step 3. Classical MDS should reproduce PCA exactly.

```python
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from isomap_scratch import classical_mds, isomap, spearman

Xr, t = make_swiss_roll(600, random_state=0)
Y_mds, eig = classical_mds(sq_dists(Xr), 2)
Y_pca_r = PCA(n_components=2).fit_transform(Xr)
print("classical MDS eigenvalues, top 4:", eig[:4].round(1).tolist())
print("classical MDS = PCA (same pairwise distances):", bool(np.allclose(sq_dists(Y_mds), sq_dists(Y_pca_r))))

def unrolled(Y):
    """How well the better of the two axes ranks points by the roll coordinate t."""
    return max(abs(spearman(Y[:, 0], t)), abs(spearman(Y[:, 1], t)))

print("Isomap by number of neighbours k:")
for k in [3, 5, 10, 30]:
    try:
        Yk = isomap(Xr, n_neighbors=k)
        print(f"  k={k:2}: rank correlation with t {unrolled(Yk):.3f}, 10-NN preserved {knn_preservation(Xr, Yk, 10):.3f}")
    except ValueError as err:
        print(f"  k={k:2}: {err}")

Y_iso = isomap(Xr, n_neighbors=5)
Y_tsne_r, _ = tsne(Xr, perplexity=30, seed=0)
print("method      rank corr. with t   10-NN preserved")
for name, Y in [("PCA / MDS", Y_pca_r), ("Isomap k=5", Y_iso), ("t-SNE", Y_tsne_r)]:
    print(f"{name:<11} {unrolled(Y):>10.3f} {knn_preservation(Xr, Y, 10):>18.3f}")
```

Expected output:

```text
classical MDS eigenvalues, top 4: [33237.4, 23536.9, 21247.3, 0.0]
classical MDS = PCA (same pairwise distances): True
Isomap by number of neighbours k:
  k= 3: neighbour graph is disconnected; increase n_neighbors
  k= 5: rank correlation with t 0.999, 10-NN preserved 0.764
  k=10: rank correlation with t 0.850, 10-NN preserved 0.699
  k=30: rank correlation with t 0.178, 10-NN preserved 0.404
method      rank corr. with t   10-NN preserved
PCA / MDS        0.196              0.575
Isomap k=5       0.999              0.764
t-SNE            0.567              0.882
```

The three nonzero eigenvalues are of similar size, so no plane captures most of the roll: PCA's picture is the roll squashed onto a plane, in which layers overlap, and its rank correlation with `t` is poor. With k = 5 Isomap recovers the ordering along the roll almost perfectly. With k = 3 the graph is disconnected, and with k = 30 neighbours reach across the gap between layers, the geodesics short-circuit and the unrolling degrades badly. t-SNE preserves the most local neighbourhoods (highest 10-NN score) but does not try to keep the global order along the roll, so it scores lower on the rank correlation.

### Step 6: locally linear embedding

**Locally linear embedding** (LLE, Roweis and Saul 2000) uses a different idea from Isomap's geodesics: *every point is a weighted average of its neighbours, and those weights describe the local shape of the manifold, so look for low-dimensional points with the same weights.* In three steps:

1. **Neighbours.** Find the k nearest neighbours of every point.
2. **Weights.** For point xᵢ with neighbours xⱼ, find weights wᵢⱼ that sum to 1 and make Σⱼ wᵢⱼ xⱼ as close to xᵢ as possible. With Z the matrix whose rows are xⱼ − xᵢ, the local Gram matrix C = Z Zᵀ (k × k) gives the best weights from the linear system C w = 1, then w ← w / Σw. When k is larger than the data dimension, C is singular, so a small multiple of the identity is added: C + 10⁻³·tr(C)·I. Weights that sum to 1 are unchanged by shifting, scaling and rotating the neighbourhood, so they describe the *shape* of the local patch.
3. **Embedding.** Find points yᵢ in d dimensions that minimize Σᵢ ‖yᵢ − Σⱼ wᵢⱼ yⱼ‖² with the weights held fixed. With the matrix W of weights, this is the quadratic form yᵀ(I − W)ᵀ(I − W) y, whose minimizers (with the constraints that the points have zero mean and unit covariance) are the eigenvectors of M = (I − W)ᵀ(I − W) with the smallest eigenvalues. The very smallest has eigenvalue 0 and is a constant vector (all points the same), which is useless, so it is skipped and the next d are the coordinates.

```python
from sklearn.manifold import LocallyLinearEmbedding
from lle_scratch import lle, reconstruction_weights

W_lle = reconstruction_weights(Xr, 12)
print("weights sum to 1 in every row:", bool(np.allclose(W_lle.sum(axis=1), 1.0)), "| nonzeros per row:", int((W_lle[0] != 0).sum()))
Y_lle = lle(Xr, n_neighbors=12)
ref = LocallyLinearEmbedding(n_neighbors=12, n_components=2, method="standard", eigen_solver="dense").fit_transform(Xr)
cors = [abs(np.corrcoef(Y_lle[:, j], ref[:, j])[0, 1]) for j in range(2)]
print("correlation with scikit-learn, per coordinate (up to sign):", [round(float(c), 4) for c in cors])
```

Expected output:

```text
weights sum to 1 in every row: True | nonzeros per row: 12
correlation with scikit-learn, per coordinate (up to sign): [1.0, 1.0]
```

Both coordinates agree with scikit-learn's (up to sign, since an eigenvector can be negated). Now the Swiss roll, with the same scores as Step 5. LLE has one knob, k, and the answer is touchy:

```python
print("LLE by number of neighbours k:        rank corr. with t   10-NN preserved")
for k in (6, 8, 10, 12, 20, 30):
    Yk = lle(Xr, n_neighbors=k)
    print(f"  k = {k:2d}                             {unrolled(Yk):10.3f} {knn_preservation(Xr, Yk, 10):18.3f}")

from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from isomap_scratch import floyd_warshall, knn_graph
geodesic = floyd_warshall(knn_graph(Xr, 5))[np.triu_indices(len(Xr), 1)]
for name, Y in (("Isomap k=5", Y_iso), ("LLE k=8", lle(Xr, 8)), ("LLE k=12", Y_lle)):
    print(f"{name:11s} rank correlation of embedded vs geodesic distances (all pairs): {spearmanr(geodesic, pdist(Y))[0]:.3f}")
```

Expected output:

```text
LLE by number of neighbours k:        rank corr. with t   10-NN preserved
  k =  6                                  0.712              0.377
  k =  8                                  1.000              0.532
  k = 10                                  0.878              0.624
  k = 12                                  0.574              0.479
  k = 20                                  0.067              0.486
  k = 30                                  0.118              0.464
Isomap k=5  rank correlation of embedded vs geodesic distances (all pairs): 0.995
LLE k=8     rank correlation of embedded vs geodesic distances (all pairs): 0.798
LLE k=12    rank correlation of embedded vs geodesic distances (all pairs): 0.565
```

At k = 8 LLE unrolls the roll perfectly along t (rank correlation 1.0), yet at larger k the neighbourhoods start to include points from the next layer of the roll (Isomap suffers the same shortcut at k = 10 in Step 5) and the embedding folds. With very few neighbours the local weights are noisy and the graph can fall apart. Isomap's choice of k is also delicate (Step 5) but its failures are easier to see. The last lines show a structural weakness: LLE only constrains *local* relationships, so distances between faraway points in the embedding bear little relation to distances along the manifold (rank correlation 0.57 at k = 12), while Isomap, which fits geodesic distances directly, preserves them. Choose LLE when you care about local structure and have clean, evenly sampled data. For scale: the weights are cheap (one small solve per point), but the eigenproblem is over an m × m matrix, so the dense computation here grows at least quadratically in memory and faster in time; sparse eigensolvers, which exploit that M is sparse, are the standard remedy, and on very large data t-SNE and UMAP ([above](#umap-in-brief)) are the usual choice.

## Use it

scikit-learn's `TSNE` with `method="exact"` and `init="random"` optimizes the same objective with the same schedule, so its final KL should be close to ours (not equal: the random starts differ and the objective has many local minima).

```python
from sklearn.manifold import TSNE, trustworthiness

sk_exact = TSNE(perplexity=30, method="exact", init="random", random_state=0).fit(Xd)
print(f"KL: ours {kl_ours:.4f}, sklearn exact {sk_exact.kl_divergence_:.4f}")
for name, Y in [("ours", Y_ours), ("sklearn exact", sk_exact.embedding_), ("PCA", Y_pca)]:
    print(f"{name:>14}: trustworthiness(k=10) {trustworthiness(Xd, Y, n_neighbors=10):.3f}, "
          f"1-NN accuracy {one_nn_accuracy(Y, yd):.3f}")
```

Expected output:

```text
KL: ours 0.4498, sklearn exact 0.4530
          ours: trustworthiness(k=10) 0.985, 1-NN accuracy 0.970
 sklearn exact: trustworthiness(k=10) 0.985, 1-NN accuracy 0.968
           PCA: trustworthiness(k=10) 0.830, 1-NN accuracy 0.582
```

**Trustworthiness** ([Venna and Kaski 2001](#references)) penalizes points that appear among a point's k nearest neighbours in the map but are far away in the data: 1 means the map invents no false neighbours.

scikit-learn also has `Isomap` and `MDS` (metric MDS by SMACOF). Our Isomap should reproduce `Isomap` up to the sign of the axes, so compare the pairwise-distance matrices of the embeddings, which do not depend on signs.

```python
import warnings
from sklearn.manifold import MDS, Isomap

sk_iso = Isomap(n_neighbors=5, n_components=2).fit_transform(Xr)
print("Isomap: same embedded distances as scikit-learn (within 1e-6):",
      bool(np.abs(sq_dists(sk_iso) - sq_dists(Y_iso)).max() < 1e-6))
with warnings.catch_warnings():            # the default `init` of MDS changes between versions
    warnings.simplefilter("ignore")
    Y_smacof = MDS(n_components=2, n_init=1, random_state=0).fit_transform(Xr)
print("method          trustworthiness (k=10)")
for name, Y in [("PCA / cl. MDS", Y_pca_r), ("metric MDS", Y_smacof), ("Isomap k=5", Y_iso), ("t-SNE (ours)", Y_tsne_r)]:
    print(f"{name:<15} {trustworthiness(Xr, Y, n_neighbors=10):.3f}")
```

Expected output:

```text
Isomap: same embedded distances as scikit-learn (within 1e-6): True
method          trustworthiness (k=10)
PCA / cl. MDS   0.895
metric MDS      0.927
Isomap k=5      0.996
t-SNE (ours)    0.999
```

Metric MDS minimizes a distance-based stress and so, like PCA, flattens the roll; t-SNE and Isomap both score near 1 on trustworthiness for different reasons (t-SNE keeps neighbours, Isomap unrolls the sheet), which is why trustworthiness alone cannot tell you whether the global shape was recovered.

The default Barnes-Hut method is what you use in practice. Perplexity changes the picture, so look at several values:

```python
for perp in [5, 30, 100]:
    emb = TSNE(perplexity=perp, random_state=0).fit(Xd)
    print(f"perplexity {perp:>3}: KL {emb.kl_divergence_:.3f}, trustworthiness {trustworthiness(Xd, emb.embedding_, n_neighbors=10):.3f}, "
          f"1-NN accuracy {one_nn_accuracy(emb.embedding_, yd):.3f}")
```

Expected output:

```text
perplexity   5: KL 0.600, trustworthiness 0.980, 1-NN accuracy 0.970
perplexity  30: KL 0.519, trustworthiness 0.984, 1-NN accuracy 0.968
perplexity 100: KL 0.438, trustworthiness 0.982, 1-NN accuracy 0.974
```

Do not compare KL values across perplexities: each perplexity defines a different P, so they are different objectives. A low perplexity focuses on very local structure and tends to break clusters into fragments; a high one blends neighbourhoods and shows more global arrangement.

UMAP lives in the `umap-learn` package, which is not installed in this book's environment. The optional code below shows the usual call.

```python
# no-run  (optional: pip install umap-learn)
import umap

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=0)
Y_umap = reducer.fit_transform(Xd)
Y_new = reducer.transform(Xd[:10])        # unlike t-SNE, UMAP can place new points
```

## Common mistakes

- **Choosing Isomap's k blindly.** Too small and the graph disconnects; too large and shortcuts across the manifold ruin the geodesics (Step 5). Check connectivity and try several k.
- **Reading cluster sizes or gaps.** Step 4 showed both are unreliable. Trust "these points are neighbours", not "this cluster is twice as big" or "these two clusters are far apart".
- **Seeing clusters in noise.** With a low perplexity, t-SNE can show clumps in uniformly random data. Compare with several perplexities and seeds before believing a cluster.
- **Using t-SNE coordinates as features for a model.** The map is not a function you can apply to new data (t-SNE has no `transform`), and its axes have no meaning. Use PCA, UMAP's `transform`, or the model's own embedding instead.
- **Running it on raw very high-dimensional data.** It is common and sensible to reduce to about 50 dimensions with PCA first: faster and less noisy.
- **One run, one picture.** The objective is non-convex; different seeds give rotated, reflected or rearranged maps. Fix the seed for reproducibility and check that conclusions survive a few seeds.

## Summary

- Manifold learning assumes data lie near a low-dimensional curved surface and tries to preserve neighbourhoods rather than straight-line distances.
- Classical MDS recovers coordinates from squared distances by double centering and an eigendecomposition; for Euclidean distances it is PCA. Isomap runs it on graph shortest-path (geodesic) distances, which unrolls curved sheets if k is chosen well.
- t-SNE: Gaussian p_{j|i} with a per-point σᵢ set by perplexity, symmetrized p_ij; Student-t q_ij in the map; minimize KL(P‖Q) with gradient 4Σ(p_ij − q_ij)(yᵢ − yⱼ)/(1 + ‖yᵢ − yⱼ‖²).
- The heavy-tailed Student-t solves the crowding problem; early exaggeration, momentum and adaptive gains make optimization work.
- UMAP builds a fuzzy kNN graph, uses a cross-entropy with negative sampling and spectral initialization; it scales better and supports `transform`.
- Trust local neighbourhoods in these maps; do not trust cluster sizes, between-cluster distances, or a single run.
- LLE finds weights that rebuild each point from its k neighbours (summing to 1, from a regularized local Gram system), then the points in low dimension with the same weights, the bottom eigenvectors of (I − W)ᵀ(I − W) after skipping the constant one. It is sensitive to k and preserves far-pair distances poorly.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hinton, G. E., Roweis, S. T. (2002). Stochastic neighbor embedding. *Advances in Neural Information Processing Systems 15*.
- van der Maaten, L., Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.
- van der Maaten, L. (2014). Accelerating t-SNE using tree-based algorithms. *Journal of Machine Learning Research*, 15, 3221–3245.
- McInnes, L., Healy, J., Melville, J. (2018). UMAP: uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426. https://arxiv.org/abs/1802.03426
- Torgerson, W. S. (1952). Multidimensional scaling: I. Theory and method. *Psychometrika*, 17(4), 401–419. https://doi.org/10.1007/BF02288916
- Tenenbaum, J. B., de Silva, V., Langford, J. C. (2000). A global geometric framework for nonlinear dimensionality reduction. *Science*, 290(5500), 2319–2323. https://doi.org/10.1126/science.290.5500.2319
- Venna, J., Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: an experimental study. *Artificial Neural Networks — ICANN 2001*, Lecture Notes in Computer Science 2130, 485–491. https://doi.org/10.1007/3-540-44668-0_68
- Wattenberg, M., Viégas, F., Johnson, I. (2016). How to use t-SNE effectively. *Distill*. https://doi.org/10.23915/distill.00002
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 7, "Dimensionality Reduction" (locally linear embedding, other manifold methods).
- Roweis, S. T., Saul, L. K. (2000). Nonlinear dimensionality reduction by locally linear embedding. *Science*, 290(5500), 2323–2326. https://doi.org/10.1126/science.290.5500.2323
- Saul, L. K., Roweis, S. T. (2003). Think globally, fit locally: unsupervised learning of low dimensional manifolds. *Journal of Machine Learning Research*, 4, 119–155.
