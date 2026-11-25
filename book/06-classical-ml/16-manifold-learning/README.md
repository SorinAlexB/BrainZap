# 6.16 Manifold learning: t-SNE and UMAP

> Track: **Deep** · Time: ~75 min · Prerequisites: [6.15 Principal component analysis](../15-pca/README.md), [3.14 Information theory: entropy, cross-entropy, KL](../../03-probability-and-statistics/14-information-theory/README.md), [2.15 Optimization and gradient descent](../../02-math-foundations/15-gradient-descent/README.md)
>
> You will be able to: explain the manifold hypothesis, implement exact t-SNE (perplexity calibration, Student-t similarities, KL gradient, early exaggeration) and match scikit-learn, describe how UMAP differs, and read a t-SNE or UMAP plot without over-interpreting it.

**Origin.** Hinton and Roweis introduced stochastic neighbor embedding (SNE) in 2002; van der Maaten and Hinton replaced its Gaussian output kernel with a heavy-tailed Student-t in t-SNE (2008), and van der Maaten made it scale with Barnes-Hut approximations in 2014. UMAP was introduced by McInnes, Healy and Melville in 2018 ([references](#references)).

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

## The idea, precisely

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

The objective is non-convex, so the result depends on the start and the schedule. The standard recipe, which both the paper and scikit-learn use:

- Start from tiny random positions (or from PCA, scikit-learn's default since version 1.2).
- **Early exaggeration**: multiply all p_ij by 12 for the first 250 iterations. Attractions dominate, clusters form tight groups and move freely past each other.
- Momentum 0.5, then 0.8, and per-coordinate adaptive gains (increase a coordinate's step when the gradient changes sign relative to the last update, shrink it otherwise).
- A learning rate around n/(4·12), scikit-learn's `learning_rate="auto"`.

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

The code is in [`src/tsne_scratch.py`](src/tsne_scratch.py).

### Step 1: perplexity sets a per-point bandwidth

Six 1D points: a tight group at 0, 0.1, 0.2 and a loose group at 5, 6, 7. With the same perplexity, the bisection should give the tight group a much smaller σ.

```python
import numpy as np
from tsne_scratch import sq_dists, conditional_probabilities

x = np.array([0.0, 0.1, 0.2, 5.0, 6.0, 7.0])[:, None]
P = conditional_probabilities(sq_dists(x), perplexity=2.0)
for i in [0, 3]:
    p = P[i][P[i] > 0]
    perp = np.exp(-np.sum(p * np.log(p)))
    print(f"point {x[i, 0]}: row {P[i].round(3)}, perplexity {perp:.4f}")
```

Expected output:

```text
point 0.0: row [0.    0.721 0.279 0.    0.    0.   ], perplexity 2.0000
point 5.0: row [0.    0.    0.    0.    0.721 0.279], perplexity 2.0000
```

Both rows have perplexity 2, about two effective neighbours, and the same shape, even though the distances in the loose group are ten times larger. The bandwidth adapted to the local density.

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
print(f"max |analytic - numeric| gradient: {np.abs(g - num).max():.1e}")
```

Expected output:

```text
P sums to 1.000000, symmetric: True
max |analytic - numeric| gradient: 2.4e-09
```

### Step 3: embed handwritten digits

500 random digits (64 pixels each). We compare t-SNE with a 2D PCA projection using the fraction of each point's 10 nearest neighbours in pixel space that are still among its 10 nearest neighbours in 2D.

```python
from sklearn.datasets import load_digits
from tsne_scratch import tsne, knn_preservation
from pca_scratch_for_tsne import pca_2d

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

t-SNE keeps two thirds of every point's neighbourhood in just two dimensions; the best flat projection keeps a quarter. (`pca_2d` is a five-line PCA helper in `src/`, so this chapter does not depend on chapter 6.15's module.)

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
1-NN accuracy of digit labels in 2D: t-SNE 0.958, PCA 0.548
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
          ours: trustworthiness(k=10) 0.985, 1-NN accuracy 0.958
 sklearn exact: trustworthiness(k=10) 0.985, 1-NN accuracy 0.954
           PCA: trustworthiness(k=10) 0.830, 1-NN accuracy 0.548
```

**Trustworthiness** ([Venna and Kaski 2001](#references)) penalizes points that appear among a point's k nearest neighbours in the map but are far away in the data: 1 means the map invents no false neighbours.

The default Barnes-Hut method is what you use in practice. Perplexity changes the picture, so look at several values:

```python
for perp in [5, 30, 100]:
    emb = TSNE(perplexity=perp, random_state=0).fit(Xd)
    print(f"perplexity {perp:>3}: KL {emb.kl_divergence_:.3f}, trustworthiness {trustworthiness(Xd, emb.embedding_, n_neighbors=10):.3f}, "
          f"1-NN accuracy {one_nn_accuracy(emb.embedding_, yd):.3f}")
```

Expected output:

```text
perplexity   5: KL 0.733, trustworthiness 0.985, 1-NN accuracy 0.952
perplexity  30: KL 0.459, trustworthiness 0.986, 1-NN accuracy 0.958
perplexity 100: KL 0.279, trustworthiness 0.980, 1-NN accuracy 0.954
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

- **Reading cluster sizes or gaps.** Step 4 showed both are unreliable. Trust "these points are neighbours", not "this cluster is twice as big" or "these two clusters are far apart".
- **Seeing clusters in noise.** With a low perplexity, t-SNE can show clumps in uniformly random data. Compare with several perplexities and seeds before believing a cluster.
- **Using t-SNE coordinates as features for a model.** The map is not a function you can apply to new data (t-SNE has no `transform`), and its axes have no meaning. Use PCA, UMAP's `transform`, or the model's own embedding instead.
- **Running it on raw very high-dimensional data.** It is common and sensible to reduce to about 50 dimensions with PCA first: faster and less noisy.
- **One run, one picture.** The objective is non-convex; different seeds give rotated, reflected or rearranged maps. Fix the seed for reproducibility and check that conclusions survive a few seeds.

## Summary

- Manifold learning assumes data lie near a low-dimensional curved surface and tries to preserve neighbourhoods rather than straight-line distances.
- t-SNE: Gaussian p_{j|i} with a per-point σᵢ set by perplexity, symmetrized p_ij; Student-t q_ij in the map; minimize KL(P‖Q) with gradient 4Σ(p_ij − q_ij)(yᵢ − yⱼ)/(1 + ‖yᵢ − yⱼ‖²).
- The heavy-tailed Student-t solves the crowding problem; early exaggeration, momentum and adaptive gains make optimization work.
- UMAP builds a fuzzy kNN graph, uses a cross-entropy with negative sampling and spectral initialization; it scales better and supports `transform`.
- Trust local neighbourhoods in these maps; do not trust cluster sizes, between-cluster distances, or a single run.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hinton, G. E., Roweis, S. T. (2002). Stochastic neighbor embedding. *Advances in Neural Information Processing Systems 15*.
- van der Maaten, L., Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.
- van der Maaten, L. (2014). Accelerating t-SNE using tree-based algorithms. *Journal of Machine Learning Research*, 15, 3221–3245.
- McInnes, L., Healy, J., Melville, J. (2018). UMAP: uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426. https://arxiv.org/abs/1802.03426
- Venna, J., Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: an experimental study. *Artificial Neural Networks — ICANN 2001*, Lecture Notes in Computer Science 2130, 485–491. https://doi.org/10.1007/3-540-44668-0_68
- Wattenberg, M., Viégas, F., Johnson, I. (2016). How to use t-SNE effectively. *Distill*. https://doi.org/10.23915/distill.00002
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 7, "Dimensionality Reduction".
