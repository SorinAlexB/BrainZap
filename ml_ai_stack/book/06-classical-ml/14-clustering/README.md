# 6.14 Clustering: k-means, hierarchical, DBSCAN

> Track: **Core** · Time: ~90 min · Prerequisites: [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [6.8 k-nearest neighbors](../08-k-nearest-neighbors/README.md), [5.5 Feature engineering](../../05-data-science/05-feature-engineering/README.md)
>
> You will be able to: implement k-means (Lloyd's algorithm with k-means++ seeding), agglomerative clustering and DBSCAN, explain what shape of cluster each one finds, and choose the number of clusters with inertia and the silhouette score.

**Origin.** Lloyd described the k-means iteration in a 1957 Bell Labs memo, published in 1982; MacQueen coined the name "k-means" in 1967 ([Lloyd 1982; MacQueen 1967](#references)). k-means++ seeding is from Arthur and Vassilvitskii (2007), DBSCAN from Ester, Kriegel, Sander and Xu (1996), and the silhouette from Rousseeuw (1987).

## Why this matters

Clustering is how you find structure when nobody has labelled anything: customer segments, groups of similar documents, duplicate records, regimes in sensor data. It is also easy to fool yourself with. Every algorithm returns clusters, even on pure noise, and each one has a built-in idea of what a cluster *is*. k-means will cut two interlocking crescents into halves; DBSCAN will call half your data noise if you pick the wrong radius. Knowing the objective behind each method is the only way to know which answer to trust.

## Intuition

Seven numbers on a line: 1, 2, 3, 8, 9, 10, 25. Most people see two or three groups. Three different notions of "group" give three algorithms:

- **Centroid-based (k-means).** Pick k centers; each point belongs to its nearest center; move centers to minimize the total squared distance. Good for round, similar-sized blobs.
- **Connectivity-based (hierarchical).** Start with every point alone, repeatedly merge the two closest groups, and record the whole merge history as a tree (a **dendrogram**). Cut the tree wherever you like.
- **Density-based (DBSCAN).** A cluster is a region where points are packed densely, separated by sparse regions. Points in sparse regions are **noise**, so 25 can be declared an outlier instead of being forced into a group.

```mermaid
flowchart TD
    Q{"What does a cluster look like?"} -->|"round blobs, k known"| KM["k-means"]
    Q -->|"nested groups, want a tree"| HC["hierarchical"]
    Q -->|"arbitrary shapes, noise present"| DB["DBSCAN"]
```

## The idea, precisely

### k-means

Given points x₁..xₙ ∈ ℝᵈ and a number k, find centers μ₁..μ_k and an assignment c(i) ∈ {1..k} that minimize the **inertia** (within-cluster sum of squares):

```text
J = Σ_i ‖x_i - μ_c(i)‖²
```

Finding the global minimum is NP-hard in general, so we use **Lloyd's algorithm**, which alternates two steps:

1. **Assign:** c(i) = the index of the nearest center. For fixed centers, this is the best possible assignment, so J cannot increase.
2. **Update:** μ_j = mean of the points assigned to j. For a fixed assignment, Σ ‖x − μ‖² over a group is minimized by the group mean (set the gradient −2Σ(x − μ) to zero), so J cannot increase.

J never increases and there are finitely many assignments, so Lloyd stops after finitely many steps, at a **local** minimum that depends on the starting centers.

**k-means++ seeding.** Choose the first center uniformly at random from the data. Then choose each next center at random from the data with probability proportional to D(x)², the squared distance from x to the nearest center already chosen. Far-away, uncovered regions get a center with high probability. Arthur and Vassilvitskii proved that the expected inertia right after seeding is within a factor 8(ln k + 2) of the optimum, and in practice it makes Lloyd converge faster to better solutions. Libraries also run several seedings (`n_init`) and keep the lowest inertia.

**What k-means assumes.** Every point goes to the nearest center, so the boundary between two clusters is the perpendicular bisector of their centers. Clusters are therefore convex regions (a Voronoi diagram), and k-means works best for round clusters of similar spread. Because it uses Euclidean distance, a feature measured in thousands dominates one measured in fractions: scale features first.

### Hierarchical (agglomerative) clustering

Start with n singleton clusters. Repeat n − 1 times: merge the two clusters A and B with the smallest **linkage** distance, defined from point distances d(a, b):

| linkage | distance between clusters A and B | tends to find |
| --- | --- | --- |
| single | min over a ∈ A, b ∈ B of d(a, b) | long chains, arbitrary shapes; sensitive to noise bridges |
| complete | max over pairs | compact clusters of similar diameter |
| average | mean over all pairs | in between |
| Ward | merge the pair whose union least increases the within-cluster sum of squares (ΔSSE) | compact, k-means-like clusters |

After a merge we need the distance from the new cluster A∪B to every other cluster C. The **Lance-Williams** formulas give it from the old distances without touching the points: single uses min(d(A,C), d(B,C)), complete uses max, average uses the size-weighted mean (|A|·d(A,C) + |B|·d(B,C)) / (|A| + |B|), and Ward on squared distances uses

```text
d²(A∪B, C) = [ (|A|+|C|)·d²(A,C) + (|B|+|C|)·d²(B,C) - |C|·d²(A,B) ] / (|A|+|B|+|C|)
```

SciPy and our code report the Ward height √(2·ΔSSE), which is √(2|A||B|/(|A|+|B|))·‖μ_A − μ_B‖ for cluster means μ_A, μ_B; the merge order is the same as with ΔSSE, only the numbers differ.

The naive algorithm costs O(n³) time and O(n²) memory, fine for a few thousand points. The result is a tree: cutting it at a height h gives the clusters that exist below h.

### DBSCAN

Two parameters: a radius ε and a count `min_samples`.

- A **core point** has at least `min_samples` points (itself included) within distance ε.
- A **border point** is within ε of a core point but is not core itself.
- Every other point is **noise** (label −1).

A cluster is everything reachable from a core point by hopping between core points that are within ε of each other, plus the border points next to them. The number of clusters is not a parameter; it falls out of the density. Clusters can have any shape, but a single ε cannot handle clusters with very different densities. A good ε is often read off the "k-distance plot": sort every point's distance to its `min_samples`-th nearest neighbour and look for the bend.

### Measuring a clustering

**Silhouette.** For point i, let a(i) be its mean distance to the other points of its own cluster and b(i) the smallest mean distance to the points of any other cluster. Then

```text
s(i) = (b(i) - a(i)) / max(a(i), b(i))      in [-1, 1]
```

s near 1: well inside its cluster; near 0: on a boundary; negative: probably in the wrong cluster. The silhouette score is the mean of s(i). It rewards compact, well-separated clusters, so it shares k-means' bias toward round blobs.

**Adjusted Rand index (ARI).** When true labels exist (for evaluating a method, not in real unsupervised use), ARI measures agreement between two partitions, ignoring how clusters are numbered: 1 for identical partitions, about 0 for a random one.

## Build it

The code is in [`src/clustering_scratch.py`](src/clustering_scratch.py).

### Step 1: Lloyd's algorithm on seven numbers

Start k = 2 from a deliberately bad initialization, centers at 1 and 2, and print every iteration.

```python
import numpy as np
from clustering_scratch import pairwise_sq_dists, inertia

x = np.array([1, 2, 3, 8, 9, 10, 25], dtype=float)[:, None]
centers = np.array([[1.0], [2.0]])
for it in range(1, 6):
    labels = np.argmin(pairwise_sq_dists(x, centers), axis=1)            # assign
    print(f"iter {it}: centers {centers.ravel().round(2)}, labels {labels}, J = {inertia(x, centers, labels):.2f}")
    new = np.array([x[labels == j].mean(axis=0) for j in range(2)])     # update
    if np.allclose(new, centers):
        break
    centers = new
```

Expected output:

```text
iter 1: centers [1. 2.], labels [0 1 1 1 1 1 1], J = 679.00
iter 2: centers [1.  9.5], labels [0 0 0 1 1 1 1], J = 248.00
iter 3: centers [ 2. 13.], labels [0 0 0 1 1 1 1], J = 196.00
```

J falls every iteration and Lloyd stops at {1, 2, 3} versus {8, 9, 10, 25}, because the assignment no longer changes. Is that the best two-group split? Compare it with putting the outlier 25 alone.

```python
def J_of(groups):
    return sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups)

print("{1,2,3} | {8,9,10,25}:", J_of([[1, 2, 3], [8, 9, 10, 25]]))
print("{1,2,3,8,9,10} | {25}:", J_of([[1, 2, 3, 8, 9, 10], [25]]))
```

Expected output:

```text
{1,2,3} | {8,9,10,25}: 196.0
{1,2,3,8,9,10} | {25}: 77.5
```

So Lloyd's answer is *not* the global minimum: isolating the outlier gives J = 77.5. Lloyd got stuck because, with centers at 2 and 13, every point is already nearest to its own center, so neither step can change anything. Two lessons: the starting centers decide which local minimum you reach, and k-means has no notion of noise, so a single outlier can capture a whole center.

### Step 2: k-means++ seeding versus random seeding

On 10 well-separated blobs, compare the final inertia after Lloyd from random starting points (k data points chosen uniformly) and from k-means++, over 50 seeds each.

```python
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from clustering_scratch import kmeans_plusplus_init, lloyd

X10, y10 = make_blobs(n_samples=1000, centers=10, cluster_std=0.5, center_box=(-20, 20), random_state=0)
results = {"random": [], "k-means++": []}
for seed in range(50):
    rng = np.random.default_rng(seed)
    rand_init = X10[rng.choice(len(X10), 10, replace=False)]
    for name, init in [("random", rand_init), ("k-means++", kmeans_plusplus_init(X10, 10, rng))]:
        _, lab, J, _ = lloyd(X10, init)
        results[name].append((J, adjusted_rand_score(y10, lab) > 0.99))
for name, runs in results.items():
    J = np.array([r[0] for r in runs])
    found = np.mean([r[1] for r in runs])
    print(f"{name:>10}: median inertia {np.median(J):7.1f}, best {J.min():6.1f}, runs that recover all 10 blobs {found:.0%}")
```

Expected output:

```text
    random: median inertia  4725.7, best  470.0, runs that recover all 10 blobs 2%
 k-means++: median inertia   470.0, best  470.0, runs that recover all 10 blobs 72%
```

Random seeding usually puts two centers in one blob and none in another, and Lloyd cannot move a center across empty space to fix it: only 1 run in 50 found all ten blobs. k-means++ found them in 72% of runs, so a handful of restarts (`n_init`) almost guarantees the best solution.

### Step 3: choosing k

Inertia always decreases as k grows (more centers can only help), so look for an "elbow". The silhouette score peaks instead.

```python
from clustering_scratch import kmeans, silhouette_score

X4, y4 = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=0)
print(f"{'k':>2} {'inertia':>9} {'silhouette':>10}")
for k in range(2, 8):
    c, lab, inert = kmeans(X4, k, n_init=5, seed=0)
    print(f"{k:>2} {inert:>9.1f} {silhouette_score(X4, lab):>10.3f}")
```

Expected output:

```text
 k   inertia silhouette
 2    2005.8      0.448
 3    1174.7      0.455
 4     702.7      0.500
 5     614.6      0.431
 6     538.9      0.391
 7     468.7      0.353
```

Inertia drops steeply until k = 4 and slowly afterwards; the silhouette is highest at k = 4. Both agree with the 4 blobs that generated the data. On real data they often disagree, and the right k is the one that is useful for the task.

### Step 4: hierarchical clustering and linkage

Two interleaved half-moons show how much the linkage matters.

```python
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from clustering_scratch import agglomerative

Xm, ym = make_moons(n_samples=200, noise=0.05, random_state=0)
for link in ["single", "complete", "average", "ward"]:
    lab, merges = agglomerative(Xm, n_clusters=2, linkage=link)
    print(f"{link:>8}: ARI vs true moons {adjusted_rand_score(ym, lab):.3f}, last merge height {merges[-1][2]:.3f}")
```

Expected output:

```text
  single: ARI vs true moons 1.000, last merge height 0.331
complete: ARI vs true moons 0.433, last merge height 3.127
 average: ARI vs true moons 0.433, last merge height 1.692
    ward: ARI vs true moons 0.433, last merge height 14.573
```

Single linkage follows each moon like a chain and recovers both exactly. The other linkages prefer compact groups and cut the moons across (here all three happen to make the same cut). The last merge heights are on different scales because each linkage defines distance differently; Ward's is √(2 × the increase in within-cluster sum of squares), not a distance between points. With more noise, single linkage would instead chain the two moons together through a few stray points; no linkage is best everywhere.

### Step 5: DBSCAN

```python
from clustering_scratch import dbscan

Xn, yn = make_moons(n_samples=300, noise=0.08, random_state=0)
rng = np.random.default_rng(0)
Xn = np.vstack([Xn, rng.uniform(-1.5, 2.5, size=(20, 2))])     # add 20 scattered noise points
labels = dbscan(Xn, eps=0.2, min_samples=5)
print("clusters found:", len(set(labels) - {-1}), " points labelled noise:", int(np.sum(labels == -1)))
print(f"ARI on the 300 moon points: {adjusted_rand_score(yn, labels[:300]):.3f}")
km_labels = kmeans(Xn, 2, n_init=5, seed=0)[1]
print(f"k-means (k=2) ARI on the same points: {adjusted_rand_score(yn, km_labels[:300]):.3f}")
```

Expected output:

```text
clusters found: 2  points labelled noise: 15
ARI on the 300 moon points: 1.000
k-means (k=2) ARI on the same points: 0.221
```

DBSCAN finds the two moons exactly, without being told how many clusters there are, and labels 15 of the 20 scattered points as noise (the other 5 happen to land close to a moon and join it as border or core points). k-means splits the plane with a straight line.



### Step 6: interpreting clusters

A clustering is only useful when you can say what each cluster is. The routine is: count the members, look at the centre of each cluster *in the original units*, and only then give names (naming is a domain decision; the algorithm only returns numbers). k-means run on standardized data reports its centres in standard-deviation units, which nobody can read, so map them back with the scaler's `inverse_transform`. For k-means the centre is the mean of its members, so the mapped-back centres must equal the per-cluster means of the raw data, which makes a good check.

Watch for **tiny clusters**. A cluster with 1-2% of the rows is often a handful of outliers that k-means (which minimises squared distance) spends a whole centre on, not a customer segment. Check the sizes before interpreting.

```python
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from cluster_interpretation import profile_clusters, tiny_clusters

wine = load_wine(as_frame=True)
cols = ["alcohol", "malic_acid", "color_intensity", "proline"]
Xw_raw = wine.data[cols].to_numpy()
sc_w = StandardScaler().fit(Xw_raw)
km_w = KMeans(3, n_init=10, random_state=0).fit(sc_w.transform(Xw_raw))
prof = profile_clusters(Xw_raw, km_w.labels_, km_w.cluster_centers_, sc_w)

print("cluster  size  share  " + "  ".join(f"{c:>15}" for c in cols))
for k in prof["labels"]:
    print(f"{k:>7} {prof['sizes'][k]:>5} {prof['share'][k]:>6.1%}  " + "  ".join(f"{v:>15.2f}" for v in prof["centers"][k]))
print("centres in SD units (first cluster):", km_w.cluster_centers_[0].round(2))
print("inverse-transformed centres equal the raw per-cluster means:", np.allclose(prof["centers"], prof["raw_means"]))

# five extreme rows can capture a whole centre
rng_c = np.random.default_rng(0)
X_out = np.vstack([Xw_raw, rng_c.normal(Xw_raw.mean(0) + 12 * Xw_raw.std(0), 0.1 * Xw_raw.std(0), (5, 4))])
sc_o = StandardScaler().fit(X_out)
km_o = KMeans(4, n_init=10, random_state=0).fit(sc_o.transform(X_out))
sizes_o = np.bincount(km_o.labels_)
print("k = 4 with 5 extreme rows added, cluster sizes:", sizes_o, "-> tiny:", tiny_clusters(sizes_o, 0.05))
```

Expected output:

```text
cluster  size  share          alcohol       malic_acid  color_intensity          proline
      0    75  42.1%            12.29             1.87             3.27           525.67
      1    51  28.7%            13.26             3.59             7.11           655.78
      2    52  29.2%            13.77             1.79             5.64          1155.33
centres in SD units (first cluster): [-0.88 -0.42 -0.78 -0.7 ]
inverse-transformed centres equal the raw per-cluster means: True
k = 4 with 5 extreme rows added, cluster sizes: [ 5 51 75 52] -> tiny: [0]
```

Each row of the profile table reads as a description to be named by someone who knows the wines: for example, a cluster with high proline and high alcohol and a cluster with low colour intensity. The last lines show the warning case: the five planted extreme rows end up alone in a cluster of size 5, which should be investigated or removed before the segments are named.



### Step 7: mixed data and Gower's distance

Real tables mix numbers and categories. Euclidean distance needs numbers, so the usual workaround is one-hot encoding followed by standardizing. That has two side effects: a category with L levels becomes L columns and so gets L times the weight of a numeric column, and several columns that record the same fact all pull in the same direction. **Gower's distance** avoids both by working one *feature* at a time. For rows i and j, each feature contributes a dissimilarity in [0, 1]: |xᵢ − xⱼ| / range for a numeric feature, and 0 if equal or 1 if different for a categorical one. The Gower distance is the (optionally weighted) average over features. It is symmetric, zero on the diagonal, and between 0 and 1.

The result is a distance *matrix*, so it feeds any method that accepts one: hierarchical clustering (`scipy.cluster.hierarchy.linkage` takes the condensed form, `AgglomerativeClustering(metric="precomputed", linkage="average")` the square one), DBSCAN, k-medoids. k-means cannot use it, because k-means needs coordinates to average. (A related algorithm, **k-prototypes**, mixes the k-means mean with a mode for categorical columns; it lives in the separate `kmodes` package.)

```python
from scipy.cluster.hierarchy import fcluster, linkage as sp_linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import OneHotEncoder
from cluster_interpretation import gower_matrix, make_mixed_groups

# hand-checkable: one numeric feature (range 4) and two categorical features
num_h = np.array([[1.0], [3.0], [5.0]])
cat_h = np.array([["a", "x"], ["a", "y"], ["b", "y"]])
print(gower_matrix(num_h, cat_h).round(3))
print("pair (0, 1) by hand: (|1-3|/4 + 0 + 1) / 3 =", round((0.5 + 0 + 1) / 3, 3))

num_m, cat_m, group, hidden = make_mixed_groups(300, seed=0)
n_copies = cat_m.shape[1] - 1
D_u = gower_matrix(num_m, cat_m)
w = np.r_[np.ones(3), np.full(n_copies, 1 / n_copies)]       # the copies count as ONE fact
D_w = gower_matrix(num_m, cat_m, w)
print("symmetric:", np.allclose(D_u, D_u.T), "| zero diagonal:", np.allclose(np.diag(D_u), 0),
      f"| range [{D_u.min():.2f}, {D_u.max():.2f}]")

lab_u = fcluster(sp_linkage(squareform(D_u, checks=False), "average"), 3, "maxclust")
lab_w = fcluster(sp_linkage(squareform(D_w, checks=False), "average"), 3, "maxclust")
lab_sk = AgglomerativeClustering(3, metric="precomputed", linkage="average").fit_predict(D_w)
Z_m = StandardScaler().fit_transform(np.column_stack([num_m, OneHotEncoder(sparse_output=False).fit_transform(cat_m)]))
lab_km = KMeans(3, n_init=10, random_state=0).fit_predict(Z_m)

print("adjusted Rand index against the planted groups:")
print(f"  k-means on standardized one-hot : {adjusted_rand_score(group, lab_km):.3f}   (against the hidden bit: {adjusted_rand_score(hidden, lab_km):.3f})")
print(f"  Gower, equal weights, average   : {adjusted_rand_score(group, lab_u):.3f}")
print(f"  Gower, copies share one weight  : {adjusted_rand_score(group, lab_w):.3f}")
print("scipy and sklearn agree on the weighted tree:", adjusted_rand_score(lab_w, lab_sk) == 1.0)
```

Expected output:

```text
[[0.  0.5 1. ]
 [0.5 0.  0.5]
 [1.  0.5 0. ]]
pair (0, 1) by hand: (|1-3|/4 + 0 + 1) / 3 = 0.5
symmetric: True | zero diagonal: True | range [0.00, 0.87]
adjusted Rand index against the planted groups:
  k-means on standardized one-hot : 0.130   (against the hidden bit: 0.722)
  Gower, equal weights, average   : -0.004
  Gower, copies share one weight  : 0.644
scipy and sklearn agree on the weighted tree: True
```

The planted data has three groups, visible in the two numeric columns and one category, and a nuisance bit recorded in three binary columns. Standardized one-hot k-means follows the nuisance: its clusters line up with the hidden bit (ARI 0.7) and not with the groups (0.1), because the three copies add up to one dominant direction. With equal weights, Gower is not rescued either, since the copies still vote three times. What helps is a choice that Gower makes explicit and one-hot hides: *how much each feature counts*. Letting the three copies share one vote recovers most of the group structure (ARI 0.64). The lesson is not that Gower always wins (on data without such a dominant fact k-means on scaled one-hot is a strong baseline, and average linkage is the more fragile algorithm), but that mixed-type clustering needs a deliberate decision about feature weights, and Gower puts it in plain sight.

### Step 8: hierarchical clustering in practice

**Reading a dendrogram.** The tree records a merge and the height at which it happened. Two leaves are as similar as the height at which they first join, and nothing else: how close they sit horizontally in the drawing means nothing, because swapping the two branches at any merge gives an equally valid drawing (a tree with n leaves can be drawn in 2ⁿ⁻¹ orders). Take five points on a line, 0, 1, 6, 7 and 20.

```python
from scipy.cluster.hierarchy import fcluster, linkage as sp_linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score
from cluster_validation import adjacent_leaf_heights, inversions, make_profiles, make_segments

x_d = np.array([0.0, 1.0, 6.0, 7.0, 20.0])[:, None]
Z_d = sp_linkage(x_d, "average")
order_d, heights_d = adjacent_leaf_heights(Z_d)
print("merges (cluster a, cluster b, height, size):")
print(Z_d)
print("leaf order in the drawing:", order_d)
print("fusion height of each neighbouring pair:", heights_d)
```

Expected output:

```text
merges (cluster a, cluster b, height, size):
[[ 0.   1.   1.   2. ]
 [ 2.   3.   1.   2. ]
 [ 5.   6.   6.   4. ]
 [ 4.   7.  16.5  5. ]]
leaf order in the drawing: [4, 0, 1, 2, 3]
fusion height of each neighbouring pair: [16.5  1.   6.   1. ]
```

The rows of the merge table read: points 0 and 1 join at height 1, points 2 and 3 (values 6 and 7) join at height 1, those two clusters join at height 6, and the point at 20 joins last at 16.5. In the drawn order, the leaves for the values 1 and 6 are neighbours, but they fuse at height 6, six times higher than the neighbours 0 and 1. The point at 20 is drawn next to the point at 0 yet joins last. Always read similarity off the vertical axis.

**Inversions with centroid linkage.** Centroid linkage measures the distance between cluster means. After two points merge, their mean can sit closer to a third point than either did, so a later merge can happen at a lower height than an earlier one and the tree is no longer monotone. Three points at (0, 0), (2, 0) and (1, 1.8) show it: the first pair is 2 apart, but their midpoint (1, 0) is only 1.8 from the third.

```python
P_tri = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.8]])
for method in ["centroid", "average"]:
    Z_t = sp_linkage(P_tri, method)
    print(f"{method:>8} linkage merge heights: {np.round(Z_t[:, 2], 2)}, inversions at merge index {inversions(Z_t).tolist()}")
```

Expected output:

```text
centroid linkage merge heights: [2.  1.8], inversions at merge index [1]
 average linkage merge heights: [2.   2.06], inversions at merge index []
```

The centroid tree merges at 2.0 and then at 1.8: the second merge is lower than the first, an inversion, and a cut at a height cannot be read as "everything below here is within this distance". Single, complete, average and Ward linkage never invert (Ward heights as SciPy reports them are monotone as well), which is why they are the usual choices.

**Correlation distance.** Euclidean distance compares the size of two profiles. When you care about the shape (which items a shopper prefers, not how much they buy), use 1 − correlation. We build 12 shoppers with two preference shapes, each at volume 1 and at volume 10 (counts are ten times bigger).

```python
prof_X, prof_shape, prof_volume = make_profiles(np.random.default_rng(0))
for name, metric in [("Euclidean", "euclidean"), ("1 - correlation", "correlation")]:
    lab_p = fcluster(sp_linkage(pdist(prof_X, metric), "average"), 2, "maxclust")
    print(f"{name:<16} ARI against preference shape {adjusted_rand_score(prof_shape, lab_p):5.2f}, "
          f"against volume {adjusted_rand_score(prof_volume, lab_p):5.2f}")
```

Expected output:

```text
Euclidean        ARI against preference shape  0.20, against volume  0.20
1 - correlation  ARI against preference shape  1.00, against volume -0.10
```

The correlation version recovers the shapes exactly, regardless of volume. Euclidean distance is dominated by the size of the counts, and the large, noisy counts of the heavy shoppers blur the shape structure, so neither the shapes nor the volumes are recovered cleanly (ARI 0.20 for both). Correlation distance ignores both the scale and the offset of each profile, so use it only when that is what you want.

**Scaling and weighting.** Clustering by distance weights each variable by its spread. Suppose two customer segments differ in how often they buy (about 1 versus 2 purchases a week, sd 0.25), while the item count per basket is large and the same in both segments (mean 30, sd 12).

```python
seg_X, seg_true = make_segments(np.random.default_rng(1))
seg_Z = (seg_X - seg_X.mean(axis=0)) / seg_X.std(axis=0)
for name, M in [("raw", seg_X), ("standardized", seg_Z)]:
    lab_s = fcluster(sp_linkage(M, "ward"), 2, "maxclust")
    print(f"{name:<13} Ward, 2 clusters: ARI against the true segments {adjusted_rand_score(seg_true, lab_s):5.2f}")
```

Expected output:

```text
raw           Ward, 2 clusters: ARI against the true segments -0.00
standardized  Ward, 2 clusters: ARI against the true segments  0.62
```

On the raw scale the item count has about 50 times the variance of the frequency, so the clusters split baskets by size and miss the segments (ARI near 0). Standardizing gives both variables the same weight, and the segments appear. Standardizing is itself a choice: it also boosts noise variables. Weighting a variable by hand (multiplying a standardized column by 2, say) says you consider it twice as important, and the clustering should be checked with and without it.

### Step 9: is this clustering real? Stability, outliers and principal components

**Stability.** A real structure should survive taking away 20% of the data. For each k, draw 30 random 80% subsamples, cluster each (k-means), and compare with the full-data clustering restricted to the same points using the adjusted Rand index. Our data: three Gaussian blobs at the corners of an equilateral triangle, so the true k is 3, and with k = 2 there is no natural pair to merge.

```python
from cluster_validation import pc_scores, make_expression, subsample_stability, triangle_blobs

X_tri = triangle_blobs(np.random.default_rng(0))
print("k  mean ARI against the full-data clustering")
for k_v in range(2, 7):
    print(f"{k_v}  {subsample_stability(X_tri, k_v, np.random.default_rng(3), n_sub=30):.2f}")
```

Expected output:

```text
k  mean ARI against the full-data clustering
2  0.30
3  1.00
4  0.86
5  0.66
6  0.61
```

Stability peaks at the true k = 3. At k = 2 the solution depends on which two blobs the sample happens to merge, and it flips between subsamples; at k = 4 and above one blob is cut arbitrarily. Stability is a check rather than a proof: for four blobs on the corners of a square, k = 2 was also very stable on some samples, because the sample breaks the tie between "left/right" and "top/bottom" consistently. Use stability together with the silhouette and your knowledge of the problem.

**Outliers.** K-means must assign every point, so a few extreme points are forced into some cluster and drag its mean. Add three points near (14, 14), far from all blobs (the blobs sit within about 8 of each other).

```python
from clustering_scratch import kmeans

X_far = np.vstack([X_tri, [[14.0, 14.0], [15.0, 13.0], [13.0, 15.0]]])
c_clean = kmeans(X_tri, 3, n_init=10, seed=0)[0]
c_far = kmeans(X_far, 3, n_init=10, seed=0)[0]
c_far4 = kmeans(X_far, 4, n_init=10, seed=0)[0]
print(f"k = 3, centre of the top blob: clean {np.round(c_clean[np.argmax(c_clean[:, 1])], 2)}, "
      f"with outliers {np.round(c_far[np.argmax(c_far[:, 1])], 2)}")
print(f"k = 4 spends a whole cluster on the outliers: a centre at {np.round(c_far4[np.argmax(c_far4[:, 0])], 1)}")
```

Expected output:

```text
k = 3, centre of the top blob: clean [3.02 5.13], with outliers [3.54 5.55]
k = 4 spends a whole cluster on the outliers: a centre at [14. 14.]
```

With k = 3 the three outliers join the nearest blob and pull its centre away from the blob's true position; with k = 4 one cluster is spent on them, which is useful if you want to find them and wasteful if you do not. Neither is a fix. Detect outliers first (Step 6 flags tiny clusters; [7.5](../../07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md) has mixture models that give each point a soft membership probability, so an outlier is visibly unsure rather than silently assigned, and a heavier-tailed component can absorb it).

**Many variables, few samples, and principal components.** In gene-expression-like data p is much larger than n. We simulate 60 samples in 3 groups of 20, with 1,000 genes. Each group has 40 genes shifted up by 1; all other genes are noise. We cluster the raw data with Ward linkage (cutting the tree at 3 clusters) and cluster the first 5 principal component scores with k-means, and compare them with a crosstab.

```python
from scipy.cluster.hierarchy import fcluster as fc_cut
import pandas as pd

G, g_true = make_expression(np.random.default_rng(4))
lab_raw = fc_cut(sp_linkage(G, "ward"), 3, "maxclust")
lab_pc = KMeans(3, n_init=10, random_state=0).fit_predict(pc_scores(G, 5))
print("ARI against the true groups: Ward on the 1000 raw genes", round(adjusted_rand_score(g_true, lab_raw), 2),
      "; k-means on 5 PC scores", round(adjusted_rand_score(g_true, lab_pc), 2))
print("rows: Ward cut at 3 clusters; columns: k-means on 5 PCs")
print(pd.crosstab(lab_raw, lab_pc).to_string())
sv = np.linalg.svd(G - G.mean(axis=0), compute_uv=False) ** 2
print("variance share of the first 6 components:", np.round(sv[:6] / sv.sum(), 3))
```

Expected output:

```text
ARI against the true groups: Ward on the 1000 raw genes 0.59 ; k-means on 5 PC scores 0.95
rows: Ward cut at 3 clusters; columns: k-means on 5 PCs
col_0   0   1   2
row_0            
1      17   0   0
2       0   2  16
3       4  18   3
variance share of the first 6 components: [0.031 0.031 0.024 0.024 0.024 0.023]
```

The first components carry only about 3% of the variance each, because 960 of the 1,000 genes are noise, yet the first five scores hold the group structure: k-means on them recovers the groups almost perfectly, while Ward on all 1,000 genes is distracted by the noise (only one of its three clusters lines up with a k-means cluster, and the third spreads over all three). The crosstab shows the disagreement between the two. This is the usual argument for clustering on a few principal components: the PCs concentrate the shared signal and drop most of the independent noise. Two cautions. The number of components is a choice (using only 2 or 20 gave a lower ARI in the runs we tried), and any clustering of the PCs inherits the assumption that the groups differ along high-variance directions. On cleaner data (a larger shift) the two approaches agree closely, which the chapter's tests check.

### Step 10: scaling k-means up (mini-batch and Elkan's bounds)

Lloyd's iteration costs n·k distance computations per pass, and it needs every point at every pass. Two ideas cut the cost in different ways.

**Mini-batch k-means** (Sculley 2010) does not look at all points per update. Each step draws a small random batch, assigns its points to the nearest centers, and moves each center toward its batch points with step size 1/count, where count is the number of points that center has absorbed so far. That step size makes a center the running mean of everything it has absorbed, so early updates are large and later ones small. It trades a little accuracy for large savings on big data. On 100,000 points in 10 dimensions with 20 groups, with the same k-means++ start:

```python
import time
from sklearn.cluster import KMeans, MiniBatchKMeans
from kmeans_fast import elkan, lloyd_counting, minibatch_kmeans

X_big, _ = make_blobs(100_000, n_features=10, centers=20, cluster_std=2.0, random_state=0)
init_big = kmeans_plusplus_init(X_big, 20, np.random.default_rng(0))

t0 = time.perf_counter()
_, _, J_lloyd, n_iter = lloyd(X_big, init_big)
t_lloyd = time.perf_counter() - t0
print(f"Lloyd           inertia {J_lloyd:,.0f}  ({n_iter} passes over all points)")
for steps in (20, 100):
    t0 = time.perf_counter()
    _, _, J_mb = minibatch_kmeans(X_big, init_big, batch_size=1024, n_steps=steps)
    print(f"mini-batch {steps:3d}  inertia {J_mb:,.0f}  ({J_mb / J_lloyd - 1:+.2%} vs Lloyd, {t_lloyd / (time.perf_counter() - t0):.0f}x faster, time varies)")
sk_mb = MiniBatchKMeans(20, init=init_big, n_init=1, batch_size=1024, random_state=0).fit(X_big)
print(f"sklearn MiniBatchKMeans inertia {sk_mb.inertia_:,.0f} ({sk_mb.inertia_ / J_lloyd - 1:+.2%} vs Lloyd)")
```

Expected output:

```text
Lloyd           inertia 5,625,711  (81 passes over all points)
mini-batch  20  inertia 5,651,429  (+0.46% vs Lloyd, 39x faster, time varies)
mini-batch 100  inertia 5,629,119  (+0.06% vs Lloyd, 8x faster, time varies)
sklearn MiniBatchKMeans inertia 5,627,741 (+0.04% vs Lloyd)
```

Mini-batch k-means lands within a fraction of a percent of Lloyd's inertia at a fraction of the time, and scikit-learn's version (which adds early stopping and reassigns unused centers) agrees. The result is slightly worse and slightly random, which is the price. (Our Lloyd is a plain NumPy loop, so the speed ratio overstates the gap to a tuned library `KMeans`; the ratio is not the point, the distance-computation count is.)

**Elkan's algorithm** (Elkan 2003) keeps the result exactly the same as Lloyd's and skips distance computations that the triangle inequality proves unnecessary. Keep, for every point x, an upper bound u(x) on its distance to its assigned center c, and a lower bound l(x, c′) on its distance to every other center c′. Two facts let us skip c′ without computing d(x, c′):

```text
if u(x) <= d(c, c')/2          then  d(x, c') >= d(c, c') - d(x, c) >= d(c, c') / 2 >= u(x) >= d(x, c)     c' is not closer
if u(x) <= l(x, c')            then  d(x, c') >= l(x, c') >= u(x) >= d(x, c)                              c' is not closer
```

After the centers move by δ(c), every bound stays valid if we loosen it by the movement: u(x) grows by δ(c) and each l(x, c′) shrinks by δ(c′). Late in the run, centers move very little, so most points skip nearly all comparisons. The price is memory for the n × k lower bounds. Count the distances:

```python
X_el, _ = make_blobs(4000, n_features=10, centers=12, cluster_std=2.5, random_state=0)
init_el = kmeans_plusplus_init(X_el, 12, np.random.default_rng(0))
c_l, lab_l, n_dist_l, it_l = lloyd_counting(X_el, init_el)
c_e, lab_e, n_dist_e, it_e = elkan(X_el, init_el)
print(f"Lloyd:  {it_l} passes, {n_dist_l:,} point-to-center distances")
print(f"Elkan:  {it_e} passes, {n_dist_e:,} distances ({1 - n_dist_e / n_dist_l:.1%} skipped)")
print("identical labels:", bool(np.array_equal(lab_l, lab_e)), "| centers agree to 1e-9:", bool(np.allclose(c_l, c_e, atol=1e-9)))
```

Expected output:

```text
Lloyd:  15 passes, 720,000 point-to-center distances
Elkan:  15 passes, 58,486 distances (91.9% skipped)
identical labels: True | centers agree to 1e-9: True
```

Same labels, same centers, same number of passes, and about 92% of the distance computations never happen. scikit-learn's `KMeans(algorithm="elkan")` is this algorithm; the default `"lloyd"` is usually faster for small k and few dimensions, where bound bookkeeping costs more than it saves.

### Step 11: color quantization and learning from few labels

Clustering is useful as a step inside other tasks. Two examples.

**Color quantization (image segmentation by color).** An image is a table with a row per pixel and three columns (red, green, blue). k-means on those rows picks k representative colors; replacing every pixel by the nearest one gives an image with only k colors, a form of compression, and it segments the image into regions of similar color. The error falls as k grows, until the palette starts to reproduce the noise:

```python
from cluster_semisup import make_toy_image, quantize_colors

image = make_toy_image()
print(f"image {image.shape}, noise variance {0.02 ** 2:.5f}")
for k in (2, 4, 8, 16, 32):
    quantized, mse_k = quantize_colors(image, k)
    print(f"k = {k:2d} colors: mean squared error {mse_k:.5f}  ({len(np.unique(quantized.reshape(-1, 3), axis=0))} distinct colors in the result)")
```

Expected output:

```text
image (64, 64, 3), noise variance 0.00040
k =  2 colors: mean squared error 0.01104  (2 distinct colors in the result)
k =  4 colors: mean squared error 0.00169  (4 distinct colors in the result)
k =  8 colors: mean squared error 0.00038  (8 distinct colors in the result)
k = 16 colors: mean squared error 0.00027  (16 distinct colors in the result)
k = 32 colors: mean squared error 0.00018  (32 distinct colors in the result)
```

The picture has four flat regions (sun and two hills, plus a sky that shades smoothly), and the error drops steeply until k reaches about 8. After that it keeps falling below the noise variance of 0.0004 that we added, which means the palette has started to reproduce noise instead of structure. The same elbow logic as Step 3 applies.

**Semi-supervised learning.** Labels are costly, and unlabelled data are plentiful. Suppose we can pay for 50 labels on the 1,258 training digits. Which 50? Random labels will miss some digits and over-sample others. Cluster the images into 50 groups and ask for the label of the *representative* image of each: the one closest to its cluster center. Then use the clustering to spread labels:

- **representative labels only:** train on the 50 labelled representatives;
- **propagate to the whole cluster:** give every image the label of its cluster's representative (a noisy label for some), and train on all of them;
- **propagate to the closest 20%:** only the 20% of each cluster nearest its center get the label (they are more likely to share it);
- **one round of active learning:** after training on the 20% set, find the 50 images the model is least sure about, pay for their true labels, and retrain.

```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from cluster_semisup import closest_fraction, least_confident, representative_indices

Xdg, ydg = load_digits(return_X_y=True)
Xdg = Xdg / 16
Xdg_tr, Xdg_te, ydg_tr, ydg_te = train_test_split(Xdg, ydg, test_size=0.3, random_state=0)

def accuracy(X_lab, y_lab):
    return LogisticRegression(max_iter=2000).fit(X_lab, y_lab).score(Xdg_te, ydg_te)

scores = {name: [] for name in ("50 random labels", "50 representative labels", "propagate to whole cluster",
                                "propagate to closest 20%", "20% + 50 active labels")}
for seed in range(10):
    km = KMeans(50, n_init=3, random_state=seed).fit(Xdg_tr)
    rep = representative_indices(Xdg_tr, km.cluster_centers_)
    random_idx = np.random.default_rng(seed).choice(len(Xdg_tr), 50, replace=False)
    propagated = ydg_tr[rep][km.labels_]                       # each image gets its cluster's representative label
    keep = closest_fraction(Xdg_tr, km.labels_, km.cluster_centers_, 0.2)
    model = LogisticRegression(max_iter=2000).fit(Xdg_tr[keep], propagated[keep])
    ask = least_confident(model.predict_proba(Xdg_tr), 50)
    scores["50 random labels"].append(accuracy(Xdg_tr[random_idx], ydg_tr[random_idx]))
    scores["50 representative labels"].append(accuracy(Xdg_tr[rep], ydg_tr[rep]))
    scores["propagate to whole cluster"].append(accuracy(Xdg_tr, propagated))
    scores["propagate to closest 20%"].append(accuracy(Xdg_tr[keep], propagated[keep]))
    scores["20% + 50 active labels"].append(accuracy(np.vstack([Xdg_tr[keep], Xdg_tr[ask]]), np.r_[propagated[keep], ydg_tr[ask]]))
for name, s in scores.items():
    print(f"{name:28s} test accuracy {np.mean(s):.3f} ± {np.std(s):.3f}")
print(f"{'all 1,258 labels':28s} test accuracy {accuracy(Xdg_tr, ydg_tr):.3f}")
```

Expected output:

```text
50 random labels             test accuracy 0.777 ± 0.026
50 representative labels     test accuracy 0.902 ± 0.011
propagate to whole cluster   test accuracy 0.930 ± 0.009
propagate to closest 20%     test accuracy 0.923 ± 0.006
20% + 50 active labels       test accuracy 0.933 ± 0.007
all 1,258 labels             test accuracy 0.961
```

Fifty well-chosen labels beat fifty random ones by more than ten points, because the clustering makes sure every region of the data is covered. Spreading each label over its cluster turns 50 training images into 1,258, at the cost of some wrong labels, and lifts accuracy to 0.93. Keeping only the 20% nearest each center reaches 0.92 from 272 images with cleaner labels. One active-learning round (paying for the 50 least-confident images) adds another point, and the fully labelled model reaches 0.96. scikit-learn's `LabelSpreading` is a library alternative: it builds a nearest-neighbour graph and lets the 50 labels flow along its edges.

```python
from sklearn.semi_supervised import LabelSpreading

km = KMeans(50, n_init=3, random_state=0).fit(Xdg_tr)
rep = representative_indices(Xdg_tr, km.cluster_centers_)
partial = np.full(len(Xdg_tr), -1)                             # -1 means unlabelled
partial[rep] = ydg_tr[rep]
spread = LabelSpreading(kernel="knn", n_neighbors=7).fit(Xdg_tr, partial)
print(f"LabelSpreading with the same 50 labels: test accuracy {spread.score(Xdg_te, ydg_te):.3f}")
```

Expected output:

```text
LabelSpreading with the same 50 labels: test accuracy 0.972
```

With the same 50 labels this beats even the logistic regression trained on all labels, because a neighbour graph suits digit images better than a linear boundary does.

### Step 12: spectral clustering and other algorithms

k-means and Ward assume compact blobs; DBSCAN follows density. **Spectral clustering** takes a different route: it builds a similarity graph over the points and cuts it into pieces, so it can separate shapes that are connected paths, such as two interleaved half-moons. The steps (Ng, Jordan and Weiss 2001):

1. Similarity (affinity) W_ij = exp(−γ‖xᵢ − xⱼ‖²), with W_ii = 0.
2. Degree matrix D = diag(Σⱼ W_ij) and the normalized Laplacian L = I − D^(−1/2) W D^(−1/2).
3. The eigenvectors of the k smallest eigenvalues of L, as columns; normalize each row to length 1.
4. Run k-means on those rows.

Why it works: if the graph falls into k disconnected pieces, L has k eigenvalues equal to 0 whose eigenvectors are constant on each piece, so every point of a piece maps to the same point. Weak connections between pieces perturb this only slightly, and k-means separates the mapped clumps easily even when the original shapes were curved.

```python
from sklearn.cluster import SpectralClustering
from clustering_scratch import spectral_clustering

Xmoon, ymoon = make_moons(400, noise=0.06, random_state=0)
ours = spectral_clustering(Xmoon, 2, gamma=30)
lib = SpectralClustering(2, affinity="rbf", gamma=30, random_state=0).fit_predict(Xmoon)
km_moon = KMeans(2, n_init=10, random_state=0).fit_predict(Xmoon)
print(f"spectral (scratch) vs true moons ARI {adjusted_rand_score(ymoon, ours):.3f}")
print(f"spectral (scratch) vs sklearn   ARI {adjusted_rand_score(lib, ours):.3f}")
print(f"k-means vs true moons           ARI {adjusted_rand_score(ymoon, km_moon):.3f}")
```

Expected output:

```text
spectral (scratch) vs true moons ARI 1.000
spectral (scratch) vs sklearn   ARI 1.000
k-means vs true moons           ARI 0.274
```

Spectral clustering recovers the moons exactly and agrees with scikit-learn; k-means cuts them in half. The costs are an n × n affinity matrix and an eigendecomposition (O(n²) memory and about O(n³) time here), so it suits thousands of points, not millions, and γ must be chosen well. Four other algorithms complete the toolbox. Here is how each does on the same moons:

```python
from sklearn.cluster import HDBSCAN, AffinityPropagation, Birch, MeanShift

others = {
    "BIRCH (n_clusters=2)": Birch(n_clusters=2),
    "mean shift (bandwidth 0.5)": MeanShift(bandwidth=0.5),
    "affinity propagation": AffinityPropagation(damping=0.9, random_state=0),
    "HDBSCAN (min size 20)": HDBSCAN(min_cluster_size=20, copy=True),
}
for name, algo in others.items():
    lab = algo.fit_predict(Xmoon)
    print(f"{name:28s} clusters found {len(set(lab)) - (1 if -1 in lab else 0):2d}   ARI vs true moons {adjusted_rand_score(ymoon, lab):.3f}")
```

Expected output:

```text
BIRCH (n_clusters=2)         clusters found  2   ARI vs true moons 0.219
mean shift (bandwidth 0.5)   clusters found  6   ARI vs true moons 0.286
affinity propagation         clusters found 14   ARI vs true moons 0.142
HDBSCAN (min size 20)        clusters found  2   ARI vs true moons 0.985
```

- **BIRCH** (Zhang et al. 1996) summarizes the data in a tree of small cluster summaries (a CF-tree) in one pass and then clusters the summaries, so it fits huge data in memory limits. Like k-means it assumes round clusters, hence the poor score here.
- **Mean shift** moves every point uphill toward the nearest density peak (the mode) of a kernel density estimate with a given bandwidth; the number of clusters is the number of modes found. Too small a bandwidth finds many modes, as here.
- **Affinity propagation** (Frey and Dueck 2007) lets points exchange messages to elect *exemplars*, actual data points that represent the others, so k need not be given; it costs O(n²) and tends to find many small clusters unless tuned.
- **HDBSCAN** (Campello et al. 2013) extends DBSCAN to clusters of varying density by building a hierarchy over all density levels and keeping the stable clusters, so no single eps is needed. It finds the moons here with only a minimum cluster size, and it is the clustering step in topic modeling pipelines ([12.6](../../12-llms/06-topic-modeling/README.md)).

## Use it

scikit-learn's `KMeans` runs the same Lloyd iteration. Give it our k-means++ starting centers and `n_init=1` and it must land on the same solution. `AgglomerativeClustering`, SciPy's `linkage` (which returns the full merge tree), `DBSCAN` and `silhouette_score` are the library versions of the other pieces.

```python
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score as sk_silhouette
from scipy.cluster.hierarchy import linkage as scipy_linkage

init = kmeans_plusplus_init(X4, 4, np.random.default_rng(0))
ours_c, ours_lab, ours_J, ours_iter = lloyd(X4, init)
sk_km = KMeans(n_clusters=4, init=init, n_init=1, tol=0.0).fit(X4)
print(f"KMeans: inertia ours {ours_J:.4f} vs sklearn {sk_km.inertia_:.4f}, "
      f"centers agree to 1e-12: {np.allclose(ours_c, sk_km.cluster_centers_, atol=1e-12, rtol=0)}")

for link in ["single", "ward"]:
    lab, merges = agglomerative(Xm, 2, link)
    sk_lab = AgglomerativeClustering(n_clusters=2, linkage=link).fit_predict(Xm)
    Z = scipy_linkage(Xm, method=link)
    heights_diff = np.abs(np.array([m[2] for m in merges]) - Z[:, 2]).max()
    print(f"{link:>6}: ARI ours vs sklearn {adjusted_rand_score(lab, sk_lab):.3f}, "
          f"merge heights agree with scipy to 1e-9: {heights_diff < 1e-9}")

sk_db = DBSCAN(eps=0.2, min_samples=5).fit_predict(Xn)
print("DBSCAN identical labels:", np.array_equal(sk_db, labels))
print(f"silhouette ours {silhouette_score(X4, ours_lab):.6f} vs sklearn {sk_silhouette(X4, ours_lab):.6f}")
```

Expected output:

```text
KMeans: inertia ours 702.6645 vs sklearn 702.6645, centers agree to 1e-12: True
single: ARI ours vs sklearn 1.000, merge heights agree with scipy to 1e-9: True
  ward: ARI ours vs sklearn 1.000, merge heights agree with scipy to 1e-9: True
DBSCAN identical labels: True
silhouette ours 0.500283 vs sklearn 0.500283
```

On a real dataset, scale first. The iris flowers have four measurements in centimetres; k-means with k = 3 recovers the three species fairly well.

```python
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Xi, yi = load_iris(return_X_y=True)
pipe = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=0))
lab_i = pipe.fit_predict(Xi)
print(f"iris, k-means k=3: ARI vs species {adjusted_rand_score(yi, lab_i):.3f}")
for k in [2, 3, 4]:
    lab_k = make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=0)).fit_predict(Xi)
    print(f"  k={k}: silhouette {sk_silhouette(StandardScaler().fit_transform(Xi), lab_k):.3f}")
```

Expected output:

```text
iris, k-means k=3: ARI vs species 0.620
  k=2: silhouette 0.582
  k=3: silhouette 0.460
  k=4: silhouette 0.387
```

The silhouette prefers k = 2, because two of the three species (versicolor and virginica) overlap heavily and look like one blob, while setosa is far away. The "true" number of groups depends on what you want them for; the silhouette only measures geometric separation.

## Common mistakes

- **Not scaling features.** Euclidean distance on raw features lets the largest-valued column decide the clusters. Standardize, or choose units on purpose.
- **Trusting one k-means run.** Lloyd finds a local minimum. Use k-means++ and several restarts (`n_init`), and compare inertias.
- **Using k-means on non-convex shapes or with outliers.** It will cut crescents and give outliers their own center or drag a center toward them. Try DBSCAN or single/average linkage, or remove outliers first.
- **Choosing k by inertia alone.** Inertia always improves with more clusters; it reaches 0 at k = n. Look for an elbow, use the silhouette, and above all check that the clusters mean something.
- **Reading clusters as ground truth.** Every method returns clusters, even on uniform noise. Check stability (rerun on bootstrap samples or with different seeds) before acting on them.

## Summary

- k-means minimizes inertia Σ‖xᵢ − μ_c(i)‖² by alternating nearest-center assignment and mean updates; it converges to a local minimum, so seed with k-means++ and restart.
- k-means clusters are convex (Voronoi cells) and favour round, similar-sized blobs; scale features first.
- Agglomerative clustering merges the closest pair of clusters n − 1 times; single, complete, average and Ward linkage define "closest" and give very different shapes.
- DBSCAN grows clusters from core points (≥ `min_samples` neighbours within ε), finds arbitrary shapes and labels low-density points as noise, but struggles with clusters of different densities.
- Silhouette s = (b − a)/max(a, b) scores separation without labels; ARI compares with known labels.
- Interpret clusters by size and by centres mapped back to original units (inverse-transform the scaler; for k-means these equal the raw per-cluster means). A tiny cluster is often outliers, and naming clusters is a domain step.
- Gower's distance averages per-feature dissimilarities (range-scaled for numbers, 0/1 for categories) and feeds any distance-matrix method. One-hot plus k-means gives categories many votes; Gower makes the per-feature weights explicit.
- Read a dendrogram by fusion height, not by horizontal neighbourhood: neighbours in the drawing can fuse high, and any two branches can be swapped. Centroid linkage can produce inversions (a later merge lower than an earlier one); single, complete, average and Ward cannot (Step 8).
- Correlation distance (1 − corr) clusters profiles by shape and ignores volume; unscaled variables with large spread dominate Euclidean distance, so standardize (and weight deliberately) before clustering (Step 8).
- Validate a clustering by subsample stability (adjusted Rand index against the full-data clustering, highest at the true k, though not a proof), watch for outliers that drag centres, and in p ≫ n data cluster a few principal component scores (Step 9).
- Mini-batch k-means updates centers from random batches with step 1/count and lands within a fraction of a percent of Lloyd's inertia; Elkan's bounds give the identical result with far fewer distance computations.
- k-means on pixel colors does color quantization; clustering plus a few labels (representative images, propagation, an active-learning round) gets much further than the same number of random labels.
- Spectral clustering cuts a similarity graph using the smallest eigenvectors of the normalized Laplacian and separates non-convex shapes; BIRCH, mean shift, affinity propagation and HDBSCAN suit large data, mode-seeking, exemplar-based clustering and varying density.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137. https://doi.org/10.1109/TIT.1982.1056489
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
- Arthur, D., Vassilvitskii, S. (2007). k-means++: the advantages of careful seeding. *Proceedings of the 18th ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 1027–1035.
- Ester, M., Kriegel, H.-P., Sander, J., Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of KDD-96*, 226–231.
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845
- Hubert, L., Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218. https://doi.org/10.1007/BF01908075
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 12.4, "Clustering Methods".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 8, "Unsupervised Learning Techniques".
- Gower, J. C. (1971). A general coefficient of similarity and some of its properties. *Biometrics*, 27(4), 857–871.
- Huang, Z. (1998). Extensions to the k-means algorithm for clustering large data sets with categorical values. *Data Mining and Knowledge Discovery*, 2, 283–304 (k-prototypes).
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 7, sections "Interpreting the Clusters", "Categorical Data and Gower's Distance" and "Problems with Clustering Mixed Data".
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 12.4.2 (hierarchical clustering) and 12.5.4 (a gene-expression clustering lab).
- Sculley, D. (2010). Web-scale k-means clustering. *Proceedings of the 19th International Conference on World Wide Web*, 1177–1178. https://doi.org/10.1145/1772690.1772862
- Elkan, C. (2003). Using the triangle inequality to accelerate k-means. *Proceedings of the 20th ICML*, 147–153.
- Ng, A. Y., Jordan, M. I., Weiss, Y. (2001). On spectral clustering: analysis and an algorithm. *Advances in Neural Information Processing Systems 14*.
- Zhang, T., Ramakrishnan, R., Livny, M. (1996). BIRCH: an efficient data clustering method for very large databases. *ACM SIGMOD Record*, 25(2), 103–114. https://doi.org/10.1145/235968.233324
- Frey, B. J., Dueck, D. (2007). Clustering by passing messages between data points. *Science*, 315(5814), 972–976. https://doi.org/10.1126/science.1136800
- Campello, R. J. G. B., Moulavi, D., Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD 2013*, LNCS 7819, 160–172. https://doi.org/10.1007/978-3-642-37456-2_14
