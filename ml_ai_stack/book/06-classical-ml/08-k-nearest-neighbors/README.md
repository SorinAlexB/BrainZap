# 6.8 k-nearest neighbors

> Track: **Core** · Time: ~70 min · Prerequisites: [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [6.3 Bias, variance, and overfitting](../03-bias-variance-and-overfitting/README.md), [6.7 Cross-validation and hyperparameter tuning](../07-cross-validation-and-tuning/README.md)
>
> You will be able to: classify and regress with k-nearest neighbors by hand and in NumPy, match scikit-learn's predictions exactly, choose k by cross-validation, explain why features must be scaled, and say when the curse of dimensionality makes neighbors meaningless.

**Origin.** Fix and Hodges described the nearest-neighbor rule in a 1951 technical report for the US Air Force School of Aviation Medicine, as a way to classify without assuming a distribution, and proved it consistent. Cover and Hart (1967) showed that, with unlimited data, the single-nearest-neighbor rule makes at most twice as many errors as the best possible classifier ([references](#references)).

## Why this matters

k-nearest neighbors (kNN) is the simplest model that learns any shape of boundary: it stores the training set and, for a new point, looks at the k most similar stored points. It is a strong baseline, the engine behind "customers like you also bought" and behind the vector search that retrieval-augmented LLMs use (Part 13). It is also the cleanest place to see three facts that matter for every model: one knob (k) moves you along the bias-variance curve, a model that measures distances is at the mercy of the units of your features, and in many dimensions "near" stops meaning anything.

## Intuition

Six labelled points in the plane and one new point q = (3, 2). Who are q's neighbours?

| point | x₁ | x₂ | label | distance to q |
| --- | --- | --- | --- | --- |
| P6 | 4 | 2 | blue | 1.000 |
| P3 | 4 | 1 | blue | √2 ≈ 1.414 |
| P1 | 1 | 2 | red | 2.000 |
| P2 | 2 | 4 | red | √5 ≈ 2.236 |
| P5 | 3 | 5 | red | 3.000 |
| P4 | 6 | 3 | blue | √10 ≈ 3.162 |

The rows are sorted by Euclidean distance, √((x₁ − 3)² + (x₂ − 2)²). Now vote:

- k = 1: the nearest point, P6, is blue, so q is blue.
- k = 3: P6, P3, P1 are 2 blue and 1 red, so blue, with estimated P(blue) = 2/3.
- k = 5: three red against two blue, so red.

The answer depends on k. Small k follows the local detail (and the local noise); large k averages over a wide area and smooths the boundary away. With k = n, every query gets the majority class of the whole training set.

There is no training step: `fit` only stores the data. All the work, the distance to every stored point, happens at prediction time. That is why kNN is called a **lazy** or **instance-based** learner, and it is **nonparametric**: the "model" is the whole training set and grows with it ([6.1](../01-what-is-learning/README.md)).

## The idea, precisely

### The rule

Training data: n points x₁, ..., xₙ in ℝᵈ with labels y₁, ..., yₙ. For a query x, let N_k(x) be the indices of the k training points closest to x under a distance d(·, ·).

```text
classification:  p̂(c | x) = (1/k) Σ_{i ∈ N_k(x)} 1[y_i = c]        predict argmax_c p̂(c | x)
regression:      ŷ(x)     = (1/k) Σ_{i ∈ N_k(x)} y_i
```

1[·] is 1 when the condition holds and 0 otherwise. Both estimates replace "the average of y among points exactly equal to x", which we cannot compute because we rarely see x twice, with "the average of y among points close to x". If the Bayes classifier ([6.1](../01-what-is-learning/README.md)) predicts the class with the largest P(c | x), kNN estimates that probability locally and plugs it in.

**Distance weighting.** A common variant gives each neighbour the weight w_i = 1/d(x, x_i), so closer neighbours count more:

```text
p̂(c | x) = Σ_{i ∈ N_k} w_i 1[y_i = c] / Σ_{i ∈ N_k} w_i          ŷ(x) = Σ w_i y_i / Σ w_i
```

In the example with k = 5, blue gets 1/1 + 1/1.414 = 1.707 and red gets 1/2 + 1/2.236 + 1/3 = 1.280, so the weighted vote says blue, unlike the plain vote. If the query coincides with a training point (distance 0), that point's label wins outright. A consequence: with distance weights, every training point predicts its own label, so training accuracy is 100% for any k and tells you nothing.

### Distances

The usual family is the **Minkowski** distance with parameter p ≥ 1:

```text
d_p(a, b) = ( Σ_j |a_j − b_j|^p )^(1/p)
p = 2: Euclidean     p = 1: Manhattan (sum of absolute gaps)     p → ∞: Chebyshev, max_j |a_j − b_j|
```

For p = 2 there is a fast way to get all n_q × n distances at once: ‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b, so one matrix product `A @ B.T` does the expensive part. Rounding can make the result very slightly negative, so clip at 0 before the square root.

### Scale is part of the model

Every distance adds up gaps across features, so a feature measured in large units dominates. If x₁ is income in euros (spread ~10,000) and x₂ is age in years (spread ~10), the Euclidean distance is essentially the income gap and age is ignored. The standard fix is to **standardize** each feature, z = (x − mean)/std, using the mean and std of the training data only (fitting them on all data leaks test information, [6.7](../07-cross-validation-and-tuning/README.md)). Standardizing is a modelling choice, not a law: it says "one standard deviation of every feature matters equally". If you know that some features matter more, scale them up.

### k and the bias-variance trade-off

k is the only important knob. With k = 1 the prediction at a training point is its own label: training error is 0 and the boundary wraps around every noisy point (low bias, high variance). As k grows, each prediction averages more points from a wider neighbourhood (lower variance, higher bias, because the far neighbours come from regions where P(c | x) is different). A useful measure of complexity is the **effective number of parameters** n/k: the data are, roughly, split into n/k neighbourhoods, each with its own estimate ([Hastie et al. 2009](#references), Section 2.3.2). So larger k means a *simpler* model, the opposite direction of a polynomial degree. Choose k by cross-validation ([6.7](../07-cross-validation-and-tuning/README.md)); odd k avoids tied votes between two classes.

**How good can it get?** Let R* be the Bayes error, the lowest error any classifier can reach. Cover and Hart proved that as n → ∞ the 1-NN error R satisfies, for K classes,

```text
R* ≤ R ≤ R* (2 − K R* / (K − 1))  ≤  2 R*
```

The intuition for two classes: in the limit the nearest neighbour sits at the query's location, so its label is an independent draw from the same P(c | x); with η = P(class 1 | x), the two disagree with probability 2η(1 − η), which is at most twice min(η, 1 − η), the Bayes error at x. With k → ∞ and k/n → 0 at the same time, kNN's error tends to R* itself (Stone 1977). These are statements about infinite data, which is exactly what high dimensions deny you.

### The curse of dimensionality

Two facts about uniform data in the unit cube [0, 1]ᵈ ([Hastie et al. 2009](#references), Section 2.5):

1. **Neighbourhoods are not local.** A sub-cube that contains a fraction r of the data has edge length r^(1/d). To capture 1% of the data you need an edge of 0.01 in one dimension, 0.1 in two, 0.63 in ten and 0.955 in a hundred. The "10 nearest neighbours" of a point in 100 dimensions are spread over almost the whole range of every feature.
2. **Distances concentrate.** For many distributions, as d grows the ratio (farthest − nearest)/nearest of the distances from a query to the data goes to 0 ([Beyer et al. 1999](#references)). When every point is about equally far away, "nearest" is decided by noise.

Real data are rarely uniform: images or text embeddings live near low-dimensional structures, which is why kNN on them can still work. But a kNN on 200 raw columns, most of them irrelevant, will usually be poor. Feature selection, PCA ([6.15](../15-pca/README.md)) or a learned embedding comes first.

### Cost

Brute force costs O(n·d) per query and no training. A **k-d tree** ([Bentley 1975](#references)) splits the space recursively along one coordinate at a time, like a decision tree without labels. A query first descends to the leaf that contains it, then backtracks only into cells that could hold a closer point than the current k-th best. In low dimensions this skips most of the data (roughly O(log n) per query for well-spread data); in high dimensions almost no cell can be ruled out and it degrades to brute force. **Ball trees** do the same with nested balls and cope somewhat better with moderate d. For millions of vectors in hundreds of dimensions, systems use **approximate** nearest-neighbour indexes (graph-based such as HNSW, or quantization-based), which trade a little recall for orders of magnitude in speed; Part 13 uses them for retrieval.

## Build it

The code is in [`src/knn_scratch.py`](src/knn_scratch.py): `pairwise_distances`, `kneighbors` (brute-force search), `KNNClassifier`, `KNNRegressor`, a small `KDTree`, and two helpers for the curse of dimensionality.

### Step 1: the six-point example

```python
import numpy as np
from knn_scratch import KNNClassifier, kneighbors, pairwise_distances

X_toy = np.array([[1, 2], [2, 4], [4, 1], [6, 3], [3, 5], [4, 2]], dtype=float)
names = np.array(["P1", "P2", "P3", "P4", "P5", "P6"])
color = np.array(["red", "red", "blue", "blue", "red", "blue"])
q = np.array([[3.0, 2.0]])

dist, idx = kneighbors(X_toy, q, k=6)
print("order:", names[idx[0]].tolist())
print("distances:", dist[0].round(3).tolist())
for k in [1, 3, 5]:
    for w in ["uniform", "distance"]:
        clf = KNNClassifier(k=k, weights=w).fit(X_toy, color)
        p = clf.predict_proba(q)[0]
        print(f"k={k} {w:>8}: P(blue)={p[0]:.3f}  ->  {clf.predict(q)[0]}")
print("Manhattan distances:", pairwise_distances(q, X_toy, p=1)[0].tolist())
```

Expected output:

```text
order: ['P6', 'P3', 'P1', 'P2', 'P5', 'P4']
distances: [1.0, 1.414, 2.0, 2.236, 3.0, 3.162]
k=1  uniform: P(blue)=1.000  ->  blue
k=1 distance: P(blue)=1.000  ->  blue
k=3  uniform: P(blue)=0.667  ->  blue
k=3 distance: P(blue)=0.773  ->  blue
k=5  uniform: P(blue)=0.400  ->  red
k=5 distance: P(blue)=0.571  ->  blue
Manhattan distances: [2.0, 3.0, 2.0, 4.0, 3.0, 1.0]
```

`classes_` are sorted alphabetically, so column 0 of `predict_proba` is blue. The plain vote flips to red at k = 5; the distance-weighted vote stays blue because the two nearest points are blue. Under the Manhattan distance P1 and P3 tie at 2 (and P2 and P5 at 3), so the neighbour order, and possibly the vote, depends on how ties are broken. Our `kneighbors` keeps the lower index; scikit-learn makes no promise about the order of tied neighbours, so with tied distances do not rely on any particular order.

### Step 2: scaling decides what "near" means

The wine dataset has 178 wines from three cultivars and 13 chemical measurements. Their standard deviations range from 0.12 to over 300, because "proline" is measured in mg/L and is in the hundreds.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

wine = load_wine()
print("feature std:", wine.data.std(axis=0).round(2).tolist())
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(wine.data, wine.target, test_size=0.3,
                                              random_state=0, stratify=wine.target)
scaler = StandardScaler().fit(Xw_tr)              # mean and std from the training rows only
Zw_tr, Zw_te = scaler.transform(Xw_tr), scaler.transform(Xw_te)
for k in [1, 5]:
    raw = (KNNClassifier(k).fit(Xw_tr, yw_tr).predict(Xw_te) == yw_te).mean()
    std = (KNNClassifier(k).fit(Zw_tr, yw_tr).predict(Zw_te) == yw_te).mean()
    print(f"k={k}: test accuracy raw {raw:.3f}, standardized {std:.3f}")
```

Expected output:

```text
feature std: [0.81, 1.11, 0.27, 3.33, 14.24, 0.62, 1.0, 0.12, 0.57, 2.31, 0.23, 0.71, 314.02]
k=1: test accuracy raw 0.722, standardized 1.000
k=5: test accuracy raw 0.722, standardized 0.963
```

On raw features the distance is almost entirely the proline gap, and the model throws away the other twelve measurements; standardizing lifts test accuracy from 72% to 96-100%. Every method built on distances shares this weakness (k-means in [6.14](../14-clustering/README.md), SVMs with an RBF kernel in [6.13](../13-support-vector-machines/README.md)); trees ignore units entirely ([6.10](../10-decision-trees/README.md)).

### Step 3: choosing k

`make_moons` draws two interleaved half circles with Gaussian noise, so the best boundary is curved and the classes overlap. We train on 300 points, choose k by 5-fold cross-validation on those 300, and keep 5,000 fresh points to see the true test accuracy (a luxury you never have in practice).

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import StratifiedKFold

Xm, ym = make_moons(n_samples=5300, noise=0.4, random_state=0)
Xm_tr, ym_tr, Xm_te, ym_te = Xm[:300], ym[:300], Xm[300:], ym[300:]
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xm_tr, ym_tr))

print("    k  n/k   train   5-fold CV   test")
for k in [1, 3, 5, 9, 15, 25, 45, 75, 149]:
    model = KNNClassifier(k).fit(Xm_tr, ym_tr)
    cv = np.mean([(KNNClassifier(k).fit(Xm_tr[a], ym_tr[a]).predict(Xm_tr[b]) == ym_tr[b]).mean()
                  for a, b in folds])
    print(f"{k:>5}  {300 // k:>3}   {(model.predict(Xm_tr) == ym_tr).mean():.3f}   "
          f"{cv:.3f}       {(model.predict(Xm_te) == ym_te).mean():.3f}")
```

Expected output:

```text
    k  n/k   train   5-fold CV   test
    1  300   1.000   0.847       0.807
    3  100   0.903   0.860       0.839
    5   60   0.903   0.870       0.844
    9   33   0.893   0.863       0.853
   15   20   0.870   0.857       0.859
   25   12   0.870   0.857       0.857
   45    6   0.863   0.870       0.856
   75    4   0.863   0.860       0.851
  149    2   0.837   0.827       0.825
```

Read the columns from left to right. Training accuracy is 1.000 at k = 1 (each point is its own neighbour) and falls as k grows. Test accuracy rises from 0.81 to a plateau around 0.85-0.86 for k between 9 and 45 and falls again once neighbourhoods span half the data (k = 149 of 300 points). Cross-validation finds the plateau but not its exact top: it peaks at k = 5 and k = 45 (0.870 each), because with 300 points one point is 0.3% of accuracy and several k values are within noise of each other. Picking any k from 9 to 45 is fine; picking k = 1 costs 5 points of accuracy.

### Step 4: regression and distance weights

The same rule averages numbers instead of votes. Fit a noisy sine wave and look at test error.

```python
from knn_scratch import KNNRegressor

rng = np.random.default_rng(0)
x_tr = rng.uniform(0, 6, 200)
y_tr = np.sin(x_tr) + rng.normal(0, 0.3, 200)
x_te = rng.uniform(0, 6, 2000)
y_te = np.sin(x_te) + rng.normal(0, 0.3, 2000)

print("    k   test MSE uniform   test MSE distance")
for k in [1, 5, 15, 40, 100]:
    mse = [np.mean((KNNRegressor(k, weights=w).fit(x_tr[:, None], y_tr).predict(x_te[:, None]) - y_te) ** 2)
           for w in ["uniform", "distance"]]
    print(f"{k:>5}   {mse[0]:>16.3f}   {mse[1]:>17.3f}")
```

Expected output:

```text
    k   test MSE uniform   test MSE distance
    1              0.186               0.186
    5              0.106               0.123
   15              0.093               0.111
   40              0.109               0.107
  100              0.167               0.110
```

The noise variance is 0.3² = 0.09, the floor no model can beat. k = 1 copies the noise of the nearest training point, so its test MSE is about twice the floor (the error of the neighbour's noise plus the error of the new point's noise). k = 15 gets close to the floor. With k = 100, half the training set, each average spans a large part of a period of the sine, and the predictions are flattened toward 0: bias. Distance weighting rescues a k that is too large, because it lets the nearest points dominate the wide neighbourhood; at a well-chosen k it is slightly worse here, since it gives extra weight to the noise of the closest point.

### Step 5: the curse of dimensionality, measured

```python
from knn_scratch import distance_contrast, edge_length_for_fraction

rng = np.random.default_rng(0)
print("    d   edge for 1% of data   (farthest - nearest) / nearest")
for d in [1, 2, 10, 100, 1000]:
    contrast = np.median([distance_contrast(1000, d, rng) for _ in range(20)])
    print(f"{d:>5}   {edge_length_for_fraction(0.01, d):>19.3f}   {contrast:>30.3f}")
```

Expected output:

```text
    d   edge for 1% of data   (farthest - nearest) / nearest
    1                 0.010                         1607.444
    2                 0.100                          116.231
   10                 0.631                            3.030
  100                 0.955                            0.443
 1000                 0.995                            0.121
```

Each contrast value is the median over 20 random queries against 1,000 uniform points. In one dimension the farthest point is more than a thousand times farther than the nearest; in 1,000 dimensions it is only about 12% farther. Combined with the first column, this is why kNN on many raw features fails: the neighbourhood is huge and every point is about equally near.

### Step 6: a k-d tree finds the same neighbours with less work

```python
from knn_scratch import KDTree

rng = np.random.default_rng(1)
for d in [3, 30]:
    X_big = rng.normal(size=(20000, d))
    tree = KDTree(X_big, leaf_size=10)
    query = rng.normal(size=d)
    d_tree, i_tree = tree.query(query, k=5)
    d_brute, i_brute = kneighbors(X_big, query[None, :], k=5)
    print(f"d={d:>2}: same neighbours as brute force: {np.array_equal(i_tree, i_brute[0])}, "
          f"distances computed: {tree.n_distance_evals} of 20000")
```

Expected output:

```text
d= 3: same neighbours as brute force: True, distances computed: 97 of 20000
d=30: same neighbours as brute force: True, distances computed: 20000 of 20000
```

In 3 dimensions the tree computes about a hundred distances instead of 20,000. In 30 dimensions it still returns the exact answer but has to check every point: the splitting planes are almost never farther away than the 5th-nearest neighbour, the curse of dimensionality again.



### Step 7: kNN as a feature engine

kNN is rarely the final model, but its output makes a good *input* to another one. A logistic regression draws one straight boundary; kNN knows about local pockets of one class. Give the logistic model a new column, "the share of class 1 among this row's k nearest neighbours", and it can combine a global linear trend with local evidence. This is a small case of **stacking**: one model's predictions become features of the next.

The column adds something the raw features cannot express, namely a nonlinear, locally estimated class probability, so it is new information rather than a duplicate of a column the model already has. The one rule that makes or breaks it: **the feature for a training row must not be computed with that row's own label.** If you fit kNN on all the training rows and then score those same rows, each row is its own nearest neighbour and votes for itself; the feature then leaks the answer, the downstream model learns to trust it far too much, and it fails on new data. The fix is **out-of-fold** prediction: split the training rows into folds and score each fold with a kNN fitted on the other folds. New rows at prediction time are scored by a kNN fitted on all the training rows, which matches how the out-of-fold values were made.

```python
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from knn_features import in_fold_knn_feature, oof_knn_feature, stacked_cv_auc, training_auc

Xk, yk = make_moons(n_samples=1000, noise=0.3, random_state=1)
f_oof = oof_knn_feature(Xk, yk, k=5)
f_in = in_fold_knn_feature(Xk, yk, k=5)

# the label of row 0 changes the in-fold feature of row 0, but not its out-of-fold feature
y_flip = yk.copy()
y_flip[0] = 1 - y_flip[0]
print("row 0 feature, in-fold  : ", round(f_in[0], 3), "->", round(in_fold_knn_feature(Xk, y_flip, 5)[0], 3))
print("row 0 feature, out-of-fold:", round(f_oof[0], 3), "->", round(oof_knn_feature(Xk, y_flip, 5)[0], 3))

print(f"training AUC with the feature: in-fold {training_auc(Xk, yk, f_in):.3f}, out-of-fold {training_auc(Xk, yk, f_oof):.3f}")
print(f"with k = 1 the in-fold feature is the label itself: {training_auc(Xk, yk, in_fold_knn_feature(Xk, yk, 1)):.3f}")

base, honest = stacked_cv_auc(Xk, yk, k=5)
_, leaky = stacked_cv_auc(Xk, yk, k=5, leaky=True)
print(f"held-out AUC: logistic alone {base:.3f}, + out-of-fold kNN feature {honest:.3f}, + in-fold feature {leaky:.3f}")

# scikit-learn builds the same thing for you
stack = StackingClassifier([("knn", KNeighborsClassifier(5))], final_estimator=LogisticRegression(),
                           passthrough=True, cv=5, stack_method="predict_proba")
auc = cross_val_score(stack, Xk, yk, cv=5, scoring="roc_auc").mean()
print(f"StackingClassifier (kNN probabilities + raw features -> logistic): CV AUC {auc:.3f}")
```

Expected output:

```text
row 0 feature, in-fold  :  1.0 -> 0.8
row 0 feature, out-of-fold: 1.0 -> 1.0
training AUC with the feature: in-fold 0.977, out-of-fold 0.947
with k = 1 the in-fold feature is the label itself: 1.000
held-out AUC: logistic alone 0.926, + out-of-fold kNN feature 0.947, + in-fold feature 0.945
StackingClassifier (kNN probabilities + raw features -> logistic): CV AUC 0.946
```

The out-of-fold feature lifts the held-out AUC of the logistic model by about 0.02, because the moons are curved and a line cannot follow them. The in-fold feature inflates the *training* AUC (and at k = 1 it simply copies the label, giving 1.000), so any score or tuning decision made on the training rows is misleading. On held-out rows the damage is small here because the final model is a plain logistic regression with one extra column; a flexible final model such as boosted trees would latch onto the leaked column and generalise worse. Use the out-of-fold version always, so the question never arises. `StackingClassifier` applies the same recipe: `cv=5` produces the out-of-fold predictions for the training set, the final estimator is fitted on them, and `passthrough=True` keeps the raw features alongside. Chapter [6.12](../12-gradient-boosting/README.md) (Step 6) builds stacking from scratch and compares it with `StackingClassifier`; the same feature also works as an extra column for a boosted tree model.

### Step 8: against a straight line

kNN is **nonparametric**: it assumes nothing about the shape of the regression function. Linear regression is **parametric**: it assumes a straight line and estimates a handful of numbers. Which one wins depends on how wrong the assumption is and on how many features there are. The experiment uses 100 training points, 5,000 test points and noise standard deviation 0.5 (so the best possible test MSE is 0.25), with a truth f(x₁) = 1 + 2x₁ + c·(x₁² − 1/3) on x₁ in [−1, 1]. The curvature c is 0 for a straight line. For kNN we report the best k on the test set among nine values, which flatters it, and still the comparison is informative. Means over 8 data sets; the code is in [`knn_vs_linear.py`](src/knn_vs_linear.py).

```python
from knn_vs_linear import compare

print("One feature (p = 1), growing curvature c:")
print(f"{'c':>5} {'OLS MSE':>8} {'best-k kNN MSE':>15} {'typical best k':>15}")
for c in (0.0, 0.3, 0.6, 1.5):
    ols_mse, knn_mse, k_med = compare(0, c, n_train=100, n_test=5000, n_reps=8, seed=0)
    print(f"{c:>5} {ols_mse:>8.3f} {knn_mse:>15.3f} {k_med:>15.0f}")

print("Strong curvature c = 1.5 and extra pure-noise features:")
print(f"{'p':>5} {'OLS MSE':>8} {'best-k kNN MSE':>15} {'kNN / OLS':>10}")
for n_noise in (0, 1, 2, 3, 10, 20):
    ols_mse, knn_mse, _ = compare(n_noise, 1.5, n_train=100, n_test=5000, n_reps=8, seed=0)
    print(f"{1 + n_noise:>5} {ols_mse:>8.3f} {knn_mse:>15.3f} {knn_mse / ols_mse:>10.2f}")
```

Expected output:

```text
One feature (p = 1), growing curvature c:
    c  OLS MSE  best-k kNN MSE  typical best k
  0.0    0.256           0.275              12
  0.3    0.264           0.274              12
  0.6    0.289           0.275              12
  1.5    0.463           0.278              12
Strong curvature c = 1.5 and extra pure-noise features:
    p  OLS MSE  best-k kNN MSE  kNN / OLS
    1    0.463           0.278       0.60
    2    0.466           0.341       0.73
    3    0.469           0.407       0.87
    4    0.478           0.545       1.14
   11    0.513           0.972       1.89
   21    0.561           1.256       2.24
```

First table. With a straight-line truth the straight-line model wins: its 2 parameters are exactly right, so it has almost no variance, while kNN averages over a neighbourhood and pays for it with a little extra variance and bias. As the true curve bends, linear regression's bias grows (nothing can fix a line that cannot bend) and kNN's best error stays almost flat, because a neighbourhood of 12 points out of 100 is small enough to follow the bend. Somewhere between c = 0.3 and 0.6 they cross, and by c = 1.5 kNN is far better.

Second table. The curve is fixed and irrelevant features are added. OLS barely notices them: each extra feature costs one more estimated coefficient whose true value is 0, a small variance. kNN is hit harder: its neighbours are chosen by distance in all p dimensions, so noise features push the nearest points away from the points that matter, which is the curse of dimensionality of Step 5 in action. Its error climbs more than four-fold (0.28 to 1.26), and with these settings the ratio kNN/OLS passes 1 between p = 3 and p = 4: a line that is wrong in shape but cheap in variance beats the flexible method that is right in principle. By p = 11 and p = 21 the best kNN is two to four times worse than the line.

The lesson is the bias-variance trade-off ([6.3](../03-bias-variance-and-overfitting/README.md)) seen from the model-class side. A parametric model has low variance and, when its form is wrong, an unavoidable bias; a nonparametric model has little bias but variance that rises quickly with the dimension and falls only slowly with n. It also gives no coefficients to read, which is the interpretability cost of [6.1](../01-what-is-learning/README.md). For few features and plenty of data, kNN or another flexible method is hard to beat; with many features, little data, or a roughly linear truth, the simple model wins on accuracy and on explanation.

## Use it

scikit-learn's `KNeighborsClassifier` and `KNeighborsRegressor` implement the same rule, with brute force, k-d tree or ball tree search chosen by `algorithm` ("auto" picks one from the data's shape). Put the scaler and the model in one `Pipeline`, so cross-validation refits the scaler inside each fold.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline

sk = KNeighborsClassifier(n_neighbors=5).fit(Zw_tr, yw_tr)
ours = KNNClassifier(k=5).fit(Zw_tr, yw_tr)
print("wine: same predictions:", np.array_equal(sk.predict(Zw_te), ours.predict(Zw_te)),
      "| max probability gap:", np.abs(sk.predict_proba(Zw_te) - ours.predict_proba(Zw_te)).max())

for w in ["uniform", "distance"]:
    sk_m = KNeighborsClassifier(n_neighbors=15, weights=w).fit(Xm_tr, ym_tr)
    our_m = KNNClassifier(k=15, weights=w).fit(Xm_tr, ym_tr)
    sk_r = KNeighborsRegressor(n_neighbors=15, weights=w).fit(x_tr[:, None], y_tr)
    our_r = KNNRegressor(k=15, weights=w).fit(x_tr[:, None], y_tr)
    print(f"{w:>8}: moons predictions agree {np.mean(sk_m.predict(Xm_te) == our_m.predict(Xm_te)):.4f}, "
          f"regression max gap {np.abs(sk_r.predict(x_te[:, None]) - our_r.predict(x_te[:, None])).max():.1e}")

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15, 25],
        "kneighborsclassifier__weights": ["uniform", "distance"]}
search = GridSearchCV(pipe, grid, cv=5).fit(Xw_tr, yw_tr)
print("wine best:", search.best_params_, f"CV {search.best_score_:.3f}, test {search.score(Xw_te, yw_te):.3f}")
```

Expected output:

```text
wine: same predictions: True | max probability gap: 0.0
 uniform: moons predictions agree 1.0000, regression max gap 0.0e+00
distance: moons predictions agree 1.0000, regression max gap 9.9e-09
wine best: {'kneighborsclassifier__n_neighbors': 25, 'kneighborsclassifier__weights': 'uniform'} CV 0.976, test 0.981
```

The from-scratch classifier and regressor agree with scikit-learn on every prediction (the 1e-8 gap with distance weights is floating-point rounding in the distances, which the weight 1/d magnifies for test points very close to a training point). The grid search runs the scaler inside each fold, as Step 2 did by hand for one split.

When to reach for kNN in practice:

- **Good:** a quick nonlinear baseline on a few well-scaled features; problems where similarity is meaningful by design (embeddings from a neural network, Part 13); anomaly scores from the distance to the k-th neighbour ([6.17](../17-anomaly-detection/README.md)); imputing missing values from similar rows (`sklearn.impute.KNNImputer`).
- **Poor:** many raw or irrelevant features, very large n with tight latency limits (unless you use an approximate index), and mixed categorical and numeric columns where no distance is natural.

## Common mistakes

- **Not scaling.** One feature in large units silently becomes the whole distance (Step 2). Standardize inside a pipeline, fit on training data only.
- **Choosing k on training accuracy.** With k = 1 (or any k with distance weights) training accuracy is 100%. Use cross-validation.
- **Feeding it every column.** Irrelevant features add noise to every distance, and the curse of dimensionality removes what signal is left. Select features or reduce dimension first.
- **Forgetting that prediction is the slow part.** Fitting is instant, but each prediction scans the training set. A model that cross-validates quickly on 10,000 rows can be far too slow on 10 million in production.
- **Even k for two classes.** Votes can tie; scikit-learn then picks the first class in `classes_` (sorted order), a silent bias. Prefer odd k or distance weights.

## Summary

- kNN predicts with the majority class (classification) or the mean target (regression) of the k training points nearest to the query; `fit` only stores the data.
- Distances are Minkowski: Euclidean (p = 2) by default, Manhattan (p = 1). Features must be on comparable scales, usually by standardizing with training statistics.
- k sets the bias-variance trade-off: k = 1 memorizes (effective parameters n/k = n), large k oversmooths. Choose it by cross-validation.
- With infinite data, 1-NN's error is at most twice the Bayes error (Cover and Hart 1967); in high dimensions neighbourhoods stop being local and distances concentrate.
- k-d trees and ball trees speed up exact search in low dimensions; large-scale vector search uses approximate indexes.
- kNN's neighbour vote can be a feature for another model (stacking). Build it out-of-fold, so no training row's feature uses its own label; the in-fold version leaks, inflates training AUC and generalises worse. `StackingClassifier(cv=5, passthrough=True)` does this for you.
- Parametric versus nonparametric: with a linear truth, linear regression beats kNN at every k; as the truth curves, kNN overtakes it; adding irrelevant features hurts kNN far more than OLS (variance and the curse of dimensionality), so past a few features the line wins again. kNN also gives no interpretable coefficients.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Fix, E., Hodges, J. L. (1951). *Discriminatory Analysis. Nonparametric Discrimination: Consistency Properties*. Technical Report 4, Project 21-49-004, USAF School of Aviation Medicine, Randolph Field, Texas. Reprinted in *International Statistical Review*, 57(3), 238–247 (1989). https://doi.org/10.2307/1403797
- Cover, T. M., Hart, P. E. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27. https://doi.org/10.1109/TIT.1967.1053964
- Stone, C. J. (1977). Consistent nonparametric regression. *The Annals of Statistics*, 5(4), 595–620. https://doi.org/10.1214/aos/1176343886
- Bentley, J. L. (1975). Multidimensional binary search trees used for associative searching. *Communications of the ACM*, 18(9), 509–517. https://doi.org/10.1145/361002.361007
- Beyer, K., Goldstein, J., Ramakrishnan, R., Shaft, U. (1999). When is "nearest neighbor" meaningful? *Database Theory, ICDT'99*, LNCS 1540, 217–235. https://doi.org/10.1007/3-540-49257-7_15
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Sections 2.3.2 (nearest-neighbor methods) and 2.5 (local methods in high dimensions). https://hastie.su.domains/ElemStatLearn/
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 2.2.3 (the Bayes classifier and KNN) and 3.5 (KNN regression versus linear regression).
- scikit-learn developers. Nearest neighbors, user guide. https://scikit-learn.org/stable/modules/neighbors.html
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 6, section "KNN as a Feature Engine".
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
