# 6.15 Principal component analysis

> Track: **Core** · Time: ~75 min · Prerequisites: [2.8 Singular value decomposition](../../02-math-foundations/08-singular-value-decomposition/README.md), [2.7 Eigenvalues and eigenvectors](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)
>
> You will be able to: derive PCA as variance maximization, compute it from the SVD of the centered data, choose the number of components from explained variance, reconstruct data, and match scikit-learn's `PCA` including its sign convention.

**Origin.** Karl Pearson introduced the idea in 1901 as finding "lines and planes of closest fit" to points, and Harold Hotelling developed it as "principal components" of correlated variables in 1933 ([Pearson 1901; Hotelling 1933](#references)). Eckart and Young proved in 1936 that the truncated SVD gives the best low-rank approximation of a matrix, which is why PCA reconstructions are optimal.

## Why this matters

Real feature sets are redundant. Pixels next to each other are nearly equal, a person's height and arm span move together, dozens of financial indicators track the same market mood. PCA finds the few directions along which the data actually vary, which lets you compress data, plot it in 2D, remove noise, and speed up or stabilize models downstream. It is also the first tool to reach for when a model is confused by collinear features. Used carelessly it misleads: forgetting to scale makes one large-unit column the "first principal component", and comparing component vectors across runs without handling their arbitrary sign makes them look different when they are the same.

## Intuition

Plot people's height against weight. The cloud of points is a tilted ellipse. Its long axis is the direction "bigger overall"; its short axis is "heavier for one's height". If you had to describe each person by a single number, the position along the long axis would lose the least information.

PCA formalizes this:

1. Center the data (subtract the mean of each column).
2. The **first principal component** is the unit direction along which the projected data have the largest variance.
3. The second is the direction of largest remaining variance perpendicular to the first, and so on.
4. Keep the first k directions and describe each point by its k coordinates (**scores**) along them.

Equivalently, the first k components span the k-dimensional plane that is *closest* to the points in total squared distance. Maximizing the variance kept and minimizing the squared distance thrown away are the same problem, because for a centered point the two add up to its fixed squared length (Pythagoras).

## The idea, precisely

Let X be the n × d data matrix with column means subtracted (centered), and let

```text
Σ = Xᵀ X / (n - 1)
```

be the sample covariance matrix (d × d, symmetric, positive semidefinite).

**Variance along a direction.** For a unit vector w, the projections are z = Xw and their sample variance is zᵀz/(n − 1) = wᵀΣw.

**Maximize it.** Maximize wᵀΣw subject to wᵀw = 1. With a Lagrange multiplier λ, set the gradient of wᵀΣw − λ(wᵀw − 1) to zero:

```text
2Σw - 2λw = 0     =>     Σw = λw
```

so w must be an eigenvector of Σ, and then the variance is wᵀΣw = λwᵀw = λ. The maximum is the **largest eigenvalue** λ₁ with its eigenvector v₁. Repeating with the constraint w ⊥ v₁ gives the second eigenvector, and so on. The principal components are the eigenvectors of Σ, ordered by eigenvalue, and the eigenvalue λⱼ is the variance explained by component j.

**Through the SVD.** Write the centered data as X = U S Vᵀ (chapter 2.8), with orthonormal columns in U and V and singular values s₁ ≥ s₂ ≥ ... ≥ 0 on the diagonal of S. Then

```text
Σ = XᵀX/(n-1) = V S Uᵀ U S Vᵀ/(n-1) = V (S²/(n-1)) Vᵀ
```

which is an eigendecomposition: the **columns of V are the principal directions** and λⱼ = sⱼ²/(n − 1). The scores are XV = US. Forming XᵀX squares the condition number (chapter 2.17), so the SVD of X is the numerically safer route; scikit-learn still forms the covariance when d is small and n is much larger than d, where that is much faster and accurate enough.

**Explained variance ratio.** Total variance is the trace of Σ, Σⱼ λⱼ, the sum of the column variances. Component j explains the fraction λⱼ / Σλ. A common rule picks the smallest k whose cumulative ratio passes a threshold such as 90% or 95%.

**Reconstruction.** Keep the first k columns V_k. A point's scores are z = V_kᵀ(x − x̄) and its reconstruction is x̂ = x̄ + V_k z. By the Eckart-Young theorem, this rank-k approximation minimizes the total squared error over all rank-k approximations, and that error is exactly the discarded variance:

```text
Σ_i ‖x_i - x̂_i‖² = Σ_{j>k} s_j²  =  (n - 1) Σ_{j>k} λ_j
```

**Sign ambiguity.** If v is an eigenvector, so is −v. The SVD therefore fixes each component only up to sign, and two correct implementations (or two versions of one library) can return v and −v. Nothing changes except the sign of the matching scores. scikit-learn applies a convention: flip each component so that its entry with the largest absolute value is positive. Our code uses the same rule; when comparing with any other source, align signs first.

**Scaling.** PCA maximizes variance, so it is not scale invariant. A length in millimetres is 10 times its value in centimetres, so its variance is 10² = 100 times larger, and merely changing units can make it the first principal component. Standardize columns (PCA on the correlation matrix) when features have different units.

## Build it

The code is in [`src/pca_scratch.py`](src/pca_scratch.py).

### Step 1: a 2D example by hand

Five centered points: (−2, −1), (−1, −1), (0, 0), (1, 1), (2, 1). The column variances (dividing by n − 1 = 4) are (4 + 1 + 0 + 1 + 4)/4 = 2.5 and 4/4 = 1, and the covariance is (2 + 1 + 0 + 1 + 2)/4 = 1.5, so

```text
Σ = [[2.5, 1.5],
     [1.5, 1.0]]
```

Its eigenvalues solve λ² − 3.5λ + 0.25 = 0 (trace 3.5, determinant 2.5 − 2.25 = 0.25), so λ = (3.5 ± √11.25)/2 ≈ 3.427 and 0.073. The first component explains 3.427/3.5 ≈ 97.9% of the variance.

```python
import numpy as np
from pca_scratch import flip_signs

X2 = np.array([[-2, -1], [-1, -1], [0, 0], [1, 1], [2, 1]], dtype=float)
cov = X2.T @ X2 / (len(X2) - 1)
vals, vecs = np.linalg.eigh(cov)
print("covariance:\n", cov)
print("eigenvalues (descending):", vals[::-1].round(4))
v1 = flip_signs(vecs[:, -1][None])[0]        # eigh may return v or -v; fix the sign
print("first component:", v1.round(4), " explained ratio:", round(vals[-1] / vals.sum(), 4))
```

Expected output:

```text
covariance:
 [[2.5 1.5]
 [1.5 1. ]]
eigenvalues (descending): [3.4271 0.0729]
first component: [0.8507 0.5257]  explained ratio: 0.9792
```

The first direction leans along the diagonal, tilted toward x because x varies more. −(0.8507, 0.5257) is an equally correct answer, and depending on your NumPy build `eigh` may return either one; `flip_signs` (explained below) picks one deterministically.

### Step 2: the same through the SVD

```python
from pca_scratch import PCAScratch

U, S, Vt = np.linalg.svd(X2, full_matrices=False)
print("singular values:", S.round(4), " -> s^2/(n-1):", (S ** 2 / 4).round(4))
print("rows of Vt, sign convention applied:", flip_signs(Vt).round(4).tolist())
print("rows of Vt agree with eigh up to sign:", np.allclose(np.abs(Vt), np.abs(vecs[:, ::-1].T)))

p = PCAScratch(n_components=1).fit(X2)
scores = p.transform(X2)
print("scores on PC1:", scores.ravel().round(4))
print("reconstruction from 1 component:\n", p.inverse_transform(scores).round(3))
```

Expected output:

```text
singular values: [3.7025 0.5402]  -> s^2/(n-1): [3.4271 0.0729]
rows of Vt, sign convention applied: [[0.8507, 0.5257], [-0.5257, 0.8507]]
rows of Vt agree with eigh up to sign: True
scores on PC1: [-2.227  -1.3764  0.      1.3764  2.227 ]
reconstruction from 1 component:
 [[-1.894 -1.171]
 [-1.171 -0.724]
 [ 0.     0.   ]
 [ 1.171  0.724]
 [ 1.894  1.171]]
```

The SVD gives the same eigenvalues (sⱼ²/(n − 1)) and the same directions up to sign. For the second row the convention makes 0.8507, the entry with the larger magnitude, positive. The one-component reconstruction puts every point on the line through the origin along (0.85, 0.53): the small perpendicular wiggle is gone.

### Step 3: digits, explained variance and reconstruction

The digits dataset has 1,797 images of 8 × 8 pixels, so d = 64.

```python
from sklearn.datasets import load_digits
from pca_scratch import reconstruction_mse

Xd, yd = load_digits(return_X_y=True)
full = PCAScratch().fit(Xd)
cum = np.cumsum(full.explained_variance_ratio_)
for k in [1, 2, 5, 10, 20, 30, 40]:
    print(f"k={k:>2}: cumulative explained variance {cum[k - 1]:.3f}")
k90 = PCAScratch(n_components=0.90).fit(Xd).n_components_
print("components needed for 90%:", k90)

p10 = PCAScratch(n_components=10).fit(Xd)
mse = reconstruction_mse(Xd, p10)
discarded = full.explained_variance_[10:].sum() * (len(Xd) - 1) / len(Xd)
print(f"mean squared reconstruction error with k=10: {mse:.4f}; discarded variance x (n-1)/n: {discarded:.4f}")
```

Expected output:

```text
k= 1: cumulative explained variance 0.149
k= 2: cumulative explained variance 0.285
k= 5: cumulative explained variance 0.545
k=10: cumulative explained variance 0.738
k=20: cumulative explained variance 0.894
k=30: cumulative explained variance 0.959
k=40: cumulative explained variance 0.988
components needed for 90%: 21
mean squared reconstruction error with k=10: 314.5150; discarded variance x (n-1)/n: 314.5150
```

21 of 64 directions carry 90% of the pixel variance. The reconstruction error equals the discarded variance exactly (the factor (n − 1)/n converts the n − 1 in the variance to the mean over n rows), as the Eckart-Young formula says.

### Step 4: why scaling matters

The wine dataset has 13 chemical measurements in very different units. Proline is in the hundreds to over a thousand; hue is around 1.

```python
from sklearn.datasets import load_wine

Xw, yw, names = *load_wine(return_X_y=True), load_wine().feature_names
raw = PCAScratch(2).fit(Xw)
Xw_std = (Xw - Xw.mean(0)) / Xw.std(0, ddof=1)
std = PCAScratch(2).fit(Xw_std)
top = lambda comp: [names[i] for i in np.argsort(-np.abs(comp))[:3]]
print(f"raw:          PC1 explains {raw.explained_variance_ratio_[0]:.3f}, top loadings {top(raw.components_[0])}")
print(f"standardized: PC1 explains {std.explained_variance_ratio_[0]:.3f}, top loadings {top(std.components_[0])}")
```

Expected output:

```text
raw:          PC1 explains 0.998, top loadings ['proline', 'magnesium', 'alcalinity_of_ash']
standardized: PC1 explains 0.362, top loadings ['flavanoids', 'total_phenols', 'od280/od315_of_diluted_wines']
```

On raw data PC1 "explains 99.8%" only because proline's variance dwarfs everything else: PC1 is essentially the proline axis. After standardizing, PC1 is a mix of chemically related measurements and the variance is spread over several components.

## Use it

```python
from sklearn.decomposition import PCA
from pca_scratch import align_signs

sk = PCA(n_components=10).fit(Xd)
print("explained variance equal:", np.allclose(sk.explained_variance_, p10.explained_variance_))
print("components equal (same sign convention):", np.allclose(sk.components_, p10.components_))
print("scores equal:", np.allclose(sk.transform(Xd), p10.transform(Xd)))
print("PCA(0.90) picks", PCA(n_components=0.90).fit(Xd).n_components_, "components")

# A component from another source may come back with the opposite sign:
flipped = -p10.components_
print("raw comparison after a sign flip:", np.allclose(flipped, sk.components_),
      "| after align_signs:", np.allclose(align_signs(flipped, sk.components_), sk.components_))
```

Expected output:

```text
explained variance equal: True
components equal (same sign convention): True
scores equal: True
PCA(0.90) picks 21 components
raw comparison after a sign flip: False | after align_signs: True
```

`PCA` picks its routine with `svd_solver="auto"` (scikit-learn 1.9): it forms the covariance matrix and calls `eigh` (`covariance_eigh`) when d ≤ 1,000 and n ≥ 10d, as for the digits data here; it uses a randomized SVD ([Halko et al. 2011](#references)), approximate but fast, for larger inputs with k well below the dimensions; and the full SVD otherwise. Related tools: `IncrementalPCA` for data that do not fit in memory, `KernelPCA` for nonlinear structure, and `TruncatedSVD` for sparse matrices (it skips centering, which would make them dense).

PCA is often a preprocessing step. Fit it inside a pipeline so that the components are learned from training folds only:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

for k in [5, 10, 20, 40, None]:
    steps = [StandardScaler()] + ([PCA(n_components=k)] if k else []) + [LogisticRegression(max_iter=2000)]
    acc = cross_val_score(make_pipeline(*steps), Xd, yd, cv=5).mean()
    print(f"{'no PCA' if k is None else f'PCA k={k}':>9}: 5-fold accuracy {acc:.3f}")
```

Expected output:

```text
  PCA k=5: 5-fold accuracy 0.771
 PCA k=10: 5-fold accuracy 0.840
 PCA k=20: 5-fold accuracy 0.899
 PCA k=40: 5-fold accuracy 0.914
   no PCA: 5-fold accuracy 0.920
```

Accuracy climbs with k and 40 components come within a point of all 64 pixels, but 10 components (74% of the variance) lose 8 points of accuracy. PCA is unsupervised: it keeps directions of large variance, which are not guaranteed to be the directions that separate the classes, so always validate k on the downstream task.

## Common mistakes

- **Not centering.** An uncentered SVD mixes in the mean: when the mean is far from the origin, the first "component" just points at it. Libraries center for you; your own SVD code must do it.
- **Not scaling features with different units.** PCA then mostly finds the column with the biggest numbers, as the wine example showed.
- **Comparing components without handling sign.** v and −v are the same component. Align signs (or compare absolute cosine similarity) before declaring two results different.
- **Fitting PCA on all data before cross-validation.** The components then carry information from the validation folds. Put PCA inside the pipeline.
- **Reading components as causes or as feature selection.** Each component mixes all original features. A high loading says "this feature moves with this direction", not "this feature matters for the target".

## Summary

- PCA finds orthonormal directions of maximal variance: the eigenvectors of the covariance Σ, ordered by eigenvalue λ (the variance they explain).
- Compute it from the SVD of the centered data X = USVᵀ: directions are the rows of Vᵀ, λⱼ = sⱼ²/(n − 1), scores are US.
- Keep k components by cumulative explained variance; the reconstruction error equals the discarded variance (Eckart-Young).
- Components are defined only up to sign; scikit-learn makes the largest-magnitude entry positive. Align signs before comparing.
- Standardize features with different units, and fit PCA inside a pipeline when it feeds a model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science*, 2(11), 559–572. https://doi.org/10.1080/14786440109462720
- Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. *Journal of Educational Psychology*, 24(6), 417–441. https://doi.org/10.1037/h0071325
- Eckart, C., Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3), 211–218. https://doi.org/10.1007/BF02288367
- Halko, N., Martinsson, P.-G., Tropp, J. A. (2011). Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review*, 53(2), 217–288. https://doi.org/10.1137/090771806
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Chapter 10, "Dimensionality Reduction with Principal Component Analysis".
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 12.2, "Principal Components Analysis".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 7, "Dimensionality Reduction".
