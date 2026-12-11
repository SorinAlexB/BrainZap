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

### The projection view: maximum variance and minimum reconstruction error coincide

The derivation above maximized variance. PCA can be derived from the opposite end: find the M-dimensional subspace into which projecting loses the least. Let b₁, …, b_d be an orthonormal basis of ℝᵈ, with the first M vectors spanning the candidate subspace and B_M = [b₁ … b_M]. Approximate each centered point by x̃ = B_M z with M-dimensional code z, and measure the loss J = (1/(n − 1)) Σᵢ ‖xᵢ − x̃ᵢ‖² with xᵢ now centered.

**Step 1: the best codes are the projection.** For a fixed basis, J is a sum of squared distances from xᵢ to B_Mzᵢ, minimized over zᵢ by the least-squares solution: the gradient of ‖x − B_Mz‖² is −2B_Mᵀ(x − B_Mz), which is zero when zᵢ = B_Mᵀxᵢ because B_MᵀB_M = I. The code is the orthogonal projection coefficient, and x̃ = B_MB_Mᵀx. The displacement x − x̃ then lies in the **orthogonal complement** of the subspace, spanned by b_{M+1}, …, b_d.

**Step 2: the loss is the variance in the discarded directions.** Expand x in the full basis, x = Σⱼ (bⱼᵀx)bⱼ. Then x − x̃ = Σ_{j>M}(bⱼᵀx)bⱼ and, by orthonormality,

```text
J = (1/(n − 1)) Σᵢ Σ_{j>M} (bⱼᵀxᵢ)² = Σ_{j>M} bⱼᵀ Σ bⱼ,
```

where Σ is the sample covariance. So J is the total variance (tr Σ) minus the variance captured in the kept directions.

**Step 3: minimize.** Minimizing J over the discarded directions is the same as maximizing the variance kept, Σ_{j≤M} bⱼᵀΣbⱼ, which is what the earlier derivation did. The minimum is attained when the kept directions are the top M eigenvectors, and then J = Σ_{j>M} λⱼ, the sum of the discarded eigenvalues. Maximum variance and minimum reconstruction error are two descriptions of one optimum, because the total variance is fixed.

**Sign ambiguity.** If v is an eigenvector, so is −v. The SVD therefore fixes each component only up to sign, and two correct implementations (or two versions of one library) can return v and −v. Nothing changes except the sign of the matching scores. scikit-learn applies a convention: flip each component so that its entry with the largest absolute value is positive. Our code uses the same rule; when comparing with any other source, align signs first.

**Scaling.** PCA maximizes variance, so it is not scale invariant. A length in millimetres is 10 times its value in centimetres, so its variance is 10² = 100 times larger, and merely changing units can make it the first principal component. Standardize columns (PCA on the correlation matrix) when features have different units.

### PCA when there are more features than samples

With n samples in d dimensions and n ≪ d (images, genomes, text counts), the d × d covariance matrix is huge and eigendecomposing it costs O(d³). But the centered data matrix X (n × d) has rank at most n − 1, so at most n − 1 eigenvalues are nonzero, and they can be found from the small n × n **Gram matrix** XXᵀ. If XXᵀc = λc, multiply both sides by Xᵀ:

```text
(XᵀX)(Xᵀc) = Xᵀ(XXᵀ)c = λ (Xᵀc),
```

so Xᵀc is an eigenvector of XᵀX with the same eigenvalue λ, and ‖Xᵀc‖² = cᵀXXᵀc = λ (for unit c), so dividing by √λ gives a unit vector. The covariance eigenvalues are λ/(n − 1). The cost is O(n²d) to form the Gram matrix plus O(n³) for its eigendecomposition, against O(d³) (plus O(nd²) to form the covariance) for the direct route. The thin SVD of X gives the same thing in one step and is the numerically safer way; the Gram route shows why the shortcut works and is the form that carries over to kernel PCA.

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

### Step 5: the reconstruction view, checked

On the standardized wine data (13 features), take M = 3 and compare the PCA basis with random orthonormal bases.

```python
from sklearn.datasets import load_wine
from pca_scratch import best_codes, random_orthonormal_basis, reconstruction_loss

Xw = load_wine().data
Xw = (Xw - Xw.mean(axis=0)) / Xw.std(axis=0)
M = 3
pw = PCAScratch(M).fit(Xw)
B = pw.components_.T
lam = np.sort(np.linalg.eigvalsh(np.cov(Xw, rowvar=False)))[::-1]
print("J at the PCA basis        :", round(reconstruction_loss(Xw, B), 4))
print("sum of discarded eigenvalues:", round(float(lam[M:].sum()), 4))

rng = np.random.default_rng(0)
Js = [reconstruction_loss(Xw, random_orthonormal_basis(13, M, rng)) for _ in range(2000)]
print("2000 random orthonormal bases: smallest J =", round(min(Js), 4), " mean J =", round(float(np.mean(Js)), 4))
print("no random basis beats PCA:", min(Js) >= reconstruction_loss(Xw, B))

Z_ls = best_codes(Xw, B)
Xc = Xw - Xw.mean(axis=0)
print("least-squares codes equal B^T x:", np.allclose(Z_ls, Xc @ B))
resid = Xc - Z_ls @ B.T
print("residual orthogonal to the principal subspace (max |B^T r|):", float(np.abs(resid @ B).max()) < 1e-10)
Bq = random_orthonormal_basis(13, M, rng)
print("for a random basis too, projection codes are optimal:", np.isclose(reconstruction_loss(Xw, Bq), reconstruction_loss(Xw, Bq, best_codes(Xw, Bq))))
```

Expected output:

```text
J at the PCA basis        : 4.3757
sum of discarded eigenvalues: 4.3757
2000 random orthonormal bases: smallest J = 7.0461  mean J = 10.0388
no random basis beats PCA: True
least-squares codes equal B^T x: True
residual orthogonal to the principal subspace (max |B^T r|): True
for a random basis too, projection codes are optimal: True
```

The residual of every point is perpendicular to the principal subspace, the loss at the PCA basis equals the sum of the discarded eigenvalues, and no random basis does better.

### Step 6: more features than samples

Fifty samples with 5,000 features. Compare the Gram route with the direct covariance eigendecomposition.

```python
import time
from pca_scratch import pca_by_eigh, pca_gram

rs = np.random.default_rng(1)
Xh = rs.normal(size=(50, 5000)) @ np.diag(np.linspace(3, 0.2, 5000)) + rs.normal(size=(1, 5000))
t0 = time.perf_counter(); vals_g, comps_g = pca_gram(Xh, 5); t_gram = time.perf_counter() - t0
t0 = time.perf_counter(); vals_c, comps_c = pca_by_eigh(Xh, 5); t_cov = time.perf_counter() - t0
print("top-5 eigenvalues agree:", np.allclose(vals_g, vals_c))
print("directions agree (after the sign convention):", np.allclose(comps_g, comps_c, atol=1e-8))
print("matrix sizes: Gram 50 x 50, covariance 5000 x 5000; Gram route faster by more than 10x:", t_cov / t_gram > 10)
print("rank of the centered data:", np.linalg.matrix_rank(Xh - Xh.mean(axis=0)), "= n - 1, so at most 49 nonzero eigenvalues")
print("PCAScratch (thin SVD) agrees too:", np.allclose(PCAScratch(5).fit(Xh).components_, comps_g, atol=1e-8))
```

Expected output:

```text
top-5 eigenvalues agree: True
directions agree (after the sign convention): True
matrix sizes: Gram 50 x 50, covariance 5000 x 5000; Gram route faster by more than 10x: True
rank of the centered data: 49 = n - 1, so at most 49 nonzero eigenvalues
PCAScratch (thin SVD) agrees too: True
```

The covariance matrix has 25 million entries and the Gram matrix 2,500, yet they share the same nonzero eigenvalues.

### Step 7: filling in missing cells with a low-rank SVD

PCA assumes every cell of the data matrix is present. When some are missing, the low-rank idea still helps: if the matrix is close to rank M, the observed cells constrain the missing ones. **Iterative SVD imputation** (often called hard impute) alternates two steps until the fit stops improving:

1. Start by filling each missing cell with its column mean.
2. Repeat: take the best rank-M approximation of the completed matrix (a truncated SVD, the Eckart-Young optimum from Step 5), copy its values into the missing cells only, and record the mean squared error of the approximation on the **observed** cells.

Observed cells never change. The recorded error is an objective that cannot increase: copying the approximation into the missing cells is the best choice of those cells for the current rank-M matrix, and the next SVD is the best rank-M matrix for the new fill. This is the same alternation as ALS in [6.18](../18-recommender-systems/README.md) (Step 5), where a user-by-item rating matrix with most cells missing is factorized: there the factors are fit by regularized least squares on the observed cells only, here the SVD is applied to a completed matrix. With no missing cells at all, the method is exactly the PCA reconstruction.

We build a synthetic 50 x 6 matrix whose true structure has rank 2 (two hidden factors) plus noise, standardize it, and delete 30 of the 300 cells at random. Because we generated the data, the true values of the deleted cells are known, and the comparison with column-mean imputation is honest. The rank M is chosen without the truth, by hiding 30 more observed cells, completing, and scoring on those, repeated 10 times.

```python
from matrix_completion import choose_rank, iterative_svd_impute, low_rank_approx, mean_impute

rm = np.random.default_rng(0)
Xi = rm.standard_normal((50, 2)) @ rm.standard_normal((2, 6)) + 0.4 * rm.standard_normal((50, 6))
Xi = (Xi - Xi.mean(axis=0)) / Xi.std(axis=0)
observed = np.ones(Xi.shape, bool)
observed.flat[rm.choice(Xi.size, 30, replace=False)] = False
Xobs = np.where(observed, Xi, np.nan)

rmse = lambda A: np.sqrt(np.mean((A[~observed] - Xi[~observed]) ** 2))
print(f"column-mean imputation: RMSE {rmse(mean_impute(Xobs, observed)):.3f}")
for M in (1, 2, 3, 4):
    filled, history = iterative_svd_impute(Xobs, observed, M)
    corr = np.corrcoef(filled[~observed], Xi[~observed])[0, 1]
    print(f"rank {M}: RMSE {rmse(filled):.3f}, correlation with the true values {corr:.2f}, "
          f"observed-cell error {history[0]:.4f} -> {history[-1]:.4f}")
scores = choose_rank(Xobs, observed, [1, 2, 3, 4], n_hide=30, n_rep=10, rng=np.random.default_rng(100))
print("hold-out RMSE by rank:", {m: round(v, 3) for m, v in scores.items()}, "-> choose rank", min(scores, key=scores.get))

filled, history = iterative_svd_impute(Xobs, observed, 2)
print("observed cells untouched:", np.array_equal(filled[observed], Xi[observed]))
print("objective never increases:", bool(np.all(np.diff(history) <= 1e-12)))
pca2 = PCAScratch(2).fit(Xi)
print("with nothing missing, the result is the rank-2 PCA reconstruction:",
      np.allclose(low_rank_approx(Xi, 2), pca2.inverse_transform(pca2.transform(Xi))))
```

Expected output:

```text
column-mean imputation: RMSE 0.920
rank 1: RMSE 0.727, correlation with the true values 0.66, observed-cell error 0.4296 -> 0.4167
rank 2: RMSE 0.481, correlation with the true values 0.88, observed-cell error 0.0983 -> 0.0726
rank 3: RMSE 1.049, correlation with the true values 0.65, observed-cell error 0.0587 -> 0.0312
rank 4: RMSE 1.377, correlation with the true values 0.61, observed-cell error 0.0377 -> 0.0128
hold-out RMSE by rank: {1: 0.858, 2: 0.478, 3: 0.705, 4: 0.944} -> choose rank 2
observed cells untouched: True
objective never increases: True
with nothing missing, the result is the rank-2 PCA reconstruction: True
```

Mean imputation uses only the column and ignores the other five measurements of the same row; the SVD fill uses them. With the true rank M = 2 the error is about half of mean imputation's, and the hold-out score picks M = 2 without looking at the deleted cells. A rank that is too low (1) misses a factor. A rank that is too high (3 or 4) is worse than doing nothing clever: with only 270 observed cells, the extra freedom fits the noise, and the fill for a missing cell becomes unreliable. The observed-cell error is a training objective and keeps falling as the rank grows, which is why it cannot choose the rank. The numbers come from one draw of the missing cells, so the exact errors vary with the seed, but the shape (a U with its minimum at the true rank) is stable across the seeds we tried.

### Step 8: randomized PCA for large matrices

The SVD of an m × n matrix costs about O(m·n·min(m, n)). When you want only the top k = 20 components of a 5,000 × 1,500 matrix, most of that work is wasted. **Randomized SVD** (Halko, Martinsson and Tropp 2011) finds a small orthonormal basis that captures the top directions, and runs the exact SVD only on a small matrix:

1. Draw a Gaussian matrix Ω of size n × (k + p) (p is a few extra columns, "oversampling", usually about 10).
2. Y = AΩ. The columns of Y are random combinations of A's columns, and the directions with the largest singular values are the best represented.
3. Sharpen with q **power iterations**: replace Y by A(AᵀY), re-orthonormalizing by QR in between. Each pass multiplies the singular values by themselves, widening the gap between the directions you want and the ones you don't. Without it, a slowly decaying spectrum leaks error in.
4. Q = orthonormal basis of Y (QR). Form the small matrix B = QᵀA of size (k + p) × n.
5. Exact SVD of B = Ũ S Vᵀ. Then A ≈ (QŨ) S Vᵀ, so S and Vᵀ are A's top singular values and right singular vectors, approximately.

The cost is O(m·n·d) with d = k + p, from the products with A, against O(m·n·min(m, n)) for the full SVD. We test on a matrix with 20 strong directions plus noise, measuring how far the recovered subspace is from the exact one with **principal angles** (the angles between subspaces; 0 means identical):

```python
import time
from scipy.linalg import subspace_angles
from randomized_pca import make_low_rank_plus_noise, randomized_pca

A = make_low_rank_plus_noise(m=5000, n=1500, rank=20, noise=0.1)
Ac = A - A.mean(axis=0)
t0 = time.perf_counter()
_, s_exact, Vt_exact = np.linalg.svd(Ac, full_matrices=False)
t_exact = time.perf_counter() - t0
print(f"exact SVD of a {A.shape[0]} x {A.shape[1]} matrix (time varies)")
for q in (0, 1, 2, 4):
    t0 = time.perf_counter()
    comps, s_rand = randomized_pca(A, 20, n_power=q)
    t_rand = time.perf_counter() - t0
    angle = subspace_angles(Vt_exact[:20].T, comps.T).max()
    err = np.abs(s_rand - s_exact[:20]).max() / s_exact[0]
    print(f"power iterations {q}: largest principal angle {angle:.1e}, singular value error {err:.1e}, {t_exact / t_rand:.0f}x faster (time varies)")
```

Expected output:

```text
exact SVD of a 5000 x 1500 matrix (time varies)
power iterations 0: largest principal angle 2.8e-01, singular value error 8.8e-02, 22x faster (time varies)
power iterations 1: largest principal angle 8.8e-03, singular value error 1.9e-04, 12x faster (time varies)
power iterations 2: largest principal angle 3.1e-04, singular value error 2.2e-07, 8x faster (time varies)
power iterations 4: largest principal angle 4.6e-07, singular value error 4.4e-13, 9x faster (time varies)
```

With no power iterations the subspace is only roughly right (the noise directions leak in), and each iteration cuts the error by a large factor; two or four iterations are enough here. On a matrix that is exactly low rank the error is at the level of rounding, because the 30 random columns span the whole signal. scikit-learn's `PCA(svd_solver="randomized")` is this algorithm, and `svd_solver="auto"` picks it when the data are large and few components are wanted.

### Step 9: incremental PCA for data that do not fit in memory

Randomized PCA still needs the matrix in memory. **Incremental PCA** (Ross et al. 2008) processes the data in chunks. For each new chunk it stacks the current k components (scaled by their singular values), the chunk (mean-corrected), and one correction row for the shift in the mean, and takes an SVD of that small stack to get the updated components. Memory is O(batch × n) however many rows there are. We write a matrix to a file on disk, read it back as a memory-mapped array (the operating system loads only the rows we touch), and feed 500 rows at a time:

```python
import os
import tempfile
from sklearn.decomposition import PCA, IncrementalPCA

A_disk = make_low_rank_plus_noise(m=5000, n=400, rank=20, noise=0.1)
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "matrix.dat")
    on_disk = np.memmap(path, dtype="float64", mode="w+", shape=A_disk.shape)
    on_disk[:] = A_disk
    on_disk.flush()
    del on_disk                                              # the data now live only in the file
    mm = np.memmap(path, dtype="float64", mode="r", shape=A_disk.shape)
    inc = IncrementalPCA(n_components=20)
    for start in range(0, len(mm), 500):
        inc.partial_fit(np.asarray(mm[start:start + 500]))   # one chunk in memory at a time
    print("chunks seen:", int(inc.n_samples_seen_) // 500)
    batch = PCA(n_components=20, svd_solver="full").fit(A_disk)
    angle = subspace_angles(inc.components_.T, batch.components_.T).max()
    print(f"largest principal angle between the incremental and batch subspaces: {angle:.1e}")
    ratio = np.abs(inc.explained_variance_ - batch.explained_variance_).max() / batch.explained_variance_[0]
    print(f"largest relative difference in explained variance: {ratio:.1e}")
```

Expected output:

```text
chunks seen: 10
largest principal angle between the incremental and batch subspaces: 7.0e-04
largest relative difference in explained variance: 1.6e-06
```

The subspace matches batch PCA to within a milli-radian, and the variances match to a few parts per million. The result is not bit-for-bit identical, since each update keeps only the top 20 directions of the stack, but when the data have a clear low-rank structure the discarded part is noise.

### Step 10: random projection and the Johnson-Lindenstrauss lemma

PCA finds the best low-dimensional view but costs an SVD. A **random projection** multiplies the data by a random matrix instead, with no learning at all, and still keeps distances. The **Johnson-Lindenstrauss lemma** says: for any m points in any dimension and any 0 < ε < 1, a random linear map to d dimensions preserves every pairwise distance within a factor 1 ± ε with high probability, as long as

```text
d  >=  4 ln(m) / (ε²/2 − ε³/3)
```

Notice what d depends on: the number of points m (only logarithmically) and the tolerance ε, but not on the original dimension n. Two random matrices work. A **Gaussian** one has independent N(0, 1/d) entries, so that the expected squared length of a projected vector equals the original. A **sparse** one (Achlioptas 2003, Li, Hastie and Church 2006) has entries that are 0 with probability 1 − s and ±√(1/(s·d)) otherwise, which makes the product cheap; s = 1/3 or s = 1/√n both keep the guarantee for practical purposes. First the bound against scikit-learn, then the measured distortion on 300 random points in 5,000 dimensions at ε = 0.25:

```python
from sklearn.random_projection import johnson_lindenstrauss_min_dim
from random_projection_scratch import (distance_ratios, fraction_within, gaussian_projection, jl_bound, jl_min_dim,
                                       sparse_projection)

for m, eps in ((300, 0.25), (1000, 0.1), (1_000_000, 0.1)):
    print(f"m = {m:>9,}, eps = {eps}: bound {jl_bound(m, eps):9.2f}  scikit-learn {johnson_lindenstrauss_min_dim(m, eps=eps)}  ours (rounded up) {jl_min_dim(m, eps)}")

rng = np.random.default_rng(0)
X_pts = rng.normal(size=(300, 5000))
d = jl_min_dim(300, 0.25)
for name, R in (("Gaussian", gaussian_projection(5000, d)), ("sparse, s = 1/3", sparse_projection(5000, d, 1 / 3)),
                ("sparse, s = 1/sqrt(n)", sparse_projection(5000, d))):
    r = distance_ratios(X_pts, X_pts @ R)
    print(f"{name:22s} d = {d}: ratios in [{r.min():.3f}, {r.max():.3f}], within 1 +- 0.25: {fraction_within(r, 0.25):.1%}, nonzero entries {np.mean(R != 0):.1%}")
```

Expected output:

```text
m =       300, eps = 0.25: bound    876.10  scikit-learn 876  ours (rounded up) 877
m =     1,000, eps = 0.1: bound   5920.93  scikit-learn 5920  ours (rounded up) 5921
m = 1,000,000, eps = 0.1: bound  11841.87  scikit-learn 11841  ours (rounded up) 11842
Gaussian               d = 877: ratios in [0.908, 1.101], within 1 +- 0.25: 100.0%, nonzero entries 100.0%
sparse, s = 1/3        d = 877: ratios in [0.893, 1.100], within 1 +- 0.25: 100.0%, nonzero entries 33.3%
sparse, s = 1/sqrt(n)  d = 877: ratios in [0.900, 1.098], within 1 +- 0.25: 100.0%, nonzero entries 1.4%
```

The bound grows slowly with m (a million points need only about 12,000 dimensions at ε = 0.1, whatever n is) and every pair stays well inside the 25% tolerance, even for the very sparse matrix with 1.4% nonzero entries. The bound is a worst-case guarantee and is conservative for typical data: half as many dimensions usually still works. Finally the practical use: shrink the input of a nearest-neighbour classifier. The data are 3,000 points in 5,000 dimensions from 8 noisy classes:

```python
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

Xb, yb = make_blobs(3000, n_features=5000, centers=8, cluster_std=8, center_box=(-10, 10), random_state=0)
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, yb, test_size=0.3, random_state=0)

def knn_accuracy(A_tr, A_te):
    t0 = time.perf_counter()
    acc = KNeighborsClassifier(5).fit(A_tr, yb_tr).score(A_te, yb_te)
    return acc, time.perf_counter() - t0

acc_raw, t_raw = knn_accuracy(Xb_tr, Xb_te)
print(f"5000 raw features:         accuracy {acc_raw:.3f}")
for d_proj in (10, 50, 200):
    R = gaussian_projection(5000, d_proj)
    acc, t_proj = knn_accuracy(Xb_tr @ R, Xb_te @ R)
    print(f"projected to {d_proj:3d} dimensions: accuracy {acc:.3f}, {t_raw / t_proj:.0f}x faster (time varies)")
```

Expected output:

```text
5000 raw features:         accuracy 1.000
projected to  10 dimensions: accuracy 0.722, 5x faster (time varies)
projected to  50 dimensions: accuracy 0.990, 3x faster (time varies)
projected to 200 dimensions: accuracy 1.000, 11x faster (time varies)
```

At 50 dimensions the classifier loses about a point of accuracy and runs many times faster; at 10 the distortion is too large for these overlapping classes. Unlike PCA, a random projection needs no fitting, can be generated from a seed alone, and works on data too large for an SVD; unlike PCA, it makes no effort to keep the *useful* directions, so on data with a clear low-rank structure PCA gives a better small representation.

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
- The same low-rank idea powers regression and imputation. Principal components regression (PCR, [6.4](../04-regularization/README.md)) regresses on the first M scores. Iterative SVD imputation (Step 7) fills missing cells by alternating a rank-M SVD with copying the approximation into the missing cells only; the observed-cell error never increases, and the rank is chosen by hiding observed cells.
- For a large matrix and few components, randomized SVD (random sketch, power iterations, small exact SVD) costs O(m·n·d) instead of O(m·n·min(m, n)); incremental PCA updates the components chunk by chunk, so data on disk (a memory map) can be used.
- Random projection to d ≥ 4 ln(m) / (ε²/2 − ε³/3) dimensions preserves all pairwise distances within 1 ± ε (Johnson-Lindenstrauss), independent of the original dimension; Gaussian and sparse matrices both work.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science*, 2(11), 559–572. https://doi.org/10.1080/14786440109462720
- Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. *Journal of Educational Psychology*, 24(6), 417–441. https://doi.org/10.1037/h0071325
- Eckart, C., Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3), 211–218. https://doi.org/10.1007/BF02288367
- Halko, N., Martinsson, P.-G., Tropp, J. A. (2011). Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review*, 53(2), 217–288. https://doi.org/10.1137/090771806
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Chapter 10, "Dimensionality Reduction with Principal Component Analysis", including Section 10.3 (projection perspective) and Section 10.5 (PCA in high dimensions).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 12.2, "Principal Components Analysis".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 7, "Dimensionality Reduction" (randomized and incremental PCA, random projection).
- Mazumder, R., Hastie, T., Tibshirani, R. (2010). Spectral regularization algorithms for learning large incomplete matrices. *Journal of Machine Learning Research*, 11, 2287–2322. https://jmlr.org/papers/v11/mazumder10a.html
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 12.3, "Missing values and matrix completion".
- Ross, D. A., Lim, J., Lin, R.-S., Yang, M.-H. (2008). Incremental learning for robust visual tracking. *International Journal of Computer Vision*, 77, 125–141. https://doi.org/10.1007/s11263-007-0075-7
- Johnson, W. B., Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert space. *Contemporary Mathematics*, 26, 189–206.
- Dasgupta, S., Gupta, A. (2003). An elementary proof of a theorem of Johnson and Lindenstrauss. *Random Structures and Algorithms*, 22(1), 60–65. https://doi.org/10.1002/rsa.10073
- Achlioptas, D. (2003). Database-friendly random projections: Johnson-Lindenstrauss with binary coins. *Journal of Computer and System Sciences*, 66(4), 671–687. https://doi.org/10.1016/S0022-0000(03)00025-4
- Li, P., Hastie, T. J., Church, K. W. (2006). Very sparse random projections. *Proceedings of KDD 2006*, 287–296. https://doi.org/10.1145/1150402.1150436
