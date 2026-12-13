# 2.8 Singular value decomposition

> Track: **Core** · Time: ~85 min · Prerequisites: [2.6 Norms, inner products, and projections](../06-norms-inner-products-projections/README.md), [2.7 Eigenvalues and eigenvectors](../07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: explain any matrix as rotate–stretch–rotate, derive the SVD from the eigendecomposition of AᵀA and compute one by hand for a 2×2 matrix, build the best rank-k approximation of a matrix and predict its error, use the pseudo-inverse and condition number, and explain why computing the SVD through AᵀA loses accuracy that a library SVD keeps.

**Origin.** Eugenio Beltrami (1873) and Camille Jordan (1874) independently discovered the decomposition for square matrices ([Stewart 1993](#references)). Carl Eckart and Gale Young proved in 1936 that truncating it gives the best low-rank approximation ([Eckart, Young 1936](#references)), and Gene Golub and William Kahan gave the stable algorithm that libraries still build on in 1965 ([Golub, Kahan 1965](#references)).

## Why this matters

Eigenvectors only exist for square matrices, and for non-symmetric ones they can be complex and non-orthogonal. Data matrices are rectangular: 10,000 users × 2,000 movies, 50,000 documents × 30,000 words, 512 hidden units × 768 inputs. The SVD works for every matrix and always gives real, orthogonal directions, so it is the tool behind:

- **PCA**, computed in scikit-learn from the SVD of the centred data matrix ([6.15](../../06-classical-ml/15-pca/README.md));
- **compression and denoising**: keeping the top k singular values gives the best rank-k approximation, which is the idea behind latent semantic analysis, many recommender systems ([6.18](../../06-classical-ml/18-recommender-systems/README.md)) and, in a different way, LoRA ([Hu et al. 2021](#references)): it does not truncate an SVD but learns a rank-r update to a weight matrix, betting that the useful change has low rank;
- **least squares and the pseudo-inverse**, which is how `np.linalg.lstsq` handles rank-deficient problems;
- the **condition number**, which tells you how many digits a linear solve can lose ([2.17](../17-numerical-stability/README.md)).

## Intuition

Every linear map, whatever its shape, does three things in a row:

1. **rotate** (or reflect) the input space,
2. **stretch** along the coordinate axes, by different amounts, possibly squashing some axes to zero and possibly changing the number of dimensions,
3. **rotate** (or reflect) again, in the output space.

So the unit circle always becomes an ellipse (in higher dimensions, an ellipsoid). The lengths of the ellipse's half-axes are the **singular values** σ₁ ≥ σ₂ ≥ … ≥ 0. The directions in the output along which those axes lie are the **left singular vectors u**ᵢ; the input directions that land on them are the **right singular vectors v**ᵢ. In symbols, A**v**ᵢ = σᵢ**u**ᵢ: a perpendicular set of input directions goes to a perpendicular set of output directions, each stretched by its own factor.

```mermaid
flowchart LR
    x["unit circle (input)"] -->|"Vᵀ: rotate so the vᵢ line up with the axes"| a["same circle, turned"]
    a -->|"Σ: stretch axis i by σᵢ"| b["axis-aligned ellipse"]
    b -->|"U: rotate the axes onto the uᵢ"| y["final ellipse (output)"]
```

For a symmetric positive semidefinite matrix the two rotations are the same and the SVD *is* the eigendecomposition. For anything else they differ, and that difference is what eigenvectors cannot capture.

## The idea, precisely

### The decomposition

Every real m×n matrix A can be written as

```text
A = U Σ Vᵀ
```

with U an m×m orthogonal matrix (columns **u**ᵢ), V an n×n orthogonal matrix (columns **v**ᵢ), and Σ an m×n matrix that is zero except for σ₁ ≥ σ₂ ≥ … ≥ σₚ ≥ 0 on its diagonal, p = min(m, n). Multiplying out gives the **outer-product form**

```text
A = σ₁ u₁v₁ᵀ + σ₂ u₂v₂ᵀ + … + σᵣ uᵣvᵣᵀ,
```

where r is the number of nonzero singular values. Each term is a rank-one matrix, so **rank(A) = r**. Keeping only those r terms gives the **compact** (or thin) SVD: U is m×r, Σ is r×r, Vᵀ is r×n.

### Deriving it from AᵀA

The matrix AᵀA (n×n) is symmetric and positive semidefinite: **x**ᵀAᵀA**x** = ‖A**x**‖² ≥ 0. By the spectral theorem ([2.7](../07-eigenvalues-and-eigenvectors/README.md)) it has orthonormal eigenvectors **v**₁, …, **v**ₙ with eigenvalues λ₁ ≥ … ≥ λₙ ≥ 0. Define

```text
σᵢ = √λᵢ,        uᵢ = A vᵢ / σᵢ    (for σᵢ > 0).
```

The **u**ᵢ are orthonormal:

```text
uᵢ · uⱼ = (Avᵢ)ᵀ(Avⱼ) / (σᵢσⱼ) = vᵢᵀ(AᵀA vⱼ) / (σᵢσⱼ) = λⱼ (vᵢ · vⱼ) / (σᵢσⱼ),
```

which is 1 when i = j (since λᵢ = σᵢ²) and 0 otherwise (since **v**ᵢ · **v**ⱼ = 0). By construction A**v**ᵢ = σᵢ**u**ᵢ for every i with σᵢ > 0, and A**v**ᵢ = **0** for the rest (‖A**v**ᵢ‖² = λᵢ = 0). Stacking these as columns: AV = UΣ, and since V is orthogonal, A = UΣVᵀ. (If r < m, extend the **u**ᵢ to an orthonormal basis of ℝᵐ with Gram–Schmidt to make U square; those extra columns multiply zeros in Σ.)

The same argument with AAᵀ shows that the **u**ᵢ are its eigenvectors, with the same nonzero eigenvalues σᵢ².

### Worked example

A = [[3, 0], [4, 5]].

```text
AᵀA = [3 4] [3 0] = [25 20]        eigenvalues: λ² − 50λ + 225 = 0  →  λ = 45, 5
      [0 5] [4 5]   [20 25]        eigenvectors: v₁ = (1, 1)/√2,  v₂ = (1, −1)/√2

σ₁ = √45 = 3√5 ≈ 6.708              σ₂ = √5 ≈ 2.236

u₁ = A v₁ / σ₁ = (3, 9)/√2 / (3√5) = (1, 3)/√10
u₂ = A v₂ / σ₂ = (3, −1)/√2 / √5   = (3, −1)/√10
```

Checks: **u**₁ · **u**₂ = (3 − 3)/10 = 0. σ₁σ₂ = √225 = 15 = |det A| (a 2×2 map scales area by the product of its stretches). The unit circle becomes an ellipse with half-axes 6.708 along (1, 3) and 2.236 along (3, −1).

### What the singular values tell you

- **Largest stretch.** ‖A**x**‖ ≤ σ₁‖**x**‖ for all **x**, with equality at **x** = **v**₁. So the operator 2-norm (spectral norm) is ‖A‖₂ = σ₁. (Write **x** = Σ cᵢ**v**ᵢ; then ‖A**x**‖² = Σ σᵢ²cᵢ² ≤ σ₁² Σ cᵢ².)
- **Size.** The Frobenius norm, √(Σᵢⱼ aᵢⱼ²), equals √(σ₁² + … + σᵣ²), because orthogonal matrices do not change it.
- **Sensitivity.** For a square invertible A, the **condition number** is κ(A) = σ₁/σₙ: the ratio of the largest to the smallest stretch. Because AᵀA = VΣ²Vᵀ, its singular values are σᵢ², so **κ(AᵀA) = κ(A)²**. That squaring is the reason the normal equations ([2.6](../06-norms-inner-products-projections/README.md)) and the AᵀA route to the SVD (below) lose accuracy.

### The best low-rank approximation

Truncate the outer-product form after k terms: A_k = σ₁**u**₁**v**₁ᵀ + … + σₖ**u**ₖ**v**ₖᵀ. The **Eckart–Young theorem** says no matrix of rank k is closer to A, in either norm:

```text
min over rank(B) ≤ k of ‖A − B‖₂ = σₖ₊₁                     (attained at B = A_k)
min over rank(B) ≤ k of ‖A − B‖_F = √(σₖ₊₁² + … + σᵣ²)
```

Computing the errors of A_k itself is easy: A − A_k = Σᵢ₌ₖ₊₁ʳ σᵢ**u**ᵢ**v**ᵢᵀ is already an SVD, so its norms come straight from its singular values. That no *other* rank-k matrix does better is the real content of the theorem; see [Deisenroth et al., Theorem 4.25](#references) for a proof. Storing A_k takes k(m + n + 1) numbers instead of mn, which is the compression in Step 4.

### The pseudo-inverse and minimum-norm least squares

Invert what can be inverted: the **Moore–Penrose pseudo-inverse** is

```text
A⁺ = V Σ⁺ Uᵀ,    Σ⁺ = diagonal with 1/σᵢ for σᵢ > 0 and 0 elsewhere (shape n×m).
```

**x**⁺ = A⁺**b** solves least squares even when A is rank-deficient: among all **x** minimizing ‖A**x** − **b**‖, it is the one with the smallest ‖**x**‖. (In the coordinates **x** = Σcᵢ**v**ᵢ, the coefficients for σᵢ > 0 are forced to cᵢ = **u**ᵢ · **b** / σᵢ; the others do not affect the residual, and setting them to 0 minimizes the length.) This is the solution `np.linalg.lstsq` returned for the underdetermined system in [2.5](../05-vector-spaces-basis-rank/README.md). When A is square and invertible, A⁺ = A⁻¹.

### SVD and PCA

Let X be an n×d data matrix with centred columns. Its covariance matrix is C = XᵀX/(n − 1). Substitute X = UΣVᵀ:

```text
C = V Σᵀ Uᵀ U Σ Vᵀ / (n − 1) = V (Σ² / (n − 1)) Vᵀ.
```

That is the eigendecomposition of C. So the principal directions are the right singular vectors **v**ᵢ, the variances along them are σᵢ²/(n − 1), and the coordinates of the data in that basis (the "scores") are X V = UΣ. Computing PCA from the SVD of X avoids forming XᵀX, for the accuracy reason below.

### Eigendecomposition versus SVD, and a map of matrix types

The eigendecomposition A = PDP⁻¹ ([2.7](../07-eigenvalues-and-eigenvectors/README.md)) and the SVD A = UΣVᵀ look alike but answer different questions.

| | Eigendecomposition | SVD |
| --- | --- | --- |
| Which matrices | Square and non-defective only | Every matrix, any shape |
| Bases | P is orthogonal only if A is normal (symmetric is the main case) | U and V are always orthogonal |
| Input and output space | One basis serves both (P in, P⁻¹ out), so it needs the same space | Two bases: V for the input space, U for the output space |
| Diagonal entries | Eigenvalues: any sign, possibly complex | Singular values: real, ≥ 0, sorted |
| Symmetric A | Real eigenvalues, orthogonal P | σᵢ = \|λᵢ\| (the sign of a negative λ moves into U or V) |
| Symmetric positive definite A | A = QΛQᵀ | The same factorization: U = V = Q, Σ = Λ |

A matrix is **normal** if it commutes with its transpose, AᵀA = AAᵀ. Normal matrices are exactly those that can be diagonalized by an orthonormal basis (over the complex numbers). Symmetric matrices are normal, and so are orthogonal ones: a rotation of the plane is normal but not symmetric, with complex eigenvalues e^{±iθ} and all singular values equal to 1. The chain of classes, and which factorization applies where, is:

```mermaid
flowchart TD
    R["Real m×n: SVD always exists"] --> SQ["Square n×n: LU with pivoting exists for invertible matrices"]
    SQ --> ND["Non-defective: EVD exists (P may be non-orthogonal)"]
    ND --> NO["Normal: AᵀA = AAᵀ, orthonormal eigenvectors over ℂ"]
    NO --> SY["Symmetric: real eigenvalues, A = QΛQᵀ"]
    NO --> OR["Orthogonal: AᵀA = I, rotations and reflections"]
    SY --> SPD["Symmetric positive definite: Cholesky, EVD = SVD"]
    SY --> DI["Diagonal"]
    DI --> ID["Identity"]
```

Reading the diagram: every class includes the ones below it, Cholesky A = LLᵀ needs an SPD matrix, and a defective square matrix such as a shear has an SVD and an LU but no eigendecomposition.

**A ratings matrix.** Let rows be users and columns be movies, entry = a rating. If people have a few "tastes", the matrix is close to low rank, and the SVD finds the tastes: a right singular vector vₖ is a pattern over movies, the matching left singular vector uₖ says how strongly each user follows it, and σₖ is the pattern's strength. Step 7 shows this on a tiny made-up table. This is the idea of collaborative filtering by matrix factorization ([6.18](../../06-classical-ml/18-recommender-systems/README.md)).

### Why the SVD via AᵀA is numerically worse

The derivation above is also an algorithm: form AᵀA, take its eigendecomposition, take square roots. It works on paper and fails in floating point for small singular values. Double precision keeps about 16 significant digits relative to the largest entry. AᵀA has eigenvalues σᵢ², so a singular value σᵢ shows up as σᵢ², and if σᵢ/σ₁ is below about √ε ≈ 1.5 × 10⁻⁸ (ε = 2.2 × 10⁻¹⁶ is machine epsilon), then σᵢ²/σ₁² < ε and it is drowned by rounding error of size ε·σ₁². You get garbage of order √ε·σ₁ for σᵢ, sometimes a slightly negative eigenvalue whose square root does not exist, and inaccurate vectors. Library SVDs (Golub–Kahan bidiagonalization followed by an iterative step) work on A directly with orthogonal transformations, so they find every singular value to an *absolute* accuracy of about ε·σ₁, roughly √ε times better for the small ones ([Trefethen, Bau 1997](#references), Lecture 31).

A clean example is the Läuchli matrix with δ = 10⁻⁸:

```text
A = [1 1]       AᵀA = [1 + δ²    1   ]       exact singular values: √(2 + δ²) and δ
    [δ 0]             [  1     1 + δ²]
    [0 δ]
```

In floating point, 1 + δ² = 1 + 10⁻¹⁶ rounds to exactly 1, so the computed AᵀA is [[1, 1], [1, 1]], which is singular. The AᵀA route reports σ₂ = 0, losing the information completely, while a proper SVD returns 10⁻⁸. Step 5 runs this.

## Build it

The code is in [`src/svd_scratch.py`](src/svd_scratch.py).

### Step 1: the worked example, by eigendecomposition of AᵀA

```python
import numpy as np

A = np.array([[3.0, 0.0], [4.0, 5.0]])
evals, V = np.linalg.eigh(A.T @ A)                 # ascending order
order = np.argsort(evals)[::-1]
evals, V = evals[order], V[:, order]
s = np.sqrt(evals)
U = (A @ V) / s                                    # u_i = A v_i / sigma_i, column by column

print("eigenvalues of A^T A:", np.round(evals, 10))
print("singular values:", np.round(s, 4), " (3*sqrt(5), sqrt(5)) =", np.round([3 * np.sqrt(5), np.sqrt(5)], 4))
print("U^T U = I:", np.allclose(U.T @ U, np.eye(2)), "  U S V^T = A:", np.allclose(U @ np.diag(s) @ V.T, A))
print("u1 * sqrt(10) =", np.round(U[:, 0] * np.sqrt(10), 6), " (up to sign: (1, 3))")
print("product of singular values:", round(s.prod(), 10), " |det A| =", round(abs(np.linalg.det(A)), 10))
```

Expected output:

```text
eigenvalues of A^T A: [45.  5.]
singular values: [6.7082 2.2361]  (3*sqrt(5), sqrt(5)) = [6.7082 2.2361]
U^T U = I: True   U S V^T = A: True
u1 * sqrt(10) = [1. 3.]  (up to sign: (1, 3))
product of singular values: 15.0  |det A| = 15.0
```

### Step 2: the general construction, and a rectangular matrix

```python
from svd_scratch import svd_via_eig

rng = np.random.default_rng(0)
M = rng.normal(size=(6, 4))
U_m, s_m, Vt_m = svd_via_eig(M)
s_lib = np.linalg.svd(M, compute_uv=False)

print("ours:   ", np.round(s_m, 6))
print("library:", np.round(s_lib, 6))
print("reconstruction ok:", np.allclose((U_m * s_m) @ Vt_m, M), "  U is 6x4 with orthonormal columns:", U_m.shape, np.allclose(U_m.T @ U_m, np.eye(4)))

R2 = rng.normal(size=(6, 2)) @ rng.normal(size=(2, 4))          # rank 2 by construction
print("singular values of a rank-2 matrix:", np.round(np.linalg.svd(R2, compute_uv=False), 10))
```

Expected output:

```text
ours:    [3.036073 2.03354  1.856326 0.895371]
library: [3.036073 2.03354  1.856326 0.895371]
reconstruction ok: True   U is 6x4 with orthonormal columns: (6, 4) True
singular values of a rank-2 matrix: [4.53819994 1.33148626 0.         0.        ]
```

On this well-conditioned matrix the two methods agree to all printed digits. A rank-2 matrix has exactly two nonzero singular values (the zeros print as 0 after rounding to 10 places; in floating point they are around 10⁻¹⁶).

### Step 3: rotate, stretch, rotate

Send 2,000 points of the unit circle through A from Step 1 and measure the ellipse.

```python
theta = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
circle = np.vstack([np.cos(theta), np.sin(theta)])            # 2 x 2000
ellipse = A @ circle
lengths = np.linalg.norm(ellipse, axis=0)

i_max = np.argmax(lengths)
print(f"longest image {lengths.max():.4f} (sigma_1 = {s[0]:.4f}), shortest {lengths.min():.4f} (sigma_2 = {s[1]:.4f})")
direction = ellipse[:, i_max] / lengths[i_max]
print("direction of the longest axis matches +-u1:", np.isclose(abs(direction @ U[:, 0]), 1.0, atol=1e-5))
print("the input that lands there matches +-v1:", np.isclose(abs(circle[:, i_max] @ V[:, 0]), 1.0, atol=1e-5))
```

Expected output:

```text
longest image 6.7082 (sigma_1 = 6.7082), shortest 2.2361 (sigma_2 = 2.2361)
direction of the longest axis matches +-u1: True
the input that lands there matches +-v1: True
```

### Step 4: low-rank approximation of an image

scikit-learn ships two sample photos (427×640 pixels). We use one in grayscale and keep every second pixel in each direction, so the matrix is 214×320 and the code runs in a moment.

```python
from sklearn.datasets import load_sample_image

from svd_scratch import low_rank_approx

img = load_sample_image("china.jpg").mean(axis=2)[::2, ::2] / 255.0   # 214 x 320, values in [0, 1]
U_i, s_i, Vt_i = np.linalg.svd(img, full_matrices=False)
m, n = img.shape

print(f"image {m}x{n}, top singular values {np.round(s_i[:4], 1)}")
for k in (5, 10, 20, 40):
    A_k = (U_i[:, :k] * s_i[:k]) @ Vt_i[:k]          # same as low_rank_approx(img, k)
    err_2 = np.linalg.svd(img - A_k, compute_uv=False)[0]   # spectral norm = top singular value
    err_f = np.linalg.norm(img - A_k, "fro")
    rel = err_f / np.linalg.norm(img, "fro")
    stored = k * (m + n + 1) / (m * n)
    print(f"k={k:3d}: |A-A_k|_2 = {err_2:.4f} vs sigma_k+1 = {s_i[k]:.4f}; "
          f"relative Frobenius error {rel:.3f}; storage {stored:.1%} of the original")
```

Expected output:

```text
image 214x320, top singular values [163.8  30.1  19.1  11.4]
k=  5: |A-A_k|_2 = 8.1370 vs sigma_k+1 = 8.1370; relative Frobenius error 0.183; storage 3.9% of the original
k= 10: |A-A_k|_2 = 5.8230 vs sigma_k+1 = 5.8230; relative Frobenius error 0.159; storage 7.8% of the original
k= 20: |A-A_k|_2 = 3.8303 vs sigma_k+1 = 3.8303; relative Frobenius error 0.133; storage 15.6% of the original
k= 40: |A-A_k|_2 = 2.6328 vs sigma_k+1 = 2.6328; relative Frobenius error 0.103; storage 31.2% of the original
```

The spectral-norm error equals σₖ₊₁ exactly, as Eckart–Young predicts. The first singular value is five times the second: most of the image is one rank-one "average brightness" pattern, and detail lives in a long tail of smaller singular values.

### Step 5: the AᵀA route breaks

```python
delta = 1e-8
lauchli = np.array([[1.0, 1.0], [delta, 0.0], [0.0, delta]])

print("A^T A as stored:", (lauchli.T @ lauchli).tolist())
s_eig = np.sqrt(np.clip(np.linalg.eigvalsh(lauchli.T @ lauchli), 0, None))[::-1]
print("singular values via A^T A:", s_eig)
print("singular values via np.linalg.svd:", np.linalg.svd(lauchli, compute_uv=False))
print("exact:", np.sqrt(2 + delta ** 2), delta)
```

Expected output:

```text
A^T A as stored: [[1.0, 1.0], [1.0, 1.0]]
singular values via A^T A: [1.41421356 0.        ]
singular values via np.linalg.svd: [1.41421356e+00 1.00000000e-08]
exact: 1.4142135623730951 1e-08
```

The information about δ is destroyed the moment AᵀA is formed, before any eigenvalue routine runs; no eigensolver can recover it. A milder loss affects singular values *above* that threshold: through AᵀA the relative error of σᵢ can be as large as about ε(σ₁/σᵢ)², so a singular value 10⁻⁴·σ₁ can lose up to about 8 of its 16 digits, while below about 10⁻⁸·σ₁ everything is lost, as here.

### Step 6: the pseudo-inverse gives the minimum-norm solution

```python
from svd_scratch import pinv_via_svd

A_under = np.array([[1.0, 2.0, 0.0, 1.0],
                    [2.0, 4.0, 1.0, 3.0],
                    [3.0, 6.0, 1.0, 4.0]])           # the rank-2 matrix from chapter 2.5
b = A_under @ np.ones(4)

x_plus = pinv_via_svd(A_under) @ b
x_other = np.ones(4)                                 # also an exact solution
print("both solve A x = b:", np.allclose(A_under @ x_plus, b), np.allclose(A_under @ x_other, b))
print(f"|x+| = {np.linalg.norm(x_plus):.4f}  <  |(1,1,1,1)| = {np.linalg.norm(x_other):.4f}")
print("same as lstsq:", np.allclose(x_plus, np.linalg.lstsq(A_under, b, rcond=None)[0]))
```

Expected output:

```text
both solve A x = b: True True
|x+| = 1.9069  <  |(1,1,1,1)| = 2.0000
same as lstsq: True
```

### Step 7: tastes in a ratings matrix

```python
from svd_scratch import evd_svd_relations, is_normal

movies = ["Alien", "Matrix", "Inception", "Titanic", "Notebook"]
ratings = np.array([[5, 5, 4, 1, 1],          # three science-fiction fans
                    [4, 5, 5, 1, 2],
                    [5, 4, 5, 2, 1],
                    [1, 2, 1, 5, 5],          # two romance fans
                    [1, 1, 2, 4, 5],
                    [3, 3, 3, 3, 3]], dtype=float)   # one person who rates everything 3
Ur, sr, Vtr = np.linalg.svd(ratings, full_matrices=False)
if Vtr[1, 0] < 0:                              # fix the sign: second pattern is positive on science fiction
    Ur[:, 1], Vtr[1] = -Ur[:, 1], -Vtr[1]
print("singular values:", np.round(sr, 3))
print("share of squared Frobenius norm in the first two:", round(float((sr[:2] ** 2).sum() / (sr ** 2).sum()), 4))
print("pattern 1 over movies (overall liking):", np.round(np.abs(Vtr[0]), 2))
print("pattern 2 over movies (sci-fi minus romance):", {m: float(round(v, 2)) for m, v in zip(movies, Vtr[1])})
print("pattern 2 over users:", np.round(Ur[:, 1], 2))
R2 = Ur[:, :2] * sr[:2] @ Vtr[:2]
print("max error of the rank-2 reconstruction:", round(float(np.abs(R2 - ratings).max()), 2))
```

Expected output:

```text
singular values: [17.053  7.932  1.431  1.414  0.49 ]
share of squared Frobenius norm in the first two: 0.988
pattern 1 over movies (overall liking): [0.49 0.51 0.51 0.34 0.36]
pattern 2 over movies (sci-fi minus romance): {'Alien': 0.34, 'Matrix': 0.26, 'Inception': 0.26, 'Titanic': -0.57, 'Notebook': -0.65}
pattern 2 over users: [ 0.36  0.27  0.29 -0.63 -0.55 -0.13]
max error of the rank-2 reconstruction: 0.67
```

The first singular vector is the overall level (everybody likes everything somewhat, and all its entries share one sign). The second separates the genres: positive on the three science-fiction titles, negative on the two romances, and users line up the same way. A user's row in U scaled by Σ is that user's position in "taste space".

### Step 8: symmetric, SPD and normal matrices

```python
rs = np.random.default_rng(4)
M8 = rs.normal(size=(5, 5))
S8 = M8 + M8.T                                      # symmetric, indefinite
P8 = M8 @ M8.T + np.eye(5)                          # symmetric positive definite
th = 0.9
rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
print("symmetric indefinite:", evd_svd_relations(S8), "  has negative eigenvalue:", bool(np.linalg.eigvalsh(S8).min() < 0))
print("SPD:", evd_svd_relations(P8))
print("rotation is normal:", is_normal(rot), " symmetric:", np.allclose(rot, rot.T), " singular values:", np.round(np.linalg.svd(rot)[1], 6),
      " eigenvalues:", np.round(np.linalg.eigvals(rot), 4))
print("shear is normal:", is_normal(np.array([[1.0, 1.0], [0.0, 1.0]])), " (so no orthonormal eigenbasis exists)")
```

Expected output:

```text
symmetric indefinite: {'sigma == |lambda|': True}   has negative eigenvalue: True
SPD: {'sigma == |lambda|': True, 'U == V up to signs': True}
rotation is normal: True  symmetric: False  singular values: [1. 1.]  eigenvalues: [0.6216+0.7833j 0.6216-0.7833j]
shear is normal: False  (so no orthonormal eigenbasis exists)
```

## Use it

```python
from scipy.linalg import pinv as sp_pinv
from sklearn.decomposition import PCA, TruncatedSVD

U_l, s_l, Vt_l = np.linalg.svd(M, full_matrices=False)       # thin SVD: U is 6x4
print("thin SVD shapes:", U_l.shape, s_l.shape, Vt_l.shape, " full U would be 6x6")
print("same singular values as ours:", np.allclose(s_l, s_m))
print("same subspaces (projectors):", np.allclose(U_l @ U_l.T, U_m @ U_m.T), np.allclose(Vt_l.T @ Vt_l, Vt_m.T @ Vt_m))
print("pinv matches scipy:", np.allclose(pinv_via_svd(A_under), sp_pinv(A_under)))
print(f"condition number: {np.linalg.cond(M):.4f} = s1/s4 = {s_l[0] / s_l[-1]:.4f}")

# PCA from the SVD of the centred data, versus scikit-learn
X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
Xc = X - X.mean(axis=0)
_, s_x, Vt_x = np.linalg.svd(Xc, full_matrices=False)
pca = PCA().fit(X)
print("PCA variances = s^2/(n-1):", np.allclose(pca.explained_variance_, s_x ** 2 / (len(X) - 1)))
print("PCA directions = rows of V^T (up to sign):", np.allclose(np.abs(pca.components_ @ Vt_x.T), np.eye(5), atol=1e-8))

tsvd = TruncatedSVD(n_components=2, algorithm="arpack").fit(img)
print("TruncatedSVD top-2 singular values:", np.round(tsvd.singular_values_, 4), " ours:", np.round(s_i[:2], 4))
```

Expected output:

```text
thin SVD shapes: (6, 4) (4,) (4, 4)  full U would be 6x6
same singular values as ours: True
same subspaces (projectors): True True
pinv matches scipy: True
condition number: 3.3909 = s1/s4 = 3.3909
PCA variances = s^2/(n-1): True
PCA directions = rows of V^T (up to sign): True
TruncatedSVD top-2 singular values: [163.8333  30.1304]  ours: [163.8333  30.1304]
```

`TruncatedSVD` computes only the top k singular triples with an iterative method (the same family as power iteration in [2.7](../07-eigenvalues-and-eigenvectors/README.md)), which is what you want for a huge sparse matrix such as a document–term matrix.

## Common mistakes

- **Computing the SVD (or PCA) through `eigh(A.T @ A)`.** It squares the condition number and throws away singular values below about 10⁻⁸·σ₁. Call `np.linalg.svd` on A (or on the centred data for PCA).
- **Asking for the full SVD of a tall matrix.** `np.linalg.svd(A)` defaults to `full_matrices=True`, which builds an m×m U. For a 100,000×50 matrix that is 10¹⁰ numbers. Use `full_matrices=False`.
- **Forgetting that NumPy returns Vᵀ, not V.** The right singular vectors are the *rows* of the third output.
- **Expecting matching signs across libraries.** (**u**ᵢ, **v**ᵢ) and (−**u**ᵢ, −**v**ᵢ) are both valid. Compare up to sign, or compare projectors.
- **Running PCA on uncentred data.** The SVD of raw X then mixes the mean into the first component. PCA is the SVD of the *centred* matrix.

## Summary

- Every matrix factors as A = UΣVᵀ: rotate (Vᵀ), stretch by σ₁ ≥ σ₂ ≥ … ≥ 0 (Σ), rotate (U); A**v**ᵢ = σᵢ**u**ᵢ and rank = number of nonzero σᵢ.
- The vᵢ and σᵢ² are the eigenvectors and eigenvalues of AᵀA; the uᵢ are A**v**ᵢ/σᵢ (and the eigenvectors of AAᵀ).
- ‖A‖₂ = σ₁, ‖A‖_F = √Σσᵢ², κ(A) = σ₁/σₙ, and κ(AᵀA) = κ(A)².
- Truncating to k terms gives the best rank-k approximation (Eckart–Young), with spectral error σₖ₊₁; A⁺ = VΣ⁺Uᵀ gives minimum-norm least squares.
- The eigendecomposition needs a square, non-defective matrix and one basis; the SVD exists for every matrix and uses two orthogonal bases. For symmetric A, σ = |λ|, and for SPD A the two decompositions coincide. Normal matrices (AᵀA = AAᵀ) are those with an orthonormal eigenbasis over ℂ; Cholesky needs SPD.
- PCA is the SVD of the centred data: directions **v**ᵢ, variances σᵢ²/(n − 1). Compute it with a library SVD, never through AᵀA.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 4.5–4.6 (SVD, matrix approximation, Eckart–Young), 4.5.3 (comparison with the eigendecomposition), 4.7 (the matrix-decomposition map) and 10.4 (PCA via the SVD).
- Stewart, G. W. (1993). On the early history of the singular value decomposition. *SIAM Review*, 35(4), 551–566. https://doi.org/10.1137/1035134
- Eckart, C., Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3), 211–218. https://doi.org/10.1007/BF02288367
- Golub, G., Kahan, W. (1965). Calculating the singular values and pseudo-inverse of a matrix. *Journal of the Society for Industrial and Applied Mathematics, Series B: Numerical Analysis*, 2(2), 205–224. https://doi.org/10.1137/0702016
- Trefethen, L. N., Bau, D. (1997). *Numerical Linear Algebra*. SIAM. Lectures 4–5 (the SVD) and 31 (computing it).
- Hu, E. J., Shen, Y., Wallis, P., et al. (2021). LoRA: Low-rank adaptation of large language models. arXiv:2106.09685. https://arxiv.org/abs/2106.09685
