# 2.6 Norms, inner products, and projections

> Track: **Core** · Time: ~80 min · Prerequisites: [2.2 Vectors](../02-vectors/README.md), [2.4 Linear systems and inverses](../04-linear-systems-and-inverses/README.md), [2.5 Vector spaces, basis, and rank](../05-vector-spaces-basis-rank/README.md)
>
> You will be able to: compute and compare L1, L2 and L∞ norms, prove the Cauchy–Schwarz inequality, project a vector onto a line and onto a subspace, derive least squares as a projection, and build an orthonormal basis with Gram–Schmidt, knowing why the "modified" version is the one to use.

**Origin.** Adrien-Marie Legendre published the method of least squares in 1805; Gauss, who said he had used it since 1795, gave its probabilistic justification in 1809 ([Stigler 1981](#references)). The orthogonalization procedure is named after Jørgen Pedersen Gram (1883) and Erhard Schmidt (1907), though Laplace had already used it ([Leon, Björck, Gander 2013](#references)).

## Why this matters

Fitting a linear regression is projecting a vector onto a subspace. Once you see that, three facts that look like separate rules of thumb become one picture: the residuals are uncorrelated with every feature, adding a feature can never increase the training error, and the fitted values do not depend on how the features are scaled or combined, only on the space they span. Norms do the same for regularization: the L2 penalty of ridge regression and the L1 penalty of the lasso differ only in the shape of a "unit ball", and that shape is why the lasso sets weights exactly to zero ([6.4](../../06-classical-ml/04-regularization/README.md)). And `np.linalg.lstsq`, `np.linalg.qr` and much of numerical linear algebra rest on orthonormal bases, built by the procedure in this chapter.

## Intuition

Stand a stick **x** on the floor at an angle and shine a light straight down. Its shadow is the **projection** of **x** onto the floor. The shadow is the point on the floor closest to the tip of the stick, and the line from the tip to the shadow is perpendicular to the floor. "Closest point" and "perpendicular error" are the same thing. That one fact is all of least squares: when the data **y** cannot be matched exactly by any combination of features, the best you can do is its shadow on the space of things you *can* match.

Length itself has more than one sensible definition. A taxi in a grid city travels |Δx| + |Δy| (the L1 length); a bird flies √(Δx² + Δy²) (L2); a chess king needs max(|Δx|, |Δy|) moves (L∞). Each defines a different "circle": the set of points at distance 1 is a diamond, a round circle, and a square.

## The idea, precisely

### Norms

A **norm** is a function ‖·‖ from vectors to numbers with, for all **x**, **y** and scalars c:

```text
‖x‖ ≥ 0, and ‖x‖ = 0 only for x = 0       (positive)
‖c·x‖ = |c|·‖x‖                            (scales)
‖x + y‖ ≤ ‖x‖ + ‖y‖                        (triangle inequality: a detour is never shorter)
```

The **p-norms**, for p ≥ 1:

```text
‖x‖₁ = |x₁| + … + |xₙ|            ‖x‖₂ = √(x₁² + … + xₙ²)            ‖x‖∞ = maxᵢ |xᵢ|
‖x‖ₚ = (|x₁|ᵖ + … + |xₙ|ᵖ)^(1/p)
```

Example: for **x** = (3, −4), ‖**x**‖₁ = 7, ‖**x**‖₂ = 5, ‖**x**‖∞ = 4. In general ‖**x**‖∞ ≤ ‖**x**‖₂ ≤ ‖**x**‖₁. The "L0 norm", the number of nonzero entries, is not a norm (it fails the scaling rule) but it is what sparsity means; L1 is its closest convex stand-in.

### Inner products

The dot product is one example of an **inner product** ⟨**x**, **y**⟩: a function of two vectors that is

```text
symmetric:           ⟨x, y⟩ = ⟨y, x⟩
linear in each slot: ⟨a·x + b·z, y⟩ = a⟨x, y⟩ + b⟨z, y⟩
positive definite:   ⟨x, x⟩ > 0 for every x ≠ 0
```

For any symmetric matrix M with **x**ᵀM**x** > 0 for all **x** ≠ **0** (a **positive definite** matrix), ⟨**x**, **y**⟩_M = **x**ᵀM**y** is an inner product. Different inner products measure length and angle differently; the Mahalanobis distance in statistics is one with M the inverse covariance matrix. Every inner product gives a norm ‖**x**‖ = √⟨**x**, **x**⟩.

### Which matrices are inner products, and what is a distance

The weighted inner product above is not a special case. **Every** inner product on an n-dimensional space has the form ⟨x, y⟩ = x̂ᵀAŷ for some symmetric positive definite A, once vectors are written by their coordinates x̂, ŷ in a basis. To see it, take a basis b₁, …, bₙ and write x = Σψᵢbᵢ, y = Σφⱼbⱼ. By linearity in each slot,

```text
⟨x, y⟩ = Σᵢ Σⱼ ψᵢ φⱼ ⟨bᵢ, bⱼ⟩ = ψᵀ A φ,       with   Aᵢⱼ := ⟨bᵢ, bⱼ⟩   (the Gram matrix).
```

A is symmetric because ⟨bᵢ, bⱼ⟩ = ⟨bⱼ, bᵢ⟩, and ψᵀAψ = ⟨x, x⟩ > 0 for every nonzero coordinate vector ψ, so A is positive definite. Conversely every symmetric positive definite A defines an inner product by the same formula. Two consequences: A is invertible (if Aψ = 0 then ψᵀAψ = 0, which forces ψ = 0, so the null space is {0}), and every diagonal entry is positive, aᵢᵢ = ⟨bᵢ, bᵢ⟩ = ‖bᵢ‖² > 0. Choosing an inner product is choosing an SPD matrix; the Mahalanobis distance uses the inverse covariance, and the Gram matrices of the kernels in [7.3](../../07-statistical-learning-theory/03-kernels-and-rkhs/README.md) are exactly this object.

An inner product gives a norm, and a norm gives a **distance** d(x, y) = ‖x − y‖. A distance function ("metric") has three properties: d(x, y) ≥ 0 with d(x, y) = 0 only for x = y, symmetry d(x, y) = d(y, x), and the triangle inequality d(x, z) ≤ d(x, y) + d(y, z) (apply the norm's triangle inequality to x − z = (x − y) + (y − z)).

Not every norm comes from an inner product. Norms that do satisfy the **parallelogram law** ‖x + y‖² + ‖x − y‖² = 2‖x‖² + 2‖y‖², which expands to an identity once you write each squared norm as an inner product. The ℓ₁ norm breaks it: for x = (1, 0), y = (0, 1) the left side is 2² + 2² = 8 and the right side is 4. So no inner product produces ℓ₁ distances, and the geometry of "angle" is simply not available there.

### The Cauchy–Schwarz inequality, proved

```text
|⟨x, y⟩| ≤ ‖x‖·‖y‖,   with equality exactly when one vector is a multiple of the other.
```

Proof. If **y** = **0** both sides are 0. Otherwise, for every real t, the squared length of **x** − t**y** is nonnegative. Expand it with the rules above:

```text
0 ≤ ⟨x − t y, x − t y⟩ = ‖x‖² − 2t⟨x, y⟩ + t²‖y‖².
```

The right side is a quadratic in t that never goes below zero, so it has at most one real root, and its discriminant (from [2.1](../01-functions-and-algebra/README.md)) is at most zero: 4⟨**x**, **y**⟩² − 4‖**x**‖²‖**y**‖² ≤ 0. Rearrange and take square roots. Equality means the quadratic touches zero, so **x** − t**y** = **0** for some t. ∎

Cauchy–Schwarz is what makes cos θ = ⟨**x**, **y**⟩/(‖**x**‖‖**y**‖) a valid cosine (between −1 and 1) in any dimension and for any inner product. It also gives the triangle inequality for the induced norm: ‖**x** + **y**‖² = ‖**x**‖² + 2⟨**x**, **y**⟩ + ‖**y**‖² ≤ ‖**x**‖² + 2‖**x**‖‖**y**‖ + ‖**y**‖² = (‖**x**‖ + ‖**y**‖)².

### Orthonormal bases and orthogonal matrices

Vectors **q**₁, …, **q**ₖ are **orthonormal** if each has length 1 and each pair is orthogonal: **q**ᵢ · **q**ⱼ = 1 if i = j, else 0. Stack them as the columns of Q; then QᵀQ = I.

Orthonormal bases make coordinates free. If **x** = c₁**q**₁ + … + cₙ**q**ₙ, take the dot product with **q**ⱼ: every term vanishes except cⱼ, so **cⱼ = q**ⱼ **· x**. No linear system to solve.

A square Q with QᵀQ = I is an **orthogonal matrix**. Then Q⁻¹ = Qᵀ, and Q preserves lengths and dot products: (Q**x**) · (Q**y**) = **x**ᵀQᵀQ**y** = **x** · **y**. In 2D the orthogonal matrices are exactly the rotations (det +1) and the reflections (det −1); in general they are products of reflections, and their determinant is ±1.

### Projection onto a line

Given a nonzero **a**, find the point p = c·**a** on the line through **a** closest to **x**. The error **x** − c**a** must be perpendicular to **a** (if it were not, sliding along the line would shorten it):

```text
a · (x − c·a) = 0    →    a·x − c·(a·a) = 0    →    c = (a·x)/(a·a)
p = (aᵀx / aᵀa) · a = (a aᵀ / aᵀa) x
```

So projection onto the line is multiplication by the matrix P = **a****a**ᵀ/(**a**ᵀ**a**). It has two defining properties: P² = P (projecting twice changes nothing) and Pᵀ = P.

Worked example: **x** = (2, 3), **a** = (1, 1). c = (2 + 3)/2 = 2.5, p = (2.5, 2.5), error **x** − p = (−0.5, 0.5), and (−0.5, 0.5) · (1, 1) = 0.

### Projection onto a subspace, and least squares

Now the subspace is the column space of an m×n matrix A with independent columns, and we want the point A**x̂** in it closest to **b**. The error **b** − A**x̂** must be orthogonal to every column of A, which in matrix form is Aᵀ(**b** − A**x̂**) = **0**:

```text
AᵀA x̂ = Aᵀ b                               (the normal equations)
x̂ = (AᵀA)⁻¹ Aᵀ b,     p = A x̂ = A (AᵀA)⁻¹ Aᵀ b,     P = A (AᵀA)⁻¹ Aᵀ
```

AᵀA is invertible because A has independent columns ([2.5](../05-vector-spaces-basis-rank/README.md)): if AᵀA**v** = **0**, then **v**ᵀAᵀA**v** = ‖A**v**‖² = 0, so A**v** = **0**, and independent columns force **v** = **0**. (The same argument shows rank(AᵀA) = rank(A).)

Why this is the *closest* point, not just a point with perpendicular error: for any other **x**, write **b** − A**x** = (**b** − A**x̂**) + A(**x̂** − **x**). The first part is orthogonal to the column space and the second lies in it, so by Pythagoras

```text
‖b − Ax‖² = ‖b − Ax̂‖² + ‖A(x̂ − x)‖² ≥ ‖b − Ax̂‖².
```

This is **least squares**: x̂ minimizes the sum of squared errors ‖**b** − A**x**‖². In regression, A is the design matrix X, **b** is the target **y**, and the fitted values ŷ = X**ŵ** are the projection of **y** onto the column space of X. The geometry gives, for free:

- the residual **y** − ŷ is orthogonal to every feature column: Xᵀ(**y** − ŷ) = **0**;
- if X has a column of ones (an intercept), the residuals sum to zero;
- adding a column can only enlarge the subspace, so the training error can only go down or stay the same.

### The orthogonal complement

Given a subspace U of ℝᴰ, its **orthogonal complement** is the set of everything perpendicular to all of U:

```text
U⊥ = { v : ⟨v, u⟩ = 0 for every u ∈ U }.
```

It is a subspace, U ∩ U⊥ = {0} (a vector orthogonal to itself has ⟨v, v⟩ = 0), and dim U + dim U⊥ = D: take an orthonormal basis of U, extend it to an orthonormal basis of ℝᴰ by Gram–Schmidt (below), and the added vectors span U⊥. Every x then splits **uniquely** as x = π_U(x) + π_{U⊥}(x) with π_{U⊥}(x) = x − π_U(x), the error vector of the projection above. (If u + w = u′ + w′ with u, u′ ∈ U and w, w′ ∈ U⊥, then u − u′ = w′ − w lies in both, so it is 0.)

Two uses. First, a hyperplane in ℝᴰ is a subspace U of dimension D − 1, so U⊥ is a single line spanned by a **normal vector** **w**, and U = {x : **w**ᵀx = 0}; this is how the decision boundary of a linear classifier is described. Second, the fundamental split of a matrix ([2.5](../05-vector-spaces-basis-rank/README.md)): x is in the null space of A exactly when every row of A is orthogonal to it, so N(A) = (row space of A)⊥ and ℝⁿ = row(A) ⊕ N(A). The same argument gives N(Aᵀ) = C(A)⊥, which is why the least-squares residual lies in N(Aᵀ).

### Inner products of functions

Vectors in ℝⁿ are lists, but a function can be treated as a vector with a continuum of entries, and the sum over entries becomes an integral. On the interval [a, b], the inner product of two functions u and v is

```text
⟨u, v⟩ = ∫ₐᵇ u(x) v(x) dx,        ‖u‖ = √⟨u, u⟩.
```

It is symmetric, linear and positive for nonzero (continuous) u, so everything above applies: orthogonality, Cauchy–Schwarz, projection. The classic orthogonal family on [−π, π] is {1, sin x, cos x, sin 2x, cos 2x, …}: any two different members have inner product 0 (for instance ∫ sin(kx) sin(lx) dx = 0 for k ≠ l, by the product-to-sum identities), while ⟨sin kx, sin kx⟩ = ⟨cos kx, cos kx⟩ = π and ⟨1, 1⟩ = 2π. Projecting a function f onto the span of the first 2K + 1 of them, with the formula c = ⟨f, g⟩/⟨g, g⟩ per orthogonal direction g, gives the best approximation in the mean-squared sense, the truncated **Fourier series**. This idea, "functions are vectors and kernels are inner products", is what lies behind kernels and RKHS ([7.3](../../07-statistical-learning-theory/03-kernels-and-rkhs/README.md)) and Gaussian processes ([7.7](../../07-statistical-learning-theory/07-gaussian-processes/README.md)).

### Projection onto an affine subspace; distance to a hyperplane

Projection onto a line or subspace assumed it passes through the origin. For an affine subspace L = x₀ + U ([2.5](../05-vector-spaces-basis-rank/README.md)), shift to the origin, project, and shift back:

```text
π_L(x) = x₀ + π_U(x − x₀),       distance d(x, L) = ‖x − π_L(x)‖.
```

For a hyperplane L = {z : **w**ᵀz + b = 0}, the direction space is U = **w**⊥, so the part of x − x₀ outside U is its component along **w**: (**w**ᵀ(x − x₀)/‖**w**‖²)**w**. Since **w**ᵀx₀ = −b, that coefficient is (**w**ᵀx + b)/‖**w**‖². Therefore

```text
π_L(x) = x − ((wᵀx + b)/‖w‖²) w,        d(x, L) = |wᵀx + b| / ‖w‖.
```

The signed version (wᵀx + b)/‖**w**‖ is positive on the side **w** points to. This is the formula behind the margin of a support vector machine ([6.13](../../06-classical-ml/13-support-vector-machines/README.md)): the number f(x) = **w**ᵀx + b is a distance only after dividing by ‖**w**‖.

### Gram–Schmidt and QR

Gram–Schmidt turns independent vectors **a**₁, …, **a**ₙ into orthonormal **q**₁, …, **q**ₙ spanning the same space. Take each vector, subtract its projections onto the **q**'s found so far, and normalize what remains:

```text
v₁ = a₁                                     q₁ = v₁ / ‖v₁‖
v₂ = a₂ − (q₁·a₂) q₁                         q₂ = v₂ / ‖v₂‖
v₃ = a₃ − (q₁·a₃) q₁ − (q₂·a₃) q₂            q₃ = v₃ / ‖v₃‖     and so on.
```

Record the coefficients: rⱼⱼ = ‖**v**ⱼ‖ and rᵢⱼ = **q**ᵢ · **a**ⱼ for i < j. Rearranging the lines gives **a**ⱼ = r₁ⱼ**q**₁ + … + rⱼⱼ**q**ⱼ, which in matrix form is

```text
A = Q R       Q: m×n with orthonormal columns,   R: n×n upper triangular
```

With A = QR the normal equations simplify: AᵀA = RᵀQᵀQR = RᵀR, so RᵀR**x̂** = RᵀQᵀ**b**, and since R is invertible, **R x̂ = Qᵀb**, one back substitution. (With modified Gram–Schmidt, get Qᵀ**b** by running the algorithm on the augmented matrix [A | **b**] instead of multiplying **b** by the computed Q; exercise 5 shows the difference.) This avoids forming AᵀA, which matters because the condition number of AᵀA is the *square* of that of A ([2.8](../08-singular-value-decomposition/README.md) shows why), so the normal equations can lose twice as many digits.

**Classical versus modified.** The formulas above compute each coefficient from the original **a**ⱼ ("classical" Gram–Schmidt). In floating point, if the columns are nearly dependent, the small leftover **v**ⱼ is dominated by rounding errors and the computed **q**'s stop being orthogonal. **Modified** Gram–Schmidt subtracts the projections one at a time and computes each coefficient from the *partly reduced* vector: rᵢⱼ = **q**ᵢ · **v** with **v** updated after each subtraction. In exact arithmetic the two are identical; in floating point the modified version keeps orthogonality far better (its loss is proportional to the condition number of A; the classical version's can be much worse) ([Björck 1967](#references)). Library QR routines use Householder reflections, which are better still.

## Build it

The full versions are in [`src/projections_scratch.py`](src/projections_scratch.py).

### Step 1: three norms and their unit balls

```python
import math

import numpy as np


def lp_norm(x, p=2):
    if p == math.inf:
        return max(abs(v) for v in x)
    return sum(abs(v) ** p for v in x) ** (1.0 / p)


x = [3, -4]
print({p: lp_norm(x, p) for p in (1, 2, math.inf)})

# How much of the square [-1, 1]^2 lies inside each unit ball? (exact: 1/2, pi/4, 1)
rng = np.random.default_rng(0)
pts = rng.uniform(-1, 1, size=(20_000, 2))
for p in (1, 2, math.inf):
    inside = np.mean([lp_norm(q, p) <= 1 for q in pts])
    print(f"p={p}: fraction inside {inside:.3f}")
```

Expected output:

```text
{1: 7.0, 2: 5.0, inf: 4}
p=1: fraction inside 0.504
p=2: fraction inside 0.789
p=inf: fraction inside 1.000
```

The L1 ball is a diamond (half of the square), the L2 ball a disc (π/4 ≈ 0.785 of it) and the L∞ ball is the square itself. The diamond's corners lie on the axes, where some coordinates are exactly zero; that is the geometric reason L1 penalties produce sparse weights.

### Step 2: Cauchy–Schwarz and a weighted inner product

```python
def inner(x, y, M=None):
    if M is None:
        return sum(a * b for a, b in zip(x, y))
    return sum(x[i] * M[i][j] * y[j] for i in range(len(x)) for j in range(len(y)))


worst = 0.0
for _ in range(10_000):
    a, b = rng.normal(size=5), rng.normal(size=5)
    worst = max(worst, abs(inner(a, b)) / (math.sqrt(inner(a, a)) * math.sqrt(inner(b, b))))
print(f"largest |<a,b>| / (|a||b|) over 10,000 random pairs: {worst:.4f}  (never above 1)")

a = [1.0, 2.0, -1.0]
print("equality for parallel vectors:", math.isclose(abs(inner(a, [-3 * v for v in a])),
                                                      math.sqrt(inner(a, a)) * math.sqrt(inner([-3 * v for v in a], [-3 * v for v in a]))))

M = [[2.0, 0.5], [0.5, 1.0]]                    # symmetric positive definite
u, w = [1.0, 0.0], [0.0, 1.0]
print("<u, w> =", inner(u, w), " but <u, w>_M =", inner(u, w, M), " -> orthogonal depends on the inner product")
```

Expected output:

```text
largest |<a,b>| / (|a||b|) over 10,000 random pairs: 0.9933  (never above 1)
equality for parallel vectors: True
<u, w> = 0.0  but <u, w>_M = 0.5  -> orthogonal depends on the inner product
```

### Step 3: projection onto a line

```python
def project_onto_line(x, a):
    c = inner(a, x) / inner(a, a)
    return [c * v for v in a]


p = project_onto_line([2, 3], [1, 1])
err = [2 - p[0], 3 - p[1]]
print("p =", p, " error =", err, " error . a =", inner(err, [1, 1]))

a_col = np.array([[1.0], [1.0]])
P = a_col @ a_col.T / (a_col.T @ a_col)
print("P =", P.tolist(), " P @ P == P:", np.allclose(P @ P, P), " P symmetric:", np.allclose(P, P.T))
```

Expected output:

```text
p = [2.5, 2.5]  error = [-0.5, 0.5]  error . a = 0.0
P = [[0.5, 0.5], [0.5, 0.5]]  P @ P == P: True  P symmetric: True
```

### Step 4: Gram–Schmidt, classical and modified

```python
def gram_schmidt(A, modified=True):
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ (v if modified else A[:, j])
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


A = np.array([[1.0, 1.0, 0.0],
              [1.0, 0.0, 1.0],
              [0.0, 1.0, 1.0],
              [1.0, 1.0, 1.0]])
Q, R = gram_schmidt(A)
print("Q^T Q = I:", np.allclose(Q.T @ Q, np.eye(3)), " QR = A:", np.allclose(Q @ R, A))
print("R =\n", np.round(R, 4))
```

Expected output:

```text
Q^T Q = I: True  QR = A: True
R =
 [[1.7321 1.1547 1.1547]
 [0.     1.291  0.5164]
 [0.     0.     1.1832]]
```

On well-behaved columns both versions agree. Now three columns that are nearly the same vector (ε = 10⁻⁸):

```python
eps = 1e-8
nearly_dependent = np.array([[1, 1, 1], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
for modified in (False, True):
    Q, _ = gram_schmidt(nearly_dependent, modified)
    loss = np.abs(Q.T @ Q - np.eye(3)).max()
    print(f"{'modified ' if modified else 'classical'}: max |Q^T Q - I| = {loss:.1e},  q2 . q3 = {Q[:, 1] @ Q[:, 2]:.1e}")
```

Expected output:

```text
classical: max |Q^T Q - I| = 5.0e-01,  q2 . q3 = 5.0e-01
modified : max |Q^T Q - I| = 7.1e-09,  q2 . q3 = 1.1e-16
```

The classical version returns **q**₂ and **q**₃ at 60° to each other (cosine 0.5) while claiming they are orthogonal. Here is why: 1 + ε² rounds to 1, so **q**₁ = (1, ε, 0, 0) exactly in floating point. Classical GS then computes both **v**₂ = (0, −ε, ε, 0) and **v**₃ = (0, −ε, 0, ε) against **q**₁ only, and these two share the −ε component. Modified GS removes **q**₂ from the partly reduced **v**₃ and gets (0, −ε/2, −ε/2, ε), which is orthogonal to **v**₂.

### Step 5: least squares as a projection

Fit a line to five points, by QR and by the normal equations.

```python
xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
ys = np.array([1.1, 2.9, 5.2, 7.1, 8.8])
X = np.column_stack([np.ones_like(xs), xs])

Q, R = gram_schmidt(X)
w_qr = np.linalg.solve(R, Q.T @ ys)                 # R w = Q^T y; fine here, X is well conditioned
w_normal = np.linalg.solve(X.T @ X, X.T @ ys)
y_hat = X @ w_qr
resid = ys - y_hat

print("weights (QR):     ", np.round(w_qr, 4))
print("weights (normal): ", np.round(w_normal, 4))
print("X^T residual:", np.round(X.T @ resid, 12) + 0.0, " sum of residuals:", round(resid.sum(), 12) + 0.0)
P = Q @ Q.T                                          # projector onto the column space
print("P y == y_hat:", np.allclose(P @ ys, y_hat), " P^2 == P:", np.allclose(P @ P, P))
```

Expected output:

```text
weights (QR):      [1.1  1.96]
weights (normal):  [1.1  1.96]
X^T residual: [0. 0.]  sum of residuals: 0.0
P y == y_hat: True  P^2 == P: True
```

These are the same weights as the normal-equations fit in [2.4](../04-linear-systems-and-inverses/README.md). The residual is orthogonal to both columns of X, so in particular (column of ones) it sums to zero.

### Step 6: Gram matrices, the parallelogram law, and the orthogonal complement

```python
from projections_scratch import (fourier_projection, function_inner, gram_matrix, hyperplane_distance, projection_matrix,
                                 orthogonal_complement, parallelogram_gap, project_affine)

B = rng.normal(size=(4, 3))                       # three basis vectors of a subspace of R^4, as columns
W = np.diag([1.0, 2.0, 3.0, 4.0])                 # a weighted inner product x^T W y
G = gram_matrix(B, W)
print("Gram matrix symmetric:", np.allclose(G, G.T), " smallest eigenvalue > 0:", np.linalg.eigvalsh(G).min() > 0,
      " diagonal positive:", bool((np.diag(G) > 0).all()))

x, y = np.array([1.0, 0.0, 2.0]), np.array([0.0, 1.0, -1.0])
print("parallelogram gap, p = 2:", round(parallelogram_gap(x, y, 2), 12) + 0.0, " p = 1:", parallelogram_gap(x, y, 1))
print("p = 1 with e1, e2:", parallelogram_gap(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 1))

Bperp = orthogonal_complement(B)                  # columns span the complement of col(B) in R^4
print("dims:", B.shape[1], "+", Bperp.shape[1], "=", B.shape[1] + Bperp.shape[1], "  B^T Bperp = 0:", np.allclose(B.T @ Bperp, 0))
v = rng.normal(size=4)
P = projection_matrix(B)
print("v = projection + complement part:", np.allclose(v, P @ v + (np.eye(4) - P) @ v),
      " complement part orthogonal to B:", np.allclose(B.T @ (np.eye(4) - P) @ v, 0))
```

Expected output:

```text
Gram matrix symmetric: True  smallest eigenvalue > 0: True  diagonal positive: True
parallelogram gap, p = 2: 0.0  p = 1: 8.0
p = 1 with e1, e2: 4.0
dims: 3 + 1 = 4   B^T Bperp = 0: True
v = projection + complement part: True  complement part orthogonal to B: True
```

### Step 7: functions as vectors, and a Fourier fit by projection

```python
print("<1, sin x>        =", round(function_inner(lambda t: np.ones_like(t), np.sin, -np.pi, np.pi), 8) + 0.0)
print("<sin 2x, sin 3x>  =", round(function_inner(lambda t: np.sin(2 * t), lambda t: np.sin(3 * t), -np.pi, np.pi), 8) + 0.0)
print("<sin 2x, cos 2x>  =", round(function_inner(lambda t: np.sin(2 * t), lambda t: np.cos(2 * t), -np.pi, np.pi), 8) + 0.0)
print("<sin 2x, sin 2x>  =", round(function_inner(lambda t: np.sin(2 * t), lambda t: np.sin(2 * t), -np.pi, np.pi), 6), " (pi = %.6f)" % np.pi)

f = lambda t: t                                    # approximate f(x) = x on [-pi, pi]
grid = np.linspace(-np.pi, np.pi, 4001)
for K in (1, 3, 10):
    coef, fit = fourier_projection(f, K)
    err = np.sqrt(function_inner(lambda t: (f(t) - fit(t)) ** 2, lambda t: np.ones_like(t), -np.pi, np.pi))
    print(f"K = {K:2d}: L2 error = {err:.3f}   first sin coefficients = {np.round(coef[1::2][:3], 3)}")
coef, fit = fourier_projection(f, 3)
print("residual orthogonal to sin 2x:", abs(function_inner(lambda t: f(t) - fit(t), lambda t: np.sin(2 * t), -np.pi, np.pi)) < 1e-6)
```

Expected output:

```text
<1, sin x>        = 0.0
<sin 2x, sin 3x>  = 0.0
<sin 2x, cos 2x>  = 0.0
<sin 2x, sin 2x>  = 3.141593  (pi = 3.141593)
K =  1: L2 error = 2.847   first sin coefficients = [2.]
K =  3: L2 error = 1.889   first sin coefficients = [ 2.    -1.     0.667]
K = 10: L2 error = 1.094   first sin coefficients = [ 2.    -1.     0.667]
residual orthogonal to sin 2x: True
```

For f(x) = x the exact sine coefficients are 2, −1, 2/3, …, that is 2(−1)^(k+1)/k, which the projection reproduces; the error shrinks as K grows but slowly, because x jumps when extended periodically.

### Step 8: affine projection and the distance to a hyperplane

```python
from scipy.optimize import minimize

w, b0 = np.array([2.0, -1.0, 2.0]), 3.0            # hyperplane 2x - y + 2z + 3 = 0
x = np.array([1.0, 4.0, -2.0])
d = hyperplane_distance(w, b0, x)

x0 = np.array([0.0, 3.0, 0.0])                     # a point on it: -3 + 3 = 0
U = np.column_stack([[1.0, 2.0, 0.0], [0.0, 2.0, 1.0]])   # two directions orthogonal to w
print("directions orthogonal to w:", np.allclose(U.T @ w, 0), " x0 on the plane:", np.isclose(w @ x0 + b0, 0))
p_aff = project_affine(x, x0, U)
print("projection lies on the plane:", np.isclose(w @ p_aff + b0, 0), " residual orthogonal to U:", np.allclose(U.T @ (x - p_aff), 0))
print("distance from the formula:", round(d, 6), " from the projection:", round(float(np.linalg.norm(x - p_aff)), 6))

brute = minimize(lambda s: np.linalg.norm(x - (x0 + U @ s)), np.zeros(2)).fun
print("brute-force minimum over the plane:", round(float(brute), 6))
```

Expected output:

```text
directions orthogonal to w: True  x0 on the plane: True
projection lies on the plane: True  residual orthogonal to U: True
distance from the formula: 1.0  from the projection: 1.0
brute-force minimum over the plane: 1.0
```

## Use it

```python
from scipy.linalg import hilbert
from sklearn.linear_model import LinearRegression

v = np.array([3.0, -4.0])
print("np.linalg.norm, ord 1, 2, inf:", np.linalg.norm(v, 1), np.linalg.norm(v), np.linalg.norm(v, np.inf))

Q_np, R_np = np.linalg.qr(X)                         # Householder QR (LAPACK)
print("same projector as ours:", np.allclose(Q_np @ Q_np.T, Q @ Q.T))
print("|R| entries agree:", np.allclose(np.abs(R_np), np.abs(R)))  # columns of Q may differ in sign

w_lstsq, *_ = np.linalg.lstsq(X, ys, rcond=None)
reg = LinearRegression().fit(xs[:, None], ys)
print("lstsq:", np.round(w_lstsq, 4), " sklearn:", round(reg.intercept_, 4), np.round(reg.coef_, 4))

H = hilbert(10)
for name, Qh in [("classical GS", gram_schmidt(H, False)[0]), ("modified GS", gram_schmidt(H, True)[0]),
                 ("numpy (Householder)", np.linalg.qr(H)[0])]:
    print(f"{name:20s} max |Q^T Q - I| = {np.abs(Qh.T @ Qh - np.eye(10)).max():.0e}")
```

Expected output:

```text
np.linalg.norm, ord 1, 2, inf: 7.0 5.0 4.0
same projector as ours: True
|R| entries agree: True
lstsq: [1.1  1.96]  sklearn: 1.1 [1.96]
classical GS         max |Q^T Q - I| = 1e+00
modified GS          max |Q^T Q - I| = 2e-04
numpy (Householder)  max |Q^T Q - I| = 9e-16
```

The numbers in the last three lines may differ slightly on another machine, but not the pattern. The 10×10 Hilbert matrix has condition number about 10¹³. Classical Gram–Schmidt loses orthogonality completely, modified loses it in proportion to the condition number, and Householder QR stays orthogonal to rounding level. Use the library QR; write Gram–Schmidt to understand it.

## Common mistakes

- **Solving least squares with `inv(X.T @ X) @ X.T @ y`.** It squares the condition number and adds an explicit inverse. Use `np.linalg.lstsq` (or `scipy.linalg.lstsq`), which uses an orthogonal factorization.
- **Forgetting to normalize.** The projection formula c = **a**·**x**/(**a**·**a**) works for any nonzero **a**; the shortcut c = **q**·**x** needs ‖**q**‖ = 1.
- **Classical Gram–Schmidt on real data.** Fine on paper, unreliable on nearly collinear columns. Use the modified version or a library QR.
- **Comparing Q's from different QR routines entry by entry.** A column of Q and the matching row of R can both flip sign. Compare projectors Q Qᵀ, or |R|.
- **Thinking residuals orthogonal to features means a good model.** It holds for every least-squares fit by construction. It says nothing about whether a line was the right model.

## Summary

- A norm measures length (positive, scales, triangle inequality); ‖·‖₁, ‖·‖₂, ‖·‖∞ have diamond, round and square unit balls.
- An inner product is symmetric, linear and positive definite; Cauchy–Schwarz |⟨**x**, **y**⟩| ≤ ‖**x**‖‖**y**‖ follows from ‖**x** − t**y**‖² ≥ 0 for all t.
- Projection onto a line: p = (**a**ᵀ**x**/**a**ᵀ**a**)**a**; onto the column space of A: solve AᵀA**x̂** = Aᵀ**b**. The error is orthogonal to the subspace, and that makes p the closest point.
- Linear regression is the projection of **y** onto the column space of X; residuals are orthogonal to every feature.
- Every inner product is x̂ᵀAŷ with A symmetric positive definite (the Gram matrix); a norm comes from an inner product exactly when it obeys the parallelogram law, which ℓ₁ fails. U⊥ has dimension D − dim U and splits every vector uniquely; N(A) = row(A)⊥.
- Functions can be vectors: ⟨u, v⟩ = ∫uv, sines and cosines are orthogonal on [−π, π], and projecting onto them is the Fourier fit. Projection onto x₀ + U is x₀ + π_U(x − x₀), and the distance from x to {wᵀz + b = 0} is |wᵀx + b|/‖w‖.
- Gram–Schmidt gives A = QR; least squares becomes R**x̂** = Qᵀ**b**. Modified Gram–Schmidt is far more stable than classical; library Householder QR is best.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Chapter 3 (norms, inner products, metrics and the parallelogram law in 3.1-3.3, orthogonal complements in 3.6, inner products of functions in 3.7, orthogonal projections including affine subspaces in 3.8, Gram–Schmidt in 3.8.3) and Section 9.4 (least squares as projection).
- Stigler, S. M. (1981). Gauss and the invention of least squares. *The Annals of Statistics*, 9(3), 465–474. https://doi.org/10.1214/aos/1176345451
- Leon, S. J., Björck, Å., Gander, W. (2013). Gram–Schmidt orthogonalization: 100 years and more. *Numerical Linear Algebra with Applications*, 20(3), 492–532. https://doi.org/10.1002/nla.1839
- Björck, Å. (1967). Solving linear least squares problems by Gram–Schmidt orthogonalization. *BIT Numerical Mathematics*, 7, 1–21. https://doi.org/10.1007/BF01934122
- Trefethen, L. N., Bau, D. (1997). *Numerical Linear Algebra*. SIAM. Lectures 7–11 (QR, Gram–Schmidt, least squares).
