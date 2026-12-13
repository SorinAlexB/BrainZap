# 2.7 Eigenvalues and eigenvectors

> Track: **Core** · Time: ~80 min · Prerequisites: [2.3 Matrices and linear maps](../03-matrices-and-linear-maps/README.md), [2.4 Linear systems and inverses](../04-linear-systems-and-inverses/README.md), [2.5 Vector spaces, basis, and rank](../05-vector-spaces-basis-rank/README.md), [2.6 Norms, inner products, and projections](../06-norms-inner-products-projections/README.md)
>
> You will be able to: find eigenvalues and eigenvectors of a 2×2 matrix by hand, explain what they mean geometrically, use diagonalization to compute matrix powers, state the spectral theorem for symmetric matrices, and implement power iteration with a correct prediction of how fast it converges.

**Origin.** Cauchy proved in 1829 that a symmetric matrix has real eigenvalues, while studying the motion of planets. The prefix "eigen" (German for "own" or "characteristic") comes from Hilbert's 1904 work on integral equations. Power iteration, the simplest algorithm for the largest eigenvalue, was described by Richard von Mises and Hilda Pollaczek-Geiringer in 1929 ([von Mises, Pollaczek-Geiringer 1929](#references)).

## Why this matters

Many ML questions turn out to be eigenvalue questions:

- **PCA** finds the directions of greatest variance in data; they are the eigenvectors of the covariance matrix, and the variances are the eigenvalues ([6.15](../../06-classical-ml/15-pca/README.md)).
- **PageRank** ranks web pages by the dominant eigenvector of a link matrix, computed by power iteration ([Brin, Page 1998](#references)).
- **Exploding and vanishing gradients** in recurrent networks come from multiplying by the same matrix many times; whether the result blows up or dies out is governed in the long run by the spectral radius (the largest |eigenvalue|) and bounded by the largest singular value ([2.8](../08-singular-value-decomposition/README.md); see [9.3](../../09-architectures/03-rnns-and-lstms/README.md)).
- The **curvature** of a loss surface at a point is described by the eigenvalues of its Hessian matrix, which set the largest learning rate gradient descent can use ([2.15](../15-gradient-descent/README.md)).

## Intuition

A matrix moves most vectors off their own line: it rotates them as well as stretching them. A few special directions are only stretched (or flipped). Those are the **eigenvectors**, and the stretch factors are the **eigenvalues**.

Take A = [[2, 1], [1, 2]].

| v | Av | Same direction? |
| --- | --- | --- |
| (1, 0) | (2, 1) | no, it turned |
| (1, 1) | (3, 3) = 3·(1, 1) | yes, stretched by 3 |
| (1, −1) | (1, −1) = 1·(1, −1) | yes, unchanged |

So A stretches space by 3 along the diagonal (1, 1) and leaves the anti-diagonal (1, −1) alone. Every other vector is a mix of those two directions, and A treats each part separately. The unit circle becomes an ellipse whose axes point along (1, 1) and (1, −1), with half-lengths 3 and 1.

Apply A over and over and the factor 3 wins: after k steps the (1, 1) part has grown by 3ᵏ while the (1, −1) part is unchanged, so almost any starting vector swings toward the (1, 1) direction. That is power iteration, and it is also why a recurrent network whose weight matrix has an eigenvalue above 1 in absolute value can blow up.

## The idea, precisely

### Definition and the characteristic polynomial

For a square n×n matrix A, a nonzero vector **v** and a number λ with

```text
A v = λ v
```

are an **eigenvector** and its **eigenvalue**. Any nonzero multiple of an eigenvector is also one, so eigenvectors are really eigen*directions*; we usually scale them to length 1.

Rewrite the equation as (A − λI)**v** = **0**. A nonzero solution exists exactly when A − λI is singular ([2.4](../04-linear-systems-and-inverses/README.md)), that is, when

```text
det(A − λI) = 0.
```

The left side is a polynomial of degree n in λ, the **characteristic polynomial**. Its n roots (counted with multiplicity, possibly complex) are the eigenvalues. For each eigenvalue, the eigenvectors are the nonzero solutions of (A − λI)**v** = **0**, the null space of A − λI ([2.5](../05-vector-spaces-basis-rank/README.md)).

### The 2×2 case, worked

For A = [[a, b], [c, d]]:

```text
det [a − λ    b  ] = (a − λ)(d − λ) − bc = λ² − (a + d)λ + (ad − bc)
    [  c    d − λ]
```

so the characteristic polynomial is λ² − tr(A)·λ + det(A), where tr(A) = a + d is the **trace** (the sum of the diagonal). Since a monic quadratic with roots λ₁, λ₂ is (λ − λ₁)(λ − λ₂) = λ² − (λ₁ + λ₂)λ + λ₁λ₂, comparing coefficients gives

```text
λ₁ + λ₂ = tr(A)        λ₁ · λ₂ = det(A)
```

(both hold for n×n matrices too: the trace is the sum and the determinant the product of all n eigenvalues).

For A = [[2, 1], [1, 2]]: λ² − 4λ + 3 = (λ − 3)(λ − 1), so λ₁ = 3, λ₂ = 1. For λ = 3, A − 3I = [[−1, 1], [1, −1]], whose null space is spanned by (1, 1). For λ = 1, A − I = [[1, 1], [1, 1]], null space spanned by (1, −1). Check: 3 + 1 = 4 = tr A and 3·1 = 3 = det A.

Two cautionary examples:

- **Rotation by 90°**, [[0, −1], [1, 0]]: λ² + 1 = 0, so λ = ±i. No real vector keeps its direction under a rotation, so there are no real eigenvectors.
- **Shear**, [[1, 1], [0, 1]]: λ² − 2λ + 1 = (λ − 1)², a double root. But A − I = [[0, 1], [0, 0]] has a one-dimensional null space, spanned by (1, 0). Only one eigen-direction exists. Such a matrix is called **defective**.

### Determinant and trace, collected

Two numbers summarize a square matrix, and the eigenvalues connect them. The properties you will use ([2.3](../03-matrices-and-linear-maps/README.md) and [2.4](../04-linear-systems-and-inverses/README.md) proved or stated several of them) are, for n×n matrices A, B and a scalar c:

```text
det(AB) = det A · det B        det(Aᵀ) = det A        det(A⁻¹) = 1/det A        det(cA) = cⁿ det A
tr(A + B) = tr A + tr B        tr(cA) = c tr A        tr(Iₙ) = n               tr(AB) = tr(BA)
```

The reasons: det(cA) = cⁿ det A because every one of the n rows is scaled by c; det(A⁻¹) = 1/det A from det(A)·det(A⁻¹) = det(I) = 1; det Aᵀ = det A because transposing swaps the roles of rows and columns in the expansion; and trace is a sum of diagonal entries, so linearity is immediate. In n dimensions |det A| is the **volume** of the parallelepiped spanned by the columns of A, the image of the unit cube: each column of A is where a basis vector goes, and the 2×2 area argument in [2.3](../03-matrices-and-linear-maps/README.md) extends to volume scaling in n dimensions.

For the characteristic polynomial, write p(λ) = det(λI − A), which has the same roots as det(A − λI). Expanding,

```text
p(λ) = λⁿ − tr(A) λⁿ⁻¹ + … + (−1)ⁿ det(A),
```

and since p(λ) = (λ − λ₁)⋯(λ − λₙ), comparing the last two coefficients gives det A = λ₁λ₂⋯λₙ and tr A = λ₁ + … + λₙ for any n (the 2×2 case above is n = 2). Both numbers are unchanged by a change of basis, which is why one can speak of the determinant and trace of a linear map ([2.18](../18-linear-maps-and-change-of-basis/README.md)). Step 6 checks the identities on random matrices and estimates a volume by Monte Carlo.

### Diagonalization and matrix powers

Suppose A has n linearly independent eigenvectors **v**₁, …, **v**ₙ. Put them as the columns of V and the eigenvalues on the diagonal of Λ (capital lambda). The n equations A**v**ᵢ = λᵢ**v**ᵢ, written side by side, are AV = VΛ. V is invertible (independent columns), so

```text
A = V Λ V⁻¹.
```

Read right to left, this says: change to eigenvector coordinates (V⁻¹), scale each coordinate by its eigenvalue (Λ), change back (V). Powers become easy, because the inner V⁻¹V pairs cancel:

```text
A² = VΛV⁻¹ VΛV⁻¹ = V Λ² V⁻¹,     Aᵏ = V Λᵏ V⁻¹,     Λᵏ = diag(λ₁ᵏ, …, λₙᵏ).
```

So the long-run behaviour of Aᵏ**x** is controlled by the eigenvalues of largest absolute value. If every |λᵢ| < 1, Aᵏ**x** → **0**; if some |λᵢ| > 1, it typically grows without bound. The largest |λᵢ| is the **spectral radius**.

Eigenvectors for distinct eigenvalues are always linearly independent, so a matrix with n distinct eigenvalues is diagonalizable. Defective matrices like the shear are not.

### Eigenspaces and multiplicities

For an eigenvalue λ, the **eigenspace** is E_λ = N(A − λI): the zero vector together with all eigenvectors of λ. It is a subspace. The set of all eigenvalues is the **spectrum** of A. Two different counts attach to λ:

- the **algebraic multiplicity**: how many times λ is a root of the characteristic polynomial;
- the **geometric multiplicity**: dim E_λ, the number of independent eigenvectors for λ.

Always 1 ≤ geometric ≤ algebraic. (Sketch: take a basis of E_λ with k vectors and extend it to a basis of ℝⁿ. In that basis the matrix has the block form [[λI_k, ∗], [0, D]], so (λ − t)ᵏ divides the characteristic polynomial, which is unchanged by the change of basis, [2.18](../18-linear-maps-and-change-of-basis/README.md).) Two 2×2 matrices show both extremes. The identity has the double eigenvalue 1 and E₁ = ℝ², so multiplicities (2, 2). The shear [[1, 1], [0, 1]] also has the double eigenvalue 1, but A − I = [[0, 1], [0, 0]] has a one-dimensional null space, so multiplicities (2, 1) and only one eigen-direction.

**A matrix is diagonalizable exactly when the two multiplicities agree for every eigenvalue** (then the eigenspace dimensions add up to n, giving a basis of eigenvectors). Distinct eigenvalues are the easy sufficient case, since then every multiplicity is 1. For a **triangular** matrix, det(A − λI) is the product of the diagonal entries (aᵢᵢ − λ), so the eigenvalues are the diagonal entries.

**How eigenvalues are really computed.** The characteristic polynomial is a poor tool in practice: by the Abel–Ruffini theorem there is no formula using roots and arithmetic for the roots of a general polynomial of degree 5 or more, so every eigenvalue method for n ≥ 5 is iterative, and rooting a polynomial is numerically fragile anyway. The standard method is the **QR algorithm**: factor Aₖ = QₖRₖ, then set Aₖ₊₁ = RₖQₖ. Since RₖQₖ = QₖᵀAₖQₖ, every iterate is similar to A and has the same eigenvalues, and (with shifts and an initial reduction, in library implementations) the iterates converge to a triangular matrix whose diagonal holds the eigenvalues. Power iteration below is the one-vector special case.

### Symmetric matrices: the spectral theorem

Symmetric matrices (Aᵀ = A), which include covariance matrices, Hessians and every XᵀX, are the best-behaved case. The **spectral theorem** says a real symmetric matrix has

1. only real eigenvalues, and
2. an orthonormal basis of eigenvectors, so A = QΛQᵀ with Q orthogonal (Q⁻¹ = Qᵀ).

Part 2 is easy to see for distinct eigenvalues. If A**v**₁ = λ₁**v**₁ and A**v**₂ = λ₂**v**₂, then using Aᵀ = A,

```text
λ₁ (v₁ · v₂) = (Av₁) · v₂ = v₁ᵀAᵀv₂ = v₁ᵀAv₂ = v₁ · (Av₂) = λ₂ (v₁ · v₂),
```

so (λ₁ − λ₂)(**v**₁ · **v**₂) = 0, and with λ₁ ≠ λ₂ the eigenvectors are orthogonal. The full proof, including repeated eigenvalues and realness, is in [Deisenroth et al., Theorem 4.15](#references).

Multiplying out QΛQᵀ column by column gives a sum of rank-one pieces:

```text
A = λ₁ q₁q₁ᵀ + λ₂ q₂q₂ᵀ + … + λₙ qₙqₙᵀ.
```

Each **q**ᵢ**q**ᵢᵀ is the projection onto the line through **q**ᵢ ([2.6](../06-norms-inner-products-projections/README.md)). A symmetric matrix is a weighted sum of projections onto perpendicular directions.

A symmetric A is **positive semidefinite** (PSD) if **x**ᵀA**x** ≥ 0 for all **x**, and **positive definite** if **x**ᵀA**x** > 0 for all **x** ≠ **0**. Writing **x** = Σ cᵢ**q**ᵢ in the eigenbasis gives **x**ᵀA**x** = Σ λᵢcᵢ², so PSD is the same as "all eigenvalues ≥ 0". A covariance matrix is always PSD, because **x**ᵀΣ**x** is the variance of the projection of the data onto **x**, and variances are not negative.

### The Rayleigh quotient and the direction of greatest variance

For a symmetric A with eigenvalues λ₁ ≥ λ₂ ≥ … ≥ λₙ, the **Rayleigh quotient** R(**x**) = **x**ᵀA**x** / **x**ᵀ**x** satisfies

```text
λₙ ≤ R(x) ≤ λ₁,      with R(q₁) = λ₁.
```

Proof: in the eigenbasis R(**x**) = Σ λᵢcᵢ² / Σ cᵢ², a weighted average of the eigenvalues with weights cᵢ² ≥ 0, so it lies between the smallest and the largest. Applied to a covariance matrix, this is PCA's founding fact: the unit direction **x** with the largest variance **x**ᵀΣ**x** is the top eigenvector, and that variance is λ₁.

### Power iteration, and how fast it converges

Assume |λ₁| > |λ₂| ≥ … ≥ |λₙ| (a strictly largest eigenvalue in absolute value) and diagonalizability. Expand a starting vector in the eigenbasis, **x**₀ = c₁**v**₁ + … + cₙ**v**ₙ with c₁ ≠ 0. Then

```text
Aᵏ x₀ = c₁λ₁ᵏ v₁ + c₂λ₂ᵏ v₂ + … = λ₁ᵏ ( c₁v₁ + c₂(λ₂/λ₁)ᵏ v₂ + … + cₙ(λₙ/λ₁)ᵏ vₙ ).
```

Every ratio |λᵢ/λ₁| < 1, so the bracket tends to c₁**v**₁: the direction of Aᵏ**x**₀ converges to **v**₁. Normalizing at every step (**x** ← A**x** / ‖A**x**‖) keeps the numbers from overflowing without changing the direction. The error shrinks by a factor of about **|λ₂/λ₁| per step**: fast when the top eigenvalue is well separated, slow when |λ₂| is close to |λ₁|. The eigenvalue is read off with the Rayleigh quotient of the current vector; for symmetric A its error shrinks like |λ₂/λ₁|²ᵏ, twice as fast.

Each step costs one matrix-vector product. That is why power iteration and its relatives (Lanczos, Arnoldi) are used for huge sparse matrices like the web graph, where a full eigendecomposition is impossible but A**x** is cheap.

To get the second eigenpair of a symmetric matrix, **deflate**: B = A − λ₁**q**₁**q**₁ᵀ has the same eigenvectors, with λ₁ replaced by 0, so power iteration on B finds λ₂.

## Build it

The full code is in [`src/eigen_scratch.py`](src/eigen_scratch.py).

### Step 1: eigenvalues of a 2×2 matrix from the characteristic polynomial

```python
import cmath

import numpy as np


def eigenvalues_2x2(A):
    (a, b), (c, d) = A
    tr, det = a + d, a * d - b * c
    root = cmath.sqrt(tr * tr - 4 * det)          # complex sqrt: works for negative discriminants
    return (tr + root) / 2, (tr - root) / 2


for name, M in [("symmetric", [[2, 1], [1, 2]]), ("rotation 90", [[0, -1], [1, 0]]), ("shear", [[1, 1], [0, 1]])]:
    l1, l2 = eigenvalues_2x2(M)
    print(f"{name:12s} eigenvalues {l1:.3g}, {l2:.3g}")

A = np.array([[2.0, 1.0], [1.0, 2.0]])
for lam, v in [(3, np.array([1.0, 1.0])), (1, np.array([1.0, -1.0]))]:
    print(f"A @ {v} = {A @ v} = {lam} * {v}")
```

Expected output:

```text
symmetric    eigenvalues 3+0j, 1+0j
rotation 90  eigenvalues 0+1j, 0-1j
shear        eigenvalues 1+0j, 1+0j
A @ [1. 1.] = [3. 3.] = 3 * [1. 1.]
A @ [ 1. -1.] = [ 1. -1.] = 1 * [ 1. -1.]
```

### Step 2: diagonalize and take powers

```python
V = np.array([[1.0, 1.0], [1.0, -1.0]])         # eigenvectors as columns
Lam = np.diag([3.0, 1.0])
print("V Lam V^-1 == A:", np.allclose(V @ Lam @ np.linalg.inv(V), A))

k = 10
A_k = V @ np.diag([3.0 ** k, 1.0 ** k]) @ np.linalg.inv(V)
print("A^10 via eigenvalues:", A_k.tolist())
print("A^10 by multiplying: ", np.linalg.matrix_power(A, k).tolist())

# Fibonacci: [[1, 1], [1, 0]]^n holds Fib numbers, so their growth rate is the top eigenvalue.
l1, l2 = eigenvalues_2x2([[1, 1], [1, 0]])
fib = [0, 1]
for _ in range(40):
    fib.append(fib[-1] + fib[-2])
print(f"top eigenvalue {l1.real:.10f}   Fib(41)/Fib(40) = {fib[41] / fib[40]:.10f}")
```

Expected output:

```text
V Lam V^-1 == A: True
A^10 via eigenvalues: [[29525.0, 29524.0], [29524.0, 29525.0]]
A^10 by multiplying:  [[29525.0, 29524.0], [29524.0, 29525.0]]
top eigenvalue 1.6180339887   Fib(41)/Fib(40) = 1.6180339887
```

The entries are (3¹⁰ ± 1)/2 = 29,525 and 29,524, exactly what Aᵏ = VΛᵏV⁻¹ predicts. The Fibonacci growth rate is the golden ratio (1 + √5)/2, the larger root of λ² − λ − 1.

### Step 3: power iteration

```python
def power_iteration(A, x0, num_iter):
    x = x0 / np.linalg.norm(x0)
    for _ in range(num_iter):
        y = A @ x
        x = y / np.linalg.norm(y)
    return x @ A @ x, x                         # Rayleigh quotient (x has length 1), vector


lam, v = power_iteration(A, np.array([1.0, 0.0]), 30)
print(f"eigenvalue {lam:.12f}, eigenvector {np.round(v, 6)}")
```

Expected output:

```text
eigenvalue 3.000000000000, eigenvector [0.707107 0.707107]
```

The vector is (1, 1)/√2. Now check the convergence rate. Build a symmetric matrix with eigenvalues 10, 9 and 1, so |λ₂/λ₁| = 0.9, and watch the angle between the iterate and the true eigenvector.

```python
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))      # a random orthonormal basis
B = Q @ np.diag([10.0, 9.0, 1.0]) @ Q.T
q1 = Q[:, 0]

x = rng.normal(size=3)
x /= np.linalg.norm(x)
errors = []
for k in range(80):
    x = B @ x
    x /= np.linalg.norm(x)
    errors.append(np.linalg.norm(x - np.sign(x @ q1) * q1))

for k in (10, 20, 40, 79):
    print(f"step {k + 1:2d}: error {errors[k]:.2e},  error ratio per step {errors[k] / errors[k - 1]:.4f}")
```

Expected output:

```text
step 11: error 1.11e+00,  error ratio per step 0.9744
step 21: error 6.91e-01,  error ratio per step 0.9340
step 41: error 1.03e-01,  error ratio per step 0.9008
step 80: error 1.70e-03,  error ratio per step 0.9000
```

What shrinks by 0.9 per step is the ratio of the unwanted components to the wanted one. While the iterate is still far from **q**₁, the distance between two unit vectors is not proportional to that ratio, so the measured factor starts above 0.9; once the iterate is close, the error shrinks by exactly |λ₂/λ₁| = 0.9 per step, as the derivation predicted. Gaining one decimal digit takes about log(0.1)/log(0.9) ≈ 22 steps here, but only about 2 steps for A above, whose ratio is 1/3.

### Step 4: deflation for the top two eigenpairs

```python
from eigen_scratch import top_k_symmetric

vals, vecs = top_k_symmetric(B, 2, max_iter=5000)
print("top-2 eigenvalues by power iteration + deflation:", np.round(vals, 8))
print("eigenvectors match up to sign:", np.allclose(np.abs(vecs.T @ Q[:, :2]), np.eye(2), atol=1e-6))
```

Expected output:

```text
top-2 eigenvalues by power iteration + deflation: [10.  9.]
eigenvectors match up to sign: True
```

### Step 5: a Markov chain's long-run distribution

A two-state weather model: a sunny day is followed by sun with probability 0.9, a rainy day by sun with probability 0.5. Row i of P holds the probabilities of tomorrow's state given today's state i. The long-run share of days, π, satisfies πP = π: it is a left eigenvector of P (an eigenvector of Pᵀ) with eigenvalue 1.

```python
from eigen_scratch import stationary_distribution

P = np.array([[0.9, 0.1],
              [0.5, 0.5]])
pi = stationary_distribution(P)
print("stationary distribution:", np.round(pi, 6), " check pi P == pi:", np.allclose(pi @ P, pi))
print("eigenvalues of P^T:", np.round(np.real_if_close(np.linalg.eigvals(P.T)), 6))
```

Expected output:

```text
stationary distribution: [0.833333 0.166667]  check pi P == pi: True
eigenvalues of P^T: [1.  0.4]
```

By hand: π₁ = 0.9π₁ + 0.5π₂ gives 0.1π₁ = 0.5π₂, so π₁ = 5π₂, and with π₁ + π₂ = 1 that is (5/6, 1/6). The other eigenvalue, 0.4, sets how fast the chain forgets its starting day: deviations shrink by 0.4 per day. PageRank is this computation on the web's link graph.

### Step 6: determinant, trace and volume

```python
from eigen_scratch import multiplicities, parallelepiped_volume_mc, qr_algorithm

rs = np.random.default_rng(1)
A6, B6 = rs.normal(size=(4, 4)), rs.normal(size=(4, 4))
w6 = np.linalg.eigvals(A6)
print("det(A^T) = det(A):", np.isclose(np.linalg.det(A6.T), np.linalg.det(A6)))
print("det(A^-1) = 1/det(A):", np.isclose(np.linalg.det(np.linalg.inv(A6)), 1 / np.linalg.det(A6)))
print("det(3A) = 3^4 det(A):", np.isclose(np.linalg.det(3 * A6), 3**4 * np.linalg.det(A6)))
print("tr(AB) = tr(BA):", np.isclose(np.trace(A6 @ B6), np.trace(B6 @ A6)), "  tr(I_4) =", np.trace(np.eye(4)))
print("det = product of eigenvalues:", np.isclose(np.linalg.det(A6), np.prod(w6).real), "  tr = sum:", np.isclose(np.trace(A6), np.sum(w6).real))
coeffs = np.poly(A6)                               # coefficients of det(lambda I - A)
print("poly coefficients [1, -tr, ..., det]:", np.isclose(coeffs[1], -np.trace(A6)), np.isclose(coeffs[-1], np.linalg.det(A6)))

M3 = np.array([[2.0, 0.5, 0.0], [0.0, 1.5, 1.0], [0.5, 0.0, 3.0]])
vol = parallelepiped_volume_mc(M3, 400_000, np.random.default_rng(0))
print(f"|det| = {abs(np.linalg.det(M3)):.4f},  Monte Carlo volume (400,000 points) within 2%:", abs(vol / abs(np.linalg.det(M3)) - 1) < 0.02)
```

Expected output:

```text
det(A^T) = det(A): True
det(A^-1) = 1/det(A): True
det(3A) = 3^4 det(A): True
tr(AB) = tr(BA): True   tr(I_4) = 4.0
det = product of eigenvalues: True   tr = sum: True
poly coefficients [1, -tr, ..., det]: True True
|det| = 9.2500,  Monte Carlo volume (400,000 points) within 2%: True
```

### Step 7: multiplicities and the QR algorithm

```python
print("identity     :", multiplicities([[1, 0], [0, 1]]))
print("shear        :", multiplicities([[1, 1], [0, 1]]))
print("3x3 partial  :", multiplicities([[2, 1, 0], [0, 2, 0], [0, 0, 3]]))
print("symmetric    :", multiplicities([[2, 1], [1, 2]]))

S6 = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
Ak = qr_algorithm(S6, 200)
print("QR iterates become diagonal:", np.allclose(Ak - np.diag(np.diag(Ak)), 0, atol=1e-8))
print("diagonal vs eigvalsh:", np.round(np.sort(np.diag(Ak)), 6), np.round(np.linalg.eigvalsh(S6), 6))
```

Expected output:

```text
identity     : {1: (2, 2)}
shear        : {1: (2, 1)}
3x3 partial  : {2: (2, 1), 3: (1, 1)}
symmetric    : {3: (1, 1), 1: (1, 1)}
QR iterates become diagonal: True
diagonal vs eigvalsh: [1.267949 3.       4.732051] [1.267949 3.       4.732051]
```

Each entry reads {eigenvalue: (algebraic, geometric)}. The shear and the partial 3×3 example have an eigenvalue whose two counts differ, so neither is diagonalizable.

## Use it

`np.linalg.eig` handles any square matrix (complex results allowed). For symmetric matrices use `np.linalg.eigh`: it is faster, guarantees real eigenvalues and orthonormal eigenvectors, and returns eigenvalues in **ascending** order.

```python
w, V_np = np.linalg.eig(A)
print("eig:", np.real_if_close(w), " columns are eigenvectors:", np.allclose(A @ V_np, V_np * w))

w_h, Q_h = np.linalg.eigh(B)
print("eigh (ascending):", np.round(w_h, 8), " Q^T Q = I:", np.allclose(Q_h.T @ Q_h, np.eye(3)))
print("trace = sum, det = product:", np.isclose(np.trace(B), w_h.sum()), np.isclose(np.linalg.det(B), w_h.prod()))
print("matches power iteration:", np.isclose(w_h[-1], power_iteration(B, np.ones(3), 500)[0]))
```

Expected output:

```text
eig: [3. 1.]  columns are eigenvectors: True
eigh (ascending): [ 1.  9. 10.]  Q^T Q = I: True
trace = sum, det = product: True True
matches power iteration: True
```

PCA on a small 2-D dataset, by hand with `eigh` and with scikit-learn:

```python
from sklearn.decomposition import PCA

rng = np.random.default_rng(1)
t = rng.normal(size=500)
data = np.column_stack([t + 0.3 * rng.normal(size=500), 0.5 * t + 0.3 * rng.normal(size=500)])
centered = data - data.mean(axis=0)
cov = centered.T @ centered / (len(data) - 1)

evals, evecs = np.linalg.eigh(cov)
order = np.argsort(evals)[::-1]                 # largest variance first
evals, evecs = evals[order], evecs[:, order]

pca = PCA(n_components=2).fit(data)
print("variances (eigh):   ", np.round(evals, 4))
print("variances (sklearn):", np.round(pca.explained_variance_, 4))
print("same directions up to sign:", np.allclose(np.abs(evecs.T @ pca.components_.T), np.eye(2), atol=1e-8))
print("variance along top eigenvector = Rayleigh quotient:", np.isclose(np.var(centered @ evecs[:, 0], ddof=1), evals[0]))
```

Expected output:

```text
variances (eigh):    [1.1604 0.0923]
variances (sklearn): [1.1604 0.0923]
same directions up to sign: True
variance along top eigenvector = Rayleigh quotient: True
```

scikit-learn computes PCA through the SVD of the centered data rather than the covariance matrix; [2.8](../08-singular-value-decomposition/README.md) explains why that is the better route.

## Common mistakes

- **Assuming `eig` returns sorted eigenvalues.** `np.linalg.eig` gives no particular order; `eigh` gives ascending order. Sort explicitly when you want the "top" ones.
- **Comparing eigenvectors without allowing for sign (or scale).** If **v** is an eigenvector, so is −**v**. Two correct libraries can disagree in sign; compare |**u** · **v**| or projectors.
- **Using `eig` on a symmetric matrix.** Rounding can give tiny imaginary parts and non-orthogonal vectors. Use `eigh`.
- **Expecting power iteration to converge when |λ₁| = |λ₂|.** With eigenvalues 3 and −3, or a complex pair, the iterate oscillates forever. Its speed always depends on the gap |λ₂/λ₁|.
- **Confusing eigenvalues with singular values.** For non-symmetric matrices eigenvalues can be complex and say little about how much A stretches vectors. The largest stretch is the top *singular* value ([2.8](../08-singular-value-decomposition/README.md)).

## Summary

- A**v** = λ**v**: eigenvectors are the directions a matrix only stretches; eigenvalues are the roots of det(A − λI) = 0. For 2×2: λ² − tr(A)λ + det(A) = 0, sum = trace, product = det.
- In any dimension det A is the product and tr A the sum of the eigenvalues, |det A| is the volume scale factor, and the characteristic polynomial is λⁿ − tr(A)λⁿ⁻¹ + … + (−1)ⁿ det A.
- The eigenspace E_λ = N(A − λI) has dimension (geometric multiplicity) at most the root multiplicity of λ (algebraic multiplicity); A is diagonalizable exactly when the two agree for every λ. For n ≥ 5 eigenvalues come from iterations such as the QR algorithm, not from formulas.
- With n independent eigenvectors, A = VΛV⁻¹ and Aᵏ = VΛᵏV⁻¹; the largest |λ| controls long-run growth or decay.
- Symmetric matrices have real eigenvalues and orthonormal eigenvectors: A = QΛQᵀ = Σ λᵢ**q**ᵢ**q**ᵢᵀ; PSD means all λᵢ ≥ 0.
- The Rayleigh quotient **x**ᵀA**x**/**x**ᵀ**x** lies between λₙ and λ₁; the top eigenvector of a covariance matrix is the direction of greatest variance (PCA).
- Power iteration (**x** ← A**x**/‖A**x**‖) converges to the dominant eigenvector with error shrinking by |λ₂/λ₁| per step.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 4.1–4.4 (determinant and trace, eigenvalues and eigenspaces with multiplicities, eigendecomposition, spectral theorem; the Abel–Ruffini remark is in 4.2) and Chapter 10 (PCA).
- von Mises, R., Pollaczek-Geiringer, H. (1929). Praktische Verfahren der Gleichungsauflösung. *ZAMM – Zeitschrift für Angewandte Mathematik und Mechanik*, 9(1), 58–77. https://doi.org/10.1002/zamm.19290090105
- Brin, S., Page, L. (1998). The anatomy of a large-scale hypertextual Web search engine. *Computer Networks and ISDN Systems*, 30(1–7), 107–117. https://doi.org/10.1016/S0169-7552(98)00110-X
- Trefethen, L. N., Bau, D. (1997). *Numerical Linear Algebra*. SIAM. Lectures 24–27 (eigenvalue problems, power iteration, Rayleigh quotient).
- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge Press. Chapter 6.
