# 2.4 Linear systems and inverses

> Track: **Core** · Time: ~75 min · Prerequisites: [2.3 Matrices and linear maps](../03-matrices-and-linear-maps/README.md), [1.7 Floating point](../../01-cs-foundations/07-floating-point/README.md) (helpful, not required)
>
> You will be able to: solve A**x** = **b** by Gaussian elimination with partial pivoting, explain why pivoting is needed in floating point, factor A into LU and reuse it, compute an inverse and a determinant, and explain why `np.linalg.solve` beats multiplying by `inv(A)`.

**Origin.** Elimination for systems of linear equations appears in the Chinese classic *The Nine Chapters on the Mathematical Art* (compiled by about the 1st century CE). Gauss used it for least-squares problems in astronomy in 1809, and the method later took his name; [Grcar (2011)](#references) traces that history. Why partial pivoting makes it reliable in floating-point arithmetic was explained by James Wilkinson's error analysis ([Wilkinson 1961](#references)).

## Why this matters

Fitting a linear regression by least squares means solving the **normal equations** XᵀX**w** = Xᵀ**y** for the weights **w** (derived in [2.6](../06-norms-inner-products-projections/README.md)). Newton's method, Gaussian processes, Kalman filters and many other algorithms solve a linear system at every step. Two practical traps wait there. Plain elimination, done exactly as taught in school, can return a completely wrong answer on a perfectly well-behaved 2×2 system once numbers are stored in floating point. And the formula **x** = A⁻¹**b**, which is fine on paper, is slower and less accurate in code than solving the system directly. This chapter builds the solver so you know what the library is doing and which call to make.

## Intuition

Two equations, two unknowns:

```text
x + y = 3
x − y = 1
```

Add them: 2x = 4, so x = 2, then y = 1. That move, combining equations to eliminate an unknown, is all of Gaussian elimination. There are two ways to picture the answer:

- **Row picture.** Each equation is a line in the plane. The solution is where the lines cross, (2, 1).
- **Column picture.** Write the system as x·(1, 1) + y·(1, −1) = (3, 1). Find the combination of the column vectors that reaches the right-hand side: 2·(1, 1) + 1·(1, −1) = (3, 1).

Two lines in a plane either cross once (one solution), are parallel (no solution), or are the same line (infinitely many). The same three cases hold for n equations in n unknowns, and the determinant from [2.3](../03-matrices-and-linear-maps/README.md) tells them apart: det A ≠ 0 means exactly one solution, while det A = 0 means none or infinitely many, depending on **b**.

## The idea, precisely

### The system and the operations that keep its solutions

A system of n linear equations in n unknowns is A**x** = **b**, with A an n×n matrix of coefficients, **x** the unknowns and **b** the right-hand side. Three **row operations** change the equations but not the set of solutions, because each can be undone:

1. swap two equations,
2. multiply an equation by a nonzero number,
3. add a multiple of one equation to another.

### Elimination, worked by hand

Solve

```text
2x +  y +  z =  7
4x + 3y + 3z = 19
8x + 7y + 9z = 49
```

**Forward elimination** makes zeros below the diagonal, one column at a time. The entry used to clear a column is the **pivot**; the number each row is multiplied by is the **multiplier** (entry to clear ÷ pivot).

```text
Column 1, pivot 2:   R2 ← R2 − 2·R1      0x + 1y + 1z =  5
                     R3 ← R3 − 4·R1      0x + 3y + 5z = 21
Column 2, pivot 1:   R3 ← R3 − 3·R2      0x + 0y + 2z =  6
```

The system is now **upper triangular** (all zeros below the diagonal):

```text
2x + y + z = 7
     y + z = 5
        2z = 6
```

**Back substitution** solves from the bottom up: z = 6/2 = 3, then y = 5 − z = 2, then x = (7 − y − z)/2 = 1. Check in the first original equation: 2 + 2 + 3 = 7.

In general, step k uses pivot u_kk and, for each row i below it, subtracts (a_ik/u_kk) times row k. For an n×n matrix that is about n³/3 multiply-subtract pairs (about (2/3)n³ floating-point operations), and back substitution is about n²/2 pairs.

### What can go wrong: zero and tiny pivots

If a pivot is 0, the multiplier divides by zero. Swapping in a lower row with a nonzero entry in that column fixes it. If every candidate is 0, the column has no pivot and the matrix is **singular**: det A = 0 and there is no unique solution.

A tiny pivot is worse, because nothing crashes. Take

```text
1e-20·x + y = 1
      x + y = 2          exact solution: x = 1/(1 − 1e-20) ≈ 1,  y ≈ 1
```

Without swapping, the multiplier is 1/1e-20 = 10²⁰, and row 2 becomes (1 − 10²⁰)·y = 2 − 10²⁰. In double precision 1 − 10²⁰ rounds to −10²⁰ and 2 − 10²⁰ rounds to −10²⁰, so y = 1 exactly. Back substitution then gives x = (1 − y)/1e-20 = 0. The answer x = 0 is completely wrong, and the cause is that the huge multiplier wiped out the information in row 2.

**Partial pivoting** prevents this: at each step, swap up the row whose entry in the pivot column has the largest absolute value. Then every multiplier has |multiplier| ≤ 1, so no single step amplifies a row by more than a factor of 2. (Growth over many steps can in contrived matrices still be exponential, Wilkinson's example, which is why the stability claim below says "in practice".) Here it swaps the two equations, and elimination gives x ≈ 1, y ≈ 1. Partial pivoting is what every standard library routine does by default.

### LU: elimination, recorded

Store the multipliers in a lower-triangular matrix L with ones on the diagonal, and the eliminated system in U. Then the original matrix is their product, with a permutation P recording the row swaps:

```text
PA = LU
```

For the worked example (no swaps needed with these pivots), the multipliers were 2, 4 and 3:

```text
[2 1 1]   [1 0 0] [2 1 1]
[4 3 3] = [2 1 0] [0 1 1]
[8 7 9]   [4 3 1] [0 0 2]
```

Multiply the right side out to check. Why bother? The expensive n³ part depends only on A. Once you have L and U, each new right-hand side **b** costs only two triangular solves, about n² operations each: solve L**y** = P**b** top-down (forward substitution), then U**x** = **y** bottom-up.

### The inverse

The **inverse** of a square matrix A is the matrix A⁻¹ with A⁻¹A = AA⁻¹ = I. If it exists, A**x** = **b** has the unique solution **x** = A⁻¹**b**. Geometrically, A⁻¹ is the map that undoes A. The following are equivalent for a square matrix A (proofs in [2.5](../05-vector-spaces-basis-rank/README.md) and [Deisenroth et al., Section 2.3](#references)):

- A is invertible;
- det A ≠ 0;
- elimination finds a nonzero pivot in every column;
- A**x** = **0** only for **x** = **0**;
- the columns of A are linearly independent.

For a 2×2 matrix, solving A·X = I by hand gives the formula

```text
[a b]⁻¹       1     [ d  −b]
[c d]     = ─────── [−c   a]        valid exactly when ad − bc ≠ 0
            ad − bc
```

Check: multiplying [a b; c d] by [d −b; −c a] gives [ad − bc, 0; 0, ad − bc].

For larger matrices, **Gauss–Jordan elimination** finds A⁻¹: row-reduce the augmented matrix [A | I] until the left half is I; the right half is then A⁻¹. (Each row operation is a multiplication by some matrix on the left; if they turn A into I, their product is A⁻¹, and the same product applied to I is A⁻¹.)

Two rules: (AB)⁻¹ = B⁻¹A⁻¹ (undo the last thing first) and (Aᵀ)⁻¹ = (A⁻¹)ᵀ.

### Why you should not compute A⁻¹ to solve a system

Forming A⁻¹ costs about three times as much as one LU factorization, and **x** = A⁻¹**b** is usually less accurate than solving with LU. LU with partial pivoting is *backward stable* in practice: the *residual* ‖A**x** − **b**‖ it leaves is at the level of rounding error relative to ‖A‖‖**x**‖ (matrices where this fails exist but are contrived and essentially never met). The inverse-based answer has no such property and on hard matrices its residual can be millions of times larger, as the Use it section shows. The inverse is useful when you need its entries themselves, which is rare.

### The determinant for any n

For a 2×2 matrix, det = ad − bc ([2.3](../03-matrices-and-linear-maps/README.md)). For an n×n matrix A the determinant is defined by **cofactor (Laplace) expansion** along the first row:

```text
det A = Σⱼ₌₁ⁿ (−1)^(1+j) · a₁ⱼ · det(M₁ⱼ)
```

where M₁ⱼ is the (n−1)×(n−1) matrix left after deleting row 1 and column j. This reduces an n×n determinant to n determinants of size n−1, down to the 1×1 case det[a] = a. For 3×3 it is a(ei − fh) − b(di − fg) + c(dh − eg) for rows (a b c), (d e f), (g h i). The alternating signs +, −, +, … are what make the formula consistent with the three rules below. The same number comes out if you expand along any row or column ([Strang 2016, Section 5.2](#references); [Deisenroth et al., Section 4.1](#references)).

Equivalently, det is the *only* function of the rows of A that (1) is linear in each row separately when the others are held fixed, (2) changes sign when two rows are swapped, and (3) equals 1 for I. Everything we use follows from these three rules:

- Adding a multiple of one row to another leaves det unchanged. By rule 1 the result is det A plus a multiple of the determinant of a matrix with two equal rows, and that determinant is 0: swapping the two equal rows must flip its sign by rule 2, yet leaves the matrix unchanged, so d = −d.
- A row swap flips the sign (rule 2).
- The determinant of a triangular matrix is the product of its diagonal (expand along the first column, which has a single nonzero entry, and repeat).

So elimination gives det A = (−1)^(number of swaps) × (product of the pivots). For the worked example, det A = 2·1·2 = 4. This costs n³/3 operations, while the cofactor expansion costs about n! and is only for checking small cases:

```python
import numpy as np


def det_cofactor(A):
    """Laplace expansion along the first row (about n! operations: for checking only)."""
    n = len(A)
    if n == 1:
        return A[0][0]
    total = 0.0
    for j in range(n):
        minor = [row[:j] + row[j + 1:] for row in A[1:]]       # delete row 0 and column j
        total += (-1) ** j * A[0][j] * det_cofactor(minor)     # (-1)**j is (-1)^(1+j) for 1-based j
    return total


A = [[2, 1, 1], [4, 3, 3], [8, 7, 9]]
print(det_cofactor(A), round(np.linalg.det(np.array(A, dtype=float)), 6))
B = np.random.default_rng(0).integers(-5, 6, size=(6, 6))
print(det_cofactor(B.tolist()), round(np.linalg.det(B), 6))
```

Expected output:

```text
4.0 4.0
-11270.0 -11270.0
```

The cofactor formula and `np.linalg.det` (which uses LU) agree on both matrices.

### Conditioning, in one paragraph

Some systems are sensitive no matter how carefully you solve them: a tiny change in **b** moves **x** a lot. The **condition number** κ(A) measures this; roughly, you can lose up to log₁₀ κ(A) of the about 16 significant digits that double precision carries. Nearly parallel lines (nearly dependent columns, such as two almost identical features in a regression) give a huge κ. Pivoting cannot fix a badly conditioned problem; it only avoids adding error of its own. [2.17 Numerical stability](../17-numerical-stability/README.md) covers this properly.

### Iterative solvers: when elimination is too expensive

Elimination costs about (2/3)n³ operations and destroys sparsity (zeros fill in). A system with a million unknowns whose matrix has only a handful of nonzeros per row, as happens with grids and graphs, cannot be factored that way, but one multiplication A**x** is cheap. **Iterative methods** use only such products and improve a guess step by step.

Split the matrix as A = M − N, where M is easy to invert. Then A**x** = **b** reads M**x** = N**x** + **b**, which suggests the iteration

```text
x_{k+1} = M⁻¹(N x_k + b) = C x_k + d,     C = M⁻¹N,  d = M⁻¹b.
```

The true solution **x**\* satisfies **x**\* = C**x**\* + d, so the error **e**ₖ = **x**ₖ − **x**\* obeys **e**_{k+1} = C**e**ₖ, hence **e**ₖ = Cᵏ**e**₀ and ‖**e**_{k+1}‖ ≤ ‖C‖ ‖**e**ₖ‖ for any induced norm. The error shrinks to zero from every starting guess exactly when the **spectral radius** ρ(C), the largest |eigenvalue| of C, is below 1; a norm ‖C‖ < 1 is a sufficient, easy-to-check condition because ρ(C) ≤ ‖C‖.

Write A = D + L + U with D the diagonal, L the strictly lower and U the strictly upper triangle.

- **Jacobi:** M = D, so every entry is updated from the *old* vector: xᵢ ← (bᵢ − Σ_{j≠i} aᵢⱼxⱼ)/aᵢᵢ.
- **Gauss–Seidel:** M = D + L, so each entry uses the entries *already updated in this sweep*. It usually converges faster, and it needs only one copy of **x**.

Both converge for every starting guess if A is **strictly diagonally dominant** (each |aᵢᵢ| exceeds the sum of the other |aᵢⱼ| in its row); for Jacobi this is the statement ‖C‖∞ < 1. Without such a condition they can diverge, as Step 6 shows. **Successive over-relaxation** (SOR) blends the Gauss–Seidel update with the old value using a relaxation factor ω to speed convergence. The modern workhorses are **Krylov subspace methods**, which build the best answer within span{**r**, A**r**, A²**r**, …}: **conjugate gradients** (CG) for symmetric positive definite A and GMRES for general A. Iterative methods win for large sparse systems, where a few hundred cheap products beat an O(n³) factorization; LU wins for small or dense systems and when many right-hand sides share one factorization.

## Build it

The full versions, with input checks, are in [`src/linsolve_scratch.py`](src/linsolve_scratch.py).

### Step 1: back substitution

```python
def back_substitution(U, c):
    """Solve U x = c for upper-triangular U."""
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):                 # last row first
        s = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (c[i] - s) / U[i][i]
    return x


print(back_substitution([[2, 1, 1], [0, 1, 1], [0, 0, 2]], [7, 5, 6]))
```

Expected output:

```text
[1.0, 2.0, 3.0]
```

These are the triangular system and answer from the worked example.

### Step 2: Gaussian elimination, with and without pivoting

```python
def gaussian_elimination(A, b, pivoting=True):
    M = [[float(v) for v in row] for row in A]     # work on copies
    rhs = [float(v) for v in b]
    n = len(M)
    for k in range(n):
        if pivoting:                               # bring up the largest |entry| in column k
            p = max(range(k, n), key=lambda i: abs(M[i][k]))
            M[k], M[p] = M[p], M[k]
            rhs[k], rhs[p] = rhs[p], rhs[k]
        if M[k][k] == 0:
            raise ValueError(f"zero pivot in column {k}: matrix is singular")
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            for j in range(k, n):
                M[i][j] -= factor * M[k][j]
            rhs[i] -= factor * rhs[k]
    return back_substitution(M, rhs)


A = [[2, 1, 1], [4, 3, 3], [8, 7, 9]]
b = [7, 19, 49]
print("worked example:", gaussian_elimination(A, b))

tiny = [[1e-20, 1], [1, 1]]
print("no pivoting:   ", gaussian_elimination(tiny, [1, 2], pivoting=False))
print("with pivoting: ", gaussian_elimination(tiny, [1, 2], pivoting=True))
```

Expected output:

```text
worked example: [1.0, 2.0000000000000004, 2.9999999999999996]
no pivoting:    [0.0, 1.0]
with pivoting:  [1.0, 1.0]
```

The worked example comes back as 1, 2, 3 up to rounding in the last digit (with pivoting the code eliminated in a different order than we did by hand, starting from the row with the 8). The tiny-pivot system shows the failure predicted above: without pivoting x = 0, with pivoting x = 1.

### Step 3: LU once, many right-hand sides

```python
from linsolve_scratch import lu_decompose, lu_solve

perm, L, U = lu_decompose(A)
print("row order:", perm)
print("L =", [[round(v, 4) for v in row] for row in L])
print("U =", [[round(v, 4) for v in row] for row in U])

for rhs in ([7, 19, 49], [1, 0, 0], [4, 10, 24]):
    print(rhs, "->", [round(v, 10) for v in lu_solve(perm, L, U, rhs)])
```

Expected output:

```text
row order: [2, 0, 1]
L = [[1.0, 0.0, 0.0], [0.25, 1.0, 0.0], [0.5, 0.6667, 1.0]]
U = [[8.0, 7.0, 9.0], [0.0, -0.75, -1.25], [0.0, 0.0, -0.6667]]
[7, 19, 49] -> [1.0, 2.0, 3.0]
[1, 0, 0] -> [1.5, -3.0, 1.0]
[4, 10, 24] -> [1.0, 1.0, 1.0]
```

With pivoting, the row order is (row 2, row 0, row 1) of the original, and every multiplier in L has absolute value at most 1. The second right-hand side, **e**₁, gives the first column of A⁻¹.

### Step 4: inverse and determinant

```python
from linsolve_scratch import determinant, inverse


def matmul_lists(P, Q):
    return [[sum(P[i][t] * Q[t][j] for t in range(len(Q))) for j in range(len(Q[0]))] for i in range(len(P))]


Ainv = inverse(A)
print("A^-1 =", [[round(v, 4) for v in row] for row in Ainv])
print("A^-1 A =", [[round(v, 10) + 0.0 for v in row] for row in matmul_lists(Ainv, A)])
print("det A =", round(determinant(A), 10), " (pivots 8 * -0.75 * -0.6667, two row swaps)")

singular = [[1, 2], [2, 4]]                       # row 2 = 2 * row 1
print("det of singular =", determinant(singular))
try:
    inverse(singular)
except ValueError as e:
    print("inverse:", e)
```

Expected output:

```text
A^-1 = [[1.5, -0.5, 0.0], [-3.0, 2.5, -0.5], [1.0, -1.5, 0.5]]
A^-1 A = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
det A = 4.0  (pivots 8 * -0.75 * -0.6667, two row swaps)
det of singular = 0.0
inverse: matrix is singular (column 1)
```

The pivots with pivoting are 8, −0.75 and −2/3, whose product is 4; the row order [2, 0, 1] takes two swaps to undo, so the sign is +1, matching the 2·1·2 = 4 we found by hand.

### Step 5: linear regression through the normal equations

Fit y ≈ w₀ + w₁·x to five points. Each row of X is (1, xᵢ); the column of ones gives the intercept. The normal equations XᵀX**w** = Xᵀ**y** are a 2×2 system.

```python
xs = [0.0, 1.0, 2.0, 3.0, 4.0]
ys = [1.1, 2.9, 5.2, 7.1, 8.8]

X = [[1.0, x] for x in xs]
XtX = [[sum(X[k][i] * X[k][j] for k in range(len(X))) for j in range(2)] for i in range(2)]
Xty = [sum(X[k][i] * ys[k] for k in range(len(X))) for i in range(2)]
w = gaussian_elimination(XtX, Xty)
print("X^T X =", XtX, " X^T y =", [round(v, 2) for v in Xty])
print(f"intercept {w[0]:.3f}, slope {w[1]:.3f}")
```

Expected output:

```text
X^T X = [[5.0, 10.0], [10.0, 30.0]]  X^T y = [25.1, 69.8]
intercept 1.100, slope 1.960
```

By hand: the system is 5w₀ + 10w₁ = 25.1 and 10w₀ + 30w₁ = 69.8. Subtract twice the first from the second: 10w₁ = 69.8 − 50.2 = 19.6, so w₁ = 1.96, then w₀ = (25.1 − 10·1.96)/5 = 1.1.

### Step 6: Jacobi and Gauss-Seidel

```python
import numpy as np
from linsolve_scratch import gauss_seidel, iteration_matrix, jacobi, spectral_radius   # the same code lives in src/

A_dd = np.array([[10.0, 2.0, 1.0, 0.0],
                 [1.0, 8.0, 2.0, 1.0],
                 [0.0, 2.0, 9.0, 3.0],
                 [2.0, 0.0, 1.0, 7.0]])      # strictly diagonally dominant
b_dd = np.array([13.0, 12.0, 14.0, 10.0])
x_true = np.linalg.solve(A_dd, b_dd)

for name, method, solver in [("Jacobi", "jacobi", jacobi), ("Gauss-Seidel", "gs", gauss_seidel)]:
    C = iteration_matrix(A_dd, method)
    x, hist = solver(A_dd, b_dd, 25)
    print(f"{name:13s} rho(C) = {spectral_radius(C):.3f}  |C|_inf = {np.abs(C).sum(axis=1).max():.3f}  "
          f"residual after 5 sweeps = {hist[5]:.1e}  below 1e-6 after 25: {hist[25] < 1e-6}  "
          f"close to solve: {np.allclose(x, x_true, atol=1e-6)}")

A_bad = np.array([[1.0, 2.0], [3.0, 1.0]])     # not diagonally dominant
C_bad = iteration_matrix(A_bad, "jacobi")
_, hist_bad = jacobi(A_bad, np.array([3.0, 4.0]), 10)
print(f"bad matrix: rho(C) = {spectral_radius(C_bad):.3f} > 1, residuals grow: {hist_bad[0]:.1f} -> {hist_bad[10]:.1f}")
```

Expected output:

```text
Jacobi        rho(C) = 0.449  |C|_inf = 0.556  residual after 5 sweeps = 4.6e-01  below 1e-6 after 25: True  close to solve: True
Gauss-Seidel  rho(C) = 0.177  |C|_inf = 0.388  residual after 5 sweeps = 3.2e-03  below 1e-6 after 25: True  close to solve: True
bad matrix: rho(C) = 2.449 > 1, residuals grow: 5.0 -> 38880.0
```

Gauss-Seidel shrinks the residual faster than Jacobi here, and its ρ(C) is smaller. On the matrix that is not diagonally dominant, ρ(C) = √6 > 1 and the iterates blow up even though the system has a perfectly good unique solution.

## Use it

NumPy's `np.linalg.solve` calls LAPACK's LU with partial pivoting; SciPy exposes the factorization itself so it can be reused.

```python
import numpy as np
from scipy.linalg import hilbert, lu_factor, lu_solve as sp_lu_solve

A_np, b_np = np.array(A, dtype=float), np.array(b, dtype=float)
print("solve:", np.linalg.solve(A_np, b_np))
print("matches scratch:", np.allclose(np.linalg.solve(A_np, b_np), gaussian_elimination(A, b)))
print("inv matches:", np.allclose(np.linalg.inv(A_np), inverse(A)), " det:", round(float(np.linalg.det(A_np)), 10))

lu_piv = lu_factor(A_np)                          # factor once ...
print("reuse LU:", sp_lu_solve(lu_piv, np.array([4.0, 10.0, 24.0])))  # ... solve many times

w_np, *_ = np.linalg.lstsq(np.array(X), np.array(ys), rcond=None)
print("lstsq regression:", np.round(w_np, 3))
```

Expected output:

```text
solve: [1. 2. 3.]
matches scratch: True
inv matches: True  det: 4.0
reuse LU: [1. 1. 1.]
lstsq regression: [1.1  1.96]
```

(`np.linalg.lstsq` solves least squares without forming XᵀX, which is more accurate on badly conditioned data; [2.6](../06-norms-inner-products-projections/README.md) and [2.8](../08-singular-value-decomposition/README.md) explain how.)

Now the case against `inv`. The 10×10 Hilbert matrix, with entries 1/(i + j + 1) for i, j = 0, …, 9, is a classic badly conditioned matrix.

```python
H = hilbert(10)
x_true = np.ones(10)
rhs_h = H @ x_true

x_solve = np.linalg.solve(H, rhs_h)
x_inv = np.linalg.inv(H) @ rhs_h
print(f"condition number: {np.linalg.cond(H):.1e}")
print(f"residual |Hx - b| with solve: {np.linalg.norm(H @ x_solve - rhs_h):.1e}")
print(f"residual |Hx - b| with inv  : {np.linalg.norm(H @ x_inv - rhs_h):.1e}")
```

Typical output (the exact digits depend on your BLAS library and CPU):

```text
condition number: 1.6e+13
residual |Hx - b| with solve: 7.4e-16
residual |Hx - b| with inv  : 1.6e-04
```

The residual from `solve` is at the level of rounding error; the one from `inv` is about 10¹¹ times larger. With κ ≈ 10¹³, both answers for **x** itself have lost most of their digits, which is the conditioning warning from above: no algorithm recovers digits the problem does not determine.

For a large sparse symmetric positive definite system, SciPy's conjugate gradient solver needs only matrix-vector products. Here is the tridiagonal "second difference" matrix of size 2000 (a 1-D grid) plus a small multiple of the identity, stored sparsely.

```python
import scipy.sparse as sps
from scipy.sparse.linalg import cg

n = 2000
T = sps.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr") + sps.identity(n, format="csr") * 0.01
rhs = np.ones(n)
x_cg, info = cg(T, rhs, rtol=1e-10)
print("converged (info = 0):", info == 0, " nonzeros:", T.nnz, "of", n * n)
print("residual below 1e-6:", np.linalg.norm(T @ x_cg - rhs) < 1e-6)
print("matches a dense solve:", np.allclose(x_cg, np.linalg.solve(T.toarray(), rhs), atol=1e-6))
```

Expected output:

```text
converged (info = 0): True  nonzeros: 5998 of 4000000
residual below 1e-6: True
matches a dense solve: True
```

## Common mistakes

- **Writing `inv(A) @ b`.** Use `np.linalg.solve(A, b)` (or `scipy.linalg.lu_factor` / `lu_solve` for many right-hand sides). It is faster and its residual is reliably small.
- **Eliminating without pivoting.** Correct in exact arithmetic, wrong in floating point whenever a pivot is small relative to the entries below it.
- **Testing singularity with `det(A) == 0`.** Determinants of perfectly invertible matrices can underflow or overflow (det(0.1·I) for a 400×400 identity is 10⁻⁴⁰⁰, which is 0.0 in floating point), and nearly singular matrices rarely have a determinant of exactly 0. Look at the condition number instead.
- **Duplicated or perfectly correlated features.** If one column of X is a copy (or a fixed combination) of others, XᵀX is singular and the normal equations have infinitely many solutions. One-hot encoding every category plus an intercept column is the classic way to cause this ([2.5](../05-vector-spaces-basis-rank/README.md)).
- **Getting (AB)⁻¹ backwards.** It is B⁻¹A⁻¹.

## Summary

- Row operations (swap, scale, add a multiple) do not change the solutions; elimination uses them to reach an upper-triangular system, solved by back substitution.
- Partial pivoting (pick the largest |entry| in the column) keeps every multiplier at most 1 in size and is required for reliable floating-point elimination.
- Elimination factors PA = LU in about (2/3)n³ operations; each extra right-hand side then costs about 2n².
- A is invertible exactly when det A ≠ 0, when every column has a pivot, and when A**x** = **0** forces **x** = **0**; the 2×2 inverse is (1/(ad − bc))[d −b; −c a].
- Solve systems with `np.linalg.solve`, not `inv(A) @ b`; det A is the signed product of the pivots.
- For large sparse systems, split A = M − N and iterate x ← M⁻¹(Nx + b): it converges from any start exactly when ρ(M⁻¹N) < 1, which strict diagonal dominance guarantees for Jacobi and Gauss–Seidel; Krylov methods such as CG are the practical choice.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Grcar, J. F. (2011). How ordinary elimination became Gaussian elimination. *Historia Mathematica*, 38(2), 163–218. https://doi.org/10.1016/j.hm.2010.06.003
- Wilkinson, J. H. (1961). Error analysis of direct methods of matrix inversion. *Journal of the ACM*, 8(3), 281–330. https://doi.org/10.1145/321075.321076
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 2.2.2 (inverse), 2.3 (solving systems of linear equations, including 2.3.4 iterative methods) and 4.1 (determinant).
- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge Press. Chapter 5 (determinants).
- Trefethen, L. N., Bau, D. (1997). *Numerical Linear Algebra*. SIAM. Lectures 20–23 (Gaussian elimination, pivoting, stability).
- Golub, G. H., Van Loan, C. F. (2013). *Matrix Computations*, 4th ed. Johns Hopkins University Press. Chapter 3.
