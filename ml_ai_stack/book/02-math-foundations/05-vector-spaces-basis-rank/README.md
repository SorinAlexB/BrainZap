# 2.5 Vector spaces, basis, and rank

> Track: **Core** · Time: ~75 min · Prerequisites: [2.4 Linear systems and inverses](../04-linear-systems-and-inverses/README.md)
>
> You will be able to: decide whether a set is a subspace, test vectors for linear independence, find a basis and coordinates, compute rank and null space by row reduction, use rank–nullity to describe every solution of A**x** = **b**, and diagnose rank-deficient feature matrices.

**Origin.** Giuseppe Peano gave the first axiomatic definition of a vector space, in his 1888 book *Calcolo geometrico secondo l'Ausdehnungslehre di H. Grassmann* ([Peano 1888](#references)), distilling Grassmann's work into the short list of rules used today.

## Why this matters

You one-hot encode a categorical column with three values, keep all three indicator columns, add an intercept, and fit an ordinary least-squares regression. The library either warns about a singular matrix or silently returns one of infinitely many equally good weight vectors, so the individual coefficients mean nothing (and with nearly collinear columns they can blow up). The reason is that the intercept column equals the sum of the three indicators: the feature matrix has fewer independent columns than it has columns, its **rank** is too low, and the weights are not determined by the data. The same idea, from the other side, powers much of modern ML: real data matrices are often close to low rank, which is what PCA ([6.15](../../06-classical-ml/15-pca/README.md)) and recommender systems exploit, and LoRA fine-tuning learns a low-rank weight update on purpose. This chapter gives the vocabulary (span, independence, basis, dimension, rank, null space) and the one algorithm, row reduction, that computes all of it.

## Intuition

In ℝ³ take **u** = (1, 0, 1) and **v** = (0, 1, 1). Every combination a**u** + b**v** = (a, b, a + b) lies in one plane through the origin: the plane where the third coordinate is the sum of the first two. That plane is the **span** of **u** and **v**. Now add **w** = (2, 3, 5). It also satisfies 5 = 2 + 3, so it lies in the same plane: **w** = 2**u** + 3**v**. Adding **w** gives nothing new. The three vectors are **linearly dependent**, and the "true" number of directions they cover, the **dimension** of their span, is 2.

A matrix with columns **u**, **v**, **w** has **rank** 2. It maps all of ℝ³ onto that plane, so it squashes one direction to zero: (2, 3, −1) ↦ 2**u** + 3**v** − **w** = **0**. The squashed directions form the **null space**. 3 dimensions in, 2 survive, 1 is lost: rank + nullity = 3.

## The idea, precisely

### Groups, briefly

Before vector spaces there is a simpler structure. A **group** is a set G with one operation ∘ that combines two elements into one, such that:

```text
closure:        a ∘ b ∈ G for all a, b ∈ G
associativity:  (a ∘ b) ∘ c = a ∘ (b ∘ c)
neutral e:      e ∘ a = a ∘ e = a for every a
inverses:       every a has an a⁻¹ with a ∘ a⁻¹ = a⁻¹ ∘ a = e
```

If also a ∘ b = b ∘ a for all a, b, the group is **Abelian** (commutative). The integers under addition (ℤ, +) form an Abelian group (neutral element 0, inverse −a); so do (ℝⁿ, +) and the nonzero reals under multiplication (ℝ∖{0}, ·). The natural numbers (ℕ, +) are not a group: 3 has no inverse. The invertible n×n matrices under multiplication form the **general linear group** GL(n, ℝ). It is a group because a product of invertible matrices is invertible ((AB)⁻¹ = B⁻¹A⁻¹, from [2.4](../04-linear-systems-and-inverses/README.md)), and it is *not* Abelian for n ≥ 2, since AB ≠ BA in general ([2.3](../03-matrices-and-linear-maps/README.md)).

Groups matter here for two reasons. A vector space is, first of all, an Abelian group (V, +): the rules below that involve only addition (closure, commutativity, associativity, a zero, negatives) are exactly the group axioms plus commutativity. What a vector space adds is a scalar multiplication that interacts with that addition. And the orthogonal matrices of [2.3](../03-matrices-and-linear-maps/README.md) (rotations and reflections) form a group too, the one that physics and many ML symmetry arguments (equivariance) are built on.

### Vector spaces and subspaces

A **vector space** is a set V with an addition and a scalar multiplication such that, for all **x**, **y**, **z** ∈ V and scalars a, b:

```text
x + y ∈ V,   a·x ∈ V                               (closure)
x + y = y + x,   (x + y) + z = x + (y + z)
there is a 0 ∈ V with x + 0 = x,   and each x has a −x with x + (−x) = 0
a(x + y) = ax + ay,   (a + b)x = ax + bx,   (ab)x = a(bx),   1·x = x
```

Examples: ℝⁿ; all m×n matrices; all polynomials of degree at most 2 (adding two of them gives another); all real functions on an interval. The rules are exactly what you need to form linear combinations, so everything in this chapter works in every one of these spaces.

A **subspace** is a subset U of V that is a vector space itself. Because U inherits the rules, three checks suffice: **0** ∈ U, and U is closed under addition and under scalar multiplication. A plane through the origin in ℝ³ passes; the plane z = 1 fails (it does not contain **0**, and doubling a point on it leaves it). The solutions of A**x** = **0** always form a subspace, since A**0** = **0** and A(a**x** + b**y**) = aA**x** + bA**y** = **0**. The solutions of A**x** = **b** with **b** ≠ **0** never do.

### Span, independence, basis, dimension

- The **span** of **v**₁, …, **v**ₖ is the set of all their linear combinations. It is always a subspace.
- The vectors are **linearly independent** if c₁**v**₁ + … + cₖ**v**ₖ = **0** forces c₁ = … = cₖ = 0. Otherwise one of them is a combination of the others and can be removed without shrinking the span.
- A **basis** of a subspace U is a list of independent vectors that spans U. All bases of U have the same number of vectors (proved in [Deisenroth et al., Section 2.6](#references)); that number is the **dimension** of U. ℝⁿ has dimension n, with the standard basis **e**₁, …, **e**ₙ.

Why bases matter: every **x** ∈ U is a combination of the basis vectors **b**₁, …, **b**ₙ *in exactly one way*. Existence is spanning. For uniqueness, if **x** = Σ cⱼ**b**ⱼ = Σ dⱼ**b**ⱼ, subtract: Σ (cⱼ − dⱼ)**b**ⱼ = **0**, and independence forces cⱼ = dⱼ. The numbers cⱼ are the **coordinates** of **x** in that basis.

**Change of basis.** Put the basis vectors of ℝⁿ as columns of a matrix B. Then "**x** has coordinates **c**" means **x** = B**c**, so **c** = B⁻¹**x**. A different basis is a different coordinate system for the same space. PCA is exactly this: it picks a basis aligned with the directions of greatest variance.

### The column space, the null space and rank

For an m×n matrix A:

- the **column space** C(A) ⊆ ℝᵐ is the span of the columns: every possible output A**x**;
- the **null space** N(A) ⊆ ℝⁿ is {**x** : A**x** = **0**}: every input that A sends to zero;
- the **rank** of A is dim C(A), the number of independent columns;
- the **nullity** is dim N(A).

A**x** = **b** has a solution exactly when **b** ∈ C(A) (the column picture of [2.4](../04-linear-systems-and-inverses/README.md)). If **x**ₚ is one solution, every solution is **x**ₚ + **n** with **n** ∈ N(A), because A(**x** − **x**ₚ) = **b** − **b** = **0**. So the null space measures exactly how non-unique the answer is.

### Computing everything with row reduction

Row operations do not change the null space (they do not change the solutions of A**x** = **0**), and they do not change which columns are combinations of which others. Reduce A to **reduced row echelon form** (RREF): each nonzero row starts with a 1 (its pivot), each pivot is the only nonzero entry in its column, and pivots move right as you go down. Worked example:

```text
A = [1 2 0 1]                [1 2 0 1]
    [2 4 1 3]   R2 − 2R1     [0 0 1 1]
    [3 6 1 4]   R3 − 3R1     [0 0 1 1]
                R3 − R2  →   [1 2 0 1]
                             [0 0 1 1]
                             [0 0 0 0]   = R
```

Read off:

- **Pivot columns** are 1 and 3. Those columns *of the original A*, (1, 2, 3) and (0, 1, 1), are a basis of C(A). So rank A = 2.
- **Free columns** are 2 and 4. The equations R**x** = **0** say x₁ = −2x₂ − x₄ and x₃ = −x₄. Setting one free variable to 1 and the other to 0 gives the null-space basis (−2, 1, 0, 0) and (−1, 0, −1, 1). Nullity = 2.

A shortcut for the null-space basis is the **minus-1 trick**. Pad R with extra rows to make it n×n: put each pivot row of R in the row whose number equals its pivot column, so every pivot sits on the diagonal, and for every free column j add a row of zeros with −1 at position j. Every column of the padded matrix that has a −1 on its diagonal is a null-space vector. In the example, the padded matrix is

```text
[1  2  0  1]
[0 −1  0  0]       columns 2 and 4 (the free ones) hold the −1s:
[0  0  1  1]       (2, −1, 0, 0) = −(−2, 1, 0, 0)  and  (1, 0, 1, −1) = −(−1, 0, −1, 1).
[0  0  0 −1]
```

Why it works: for a free column j, the vector with x_j = −1, all other free entries 0, and x at each pivot position equal to R's entry in column j satisfies every row equation, and it is the negative of the "set one free variable to 1" vector.

### Rank–nullity

Every column of an RREF is either a pivot column or a free column, and each free column contributes one null-space basis vector, so

```text
rank(A) + nullity(A) = n      (the number of columns)
```

It is a conservation law: of the n input dimensions, rank(A) survive into the output and nullity(A) are sent to zero.

Two more facts, used constantly:

1. **Row rank = column rank.** The nonzero rows of R are independent (each has a pivot where the others have 0) and span the row space, so dim(row space) = number of pivots = rank. Hence rank(Aᵀ) = rank(A), and rank(A) ≤ min(m, n). A matrix with rank = min(m, n) has **full rank**.
2. **rank(XᵀX) = rank(X).** They have the same null space: if X**v** = **0** then XᵀX**v** = **0**; conversely if XᵀX**v** = **0** then 0 = **v**ᵀXᵀX**v** = ‖X**v**‖², so X**v** = **0**. Both have n columns, so by rank–nullity the ranks agree. Consequence: the normal equations XᵀX**w** = Xᵀ**y** have a unique solution exactly when the columns of X are independent.

For a square n×n matrix, rank n is one more item on the list of equivalent conditions for invertibility from [2.4](../04-linear-systems-and-inverses/README.md): full rank ⇔ N(A) = {**0**} ⇔ det A ≠ 0.

### Affine subspaces

The solutions of A**x** = **b** with **b** ≠ **0** are not a subspace, but they are the next best thing. If **x**ₚ is one solution, then **x** solves the system exactly when A(**x** − **x**ₚ) = **0**, that is, when **x** − **x**ₚ ∈ N(A). So

```text
{x : Ax = b} = xₚ + N(A) = { xₚ + c₁n₁ + … + c_k n_k },     n₁, …, n_k a basis of N(A).
```

An **affine subspace** of V is a set L = **x**₀ + U, a subspace U (the **direction space**) shifted by a **support point** **x**₀. Its dimension is dim U. In ℝⁿ, a line is an affine subspace of dimension 1, a plane of dimension 2, and a **hyperplane** of dimension n − 1; the last is the solution set of a single equation **w**ᵀ**x** = c with **w** ≠ **0**, whose direction space is the set of all **x** with **w**ᵀ**x** = 0. The coefficients c₁, …, c_k are the **parametric form**: a point of L is given by k numbers. An affine subspace is a subspace exactly when it contains **0** (take **x**₀ = **0**). Affine subspaces are what the decision boundary of a linear classifier is, and their distance and projection formulas appear in [2.6](../06-norms-inner-products-projections/README.md) and [6.13](../../06-classical-ml/13-support-vector-machines/README.md).

### Numerical rank

In floating point, exact zeros rarely survive. A rank-2 matrix plus rounding noise has, strictly speaking, rank 3. Software therefore counts as zero anything below a tolerance. Row reduction with a tolerance works on small examples; the robust method counts singular values above a threshold ([2.8](../08-singular-value-decomposition/README.md)), which is what `np.linalg.matrix_rank` does.

## Build it

The functions are in [`src/vecspace_scratch.py`](src/vecspace_scratch.py). Read through `rref` there: it is Gauss–Jordan elimination from 2.4 that skips columns with no usable pivot instead of failing, and records which columns had pivots.

### Step 1: RREF, rank and null space of the worked example

```python
from vecspace_scratch import column_space_basis, null_space, rank, rref


def show(M):
    return [[round(v, 10) + 0.0 for v in row] for row in M]


A = [[1, 2, 0, 1],
     [2, 4, 1, 3],
     [3, 6, 1, 4]]
R, pivots = rref(A)
print("R =", show(R))
print("pivot columns (0-based):", pivots, " rank:", rank(A))
print("column-space basis:", column_space_basis(A))
N = null_space(A)
print("null-space basis:", show(N))
print("rank + nullity =", rank(A) + len(N), "= number of columns", len(A[0]))
```

Expected output:

```text
R = [[1.0, 2.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]
pivot columns (0-based): [0, 2]  rank: 2
column-space basis: [[1, 2, 3], [0, 1, 1]]
null-space basis: [[-2.0, 1.0, 0.0, 0.0], [-1.0, 0.0, -1.0, 1.0]]
rank + nullity = 4 = number of columns 4
```

### Step 2: check the null space, and describe all solutions

Every null-space vector should be sent to zero. Then take a **b** in the column space, find one solution, and add any null-space combination: still a solution.

```python
import numpy as np

A_np = np.array(A, dtype=float)
print("A @ n =", [(np.round(A_np @ np.array(n), 12) + 0.0).tolist() for n in N])

b = A_np @ np.array([1.0, 1.0, 1.0, 1.0])         # a b that is surely in C(A)
x_p, *_ = np.linalg.lstsq(A_np, b, rcond=None)     # one particular solution
for c1, c2 in [(0, 0), (1, 0), (2.5, -3)]:
    x = x_p + c1 * np.array(N[0]) + c2 * np.array(N[1])
    print(f"c = ({c1}, {c2}): x = {np.round(x, 3) + 0.0}, A x == b: {np.allclose(A_np @ x, b)}")
```

Expected output:

```text
A @ n = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
c = (0, 0): x = [0.545 1.091 0.727 1.273], A x == b: True
c = (1, 0): x = [-1.455  2.091  0.727  1.273], A x == b: True
c = (2.5, -3): x = [-1.455  3.591  3.727 -1.727], A x == b: True
```

`lstsq` did not return the (1, 1, 1, 1) we used to build **b**; for an underdetermined system it returns the solution of smallest length ([2.8](../08-singular-value-decomposition/README.md) shows why). Both are members of the same family x_p + N(A). Infinitely many inputs give the same output. A model whose weights live in such a system cannot learn which one is "true" from the data alone.

### Step 3: independence and coordinates

```python
from vecspace_scratch import coordinates, is_independent

u, v, w = [1, 0, 1], [0, 1, 1], [2, 3, 5]
print("u, v independent:", is_independent([u, v]))
print("u, v, w independent:", is_independent([u, v, w]))

basis = [[1, 1], [1, -1]]                           # a non-standard basis of R^2
c = coordinates(basis, [3, 1])
print("coordinates of (3, 1) in basis (1, 1), (1, -1):", c)
```

Expected output:

```text
u, v independent: True
u, v, w independent: False
coordinates of (3, 1) in basis (1, 1), (1, -1): [2.0, 1.0]
```

(3, 1) = 2·(1, 1) + 1·(1, −1), the same combination as in the column picture of 2.4.

### Step 4: the dummy-variable trap

A tiny dataset with an intercept column, a numeric feature and a one-hot encoded colour with three levels.

```python
colors = ["red", "green", "blue", "green", "red", "blue"]
sizes = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
levels = ["red", "green", "blue"]

X_full = [[1.0, s] + [1.0 if c == lv else 0.0 for lv in levels] for s, c in zip(sizes, colors)]
X_drop = [row[:-1] for row in X_full]              # drop the "blue" indicator

print("columns:", len(X_full[0]), " rank:", rank(X_full))
print("null space:", show(null_space(X_full)))
print("after dropping one level -> columns:", len(X_drop[0]), " rank:", rank(X_drop))

XtX = np.array(X_full).T @ np.array(X_full)
print("rank of X^T X:", rank(XtX.tolist()), " (same as rank of X)")
```

Expected output:

```text
columns: 5  rank: 4
null space: [[-1.0, 0.0, 1.0, 1.0, 1.0]]
after dropping one level -> columns: 4  rank: 4
rank of X^T X: 4  (same as rank of X)
```

The null-space vector says it exactly: −1·(intercept) + 1·(red) + 1·(green) + 1·(blue) = **0**. Any weight vector can be shifted along that direction without changing a single prediction. Dropping one level (scikit-learn's `OneHotEncoder(drop="first")`), or dropping the intercept, restores full column rank.

### Step 5: the minus-1 trick and affine solution sets

```python
from vecspace_scratch import affine_parametrize, null_space_minus_one

R, pivots = rref(A)
print("minus-1 trick:", show(null_space_minus_one(R, pivots)))
print("same span as before:", rank(null_space_minus_one(R, pivots) + null_space(A)) == 2)

b = [1, 3, 4]                      # b = column 1 + column 3 of A, so A x = b is solvable
x_p, basis = affine_parametrize(A, b)
print("support point x_p:", show([x_p])[0], "  direction basis:", show(basis))
combos = [[xp + c1 * n1 + c2 * n2 for xp, n1, n2 in zip(x_p, basis[0], basis[1])] for c1, c2 in [(0, 0), (1, -2), (3.5, 0.25)]]
print("all solve Ax = b:", all(max(abs(sum(a * v for a, v in zip(row, x)) - bi) for row, bi in zip(A, b)) < 1e-9 for x in combos))
try:
    affine_parametrize(A, [1, 2, 4])
except ValueError as e:
    print("inconsistent b:", e)
```

Expected output:

```text
minus-1 trick: [[2.0, -1.0, 0.0, 0.0], [1.0, 0.0, 1.0, -1.0]]
same span as before: True
support point x_p: [1.0, 0.0, 1.0, 0.0]   direction basis: [[-2.0, 1.0, 0.0, 0.0], [-1.0, 0.0, -1.0, 1.0]]
all solve Ax = b: True
inconsistent b: A x = b has no solution
```

### Step 6: check the group axioms by brute force

```python
from vecspace_scratch import group_axioms

Z5 = list(range(5))
print("Z5 under + mod 5      :", group_axioms(Z5, lambda a, b: (a + b) % 5))
print("0..4 under * mod 5    :", group_axioms(Z5, lambda a, b: (a * b) % 5))      # 0 has no inverse
print("1..4 under * mod 5    :", group_axioms([1, 2, 3, 4], lambda a, b: (a * b) % 5))

import itertools

def mul2(P, Q):                                                    # 2x2 matrices over {0, 1}, arithmetic mod 2
    return tuple(tuple(sum(P[i][k] * Q[k][j] for k in range(2)) % 2 for j in range(2)) for i in range(2))

mats = [((a, b), (c, d)) for a, b, c, d in itertools.product([0, 1], repeat=4) if (a * d - b * c) % 2 == 1]
print("invertible 2x2 over GF(2):", len(mats), "matrices;", group_axioms(mats, mul2))
```

Expected output:

```text
Z5 under + mod 5      : {'closure': True, 'associative': True, 'neutral element': True, 'inverses': True, 'abelian': True}
0..4 under * mod 5    : {'closure': True, 'associative': True, 'neutral element': True, 'inverses': False, 'abelian': True}
1..4 under * mod 5    : {'closure': True, 'associative': True, 'neutral element': True, 'inverses': True, 'abelian': True}
invertible 2x2 over GF(2): 6 matrices; {'closure': True, 'associative': True, 'neutral element': True, 'inverses': True, 'abelian': False}
```

The set {0, 1, 2, 3, 4} under multiplication mod 5 fails because 0 has no inverse; removing it leaves a group. The six invertible 2×2 matrices over the two-element field are a small non-Abelian group.

## Use it

```python
import sympy as sp
from scipy.linalg import null_space as sp_null_space

print("numpy matrix_rank:", np.linalg.matrix_rank(A_np), np.linalg.matrix_rank(np.array(X_full)))

R_exact, piv_exact = sp.Matrix(A).rref()             # exact rational arithmetic
print("sympy rref pivots:", piv_exact, " R =", R_exact.tolist())

Ns = sp_null_space(A_np)                             # orthonormal basis, from the SVD
print("scipy null space shape:", Ns.shape, " A @ N ~ 0:", np.allclose(A_np @ Ns, 0))
same_space = np.linalg.matrix_rank(np.hstack([Ns, np.array(N).T])) == 2
print("spans the same space as ours:", same_space)
```

Expected output:

```text
numpy matrix_rank: 2 4
sympy rref pivots: (0, 2)  R = [[1, 2, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]]
scipy null space shape: (4, 2)  A @ N ~ 0: True
spans the same space as ours: True
```

SciPy returns a different basis of the same null space (orthonormal vectors, from the SVD); a basis is never unique, only the space is. Putting both bases side by side gives rank 2, not 4, which confirms they span the same plane.

Tolerance matters as soon as data is noisy:

```python
rng = np.random.default_rng(0)
low_rank = rng.normal(size=(50, 2)) @ rng.normal(size=(2, 8))     # rank 2 by construction
noisy = low_rank + 1e-9 * rng.normal(size=(50, 8))

print("exact construction:", np.linalg.matrix_rank(low_rank))
print("with 1e-9 noise, default tolerance:", np.linalg.matrix_rank(noisy))
print("with 1e-9 noise, tol=1e-6:", np.linalg.matrix_rank(noisy, tol=1e-6))
```

Expected output:

```text
exact construction: 2
with 1e-9 noise, default tolerance: 8
with 1e-9 noise, tol=1e-6: 2
```

The default tolerance treats the noise as real signal and reports full rank. Whether 10⁻⁹ is "noise" is a modelling decision the library cannot make for you; 2.8 shows how to look at the singular values and decide.

## Common mistakes

- **Taking basis columns from R instead of A.** The pivot columns of the RREF tell you *which* columns to keep; the basis of the column space is those columns of the original A. Row operations change the column space itself.
- **Calling a shifted set a subspace.** {**x** : A**x** = **b**} with **b** ≠ **0** does not contain **0**. It is a subspace shifted by a particular solution (an *affine* subspace).
- **Exact-zero tests in floating point.** `rank` with tolerance 0 almost always says "full rank". Choose a tolerance relative to the scale of the data, or inspect singular values.
- **Keeping every one-hot level plus an intercept** in an unregularized linear model. Drop one level, drop the intercept, or regularize ([6.4](../../06-classical-ml/04-regularization/README.md)), which makes the problem uniquely solvable again.
- **Assuming more features always add information.** If a new column is a combination of existing ones, the rank, and the information, stay the same.

## Summary

- A subspace contains **0** and is closed under addition and scalar multiplication; the null space of any matrix is one.
- Independent vectors cannot be combined to **0** except trivially; a basis is an independent spanning list, and every vector has unique coordinates in it. All bases have the same size, the dimension.
- Rank = number of pivots = dim of the column space = dim of the row space; nullity = number of free columns; rank + nullity = number of columns.
- Every solution of A**x** = **b** is one particular solution plus a null-space vector; a nonzero null space means the data cannot pin down a unique answer.
- A group is a set with an associative operation, a neutral element and inverses; a vector space is an Abelian group under + with a compatible scalar multiplication. An affine subspace is x₀ + U, and the solution set of A**x** = **b** is x_p + N(A). The minus-1 trick reads a null-space basis off the RREF padded to a square matrix.
- rank(XᵀX) = rank(X), so least squares has a unique solution exactly when X has independent columns; numerically, rank needs a tolerance.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Peano, G. (1888). *Calcolo geometrico secondo l'Ausdehnungslehre di H. Grassmann, preceduto dalle operazioni della logica deduttiva*. Fratelli Bocca, Turin.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 2.3.3 (RREF and the minus-1 trick), 2.4 (groups and vector spaces), 2.4–2.6 (independence, basis and rank), 2.7.3 (rank–nullity) and 2.8.1 (affine subspaces).
- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge Press. Chapter 3, "The four fundamental subspaces".
- Axler, S. (2024). *Linear Algebra Done Right*, 4th ed. Springer (open access). https://linear.axler.net. Chapters 1–3.
