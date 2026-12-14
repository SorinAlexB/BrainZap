# 2.18 Linear maps and change of basis

> Track: **Deep** · Time: ~80 min · Prerequisites: [2.3 Matrices and linear maps](../03-matrices-and-linear-maps/README.md), [2.5 Vector spaces, basis, and rank](../05-vector-spaces-basis-rank/README.md), [2.7 Eigenvalues and eigenvectors](../07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: classify a linear map as injective, surjective or bijective, write its matrix in any pair of bases, convert that matrix between bases with Ã = T⁻¹AS, explain why the determinant, trace and eigenvalues of a map do not depend on the basis, and compose affine maps.

**Origin.** Giuseppe Peano gave the first axiomatic definition of a vector space in 1888 ([Peano 1888](#references)), which is what makes "a linear map between abstract spaces, written as a matrix in chosen bases" a precise statement. This chapter follows the presentation in [Deisenroth, Faisal and Ong (2020), Sections 2.7 and 2.8.2](#references).

## Why this matters

A matrix is not the map; it is the map *seen through a choice of coordinates*. Whenever ML picks new coordinates, the same fact reappears: PCA ([6.15](../../06-classical-ml/15-pca/README.md)) rotates to the principal axes, the eigendecomposition A = SΛS⁻¹ ([2.7](../07-eigenvalues-and-eigenvectors/README.md)) is "the coordinates in which A is diagonal", whitening and feature scaling change coordinates, and the same neural-network layer looks different after a permutation of its neurons. Knowing exactly how a matrix changes with the basis tells you which numbers are real properties of the map (determinant, trace, eigenvalues, rank) and which are artifacts of the coordinates (individual entries). It also explains why stacking linear layers without a nonlinearity buys nothing, and what an affine layer x ↦ Wx + b is.

## Intuition

Take the map that sends (x, y) to (2x + y, x + 2y). In standard coordinates its matrix is

```text
A = [2 1]
    [1 2]
```

and it mixes the two coordinates. But the vector (1, 1) goes to (3, 3), a stretch by 3, and (1, −1) goes to (1, −1), unchanged. If we describe plane points by how much of (1, 1) and how much of (1, −1) they contain, the same map becomes "stretch the first coordinate by 3, leave the second": the diagonal matrix diag(3, 1). Nothing about the map changed; only the ruler we measure it with. Change of basis is the bookkeeping that converts between the two descriptions.

```mermaid
flowchart LR
    xt["x̃: coordinates in new basis B̃"] -->|"S (new → old)"| x["x: coordinates in old basis B"]
    x -->|"A (old matrix)"| y["y: coordinates in old basis C"]
    y -->|"T⁻¹ (old → new)"| yt["ỹ: coordinates in new basis C̃"]
    xt -->|"Ã = T⁻¹ A S"| yt
```

## The idea, precisely

### Injective, surjective, bijective

A **linear map** Φ: V → W between vector spaces satisfies Φ(ax + by) = aΦ(x) + bΦ(y). Its **kernel** is ker Φ = {x : Φ(x) = 0} and its **image** is Im Φ = {Φ(x) : x ∈ V}. Recall the vocabulary of functions from [2.1](../01-functions-and-algebra/README.md):

- **injective**: different inputs give different outputs; for a linear map this is equivalent to ker Φ = {0} (if Φ(x) = Φ(y) then x − y is in the kernel);
- **surjective**: every vector of W is hit, Im Φ = W;
- **bijective**: both.

A linear bijection is an **isomorphism**. A linear map V → V is an **endomorphism**; a bijective one is an **automorphism**. For a matrix A with m rows and n columns the map ℝⁿ → ℝᵐ is injective exactly when rank A = n (no free columns), surjective exactly when rank A = m, and bijective when A is square and invertible ([2.5](../05-vector-spaces-basis-rank/README.md): rank–nullity says nullity = n − rank).

Two facts follow quickly.

1. **The inverse of a linear bijection is linear.** Let Ψ = Φ⁻¹. Since Φ(aΨ(x) + bΨ(y)) = ax + by, applying Ψ to both sides gives aΨ(x) + bΨ(y) = Ψ(ax + by).
2. **Finite-dimensional spaces V and W are isomorphic exactly when dim V = dim W.** If both have dimension n, pick bases (b₁, …, bₙ) and (c₁, …, cₙ) and define Φ(Σαᵢbᵢ) = Σαᵢcᵢ. It is linear, and bijective because coordinates are unique. Conversely, an isomorphism sends a basis to a basis (independence survives because Φ is injective, spanning because it is surjective), so the dimensions agree.

So, up to isomorphism, the only real vector space of dimension n is ℝⁿ: choosing a basis is choosing an isomorphism V → ℝⁿ. A space of polynomials of degree at most 2 *is*, as a vector space, just ℝ³.

### Coordinates and the transformation matrix

An **ordered basis** B = (b₁, …, bₙ) of V gives each vector x a unique list of **coordinates** x̂ = (α₁, …, αₙ) with x = α₁b₁ + … + αₙbₙ. Take a linear map Φ: V → W, an ordered basis B of V and an ordered basis C = (c₁, …, c_m) of W. Expand each image in C:

```text
Φ(b_j) = a_1j c_1 + a_2j c_2 + … + a_mj c_m        (j = 1, …, n)
```

The m×n matrix A_Φ = (a_ij) is the **transformation matrix** of Φ with respect to (B, C): **column j holds the C-coordinates of Φ(b_j)**. This is the "columns are images of the basis" rule from [2.3](../03-matrices-and-linear-maps/README.md), now allowing any basis on both sides. For every x with B-coordinates x̂, the C-coordinates of Φ(x) are ŷ = A_Φ x̂.

Example: differentiation on polynomials of degree at most 2, D(c₀ + c₁x + c₂x²) = c₁ + 2c₂x, is a linear map from a 3-dimensional space to itself. In the basis (1, x, x²), D(1) = 0, D(x) = 1 and D(x²) = 2x, so the matrix has columns (0, 0, 0), (1, 0, 0) and (0, 2, 0). In the basis (1, 1 + x, 1 + x + x²) the same map has a different matrix, computed in Step 1.

### Changing the basis

Suppose V has two ordered bases B and B̃, and W has two ordered bases C and C̃. Let A be the matrix of Φ with respect to (B, C) and Ã the matrix with respect to (B̃, C̃). Define two square invertible matrices:

- S ∈ ℝⁿˣⁿ: column j holds the **B-coordinates** of the new basis vector b̃ⱼ. It converts B̃-coordinates into B-coordinates: x = S x̃.
- T ∈ ℝᵐˣᵐ: column k holds the **C-coordinates** of c̃ₖ. It converts C̃-coordinates to C-coordinates: y = T ỹ.

**Theorem.** Ã = T⁻¹ A S.

*Proof.* Start from the new coordinates x̃ of a vector x. The matrix S turns them into old coordinates x = Sx̃. The matrix A maps these to the old coordinates y = Ax of Φ(x). Finally y = Tỹ, so the new coordinates are ỹ = T⁻¹y = T⁻¹ASx̃. The matrix Ã is by definition the unique matrix with ỹ = Ãx̃ for every x̃, so Ã = T⁻¹AS. ∎

(The diagram in the Intuition section is the same argument.) Two matrices A and Ã of the same shape are called **equivalent** if Ã = T⁻¹AS for some invertible S and T. When Φ is an endomorphism and we use one basis on both sides (B = C, B̃ = C̃), then S = T and

```text
Ã = S⁻¹ A S,
```

and A and Ã are called **similar**. Similar matrices are the same endomorphism written in two bases. Every pair of similar matrices is equivalent, but not conversely: for a map of rank r between any two spaces, one can choose bases so that the matrix is [[I_r, 0], [0, 0]], so all matrices of the same shape and rank are equivalent, while similarity is much more restrictive (exercise 5 builds those bases from the SVD of [2.8](../08-singular-value-decomposition/README.md)).

**Diagonalization is a change of basis.** If A has n independent eigenvectors v₁, …, vₙ with eigenvalues λ₁, …, λₙ, take them as the new basis. Then S = [v₁ … vₙ] and Ã = S⁻¹AS = diag(λ₁, …, λₙ), because Ãe_j = S⁻¹Av_j = λ_j S⁻¹v_j = λ_j e_j. The Intuition example is this with v₁ = (1, 1), v₂ = (1, −1). A matrix such as the shear [[1, 1], [0, 1]] has only one independent eigenvector direction, so no basis makes it diagonal; the simplest form it can reach is itself.

### What does not depend on the basis

If Ã = S⁻¹AS, then:

- **det Ã = det A**, since det(S⁻¹AS) = det(S⁻¹)·det A·det S = det A.
- **tr Ã = tr A**, since tr(S⁻¹(AS)) = tr((AS)S⁻¹) = tr A, using tr(PQ) = tr(QP) ([2.3](../03-matrices-and-linear-maps/README.md), exercise 4).
- **The characteristic polynomial is the same:** det(tI − S⁻¹AS) = det(S⁻¹(tI − A)S) = det(tI − A). So the eigenvalues, their multiplicities, and the coefficients det A and tr A (which sit in that polynomial) all agree. Eigenvectors correspond: if Av = λv then Ã(S⁻¹v) = λ(S⁻¹v).
- The **rank** is the same.

So it makes sense to speak of *the* determinant, trace and eigenvalues of an endomorphism, without naming a basis. The converse fails: the identity matrix and the shear [[1, 1], [0, 1]] have the same determinant, trace and eigenvalues, but they are not similar, because S⁻¹IS = I for every S. These invariants are necessary but not sufficient for similarity.

### Affine maps

A map φ(x) = Ax + b, with A a matrix and b a vector, is an **affine map** (a linear map followed by a translation; it moves the origin to b). Composition stays affine: applying φ₁ = (A₁, b₁) and then φ₂ = (A₂, b₂) gives

```text
φ₂(φ₁(x)) = A₂(A₁x + b₁) + b₂ = (A₂A₁)x + (A₂b₁ + b₂),
```

and when A is invertible the inverse is x ↦ A⁻¹(x − b), again affine. An affine map sends an affine subspace x₀ + U ([2.5](../05-vector-spaces-basis-rank/README.md)) to the affine subspace (Ax₀ + b) + A(U): a line x₀ + tu goes to the line through φ(x₀) with direction Au (or to a single point if Au = 0). Parallel lines have the same direction, so their images have the same direction too: **parallelism is preserved**, and so are ratios of lengths along a line, but angles and lengths in general are not. A dense layer of a neural network is affine, which is why two such layers with no nonlinearity in between collapse into one: with the composition rule, (W₂, b₂) ∘ (W₁, b₁) = (W₂W₁, W₂b₁ + b₂).

## Build it

All code is in [`src/basis_change.py`](src/basis_change.py). Bases are stored as the columns of a square matrix; maps are Python functions on vectors or matrices.

### Step 1: coordinates and the matrix of a map in a chosen basis

```python
import numpy as np
from basis_change import (AffineMap, basis_change_matrix, change_basis, char_poly_coefficients,
                          classify_map, coordinates, transformation_matrix)

np.set_printoptions(precision=4, suppress=True)

def derivative(c):                       # polynomial c0 + c1 x + c2 x^2  ->  derivative, as coefficients
    return np.array([c[1], 2 * c[2], 0.0])

E = np.eye(3)                            # basis (1, x, x^2)
B2 = np.array([[1.0, 1.0, 1.0],          # columns are the new basis 1, 1 + x, 1 + x + x^2
               [0.0, 1.0, 1.0],          # written in the old basis
               [0.0, 0.0, 1.0]])
A_old = transformation_matrix(derivative, E, E)
A_new = transformation_matrix(derivative, B2, B2)
print("D in basis (1, x, x^2):\n", A_old)
print("D in basis (1, 1+x, 1+x+x^2):\n", A_new)
print("coordinates of 1 + 2x + 3x^2 in the new basis:", coordinates(B2, np.array([1.0, 2.0, 3.0])))
```

Expected output:

```text
D in basis (1, x, x^2):
 [[0. 1. 0.]
 [0. 0. 2.]
 [0. 0. 0.]]
D in basis (1, 1+x, 1+x+x^2):
 [[ 0.  1. -1.]
 [ 0.  0.  2.]
 [ 0.  0.  0.]]
coordinates of 1 + 2x + 3x^2 in the new basis: [-1. -1.  3.]
```

The second matrix is read off column by column: D(1) = 0; D(1 + x) = 1, which is 1·b̃₁; D(1 + x + x²) = 1 + 2x = −1·b̃₁ + 2·b̃₂.

### Step 2: the change-of-basis theorem

Compute the new matrix two ways, directly in the new basis (Step 1) and with Ã = T⁻¹AS, and check a map between two different spaces with random bases.

```python
S = basis_change_matrix(E, B2)           # columns: B2 vectors written in the old basis E
print("S =\n", S)
print("T^-1 A S equals the direct matrix:", np.allclose(change_basis(A_old, S, S), A_new))

rng = np.random.default_rng(0)
M = rng.normal(size=(2, 3))              # a map R^3 -> R^2 in standard coordinates
phi = lambda v: M @ v
B_old, B_new = np.eye(3), rng.normal(size=(3, 3))
C_old, C_new = np.eye(2), rng.normal(size=(2, 2))
A1 = transformation_matrix(phi, B_old, C_old)
A2 = transformation_matrix(phi, B_new, C_new)
S3, T2 = basis_change_matrix(B_old, B_new), basis_change_matrix(C_old, C_new)
print("two different spaces: T^-1 A S == direct:", np.allclose(change_basis(A1, S3, T2), A2))
```

Expected output:

```text
S =
 [[1. 1. 1.]
 [0. 1. 1.]
 [0. 0. 1.]]
T^-1 A S equals the direct matrix: True
two different spaces: T^-1 A S == direct: True
```

### Step 3: diagonalizing is choosing the eigenbasis

```python
A = np.array([[2.0, 1.0], [1.0, 2.0]])
V = np.array([[1.0, 1.0], [1.0, -1.0]])          # columns: eigenvectors (1, 1) and (1, -1)
print("S^-1 A S =\n", np.round(change_basis(A, V, V), 10) + 0.0)

shear = np.array([[1.0, 1.0], [0.0, 1.0]])
w, vecs = np.linalg.eig(shear)
print("shear eigenvalues:", w.real, " rank of the eigenvector matrix:", np.linalg.matrix_rank(vecs, tol=1e-8))
```

Expected output:

```text
S^-1 A S =
 [[3. 0.]
 [0. 1.]]
shear eigenvalues: [1. 1.]  rank of the eigenvector matrix: 1
```

The shear has the double eigenvalue 1 but its two computed eigenvectors point in the same direction (up to rounding), so they do not form a basis and it cannot be diagonalized.

### Step 4: invariants under similarity

```python
rng = np.random.default_rng(3)
A = rng.normal(size=(4, 4))
S = rng.normal(size=(4, 4))                      # a random matrix is almost surely invertible
A2 = np.linalg.inv(S) @ A @ S
print("det :", round(np.linalg.det(A), 6), round(np.linalg.det(A2), 6))
print("trace:", round(np.trace(A), 6), round(np.trace(A2), 6))
print("char. polynomial coefficients equal:", np.allclose(char_poly_coefficients(A), char_poly_coefficients(A2)))
print("eigenvalues equal:", np.allclose(np.sort_complex(np.linalg.eigvals(A)), np.sort_complex(np.linalg.eigvals(A2))))
print("entries differ:", not np.allclose(A, A2))
I2 = np.eye(2)
print("identity and shear share det and trace:", np.isclose(np.linalg.det(shear), np.linalg.det(I2)),
      np.trace(shear) == np.trace(I2), "- but S^-1 I S = I for every S, so they are not similar")
```

Expected output:

```text
det : -3.934739 -3.934739
trace: 1.660308 1.660308
char. polynomial coefficients equal: True
eigenvalues equal: True
entries differ: True
identity and shear share det and trace: True True - but S^-1 I S = I for every S, so they are not similar
```

### Step 5: classifying maps, and composing affine maps

```python
for name, M in [("2x3, rank 2", np.array([[1.0, 0, 1], [0, 1, 1]])), ("3x2, rank 2", np.array([[1.0, 0], [0, 1], [1, 1]])),
                ("3x3, rank 2", np.array([[1.0, 2, 3], [4, 5, 6], [7, 8, 9]])), ("2x2, rank 2", np.array([[2.0, 1], [1, 2]]))]:
    print(f"{name}: {classify_map(M)}")

layer1 = AffineMap(rng.normal(size=(3, 2)), rng.normal(size=3))
layer2 = AffineMap(rng.normal(size=(2, 3)), rng.normal(size=2))
both = layer1.then(layer2)                         # a layer without nonlinearity, then another
x = rng.normal(size=2)
print("two affine layers collapse into one:", np.allclose(layer2(layer1(x)), both(x)))

f = AffineMap(np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([1.0, -1.0]))
print("inverse works:", np.allclose(f.inverse()(f(x)), x))
u, p = np.array([1.0, 2.0]), np.array([0.5, 0.0])  # two parallel lines p + t u and q + t u
q = p + np.array([0.0, 3.0])
d1 = f(p + 1.0 * u) - f(p)
d2 = f(q + 1.0 * u) - f(q)
print("images of parallel lines keep the same direction:", np.allclose(d1, d2), np.allclose(d1, f.A @ u))
```

Expected output:

```text
2x3, rank 2: {'injective': False, 'surjective': True, 'bijective': False}
3x2, rank 2: {'injective': True, 'surjective': False, 'bijective': False}
3x3, rank 2: {'injective': False, 'surjective': False, 'bijective': False}
2x2, rank 2: {'injective': True, 'surjective': True, 'bijective': True}
two affine layers collapse into one: True
inverse works: True
images of parallel lines keep the same direction: True True
```

## Use it

NumPy has no abstraction for "a map in a basis", so the code above is already the library version. For the diagonalization case, SymPy computes the change of basis exactly:

```python
import sympy as sp

M = sp.Matrix([[2, 1], [1, 2]])
P, Dm = M.diagonalize()
print("P =", P.tolist(), " D =", Dm.tolist())
print("P^-1 M P == D:", (P.inv() * M * P) == Dm)
print("shear diagonalizable:", sp.Matrix([[1, 1], [0, 1]]).is_diagonalizable())
```

Expected output:

```text
P = [[-1, 1], [1, 1]]  D = [[1, 0], [0, 3]]
P^-1 M P == D: True
shear diagonalizable: False
```

SymPy chooses eigenvectors with different scaling than ours, which only means a different (equally valid) basis.

## Common mistakes

- **Using S⁻¹ where you need S.** S has the *new* basis vectors written in the *old* basis as its columns; it turns new coordinates into old ones. Writing Ã = SAS⁻¹ applies the inverse conversion and gives a wrong matrix unless S² = I. Test the formula on one vector.
- **Confusing vectors and coordinates.** The vector is the geometric arrow (or polynomial); its coordinates depend on the basis. "Apply A to the vector" only makes sense if the vector's coordinates are in the basis A expects.
- **Thinking equal determinant, trace and eigenvalues mean similar.** They are necessary, not sufficient (the identity and the shear are the standard counterexample).
- **Assuming every matrix is diagonalizable.** Defective matrices such as shears do not have enough eigenvectors; the SVD of [2.8](../08-singular-value-decomposition/README.md) always exists because it uses two different bases (one per side), not one.
- **Forgetting the translation.** x ↦ Ax + b is not linear unless b = 0: φ(0) = b, and φ(x + y) ≠ φ(x) + φ(y). Compose affine maps with the (A₂A₁, A₂b₁ + b₂) rule, not by multiplying matrices alone.

## Summary

- A linear map is injective iff its kernel is {0}, surjective iff its image is the whole codomain; for matrices that means rank = columns and rank = rows. The inverse of a linear bijection is linear, and two finite-dimensional spaces are isomorphic exactly when their dimensions agree.
- The transformation matrix of Φ in bases (B, C) has the C-coordinates of Φ(bⱼ) as column j.
- Change of basis: Ã = T⁻¹AS, with S and T converting new coordinates to old; for an endomorphism Ã = S⁻¹AS (similar matrices).
- Diagonalization is the change of basis to an eigenbasis; defective matrices have none.
- Determinant, trace, characteristic polynomial, eigenvalues and rank are unchanged by similarity, so they belong to the map, not to the coordinates; the converse does not hold.
- Affine maps x ↦ Ax + b compose as (A₂A₁, A₂b₁ + b₂), preserve parallelism, and explain why two linear layers without a nonlinearity equal one.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Peano, G. (1888). *Calcolo geometrico secondo l'Ausdehnungslehre di H. Grassmann, preceduto dalle operazioni della logica deduttiva*. Turin: Fratelli Bocca.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 2.7 (linear mappings, transformation matrices, basis change, image and kernel), 2.8.2 (affine mappings), 4.1 (determinant and trace) and 4.2 (eigenvalues).
- Axler, S. (2024). *Linear Algebra Done Right*, 4th ed. Springer. Chapters 3 (linear maps) and 5 (eigenvectors and invariant subspaces). Open access: https://linear.axler.net
- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge Press. Chapters 6 and 7.
- Horn, R. A., Johnson, C. R. (2013). *Matrix Analysis*, 2nd ed. Cambridge University Press. Section 1.3 (similarity).
