# 2.3 Matrices and linear maps

> Track: **Core** · Time: ~75 min · Prerequisites: [2.2 Vectors](../02-vectors/README.md)
>
> You will be able to: read a matrix as a transformation of space, multiply matrices by hand and with a triple loop, explain why AB ≠ BA, predict the shapes in a neural-network layer, and read a 2×2 determinant as an area scale factor.

**Origin.** James Joseph Sylvester coined the word "matrix" in 1850. Arthur Cayley's *A Memoir on the Theory of Matrices* (1858) treated matrices as objects in their own right and defined their product so that it matches doing one linear substitution after another ([Cayley 1858](#references)), which is exactly the definition used below.

## Why this matters

A fully connected layer of a neural network computes **y** = W**x** + **b**. A Transformer is mostly matrix products. When a model fails with an error like `mat1 and mat2 shapes cannot be multiplied (32x784 and 512x10)`, the fix is knowing which dimensions must agree and why. Most of the arithmetic in training a large network is matrix multiplication, and the cost of a product of an m×k and a k×n matrix is m·k·n multiply-adds, which tells you where the time goes. Seeing a matrix as a geometric transformation, not a grid of numbers, is also what makes eigenvectors (2.7) and the SVD (2.8) make sense.

## Intuition

Take the 2×2 matrix

```text
A = [ 2  1 ]
    [ 0  1 ]
```

and ask what it does to the two basic arrows **e**₁ = (1, 0) and **e**₂ = (0, 1). Multiplying (the rule is below) gives A**e**₁ = (2, 0), the first column, and A**e**₂ = (1, 1), the second column. That is the whole story: **the columns of a matrix are where the basis arrows land**. Every other vector follows along, because (x, y) = x·**e**₁ + y·**e**₂ lands at x·(2, 0) + y·(1, 1). The unit square becomes a parallelogram with sides (2, 0) and (1, 1), and its area grows from 1 to 2.

```mermaid
flowchart LR
    e1["e1 = (1, 0)"] -->|A| c1["(2, 0) = column 1"]
    e2["e2 = (0, 1)"] -->|A| c2["(1, 1) = column 2"]
    x["x = 3 e1 + 2 e2"] -->|A| ax["3 (2, 0) + 2 (1, 1) = (8, 2)"]
```

Grid lines stay straight, parallel and evenly spaced, and the origin stays put. Those are the visible signs of a *linear* map.

## The idea, precisely

### Matrices and the matrix-vector product

An m×n matrix A has m rows and n columns; aᵢⱼ is the entry in row i, column j. For **x** ∈ ℝⁿ the product A**x** ∈ ℝᵐ can be read in two equivalent ways:

```text
Row view:     (Ax)ᵢ = aᵢ₁x₁ + aᵢ₂x₂ + … + aᵢₙxₙ      entry i is (row i) · x
Column view:  Ax = x₁·(column 1) + x₂·(column 2) + … + xₙ·(column n)
```

Both compute the same sums, grouped differently. The row view is how you compute by hand; the column view is how you think: A**x** is a linear combination of the columns of A, with weights taken from **x**.

### Linear maps are matrices

A function f: ℝⁿ → ℝᵐ is **linear** if f(**x** + **y**) = f(**x**) + f(**y**) and f(c**x**) = c f(**x**) (as in [2.1](../01-functions-and-algebra/README.md), now for vectors). Multiplying by a matrix is linear, since A(**x** + **y**) = A**x** + A**y** and A(c**x**) = cA**x**. The converse is the key fact: every linear map is multiplication by some matrix. Write **x** = x₁**e**₁ + … + xₙ**e**ₙ, where **e**ⱼ has a 1 in position j and zeros elsewhere. Linearity gives

```text
f(x) = x₁ f(e₁) + x₂ f(e₂) + … + xₙ f(eₙ).
```

This is the column view of A**x** for the matrix A whose j-th column is f(**e**ⱼ). So to write down the matrix of any linear map, record where each basis vector goes.

### Some maps of the plane

Using "columns are images of **e**₁ and **e**₂":

| Map | Where e₁ goes | Where e₂ goes | Matrix |
| --- | --- | --- | --- |
| Scale x by 3, y by 0.5 | (3, 0) | (0, 0.5) | [[3, 0], [0, 0.5]] |
| Rotate by θ counterclockwise | (cos θ, sin θ) | (−sin θ, cos θ) | [[cos θ, −sin θ], [sin θ, cos θ]] |
| Reflect across the x-axis | (1, 0) | (0, −1) | [[1, 0], [0, −1]] |
| Shear: slide x by y | (1, 0) | (1, 1) | [[1, 1], [0, 1]] |
| Project onto the x-axis | (1, 0) | (0, 0) | [[1, 0], [0, 0]] |

The rotation row comes from trigonometry: **e**₁ is a unit arrow at angle 0, rotated to angle θ it points to (cos θ, sin θ); **e**₂ starts at 90° and lands at angle θ + 90°, at (cos(θ + 90°), sin(θ + 90°)) = (−sin θ, cos θ).

Translation, x ↦ x + **b**, is *not* linear (it moves the origin). Maps of the form A**x** + **b** are called **affine**, like a neural-network layer.

### Rotations in 3-D and n-D

In the plane, a rotation needs one number, the angle. In ℝ³ you must also say *around what*. A rotation about a coordinate axis leaves that axis fixed and rotates the other two coordinates as in the plane. With the right-hand convention (point your right thumb along the axis, the fingers curl in the positive direction), the three basic rotations are

```text
Rx(θ) = [1  0   0 ]    Ry(θ) = [ cos θ  0  sin θ]    Rz(θ) = [cos θ  −sin θ  0]
        [0 cos −sin]            [  0    1   0   ]            [sin θ   cos θ  0]
        [0 sin  cos]            [−sin θ 0  cos θ]            [  0       0    1]
```

Note the sign pattern of Ry: it is the rotation of the (z, x) pair, in that cyclic order, which is why its −sin sits in the bottom-left. Each matrix has orthonormal columns, so it keeps lengths and angles, and its determinant is +1, so it does not mirror space. Products of such matrices have the same two properties.

**Rotations in higher dimensions.** A **Givens rotation** R_ij(θ) is the identity matrix except in rows and columns i and j, where it holds the 2×2 rotation: entries (i, i) and (j, j) are cos θ, entry (i, j) is −sin θ and entry (j, i) is sin θ. It rotates the plane spanned by coordinates i and j and leaves the other n − 2 coordinates alone. Any rotation of ℝⁿ is a product of Givens rotations. The set of all n×n matrices R with RᵀR = I and det R = +1 is called the **special orthogonal group** SO(n); it is what "rotation" means in every dimension. (Orthogonal matrices with det −1 include a reflection.)

**Composition.** The product of two rotations is a rotation, but in 3-D the order matters: rotating 90° about x and then 90° about y is a different map from y first and then x. In 2-D there is only one axis of rotation (out of the page), so all rotations commute. Step 6 shows both facts in numbers, and uses a Givens rotation to zero out one entry of a matrix, which is the building block of the QR decomposition in [2.6](../06-norms-inner-products-projections/README.md).

### Matrix multiplication is composition

Apply B first, then A. The combined map **x** ↦ A(B**x**) is linear, so it has a matrix, and we *define* AB to be that matrix. Its j-th column is where **e**ⱼ lands: A(B**e**ⱼ) = A·(column j of B). Reading off entry i of that column with the row view:

```text
(AB)ᵢⱼ = Σₖ aᵢₖ bₖⱼ         row i of A, dotted with column j of B
```

For this to make sense the inner sizes must agree: (m×**k**)·(**k**×n) gives m×n. Each of the m·n entries is a dot product of length k, so the product costs m·k·n multiplications (and about as many additions). For square n×n matrices that is n³.

Worked example:

```text
[1 2] [5 6]   [1·5 + 2·7   1·6 + 2·8]   [19 22]
[3 4] [7 8] = [3·5 + 4·7   3·6 + 4·8] = [43 50]
```

Rules that follow from "product = composition":

- **Associative:** (AB)C = A(BC), because both mean "apply C, then B, then A". This is why you may compute A(B**x**) as two cheap matrix-vector products instead of forming AB.
- **Distributive:** A(B + C) = AB + AC.
- **Not commutative:** AB ≠ BA in general. Rotating then shearing is not the same as shearing then rotating; Step 4 shows the numbers.
- **Identity:** I (ones on the diagonal, zeros elsewhere) sends every vector to itself, so AI = IA = A.

### Transpose

The **transpose** Aᵀ swaps rows and columns: (Aᵀ)ᵢⱼ = aⱼᵢ. An m×n matrix becomes n×m. A dot product is a matrix product: **x** · **y** = **x**ᵀ**y**, a 1×n row times an n×1 column. Taking the transpose of a product reverses the order:

```text
((AB)ᵀ)ᵢⱼ = (AB)ⱼᵢ = Σₖ aⱼₖ bₖᵢ = Σₖ (Bᵀ)ᵢₖ (Aᵀ)ₖⱼ = (BᵀAᵀ)ᵢⱼ      so (AB)ᵀ = BᵀAᵀ.
```

A matrix with Aᵀ = A is **symmetric**. For any matrix X, the products XᵀX and XXᵀ are symmetric (apply the rule: (XᵀX)ᵀ = Xᵀ(Xᵀ)ᵀ = XᵀX). They appear everywhere: in least squares (2.6), covariance matrices and the SVD (2.8).

### The determinant of a 2×2 matrix: area scaling

A linear map sends the unit square to the parallelogram spanned by its columns **u** = (a, c) and **v** = (b, d). The area of that parallelogram is ‖**u**‖‖**v**‖ sin θ, with θ the angle between them. Square it and use sin²θ = 1 − cos²θ together with **u** · **v** = ‖**u**‖‖**v**‖ cos θ from [2.2](../02-vectors/README.md):

```text
area² = ‖u‖²‖v‖² − (u·v)² = (a² + c²)(b² + d²) − (ab + cd)²
      = a²b² + a²d² + c²b² + c²d² − a²b² − 2abcd − c²d²
      = a²d² − 2abcd + b²c² = (ad − bc)².
```

So the area is |ad − bc|. The number

```text
det [a b; c d] = ad − bc
```

is the **determinant**. Its absolute value is the factor by which the map scales every area (every shape is approximated by tiny squares, each scaled the same way). Its sign says whether the map keeps orientation (positive) or flips it like a mirror (negative). The determinant of a product is the product of determinants, det(AB) = det(A)·det(B), which is just "scale by det B, then by det A". When det A = 0 the plane is squashed onto a line or a point, information is lost, and no map can undo A; that is the subject of [2.4](../04-linear-systems-and-inverses/README.md). Larger determinants have the same meaning (volume scaling); 2.4 defines the n×n determinant and shows how to compute it.

### A neural-network layer in shapes

A dense layer with 784 inputs and 10 outputs stores W of shape 10×784 and **b** of length 10, and computes **y** = W**x** + **b** for one input **x** ∈ ℝ⁷⁸⁴. With a batch of 32 inputs stacked as the rows of X (shape 32×784), the whole batch is

```text
Y = X Wᵀ + b      (32×784)(784×10) = 32×10, with b added to every row
```

Each row of Y is W**x**ᵢ + **b** written as a row: (W**x**ᵢ)ᵀ = **x**ᵢᵀWᵀ. PyTorch's `nn.Linear` stores its weight exactly like this, with shape (out_features, in_features), and computes `x @ W.T + b`.

## Build it

Matrices here are lists of rows. The code is also in [`src/matrices_scratch.py`](src/matrices_scratch.py).

### Step 1: matrix-vector product, both views

```python
import math


def shape(A):
    return (len(A), len(A[0]))


def matvec_rows(A, x):
    m, n = shape(A)
    assert len(x) == n, f"A is {m}x{n} but x has length {len(x)}"
    return [sum(A[i][j] * x[j] for j in range(n)) for i in range(m)]


def matvec_columns(A, x):
    m, n = shape(A)
    assert len(x) == n, f"A is {m}x{n} but x has length {len(x)}"
    out = [0.0] * m
    for j in range(n):                    # add x_j times column j
        for i in range(m):
            out[i] += x[j] * A[i][j]
    return out


A = [[2, 1],
     [0, 1]]
print("A e1 =", matvec_rows(A, [1, 0]), " A e2 =", matvec_rows(A, [0, 1]))
print("A (3, 2), row view   :", matvec_rows(A, [3, 2]))
print("A (3, 2), column view:", matvec_columns(A, [3, 2]))
```

Expected output:

```text
A e1 = [2, 0]  A e2 = [1, 1]
A (3, 2), row view   : [8, 2]
A (3, 2), column view: [8.0, 2.0]
```

### Step 2: matrix multiplication

```python
def matmul(A, B):
    m, k = shape(A)
    k2, n = shape(B)
    assert k == k2, f"inner dimensions differ: {m}x{k} times {k2}x{n}"
    C = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            for t in range(k):
                C[i][j] += A[i][t] * B[t][j]
    return C


print(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))
print(matmul([[1, 2, 3]], [[4], [5], [6]]), " <- a 1x3 times a 3x1 is a dot product")
print(matmul([[4], [5], [6]], [[1, 2, 3]]), " <- a 3x1 times a 1x3 is a 3x3 'outer product'")
```

Expected output:

```text
[[19.0, 22.0], [43.0, 50.0]]
[[32.0]]  <- a 1x3 times a 3x1 is a dot product
[[4.0, 8.0, 12.0], [5.0, 10.0, 15.0], [6.0, 12.0, 18.0]]  <- a 3x1 times a 1x3 is a 3x3 'outer product'
```

### Step 3: product = composition

Check on random matrices that multiplying by AB is the same as multiplying by B and then by A.

```python
import random

rng = random.Random(0)
A = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)]     # 3x4
B = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(4)]     # 4x5
x = [rng.uniform(-1, 1) for _ in range(5)]

lhs = matvec_rows(matmul(A, B), x)          # (AB) x
rhs = matvec_rows(A, matvec_rows(B, x))     # A (B x)
print("max difference:", max(abs(p - q) for p, q in zip(lhs, rhs)) < 1e-12)
print("shape of AB:", shape(matmul(A, B)))
```

Expected output:

```text
max difference: True
shape of AB: (3, 5)
```

### Step 4: order matters

R rotates by 90°, S is the shear from the table.

```python
def rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s], [s, c]]


R = [[round(v) for v in row] for row in rotation(math.pi / 2)]   # [[0, -1], [1, 0]]
S = [[1, 1], [0, 1]]
print("R =", R)
print("RS (shear, then rotate):", matmul(R, S))
print("SR (rotate, then shear):", matmul(S, R))

# Rotating by 30 degrees three times is rotating by 90 degrees.
R30 = rotation(math.radians(30))
R90 = matmul(R30, matmul(R30, R30))
print("R30^3 =", [[round(v, 12) + 0.0 for v in row] for row in R90])
```

Expected output:

```text
R = [[0, -1], [1, 0]]
RS (shear, then rotate): [[0.0, -1.0], [1.0, 1.0]]
SR (rotate, then shear): [[1.0, -1.0], [1.0, 0.0]]
R30^3 = [[0.0, -1.0], [1.0, 0.0]]
```

(The `+ 0.0` turns a printed `-0.0` into `0.0`; rounding a tiny negative number like −1e-17 gives negative zero.)

### Step 5: the determinant measures area

Send the unit square through several maps, measure the area of the image with the shoelace formula (the signed area of a polygon from its corners), and compare with ad − bc.

```python
def det2(M):
    (a, b), (c, d) = M
    return a * d - b * c


def polygon_area(points):
    """Signed area of a polygon whose corners are listed counterclockwise (shoelace formula)."""
    s = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        s += x1 * y2 - x2 * y1
    return s / 2


square = [[0, 0], [1, 0], [1, 1], [0, 1]]
maps = {"A": [[2, 1], [0, 1]], "scale": [[3, 0], [0, 0.5]], "rotate 30": rotation(math.radians(30)),
        "reflect": [[1, 0], [0, -1]], "project": [[1, 0], [0, 0]]}
for name, M in maps.items():
    image = [matvec_rows(M, p) for p in square]
    print(f"{name:10s} det = {det2(M):+.3f}   signed area of image = {polygon_area(image):+.3f}")
```

Expected output:

```text
A          det = +2.000   signed area of image = +2.000
scale      det = +1.500   signed area of image = +1.500
rotate 30  det = +1.000   signed area of image = +1.000
reflect    det = -1.000   signed area of image = -1.000
project    det = +0.000   signed area of image = +0.000
```

Rotations keep area and orientation (det = cos²θ + sin²θ = 1). The reflection keeps area but reverses the order of the corners, so the signed area turns negative. The projection flattens the square to a segment of zero area.

### Step 6: rotations in 3-D, and Givens rotations

```python
from matrices_scratch import givens, identity, rotation_3d, transpose, zero_with_givens   # the same code lives in src/

def rounded(M, k=3):
    return [[round(v, k) + 0.0 for v in row] for row in M]


Rx, Ry = rotation_3d("x", math.pi / 2), rotation_3d("y", math.pi / 2)
print("Rx Ry =", rounded(matmul(Rx, Ry)))
print("Ry Rx =", rounded(matmul(Ry, Rx)))
print("3-D rotations commute:", rounded(matmul(Rx, Ry)) == rounded(matmul(Ry, Rx)))
a, b = rotation(0.4), rotation(1.1)
print("2-D rotations commute:", rounded(matmul(a, b)) == rounded(matmul(b, a)))

# Orthogonal with determinant +1: RᵀR = I and length is preserved.
R = matmul(rotation_3d("z", 0.7), matmul(rotation_3d("y", -1.2), rotation_3d("x", 0.3)))
print("R^T R = I:", rounded(matmul(transpose(R), R)) == rounded(identity(3)))
v = [1.0, 2.0, 3.0]
w = matvec_rows(R, v)
print("lengths:", round(math.sqrt(sum(t * t for t in v)), 6), round(math.sqrt(sum(t * t for t in w)), 6))

# A Givens rotation in the (0, 2) plane of R^4 zeroes one entry.
A = [[3.0, 1.0, 0.0, 2.0], [1.0, 4.0, 1.0, 0.0], [4.0, 2.0, 5.0, 1.0], [0.0, 1.0, 2.0, 6.0]]
G, GA = zero_with_givens(A, 0, 2, 0)
print("A[2][0] before:", A[2][0], " after:", round(GA[2][0], 12) + 0.0, " A[0][0] became:", round(GA[0][0], 6))
```

Expected output:

```text
Rx Ry = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
Ry Rx = [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]
3-D rotations commute: False
2-D rotations commute: True
R^T R = I: True
lengths: 3.741657 3.741657
A[2][0] before: 4.0  after: 0.0  A[0][0] became: 5.0
```

The two 3-D products are different matrices (Rx Ry sends e₁ to e₂, Ry Rx sends e₁ to −e₃), so the order of rotations matters, while the two 2-D rotations commute. The Givens step changed only rows 0 and 2 and made the (2, 0) entry zero. Repeating it for every entry below the diagonal turns A into an upper-triangular matrix, which is one standard way to compute a QR factorization.

## Use it

NumPy's `@` operator does the same products in optimized compiled code (a BLAS library). Compare against the scratch version, then time both. Timings vary by machine.

```python
import time

import numpy as np

rng_np = np.random.default_rng(0)
A_np = rng_np.normal(size=(120, 80))
B_np = rng_np.normal(size=(80, 100))

C_ours = np.array(matmul(A_np.tolist(), B_np.tolist()))
print("scratch == numpy:", np.allclose(C_ours, A_np @ B_np))
print("(AB)^T == B^T A^T:", np.allclose((A_np @ B_np).T, B_np.T @ A_np.T))
print("det(AB) == det(A) det(B):",
      np.isclose(np.linalg.det(np.array(maps["A"]) @ rotation(1.0)), det2(maps["A"]) * det2(rotation(1.0))))

t0 = time.perf_counter(); matmul(A_np.tolist(), B_np.tolist()); t_ours = time.perf_counter() - t0
t0 = time.perf_counter(); A_np @ B_np; t_np = time.perf_counter() - t0
print(f"multiply-adds: {120 * 80 * 100:,}; scratch {t_ours:.3f} s, numpy {t_np:.5f} s")
```

The first three lines print `True`; the timing line varies, but expect the scratch version to be hundreds to thousands of times slower for 960,000 multiply-adds.

The dense layer, in NumPy and in PyTorch:

```python
import torch

torch.manual_seed(0)
layer = torch.nn.Linear(in_features=784, out_features=10)
print("weight shape:", tuple(layer.weight.shape), " bias shape:", tuple(layer.bias.shape))

X = torch.randn(32, 784)                       # a batch of 32 inputs, one per row
Y_torch = layer(X)
W, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
Y_numpy = X.numpy() @ W.T + b                  # b is broadcast to every row
print("output shape:", tuple(Y_torch.shape), " torch == numpy:", np.allclose(Y_torch.detach().numpy(), Y_numpy, atol=1e-5))

try:
    X @ layer.weight                          # forgot the transpose
except RuntimeError as e:
    msg = str(e)
    print("error:", msg[msg.index("mat1"):].splitlines()[0])
```

Expected output:

```text
weight shape: (10, 784)  bias shape: (10,)
output shape: (32, 10)  torch == numpy: True
error: mat1 and mat2 shapes cannot be multiplied (32x784 and 10x784)
```

## Common mistakes

- **Multiplying in the wrong order.** AB means "B first". In a pipeline written as code `A @ (B @ x)` the rightmost matrix acts first.
- **Shape errors.** (m×k)(k×n): the inner sizes must match and the outer sizes give the result. Write shapes next to every line when debugging; a transpose in the wrong place is the most common bug in hand-written models.
- **Using `*` instead of `@`.** On NumPy arrays and PyTorch tensors `*` is elementwise (and broadcasts silently), so `A * B` can run without error and give nonsense.
- **Forgetting that (AB)ᵀ = BᵀAᵀ reverses the order.** Writing AᵀBᵀ is undefined or has the wrong shape for most non-square factors (for A of shape m×n and B of shape n×m it runs but returns n×n instead of m×m), and it is wrong in value for square ones.
- **Computing (AB)x when A(Bx) is cheaper.** With A, B both n×n, forming AB costs n³ while two matrix-vector products cost 2n². Associativity lets you choose.

## Summary

- An m×n matrix is a linear map ℝⁿ → ℝᵐ; its j-th column is the image of the j-th basis vector.
- A**x** is a linear combination of A's columns (column view), computed entry by entry as dot products with A's rows (row view).
- AB is the matrix of "B, then A": (AB)ᵢⱼ = Σₖ aᵢₖbₖⱼ, shapes (m×k)(k×n) → m×n, cost m·k·n; associative but not commutative.
- (AB)ᵀ = BᵀAᵀ; XᵀX is always symmetric.
- det [a b; c d] = ad − bc is the signed factor by which the map scales area; det = 0 means the map squashes the plane and cannot be undone.
- A dense layer is **y** = W**x** + **b** with W of shape (out, in); a batch is X Wᵀ + **b**.
- Rotations of ℝⁿ are the orthogonal matrices with det +1 (SO(n)); in 3-D they are built from Rx, Ry, Rz and do not commute, and a Givens rotation rotates one coordinate plane.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Cayley, A. (1858). A memoir on the theory of matrices. *Philosophical Transactions of the Royal Society of London*, 148, 17–37. https://doi.org/10.1098/rstl.1858.0002
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 2.2 (matrices), 2.7 (linear mappings), 3.9 (rotations; Givens rotations in 3.9.4) and 4.1 (determinant).
- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge Press. Chapters 2 and 8.
- PyTorch documentation. `torch.nn.Linear`. https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
