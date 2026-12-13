# 0.6 NumPy essentials

> Track: **Core** · Time: ~90 min · Prerequisites: [0.5 Functions, classes, and modules](../05-python-functions-classes-modules/README.md)
>
> You will be able to: create and reshape arrays, choose and check dtypes, index with slices, masks and integer arrays, predict the result shape of a broadcast, replace Python loops with vectorized expressions, generate reproducible random numbers, and do basic linear algebra with `@` and `np.linalg`.

**Origin.** NumPy was created by Travis Oliphant in 2005–2006 by merging two earlier array packages, Numeric (started by Jim Hugunin in 1995) and Numarray; its design and history are described by Harris et al. in *Nature* ([Harris et al. 2020](#references)). The `Generator` random API used below arrived in NumPy 1.17 (2019), with the PCG64 generator of O'Neill as its default ([O'Neill 2014](#references)).

## Why this matters

A dataset is a table of numbers; an image is a grid of numbers; a neural network's weights are stacks of grids of numbers. Python lists can hold them, but a Python loop that doubles and adds up a million numbers takes tens of milliseconds, and the same operation in NumPy about one millisecond (rough figures for a laptop). pandas, scikit-learn, SciPy and Matplotlib are built on NumPy arrays, and PyTorch tensors copy its API almost name for name. If you can think in arrays (shapes, axes, broadcasting), you can read the code of every later chapter. If you cannot, the most common bug in ML code, a silent shape mismatch, will find you.

## Intuition

An **array** is a block of numbers, all of the same type, stored in a block of memory, plus a **shape** and **strides** that say how to read it as a grid. A freshly created array is contiguous; a slice may skip over elements.

| Object | Example | Shape |
| --- | --- | --- |
| a list of 5 measurements | `[2.1, 3.4, 1.0, 5.5, 4.2]` | `(5,)` |
| a table: 3 people × 2 features | height and weight per row | `(3, 2)` |
| one 8 × 8 grayscale image | the digits of [0.3](../03-your-first-model/README.md) | `(8, 8)` |
| a batch of 32 color images, 3 channels, 64 × 64 | input to a CNN | `(32, 3, 64, 64)` |

Two ideas make arrays fast and short to write:

- **Vectorization.** Write the operation once for the whole array (`x * 2`), and NumPy runs a compiled loop over the memory block. No Python-level loop, no per-item type checks.
- **Broadcasting.** When shapes differ, NumPy stretches dimensions of size 1 to match, without copying. Subtracting a row of 2 column means from a `(3, 2)` table subtracts it from every row.

## The idea, precisely

- An `ndarray` has a **shape** (a tuple of dimension lengths), **ndim** (the number of dimensions, `len(shape)`), **size** (the number of elements, the product of the shape) and a **dtype** (element type such as `int64`, `float64`, `float32`, `bool`).
- An **axis** is one dimension. For a table `X` of shape `(n, d)`, axis 0 runs down the rows and axis 1 across the columns. `X.sum(axis=0)` adds *along* axis 0, collapsing it: the result has shape `(d,)`, one sum per column.
- **Broadcasting rule.** Compare the two shapes from the right. Two dimensions are compatible if they are equal or one of them is 1; a missing dimension counts as 1. The result takes the larger size in each position. Otherwise NumPy raises an error.

```text
(3, 2)  and  (2,)     ->  (3, 2)      (2,) is treated as (1, 2), then stretched
(4, 1)  and  (1, 5)   ->  (4, 5)      both stretched: an "outer" operation
(3, 2)  and  (3,)     ->  error       rightmost sizes 2 and 3 differ, neither is 1
(3, 2)  and  (3, 1)   ->  (3, 2)      one value per row
```

- **Views and copies.** Basic indexing (integers and slices, e.g. `X[1:3]`, `X[:, 0]`) returns a **view**: a new array object that shares the original memory, so writing to it changes the original. Indexing with a boolean mask or an integer array returns a **copy**.

## Build it

Every block below runs in order. Predict the output, including the shape, before you run it.

### Step 1: creating arrays

```python
import numpy as np

a = np.array([1, 2, 3, 4, 5, 6])
print(a, a.shape, a.ndim, a.size, a.dtype)

M = a.reshape(2, 3)               # same 6 numbers, read as 2 rows of 3
print(M)
print(M.shape, M.T.shape)         # .T transposes: rows become columns

print(np.zeros((2, 3)))
print(np.ones(3), np.full(2, 7.5))
print(np.arange(0, 10, 3), np.linspace(0, 1, 5))
print(np.eye(2))                  # identity matrix
print(a.reshape(3, -1).shape)     # -1 means "whatever makes it fit"
```

Expected output:

```text
[1 2 3 4 5 6] (6,) 1 6 int64
[[1 2 3]
 [4 5 6]]
(2, 3) (3, 2)
[[0. 0. 0.]
 [0. 0. 0.]]
[1. 1. 1.] [7.5 7.5]
[0 3 6 9] [0.   0.25 0.5  0.75 1.  ]
[[1. 0.]
 [0. 1.]]
(3, 2)
```
`np.arange(start, stop, step)` works like `range` and excludes `stop`; `np.linspace(start, stop, num)` gives `num` evenly spaced points *including* both ends. `reshape` never changes the data, only how it is read, so the sizes must agree: 6 numbers can be `(2, 3)`, `(3, 2)` or `(6, 1)`, but not `(4, 2)`.

### Step 2: dtypes

Every element of an array has the same type, chosen when the array is created.

```python
print(np.array([1, 2, 3]).dtype, np.array([1.0, 2.0]).dtype, np.array([1, 2.5]).dtype)
print(np.array([True, False]).dtype, np.array([1, 2], dtype=np.float32).dtype)

x = np.array([1, 2, 3])
x[0] = 9.7                        # stored into an integer array: truncated
print(x)

print(np.array([1, 2, 3]) / 2)    # true division gives floats
print(np.array([1.7, -1.7]).astype(int))   # astype converts; float -> int truncates towards 0

small = np.array([100, 120], dtype=np.int8)   # 8-bit integers: -128 to 127
print(small + small)                           # wraps around silently

print(np.float32(1) / 3, np.float64(1) / 3)
print(np.finfo(np.float32).eps, np.finfo(np.float64).eps)
```

Expected output:

```text
int64 float64 float64
bool float32
[9 2 3]
[0.5 1.  1.5]
[ 1 -1]
[-56 -16]
0.33333334 0.3333333333333333
1.1920929e-07 2.220446049250313e-16
```
Three things to take from this:

- Mixing ints and floats gives floats. A single float in the list makes the whole array `float64`.
- Assigning a float into an integer array silently drops the fractional part. When an array will hold results, create it as float.
- Small types overflow silently: 100 + 100 in `int8` is −56. `float32` keeps about 7 significant decimal digits (`eps`, the gap between 1 and the next float, is about 1.2 × 10⁻⁷) and `float64` about 16. NumPy defaults to `float64`; deep learning uses `float32` or smaller for speed and memory ([1.7 Floating point](../../01-cs-foundations/07-floating-point/README.md), [12.18 Inference optimization](../../12-llms/18-inference-optimization/README.md)).

### Step 3: indexing and slicing

```python
X = np.arange(12).reshape(3, 4)
print(X)
print(X[0, 1], X[-1, -1])        # row 0, column 1; last row, last column
print(X[1])                      # a whole row
print(X[:, 2])                   # a whole column
print(X[0:2, 1:3])               # rows 0-1, columns 1-2
print(X[::2])                    # every second row
```

Expected output:

```text
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]
1 11
[4 5 6 7]
[ 2  6 10]
[[1 2]
 [5 6]]
[[ 0  1  2  3]
 [ 8  9 10 11]]
```
`X[i, j]` with a comma, not `X[i][j]`: both work for one element, but only the comma form works with slices in several dimensions at once. Slicing rules are those of lists: start included, end excluded.

**Boolean masks** select the elements where a condition holds. **Integer arrays** ("fancy indexing") select by position, in any order, with repeats.

```python
scores = np.array([72, 95, 88, 61, 45])
passed = scores >= 60
print(passed, passed.sum(), passed.mean())   # True counts as 1
print(scores[passed])
print(scores[(scores > 50) & (scores < 90)])  # & and |, with parentheses
print(scores[[4, 0, 0]])

clipped = scores.copy()
clipped[clipped < 60] = 60                     # assign through a mask
print(clipped)
print(np.where(scores >= 60, "pass", "fail"))
```

Expected output:

```text
[ True  True  True  True False] 4 0.8
[72 95 88 61]
[72 88 61]
[45 72 72]
[72 95 88 61 60]
['pass' 'pass' 'pass' 'pass' 'fail']
```
`passed.mean()` is the fraction that passed: averaging a boolean array is how you compute accuracy, as in [0.3](../03-your-first-model/README.md). Combine conditions with `&` (and), `|` (or) and `~` (not), each condition in parentheses; Python's `and`/`or` do not work element by element and raise an error on arrays.

**Views versus copies:**

```python
X = np.arange(6).reshape(2, 3)
row = X[0]          # a view: shares memory with X
row[0] = 100
print(X)

picked = X[[0]]     # integer-array indexing: a copy
picked[0, 0] = -1
print(X[0, 0], np.shares_memory(X, row), np.shares_memory(X, picked))
```

Expected output:

```text
[[100   1   2]
 [  3   4   5]]
100 True False
```
Views make slicing cheap even for huge arrays. When you need an independent array, call `.copy()`.

### Step 4: elementwise operations and reductions

Arithmetic, comparisons and math functions (`np.exp`, `np.log`, `np.sqrt`, `np.abs`, ...) apply to every element. These elementwise functions are called **ufuncs** (universal functions). **Reductions** such as `sum`, `mean`, `std`, `min`, `max` and `argmax` collapse one axis, or all of them.

```python
X = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])
print(X * 10 + 1)
print(X ** 2, np.sqrt(X).round(3), sep="\n")
print(X.sum(), X.sum(axis=0), X.sum(axis=1))
print(X.mean(axis=0), X.max(axis=1), X.argmax(axis=1))
print(X.sum(axis=1, keepdims=True).shape)
```

Expected output:

```text
[[11. 21. 31.]
 [41. 51. 61.]]
[[ 1.  4.  9.]
 [16. 25. 36.]]
[[1.    1.414 1.732]
 [2.    2.236 2.449]]
21.0 [5. 7. 9.] [ 6. 15.]
[2.5 3.5 4.5] [3. 6.] [2 2]
(2, 1)
```
Read `axis=0` as "the axis that disappears": summing a `(2, 3)` array over axis 0 removes the 2 and leaves 3 column sums. `argmax` returns the *position* of the maximum; with a row of class scores it is the predicted class. `keepdims=True` keeps the reduced axis with size 1, which is exactly what you need to broadcast the result back against `X`.

### Step 4b: joining and sorting

Arrays are often built from pieces: a column of ones next to the features, several batches stacked into one. `np.concatenate` joins arrays along an *existing* axis; `np.stack` creates a *new* axis. `np.vstack` (vertical) and `np.hstack` (horizontal) are shortcuts, and `np.column_stack` turns 1-D arrays into columns.

```python
u = np.array([1, 2, 3])
v = np.array([4, 5, 6])
print(np.concatenate([u, v]), np.concatenate([u, v]).shape)
print(np.stack([u, v]), np.stack([u, v]).shape)
print(np.vstack([u, v]).shape, np.hstack([u, v]).shape)
print(np.stack([u, v], axis=1).shape)

feat = np.array([0.5, 1.5, 2.5])
design = np.column_stack([np.ones(len(feat)), feat])   # bias column, then the feature
print(design)

grid = np.array([[1, 2], [3, 4]])
print(np.concatenate([grid, grid], axis=0).shape, np.concatenate([grid, grid], axis=1).shape)

class_scores = np.array([0.2, 0.9, 0.4, 0.7, 0.1])
top3 = np.argsort(class_scores)[::-1][:3]   # argsort gives positions, smallest first
print(np.sort(class_scores), top3, class_scores[top3])

votes = np.array([2, 0, 2, 1, 2, 0])
values, counts = np.unique(votes, return_counts=True)
print(values, counts)
```

Expected output:

```text
[1 2 3 4 5 6] (6,)
[[1 2 3]
 [4 5 6]] (2, 3)
(2, 3) (6,)
(3, 2)
[[1.  0.5]
 [1.  1.5]
 [1.  2.5]]
(4, 2) (2, 4)
[0.1 0.2 0.4 0.7 0.9] [1 3 2] [0.9 0.7 0.4]
[0 1 2] [2 1 3]
```

`concatenate` of two `(3,)` arrays stays 1-D with 6 entries; `stack` of the same two gives `(2, 3)`. `np.sort` returns a sorted copy and `np.argsort` returns the positions that would sort the array; reversing it with `[::-1]` and cutting `[:3]` gives the positions of the three largest. `np.unique(..., return_counts=True)` lists the distinct values and how often each occurs, the quickest way to count class labels.

### Step 5: broadcasting

Standardizing the columns of a data table (subtract the mean, divide by the standard deviation, per column) is the canonical example:

```python
X = np.array([[170.0, 65.0],
              [180.0, 80.0],
              [160.0, 50.0]])           # 3 people: height (cm), weight (kg)
mu = X.mean(axis=0)                     # shape (2,)
sd = X.std(axis=0)                      # shape (2,)
Z = (X - mu) / sd                       # (3, 2) with (2,): each row minus mu
print(mu, sd.round(4))
print(Z.round(4))
print(Z.mean(axis=0).round(12), Z.std(axis=0))
```

Expected output:

```text
[170.  65.] [ 8.165  12.2474]
[[ 0.      0.    ]
 [ 1.2247  1.2247]
 [-1.2247 -1.2247]]
[0. 0.] [1. 1.]
```
`(X - mu)` works because `(3, 2)` and `(2,)` are compatible from the right. Each standardized column has mean 0 and standard deviation 1, so height in centimetres and weight in kilograms become comparable; many models need this ([5.5 Feature engineering](../../05-data-science/05-feature-engineering/README.md)).

Subtracting a value *per row* needs the row values as a column, shape `(3, 1)`. `None` (or `np.newaxis`) in an index inserts an axis of size 1:

```python
row_means = X.mean(axis=1)              # shape (3,)
try:
    X - row_means                       # (3, 2) with (3,): incompatible
except ValueError as err:
    print("ValueError:", str(err).strip())
print((X - row_means[:, None]).round(1))   # (3, 2) with (3, 1): one value per row

a = np.arange(3)
b = np.arange(4)
print(a[:, None] * 10 + b[None, :])        # (3, 1) with (1, 4) -> (3, 4)
```

Expected output:

```text
ValueError: operands could not be broadcast together with shapes (3,2) (3,)
[[ 52.5 -52.5]
 [ 50.  -50. ]
 [ 55.  -55. ]]
[[ 0  1  2  3]
 [10 11 12 13]
 [20 21 22 23]]
```
The last line is an *outer* operation: every element of `a` combined with every element of `b`. Combining two sets of points the same way gives all pairwise distances, the heart of the nearest-neighbour model of [0.3](../03-your-first-model/README.md):

```python
from numpy_essentials import pairwise_sq_dists, pairwise_sq_dists_loops

P = np.array([[0.0, 0.0], [3.0, 4.0]])        # 2 points
Q = np.array([[0.0, 0.0], [1.0, 1.0], [6.0, 8.0]])   # 3 points
diff = P[:, None, :] - Q[None, :, :]          # (2, 1, 2) with (1, 3, 2) -> (2, 3, 2)
print(diff.shape)
D = (diff ** 2).sum(axis=2)                   # (2, 3): D[i, j] = |P[i] - Q[j]|^2
print(D)
print(np.allclose(D, pairwise_sq_dists(P, Q)), np.allclose(D, pairwise_sq_dists_loops(P.tolist(), Q.tolist())))
```

Expected output:

```text
(2, 3, 2)
[[  0.   2. 100.]
 [ 25.  13.  25.]]
True True
```
The `diff` version builds an `(n, m, d)` array, which for 10,000 × 10,000 points in 64 dimensions is 6.4 billion numbers. `pairwise_sq_dists` in [`src/numpy_essentials.py`](src/numpy_essentials.py) avoids that with the identity |a − b|² = |a|² + |b|² − 2 a·b, which needs only the `(n, m)` result and one matrix product.

### Step 6: vectorization, measured

How much faster is NumPy than a Python loop? Compare the loop and vectorized versions of standardization from `src/`:

```python
import time
from numpy_essentials import standardize, standardize_loops

rng = np.random.default_rng(0)
data = rng.normal(size=(20_000, 10))
rows = data.tolist()

t0 = time.perf_counter()
slow = standardize_loops(rows)
t_loop = time.perf_counter() - t0

t0 = time.perf_counter()
fast = standardize(data)
t_np = time.perf_counter() - t0

print("same result:", np.allclose(slow, fast))
print(f"loops {t_loop:.3f} s, NumPy {t_np:.5f} s, about {t_loop / t_np:,.0f}x faster")
```

The first line prints `same result: True`. The timings vary by machine; on the machine used to test this chapter NumPy was about 15 times faster here. Larger arrays and heavier per-element work (such as the distances of Step 5 or a matrix product) often gain 100 times or more. The loop version spends its time on Python bookkeeping: looking up each element, checking its type, creating a new float object for every result. The NumPy version does the same arithmetic in compiled code over a block of memory.

The rule of thumb: **no Python loops over the elements of an array.** Loops over a handful of things (epochs, models, files) are fine.

Two more vectorized functions from `src/`, used constantly in classification: `softmax`, which turns a row of scores into probabilities, and `one_hot`, which turns labels into indicator rows.

```python
from numpy_essentials import one_hot, softmax

scores = np.array([[2.0, 1.0, 0.1],
                   [1000.0, 1000.0, 999.0]])   # naive exp(1000) would overflow
p = softmax(scores, axis=1)
print(p.round(4), p.sum(axis=1))
print(one_hot(np.array([2, 0, 1]), n_classes=3))
```

Expected output:

```text
[[0.659  0.2424 0.0986]
 [0.4223 0.4223 0.1554]] [1. 1.]
[[0. 0. 1.]
 [1. 0. 0.]
 [0. 1. 0.]]
```
Softmax computes exp(zᵢ) / Σⱼ exp(zⱼ). Subtracting the row maximum first does not change the result (the factor exp(−max) cancels between top and bottom) but keeps every exponent at most 0, so nothing overflows. [2.17 Numerical stability in practice](../../02-math-foundations/17-numerical-stability/README.md) covers this trick.

### Step 7: random numbers you can reproduce

Create a **generator** with a seed, then draw everything from it. The same seed gives the same numbers on every run and every machine with the same NumPy version.

```python
rng = np.random.default_rng(42)
print(rng.integers(0, 10, size=5))       # integers in [0, 10)
print(rng.random(3).round(4))            # uniform in [0, 1)
print(rng.normal(loc=0, scale=1, size=3).round(4))
print(rng.choice(["a", "b", "c"], size=4))
print(rng.permutation(5))

rng1, rng2 = np.random.default_rng(7), np.random.default_rng(7)
print(np.array_equal(rng1.normal(size=1000), rng2.normal(size=1000)))
```

Expected output:

```text
[0 7 6 4 4]
[0.6974 0.0942 0.9756]
[ 0.1278 -0.3162 -0.0168]
['c' 'c' 'b' 'b']
[1 0 2 4 3]
True
```
Each call advances the generator, so the second draw differs from the first; re-creating the generator with the same seed starts the sequence over. Older code uses `np.random.seed(0)` and `np.random.rand(...)`, a single hidden global generator. It still works, but any library that also draws from it changes your numbers. Prefer one explicit `rng` passed to the functions that need randomness. [3.8 Sampling and the bootstrap](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md) uses this constantly.

A common use: shuffle the rows of a dataset and split it, keeping features and labels aligned by shuffling an index rather than each array separately.

```python
X = np.arange(10).reshape(5, 2)
y = np.array([0, 1, 0, 1, 1])
order = np.random.default_rng(0).permutation(len(y))
X_shuf, y_shuf = X[order], y[order]
print(order)
print(np.array_equal(X_shuf[:, 0] // 2, order), y_shuf)
```

Expected output:

```text
[2 4 3 0 1]
True [0 1 1 0 1]
```

Row `i` of `X` starts with `2 * i`, so `X_shuf[:, 0] // 2` recovers which original row landed where: exactly `order`. Features and labels moved together.
### Step 8: linear algebra basics

`@` is matrix multiplication. For `A` of shape `(n, k)` and `B` of shape `(k, m)`, `A @ B` has shape `(n, m)` and entry `[i, j]` equal to the sum over `p = 0, ..., k - 1` of `A[i, p] * B[p, j]`. `*` is *elementwise* multiplication, a different operation.

```python
from numpy_essentials import matmul_loops

A = np.array([[1.0, 2.0],
              [3.0, 4.0]])
B = np.array([[5.0, 6.0],
              [7.0, 8.0]])
print(A @ B)
print(A * B)
print(np.array(matmul_loops(A.tolist(), B.tolist())))

v = np.array([1.0, 1.0])
print(A @ v, v @ v, np.dot(v, v))   # matrix-vector and dot product
print(np.linalg.norm(np.array([3.0, 4.0])))
```

Expected output:

```text
[[19. 22.]
 [43. 50.]]
[[ 5. 12.]
 [21. 32.]]
[[19. 22.]
 [43. 50.]]
[3. 7.] 2.0 2.0
5.0
```
`A @ B` and `B @ A` are generally different: matrix multiplication is not commutative. To solve the linear system A x = b, use `np.linalg.solve`; it is faster and more accurate than computing the inverse and multiplying:

```python
b = np.array([5.0, 11.0])
x = np.linalg.solve(A, b)
print(x, A @ x)
print(np.linalg.inv(A))
print(round(np.linalg.det(A), 10))
```

Expected output:

```text
[1. 2.] [ 5. 11.]
[[-2.   1. ]
 [ 1.5 -0.5]]
-2.0
```
Check: 1·1 + 2·2 = 5 and 3·1 + 4·2 = 11. What these operations mean geometrically (why a determinant of −2 means the map flips orientation and doubles areas, when a system has no solution) is the subject of [2.3 Matrices and linear maps](../../02-math-foundations/03-matrices-and-linear-maps/README.md) and [2.4 Linear systems and inverses](../../02-math-foundations/04-linear-systems-and-inverses/README.md).

## Use it

Our from-scratch functions against the standard implementations in SciPy and scikit-learn:

```python
from scipy.spatial.distance import cdist
from scipy.special import softmax as scipy_softmax
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(1)
A_pts, B_pts = rng.normal(size=(50, 8)), rng.normal(size=(40, 8))
print(np.allclose(pairwise_sq_dists(A_pts, B_pts), cdist(A_pts, B_pts, "sqeuclidean")))

table = rng.normal(5, 3, size=(100, 4))
print(np.allclose(standardize(table), StandardScaler().fit_transform(table)))

logits = rng.normal(size=(6, 5))
print(np.allclose(softmax(logits, axis=1), scipy_softmax(logits, axis=1)))

labels = rng.integers(0, 4, size=20)
enc = OneHotEncoder(categories=[list(range(4))], sparse_output=False)
print(np.allclose(one_hot(labels, 4), enc.fit_transform(labels.reshape(-1, 1))))
```

Expected output:

```text
True
True
True
True
```
All four agree. In real work use the library versions; they handle edge cases (a column with standard deviation 0, sparse inputs, many distance metrics) that ours do not. The point of writing ours was to see that each is a few lines of broadcasting.

## Common mistakes

- **`(n,)` versus `(n, 1)`.** A 1-D array of shape `(n,)` broadcast against `(n, 1)` gives an `(n, n)` matrix, not `n` numbers. `y_pred - y_true` with one of each shape is a classic silent bug: the result is huge and the "error" is wrong. Print `.shape` whenever you are unsure, and use `.ravel()` or `[:, None]` to make shapes match deliberately.
- **Integer arrays swallowing floats.** `x = np.zeros(3, dtype=int); x[0] = 0.9` stores 0. Create result arrays as float.
- **Unintended views.** `col = X[:, 0]; col -= col.mean()` changes `X`. Use `.copy()` when you want independence.
- **Confusing `*` with `@`.** `*` multiplies element by element; `@` is matrix multiplication. With square matrices both run without error and give different answers.
- **Using `and`, `or` or `if` on arrays.** `if arr > 0:` raises "The truth value of an array with more than one element is ambiguous". Use `&`, `|`, `.any()` or `.all()`.

## Summary

- An array has a shape, a dtype and a data buffer; `reshape` re-reads the data, `.T` transposes, slicing returns views.
- Reductions take `axis=`: the named axis disappears; `keepdims=True` keeps it with size 1 for broadcasting back.
- Broadcasting compares shapes from the right; sizes must be equal or 1; `[:, None]` turns a `(n,)` array into a column.
- Vectorize: no Python loops over elements; speed-ups of 10 to 100 times or more are common.
- `rng = np.random.default_rng(seed)` for reproducible randomness; `@` and `np.linalg.solve` for linear algebra.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2
- NumPy documentation. Broadcasting. https://numpy.org/doc/stable/user/basics.broadcasting.html
- NumPy documentation. Random sampling (`numpy.random`), Generator and PCG64. https://numpy.org/doc/stable/reference/random/index.html
- O'Neill, M. E. (2014). *PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation*. Technical Report HMC-CS-2014-0905, Harvey Mudd College.
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 2.3.3, "Introduction to Numerical Python".
