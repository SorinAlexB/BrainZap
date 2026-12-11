# 2.2 Vectors

> Track: **Core** · Time: ~60 min · Prerequisites: [2.1 Functions, algebra, and notation](../01-functions-and-algebra/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: add, scale and combine vectors, compute lengths, distances, dot products and angles by hand and in code, and explain why cosine similarity is the standard way to compare embeddings.

**Origin.** Hermann Grassmann worked out the algebra of vectors in any number of dimensions in *Die lineale Ausdehnungslehre* (1844). The dot product and the notation physicists still use were set down by J. Willard Gibbs in his privately printed *Elements of Vector Analysis* (1881–1884) ([Crowe 1967](#references)).

## Why this matters

Almost every object a model touches becomes a vector first. A house is (floor area, bedrooms, age). A grayscale 28×28 image is 784 numbers. A word or a document, after an embedding model reads it, is a list of a few hundred to a few thousand numbers. Then the questions "is this house like that one?", "which documents answer this query?" and "what does this neuron compute?" all become questions about vectors: distances, angles and dot products. A retrieval system that ranks documents by raw Euclidean distance instead of by angle can return the wrong documents simply because some embeddings are longer than others. This chapter makes those operations second nature.

## Intuition

A vector in two dimensions is an arrow from the origin to a point, or equivalently the list of that point's coordinates. The arrow **a** = (3, 1) means "3 right, 1 up".

- **Adding** two arrows means walking one, then the other: (3, 1) + (1, 2) = (4, 3).
- **Scaling** stretches or flips an arrow: 2·(3, 1) = (6, 2) is twice as long; −1·(3, 1) points the other way.
- The **length** of (3, 4) is 5, by Pythagoras: √(3² + 4²) = √25.
- The **angle** between two arrows tells you how much they point the same way. Arrows at 0° agree, at 90° neither has any component along the other, at 180° they are opposite.

Nothing changes in higher dimensions except that you can no longer draw the picture. A vector in ℝ⁷⁶⁸ is still an arrow; you compute its length and angles with exactly the same formulas.

## The idea, precisely

### Vectors and the two basic operations

A vector **x** ∈ ℝⁿ is an ordered list of n real numbers, its **components**: **x** = (x₁, x₂, …, xₙ). In linear algebra vectors are usually written as columns, and a row is written as the transpose **x**ᵀ; [2.3](../03-matrices-and-linear-maps/README.md) explains why that matters. Bold lowercase letters are vectors; plain letters are numbers, called **scalars**.

For **x**, **y** ∈ ℝⁿ and a scalar c:

```text
x + y = (x₁ + y₁, …, xₙ + yₙ)          c·x = (c·x₁, …, c·xₙ)
```

The **zero vector** **0** = (0, …, 0) satisfies **x** + **0** = **x**. Addition and scaling obey the familiar rules of arithmetic (order of addition does not matter, c(**x** + **y**) = c**x** + c**y**, and so on); [2.5](../05-vector-spaces-basis-rank/README.md) turns those rules into the definition of a vector space.

A **linear combination** of vectors **v**₁, …, **v**ₖ is any c₁**v**₁ + c₂**v**₂ + … + cₖ**v**ₖ. Example: 2·(1, 0) + 3·(0, 1) = (2, 3). Every vector in ℝ² is a combination of (1, 0) and (0, 1); this is what the coordinates of a point mean.

### Length and distance

The **Euclidean norm** (length) of **x** is

```text
‖x‖ = √(x₁² + x₂² + … + xₙ²)
```

In 2D this is Pythagoras. In 3D apply Pythagoras twice: the diagonal of the floor of a box with sides x₁, x₂ has squared length x₁² + x₂², and the diagonal from that to the top corner adds x₃², giving x₁² + x₂² + x₃². Each extra dimension adds one more square.

Two consequences: ‖c·**x**‖ = |c|·‖**x**‖ (scaling stretches length by |c|), and ‖**x**‖ = 0 only for **x** = **0**. A vector of length 1 is a **unit vector**. Dividing any nonzero vector by its length, **x**/‖**x**‖, gives the unit vector in the same direction; this is called **normalizing**.

The **distance** between **x** and **y** is the length of the arrow from one to the other: d(**x**, **y**) = ‖**x** − **y**‖.

### The dot product

```text
x · y = x₁y₁ + x₂y₂ + … + xₙyₙ = Σᵢ xᵢ yᵢ        (also written xᵀy or ⟨x, y⟩)
```

It takes two vectors and returns one number. Directly from the definition:

- **x** · **y** = **y** · **x**,
- **x** · (**y** + **z**) = **x** · **y** + **x** · **z** and (c**x**) · **y** = c(**x** · **y**),
- **x** · **x** = ‖**x**‖².

### What the dot product means geometrically

Put **x**, **y** and **x** − **y** together: they form a triangle with sides ‖**x**‖, ‖**y**‖, ‖**x** − **y**‖, and let θ be the angle between **x** and **y**. The law of cosines from trigonometry says

```text
‖x − y‖² = ‖x‖² + ‖y‖² − 2‖x‖‖y‖ cos θ.
```

Now expand the left side using only the algebra rules above:

```text
‖x − y‖² = (x − y)·(x − y) = x·x − 2 x·y + y·y = ‖x‖² − 2 x·y + ‖y‖².
```

The two right sides are equal. Cancel ‖**x**‖² and ‖**y**‖², divide by −2:

```text
x · y = ‖x‖ ‖y‖ cos θ          so          cos θ = (x · y) / (‖x‖ ‖y‖).
```

The sign of the dot product tells you the kind of angle: positive means θ < 90°, zero means exactly 90°, negative means θ > 90°. Two vectors with **x** · **y** = 0 are called **orthogonal** (perpendicular). Since |cos θ| ≤ 1, the formula is consistent with |**x** · **y**| ≤ ‖**x**‖‖**y**‖, the **Cauchy–Schwarz inequality**. That is a preview, not a proof: it presupposes that the angle exists, which we have only shown in 2D by the law of cosines. [2.6](../06-norms-inner-products-projections/README.md) proves Cauchy–Schwarz in any dimension without assuming angles, and then *defines* angles through this formula.

A second reading: if **u** is a unit vector, **x** · **u** = ‖**x**‖ cos θ is the signed length of the shadow of **x** on the line through **u**. A dot product with a unit vector measures "how much of **x** points along **u**". This is the seed of projections (2.6) and of PCA.

### Worked example

**a** = (3, 4), **b** = (4, 3).

```text
‖a‖ = √(9 + 16) = 5          ‖b‖ = 5
a · b = 3·4 + 4·3 = 24
cos θ = 24 / (5·5) = 0.96    θ = arccos(0.96) ≈ 16.26°
‖a − b‖ = ‖(−1, 1)‖ = √2 ≈ 1.414
```

### Cosine similarity

The **cosine similarity** of two nonzero vectors is cos θ = **x** · **y** / (‖**x**‖‖**y**‖), a number in [−1, 1] that ignores length and compares only direction. For unit vectors it is just the dot product, and then distance and cosine carry the same information:

```text
‖x − y‖² = ‖x‖² + ‖y‖² − 2 x·y = 2 − 2 cos θ        when ‖x‖ = ‖y‖ = 1.
```

That identity is why vector databases can normalize embeddings once and then use fast dot products.

### A neuron is a dot product

A single artificial neuron, and a linear classifier, computes a score **w** · **x** + b from a weight vector **w** and a bias b, and predicts "positive" when the score is above 0. The set of points with **w** · **x** + b = 0 is the **decision boundary**. For any two points **p**, **q** on it, **w** · **p** + b = **w** · **q** + b = 0, so **w** · (**p** − **q**) = 0: the weight vector is orthogonal to every direction along the boundary. **w** points straight across the boundary toward the positive side.

## Build it

These functions work on plain Python lists so that nothing is hidden. They are also in [`src/vectors_scratch.py`](src/vectors_scratch.py).

### Step 1: add, scale, combine

```python
import math


def add(a, b):
    assert len(a) == len(b), "vectors must have the same length"
    return [x + y for x, y in zip(a, b)]


def scale(c, a):
    return [c * x for x in a]


def linear_combination(coeffs, vectors):
    out = [0.0] * len(vectors[0])
    for c, v in zip(coeffs, vectors):
        out = add(out, scale(c, v))
    return out


print(add([3, 1], [1, 2]))
print(scale(-1, [3, 1]))
print(linear_combination([2, 3], [[1, 0], [0, 1]]))
```

Expected output:

```text
[4, 3]
[-3, -1]
[2.0, 3.0]
```

### Step 2: dot product, norm, distance, angle

```python
def dot(a, b):
    assert len(a) == len(b), "vectors must have the same length"
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def distance(a, b):
    return norm(add(a, scale(-1, b)))


def cosine_similarity(a, b):
    c = dot(a, b) / (norm(a) * norm(b))
    return max(-1.0, min(1.0, c))     # rounding can give 1.0000000000000002


a, b = [3, 4], [4, 3]
print("norm a:", norm(a), " dot:", dot(a, b))
print("cos:", cosine_similarity(a, b), f" angle: {math.degrees(math.acos(cosine_similarity(a, b))):.2f} deg")
print(f"distance: {distance(a, b):.3f}")
print("orthogonal (1, 2) and (-2, 1)?", dot([1, 2], [-2, 1]) == 0)
```

Expected output:

```text
norm a: 5.0  dot: 24
cos: 0.96  angle: 16.26 deg
distance: 1.414
orthogonal (1, 2) and (-2, 1)? True
```

The numbers match the worked example. The clamp in `cosine_similarity` matters: for a vector compared with itself, rounding can produce a value a hair above 1, and `math.acos` then raises an error.

### Step 3: length versus direction

Scaling a vector changes its distance to everything but not its angle to anything. Here **q** is a query and **d1**, **d2** are two documents. **d2** points the same way as **q** but is ten times longer (in real systems, longer documents or unnormalized models can produce longer vectors).

```python
q = [1.0, 2.0, 0.0]
d1 = [2.0, 1.0, 1.0]        # a different direction, similar length
d2 = [10.0, 20.0, 0.0]      # the same direction as q, 10x longer

for name, d in [("d1", d1), ("d2", d2)]:
    print(f"{name}: distance {distance(q, d):6.3f}   cosine {cosine_similarity(q, d):.3f}")
```

Expected output:

```text
d1: distance  1.732   cosine 0.730
d2: distance 20.125   cosine 1.000
```

By distance, **d1** is the better match; by cosine, **d2** is a perfect match. Which is right depends on whether length carries meaning for your data. For text embeddings it usually does not, which is why cosine similarity is the default.

### Step 4: toy word vectors

Real embeddings are learned (Part 9), but a hand-made example shows the idea. Each word below gets four made-up coordinates: (royal, female, animal, young).

```python
words = {
    "king":   [0.95, 0.05, 0.00, 0.30],
    "queen":  [0.95, 0.95, 0.00, 0.30],
    "man":    [0.10, 0.05, 0.00, 0.30],
    "woman":  [0.10, 0.95, 0.00, 0.30],
    "prince": [0.85, 0.05, 0.00, 0.90],
    "kitten": [0.00, 0.50, 0.95, 0.95],
}


def most_similar(vec, exclude=()):
    scores = {w: cosine_similarity(vec, v) for w, v in words.items() if w not in exclude}
    return sorted(scores.items(), key=lambda kv: -kv[1])


for w, s in most_similar(words["king"], exclude={"king"})[:3]:
    print(f"near king: {w:7s} {s:.3f}")

# The famous analogy: king - man + woman lands near queen.
target = add(add(words["king"], scale(-1, words["man"])), words["woman"])
print("king - man + woman ->", most_similar(target, exclude={"king", "man", "woman"})[0][0])
```

Expected output:

```text
near king: prince  0.874
near king: queen   0.757
near king: man     0.587
king - man + woman -> queen
```

The last line shows the arithmetic king − man + woman landing on queen. In this toy, "man → woman" is the same displacement as "king → queen" by construction. In learned word vectors such displacements are only approximately shared, a property reported by [Mikolov et al. (2013)](#references).

### Step 5: a linear classifier is a dot product

With **w** = (1, 1) and b = −1, the boundary is the line x₁ + x₂ = 1.

```python
w, bias = [1.0, 1.0], -1.0
points = [[0.0, 0.0], [2.0, 0.5], [0.5, 0.5], [-1.0, 3.0]]
for p in points:
    score = dot(w, p) + bias
    print(p, f"score {score:+.1f} ->", "positive" if score > 0 else "negative")

p, r = [1.0, 0.0], [0.0, 1.0]                     # two points on the boundary
print("w . (p - r) =", dot(w, add(p, scale(-1, r))))
```

Expected output:

```text
[0.0, 0.0] score -1.0 -> negative
[2.0, 0.5] score +1.5 -> positive
[0.5, 0.5] score +0.0 -> negative
[-1.0, 3.0] score +1.0 -> positive
w . (p - r) = 0.0
```

The last line confirms that **w** is orthogonal to the boundary. The point (0.5, 0.5) lies exactly on the boundary, so its score is 0 and our "score > 0" rule calls it negative; real code must pick a convention for ties.

## Use it

NumPy arrays do all of this in compiled code. `+` and `*` work componentwise, `@` (or `np.dot`) is the dot product, and `np.linalg.norm` is the length.

```python
import numpy as np

a_np, b_np = np.array([3.0, 4.0]), np.array([4.0, 3.0])
print(a_np + b_np, 2 * a_np, a_np * b_np)          # note: * is componentwise, not the dot product
print("dot:", a_np @ b_np, " norm:", np.linalg.norm(a_np), " distance:", round(float(np.linalg.norm(a_np - b_np)), 3))
print("matches scratch:", a_np @ b_np == dot(a, b), np.isclose(np.linalg.norm(a_np), norm(a)))
```

Expected output:

```text
[7. 7.] [6. 8.] [12. 12.]
dot: 24.0  norm: 5.0  distance: 1.414
matches scratch: True True
```

The real gain comes when you compare one query against many vectors at once. Stack the vectors as rows of a matrix, normalize each row, and one matrix-vector product gives every cosine similarity. scikit-learn's `cosine_similarity` does the same thing.

```python
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

rng = np.random.default_rng(0)
docs = rng.normal(size=(10_000, 384))           # 10,000 fake 384-dimensional embeddings
query = rng.normal(size=384)

unit_docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
scores = unit_docs @ (query / np.linalg.norm(query))
top3 = np.argsort(-scores)[:3]

loop_scores = [cosine_similarity(list(docs[i]), list(query)) for i in top3]
print("vectorized == loop:", np.allclose(scores[top3], loop_scores))
print("vectorized == sklearn:", np.allclose(scores, sk_cosine(docs, query[None, :]).ravel()))
```

Expected output:

```text
vectorized == loop: True
vectorized == sklearn: True
```

On a laptop the vectorized version scores all 10,000 documents in a few milliseconds; the pure-Python loop would take on the order of a second. [Part 13](../../13-llm-and-agent-engineering/README.md) builds retrieval systems on exactly this operation.

## Common mistakes

- **Using `*` for the dot product.** On NumPy arrays `a * b` multiplies componentwise and returns a vector. The dot product is `a @ b` or `np.dot(a, b)`.
- **Comparing raw distances between vectors of different lengths.** As Step 3 showed, a long vector in the right direction can be "far". Normalize first, or use cosine similarity, unless length is meaningful.
- **Cosine similarity of a zero vector.** It divides by zero. Real pipelines hit this with empty documents or all-zero feature rows; check for it.
- **Mixing units.** Distance between (area in m², bedrooms) is dominated by the area, because its numbers are hundreds of times bigger. Standardize features before using distances ([5.5 Feature engineering](../../05-data-science/05-feature-engineering/README.md)).
- **Forgetting the square root, or adding it.** ‖**x**‖² = **x** · **x** has no root; many formulas (and losses) use the squared norm on purpose because it is easier to differentiate.

## Summary

- A vector in ℝⁿ is a list of n numbers, pictured as an arrow; you add vectors componentwise and scale them by multiplying every component.
- Length is ‖**x**‖ = √(Σ xᵢ²); distance is ‖**x** − **y**‖; **x**/‖**x**‖ is the unit vector in the direction of **x**.
- The dot product **x** · **y** = Σ xᵢyᵢ equals ‖**x**‖‖**y**‖ cos θ (from the law of cosines); it is zero exactly for orthogonal vectors.
- Cosine similarity compares direction only and is the standard way to compare embeddings; for unit vectors, ‖**x** − **y**‖² = 2 − 2 cos θ.
- A neuron or linear classifier computes **w** · **x** + b; **w** is orthogonal to its decision boundary.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 2.1, 3.1–3.4.
- Crowe, M. J. (1967). *A History of Vector Analysis*. University of Notre Dame Press (Dover reprint 1994).
- Strang, G. (2016). *Introduction to Linear Algebra*, 5th ed. Wellesley-Cambridge Press. Chapter 1.
- Mikolov, T., Yih, W., Zweig, G. (2013). Linguistic regularities in continuous space word representations. *Proceedings of NAACL-HLT 2013*, 746–751. https://aclanthology.org/N13-1090
