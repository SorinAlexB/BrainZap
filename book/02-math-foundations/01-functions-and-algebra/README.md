# 2.1 Functions, algebra, and notation

> Track: **Core** · Time: ~60 min · Prerequisites: [0.4 Python basics](../../00-start-here/04-python-basics/README.md)
>
> You will be able to: read the notation in an ML paper's method section (f: ℝⁿ → ℝ, Σ, Π, argmin, ∈), manipulate powers, exponentials and logarithms, compose and invert functions, and turn each formula into Python.

**Origin.** John Napier published the first table of logarithms in 1614, to turn multiplications into additions for astronomers ([Napier 1614](#references)). The capital sigma Σ for "sum" is due to Leonhard Euler, who used it in 1755 ([Cajori 1929](#references)).

## Why this matters

Here is the loss of logistic regression as it appears in papers and textbooks:

```text
L(θ) = −(1/n) Σᵢ₌₁ⁿ [ yᵢ ln σ(θᵀxᵢ) + (1 − yᵢ) ln(1 − σ(θᵀxᵢ)) ],     θ̂ = argmin_θ L(θ)
```

If any symbol in that line is a mystery, every later chapter is harder than it needs to be. Each piece is a small idea from this chapter (θᵀxᵢ is a dot product, defined in [2.2](../02-vectors/README.md)): a function σ, a composition σ(θᵀxᵢ), a logarithm, a sum Σ, and argmin. One of them also hides a practical trap. The likelihood of a dataset is a *product* of many probabilities, and that product underflows to 0.0 in floating point after a few hundred factors. Taking a logarithm turns the product into a sum and the problem disappears. That trick is used by almost every model you will train.

## Intuition

A function is a rule that takes an input and gives back exactly one output. You can picture it as a machine, or as a table:

| x | f(x) = 2x + 1 |
| --- | --- |
| 0 | 1 |
| 1 | 3 |
| 2 | 5 |
| 3 | 7 |

Machines can be chained. Feed x into f, then feed the result into g. That chain is called **composition**, and a neural network is exactly this: a long chain of simple functions.

```mermaid
flowchart LR
    x["x"] --> f["f: multiply by 2, add 1"] --> g["g: square"] --> y["g(f(x))"]
```

For x = 3 the chain gives f(3) = 7 and then g(7) = 49. Swap the order and you get f(g(3)) = f(9) = 19. Order matters.

Some machines can be run backwards. If f(x) = 2x + 1 gave you 7, you can recover x = (7 − 1)/2 = 3. That backwards machine is the **inverse** f⁻¹. Squaring cannot be run backwards on all numbers: both 3 and −3 give 9, so from 9 alone you cannot tell which went in.

## The idea, precisely

### Sets: the symbols around functions

| Symbol | Read as | Example |
| --- | --- | --- |
| ℝ | the real numbers | 3, −0.5, π |
| ℕ, ℤ | natural numbers {0, 1, 2, ...} (some authors start at 1), integers {..., −1, 0, 1, ...} | |
| ℝⁿ | lists (vectors) of n real numbers | (1.5, −2) ∈ ℝ² |
| x ∈ A | x is an element of A | 3 ∈ ℤ |
| A ⊆ B | every element of A is in B | ℤ ⊆ ℝ |
| {x ∈ ℝ : x > 0} | the set of real x such that x > 0 | the positive reals |
| [a, b], (a, b) | closed interval (ends included), open interval (ends excluded) | σ(z) ∈ (0, 1) |
| A × B | all pairs (a, b) with a ∈ A, b ∈ B | ℝ × ℝ = ℝ² |

### Functions

A function **f: A → B** assigns to every element x of the set A (the **domain**) exactly one element f(x) of the set B (the **codomain**). The set of values f actually takes is the **range** (or image).

- f(x) = x² as a function ℝ → ℝ has range [0, ∞): no input gives a negative output.
- ln: (0, ∞) → ℝ. Its domain excludes 0 and negatives, which is why `math.log(0)` raises an error.
- A regression model that reads 8 features and predicts one number is a function f: ℝ⁸ → ℝ. A classifier over 10 classes that returns probabilities is a function ℝ⁸ → [0, 1]¹⁰.

### Composition

```text
(g ∘ f)(x) = g(f(x))        read "g after f": apply f first, then g
```

The domain matters: g ∘ f only makes sense where f's outputs are valid inputs for g. Composition is not commutative in general: with f(x) = 2x + 1 and g(x) = x², (g ∘ f)(x) = (2x + 1)² while (f ∘ g)(x) = 2x² + 1.

### Inverse functions

f⁻¹ is the function that undoes f: f⁻¹(y) = x exactly when f(x) = y. An inverse exists only if f is **one-to-one** (no two inputs share an output). To find it by algebra, write y = f(x) and solve for x:

```text
y = 2x + 1   →   y − 1 = 2x   →   x = (y − 1)/2,   so f⁻¹(y) = (y − 1)/2.
```

A function that is not one-to-one can often be made so by shrinking its domain: x² on [0, ∞) has the inverse √y. Warning: f⁻¹(y) is not 1/f(y). The exponent −1 here means "inverse function", not "reciprocal".

### Linear and affine functions

A function f is **linear** if, for all inputs x, y and numbers c,

```text
f(x + y) = f(x) + f(y)     and     f(c·x) = c·f(x).
```

On numbers, the linear functions are exactly f(x) = a·x. A function f(x) = a·x + b with b ≠ 0 is **affine**: a line with slope a and intercept b, but not linear, since f(0) = b ≠ 0 and linear functions always send 0 to 0. Machine learning often says "linear model" for the affine model w·x + b. Chapter [2.3](../03-matrices-and-linear-maps/README.md) generalizes linear functions to vectors, where they become matrices.

### Powers, exponentials, logarithms

For a > 0 and any real m, n:

```text
aᵐ · aⁿ = aᵐ⁺ⁿ        (aᵐ)ⁿ = aᵐⁿ        a⁰ = 1        a⁻ⁿ = 1/aⁿ        a^(1/2) = √a
```

The **logarithm** base b (with b > 0, b ≠ 1) answers "which power of b gives y?":

```text
log_b(y) = x    exactly when    bˣ = y         (defined only for y > 0)
```

Every log rule is an exponent rule read backwards. Let x = bᵘ and y = bᵛ, so u = log_b x and v = log_b y. Then:

```text
x·y = bᵘ·bᵛ = bᵘ⁺ᵛ        →   log_b(x·y) = log_b x + log_b y
x/y = bᵘ⁻ᵛ                 →   log_b(x/y) = log_b x − log_b y
xᵏ  = (bᵘ)ᵏ = bᵏᵘ          →   log_b(xᵏ)  = k · log_b x
```

There is no rule for log(x + y). And log_b(x) = ln(x)/ln(b) converts any base to the natural log ln = log_e, where e ≈ 2.718281828. ML uses e because the derivative of eˣ is eˣ itself ([2.9](../09-derivatives/README.md)); when a paper writes "log" without a base, it almost always means ln.

Two facts about ln do a lot of work in ML:

1. **It turns products into sums.** ln(p₁·p₂·…·pₙ) = ln p₁ + … + ln pₙ.
2. **It is strictly increasing.** If a < b then ln a < ln b. So for a positive function f, the x that maximizes f also maximizes ln f. Maximizing a likelihood and maximizing a log-likelihood give the same answer.

### A worked inversion: the sigmoid and the logit

The **sigmoid** (or logistic function) squashes any real number into (0, 1), so it can be read as a probability:

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

At z = 0, e⁰ = 1, so σ(0) = 1/2. As z → +∞, e⁻ᶻ → 0 and σ(z) → 1. As z → −∞, e⁻ᶻ grows without bound and σ(z) → 0. Since σ is increasing, it has an inverse. Solve p = σ(z) for z, one step at a time:

```text
p = 1 / (1 + e⁻ᶻ)
p·(1 + e⁻ᶻ) = 1                  multiply both sides by (1 + e⁻ᶻ)
p·e⁻ᶻ = 1 − p                    subtract p
e⁻ᶻ = (1 − p)/p                  divide by p   (p > 0)
−z = ln((1 − p)/p)               take ln of both sides   (needs 0 < p < 1)
z = ln(p/(1 − p))                multiply by −1 and use −ln(a) = ln(1/a)
```

That inverse is the **logit**, logit(p) = ln(p/(1 − p)). The ratio p/(1 − p) is the odds, so the logit is the "log-odds". Logistic regression models the log-odds as an affine function of the features, which is where the "logits" output by every classifier get their name.

### Σ and Π

```text
Σᵢ₌₁ⁿ xᵢ = x₁ + x₂ + … + xₙ          Πᵢ₌₁ⁿ xᵢ = x₁ · x₂ · … · xₙ
```

The index i is a dummy: Σᵢ xᵢ and Σⱼ xⱼ mean the same thing. An empty sum is 0 and an empty product is 1. Three rules follow from rearranging the terms of a finite sum:

```text
Σᵢ c·xᵢ = c · Σᵢ xᵢ                  a constant factor comes out
Σᵢ (xᵢ + yᵢ) = Σᵢ xᵢ + Σᵢ yᵢ          a sum splits
Σᵢ₌₁ⁿ c = n·c                          adding the same number n times
```

The **mean** is x̄ = (1/n) Σᵢ xᵢ. Using the rules, the deviations from the mean always sum to zero: Σᵢ (xᵢ − x̄) = Σᵢ xᵢ − n·x̄ = n·x̄ − n·x̄ = 0.

A classic closed form: write S = 1 + 2 + … + n forwards and backwards and add the two lines term by term.

```text
 S =   1    +   2     + … +   n
 S =   n    + (n − 1) + … +   1
2S = (n+1)  + (n + 1) + … + (n + 1)   = n(n + 1)      →   Σᵢ₌₁ⁿ i = n(n + 1)/2
```

### min, max, argmin, argmax

min over x of f(x) is the smallest *value* f takes; **argmin** is the *input* where it is taken. For f(x) = (x − 3)² + 1, the minimum value is 1 and argmin f = 3. Training a model is an argmin: θ̂ = argmin_θ L(θ) is "the parameters with the lowest loss". The hat on θ̂ marks an estimate computed from data.

### Solving a quadratic

Many derivations end in a·x² + b·x + c = 0 with a ≠ 0. Complete the square:

```text
x² + (b/a)·x = −c/a                                  divide by a, move c
x² + (b/a)·x + (b/2a)² = (b/2a)² − c/a               add (b/2a)² to both sides
(x + b/2a)² = (b² − 4ac) / (4a²)                     left side is a perfect square
x = (−b ± √(b² − 4ac)) / (2a)
```

The **discriminant** b² − 4ac decides the count of real roots: positive gives two, zero gives one, negative gives none.

### Greek letters you will meet

| Letter | Usual meaning in ML |
| --- | --- |
| θ (theta), w | model parameters (weights) |
| η (eta), α (alpha) | learning rate |
| λ (lambda) | regularization strength; also eigenvalues ([2.7](../07-eigenvalues-and-eigenvectors/README.md)) |
| μ (mu), σ (sigma) | mean and standard deviation; σ(·) is also the sigmoid |
| ε (epsilon) | a small positive number, or noise |
| Σ, Π (capital sigma, pi) | sum, product; Σ (as a matrix) is also a covariance matrix |

## Build it

The functions below are also in [`src/algebra_notation.py`](src/algebra_notation.py).

### Step 1: composition, and why order matters

```python
def compose(g, f):
    """Return g after f: x -> g(f(x))."""
    return lambda x: g(f(x))


def f(x):
    return 2 * x + 1


def g(x):
    return x ** 2


print("g(f(3)) =", compose(g, f)(3))
print("f(g(3)) =", compose(f, g)(3))
```

Expected output:

```text
g(f(3)) = 49
f(g(3)) = 19
```

### Step 2: inverting a function

When algebra gives the inverse, use it. When it does not, an increasing function can still be inverted numerically by **bisection**: keep an interval [lo, hi] with f(lo) ≤ y ≤ f(hi) and halve it, keeping the half that still brackets y. Each step halves the interval, so about 40 steps shrink a width of 100 below 10⁻¹⁰.

```python
def invert_increasing(f, y, lo, hi, tol=1e-12, max_iter=200):
    """Find x in [lo, hi] with f(x) = y for continuous, increasing f."""
    if not f(lo) <= y <= f(hi):
        raise ValueError("y must lie between f(lo) and f(hi)")
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        if f(mid) < y:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


f_inv = lambda y: (y - 1) / 2                     # the algebraic inverse of f
print("algebra:  ", f_inv(7))
print("bisection:", round(invert_increasing(f, 7, -100, 100), 9))

# x**3 + x is increasing, but solving y = x**3 + x for x by hand is unpleasant.
h = lambda x: x ** 3 + x
x = invert_increasing(h, 10, 0, 10)
print(f"x = {x:.9f}, h(x) = {h(x):.9f}")
```

Expected output:

```text
algebra:   3.0
bisection: 3.0
x = 2.000000000, h(x) = 10.000000000
```

The bisection found x = 2, and indeed 2³ + 2 = 10.

### Step 3: the sigmoid and the logit

The textbook formula 1/(1 + e⁻ᶻ) breaks for very negative z: e⁻ᶻ = e¹⁰⁰⁰ is far beyond the largest float (about 1.8 × 10³⁰⁸), so `math.exp` raises `OverflowError`. Multiply top and bottom by eᶻ to get the equivalent eᶻ/(1 + eᶻ), which is safe when z < 0. This kind of rewrite is the subject of [2.17 Numerical stability](../17-numerical-stability/README.md).

```python
import math


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)              # z < 0, so this is at most 1
    return ez / (1.0 + ez)


def logit(p):
    return math.log(p / (1.0 - p))


for z in [-1000, -2, 0, 2, 1000]:
    print(f"sigmoid({z}) = {sigmoid(z):.6f}")

try:
    1.0 / (1.0 + math.exp(1000))  # the naive formula at z = -1000
except OverflowError as e:
    print("naive formula:", e)

for p in [0.1, 0.5, 0.9]:
    print(f"logit({p}) = {logit(p):+.6f}, sigmoid(logit({p})) = {sigmoid(logit(p)):.6f}")
```

Expected output:

```text
sigmoid(-1000) = 0.000000
sigmoid(-2) = 0.119203
sigmoid(0) = 0.500000
sigmoid(2) = 0.880797
sigmoid(1000) = 1.000000
naive formula: math range error
logit(0.1) = -2.197225, sigmoid(logit(0.1)) = 0.100000
logit(0.5) = +0.000000, sigmoid(logit(0.5)) = 0.500000
logit(0.9) = +2.197225, sigmoid(logit(0.9)) = 0.900000
```

Note the symmetry: σ(−2) + σ(2) = 1 and logit(0.1) = −logit(0.9). Both follow from σ(−z) = 1 − σ(z), which you prove in the exercises.

### Step 4: Σ and Π in code

A sum over i = start, ..., stop is a loop with an accumulator that starts at 0; a product starts at 1.

```python
def summation(term, start, stop):
    total = 0.0
    for i in range(start, stop + 1):
        total += term(i)
    return total


def product(term, start, stop):
    total = 1.0
    for i in range(start, stop + 1):
        total *= term(i)
    return total


n = 100
print("sum of 1..100:", summation(lambda i: i, 1, n), " formula:", n * (n + 1) / 2)
print("5! as a product:", product(lambda i: i, 1, 5))
print("empty sum:", summation(lambda i: i, 1, 0), " empty product:", product(lambda i: i, 1, 0))

xs = [2.0, 4.0, 9.0]
xbar = summation(lambda i: xs[i], 0, len(xs) - 1) / len(xs)
print("mean:", xbar, " sum of deviations:", sum(x - xbar for x in xs))
```

Expected output:

```text
sum of 1..100: 5050.0  formula: 5050.0
5! as a product: 120.0
empty sum: 0.0  empty product: 1.0
mean: 5.0  sum of deviations: 0.0
```

Code indexes from 0 while most math indexes from 1. Σᵢ₌₁ⁿ xᵢ becomes either `for i in range(1, n + 1): ... xs[i - 1]` or `for i in range(n): ... xs[i]`. Mixing the two (`range(n)` with `xs[i - 1]`) is the classic off-by-one bug: at i = 0 it reads `xs[-1]`, the last element.

### Step 5: why models use log-likelihoods

Suppose a model gives each of 400 independent observations a probability of 0.1. The likelihood is 0.1⁴⁰⁰ = 10⁻⁴⁰⁰, smaller than the smallest positive float (about 5 × 10⁻³²⁴), so the product rounds to exactly 0.0. Every model would then look equally bad. The log-likelihood is a perfectly ordinary number.

```python
probs = [0.1] * 400

likelihood = product(lambda i: probs[i], 0, len(probs) - 1)
log_lik = sum(math.log(p) for p in probs)

print("product of probabilities:", likelihood)
print("sum of log-probabilities:", round(log_lik, 4))
print("400 * ln(0.1)           :", round(400 * math.log(0.1), 4))
```

Expected output:

```text
product of probabilities: 0.0
sum of log-probabilities: -921.034
400 * ln(0.1)           : -921.034
```

### Step 6: the quadratic formula

```python
def solve_quadratic(a, b, c):
    disc = b * b - 4 * a * c
    if disc < 0:
        return ()
    if disc == 0:
        return (-b / (2 * a),)
    r = math.sqrt(disc)
    return tuple(sorted(((-b - r) / (2 * a), (-b + r) / (2 * a))))


print(solve_quadratic(1, -5, 6))    # x^2 - 5x + 6 = (x - 2)(x - 3)
print(solve_quadratic(1, -2, 1))    # (x - 1)^2
print(solve_quadratic(1, 0, 1))     # x^2 + 1 has no real roots
```

Expected output:

```text
(2.0, 3.0)
(1.0,)
()
```

## Use it

NumPy applies functions to whole arrays at once, and SciPy ships a stable sigmoid (`expit`) and logit. Compare them with the versions above.

```python
import numpy as np
from scipy.special import expit, logit as sp_logit

z = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])
ours = np.array([sigmoid(v) for v in z])
print("expit matches ours:", np.allclose(expit(z), ours))
print("logit matches ours:", np.allclose(sp_logit([0.1, 0.5, 0.9]), [logit(p) for p in [0.1, 0.5, 0.9]]))

x = np.arange(1, 101)
print("np.sum:", x.sum(), " np.prod of 1..5:", np.prod(np.arange(1, 6)))

grid = np.linspace(0, 6, 601)                  # 0.00, 0.01, ..., 6.00
values = (grid - 3) ** 2 + 1
i = np.argmin(values)                          # index of the smallest value
print(f"min value {values[i]:.2f} at argmin x = {grid[i]:.2f}")

print("roots of x^2 - 5x + 6:", np.sort(np.roots([1, -5, 6])))
print("log base 2 of 1024:", math.log(1024, 2), np.log2(1024))
```

Expected output:

```text
expit matches ours: True
logit matches ours: True
np.sum: 5050  np.prod of 1..5: 120
min value 1.00 at argmin x = 3.00
roots of x^2 - 5x + 6: [2. 3.]
log base 2 of 1024: 10.0 10.0
```

Notice `np.argmin` returns an *index* into the array, which you then use to look up the input. A grid search like this is the crudest way to find an argmin; [2.15 Gradient descent](../15-gradient-descent/README.md) is the efficient one.

## Common mistakes

- **Inventing log rules.** ln(a + b) is not ln a + ln b, and ln(a)·ln(b) is not ln(ab). Only products, quotients and powers have rules. Check any rule you are unsure of with two numbers in Python.
- **Reading f⁻¹ as 1/f.** The inverse of f(x) = 2x + 1 is (y − 1)/2, not 1/(2x + 1). The notation is genuinely overloaded: sin⁻¹ means arcsin (an inverse function) while x⁻¹ means 1/x, so context decides.
- **Composition in the wrong order.** g ∘ f means f first. In code, `g(f(x))` reads inside out.
- **Operator precedence in Python.** `-2**2` is −4 because `**` binds tighter than unary minus; write `(-2)**2`. And `^` is bitwise XOR, not a power: `2^3` is 1.
- **Logs of zero.** A model that predicts probability exactly 0 for an event that happened gets ln 0 = −∞ loss. Libraries guard against this, for example by clipping probabilities to [ε, 1 − ε]; PyTorch's `BCELoss` clamps its log outputs at −100.

## Summary

- A function f: A → B gives one output in B for each input in A; the domain is where it is defined, the range is the values it actually takes.
- (g ∘ f)(x) = g(f(x)) applies f first; an inverse f⁻¹ exists only for one-to-one functions and is found by solving y = f(x) for x.
- Log rules are exponent rules read backwards: ln(xy) = ln x + ln y, ln(xᵏ) = k ln x, with no rule for ln(x + y).
- Because ln is increasing and turns products into sums, maximizing ln(likelihood) gives the same answer as maximizing the likelihood, without underflow.
- σ(z) = 1/(1 + e⁻ᶻ) and its inverse logit(p) = ln(p/(1 − p)) connect scores and probabilities.
- Σ is a loop with an accumulator starting at 0, Π one starting at 1; argmin returns where the minimum is, not its value.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Napier, J. (1614). *Mirifici Logarithmorum Canonis Descriptio*. Edinburgh.
- Cajori, F. (1929). *A History of Mathematical Notations*, Vol. II. Open Court. Section on the symbol Σ for summation.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Chapter 1 and the notation table at the front of the book.
- Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*. MIT Press. "Notation" section and Section 3.10 (the logistic sigmoid). https://www.deeplearningbook.org
