# 3.4 Expectation, variance, covariance

> Track: **Core** · Time: ~75 min · Prerequisites: [3.3 Random variables and distributions](../03-random-variables/README.md), [2.3 Matrices and linear maps](../../02-math-foundations/03-matrices-and-linear-maps/README.md), [1.7 Floating point and numerical precision](../../01-cs-foundations/07-floating-point/README.md)
>
> You will be able to: compute expectations, variances, covariances and correlations exactly and from data, prove and use linearity of expectation, build a covariance matrix from scratch and explain why it is positive semidefinite, and choose between dividing by n and n − 1.

**Origin.** Christiaan Huygens introduced the expected value of a game in his 1657 treatise *De ratiociniis in ludo aleae*, the first printed book on probability. The correlation coefficient in its modern product-moment form is due to Karl Pearson ([Pearson 1896](#references)), building on Francis Galton's work on heredity.

## Why this matters

Almost every loss function is an expectation: mean squared error is E[(Y − ŷ)²], cross-entropy is E[−log p(Y)]. Stochastic gradient descent works because the average gradient on a random mini-batch has the same expectation as the full gradient. Feature scaling divides by a standard deviation. PCA (chapter [6.15](../../06-classical-ml/15-pca/README.md)) is an eigendecomposition of a covariance matrix. Batch normalisation computes a mean and variance on every forward pass, and computing them the naive way can lose every significant digit. These four numbers (mean, variance, covariance, correlation) are the summaries you will compute more than any others.

## Intuition

A fair die pays out its face value. Over many rolls the average payout settles near (1 + 2 + 3 + 4 + 5 + 6)/6 = 3.5. That long-run average is the *expectation*. It need not be a possible value: no face shows 3.5. Picture the PMF as weights on a ruler; the expectation is the balance point.

The *variance* measures spread around the balance point: the average squared distance from it. The *covariance* of two quantities measures whether they move together. If the first die is high, the total of two dice tends to be high, so their covariance is positive. If one is high exactly when the other is low, it is negative.

## The idea, precisely

**Expectation.** For a discrete random variable with PMF p, and a continuous one with density f,

```text
E[X] = Σ_x x p(x)              E[X] = ∫ x f(x) dx
```

(when the sum or integral converges absolutely; the Cauchy distribution in chapter [3.7](../07-lln-and-clt/README.md) has no expectation). The expectation of a function of X does not need the distribution of g(X); weight g(x) by the probabilities of x (the "law of the unconscious statistician", LOTUS):

```text
E[g(X)] = Σ_x g(x) p(x)
```

**Linearity.** For any random variables X, Y on the same space and constants a, b:

```text
E[aX + bY] = a E[X] + b E[Y]
```

Proof for the discrete case: E[aX + bY] = Σ_ω (aX(ω) + bY(ω)) P(ω) = a Σ_ω X(ω) P(ω) + b Σ_ω Y(ω) P(ω). No independence is needed. This is why the expected number of matching pairs among 23 birthdays is simply C(23, 2)/365 ≈ 0.69, even though the pairs are dependent.

**Products.** If X and Y are independent, E[XY] = E[X] E[Y]: the joint PMF factorises, so the double sum factorises. Without independence this fails.

**Variance and standard deviation.** With μ = E[X],

```text
Var[X] = E[(X − μ)²] = E[X²] − μ²,       sd[X] = sqrt(Var[X])
```

The second form follows by expanding the square and using linearity: E[X² − 2μX + μ²] = E[X²] − 2μ·μ + μ². The standard deviation is in the same units as X. Shifting does not change spread and scaling multiplies it: Var[aX + b] = a² Var[X].

**Covariance and correlation.** For two random variables,

```text
Cov[X, Y]  = E[(X − μx)(Y − μy)] = E[XY] − μx μy
Corr[X, Y] = Cov[X, Y] / (sd[X] sd[Y])        always in [−1, 1]
```

Cov[X, X] = Var[X]. Independence gives Cov = 0 (from E[XY] = E[X]E[Y]), but **zero covariance does not imply independence**: covariance only measures *linear* association. The variance of a sum picks up the covariance:

```text
Var[X + Y] = Var[X] + Var[Y] + 2 Cov[X, Y]
```

so variances add only for uncorrelated variables. The bound |Corr| ≤ 1 is the Cauchy–Schwarz inequality applied to X − μx and Y − μy; |Corr| = 1 exactly when Y = aX + b.

**Random vectors.** For a random vector x = (X1, ..., Xd), the mean vector is μ = E[x] (component-wise) and the *covariance matrix* is the d × d matrix

```text
Σ = E[(x − μ)(x − μ)ᵀ],        Σij = Cov[Xi, Xj]
```

It is symmetric, has variances on its diagonal, and is **positive semidefinite**: for any fixed vector v, vᵀΣv = E[(vᵀ(x − μ))²] = Var[vᵀx] ≥ 0. So all its eigenvalues are ≥ 0. Under a linear map y = Ax + b, linearity gives E[y] = Aμ + b and

```text
Cov[Ax + b] = A Σ Aᵀ
```

This identity drives the next chapter on the multivariate Gaussian.

**From data.** Given n observations as the rows of an n × d matrix X, the sample mean is x̄ = (1/n) Σ xi and the sample covariance is

```text
S = (1 / (n − 1)) Σ (xi − x̄)(xi − x̄)ᵀ = Xcᵀ Xc / (n − 1),     Xc = X with x̄ subtracted from every row
```

Why n − 1 (Bessel's correction)? For one variable with variance σ², the deviations from x̄ are on average smaller than deviations from the unknown μ, because x̄ is fitted to the same data. Precisely, Σ (xi − x̄)² = Σ (xi − μ)² − n(x̄ − μ)², and taking expectations, with E[(xi − μ)²] = σ² and Var[x̄] = σ²/n (independent observations),

```text
E[ Σ (xi − x̄)² ] = nσ² − n · σ²/n = (n − 1) σ²
```

Dividing by n − 1 gives an unbiased estimate; dividing by n underestimates σ² by the factor (n − 1)/n. Deisenroth et al. (Section 6.4.2) define the empirical covariance with 1/N, the maximum-likelihood choice (chapter [3.9](../09-mle-and-map/README.md)); NumPy's `np.cov` and pandas use n − 1 by default, while `np.var` and `np.std` use n. Know which one you are calling.

### More views of variance and covariance

**Variance from pairwise differences.** Variance does not need a mean to be defined. For N values x₁, …, x_N, with the 1/N convention,

```text
Var = (1 / (2N²)) Σᵢ Σⱼ (xᵢ − xⱼ)².
```

Expand (xᵢ − xⱼ)² = xᵢ² − 2xᵢxⱼ + xⱼ² and sum over all N² pairs: Σᵢⱼ xᵢ² = N Σxᵢ², the same for xⱼ², and Σᵢⱼ xᵢxⱼ = (Σxᵢ)². So the double sum is 2N Σxᵢ² − 2(Σxᵢ)², and dividing by 2N² gives (1/N)Σxᵢ² − ((1/N)Σxᵢ)², which is E[X²] − E[X]². Variance is half the average squared distance between two draws.

**Covariance as an inner product.** Consider zero-mean random variables with finite variance, and set ⟨X, Y⟩ = Cov[X, Y] = E[XY]. This is symmetric, linear in each argument and satisfies ⟨X, X⟩ = Var[X] ≥ 0, with equality only if X = 0 with probability 1 (random variables equal almost surely are identified). So it is an inner product in the sense of [2.6](../../02-math-foundations/06-norms-inner-products-projections/README.md), and every geometric fact from that chapter has a statistical reading:

| Geometry | Statistics |
| --- | --- |
| length ‖X‖ = √⟨X, X⟩ | standard deviation sd[X] |
| cos of the angle between X and Y | correlation Corr[X, Y] |
| Cauchy–Schwarz \|⟨X, Y⟩\| ≤ ‖X‖‖Y‖ | \|Corr\| ≤ 1 |
| orthogonal: ⟨X, Y⟩ = 0 | uncorrelated |
| ‖X + Y‖² = ‖X‖² + ‖Y‖² + 2⟨X, Y⟩ (law of cosines) | Var[X + Y] = Var[X] + Var[Y] + 2 Cov[X, Y] |
| Pythagoras for orthogonal vectors | variances add for uncorrelated variables |

For data this is literal: centre two columns of a data matrix to get two vectors in ℝⁿ; their sample correlation is the cosine of the angle between them (Step 8).

**Cross-covariance under a linear map.** For a random vector x with mean μ and covariance Σ, and y = Ax + b, we have y − E[y] = A(x − μ), so

```text
Cov[x, y] = E[(x − μ)(y − E[y])ᵀ] = E[(x − μ)(x − μ)ᵀ] Aᵀ = Σ Aᵀ.
```

Together with Cov[y] = AΣAᵀ it gives the joint covariance of (x, y), which is the block matrix used when conditioning Gaussians ([3.6](../06-multivariate-gaussian/README.md)).

**The law of total variance.** If Z is another random variable, then

```text
Var[X] = E[ Var[X | Z] ] + Var[ E[X | Z] ].
```

*Proof.* By the tower rule E[X] = E[E[X | Z]] and E[X²] = E[E[X² | Z]] = E[Var[X | Z] + E[X | Z]²]. So Var[X] = E[X²] − E[X]² = E[Var[X | Z]] + (E[E[X | Z]²] − (E[E[X | Z]])²), and the bracket is Var[E[X | Z]]. ∎ The first term is the average **within-group** variance, the second the variance **between** group means. It is the identity behind ANOVA, behind the variance of a mixture of distributions ([3.6](../06-multivariate-gaussian/README.md)), and behind the bias–variance decomposition ([6.3](../../06-classical-ml/03-bias-variance-and-overfitting/README.md)).

## Build it

The functions live in [`src/expectation_moments.py`](src/expectation_moments.py).

### Step 1: expectation and variance of a die, exactly

```python
from fractions import Fraction
import itertools

die = {k: Fraction(1, 6) for k in range(1, 7)}


def expectation(pmf, g=None):
    g = g or (lambda x: x)
    return sum(g(x) * p for x, p in pmf.items())


def variance(pmf):
    mu = expectation(pmf)
    return expectation(pmf, lambda x: (x - mu) ** 2)


mu = expectation(die)
print("E[X]          =", mu)
print("E[X^2]        =", expectation(die, lambda x: x * x))
print("Var by def    =", variance(die))
print("E[X^2] - mu^2 =", expectation(die, lambda x: x * x) - mu ** 2)
print("E[1/X]        =", expectation(die, lambda x: Fraction(1, x)), " but 1/E[X] =", 1 / mu)
```

Expected output:

```text
E[X]          = 7/2
E[X^2]        = 91/6
Var by def    = 35/12
E[X^2] - mu^2 = 35/12
E[1/X]        = 49/120  but 1/E[X] = 2/7
```

The last line is a trap worth seeing once: E[g(X)] ≠ g(E[X]) unless g is linear. 49/120 ≈ 0.408 is larger than 2/7 ≈ 0.286 because 1/x is convex (Jensen's inequality: E[g(X)] ≥ g(E[X]) for convex g).

### Step 2: covariance of dependent variables

Let X be the first die and S = X + Y the total of two dice. Linearity gives E[S] = 7 without any work. Covariance needs the joint PMF.

```python
def covariance_joint(joint):
    mx = sum(x * p for (x, _), p in joint.items())
    my = sum(y * p for (_, y), p in joint.items())
    return sum((x - mx) * (y - my) * p for (x, y), p in joint.items())


two = list(itertools.product(range(1, 7), repeat=2))
joint_xs = {}
for w in two:
    key = (w[0], w[0] + w[1])
    joint_xs[key] = joint_xs.get(key, 0) + Fraction(1, 36)

cov_xs = covariance_joint(joint_xs)
var_s = Fraction(35, 12) * 2                       # Var[X + Y] = Var X + Var Y, independent dice
corr = float(cov_xs) / (float(Fraction(35, 12)) * float(var_s)) ** 0.5
print("Cov[X, S]  =", cov_xs)
print("Var[S]     =", var_s)
print(f"Corr[X, S] = {corr:.4f}  (1/sqrt(2) = {2 ** -0.5:.4f})")
```

Expected output:

```text
Cov[X, S]  = 35/12
Var[S]     = 35/6
Corr[X, S] = 0.7071  (1/sqrt(2) = 0.7071)
```

Cov[X, X + Y] = Var[X] + Cov[X, Y] = Var[X], because the two dice are independent. The correlation is 1/√2: half of the total's variance comes from X.

### Step 3: uncorrelated is not independent

Let X be −1, 0 or 1 with equal probability and Y = X². Y is a function of X, as dependent as it gets.

```python
joint_sq = {(x, x * x): Fraction(1, 3) for x in (-1, 0, 1)}
print("Cov[X, X^2] =", covariance_joint(joint_sq))
p_x0 = Fraction(1, 3)
p_y0 = Fraction(1, 3)
print("P(X=0, Y=0) =", joint_sq[(0, 0)], " but P(X=0) P(Y=0) =", p_x0 * p_y0)
```

Expected output:

```text
Cov[X, X^2] = 0
P(X=0, Y=0) = 1/3  but P(X=0) P(Y=0) = 1/9
```

Zero covariance, yet knowing X determines Y. Covariance and correlation see only straight-line relationships.

### Step 4: the covariance matrix from data

Use the iris measurements bundled with scikit-learn: 150 flowers, 4 measurements in centimetres.

```python
import numpy as np
from sklearn.datasets import load_iris


def mean_vector(X):
    return X.sum(axis=0) / X.shape[0]


def covariance_matrix(X, ddof=1):
    Xc = X - mean_vector(X)
    return Xc.T @ Xc / (X.shape[0] - ddof)


X = load_iris().data
S = covariance_matrix(X)
np.set_printoptions(precision=4, suppress=True)
print("means:", mean_vector(X))
print(S)
print("symmetric:", np.allclose(S, S.T))
print("eigenvalues:", np.linalg.eigvalsh(S))
```

Expected output:

```text
means: [5.8433 3.0573 3.758  1.1993]
[[ 0.6857 -0.0424  1.2743  0.5163]
 [-0.0424  0.19   -0.3297 -0.1216]
 [ 1.2743 -0.3297  3.1163  1.2956]
 [ 0.5163 -0.1216  1.2956  0.581 ]]
symmetric: True
eigenvalues: [0.0238 0.0782 0.2427 4.2282]
```

All eigenvalues are non-negative, as the proof vᵀSv = (sample variance of Xv) ≥ 0 requires. The large off-diagonal entry between petal length and petal width (columns 3 and 4) says they rise together. Covariance size depends on units; the unit-free strength is the correlation, 0.96 here (computed in Use it).

### Step 5: covariance under a linear map

Combine the four measurements into two new features with a 2 × 4 matrix A: a "size" score and a "petal minus sepal length" score. The formula A S Aᵀ predicts their covariance without recomputing anything.

```python
A = np.array([[0.25, 0.25, 0.25, 0.25],
              [-1.0, 0.0, 1.0, 0.0]])
Y = X @ A.T                                   # each row y = A x
print("direct:")
print(covariance_matrix(Y))
print("A S A^T:")
print(A @ S @ A.T)
v = np.array([1.0, -2.0, 0.5, 3.0])
print(f"v^T S v = {v @ S @ v:.4f}  = sample variance of X v = {np.var(X @ v, ddof=1):.4f}")
```

Expected output:

```text
direct:
[[0.6099 0.7307]
 [0.7307 1.2533]]
A S A^T:
[[0.6099 0.7307]
 [0.7307 1.2533]]
v^T S v = 18.0012  = sample variance of X v = 18.0012
```

### Step 6: why n − 1, by simulation

Draw many samples of size n = 5 from a normal distribution with variance 4, and average the two variance estimates.

```python
rng = np.random.default_rng(0)
samples = rng.normal(loc=10, scale=2, size=(200_000, 5))
dev2 = ((samples - samples.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
print(f"average of sum/n      = {np.mean(dev2 / 5):.4f}   theory (n-1)/n * 4 = {4 * 4 / 5:.4f}")
print(f"average of sum/(n-1)  = {np.mean(dev2 / 4):.4f}   theory 4")
```

Expected output:

```text
average of sum/n      = 3.2069   theory (n-1)/n * 4 = 3.2000
average of sum/(n-1)  = 4.0087   theory 4
```

### Step 7: a stable one-pass variance

The shortcut E[X²] − E[X]² is fine on paper and dangerous in floating point. When the mean is large compared with the spread, both terms are huge and nearly equal, and subtracting them cancels most of the significant digits ([1.7](../../01-cs-foundations/07-floating-point/README.md)). Welford's algorithm keeps a running mean and a running sum of squared deviations instead ([Welford 1962](#references)).

```python
def naive_variance(xs):
    n, s, s2 = 0, 0.0, 0.0
    for x in xs:
        n, s, s2 = n + 1, s + x, s2 + x * x
    return (s2 - s * s / n) / n


def welford(xs):
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return mean, m2 / n


data = 1e9 + rng.normal(0, 1, 100_000)        # timestamps-like: huge offset, unit spread
print(f"two-pass np.var : {np.var(data):.6f}")
print(f"Welford         : {welford(data)[1]:.6f}")
print(f"naive shortcut  : {naive_variance(data):.6f}")
```

Expected output:

```text
two-pass np.var : 0.997320
Welford         : 0.997320
naive shortcut  : 11576.279040
```

The shortcut is off by a factor of more than ten thousand. Each x² is about 10¹⁸, and a 64-bit float near 10¹⁸ is only spaced every 128 units, so the information about a spread of 1 is rounded away before the subtraction happens. On other data the same formula can even return a negative variance. Welford's update only ever works with deviations from the running mean, which are small.

### Step 8: pairwise variance, correlation as an angle, and total variance

```python
from expectation_moments import cov_inner, pairwise_variance, total_variance_decomposition

rs = np.random.default_rng(2)
xs = rs.normal(3.0, 2.0, size=500)
print("pairwise formula equals np.var:", np.isclose(pairwise_variance(xs), np.var(xs)))

ya = 0.6 * xs + rs.normal(size=500)
xc, yc = xs - xs.mean(), ya - ya.mean()
cosine = xc @ yc / (np.linalg.norm(xc) * np.linalg.norm(yc))
print(f"corr = {np.corrcoef(xs, ya)[0, 1]:.6f}   cosine of the centred vectors = {cosine:.6f}   angle = {np.degrees(np.arccos(cosine)):.1f} degrees")
print("cov as inner product / (N - 1) equals np.cov:", np.isclose(cov_inner(xs, ya), np.cov(xs, ya)[0, 1]))
print("law of cosines: Var[X + Y] =", round(np.var(xs + ya, ddof=1), 4), "=", round(np.var(xs, ddof=1) + np.var(ya, ddof=1) + 2 * cov_inner(xs, ya), 4))

# cross-covariance of x and y = A x + b is Sigma A^T
Sig = np.array([[2.0, 0.6, 0.0], [0.6, 1.0, 0.3], [0.0, 0.3, 1.5]])
A3 = np.array([[1.0, -1.0, 0.5], [0.0, 2.0, 1.0]])
xv = rs.multivariate_normal(np.zeros(3), Sig, size=400_000)
yv = xv @ A3.T + np.array([1.0, -2.0])
cross = (xv - xv.mean(0)).T @ (yv - yv.mean(0)) / len(xv)
print("empirical Cov[x, y] close to Sigma A^T:", np.allclose(cross, Sig @ A3.T, atol=0.02))

# law of total variance on a two-component mixture
w, mu_c, var_c = [0.3, 0.7], [-2.0, 1.5], [0.5, 2.0]
zc = rs.random(400_000) < w[0]
mix = np.where(zc, rs.normal(mu_c[0], np.sqrt(var_c[0]), 400_000), rs.normal(mu_c[1], np.sqrt(var_c[1]), 400_000))
within, between, total = total_variance_decomposition(w, mu_c, var_c)
print(f"within {within:.4f} + between {between:.4f} = total {total:.4f};  sampled variance {mix.var():.2f}")
```

Expected output:

```text
pairwise formula equals np.var: True
corr = 0.764803   cosine of the centred vectors = 0.764803   angle = 40.1 degrees
cov as inner product / (N - 1) equals np.cov: True
law of cosines: Var[X + Y] = 11.4569 = 11.4569
empirical Cov[x, y] close to Sigma A^T: True
within 1.5500 + between 2.5725 = total 4.1225;  sampled variance 4.13
```

## Use it

NumPy, pandas and SciPy compute all of these. The only real decision is the divisor.

```python
import pandas as pd
from scipy import stats

from expectation_moments import correlation_matrix

print("np.cov matches ours:      ", np.allclose(np.cov(X, rowvar=False), covariance_matrix(X)))
print("pandas .cov matches ours: ", np.allclose(pd.DataFrame(X).cov().to_numpy(), covariance_matrix(X)))
print("np.corrcoef matches ours: ", np.allclose(np.corrcoef(X, rowvar=False), correlation_matrix(X)))
r, _ = stats.pearsonr(X[:, 2], X[:, 3])
print(f"scipy pearsonr(petal length, petal width) = {r:.4f}, ours = {correlation_matrix(X)[2, 3]:.4f}")

x = X[:, 0]
print(f"np.var default ddof=0: {np.var(x):.5f}   ddof=1: {np.var(x, ddof=1):.5f}   "
      f"pandas default: {pd.Series(x).var():.5f}")

die_rv = stats.rv_discrete(values=(np.arange(1, 7), np.full(6, 1 / 6)))
print(f"scipy die: mean={die_rv.mean():.4f} var={die_rv.var():.4f} E[1/X]={die_rv.expect(lambda k: 1 / k):.4f}")
```

Expected output:

```text
np.cov matches ours:       True
pandas .cov matches ours:  True
np.corrcoef matches ours:  True
scipy pearsonr(petal length, petal width) = 0.9629, ours = 0.9629
np.var default ddof=0: 0.68112   ddof=1: 0.68569   pandas default: 0.68569
scipy die: mean=3.5000 var=2.9167 E[1/X]=0.4083
```

`np.cov` treats *rows* as variables unless you pass `rowvar=False`. Getting it wrong on an n × d matrix silently returns an n × n matrix.

## Common mistakes

- **Assuming E[g(X)] = g(E[X]).** True only for linear g. The mean of squared errors is not the square of the mean error, and E[1/X] ≠ 1/E[X].
- **Adding variances of correlated quantities.** Var[X + Y] = Var X + Var Y + 2 Cov[X, Y]. Errors that are positively correlated (the same model on overlapping test sets) add up faster than the independent formula says.
- **Reading zero correlation as "no relationship".** Y = X² with symmetric X has correlation 0. Plot the data.
- **Using the wrong divisor or axis.** `np.var` divides by n, `pd.Series.var` and `np.cov` by n − 1; `np.cov` wants variables in rows unless `rowvar=False`. On small samples the divisor matters (factor 4/5 at n = 5).
- **Computing variance as mean of squares minus square of mean in floating point.** With a large offset it can return garbage, even a negative variance. Centre the data first or use Welford's update.

## Summary

- E[X] = Σ x p(x) (or ∫ x f(x) dx); E[g(X)] = Σ g(x) p(x); E is linear for any variables, dependent or not.
- Var[X] = E[(X − μ)²] = E[X²] − μ²; Var[aX + b] = a² Var[X]; sd = √Var.
- Cov[X, Y] = E[(X − μx)(Y − μy)]; Corr = Cov/(sd·sd) ∈ [−1, 1]; independent ⇒ uncorrelated, not conversely.
- Covariance matrix Σ = E[(x − μ)(x − μ)ᵀ] is symmetric positive semidefinite, and Cov[Ax + b] = AΣAᵀ.
- Var = (1/(2N²))ΣᵢⱼΣ(xᵢ − xⱼ)² needs no mean. Cov is an inner product on centred random variables: sd is length, correlation is the cosine, uncorrelated means orthogonal, and Var[X + Y] is the law of cosines. Cov[x, Ax + b] = ΣAᵀ. Var[X] = E[Var[X|Z]] + Var[E[X|Z]].
- From data: divide by n − 1 for an unbiased variance (Bessel), by n for the MLE; compute it by centring or Welford, never by E[X²] − E[X]² on raw floats.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Huygens, C. (1657). *De ratiociniis in ludo aleae*. Published in F. van Schooten, *Exercitationum mathematicarum libri quinque*, Leiden.
- Pearson, K. (1896). Mathematical contributions to the theory of evolution. III. Regression, heredity, and panmixia. *Philosophical Transactions of the Royal Society A*, 187, 253–318. https://doi.org/10.1098/rsta.1896.0007
- Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420. https://doi.org/10.1080/00401706.1962.10490022
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 6.4, "Summary Statistics and Independence" (6.4.3 empirical and pairwise forms of variance, 6.4.4 sums and transformations, 6.4.6 inner products of random variables) and Section 6.5.3 (the law of total variance for mixtures). https://mml-book.com
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*. O'Reilly. Chapter 1, sections "Estimates of Variability" and "Correlation".
- Casella, G., Berger, R. L. (2002). *Statistical Inference*, 2nd ed. Duxbury. Section 5.2 (unbiasedness of the sample variance).
