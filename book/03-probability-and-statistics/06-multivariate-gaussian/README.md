# 3.6 The multivariate Gaussian

> Track: **Core** · Time: ~80 min · Prerequisites: [3.4 Expectation, variance, covariance](../04-expectation-variance-covariance/README.md), [3.5 Common distributions](../05-common-distributions/README.md), [2.7 Eigenvalues and eigenvectors](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: write down and evaluate the multivariate normal density stably, compute a Cholesky factor from scratch and use it to sample correlated Gaussians, read the contour ellipses from the eigenvectors of Σ, and compute marginals and conditionals in closed form.

**Origin.** The factorisation Σ = LLᵀ used throughout this chapter was devised by the French military geodesist André-Louis Cholesky around 1910 for least-squares survey computations. He was killed in the First World War, and the method was published after his death by Commandant Benoît in 1924 ([Benoît 1924](#references)).

## Why this matters

The multivariate Gaussian is the default model for anything continuous and multi-dimensional: sensor noise, the latent space of a variational autoencoder, the weights of a Bayesian neural network, the noise added at every step of a diffusion model, the posterior in a Kalman filter, the prior in a Gaussian process (chapter [7.7](../../07-statistical-learning-theory/07-gaussian-processes/README.md)). It is popular because the operations you need (marginalise, condition, transform linearly, add) all keep it Gaussian and all have closed forms. The price is numerical care: evaluating it by inverting Σ and taking a determinant works on textbook examples and fails on real covariance matrices.

## Intuition

Take two measurements of a person: height and weight. Each on its own is roughly bell-shaped. Together they are correlated: taller people tend to be heavier. A scatter plot of many people forms a tilted elliptical cloud, dense at the centre and thinning outwards. The multivariate Gaussian is that cloud. Its centre is the mean vector μ. The shape and tilt of the ellipse are set by the covariance matrix Σ, whose diagonal holds the two variances and whose off-diagonal entry holds their covariance.

The running example: height (cm) and weight (kg) with means 170 and 70, standard deviations 10 and 12, and correlation 0.6, so the covariance is 0.6 · 10 · 12 = 72:

```text
μ = [170, 70]        Σ = [[100,  72],
                          [ 72, 144]]
```

If you learn that someone is 190 cm tall (two standard deviations above average), your guess of their weight should move up, but not by two full standard deviations of weight, and you should be less uncertain than before. The conditional formulas below say by exactly how much.

## The idea, precisely

**Density.** A random vector x ∈ ℝᵈ is Gaussian with mean μ and symmetric positive definite covariance Σ, written x ~ N(μ, Σ), if its density is

```text
N(x | μ, Σ) = (2π)^(−d/2) · det(Σ)^(−1/2) · exp( −½ (x − μ)ᵀ Σ⁻¹ (x − μ) )
```

The quantity Δ(x) = sqrt((x − μ)ᵀ Σ⁻¹ (x − μ)) is the **Mahalanobis distance** from x to μ: distance measured in units of the spread *in each direction*. Contours of constant density are the sets where Δ is constant, which are ellipsoids.

**Where the formula comes from.** Start with z = (Z1, ..., Zd), independent standard normals. Their joint density is the product (2π)^(−d/2) exp(−½ zᵀz). Let L be any matrix with LLᵀ = Σ and set x = μ + Lz. By [3.4](../04-expectation-variance-covariance/README.md), E[x] = μ and Cov[x] = L I Lᵀ = Σ. Inverting, z = L⁻¹(x − μ), so zᵀz = (x − μ)ᵀ(LLᵀ)⁻¹(x − μ) = (x − μ)ᵀΣ⁻¹(x − μ). The change-of-variables formula divides the density by |det L| = det(Σ)^(1/2). Every factor of the density is now accounted for. This derivation is also a recipe: **to sample from N(μ, Σ), sample z ~ N(0, I) and return μ + Lz** (Deisenroth et al., Section 6.5.4).

**Cholesky factor.** Among all L with LLᵀ = Σ, the most convenient is the unique lower-triangular one with positive diagonal, the Cholesky factor. Matching entries of LLᵀ = Σ row by row gives

```text
L_jj = sqrt( Σ_jj − Σ_{k<j} L_jk² )
L_ij = ( Σ_ij − Σ_{k<j} L_ik L_jk ) / L_jj        for i > j
```

The square root is of a positive number exactly when Σ is positive definite, so the algorithm doubles as a test. For the running example, L11 = √100 = 10, L21 = 72/10 = 7.2, L22 = √(144 − 7.2²) = √92.16 = 9.6. Since L is triangular, log det Σ = 2 Σ log L_ii and Σ⁻¹(x − μ) needs only two triangular solves, never an explicit inverse.

**Contours from eigenvectors.** Write Σ = Q Λ Qᵀ with orthonormal eigenvectors in Q and eigenvalues λ1, ..., λd ([2.7](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)). In the rotated coordinates y = Qᵀ(x − μ) the components are independent with variances λi. So the contour Δ = c is an ellipsoid whose axes point along the eigenvectors, with half-lengths c·√λi.

**How much probability is inside an ellipse.** Δ² = zᵀz is a sum of d squared independent standard normals, which has the chi-squared distribution with d degrees of freedom. So P(Δ ≤ c) = χ²_d CDF at c². In one dimension, 68.3% lies within 1σ. In two dimensions only 39.3% lies inside the "1σ ellipse" and 86.5% inside the 2σ ellipse; in high dimensions almost no probability is near the mean at all.

**Partition.** Split x into blocks a and b:

```text
x = [x_a]     μ = [μ_a]     Σ = [[Σ_aa, Σ_ab],
    [x_b]         [μ_b]          [Σ_ba, Σ_bb]]
```

- **Marginal.** x_a ~ N(μ_a, Σ_aa). Delete the other rows and columns; nothing else changes.
- **Conditional.** x_a given x_b is Gaussian with

  ```text
  μ_a|b = μ_a + Σ_ab Σ_bb⁻¹ (x_b − μ_b)
  Σ_a|b = Σ_aa − Σ_ab Σ_bb⁻¹ Σ_ba
  ```

  The mean shifts linearly in the observed value; the covariance shrinks by an amount that does *not* depend on the observed value. A derivation by completing the square is in Bishop (2006, Section 2.3.1); Deisenroth et al. state the result as equations (6.66)–(6.67). In two dimensions, with correlation ρ, this is E[X2 | X1 = x1] = μ2 + ρ(σ2/σ1)(x1 − μ1) and Var[X2 | X1] = σ2²(1 − ρ²): the regression line.

- **Linear maps.** If x ~ N(μ, Σ) then Ax + b ~ N(Aμ + b, AΣAᵀ). In particular a sum of jointly Gaussian variables is Gaussian, and the sum of independent X ~ N(μ1, σ1²) and Y ~ N(μ2, σ2²) is N(μ1 + μ2, σ1² + σ2²).

- **Uncorrelated means independent, for jointly Gaussian vectors only.** If Σ_ab = 0 the density factorises, so x_a and x_b are independent. This is special to the Gaussian; in general uncorrelated variables can be dependent ([3.4](../04-expectation-variance-covariance/README.md)).

**Products of Gaussian densities.** Two measurements of the same quantity, each Gaussian, are combined by multiplying their densities. The product of two Gaussian densities in x is a Gaussian density in x, up to a constant:

```text
N(x | a, A) · N(x | b, B) = N(a | b, A + B) · N(x | c, C),
C = (A⁻¹ + B⁻¹)⁻¹,       c = C (A⁻¹a + B⁻¹b).
```

To derive it, add the two exponents and complete the square in x. With the precisions A⁻¹ and B⁻¹, the exponent is −½[(x − a)ᵀA⁻¹(x − a) + (x − b)ᵀB⁻¹(x − b)] = −½[xᵀ(A⁻¹ + B⁻¹)x − 2xᵀ(A⁻¹a + B⁻¹b) + const] = −½[(x − c)ᵀC⁻¹(x − c)] + const′ with C and c as above. The leftover constant does not depend on x; the matrix identity (a − b)ᵀ(A + B)⁻¹(a − b) = aᵀA⁻¹a + bᵀB⁻¹b − cᵀC⁻¹c identifies it, and |C| = |A||B|/|A + B| matches the normalizing constants, which gives the factor N(a | b, A + B) in front. That factor is itself useful: it is the probability density of seeing the two means a and b given that both measure the same thing.

Read it as **precision-weighted fusion**. The combined precision is the sum of the two precisions, C⁻¹ = A⁻¹ + B⁻¹, so the fused estimate is more certain than either input, and the combined mean c is the average of a and b weighted by their precisions. In one dimension with variances σₐ² and σ_b², c = (a/σₐ² + b/σ_b²)/(1/σₐ² + 1/σ_b²). This is the same arithmetic as the MAP estimate with a Gaussian prior in [3.9](../09-mle-and-map/README.md) (prior and data are the two measurements) and it is exactly the measurement-update step of a Kalman filter: the prediction N(a, A) and the measurement N(b, B) fuse into N(c, C).

**Mixtures are not Gaussian.** A weighted sum of densities, p(x) = α N(x | μ₁, σ₁²) + (1 − α) N(x | μ₂, σ₂²) with 0 < α < 1, is a valid density (a **mixture**), but it is not Gaussian: it can have two peaks, and its mean and variance do not determine its shape. The moments follow from linearity and the law of total variance ([3.4](../04-expectation-variance-covariance/README.md)) with Z the component:

```text
E[X]   = α μ₁ + (1 − α) μ₂
Var[X] = [α σ₁² + (1 − α) σ₂²]  +  [α μ₁² + (1 − α) μ₂² − (E[X])²]        (within + between)
```

The mixture's variance exceeds the average of the component variances whenever the means differ. Gaussian mixture models fit exactly such densities ([7.5](../../07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md)).

**Inverting a linear map with noise.** Suppose y = Ax with A a tall matrix (more equations than unknowns) of full column rank. Then AᵀA is invertible and x = A⁺y, with A⁺ = (AᵀA)⁻¹Aᵀ the pseudo-inverse ([2.8](../../02-math-foundations/08-singular-value-decomposition/README.md)). If the measured y is Gaussian, y ~ N(m, S), then A⁺y is a linear function of y, so it is Gaussian too: A⁺y ~ N(A⁺m, A⁺S(A⁺)ᵀ). For independent noise of variance σ² (S = σ²I) the covariance simplifies to σ²(AᵀA)⁻¹, which is the sampling distribution of the least-squares coefficients ([3.12](../12-regression-inference/README.md)).

## Build it

The functions live in [`src/mvn_gaussian.py`](src/mvn_gaussian.py).

### Step 1: the Cholesky factor

```python
import math

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def cholesky(A):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    L = np.zeros_like(A)
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            if i == j:
                if s <= 0:
                    raise ValueError("matrix is not positive definite")
                L[i, i] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


mu = np.array([170.0, 70.0])
Sigma = np.array([[100.0, 72.0],
                  [72.0, 144.0]])
L = cholesky(Sigma)
print(L)
print("L @ L.T == Sigma:", np.allclose(L @ L.T, Sigma))
try:
    cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))          # eigenvalues 3 and -1
except ValueError as e:
    print("not a covariance:", e)
```

Expected output:

```text
[[10.   0. ]
 [ 7.2  9.6]]
L @ L.T == Sigma: True
not a covariance: matrix is not positive definite
```

### Step 2: the density without inverting Σ

Solve L z = x − μ by forward substitution. Then the Mahalanobis distance is ‖z‖ and log det Σ is twice the sum of the logs of L's diagonal.

```python
def solve_lower(L, b):
    y = np.zeros_like(b, dtype=float)
    for i in range(L.shape[0]):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def mvn_logpdf(x, mu, Sigma):
    L = cholesky(Sigma)
    z = solve_lower(L, np.asarray(x, dtype=float) - mu)
    log_det = 2.0 * np.log(np.diag(L)).sum()
    return -0.5 * (len(mu) * math.log(2 * math.pi) + log_det + z @ z)


for person in ([170, 70], [190, 85], [190, 55]):
    x = np.array(person, dtype=float)
    z = solve_lower(L, x - mu)
    print(f"x={person}  Mahalanobis={np.sqrt(z @ z):.3f}  log density={mvn_logpdf(x, mu, Sigma):.4f}")

naive = (2 * math.pi) ** -1 * np.linalg.det(Sigma) ** -0.5 * math.exp(
    -0.5 * (np.array([190, 85.0]) - mu) @ np.linalg.inv(Sigma) @ (np.array([190, 85.0]) - mu))
print(f"naive formula for [190, 85]: log density = {math.log(naive):.4f}")
```

Expected output:

```text
x=[170, 70]  Mahalanobis=0.000  log density=-6.4022
x=[190, 85]  Mahalanobis=2.001  log density=-8.4042
x=[190, 55]  Mahalanobis=3.658  log density=-13.0917
naive formula for [190, 85]: log density = -8.4042
```

The 190 cm, 55 kg person is about as far from the mean in each coordinate as the 190 cm, 85 kg person, but is much less likely: light *and* tall goes against the correlation. Mahalanobis distance sees this; Euclidean distance would not. On a 2 × 2 example the naive inverse-and-determinant formula agrees to every printed digit; Common mistakes explains when it stops agreeing.

### Step 3: sampling with x = μ + Lz

```python
rng = np.random.default_rng(0)
z = rng.standard_normal((200_000, 2))
X = mu + z @ L.T                                  # each row is mu + L z
print("sample mean:", X.mean(axis=0))
print("sample covariance:")
print(np.cov(X, rowvar=False))
print(f"sample correlation: {np.corrcoef(X, rowvar=False)[0, 1]:.4f}")
```

Expected output:

```text
sample mean: [170.0128  69.9999]
sample covariance:
[[100.3351  71.8907]
 [ 71.8907 143.8731]]
sample correlation: 0.5984
```

`z @ L.T` applies L to every row at once: row i of the result is (L zᵢ)ᵀ.

### Step 4: ellipses and the chi-squared surprise

```python
from scipy import stats

vals, vecs = np.linalg.eigh(Sigma)
print("axis half-lengths (sqrt of eigenvalues):", np.sqrt(vals))
print("major axis direction:", vecs[:, 1])

zz = solve_lower(L, (X - mu).T)                   # shape (2, n): one column per sample
m2 = (zz ** 2).sum(axis=0)                        # squared Mahalanobis distances
for c in [1, 2, 3]:
    print(f"inside the {c}-sigma ellipse: simulated {np.mean(m2 <= c * c):.4f}   "
          f"chi2(2) CDF {stats.chi2.cdf(c * c, df=2):.4f}   1-D rule {stats.chi2.cdf(c * c, df=1):.4f}")
```

Expected output:

```text
axis half-lengths (sqrt of eigenvalues): [ 6.8348 14.0459]
major axis direction: [0.5949 0.8038]
inside the 1-sigma ellipse: simulated 0.3922   chi2(2) CDF 0.3935   1-D rule 0.6827
inside the 2-sigma ellipse: simulated 0.8646   chi2(2) CDF 0.8647   1-D rule 0.9545
inside the 3-sigma ellipse: simulated 0.9887   chi2(2) CDF 0.9889   1-D rule 0.9973
```

The major axis points about 54° up from the height axis (in cm–kg units), the direction of the correlation. The 1σ ellipse holds 39% of the people, not 68%. A "within 2 standard deviations" outlier rule that is 95% right in one dimension flags 13.5% of perfectly normal points in two.

### Step 5: conditioning on height

What do we expect for someone 190 cm tall? Check the formula by simulation: keep only the sampled people whose height is within 0.5 cm of 190.

```python
def conditional(mu, Sigma, a, b, x_b):
    S_aa, S_ab, S_bb = Sigma[np.ix_(a, a)], Sigma[np.ix_(a, b)], Sigma[np.ix_(b, b)]
    K = np.linalg.solve(S_bb, S_ab.T).T           # S_ab S_bb^-1 without an inverse
    return mu[a] + K @ (x_b - mu[b]), S_aa - K @ S_ab.T


m, C = conditional(mu, Sigma, [1], [0], np.array([190.0]))
print(f"weight | height=190: mean {m[0]:.2f} kg, sd {math.sqrt(C[0, 0]):.2f} kg   (marginal: 70, 12)")
near = X[np.abs(X[:, 0] - 190) < 0.5, 1]
print(f"simulated ({near.size} people near 190 cm): mean {near.mean():.2f}, sd {near.std(ddof=1):.2f}")
```

Expected output:

```text
weight | height=190: mean 84.40 kg, sd 9.60 kg   (marginal: 70, 12)
simulated (1110 people near 190 cm): mean 84.40, sd 9.63
```

The mean moved by ρ·σ_w·2 = 0.6 · 12 · 2 = 14.4 kg, not by 2σ_w = 24 kg: that is *regression to the mean*. The standard deviation shrank from 12 to 12·√(1 − 0.36) = 9.6, which is exactly L22. The Cholesky factor's last diagonal entry is always the conditional standard deviation of the last coordinate given the others.

### Step 6: linear maps keep it Gaussian

Body-mass-style score s = weight − 0.5·height. The formula AΣAᵀ predicts its variance; the samples confirm it and pass a normality test.

```python
A = np.array([[-0.5, 1.0]])
mean_s = A @ mu
var_s = (A @ Sigma @ A.T)[0, 0]
s = X @ A.T
print(f"predicted mean {mean_s[0]:.2f}, variance {var_s:.2f}")
print(f"simulated mean {s.mean():.2f}, variance {s.var(ddof=1):.2f}")
print(f"KS distance to N(mean, var): {stats.kstest(s[:, 0], stats.norm(mean_s[0], math.sqrt(var_s)).cdf).statistic:.4f}")
```

Expected output:

```text
predicted mean -15.00, variance 97.00
simulated mean -15.01, variance 97.07
KS distance to N(mean, var): 0.0022
```

### Step 7: products, mixtures and noisy inversion

```python
from mvn_gaussian import gaussian_product, invert_linear_map_gaussian, mixture_moments, mixture_pdf

rs = np.random.default_rng(3)
a, b = np.array([1.0, 0.0]), np.array([2.0, 1.0])
M1, M2 = rs.normal(size=(2, 2)), rs.normal(size=(2, 2))
A_c, B_c = M1 @ M1.T + np.eye(2), M2 @ M2.T + np.eye(2)
c, C = gaussian_product(a, A_c, b, B_c)

pts = rs.normal(size=(6, 2)) * 1.5
lhs = stats.multivariate_normal(a, A_c).pdf(pts) * stats.multivariate_normal(b, B_c).pdf(pts)
rhs = stats.multivariate_normal(b, A_c + B_c).pdf(a) * stats.multivariate_normal(c, C).pdf(pts)
print("product identity holds pointwise:", np.allclose(lhs, rhs))
print("fused precision = sum of precisions:", np.allclose(np.linalg.inv(C), np.linalg.inv(A_c) + np.linalg.inv(B_c)))

# the same on a grid in 1-D: the product, rescaled, integrates to N(a | b, A + B)
xg = np.linspace(-12, 12, 200_001)
prod1d = stats.norm(1.0, 2.0).pdf(xg) * stats.norm(3.0, 1.0).pdf(xg)
print("integral of the 1-D product:", round(np.trapezoid(prod1d, xg), 6), "  N(a | b, A + B) =", round(stats.norm(3.0, np.sqrt(5.0)).pdf(1.0), 6))
c1, C1 = gaussian_product([1.0], [[4.0]], [3.0], [[1.0]])
print("1-D fusion of N(1, 4) and N(3, 1): mean", np.round(c1, 4), " variance", np.round(C1, 4), "(smaller than both)")

# a mixture of two Gaussians: moments and non-Gaussianity
w, mus, vs = [0.4, 0.6], [-2.0, 2.0], [1.0, 0.5]
mean_m, var_m = mixture_moments(w, mus, vs)
comp = rs.random(1_000_000) < w[0]
xm = np.where(comp, rs.normal(mus[0], np.sqrt(vs[0]), 1_000_000), rs.normal(mus[1], np.sqrt(vs[1]), 1_000_000))
print(f"mixture mean {mean_m:.3f}, variance {var_m:.3f};  sampled {xm.mean():.3f}, {xm.var():.3f}")
print("density at the mean is lower than at a mode (two peaks):", mixture_pdf(mean_m, w, mus, vs) < mixture_pdf(-2.0, w, mus, vs),
      "  excess kurtosis:", round(float(stats.kurtosis(xm)), 2), "(0 for a Gaussian)")

# inverting y = A x with a tall matrix: the estimate A^+ y is Gaussian with covariance sigma^2 (A^T A)^-1
A_t = rs.normal(size=(8, 3))
sigma = 0.5
x_true = np.array([1.0, -1.0, 2.0])
ys = A_t @ x_true + sigma * rs.normal(size=(100_000, 8))
est = ys @ np.linalg.pinv(A_t).T
m_hat, S_hat = invert_linear_map_gaussian(A_t, A_t @ x_true, sigma**2 * np.eye(8))
print("mean of A^+ y is x:", np.allclose(m_hat, x_true), " covariance equals sigma^2 (A^T A)^-1:", np.allclose(S_hat, sigma**2 * np.linalg.inv(A_t.T @ A_t)))
print("empirical covariance of the estimates matches:", np.allclose(np.cov(est.T), S_hat, atol=0.005))
```

Expected output:

```text
product identity holds pointwise: True
fused precision = sum of precisions: True
integral of the 1-D product: 0.119593   N(a | b, A + B) = 0.119593
1-D fusion of N(1, 4) and N(3, 1): mean [2.6]  variance [[0.8]] (smaller than both)
mixture mean 0.400, variance 4.540;  sampled 0.398, 4.542
density at the mean is lower than at a mode (two peaks): True   excess kurtosis: -1.19 (0 for a Gaussian)
mean of A^+ y is x: True  covariance equals sigma^2 (A^T A)^-1: True
empirical covariance of the estimates matches: True
```



### Step 8: regression to the mean as skill plus luck

Step 5 showed the effect for height and weight. The same arithmetic explains a trap that fools careful analysts. Suppose a performance score in each season is **skill + luck**: each unit (a salesperson, a hospital, a model checkpoint) has a fixed skill, and each season adds fresh luck that is independent of the skill and of the other season's luck. With var(skill) = σ_s² and var(luck) = σ_l², the two seasons are jointly Gaussian with correlation

```text
ρ = σ_s² / (σ_s² + σ_l²)
```

so ρ is the fraction of the variance in a season that is skill. By the conditional-mean formula of this chapter, E[season 2 | season 1 = x] = μ + ρ(x − μ). Whoever stands out in season 1 was selected partly for skill and partly for good luck. The skill carries over, the luck does not, so on average the group falls back toward the population mean μ, by the factor ρ of the way out. That is the same ρ·σ shrinkage as above, now applied to a group chosen by its extreme value. Galton saw it in 1886 when tall parents had children closer to average height; the "sophomore slump" in sport is the same effect.

```python
from regression_mean import reliability, select_top, shrinkage_prediction, skill_luck_seasons

base, sd_skill, sd_luck = 50.0, 4.0, 6.0
year1, year2 = skill_luck_seasons(200_000, sd_skill, sd_luck, mean=base, seed=0)
rel = reliability(sd_skill, sd_luck)
top_y1, top_y2 = select_top(year1, year2, frac=0.05)
pred = shrinkage_prediction(top_y1.mean(), base, rel)
se_top = top_y2.std(ddof=1) / np.sqrt(len(top_y2))
print(f"rho = {rel:.3f}  (corr of the two seasons: {np.corrcoef(year1, year2)[0, 1]:.3f})")
print(f"top 5% in season 1: mean {top_y1.mean():.2f}; same units in season 2: {top_y2.mean():.2f} (+/- {se_top:.2f})")
print(f"prediction mu + rho (mean1 - mu) = {pred:.2f}")

# no treatment is given to anyone, yet the worst 5% "improve"
bottom = year1 <= np.quantile(year1, 0.05)
print(f"worst 5% change with no treatment at all: {np.mean(year2[bottom] - year1[bottom]):+.2f}")
```

Expected output:

```text
rho = 0.308  (corr of the two seasons: 0.305)
top 5% in season 1: mean 64.90; same units in season 2: 54.63 (+/- 0.07)
prediction mu + rho (mean1 - mu) = 54.58
worst 5% change with no treatment at all: +10.41
```

The prediction lands within the simulation error. The last line is the danger: if you give a program, a coaching session or a retraining run to the units that did worst last period and then compare with last period, the units improve whether or not the intervention works. A before/after study without a concurrent control credits the intervention with the regression ([5.6](../../05-data-science/06-experiments-and-ab-testing/README.md) builds the fix; [3.15](../15-causal-inference/README.md) explains why random assignment is the clean one). Do not confuse this with *regression the model*: here, "regression" is the historical word for falling back toward the mean, and nothing is being fitted.

## Use it

SciPy and NumPy provide everything above. Compare.

```python
from mvn_gaussian import mvn_logpdf as logpdf_scratch, sample_mvn

ref = stats.multivariate_normal(mean=mu, cov=Sigma)
pts = np.array([[170, 70], [190, 85], [190, 55], [150, 90.0]])
print("logpdf matches scipy:", np.allclose(logpdf_scratch(pts, mu, Sigma), ref.logpdf(pts)))
print("cholesky matches numpy:", np.allclose(cholesky(Sigma), np.linalg.cholesky(Sigma)))

big = np.cov(np.random.default_rng(1).normal(size=(50, 8)), rowvar=False)   # a random 8x8 covariance
print("8x8 cholesky matches numpy:", np.allclose(cholesky(big), np.linalg.cholesky(big)))

Y = sample_mvn(mu, Sigma, 100_000, seed=2)
Y2 = np.random.default_rng(2).multivariate_normal(mu, Sigma, size=100_000, method="cholesky")
print("our sampler == numpy's cholesky method:", np.allclose(Y, Y2))
```

Expected output:

```text
logpdf matches scipy: True
cholesky matches numpy: True
8x8 cholesky matches numpy: True
our sampler == numpy's cholesky method: True
```

NumPy's `multivariate_normal` uses an SVD of Σ by default (`method="svd"`), which is more robust for nearly singular matrices but gives different (equally valid) samples than the Cholesky method for the same seed.

## Common mistakes

- **Inverting Σ and taking its determinant directly.** `np.linalg.det` of a 1,000 × 1,000 covariance under- or overflows, and `inv` amplifies rounding error. Use the Cholesky factor: triangular solves and log det = 2 Σ log Lii.
- **Passing a matrix that is not positive definite.** Covariances estimated from fewer points than dimensions, or with duplicated features, are singular, and Cholesky fails. Add a small *jitter* εI (for example 10⁻⁶ times the average variance) or remove redundant features.
- **Using 1-D intuition for ellipses.** "Within 2σ" contains 95% of a 1-D Gaussian but only 86.5% of a 2-D one and 5.3% of a 10-D one (the χ²₁₀ CDF at 4). Use the χ²_d quantile for outlier thresholds.
- **Assuming marginally Gaussian means jointly Gaussian.** X ~ N(0, 1) and Y = S·X with an independent random sign S are each N(0, 1) and uncorrelated, but |Y| = |X|, so they are dependent, and X + Y is 0 half the time. The "uncorrelated implies independent" rule needs joint Gaussianity.
- **Confusing the conditional and the marginal.** Conditioning shrinks the covariance (Σ_a|b ⪯ Σ_aa); marginalising does not change the block at all.

## Summary

- N(x | μ, Σ) = (2π)^(−d/2) det(Σ)^(−1/2) exp(−½ Δ²), with Mahalanobis distance Δ² = (x − μ)ᵀΣ⁻¹(x − μ).
- Cholesky Σ = LLᵀ: sample with μ + Lz (z ~ N(0, I)), evaluate with triangular solves and log det Σ = 2 Σ log Lii.
- Contours are ellipsoids along the eigenvectors of Σ with half-lengths ∝ √λi; Δ² ~ χ²_d, so the 1σ ellipse holds only 39% in 2-D.
- Marginal: take the sub-block. Conditional: μ_a + Σ_ab Σ_bb⁻¹(x_b − μ_b) and Σ_aa − Σ_ab Σ_bb⁻¹ Σ_ba, a covariance that does not depend on x_b.
- The product of two Gaussian densities is a rescaled Gaussian with C = (A⁻¹ + B⁻¹)⁻¹ and c = C(A⁻¹a + B⁻¹b): precision-weighted fusion of two measurements. A mixture of Gaussians is not Gaussian; its mean and variance follow from total variance. A⁺y of a Gaussian y is Gaussian with covariance A⁺S(A⁺)ᵀ.
- Ax + b ~ N(Aμ + b, AΣAᵀ); for jointly Gaussian vectors, uncorrelated blocks are independent.
- Selecting the extreme of a noisy score selects luck as well as skill; in the next period the group falls back by the factor ρ = var(skill)/(var(skill) + var(luck)), the same ρ-shrinkage as the conditional Gaussian. A before/after study with no control credits an intervention for it.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Benoît, Commandant (1924). Note sur une méthode de résolution des équations normales provenant de l'application de la méthode des moindres carrés à un système d'équations linéaires en nombre inférieur à celui des inconnues (Procédé du Commandant Cholesky). *Bulletin Géodésique*, 2, 67–77.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 6.5, "Gaussian Distribution", including 6.5.2 (products of Gaussian densities), 6.5.3 (sums, mixtures and linear transformations) and 6.5.4 (sampling via the Cholesky factor). https://mml-book.com
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Section 2.3, "The Gaussian Distribution".
- Golub, G. H., Van Loan, C. F. (2013). *Matrix Computations*, 4th ed. Johns Hopkins University Press. Section 4.2, "Positive Definite Systems" (the Cholesky factorisation).
- SciPy documentation: `scipy.stats.multivariate_normal`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html
- Galton, F. (1886). Regression towards mediocrity in hereditary stature. *Journal of the Anthropological Institute*, 15, 246–263.
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 4, section "Regression to the Mean".
