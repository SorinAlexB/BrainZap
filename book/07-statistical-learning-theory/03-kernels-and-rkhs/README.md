# 7.3 Kernels and RKHS

> Track: **Deep** · Time: ~80 min · Prerequisites: [6.13 Support vector machines and kernels](../../06-classical-ml/13-support-vector-machines/README.md), [6.4 Regularization](../../06-classical-ml/04-regularization/README.md), [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [2.7 Eigenvalues and eigenvectors](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: prove that a function is or is not a kernel, compute Gram matrices and check them for positive semi-definiteness, explain the RKHS and its reproducing property, prove the representer theorem, and implement kernel ridge regression that matches scikit-learn.

**Origin.** Mercer characterized positive-definite integral kernels in 1909 ([Mercer 1909](#references)). Aronszajn built the general theory of reproducing kernel Hilbert spaces in 1950 ([Aronszajn 1950](#references)). Using a kernel in place of a dot product inside a learning algorithm goes back to [Aizerman, Braverman and Rozonoer 1964](#references) and became mainstream with kernel support vector machines ([Boser, Guyon and Vapnik 1992](#references)). The representer theorem is due to [Kimeldorf and Wahba 1971](#references), generalized by [Schölkopf, Herbrich and Smola 2001](#references).

## Why this matters

A linear model on raw features cannot fit y = sin(x). You could add features x², x³, ..., but which ones, and how many? Kernels let you fit a linear model in a feature space with millions or infinitely many dimensions while only ever computing an n × n matrix of similarities between training points. The same idea runs SVMs, Gaussian processes ([7.7](../07-gaussian-processes/README.md)), kernel PCA, and the neural tangent kernel analysis of wide networks ([Jacot et al. 2018](#references)). The catch: not every similarity function is a valid kernel, and using an invalid one breaks the math silently (optimizers lose convexity, variances go negative). This chapter gives you the test.

## Intuition

Take two points in the plane, x = (x₁, x₂) and z = (z₁, z₂). Map each to three features:

```text
phi(x) = (x1^2,  sqrt(2) x1 x2,  x2^2)
```

Then

```text
phi(x) . phi(z) = x1^2 z1^2 + 2 x1 x2 z1 z2 + x2^2 z2^2 = (x1 z1 + x2 z2)^2 = (x . z)^2.
```

The dot product in the 3-dimensional feature space equals the square of the dot product in the original space. So any algorithm that touches the data only through dot products (ridge regression in its dual form, SVMs, PCA via the Gram matrix) can run in feature space without ever building φ: replace every xᵢ·xⱼ with k(xᵢ, xⱼ) = (xᵢ·xⱼ)². That replacement is the **kernel trick**. For degree p in d dimensions, the explicit feature space has on the order of d^p coordinates while the kernel costs O(d) to evaluate.

## The idea, precisely

### Kernels and positive semi-definiteness

A **kernel** on a set X is a function k: X × X → ℝ for which there exist a Hilbert space H (a vector space with an inner product, complete) and a map φ: X → H with

```text
k(x, z) = < phi(x), phi(z) >_H    for all x, z in X.
```

Given points x₁, ..., x_n, the **Gram matrix** is K with K_ij = k(xᵢ, xⱼ). A symmetric matrix K is **positive semi-definite (PSD)** if cᵀKc ≥ 0 for every vector c, equivalently if all its eigenvalues are ≥ 0.

**Theorem (characterization).** A symmetric function k is a kernel if and only if every Gram matrix it produces, for every finite set of points, is PSD.

*Proof of "only if".* cᵀKc = Σᵢⱼ cᵢcⱼ⟨φ(xᵢ), φ(xⱼ)⟩ = ‖Σᵢ cᵢφ(xᵢ)‖² ≥ 0. The "if" direction is the construction of the RKHS below.

This gives a practical test for invalidity: one Gram matrix with a negative eigenvalue proves k is not a kernel. For example k(x, z) = ‖x − z‖² is not: for two distinct points its Gram matrix is [[0, a], [a, 0]] with a > 0, whose eigenvalues are ±a.

**Closure rules.** If k₁ and k₂ are kernels and c > 0, then these are kernels: c·k₁, k₁ + k₂, k₁·k₂ (by the Schur product theorem: the elementwise product of PSD matrices is PSD), f(x)k₁(x, z)f(z) for any function f, polynomials in k₁ with non-negative coefficients, and exp(k₁) (a limit of such polynomials). From these:

- **Polynomial kernel** (γ x·z + c)^p with γ > 0, c ≥ 0 and p ∈ {1, 2, ...}: a polynomial with non-negative coefficients in the linear kernel.
- **RBF (Gaussian) kernel** exp(−γ‖x − z‖²) = exp(−γ‖x‖²) · exp(2γ x·z) · exp(−γ‖z‖²): the f(x)k(x,z)f(z) rule applied to exp(2γ x·z).

**Mercer's theorem.** If X is compact, k is continuous, symmetric and PSD, then there are non-negative eigenvalues λ₁ ≥ λ₂ ≥ ... and orthonormal eigenfunctions ψᵢ in L²(X, μ), for a finite measure μ on X whose support is X, with k(x, z) = Σᵢ λᵢ ψᵢ(x) ψᵢ(z), the series converging absolutely and uniformly ([Mercer 1909](#references); a modern statement is in [Schölkopf and Smola 2002](#references), section 2.2). So a feature map is φ(x) = (√λᵢ ψᵢ(x))ᵢ, possibly infinite-dimensional.

### The reproducing kernel Hilbert space

Given a kernel k, build a space of functions:

1. Start with finite combinations f(·) = Σᵢ αᵢ k(·, xᵢ).
2. Define the inner product of f = Σᵢ αᵢ k(·, xᵢ) and g = Σⱼ βⱼ k(·, zⱼ) as ⟨f, g⟩ = Σᵢⱼ αᵢ βⱼ k(xᵢ, zⱼ). PSD-ness of k makes ⟨f, f⟩ = αᵀKα ≥ 0. This does not depend on how f is written as a combination, because ⟨f, g⟩ = Σⱼ βⱼ f(zⱼ); and ⟨f, f⟩ = 0 forces f(x) = ⟨f, k(·, x)⟩ = 0 for every x (by Cauchy-Schwarz), so f = 0.
3. Complete the space (add the limits of Cauchy sequences). The result is the RKHS H_k.

Two facts follow directly from the definition:

```text
<k(., x), k(., z)>  = k(x, z)                 (the kernel is the inner product of its own sections)
<f, k(., x)>        = f(x)   for every f in H_k     (the reproducing property)
```

The reproducing property says evaluating a function is taking an inner product. By Cauchy-Schwarz, |f(x)| ≤ ‖f‖_H · sqrt(k(x, x)): a function with small RKHS norm cannot take large values, and (applying the same to f − g) two functions close in RKHS norm are close at every point. That is why ‖f‖_H is a good regularizer: it measures smoothness in the geometry the kernel defines.

The **Moore-Aronszajn theorem** says every PSD kernel has exactly one RKHS with this property ([Aronszajn 1950](#references)), which completes the "if" direction of the characterization: φ(x) = k(·, x) is a feature map.

### The representer theorem

**Theorem.** Let H_k be an RKHS, x₁, ..., x_n points, L any function of the n values f(x₁), ..., f(x_n), and Ω: [0, ∞) → ℝ strictly increasing. Then every minimizer of

```text
J(f) = L( f(x_1), ..., f(x_n) ) + Omega( ||f||_H )
```

over f ∈ H_k has the form f = Σᵢ αᵢ k(·, xᵢ).

**Proof.** Let V = span{k(·, x₁), ..., k(·, x_n)} and write any f as f = f_V + f_⊥ with f_⊥ orthogonal to V. By the reproducing property f_⊥(xᵢ) = ⟨f_⊥, k(·, xᵢ)⟩ = 0, so f(xᵢ) = f_V(xᵢ) and the loss term ignores f_⊥. By Pythagoras ‖f‖² = ‖f_V‖² + ‖f_⊥‖², so if f_⊥ ≠ 0 then Ω(‖f_V‖) < Ω(‖f‖) and f_V is strictly better. A minimizer therefore has f_⊥ = 0. ∎

An optimization over an infinite-dimensional space becomes one over n coefficients.

### Kernel ridge regression

Apply the theorem to squared loss with penalty λ‖f‖², λ > 0:

```text
min over f in H_k:   sum_i (y_i - f(x_i))^2 + lam ||f||_H^2.
```

Substituting f = Σⱼ αⱼ k(·, xⱼ) gives f(xᵢ) = (Kα)ᵢ and ‖f‖² = αᵀKα, so the objective is ‖y − Kα‖² + λαᵀKα. Its gradient in α is −2K(y − Kα) + 2λKα = 2K((K + λI)α − y). Setting it to zero, α = (K + λI)⁻¹y is a solution, and K + λI is invertible because K is PSD and λ > 0. (If K is singular other α solve the equation too, but they define the same function f.) The prediction at a new point x is f(x) = Σᵢ αᵢ k(x, xᵢ) = k(x)ᵀ(K + λI)⁻¹y.

For the linear kernel this is exactly ridge regression from [6.4](../../06-classical-ml/04-regularization/README.md), written in its dual form: by the identity Xᵀ(XXᵀ + λI)⁻¹ = (XᵀX + λI)⁻¹Xᵀ the two predictions agree. The cost moves from inverting a d × d matrix to an n × n one, which wins when d ≫ n or d = ∞.

## Build it

The from-scratch code is in [`src/kernels_rkhs.py`](src/kernels_rkhs.py). Kernel parameters follow scikit-learn's conventions so the two can be compared directly.

### Step 1: an explicit feature map equals its kernel

```python
import numpy as np


def linear_kernel(X, Z):
    return X @ Z.T


def polynomial_kernel(X, Z, degree=3, gamma=1.0, coef0=1.0):
    return (gamma * linear_kernel(X, Z) + coef0) ** degree


def poly2_features(X, coef0=1.0):
    """phi(x) . phi(z) = (x . z + coef0)^2."""
    n, d = X.shape
    outer = (X[:, :, None] * X[:, None, :]).reshape(n, d * d)    # all products x_i x_j
    return np.hstack([outer, np.sqrt(2 * coef0) * X, np.full((n, 1), coef0)])


rng = np.random.default_rng(0)
X = rng.normal(size=(5, 3))
Phi = poly2_features(X)
K = polynomial_kernel(X, X, degree=2)
print("feature dimension:", Phi.shape[1])
print("Phi Phi^T equals K:", np.allclose(Phi @ Phi.T, K, rtol=0, atol=1e-10))
```

Expected output:

```text
feature dimension: 13
Phi Phi^T equals K: True
```

Expanding (x·z + c)² = Σᵢⱼ xᵢxⱼzᵢzⱼ + 2c Σᵢ xᵢzᵢ + c² shows why the three blocks of φ are what they are. In d = 3 the map has 9 + 3 + 1 = 13 coordinates (some repeated, since xᵢxⱼ = xⱼxᵢ); for degree p it grows like d^p, while the kernel stays one dot product and one power.

### Step 2: the RBF kernel has an infinite feature map

In one dimension, exp(−γ(x − z)²) = e^(−γx²) e^(−γz²) e^(2γxz), and expanding the last factor as a power series gives

```text
k(x, z) = sum_{j=0}^{inf} phi_j(x) phi_j(z),     phi_j(x) = e^(-gamma x^2) sqrt((2 gamma)^j / j!) x^j.
```

Truncating after J terms gives a finite approximation whose error shrinks as J grows:

```python
import math


def sq_distances(X, Z):
    d2 = (X**2).sum(1)[:, None] + (Z**2).sum(1)[None, :] - 2 * X @ Z.T
    return np.maximum(d2, 0.0)


def rbf_kernel(X, Z, gamma=1.0):
    return np.exp(-gamma * sq_distances(X, Z))


def rbf_taylor_features(x, gamma, J):
    j = np.arange(J)
    coef = np.sqrt((2 * gamma) ** j / np.array([math.factorial(int(i)) for i in j]))
    return np.exp(-gamma * x[:, None] ** 2) * coef * x[:, None] ** j


x1 = np.linspace(-2, 2, 9)
K_true = rbf_kernel(x1[:, None], x1[:, None], gamma=0.5)
for J in [2, 5, 10, 20]:
    F = rbf_taylor_features(x1, 0.5, J)
    print(f"J={J:>2} features: max error {np.abs(F @ F.T - K_true).max():.2e}")
```

Expected output:

```text
J= 2 features: max error 9.08e-01
J= 5 features: max error 3.71e-01
J=10 features: max error 8.13e-03
J=20 features: max error 1.02e-08
```

No finite J is exact: the RBF kernel's feature space is infinite-dimensional, yet each kernel value costs one exponential.

### Step 3: PSD checks, valid and invalid kernels

```python
def is_psd(K, tol=1e-10):
    if not np.allclose(K, K.T, atol=1e-12):
        return False
    eig = np.linalg.eigvalsh(K)
    return bool(eig.min() >= -tol * max(1.0, np.abs(eig).max()))


Xs = rng.normal(size=(30, 2))
lin, rbf = linear_kernel(Xs, Xs), rbf_kernel(Xs, Xs, 0.5)
candidates = {
    "linear": lin,
    "polynomial deg 3": polynomial_kernel(Xs, Xs, 3),
    "rbf": rbf,
    "rbf + linear (sum)": rbf + lin,
    "rbf * polynomial (product)": rbf * polynomial_kernel(Xs, Xs, 2),
    "exp(linear)": np.exp(lin),
    "squared distance": sq_distances(Xs, Xs),
    "tanh(2 x.z - 1) (sigmoid)": np.tanh(2 * lin - 1),
}
def show(v):
    return "0 (round-off)" if abs(v) < 1e-10 else f"{v:.3g}"


for name, K in candidates.items():
    print(f"{name:<28} min eigenvalue {show(np.linalg.eigvalsh(K).min()):>14}   PSD: {is_psd(K)}")
```

Expected output:

```text
linear                       min eigenvalue  0 (round-off)   PSD: True
polynomial deg 3             min eigenvalue  0 (round-off)   PSD: True
rbf                          min eigenvalue       7.53e-06   PSD: True
rbf + linear (sum)           min eigenvalue       7.84e-06   PSD: True
rbf * polynomial (product)   min eigenvalue       0.000352   PSD: True
exp(linear)                  min eigenvalue       1.13e-05   PSD: True
squared distance             min eigenvalue          -56.2   PSD: False
tanh(2 x.z - 1) (sigmoid)    min eigenvalue          -11.5   PSD: False
```

Every kernel built with the closure rules passes. The linear and cubic Gram matrices are exactly singular (smallest eigenvalue 0 up to round-off) because 30 points in a feature space of dimension 2 or 10 give rank at most 2 or 10. The squared distance and the "sigmoid kernel" fail. The sigmoid kernel tanh(a x·z + b) is still offered by libraries (scikit-learn's `SVC(kernel="sigmoid")`) because it works in practice for some (a, b), but it is not PSD in general, so the SVM problem it defines may be non-convex. The RBF minimum eigenvalue, though theoretically positive for distinct points, is tiny: Gram matrices of smooth kernels are badly conditioned, which is why solvers add λI (or jitter) before factorizing.

The tolerance in `is_psd` is relative to the largest eigenvalue, because floating-point eigenvalues of an exactly PSD matrix can come out at about −10⁻¹⁵ × ‖K‖ ([2.17 Numerical stability](../../02-math-foundations/17-numerical-stability/README.md)).

### Step 4: functions in the RKHS

A function in the RKHS is f = Σᵢ αᵢ k(·, xᵢ), so it is stored as its coefficients and centers. Its norm is sqrt(αᵀKα), and the reproducing property ⟨f, k(·, x)⟩ = Σᵢ αᵢ k(xᵢ, x) = f(x) gives the Cauchy-Schwarz bound |f(x)| ≤ ‖f‖ sqrt(k(x, x)). For the RBF kernel k(x, x) = 1, so |f(x)| ≤ ‖f‖ everywhere.

```python
centers = np.array([[-1.0], [0.0], [1.5]])
alpha = np.array([1.0, -2.0, 0.5])
k = lambda A, B: rbf_kernel(A, B, gamma=1.0)

f = lambda x: k(x, centers) @ alpha                       # f = sum_i alpha_i k(., x_i)
norm_f = float(np.sqrt(alpha @ k(centers, centers) @ alpha))
grid = np.linspace(-4, 4, 801)[:, None]
print(f"||f||_H = {norm_f:.4f},  max |f(x)| on a grid = {np.abs(f(grid)).max():.4f}")

# <f, g> for g = k(., z) by the inner-product formula equals f(z)
z = np.array([[0.7]])
inner = float(alpha @ k(centers, z)[:, 0])
print(f"<f, k(., 0.7)> = {inner:.6f},  f(0.7) = {f(z)[0]:.6f}")
```

Expected output:

```text
||f||_H = 1.8893,  max |f(x)| on a grid = 1.6118
<f, k(., 0.7)> = -0.906030,  f(0.7) = -0.906030
```

### Step 5: kernel ridge regression

```python
from scipy.linalg import cho_factor, cho_solve


class KernelRidgeScratch:
    def __init__(self, kernel, lam=1.0):
        self.kernel, self.lam = kernel, lam

    def fit(self, X, y):
        self.X_ = X
        self.K_ = self.kernel(X, X)
        self.alpha_ = cho_solve(cho_factor(self.K_ + self.lam * np.eye(len(X))), y)
        return self

    def predict(self, X):
        return self.kernel(X, self.X_) @ self.alpha_


rng = np.random.default_rng(1)
x_train = np.sort(rng.uniform(-3, 3, 40))[:, None]
y_train = np.sin(x_train[:, 0]) + 0.2 * rng.normal(size=40)
x_test = np.linspace(-3, 3, 7)[:, None]

krr = KernelRidgeScratch(lambda A, B: rbf_kernel(A, B, gamma=0.5), lam=0.1).fit(x_train, y_train)
print("predictions:", np.round(krr.predict(x_test), 3))
print("sin(x):     ", np.round(np.sin(x_test[:, 0]), 3))
```

Expected output:

```text
predictions: [-0.338 -0.924 -0.798 -0.058  0.809  0.888  0.172]
sin(x):      [-0.141 -0.909 -0.841  0.     0.841  0.909  0.141]
```

A linear model in an infinite-dimensional feature space, fitted by solving one 40 × 40 system, tracks sin(x) through the noise.

The representer theorem says nothing is lost by restricting to Σαᵢk(·, xᵢ). When the feature space is finite we can check this directly: fit ridge regression on the explicit degree-2 features (primal) and kernel ridge regression with the matching kernel (dual).

```python
X2 = rng.normal(size=(25, 3))
y2 = X2[:, 0] * X2[:, 1] - X2[:, 2] ** 2 + 0.1 * rng.normal(size=25)
Xq = rng.normal(size=(5, 3))
lam = 0.5

Phi2 = poly2_features(X2)
w = np.linalg.solve(Phi2.T @ Phi2 + lam * np.eye(Phi2.shape[1]), Phi2.T @ y2)   # primal: 13 x 13 system
primal = poly2_features(Xq) @ w
dual = KernelRidgeScratch(lambda A, B: polynomial_kernel(A, B, 2), lam).fit(X2, y2).predict(Xq)  # 25 x 25 system
print("primal and dual predictions agree:", np.allclose(primal, dual, rtol=0, atol=1e-10))
```

Expected output:

```text
primal and dual predictions agree: True
```

## Use it

scikit-learn provides the same kernels in `sklearn.metrics.pairwise` and the same estimator as `KernelRidge`. Its objective is ‖y − Kα‖² + alpha·αᵀKα, our λ under the name `alpha`, and its fitted coefficients are in `dual_coef_`.

```python
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import polynomial_kernel as sk_poly
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf

same = lambda a, b: np.allclose(a, b, rtol=0, atol=1e-10)
print("rbf kernel matches: ", same(sk_rbf(Xs, Xs, gamma=0.5), rbf_kernel(Xs, Xs, 0.5)))
print("poly kernel matches:", same(sk_poly(Xs, Xs, degree=3, gamma=1.0, coef0=1.0), polynomial_kernel(Xs, Xs, 3)))

sk = KernelRidge(alpha=0.1, kernel="rbf", gamma=0.5).fit(x_train, y_train)
print("KRR coefficients match:", same(sk.dual_coef_, krr.alpha_))
print("KRR predictions match: ", same(sk.predict(x_test), krr.predict(x_test)))
```

Expected output:

```text
rbf kernel matches:  True
poly kernel matches: True
KRR coefficients match: True
KRR predictions match:  True
```

Agreement to round-off (10⁻¹⁰ is far looser than the actual differences, which are around 10⁻¹⁴). In practice choose the kernel's parameters (γ, degree) and λ by cross-validation ([6.7](../../06-classical-ml/07-cross-validation-and-tuning/README.md)), for example with `GridSearchCV(KernelRidge(kernel="rbf"), {"alpha": [...], "gamma": [...]})`. Exact kernel methods cost O(n²) memory and O(n³) time; beyond about 10⁴ to 10⁵ points use approximations such as random Fourier features (exercise 4) or the Nyström method (`sklearn.kernel_approximation.Nystroem`).

## Common mistakes

- **Using a similarity that is not a kernel.** Any function of two points can be put in a matrix; only PSD ones define a feature space. Check the minimum eigenvalue on a sample before trusting a custom kernel, and remember one negative Gram matrix disproves it.
- **Confusing γ conventions.** scikit-learn's RBF is exp(−γ‖x−z‖²); Gaussian-process libraries use exp(−‖x−z‖²/(2ℓ²)), so γ = 1/(2ℓ²). Mixing them silently changes the model's smoothness.
- **Inverting K directly.** K is often badly conditioned (Step 3: smallest RBF eigenvalue about 10⁻⁵ for 30 points) and, for denser data, numerically singular. Solve with Cholesky on K + λI; never call `inv(K)`.
- **Forgetting to scale features.** The RBF kernel depends on Euclidean distances, so one feature measured in thousands dominates the rest. Standardize first, as for k-NN.
- **Expecting kernels to scale.** n = 10⁶ means a 10¹² entry Gram matrix. Use approximations or a different model.

## Summary

- A kernel is an inner product in some feature space; equivalently, every Gram matrix it produces is symmetric PSD.
- Sums, products, positive scalings, f(x)k(x,z)f(z) and exponentials of kernels are kernels; polynomial and RBF kernels follow.
- The RKHS is the completed span of k(·, x); its key property is ⟨f, k(·, x)⟩ = f(x), so |f(x)| ≤ ‖f‖ sqrt(k(x, x)).
- Representer theorem: with any loss on f(x₁..x_n) plus a strictly increasing function of ‖f‖, minimizers are Σαᵢk(·, xᵢ).
- Kernel ridge regression: α = (K + λI)⁻¹y, f(x) = Σαᵢk(x, xᵢ); with the linear kernel it is ordinary ridge in dual form.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Mercer, J. (1909). Functions of positive and negative type, and their connection with the theory of integral equations. *Philosophical Transactions of the Royal Society A*, 209, 415–446. https://doi.org/10.1098/rsta.1909.0016
- Aronszajn, N. (1950). Theory of reproducing kernels. *Transactions of the American Mathematical Society*, 68(3), 337–404. https://doi.org/10.1090/S0002-9947-1950-0051437-7
- Aizerman, M. A., Braverman, E. M., Rozonoer, L. I. (1964). Theoretical foundations of the potential function method in pattern recognition learning. *Automation and Remote Control*, 25, 821–837.
- Boser, B. E., Guyon, I. M., Vapnik, V. N. (1992). A training algorithm for optimal margin classifiers. *Proceedings of COLT '92*, 144–152. https://doi.org/10.1145/130385.130401
- Kimeldorf, G., Wahba, G. (1971). Some results on Tchebycheffian spline functions. *Journal of Mathematical Analysis and Applications*, 33(1), 82–95. https://doi.org/10.1016/0022-247X(71)90184-3
- Schölkopf, B., Herbrich, R., Smola, A. J. (2001). A generalized representer theorem. *COLT 2001*, LNCS 2111, 416–426. https://doi.org/10.1007/3-540-44581-1_27
- Schölkopf, B., Smola, A. J. (2002). *Learning with Kernels*. MIT Press.
- Shalev-Shwartz, S., Ben-David, S. (2014). *Understanding Machine Learning*. Cambridge University Press. Chapter 16 (kernel methods).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 9.3 (support vector machines and kernels).
- Rahimi, A., Recht, B. (2007). Random features for large-scale kernel machines. *Advances in Neural Information Processing Systems 20*.
- Jacot, A., Gabriel, F., Hongler, C. (2018). Neural tangent kernel: convergence and generalization in neural networks. *Advances in Neural Information Processing Systems*, 31. https://arxiv.org/abs/1806.07572
