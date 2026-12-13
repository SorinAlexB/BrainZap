# 2.16 Convexity, Lagrange multipliers, KKT

> Track: **Deep** · Time: ~90 min · Prerequisites: [2.15 Optimization and gradient descent](../15-gradient-descent/README.md), [2.11 The chain rule and Jacobians](../11-chain-rule-and-jacobians/README.md), [2.12 Matrix calculus](../12-matrix-calculus/README.md)
>
> You will be able to: decide whether a function is convex and say why that guarantees a global minimum, solve equality-constrained problems with Lagrange multipliers, write down and check the KKT conditions for inequality constraints, and solve small constrained problems both by hand and with SciPy.

**Origin.** Joseph-Louis Lagrange introduced multipliers for constrained problems in mechanics in his *Mécanique analytique* (1788). The conditions for inequality constraints were stated by William Karush in his 1939 master's thesis at the University of Chicago and independently by Harold Kuhn and Albert Tucker in 1951; they are now called the KKT conditions ([Kuhn and Tucker 1951](#references); [Boyd and Vandenberghe 2004, §5.5](#references)).

## Why this matters

Two questions come up whenever you fit a model. First: is the minimum gradient descent found the best one, or only a local dip? For convex losses (linear and logistic regression, SVMs, lasso) the answer is "the best one", and this chapter proves it. Second: what if the parameters must obey rules? Probabilities must be non-negative and sum to 1; a support vector machine maximizes a margin subject to classifying the data correctly; a constrained policy update in reinforcement learning limits how far the policy moves. Lagrange multipliers and the KKT conditions turn such problems into equations you can solve, and they explain where results like "the softmax is the maximum-entropy distribution" and "only support vectors matter" come from.

## Intuition

**Convexity.** A function is convex if the straight line between any two points on its graph never dips below the graph: a bowl, not an egg carton. On a bowl, any point where the ground is flat is the bottom. On an egg carton, a flat point might be the bottom of one cup among many.

**Constraints.** You want the lowest point of a hilly park, but you must stay on a straight path. Walk along the path. At the lowest point of the path, the path must be level, so the downhill direction of the park (−∇f) has no component along the path: it points straight across it. The direction straight across the path is the gradient of the constraint function. "The two gradients are parallel" is the Lagrange condition.

## The idea, precisely

### Convex sets and convex functions

A set C is **convex** if the segment between any two of its points stays inside C: for x, y in C and 0 ≤ t ≤ 1, t x + (1 − t) y is in C. Balls, half-spaces {x : aᵀx ≤ c}, and the probability simplex {p : pᵢ ≥ 0, Σ pᵢ = 1} are convex; an annulus is not.

A function f defined on a convex set is **convex** if, for all x, y and 0 ≤ t ≤ 1,

```text
f(t x + (1 − t) y) ≤ t f(x) + (1 − t) f(y).          (the chord lies above the graph)
```

The chord condition has a picture: the **epigraph** of f, the set of points on or above its graph, epi f = {(x, t) : t ≥ f(x)}, is a convex set exactly when f is a convex function. This is how convex sets and convex functions are tied together, and it is what supporting hyperplanes (and the conjugate of [2.19](../19-lp-qp-and-convex-duality/README.md)) are drawn against. A function is **strictly convex** if the inequality is strict for x ≠ y and 0 < t < 1. For differentiable f two equivalent tests are often easier ([Boyd and Vandenberghe 2004, §3.1](#references)):

```text
first order:   f(y) ≥ f(x) + ∇f(x)ᵀ (y − x)   for all x, y     (every tangent plane lies below the graph)
second order:  the Hessian H(x) is positive semidefinite for all x   (all eigenvalues ≥ 0)
```

**Why convexity makes optimization easy.** If ∇f(x*) = 0, the first-order condition gives f(y) ≥ f(x*) + 0 for every y: **any stationary point of a convex function is a global minimum**. More generally, any local minimum is global: if some y had f(y) < f(x*), the chord condition would put points arbitrarily close to x* (on the segment towards y) below f(x*), so x* would not be a local minimum. A strictly convex function has at most one minimizer.

Convex functions you will meet, with the reason:

| Function | Why convex |
| --- | --- |
| aᵀx + c | linear: the chord condition holds with equality |
| ‖x‖ (any norm) | triangle inequality and scaling |
| ‖Ax − b‖² (least squares) | Hessian 2AᵀA is positive semidefinite |
| eˣ, −log x (x > 0), x log x (x > 0) | second derivatives eˣ, 1/x², 1/x are positive |
| logsumexp(z) | Hessian diag(p) − ppᵀ is positive semidefinite (p = softmax(z)) |
| logistic loss log(1 + e^(−y wᵀx)) | a convex function (log(1 + eᵘ)) of a linear function of w |
| max(0, 1 − y wᵀx) (hinge loss) | maximum of two linear functions |

The rules used in that table: a non-negative weighted sum of convex functions is convex, a convex function of an affine function (Ax + b) is convex, and the pointwise maximum of convex functions is convex. A neural network's loss as a function of its weights is in general **not** convex; there, gradient descent finds a good stationary point, not a certified global one.

**Jensen's inequality.** Applying the chord condition to many points with weights that sum to 1 gives f(Σ tᵢ xᵢ) ≤ Σ tᵢ f(xᵢ), and in the limit f(E[X]) ≤ E[f(X)] for a random variable X. Variational inference ([7.9](../../07-statistical-learning-theory/09-variational-inference/README.md)) uses it to bound an intractable log-likelihood, since log is concave (−log is convex).

### Equality constraints: Lagrange multipliers

Problem: minimize f(x) subject to h(x) = 0, with f, h: ℝⁿ → ℝ differentiable. At a solution x* where ∇h(x*) ≠ 0:

1. Any direction t in which we can move while staying on the constraint satisfies ∇h(x*)·t = 0 (h does not change to first order).
2. At a constrained minimum, f cannot decrease to first order in any such direction, so ∇f(x*)·t = 0 for all those t.
3. The vectors perpendicular to every such t are exactly the multiples of ∇h(x*). Hence ∇f(x*) = −λ ∇h(x*) for some number λ.

Define the **Lagrangian** ℒ(x, λ) = f(x) + λ h(x). The condition is that ℒ is stationary in both arguments:

```text
∇ₓ ℒ = ∇f(x) + λ ∇h(x) = 0,        ∂ℒ/∂λ = h(x) = 0.
```

That is n + 1 equations for n + 1 unknowns. With several constraints h₁, ..., h_m, add one multiplier per constraint: ℒ = f + Σⱼ λⱼ hⱼ. These conditions are necessary, not sufficient: they also hold at constrained maxima and saddles, so check the candidates (for convex f and affine h, any solution is a global minimum).

**Worked example 1: the closest point on a line.** Minimize x² + y² subject to x + 2y = 5.

```text
ℒ = x² + y² + λ (x + 2y − 5)
∂ℒ/∂x = 2x + λ = 0       ⇒ x = −λ/2
∂ℒ/∂y = 2y + 2λ = 0      ⇒ y = −λ
constraint: −λ/2 − 2λ = 5 ⇒ λ = −2,  so (x, y) = (1, 2) and f = 5.
```

Check: the distance from the origin to the line x + 2y = 5 is 5/√(1² + 2²) = √5, and √5² = 5. In general, the closest point to the origin on aᵀx = c is x = c a/‖a‖².

**What λ means.** Change the constraint to x + 2y = c. The optimal value is c²/5, whose derivative at c = 5 is 2 = −λ. In general the multiplier measures how fast the best achievable value changes when the constraint is relaxed: it is the "price" of the constraint. Economists call it a shadow price.

**Worked example 2: maximum entropy gives the softmax.** Among all distributions p over values v₁, ..., v_k with a given mean m, which one has the largest entropy H(p) = −Σ pᵢ log pᵢ? Minimize −H subject to Σ pᵢ = 1 and Σ pᵢ vᵢ = m:

```text
ℒ = Σ pᵢ log pᵢ + λ (Σ pᵢ − 1) − θ (Σ pᵢ vᵢ − m)
∂ℒ/∂pᵢ = log pᵢ + 1 + λ − θ vᵢ = 0     ⇒     pᵢ = e^(θ vᵢ) / e^(1 + λ).
```

The normalization constraint fixes e^(1+λ) = Σⱼ e^(θ vⱼ), so p = softmax(θ v): an exponential-family distribution, and with no mean constraint (θ = 0), the uniform one. θ is chosen to hit the mean m. This is why softmax outputs and Boltzmann distributions appear whenever a model must be "as uncertain as possible given what it knows" ([Jaynes 1957](#references)). The non-negativity constraints pᵢ ≥ 0 turn out to be inactive, because log pᵢ → −∞ as pᵢ → 0 pushes the optimum away from 0.

**Worked example 3: eigenvectors.** Maximize xᵀAx (A symmetric) subject to ‖x‖² = 1. ℒ = xᵀAx − λ(xᵀx − 1) gives 2Ax − 2λx = 0: x must be an eigenvector, and the value xᵀAx = λ is its eigenvalue. The maximum is the top eigenvalue. This is exactly the problem principal component analysis solves ([6.15](../../06-classical-ml/15-pca/README.md)).

### Inequality constraints: the KKT conditions

Problem: minimize f(x) subject to gᵢ(x) ≤ 0 for i = 1..m and hⱼ(x) = 0 for j = 1..p. The Lagrangian is ℒ = f + Σ μᵢ gᵢ + Σ λⱼ hⱼ, and the **KKT conditions** at a point x with multipliers μ, λ are

```text
stationarity:              ∇f(x) + Σ μᵢ ∇gᵢ(x) + Σ λⱼ ∇hⱼ(x) = 0
primal feasibility:        gᵢ(x) ≤ 0,  hⱼ(x) = 0
dual feasibility:          μᵢ ≥ 0
complementary slackness:   μᵢ gᵢ(x) = 0     for every i
```

Read complementary slackness as a pair of cases for each inequality: either it is **inactive** (gᵢ < 0, the solution is strictly inside, and then μᵢ = 0, so the constraint plays no role) or it is **active** (gᵢ = 0, the solution sits on the boundary, and μᵢ ≥ 0 says the objective wants to push outwards through it). The sign condition μᵢ ≥ 0 is what distinguishes an inequality from an equality: the constraint can push you back in, never pull you out.

When are the KKT conditions enough? If f and every gᵢ are convex, every hⱼ is affine, and some point satisfies all inequalities strictly (**Slater's condition**), then x is optimal **if and only if** there are multipliers satisfying KKT ([Boyd and Vandenberghe 2004, §5.5.3](#references)). For non-convex problems they are necessary at a minimum (under a regularity condition) but not sufficient.

**Worked example 4.** Minimize (x − 2)² + (y − 1)² subject to x + y ≤ c.

Case c = 4. The unconstrained minimum (2, 1) has x + y = 3 ≤ 4. Try "inactive": μ = 0, and stationarity gives (2, 1). Feasible, μ ≥ 0, μ·g = 0. Done: the constraint does not matter.

Case c = 2. Now (2, 1) is infeasible (3 > 2), so try "active": x + y = 2 with

```text
stationarity:  2(x − 2) + μ = 0,   2(y − 1) + μ = 0    ⇒  x − 2 = y − 1  ⇒  x = y + 1
active:        (y + 1) + y = 2                         ⇒  y = 0.5, x = 1.5
multiplier:    μ = −2(x − 2) = 1 ≥ 0                   ✓
```

The solution (1.5, 0.5) is the projection of (2, 1) onto the half-plane, and μ = 1 is again a price: the optimal value (3 − c)²/2 has derivative −1 at c = 2, which is −μ.

### Duality, briefly

For each μ ≥ 0, minimizing ℒ(x, μ) over x without constraints gives a number q(μ) that is never above the true optimum (**weak duality**), because on the feasible set μᵢgᵢ ≤ 0. Maximizing q over μ ≥ 0 is the **dual problem**, and under Slater's condition its value equals the original optimum (**strong duality**). Linear and quadratic programs, the minimax proof of weak duality, and convex conjugates are worked out in [2.19](../19-lp-qp-and-convex-duality/README.md). Support vector machines (Part 6) are usually solved through their dual, which is where the "support vectors" (points with μᵢ > 0, that is, active constraints) come from.

## Build it

The functions live in [`src/convex_constrained.py`](src/convex_constrained.py).

### Step 1: testing convexity

The chord inequality can be tested at random points. A single violation proves a function is not convex; no violation in many trials is only evidence. The Hessian test is a proof when you can check it everywhere.

```python
import numpy as np

from convex_constrained import chord_violation, is_psd

sample_1d = lambda r: r.uniform(-3, 3, size=1)
sample_3d = lambda r: r.normal(size=3) * 2

candidates = {
    "x^2 + e^x": (lambda x: float(x[0] ** 2 + np.exp(x[0])), sample_1d),
    "sin(x)": (lambda x: float(np.sin(x[0])), sample_1d),
    "x^3": (lambda x: float(x[0] ** 3), sample_1d),
    "logsumexp(z)": (lambda z: float(np.log(np.sum(np.exp(z)))), sample_3d),
    "|z|_1": (lambda z: float(np.sum(np.abs(z))), sample_3d),
}
for name, (f, sampler) in candidates.items():
    gap = chord_violation(f, sampler)
    print(f"{name:<14} worst chord gap {gap:>9.1e} -> {'NOT convex' if gap > 1e-12 else 'no violation found'}")

z = np.array([1.0, -0.5, 2.0])
p = np.exp(z) / np.exp(z).sum()
print("logsumexp Hessian diag(p) - pp^T is PSD:", is_psd(np.diag(p) - np.outer(p, p)))
```

Expected output:

```text
x^2 + e^x      worst chord gap  -1.0e-07 -> no violation found
sin(x)         worst chord gap   1.2e+00 -> NOT convex
x^3            worst chord gap   1.3e+01 -> NOT convex
logsumexp(z)   worst chord gap  -3.4e-06 -> no violation found
|z|_1          worst chord gap   2.7e-15 -> no violation found
logsumexp Hessian diag(p) - pp^T is PSD: True
```

A gap of 10⁻¹⁵ is floating-point rounding, which is why the test uses a threshold of 10⁻¹². sin and x³ are convex on part of the interval (x³ for x ≥ 0) but not on all of it, and one bad chord is enough.

### Step 2: Lagrange multipliers, checked against a solver

Solve worked example 1 with the formula, then with SciPy's SLSQP, a general solver for smooth constrained problems. Then check the multiplier's meaning by moving the constraint.

```python
from scipy.optimize import minimize

from convex_constrained import closest_point_on_hyperplane

a, c = np.array([1.0, 2.0]), 5.0
x_lagrange, lam = closest_point_on_hyperplane(a, c)
res = minimize(lambda x: x @ x, x0=np.zeros(2), method="SLSQP",
               constraints=[{"type": "eq", "fun": lambda x: a @ x - c}])
print("Lagrange:", x_lagrange, " lambda =", lam)
print("SLSQP:   ", np.round(res.x, 6))

value = lambda c_: closest_point_on_hyperplane(a, c_)[0] @ closest_point_on_hyperplane(a, c_)[0]
eps = 1e-6
print(f"d(optimal value)/dc = {(value(c + eps) - value(c - eps)) / (2 * eps):.6f},  -lambda = {-lam}")
```

Expected output:

```text
Lagrange: [1. 2.]  lambda = -2.0
SLSQP:    [1. 2.]
d(optimal value)/dc = 2.000000,  -lambda = 2.0
```

### Step 3: maximum entropy with a mean constraint

A six-sided die whose average roll is 4.5 instead of 3.5. Which distribution over the faces assumes the least beyond that fact? The Lagrange solution says pᵢ ∝ e^(θ i); find θ by bisection, then confirm with a direct numerical maximization of entropy.

```python
from convex_constrained import entropy, max_entropy_with_mean

faces = np.arange(1, 7)
p_me, theta = max_entropy_with_mean(faces, 4.5)
print("max-entropy p:", np.round(p_me, 4), f" theta = {theta:.4f}", f" mean = {p_me @ faces:.4f}")

res = minimize(lambda q: -entropy(q), x0=np.full(6, 1 / 6), method="SLSQP",
               bounds=[(1e-9, 1)] * 6,
               constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1},
                            {"type": "eq", "fun": lambda q: q @ faces - 4.5}])
print("SLSQP p:      ", np.round(res.x, 4))
other = np.array([0, 0, 0, 0.5, 0.5, 0])          # also has mean 4.5
print(f"entropy: max-ent {entropy(p_me):.4f}, SLSQP {entropy(res.x):.4f}, the 4-or-5 die {entropy(other):.4f}")
```

Expected output:

```text
max-entropy p: [0.0544 0.0788 0.1142 0.1654 0.2398 0.3475]  theta = 0.3710  mean = 4.5000
SLSQP p:       [0.0544 0.0788 0.1142 0.1655 0.2398 0.3475]
entropy: max-ent 1.6136, SLSQP 1.6136, the 4-or-5 die 0.6931
```

### Step 4: KKT by hand and by solver

Worked example 4 for both values of c. SLSQP reports the solution; we compute the multiplier from stationarity and check all four conditions.

```python
target = np.array([2.0, 1.0])
for c_ in [4.0, 2.0]:
    res = minimize(lambda v: np.sum((v - target) ** 2), x0=np.zeros(2), method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda v: c_ - v.sum()}],  # SciPy wants >= 0
                   tol=1e-12)
    x = res.x
    g = x.sum() - c_                                    # our convention: g(x) <= 0
    grad_f = 2 * (x - target)
    mu = -grad_f[0]                                    # stationarity: grad f + mu * (1, 1) = 0
    print(f"c = {c_}: x = {np.round(x, 6)}, g(x) = {round(g, 6) + 0.0:+.6f}, mu = {mu:.6f}, "
          f"stationarity residual = {np.abs(grad_f + mu).max():.1e}, mu*g = {mu * g:.1e}")
```

Expected output:

```text
c = 4.0: x = [2. 1.], g(x) = -1.000000, mu = 0.000000, stationarity residual = 2.0e-08, mu*g = -5.8e-09
c = 2.0: x = [1.5 0.5], g(x) = +0.000000, mu = 1.000000, stationarity residual = 4.3e-09, mu*g = -4.4e-16
```

### Step 5: non-negative least squares

Minimize ‖Ax − b‖² subject to x ≥ 0. Projected gradient descent takes an ordinary gradient step and then clips negative entries to 0, which is the projection onto the constraint set. The KKT conditions tell us when we are done: the multipliers are μ = ∇f(x) (stationarity, with constraints gᵢ = −xᵢ ≤ 0), and they must be non-negative and complementary to x.

```python
from scipy.optimize import nnls

from convex_constrained import nnls_kkt_residuals, projected_gradient_nnls

rng = np.random.default_rng(0)
A_m = rng.normal(size=(30, 6))
b_v = A_m @ np.array([1.0, -2.0, 0.0, 3.0, -1.0, 0.5]) + 0.1 * rng.normal(size=30)

x_pg = projected_gradient_nnls(A_m, b_v, steps=5000)
x_sp, _ = nnls(A_m, b_v)
print("projected GD:", np.round(x_pg, 5))
print("scipy nnls:  ", np.round(x_sp, 5))
print("KKT residuals:", {k: f"{v:.1e}" for k, v in nnls_kkt_residuals(A_m, b_v, x_pg).items()})
print("mu = grad f(x):", np.round(2 * A_m.T @ (A_m @ x_pg - b_v), 4) + 0.0)
```

Expected output:

```text
projected GD: [0.70855 0.      0.      3.14277 0.      0.21936]
scipy nnls:   [0.70855 0.      0.      3.14277 0.      0.21936]
KKT residuals: {'primal': '0.0e+00', 'dual': '7.1e-15', 'complementary': '2.2e-14'}
mu = grad f(x): [ 0.     88.334   0.3285  0.     39.2933  0.    ]
```

Three weights sit exactly at 0 with positive multipliers: those constraints are active, and the loss would fall further if those weights were allowed to go negative. The other three weights are free, with multiplier 0 up to rounding.

## Use it

You have used the two SciPy tools already: `scipy.optimize.minimize(method="SLSQP")` for small smooth problems with equality and inequality constraints (note that SciPy writes inequalities as `fun(x) >= 0`, the opposite sign to the KKT convention), and `scipy.optimize.nnls` for non-negative least squares. scikit-learn applies the same ideas inside its estimators: `LinearRegression(positive=True)` solves non-negative least squares, and `SVC` solves the SVM dual problem. Check that the first agrees with ours:

```python
from sklearn.linear_model import LinearRegression

sk = LinearRegression(positive=True, fit_intercept=False).fit(A_m, b_v)
print("sklearn positive=True:", np.round(sk.coef_, 5))
print("matches projected GD: ", np.allclose(sk.coef_, x_pg, atol=1e-6))
```

Expected output:

```text
sklearn positive=True: [0.70855 0.      0.      3.14277 0.      0.21936]
matches projected GD:  True
```

For larger convex problems, dedicated modelling tools such as CVXPY let you state the objective and constraints directly; they are not used in this book.

## Common mistakes

- **Calling a stationary point a global minimum without convexity.** ∇f = 0 is global optimality only for convex f. For a neural network it is not even a guarantee of a local minimum.
- **Getting the multiplier sign wrong for inequalities.** With ℒ = f + Σ μᵢ gᵢ and gᵢ ≤ 0, the multipliers must be ≥ 0. Writing the constraint as gᵢ ≥ 0 (as SciPy does) flips the sign. Fix one convention and convert at the boundary.
- **Forgetting complementary slackness.** Solving stationarity with every constraint active usually gives an infeasible or wrong point. Enumerate which constraints are active (or let a solver do it) and check each case.
- **Treating Lagrange conditions as sufficient.** They hold at constrained maxima and saddles too. Without convexity, compare the objective at every candidate.
- **Testing convexity only by sampling.** A random chord test can prove non-convexity but never convexity. Prove convexity with the Hessian or the composition rules.

## Summary

- Convex f: chords above the graph, tangents below it, Hessian positive semidefinite. Every local minimum is global, and any stationary point is a global minimum.
- Least squares, logistic and hinge losses, norms and logsumexp are convex; neural network losses are not.
- Lagrange: at a constrained optimum ∇f + Σ λⱼ∇hⱼ = 0. The multiplier is the rate at which the optimal value changes as the constraint moves (its sign depends on how the constraint is written). Maximum entropy with a mean constraint gives the softmax.
- KKT for gᵢ ≤ 0: stationarity, feasibility, μᵢ ≥ 0, μᵢgᵢ = 0. Each inequality is either inactive (μᵢ = 0) or active (gᵢ = 0).
- For convex problems with Slater's condition, KKT is necessary and sufficient; projected gradient descent and SLSQP solve small problems, and KKT residuals certify the answer.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Boyd, S., Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press. Chapters 2–3 (convex sets and functions), Chapter 5 (duality and the KKT conditions). https://web.stanford.edu/~boyd/cvxbook/
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. §7.2 (constrained optimization and Lagrange multipliers), §7.3 (convex optimization, including convex sets and the epigraph). https://mml-book.com
- Kuhn, H. W., Tucker, A. W. (1951). Nonlinear programming. *Proceedings of the Second Berkeley Symposium on Mathematical Statistics and Probability*, 481–492. University of California Press.
- Jaynes, E. T. (1957). Information theory and statistical mechanics. *Physical Review*, 106(4), 620–630. https://doi.org/10.1103/PhysRev.106.620
- Duchi, J., Shalev-Shwartz, S., Singer, Y., Chandra, T. (2008). Efficient projections onto the l1-ball for learning in high dimensions. *Proceedings of the 25th International Conference on Machine Learning*, 272–279. https://doi.org/10.1145/1390156.1390191
