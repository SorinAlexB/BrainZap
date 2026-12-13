# 2.19 Linear and quadratic programming and convex duality

> Track: **Deep** · Time: ~90 min · Prerequisites: [2.16 Convexity, Lagrange multipliers, KKT](../16-convexity-and-constrained-optimization/README.md), [2.6 Norms, inner products, and projections](../06-norms-inner-products-projections/README.md)
>
> You will be able to: prove weak duality from the minimax inequality, write the dual of a linear or quadratic program, check strong duality and complementary slackness numerically, compute convex conjugates and use the Fenchel–Young inequality, and derive the kernel form of ridge regression from conjugates.

**Origin.** John von Neumann proved the minimax theorem for matrix games in 1928 ([von Neumann 1928](#references)). Linear programming duality grew out of it in the late 1940s alongside George Dantzig's simplex method. Werner Fenchel introduced the conjugate of a convex function in 1949 ([Fenchel 1949](#references)). The presentation here follows [Boyd and Vandenberghe (2004), Chapters 4 and 5](#references) and [Deisenroth, Faisal and Ong (2020), Sections 7.2 and 7.3](#references).

## Why this matters

Support vector machines are quadratic programs, and their dual form is what makes kernels possible ([6.13](../../06-classical-ml/13-support-vector-machines/README.md)). Lasso, ridge, non-negative least squares and many fairness or resource-allocation constraints are LPs or QPs, and solvers report the dual variables, which are the prices of the constraints. Convex conjugates give the dual of regularized learning problems in one line: the kernel form of ridge regression, the softmax-and-log-sum-exp pair, and the derivation of many "dual" losses all come from them. This chapter extends the brief "Duality, briefly" paragraph of 2.16 into a working toolkit.

## Intuition

Take a constrained minimization. Each constraint can be "relaxed" by charging a price λ ≥ 0 per unit of violation. For fixed prices, minimizing the penalized objective over x gives a number. Because violating a constraint is now rewarded only if it pays off, but staying feasible costs nothing extra, that number is a **lower bound** on the true optimum, whatever the prices. The best lower bound over all prices is the **dual** problem. Duality is the claim that this is a game between a minimizer who picks x and an adversary who picks the prices, and that the order of play can only help the player who moves second.

```mermaid
flowchart LR
    P["Primal: min f(x) s.t. g(x) ≤ 0"] -->|"Lagrangian L(x, λ) = f + λᵀg"| L["L(x, λ), λ ≥ 0"]
    L -->|"min over x"| D["dual function q(λ) ≤ primal optimum"]
    D -->|"max over λ ≥ 0"| DP["Dual problem, always concave"]
```

## The idea, precisely

### The minimax inequality and weak duality

For any function φ(x, y),

```text
max_y min_x φ(x, y)  ≤  min_x max_y φ(x, y).
```

*Proof.* For any particular x′ and y′, min_x φ(x, y′) ≤ φ(x′, y′) ≤ max_y φ(x′, y). The left side depends only on y′ and the right side only on x′, so taking the maximum over y′ on the left and the minimum over x′ on the right keeps the inequality. ∎ (The player who moves second sees the other's choice and can only do better.)

Now consider the problem min f(x) subject to gᵢ(x) ≤ 0 and its Lagrangian ℒ(x, λ) = f(x) + Σλᵢgᵢ(x) with λ ≥ 0, from [2.16](../16-convexity-and-constrained-optimization/README.md). The inner maximum is max_{λ≥0} ℒ(x, λ) = f(x) when x is feasible and +∞ when some gᵢ(x) > 0, so min_x max_λ ℒ is exactly the primal problem. Swapping the order gives the **dual problem**:

```text
q(λ) = min_x ℒ(x, λ)  (the dual function),      d* = max_{λ ≥ 0} q(λ)  ≤  p* = min_x max_{λ ≥ 0} ℒ(x, λ).
```

That is **weak duality**: d* ≤ p*, always, for any problem. The difference p* − d* ≥ 0 is the **duality gap**. Two more facts: q is **concave** even if f and g are not convex, because q is a pointwise minimum of functions that are affine in λ; and an equality constraint h(x) = 0 is the pair h ≤ 0 and −h ≤ 0, whose two non-negative multipliers combine into one multiplier ν = λ⁺ − λ⁻ of *any* sign. When the problem is convex and Slater's condition holds, the gap is zero (strong duality), and KKT ([2.16](../16-convexity-and-constrained-optimization/README.md)) characterizes the solution.

### Linear programs

A **linear program** minimizes a linear function over a polyhedron. In inequality form:

```text
(P)   min cᵀx   subject to   A x ≤ b          (x ∈ ℝⁿ free; A is m×n)
```

Its Lagrangian is ℒ(x, λ) = cᵀx + λᵀ(Ax − b) = (c + Aᵀλ)ᵀx − bᵀλ. Minimizing over a free x gives −∞ unless the coefficient of x vanishes, so

```text
q(λ) = −bᵀλ  if  c + Aᵀλ = 0,  and −∞ otherwise.      (D)   max −bᵀλ   subject to   Aᵀλ = −c,  λ ≥ 0.
```

The dual is again an LP, with one variable per primal constraint. Weak duality is a one-line check: for feasible x and λ, cᵀx = −λᵀAx ≥ −λᵀb, because λ ≥ 0 and Ax ≤ b. For LPs strong duality holds whenever the primal has an optimal solution (no Slater condition needed), and then **complementary slackness** holds: λᵢ(aᵢᵀx − bᵢ) = 0 for every i, which says a constraint with a positive price must be tight, and a slack constraint has price zero. The multiplier λᵢ is the rate at which the optimal value changes per unit of constraint i: a "shadow price".

Worked example (written as a minimization): maximize 2x₁ + 3x₂ subject to x₁ + x₂ ≤ 4, x₁ + 3x₂ ≤ 6, x₁ ≤ 3.5, x₁ ≥ 0, x₂ ≥ 0. The best vertex is (3, 1), where the first two constraints are tight; Step 2 solves it.

### Quadratic programs

A **quadratic program** with positive definite Q:

```text
(QP)   min ½ xᵀQx + cᵀx   subject to   A x ≤ b.
```

With ℒ(x, λ) = ½xᵀQx + cᵀx + λᵀ(Ax − b), the minimum over x is at ∇ₓℒ = Qx + c + Aᵀλ = 0, that is x = −Q⁻¹(c + Aᵀλ). Substituting,

```text
q(λ) = −½ (c + Aᵀλ)ᵀ Q⁻¹ (c + Aᵀλ) − bᵀλ,        dual:  max_{λ ≥ 0} q(λ).
```

The dual is a concave QP with only the simple constraint λ ≥ 0, so it is usually the easier problem, and the primal solution is recovered from x = −Q⁻¹(c + Aᵀλ). The soft-margin SVM is a QP in the weights, bias and slack variables, and its dual has one variable per training point with box constraints; [6.13](../../06-classical-ml/13-support-vector-machines/README.md) writes both forms out.

### Convex conjugates

For a function f, its **convex conjugate** is

```text
f*(s) = sup_x ( sᵀx − f(x) ).
```

Geometrically, among all lines (hyperplanes) of slope s, f*(s) says how far down the one that touches the graph of f from below sits: its intercept at x = 0 is −f*(s). Because f* is a supremum of functions that are affine in s, it is always convex. Directly from the definition:

- **Fenchel–Young inequality:** f(x) + f*(s) ≥ sᵀx for all x, s. For a differentiable convex f, equality holds exactly when s = ∇f(x).
- **Biconjugate:** f** ≤ f always. f** = f exactly when f is convex and closed (lower semicontinuous); otherwise f** is the **convex envelope**, the largest convex function below f.

Examples (each obtained by setting the gradient of sᵀx − f(x) to zero):

| f(x) | f*(s) | Where the sup is attained |
| --- | --- | --- |
| ½‖x‖² | ½‖s‖² (self-conjugate) | x = s |
| ½xᵀQx, Q ≻ 0 | ½sᵀQ⁻¹s | x = Q⁻¹s |
| eˣ | s log s − s (s > 0) | x = log s |
| Σᵢxᵢ log xᵢ on the probability simplex | log Σᵢ exp(sᵢ) | x = softmax(s) |
| a norm ‖x‖ | 0 if ‖s‖\* ≤ 1, else +∞ | x = 0 |

Here ‖s‖\* = sup over ‖x‖ ≤ 1 of sᵀx is the **dual norm**. For the norm row: if ‖s‖\* ≤ 1 then sᵀx ≤ ‖x‖, so the supremum is at most 0 and is reached at x = 0; if ‖s‖\* > 1 some x with ‖x‖ = 1 has sᵀx > 1, and scaling t·x gives t(sᵀx − 1) → ∞. The simplex row is the pair that links the entropy of [3.14](../../03-probability-and-statistics/14-information-theory/README.md) to the log-sum-exp and softmax of [2.17](../17-numerical-stability/README.md).

### Ridge regression through conjugates

Conjugates turn a regularized problem into its dual almost mechanically. Write the ridge problem as min over w of f(Xw) + g(w) with f(z) = ½‖z − y‖² and g(w) = (λ/2)‖w‖². Introduce z = Xw with a multiplier α:

```text
ℒ(w, z, α) = f(z) + g(w) + αᵀ(Xw − z)
q(α) = inf_z ( f(z) − αᵀz ) + inf_w ( g(w) + αᵀXw ) = −f*(α) − g*(−Xᵀα).
```

For these f and g, f*(α) = αᵀy + ½‖α‖² and g*(s) = ‖s‖²/(2λ). Setting the gradient of q to zero gives α = −(I + XXᵀ/λ)⁻¹y, and the primal weights come back as w = −Xᵀα/λ = Xᵀ(λI + XXᵀ)⁻¹y. This is the **kernel form of ridge regression**: it needs only the n×n Gram matrix XXᵀ, never the d×d matrix XᵀX, so it is the form to use when features outnumber samples and the form that generalizes to kernels ([7.3](../../07-statistical-learning-theory/03-kernels-and-rkhs/README.md)).

## Build it

All code is in [`src/convex_duality.py`](src/convex_duality.py).

### Step 1: the minimax inequality

```python
import numpy as np
from convex_duality import (biconjugate_grid, conjugate_grid, lp_dual, lp_primal, minimax_gap, qp_dual,
                            qp_primal, ridge_dual, ridge_primal)

rng = np.random.default_rng(0)
gaps = []
for _ in range(1000):
    Phi = rng.normal(size=(6, 8))                 # a random payoff table: rows are x, columns are y
    low, high = minimax_gap(Phi)
    gaps.append(high - low)
print("max_y min_x <= min_x max_y in all 1000 tables:", min(gaps) >= 0, " smallest gap:", round(min(gaps), 3))
saddle = np.array([[1.0, 2.0], [0.0, 3.0]])       # this table has a saddle point: both sides equal
print("table with a saddle point:", minimax_gap(saddle))
```

Expected output:

```text
max_y min_x <= min_x max_y in all 1000 tables: True  smallest gap: 0.0
table with a saddle point: (2.0, 2.0)
```

### Step 2: an LP and its dual

```python
A = np.array([[1.0, 1.0], [1.0, 3.0], [1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]])   # the last two rows encode x >= 0
b = np.array([4.0, 6.0, 3.5, 0.0, 0.0])
c = np.array([-2.0, -3.0])                         # minimize -(2 x1 + 3 x2)

x_star, p_star = lp_primal(c, A, b)
lam, d_star = lp_dual(c, A, b)
print("primal optimum:", np.round(x_star, 6), " value:", round(p_star, 6))
print("dual multipliers:", np.round(lam, 6), " dual value:", round(d_star, 6))
print("strong duality (gap = 0):", np.isclose(p_star, d_star))
print("complementary slackness lam_i (a_i x - b_i):", np.round(lam * (A @ x_star - b), 10) + 0.0)
print("stationarity c + A^T lam:", np.round(c + A.T @ lam, 10) + 0.0)
```

Expected output:

```text
primal optimum: [3. 1.]  value: -9.0
dual multipliers: [1.5 0.5 0.  0.  0. ]  dual value: -9.0
strong duality (gap = 0): True
complementary slackness lam_i (a_i x - b_i): [0. 0. 0. 0. 0.]
stationarity c + A^T lam: [0. 0.]
```

Only the two tight constraints have positive prices (1.5 and 0.5). The bound x₁ ≤ 3.5 is slack, so its price is zero; raising the first right-hand side from 4 to 4 + δ, for small δ, lowers the minimized objective by exactly 1.5δ (HiGHS reports the same sensitivities in Use it).

### Step 3: a QP and its dual

```python
Q = np.array([[2.0, 0.5], [0.5, 1.0]])
cq = np.array([-3.0, -1.0])
Aq = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])    # x1 + x2 <= 1, x >= 0
bq = np.array([1.0, 0.0, 0.0])

xq, pq = qp_primal(Q, cq, Aq, bq)
lam_q, dq, x_from_dual = qp_dual(Q, cq, Aq, bq)
print("primal x:", np.round(xq, 5) + 0.0, " value:", round(pq, 6))
print("dual   lam:", np.round(lam_q, 5), " value:", round(dq, 6), " x from dual:", np.round(x_from_dual, 5) + 0.0)
print("gap:", abs(pq - dq) < 1e-6)

# a random QP: the gap closes, and x recovered from the dual solves the primal
r = np.random.default_rng(1)
M = r.normal(size=(4, 4)); Q4 = M @ M.T + np.eye(4)
c4, A4, b4 = r.normal(size=4), r.normal(size=(6, 4)), r.uniform(0.5, 2, size=6)
x4, p4 = qp_primal(Q4, c4, A4, b4)
lam4, d4, xd4 = qp_dual(Q4, c4, A4, b4)
print("random QP: gap below 1e-6:", abs(p4 - d4) < 1e-6, " same x:", np.allclose(x4, xd4, atol=1e-4))
```

Expected output:

```text
primal x: [1. 0.]  value: -2.0
dual   lam: [1.  0.  0.5]  value: -2.0  x from dual: [1. 0.]
gap: True
random QP: gap below 1e-6: True  same x: True
```

### Step 4: conjugates on a grid, and the convex envelope

```python
grid = np.linspace(-8, 8, 160001)
s = np.array([-1.5, 0.0, 0.7, 2.0])
print("f = x^2/2        :", np.round(conjugate_grid(lambda x: 0.5 * x**2, s, grid), 4), " vs s^2/2:", np.round(0.5 * s**2, 4))
pos = np.array([0.5, 1.0, 2.0, 4.0])
print("f = exp(x)       :", np.round(conjugate_grid(np.exp, pos, grid), 4), " vs s log s - s:", np.round(pos * np.log(pos) - pos, 4))
print("f = |x| (norm)   :", np.round(conjugate_grid(np.abs, np.array([0.0, 0.5, 1.0, 1.5]), np.linspace(-8, 8, 16001)), 2),
      " (0 inside the dual ball |s| <= 1, growing with the grid outside it)")

t = np.linspace(0, 1, 2001)                        # simplex in R^2: x = (t, 1 - t), f = sum x log x
ent = lambda tt: tt * np.log(np.clip(tt, 1e-300, None)) + (1 - tt) * np.log(np.clip(1 - tt, 1e-300, None))
sv = np.array([0.3, -1.0])
lse = np.max(sv[0] * t + sv[1] * (1 - t) - ent(t))
print("neg-entropy conjugate:", round(float(lse), 5), " log-sum-exp:", round(float(np.log(np.exp(sv).sum())), 5))

double_well = lambda x: (x**2 - 1) ** 2
g2 = np.linspace(-2, 2, 801)
env = biconjugate_grid(double_well, g2, np.linspace(-40, 40, 8001))
print("f at x = 0:", double_well(0.0), " f** at x = 0:", round(float(env[400]), 4), "(convex envelope is 0 on [-1, 1])")
i15 = int(np.argmin(np.abs(g2 - 1.5)))
print("f** equals f at x = 1.5:", np.isclose(env[i15], double_well(1.5), atol=1e-2), "  f** <= f everywhere:", bool((env <= double_well(g2) + 1e-9).all()))
```

Expected output:

```text
f = x^2/2        : [1.125 0.    0.245 2.   ]  vs s^2/2: [1.125 0.    0.245 2.   ]
f = exp(x)       : [-0.8466 -1.     -0.6137  1.5452]  vs s log s - s: [-0.8466 -1.     -0.6137  1.5452]
f = |x| (norm)   : [0. 0. 0. 4.]  (0 inside the dual ball |s| <= 1, growing with the grid outside it)
neg-entropy conjugate: 0.54101  log-sum-exp: 0.54101
f at x = 0: 1.0  f** at x = 0: 0.0 (convex envelope is 0 on [-1, 1])
f** equals f at x = 1.5: True   f** <= f everywhere: True
```

### Step 5: ridge regression, primal and dual

```python
X = rng.normal(size=(8, 20))                       # more features than samples
y = rng.normal(size=8)
lam_r = 0.7
w_primal = ridge_primal(X, y, lam_r)
alpha, d_val, w_dual = ridge_dual(X, y, lam_r)
p_val = 0.5 * np.sum((X @ w_primal - y) ** 2) + 0.5 * lam_r * w_primal @ w_primal
print("primal and dual optimal values equal:", np.isclose(p_val, d_val))
print("weights from the dual match the normal equations:", np.allclose(w_primal, w_dual))
print("shapes: primal system", (X.shape[1], X.shape[1]), " dual system", (X.shape[0], X.shape[0]))
```

Expected output:

```text
primal and dual optimal values equal: True
weights from the dual match the normal equations: True
shapes: primal system (20, 20)  dual system (8, 8)
```

## Use it

SciPy's `linprog` (HiGHS) returns the dual variables it computed, called `marginals`; compare with our independent dual LP. For the QP, `trust-constr` is a second primal solver.

```python
from scipy.optimize import LinearConstraint, linprog, minimize

res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * 2, method="highs")
print("HiGHS duals (sign: d value / d b):", np.round(res.ineqlin.marginals, 6) + 0.0, " equal to -lambda:", np.allclose(-res.ineqlin.marginals, lam))

qp = minimize(lambda v: 0.5 * v @ Q @ v + cq @ v, np.array([0.2, 0.2]), jac=lambda v: Q @ v + cq, method="trust-constr",
              constraints=[LinearConstraint(Aq, -np.inf, bq)])
print("trust-constr agrees with our QP solvers (to 3 decimals):", np.allclose(qp.x, xq, atol=2e-3))
```

Expected output:

```text
HiGHS duals (sign: d value / d b): [-1.5 -0.5  0.   0.   0. ]  equal to -lambda: True
trust-constr agrees with our QP solvers (to 3 decimals): True
```

## Common mistakes

- **Expecting equality always.** Weak duality (d\* ≤ p\*) is unconditional; strong duality needs convexity plus a constraint qualification such as Slater's condition (LPs need only feasibility). Non-convex problems routinely have a positive gap.
- **Wrong sign conventions.** Constraints are g(x) ≤ 0 with λ ≥ 0, and the Lagrangian adds λg. SciPy's `minimize` writes inequalities as fun(x) ≥ 0, and `linprog` reports marginals as the derivative of the optimum with respect to b (so −λ here). Verify with complementary slackness.
- **Forgetting that the dual function can be −∞.** In an LP, q(λ) = −∞ unless c + Aᵀλ = 0; that equation is a dual constraint, not a detail.
- **Treating the grid conjugate as exact.** A maximum over a finite grid under-estimates the supremum, and where f\* is +∞ the grid value just grows with the grid. Use the closed forms where you can and grid values only to check them.
- **Taking f\*\* = f for any f.** That holds for closed convex f only; for the double well, f\*\* is the flat convex envelope.

## Summary

- max_y min_x φ ≤ min_x max_y φ; applied to the Lagrangian it gives weak duality d\* ≤ p\*. The dual function is concave even for non-convex problems; equality constraints get multipliers of any sign.
- LP: min cᵀx s.t. Ax ≤ b has dual max −bᵀλ s.t. Aᵀλ = −c, λ ≥ 0; strong duality and complementary slackness hold at optimal solutions, and λ are shadow prices.
- QP with Q ≻ 0: the dual is max over λ ≥ 0 of −½(c + Aᵀλ)ᵀQ⁻¹(c + Aᵀλ) − bᵀλ, and the primal solution is x = −Q⁻¹(c + Aᵀλ). SVMs are QPs.
- The conjugate f\*(s) = sup(sᵀx − f(x)) is always convex; Fenchel–Young gives f(x) + f\*(s) ≥ sᵀx; f\*\* = f for closed convex f and the convex envelope otherwise. ½‖x‖² is self-conjugate, negative entropy pairs with log-sum-exp, a norm pairs with the indicator of the dual-norm ball.
- Ridge regression's dual, found with conjugates, is the kernel form w = Xᵀ(λI + XXᵀ)⁻¹y.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100, 295–320. https://doi.org/10.1007/BF01448847
- Fenchel, W. (1949). On conjugate convex functions. *Canadian Journal of Mathematics*, 1, 73–77. https://doi.org/10.4153/CJM-1949-007-x
- Boyd, S., Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press. Chapter 4 (convex problems, LP and QP), Chapter 5 (duality), Section 3.3 (conjugate functions). https://web.stanford.edu/~boyd/cvxbook/
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Sections 7.2 (constrained optimization and Lagrange multipliers), 7.3.1 (linear programming), 7.3.2 (quadratic programming) and 7.3.3 (Legendre–Fenchel transform and convex conjugate).
- SciPy documentation. `scipy.optimize.linprog` and `scipy.optimize.minimize`. https://docs.scipy.org/doc/scipy/reference/optimize.html
