# 2.15 Optimization and gradient descent

> Track: **Core** · Time: ~75 min · Prerequisites: [2.10 Partial derivatives and gradients](../10-partial-derivatives-and-gradients/README.md), [2.7 Eigenvalues and eigenvectors](../07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: implement gradient descent, predict from the curvature which learning rates converge, oscillate or diverge, explain why badly scaled features slow training, and speed it up with momentum.

**Origin.** Augustin-Louis Cauchy proposed the method of steepest descent in 1847 to solve systems of equations arising in astronomy ([Cauchy 1847](#references)). Boris Polyak added momentum, the "heavy ball" method, in 1964 ([Polyak 1964](#references)). Herbert Robbins and Sutton Monro's 1951 stochastic approximation method is the ancestor of the stochastic gradient descent that trains today's networks ([Robbins and Monro 1951](#references)).

## Why this matters

Training a model means finding parameters that make a loss small. For linear regression there is a formula; for logistic regression, neural networks and almost everything else there is not, and the parameters are found by walking downhill in small steps. The size of those steps, the **learning rate**, is the hyperparameter that most often decides whether training works. Too small and nothing happens for hours; a bit too large and the loss oscillates; larger still and it explodes to NaN. This chapter shows that all three behaviours are predictable from the curvature of the loss, which turns learning-rate tuning from superstition into reasoning.

## Intuition

Minimize f(x) = (x − 3)², whose minimum is x = 3. The derivative is f'(x) = 2(x − 3). One gradient descent step with learning rate η is

```text
x_new = x − η · 2(x − 3),      so      x_new − 3 = (1 − 2η)(x − 3).
```

The distance to the minimum is multiplied by the same factor 1 − 2η at every step. Start at x = 0 (distance −3):

| η | factor 1 − 2η | x after 1, 2, 3 steps | behaviour |
| --- | --- | --- | --- |
| 0.1 | 0.8 | 0.6, 1.08, 1.464 | slow, steady approach |
| 0.5 | 0 | 3, 3, 3 | lands on the minimum in one step |
| 0.9 | −0.8 | 5.4, 1.08, 4.536 | overshoots, oscillates, still converges |
| 1.0 | −1 | 6, 0, 6 | bounces forever |
| 1.1 | −1.2 | 6.6, −1.32, 8.184 | oscillates and diverges |

Everything depends on η times the curvature (here f'' = 2). Converging needs |1 − 2η| < 1, that is 0 < η < 1 = 2/f''. The rest of the chapter is this table in many dimensions.

## The idea, precisely

### The algorithm

To minimize a differentiable f: ℝᵈ → ℝ, start somewhere and repeat

```text
x_{k+1} = x_k − η ∇f(x_k)
```

until the gradient is tiny, the loss stops improving, or a step budget runs out. By [2.10](../10-partial-derivatives-and-gradients/README.md), −∇f is the direction of steepest descent. Near x, f(x − η∇f) ≈ f(x) − η‖∇f‖², so a small enough step always lowers f (if ∇f ≠ 0). How small is "small enough" depends on how quickly the gradient changes, which is curvature.

### Gradient descent on a quadratic

Any smooth function looks quadratic near a minimum: its second-order Taylor expansion is f(x* + h) ≈ f(x*) + ½ hᵀ H h, with H the Hessian at x* ([2.11](../11-chain-rule-and-jacobians/README.md); [2.13](../13-taylor-series-and-approximation/README.md) derives the expansion). So study

```text
f(x) = ½ xᵀ A x − bᵀ x,     A symmetric with eigenvalues 0 < μ = λ_min ≤ ... ≤ λ_max = L.
```

Its gradient is Ax − b, so the minimizer x* solves Ax* = b. Write the error as e_k = x_k − x*. Since ∇f(x_k) = A x_k − b = A e_k,

```text
e_{k+1} = e_k − η A e_k = (I − η A) e_k,     so     e_k = (I − η A)ᵏ e_0.
```

Expand e₀ in the eigenvectors of A ([2.7](../07-eigenvalues-and-eigenvectors/README.md)). Along eigenvector i, the error is multiplied by **1 − ηλᵢ** at every step: the one-variable table, once per eigen-direction. Therefore:

- **Convergence condition:** |1 − ηλᵢ| < 1 for every i, which means **0 < η < 2/L**. The steepest direction (largest eigenvalue) sets the limit.
- **Divergence:** with η > 2/L the error along the top eigenvector grows by |1 − ηL| > 1 per step, flipping sign each time. This is the "loss explodes to NaN" failure.
- **Speed:** the slowest direction decides how long it takes. With η just under 2/L, the flattest direction shrinks by 1 − ημ ≈ 1 − 2μ/L per step.

The best fixed rate balances the two extremes, |1 − ημ| = |1 − ηL|, giving

```text
η* = 2 / (μ + L),     contraction per step  (L − μ)/(L + μ) = (κ − 1)/(κ + 1),     κ = L/μ.
```

κ is the **condition number** of A (of the Hessian, for a general loss). With κ = 1 (a round bowl) one step reaches the minimum. With κ = 100 each step removes only about 2% of the error, so cutting the error by a factor of 10⁶ takes about ln(10⁶)/0.02 ≈ 690 steps. Geometrically, a large κ is a long narrow valley: the steep walls force a small η, and along the nearly flat valley floor such a small η crawls. The iterates zig-zag across the valley.

For a general (non-quadratic) loss the same rule holds with L the largest curvature anywhere: if every Hessian eigenvalue is at most L in size, any η in (0, 2/L) decreases f at every step. [2.13](../13-taylor-series-and-approximation/README.md) proves this as the descent lemma.

### Why feature scaling matters

For linear regression with mean squared error, the Hessian is (2/n)XᵀX. If one feature is measured in metres and another in millimetres, the columns of X differ in scale by 1,000, XᵀX has eigenvalues that differ by about 10⁶, and gradient descent crawls. Standardizing each feature (subtract the mean, divide by the standard deviation) makes κ close to 1 when features are not strongly correlated. This is the mathematical reason behind the advice "always scale your features before gradient descent".

### Adapting the step size: the bold driver

A fixed learning rate has to be small enough for the steepest direction, which wastes steps in the flat ones, and the right value is rarely known in advance. The simplest adaptive rule, called the **bold driver** heuristic, lets the loss decide. After every trial step x − η∇f(x):

- if the loss did not go up, **accept** the step and be bolder: η ← 1.1η (any factor a little above 1);
- if the loss went up, **reject** the step (go back to x) and be careful: η ← 0.5η, then try again.

The accepted values of f can never increase, because a step is kept only when it does not. The rule needs one extra function evaluation per step and no knowledge of the curvature: too large an initial η is cut down within a few rejections, and too small an η grows geometrically until it meets the stability limit 2/L. Near the limit the rule keeps probing slightly above and below it, so the learning rate hovers around a good value rather than converging to one. This is the same idea as backtracking line search ([Boyd and Vandenberghe 2004, §9.2](#references)), in a cruder form.

### Preconditioning

The speed of gradient descent on a quadratic is set by the condition number κ(A) = λ_max/λ_min of the Hessian. If we cannot change the problem, we can change the *coordinates*. Multiply the gradient by a fixed positive definite matrix P⁻¹, the **preconditioner**:

```text
x_{k+1} = x_k − η P⁻¹ ∇f(x_k) = x_k − η P⁻¹ (A x_k − b).
```

The fixed point is the same (A**x** = **b**), but the iteration now behaves according to the eigenvalues of P⁻¹A instead of A. The ideal choice P = A makes P⁻¹A = I (Newton's method in one step), but computing it costs a full solve. The cheap choice is the **diagonal (Jacobi) preconditioner** P = diag(A), the diagonal of the Hessian: it rescales each coordinate by its own curvature. The eigenvalues of P⁻¹A are those of the symmetric matrix P^{−1/2}AP^{−1/2}, which for P = diag(A) has ones on the diagonal.

Two links to things you have met. For least squares the Hessian is proportional to XᵀX, and dividing each coordinate by √(diag XᵀX) is the same as scaling every column of X to unit length, which is what *standardizing features* does (see "Why feature scaling matters" above): feature scaling is diagonal preconditioning applied to the data instead of to the optimizer. And optimizers like Adam ([8.8](../../08-deep-learning-core/08-optimizers/README.md)) divide each coordinate of the gradient by the square root of a running average of its squares, an estimate of a per-coordinate scale, which makes them adaptive diagonal preconditioners.

### Momentum

The heavy-ball method keeps a velocity v, a running sum of past steps:

```text
v_{k+1} = β v_k − η ∇f(x_k)
x_{k+1} = x_k + v_{k+1}             with 0 ≤ β < 1.
```

With β = 0 it is plain gradient descent. Along the valley floor the gradient keeps pointing the same way, so the velocity builds up, up to a factor 1/(1 − β) (10 times for β = 0.9). Across the valley the gradient flips sign every step, so successive contributions cancel and the zig-zag is damped. On a quadratic with condition number κ, Polyak showed that tuned values η = 4/(√L + √μ)² and β = ((√κ − 1)/(√κ + 1))² shrink the error by about (√κ − 1)/(√κ + 1) per step ([Polyak 1964](#references)). For κ = 100 that is 9/11 ≈ 0.82 instead of 0.98: about 10 times fewer steps. Momentum appears in nearly every deep learning optimizer, including Adam; [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md) covers them.

### Stochastic gradients, in one paragraph

A loss over n training examples is an average, L(w) = (1/n) Σᵢ ℓᵢ(w), so its gradient is the average of the n per-example gradients. For n in the millions, computing it exactly for every step is wasteful. **Stochastic gradient descent** (SGD) uses the average over a small random **mini-batch** instead: an unbiased but noisy estimate of the true gradient. The noise means a fixed learning rate no longer converges exactly; in practice the learning rate is decreased during training. [8.8](../../08-deep-learning-core/08-optimizers/README.md) treats SGD properly, including why the noise of a mini-batch gradient falls like 1/B.

## Build it

The functions live in [`src/gd_scratch.py`](src/gd_scratch.py).

### Step 1: gradient descent in one dimension

```python
import numpy as np


def gradient_descent(grad, x0, lr, steps, tol=None):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(steps):
        g = grad(x)
        if tol is not None and np.linalg.norm(g) < tol:
            break
        x = x - lr * g
        path.append(x.copy())
        if not np.all(np.isfinite(x)):
            break
    return np.array(path)


grad_1d = lambda x: 2 * (x - 3)
for lr in [0.1, 0.5, 0.9, 1.0, 1.1]:
    path = gradient_descent(grad_1d, [0.0], lr, 20)
    first = ", ".join(f"{v:.3f}" for v in path[1:4, 0])
    print(f"lr={lr}: first steps {first}  ...  after 20 steps x = {path[-1, 0]:.4f}")
```

Expected output:

```text
lr=0.1: first steps 0.600, 1.080, 1.464  ...  after 20 steps x = 2.9654
lr=0.5: first steps 3.000, 3.000, 3.000  ...  after 20 steps x = 3.0000
lr=0.9: first steps 5.400, 1.080, 4.536  ...  after 20 steps x = 2.9654
lr=1.0: first steps 6.000, 0.000, 6.000  ...  after 20 steps x = 0.0000
lr=1.1: first steps 6.600, -1.320, 8.184  ...  after 20 steps x = -112.0128
```

The first three values of each row match the table in the intuition section.

### Step 2: the learning-rate threshold in two dimensions

Build a quadratic with eigenvalues μ = 1 and L = 10 (κ = 10), with eigenvectors rotated by 30° so the valley is not aligned with the axes. Theory says: converge for η < 2/L = 0.2, best fixed rate η* = 2/11 ≈ 0.182.

```python
from gd_scratch import best_fixed_lr, gd_contraction, quadratic, steps_to_tolerance

A = quadratic([1.0, 10.0], angle=np.pi / 6)
b = np.array([1.0, 2.0])
x_star = np.linalg.solve(A, b)
grad_q = lambda x: A @ x - b
x0 = np.array([5.0, -5.0])

print(f"2/L = {2 / 10:.3f}, best fixed lr = {best_fixed_lr(A):.3f}")
print(f"{'lr':>6} {'factor/step':>12} {'steps to 1e-6':>14} {'final distance':>15}")
for lr in [0.01, 0.05, 0.1, best_fixed_lr(A), 0.199, 0.201]:
    path = gradient_descent(grad_q, x0, lr, 3000)
    k = steps_to_tolerance(path, x_star, 1e-6)
    dist = np.linalg.norm(path[-1] - x_star)
    print(f"{lr:>6.3f} {gd_contraction(A, lr):>12.4f} {str(k):>14} {dist:>15.2e}")
```

Expected output:

```text
2/L = 0.200, best fixed lr = 0.182
    lr  factor/step  steps to 1e-6  final distance
 0.010       0.9900           1044        1.57e-14
 0.050       0.9500            205        2.40e-15
 0.100       0.9000            100        1.60e-15
 0.182       0.8182             79        8.01e-16
 0.199       0.9900           1568        5.59e-13
 0.201       1.0100           None        6.40e+13
```

The measured behaviour follows the per-step factor max |1 − ηλᵢ|: far below 1 means fast, just below 1 means slow, above 1 means divergence. Crossing η = 2/L by 1% turns "converges" into "diverges".

### Step 3: badly scaled features

Two independent features, the second measured in units 100 times larger than the first. Compare gradient descent on the raw and on the standardized features, each with its own safe step η = 1/L.

```python
from gd_scratch import mse_and_grad

rng = np.random.default_rng(0)
n = 200
X_raw = np.column_stack([rng.normal(size=n), 100 * rng.normal(size=n)])
y = X_raw @ np.array([2.0, 0.03]) + 0.1 * rng.normal(size=n)
X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
y_c = y - y.mean()                       # centre y so no intercept is needed

for name, X in [("raw", X_raw - X_raw.mean(axis=0)), ("standardized", X_std)]:
    H = 2 / n * X.T @ X                  # Hessian of the mean squared error
    eig = np.linalg.eigvalsh(H)
    w_best = np.linalg.lstsq(X, y_c, rcond=None)[0]
    path = gradient_descent(lambda w: mse_and_grad(w, X, y_c)[1], np.zeros(2), 1 / eig.max(), 200_000)
    k = steps_to_tolerance(path, w_best, 1e-6 * np.linalg.norm(w_best))
    print(f"{name:>12}: condition number {eig.max() / eig.min():>9.1f}, steps to converge {k}")
```

Expected output:

```text
         raw: condition number   11426.5, steps to converge 157856
standardized: condition number       1.1, steps to converge 7
```

Same data, same model, same algorithm: the difference is the shape of the valley.

### Step 4: momentum

Back to a quadratic, now with κ = 100. Compare plain gradient descent at its best fixed rate with heavy-ball momentum at Polyak's tuned values, and with a common default, β = 0.9.

```python
from gd_scratch import heavy_ball_params, momentum_descent

A100 = quadratic([1.0, 100.0], angle=np.pi / 5)
x_star100 = np.linalg.solve(A100, b)
grad100 = lambda x: A100 @ x - b

lr_hb, beta_hb = heavy_ball_params(A100)
runs = {
    "GD, best fixed lr": gradient_descent(grad100, x0, best_fixed_lr(A100), 5000),
    f"momentum, tuned (lr={lr_hb:.4f}, beta={beta_hb:.3f})": momentum_descent(grad100, x0, lr_hb, beta_hb, 5000),
    "momentum, lr=0.01, beta=0.9": momentum_descent(grad100, x0, 0.01, 0.9, 5000),
}
for name, path in runs.items():
    print(f"{name:<45} steps to 1e-6: {steps_to_tolerance(path, x_star100, 1e-6)}")
```

Expected output:

```text
GD, best fixed lr                             steps to 1e-6: 789
momentum, tuned (lr=0.0331, beta=0.669)       steps to 1e-6: 105
momentum, lr=0.01, beta=0.9                   steps to 1e-6: 278
```

Theory predicted about a 10-fold saving from tuned momentum, (√κ − 1)/(√κ + 1) = 0.82 against (κ − 1)/(κ + 1) = 0.98 per step; we measured 7.5-fold. The gap is expected: at the tuned values the heavy-ball error behaves like k·ρᵏ rather than ρᵏ, which costs some extra steps. Even the untuned β = 0.9 beats the best plain gradient descent by almost 3 times.

### Step 5: the bold driver and a diagonal preconditioner

First the bold driver on the κ = 100 quadratic, started from a learning rate that makes plain gradient descent diverge (the stable limit is 2/L = 0.02):

```python
from gd_scratch import gd_adaptive, preconditioned_gd, preconditioned_spectrum

f100 = lambda x: 0.5 * x @ A100 @ x - b @ x
path_a, vals_a, lrs_a, rej = gd_adaptive(f100, grad100, x0, lr0=1.0, steps=800)
fixed_bad = gradient_descent(grad100, x0, 1.0, 40)
print("fixed lr = 1.0 diverges:", not np.isfinite(fixed_bad[-1]).all() or np.abs(fixed_bad[-1]).max() > 1e6)
print("accepted losses never increase:", bool((np.diff(vals_a) <= 0).all()), " rejected trials:", rej)
print("distance to the minimizer after 800 steps below 1e-6:", np.linalg.norm(path_a[-1] - x_star100) < 1e-6,
      " steps to 1e-6:", steps_to_tolerance(path_a, x_star100, 1e-6))
print(f"median learning rate accepted after step 200: {np.median(lrs_a[200:]):.4f} (stable limit 0.02)")
```

Expected output:

```text
fixed lr = 1.0 diverges: True
accepted losses never increase: True  rejected trials: 143
distance to the minimizer after 800 steps below 1e-6: True  steps to 1e-6: 647
median learning rate accepted after step 200: 0.0186 (stable limit 0.02)
```

Now a quadratic whose coordinates have very different scales, with a correlation of 0.5 between them:

```python
S = np.diag([1.0, 100.0])
Rc = np.array([[1.0, 0.5], [0.5, 1.0]])
A_bad = S @ Rc @ S                                  # Hessian with diagonal 1 and 10,000
b_bad = np.array([1.0, 50.0])
x_bad = np.linalg.solve(A_bad, b_bad)

kappa = lambda M: np.linalg.cond(M)
P_diag = np.diag(A_bad)                             # Jacobi preconditioner: the diagonal of the Hessian
print(f"kappa(A) = {kappa(A_bad):.0f}   kappa(P^-1 A) = {preconditioned_spectrum(A_bad, P_diag).max() / preconditioned_spectrum(A_bad, P_diag).min():.2f}")

lr_plain = best_fixed_lr(A_bad)
ev = preconditioned_spectrum(A_bad, P_diag)
lr_pre = 2 / (ev.min() + ev.max())
plain = preconditioned_gd(A_bad, b_bad, np.ones(2), lr_plain, 150000)
pre = preconditioned_gd(A_bad, b_bad, 1 / P_diag, lr_pre, 150000)
print("steps to 1e-6, plain GD at its best fixed rate :", steps_to_tolerance(plain, x_bad, 1e-6))
print("steps to 1e-6, diagonally preconditioned GD     :", steps_to_tolerance(pre, x_bad, 1e-6))

# feature scaling is the same thing: columns of very different scale
rs = np.random.default_rng(0)
Xf = rs.normal(size=(200, 2)) * np.array([1.0, 100.0])
H = Xf.T @ Xf / 200
Xs = Xf / np.sqrt((Xf**2).mean(axis=0))
print(f"kappa of the Hessian: raw features {kappa(H):.0f}, standardized features {kappa(Xs.T @ Xs / 200):.2f}, "
      f"diagonally preconditioned raw {preconditioned_spectrum(H, np.diag(H)).max() / preconditioned_spectrum(H, np.diag(H)).min():.2f}")
```

Expected output:

```text
kappa(A) = 13334   kappa(P^-1 A) = 3.00
steps to 1e-6, plain GD at its best fixed rate : 92109
steps to 1e-6, diagonally preconditioned GD     : 15
kappa of the Hessian: raw features 10500, standardized features 1.11, diagonally preconditioned raw 1.11
```

The preconditioner turned a condition number of about 13,000 into 3, and the step count fell from about 92,000 to 15. Standardizing the features and preconditioning the optimizer give the same condition number, because the two are the same operation.

## Use it

PyTorch's `torch.optim.SGD` implements the same two methods. Its momentum form keeps a buffer b: b ← βb + g, x ← x − ηb. With v = −ηb this is exactly the heavy-ball update above, so the iterates are identical. The equivalence holds while η is constant; with a learning-rate schedule the two forms differ, because PyTorch applies the current η to the whole accumulated buffer.

```python
import torch

At, bt = torch.tensor(A100), torch.tensor(b)
xt = torch.tensor(x0, requires_grad=True)
opt = torch.optim.SGD([xt], lr=0.01, momentum=0.9)
torch_path = [xt.detach().numpy().copy()]
for _ in range(500):
    opt.zero_grad()
    loss = 0.5 * xt @ At @ xt - bt @ xt
    loss.backward()
    opt.step()
    torch_path.append(xt.detach().numpy().copy())

ours = momentum_descent(grad100, x0, 0.01, 0.9, 500)
print("PyTorch SGD+momentum matches ours:", np.allclose(np.array(torch_path), ours))
print("final point:", np.round(torch_path[-1], 6), " exact:", np.round(x_star100, 6))
```

Expected output:

```text
PyTorch SGD+momentum matches ours: True
final point: [1.599509 1.174846]  exact: [1.599509 1.174846]
```

For small, smooth problems with no special structure, SciPy's quasi-Newton optimizer (`scipy.optimize.minimize`, default BFGS) is usually a better choice than hand-tuned gradient descent: it estimates the curvature as it goes and needs no learning rate.

```python
from scipy.optimize import minimize

res = minimize(lambda x: 0.5 * x @ A100 @ x - b @ x, x0, jac=grad100)
print(f"BFGS: {res.nit} iterations, distance to x* = {np.linalg.norm(res.x - x_star100):.1e}")
```

Expected output:

```text
BFGS: 3 iterations, distance to x* = 2.2e-12
```

## Common mistakes

- **Raising the learning rate to "go faster" past 2/L.** Above the threshold the loss does not get faster; it diverges. If the loss jumps to `inf` or `nan` in the first few steps, divide the learning rate by 10 before suspecting a bug.
- **Not scaling features.** A slow, zig-zagging loss curve on a linear or logistic model is usually a conditioning problem. Standardize the inputs.
- **Judging convergence by the step count.** Stop on a criterion (gradient norm, relative loss change, validation loss), and plot the loss curve. A run that stopped at the step budget has not necessarily converged.
- **Treating momentum as free.** Momentum changes the effective step size (about η/(1 − β) along consistent directions). If you add β = 0.9 to a run that was barely stable, reduce η.
- **Expecting the global minimum.** On non-convex losses gradient descent finds a stationary point near where it started. Convex problems ([2.16](../16-convexity-and-constrained-optimization/README.md)) are the ones where local means global.

## Summary

- Gradient descent: x ← x − η∇f(x). On a quadratic the error along eigenvector i is multiplied by 1 − ηλᵢ per step.
- Converges iff 0 < η < 2/L (L the largest curvature); the best fixed rate is 2/(μ + L) with per-step factor (κ − 1)/(κ + 1).
- The condition number κ = L/μ measures how narrow the valley is; badly scaled features make κ large, standardizing fixes it.
- Heavy-ball momentum v ← βv − η∇f, x ← x + v damps zig-zags; tuned, it improves the factor to about (√κ − 1)/(√κ + 1).
- The bold driver multiplies η by about 1.1 after an accepted step and halves it after a rejected one, so the loss never increases and no curvature knowledge is needed. A diagonal preconditioner P⁻¹ = diag(A)⁻¹ changes the iteration's condition number from κ(A) to κ(P⁻¹A); feature standardization and Adam's per-coordinate scaling are the same idea.
- `torch.optim.SGD(momentum=β)` runs exactly this update; SGD replaces the full gradient with a mini-batch estimate.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Cauchy, A.-L. (1847). Méthode générale pour la résolution des systèmes d'équations simultanées. *Comptes Rendus de l'Académie des Sciences*, 25, 536–538.
- Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods. *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17. https://doi.org/10.1016/0041-5553(64)90137-5
- Robbins, H., Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics*, 22(3), 400–407. https://doi.org/10.1214/aoms/1177729586
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. §7.1 (gradient descent, step size and adaptive rules in 7.1.1, momentum, stochastic gradient descent). https://mml-book.com
- Boyd, S., Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press. Section 9.2 (backtracking line search) and Section 9.4 (Newton's method as a preconditioned gradient step). https://web.stanford.edu/~boyd/cvxbook/
- Goh, G. (2017). Why momentum really works. *Distill*. https://doi.org/10.23915/distill.00006
- Nocedal, J., Wright, S. J. (2006). *Numerical Optimization*, 2nd ed. Springer. Chapter 3 (line search methods and the convergence rate of steepest descent). https://doi.org/10.1007/978-0-387-40065-5
