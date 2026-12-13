# 2.13 Taylor series and approximation

> Track: **Deep** · Time: ~70 min · Prerequisites: [2.9 Derivatives](../09-derivatives/README.md), [2.11 The chain rule and Jacobians](../11-chain-rule-and-jacobians/README.md)
>
> You will be able to: build the Taylor polynomial of a function, bound its error, write the second-order model of a function of many variables, and prove that a small enough gradient step always decreases a smooth loss.

**Origin.** Brook Taylor published the series in *Methodus Incrementorum Directa et Inversa* in 1715; the special case around 0 is named after Colin Maclaurin, who used it in his 1742 *Treatise of Fluxions*. Joseph-Louis Lagrange gave the remainder formula used below in 1797 ([Kline 1972](#references)).

## Why this matters

Almost every argument about why an optimizer works starts with "expand the loss to first or second order around the current point". Gradient descent is "trust the first-order Taylor model for a short step". Newton's method and many second-order optimizers minimize the second-order model. Learning-rate limits such as "η < 2/L" come from bounding the Taylor remainder. The same tool explains numerical tricks you will meet in [2.17](../17-numerical-stability/README.md), such as why `log1p(x)` beats `log(1 + x)` for tiny x.

## Intuition

Approximate eˣ near 0 by polynomials that agree with it more and more closely at 0:

| Degree | Polynomial | Matches at 0 | Value at x = 0.5 | Error (e^0.5 = 1.648721) |
| --- | --- | --- | --- | --- |
| 0 | 1 | value | 1 | 0.649 |
| 1 | 1 + x | value, slope | 1.5 | 0.149 |
| 2 | 1 + x + x²/2 | value, slope, curvature | 1.625 | 0.0237 |
| 3 | 1 + x + x²/2 + x³/6 | ... and the third derivative | 1.645833 | 0.00289 |

Each extra term matches one more derivative, and here each one cuts the error by a factor of 4 to 8. Close to the expansion point a low-degree polynomial is excellent; far away it is useless. Everything in this chapter makes "close" and "excellent" precise.

## The idea, precisely

### The Taylor polynomial

Suppose f has n derivatives at a point a. Look for the polynomial p(x) = c₀ + c₁(x − a) + c₂(x − a)² + ... + cₙ(x − a)ⁿ whose first n derivatives at a equal those of f. Differentiating (x − a)ᵏ k times gives k!, and every other term is zero at x = a, so p⁽ᵏ⁾(a) = k! cₖ. Setting this equal to f⁽ᵏ⁾(a):

```text
Tₙ(x) = Σ_{k=0}^{n}  f⁽ᵏ⁾(a) / k! · (x − a)ᵏ
      = f(a) + f'(a)(x − a) + f''(a)/2 · (x − a)² + ... + f⁽ⁿ⁾(a)/n! · (x − a)ⁿ.
```

Three series to know, all around a = 0:

```text
eˣ        = 1 + x + x²/2! + x³/3! + ...          for every x
sin x     = x − x³/3! + x⁵/5! − ...              for every x
log(1+x)  = x − x²/2 + x³/3 − x⁴/4 + ...         only for −1 < x ≤ 1
```

### How big is the error?

**Lagrange's remainder.** If f has n + 1 continuous derivatives between a and x, then for some ξ strictly between a and x,

```text
f(x) − Tₙ(x) = f⁽ⁿ⁺¹⁾(ξ) / (n + 1)! · (x − a)ⁿ⁺¹.
```

*Proof sketch.* Fix x and define K by f(x) = Tₙ(x) + K(x − a)ⁿ⁺¹. Let F(t) = f(x) − Σₖ₌₀ⁿ f⁽ᵏ⁾(t)(x − t)ᵏ/k! − K(x − t)ⁿ⁺¹. Then F(a) = 0 by the choice of K, and F(x) = f(x) − f(x) − 0 = 0. Differentiating, the sum telescopes and leaves F′(t) = −f⁽ⁿ⁺¹⁾(t)(x − t)ⁿ/n! + (n + 1)K(x − t)ⁿ. By Rolle's theorem F′(ξ) = 0 for some ξ between a and x, which gives K = f⁽ⁿ⁺¹⁾(ξ)/(n + 1)! (see also [Deisenroth et al., §5.1.1](#references)).

You do not know ξ, but bounding |f⁽ⁿ⁺¹⁾| on the interval bounds the error. For eˣ at x = 0.5 with n = 3: every derivative is eˣ ≤ e^0.5 on [0, 0.5], so the error is at most e^0.5 · 0.5⁴/4! ≈ 0.0043. The true error 0.00289 is below it, as it must be.

The practical reading: the error of a degree-n approximation behaves like C·|x − a|ⁿ⁺¹ for x near a. Halve the distance and the error of the linear approximation (n = 1) drops by about 4, of the quadratic one by about 8. Written with big-O notation: f(a + h) = Tₙ(a + h) + O(hⁿ⁺¹) as h → 0.

**The series may not converge.** Adding infinitely many terms gives the Taylor series. For eˣ, sin and cos it converges to the function everywhere. For log(1 + x) it converges only for −1 < x ≤ 1: at x = 1.5 the terms 1.5ᵏ/k grow without bound. There are even smooth functions whose Taylor series converges to the wrong function: f(x) = e^(−1/x²) (with f(0) = 0) has every derivative equal to 0 at x = 0, so its Taylor series at 0 is identically 0, yet f(x) > 0 for every x ≠ 0. For optimization this does not matter: we only ever use a low-degree polynomial with an explicit remainder.

### Many variables

To expand f: ℝⁿ → ℝ around x in the direction h, restrict it to a line: g(t) = f(x + t h). Then g is a function of one variable, and by the chain rule ([2.11](../11-chain-rule-and-jacobians/README.md)),

```text
g'(t)  = ∇f(x + t h) · h
g''(t) = hᵀ H(x + t h) h          where H is the Hessian of f.
```

The one-variable formula g(1) = g(0) + g'(0) + ½ g''(τ) for some τ in (0, 1) then reads

```text
f(x + h) = f(x) + ∇f(x)ᵀ h + ½ hᵀ H(x + τ h) h,      for some τ in (0, 1)
         ≈ f(x) + ∇f(x)ᵀ h + ½ hᵀ H(x) h              (the quadratic model)
```

The first two terms are the tangent plane of [2.10](../10-partial-derivatives-and-gradients/README.md); the third adds curvature. The quadratic model has error O(‖h‖³), the linear one O(‖h‖²).

### Higher orders: derivative tensors

The quadratic model stops at the Hessian. Going on, the k-th derivative of f: ℝⁿ → ℝ at x is an array D^k f(x) with k indices, one per differentiation, with entries ∂ᵏf/∂xᵢ₁∂xᵢ₂…∂xᵢₖ. For k = 0, 1, 2 these are the value, the gradient (n numbers) and the Hessian (n×n); for k = 3 there are n³ entries (fewer distinct ones, since mixed partials commute). Feed the step δ into every index and sum:

```text
D^k f(x)[δᵏ] = Σ over i₁,…,iₖ of  (∂ᵏf / ∂xᵢ₁…∂xᵢₖ) · δᵢ₁ ⋯ δᵢₖ        (the tensor contracted with δ, k times)
```

For k = 1 this is ∇f(x)ᵀδ and for k = 2 it is δᵀH(x)δ, matching the formulas above. The multivariate **Taylor series** of a smooth f around x₀ is

```text
f(x₀ + δ) = Σ_{k=0}^{∞} D^k f(x₀)[δᵏ] / k!.
```

Truncating after order K leaves an error of size O(‖δ‖^{K+1}) when f is smooth, by the same one-variable argument applied to g(t) = f(x₀ + tδ), whose k-th derivative at 0 is exactly D^k f(x₀)[δᵏ]. If f is a polynomial of degree K, all higher derivative tensors vanish and the truncation is exact. In practice only k ≤ 2 is used for optimization (the size of D^k grows as nᵏ), but the third-order term explains skewness effects, and the full series underlies approximations such as the delta method in statistics.

### Why gradient descent works

Take a step h = −η ∇f(x) with a step size (learning rate) η > 0. The linear model predicts

```text
f(x − η ∇f(x)) ≈ f(x) − η ‖∇f(x)‖²,
```

a decrease whenever ∇f(x) ≠ 0. But the prediction holds only for small η. How small? Suppose f is **L-smooth**: every eigenvalue of every Hessian H(z) lies in [−L, L]. Then hᵀ H(z) h ≤ L ‖h‖² for every z and h, and the exact form of the expansion gives the **descent lemma**:

```text
f(x + h) ≤ f(x) + ∇f(x)ᵀ h + (L/2) ‖h‖².
```

Put h = −η ∇f(x):

```text
f(x − η ∇f(x)) ≤ f(x) − η ‖∇f(x)‖² + (L η² / 2) ‖∇f(x)‖²
              = f(x) − η (1 − L η / 2) ‖∇f(x)‖².
```

Three consequences:

- Any η in (0, 2/L) gives a guaranteed decrease, because 1 − Lη/2 > 0.
- η = 1/L maximizes the guaranteed decrease: f drops by at least ‖∇f‖²/(2L).
- For η > 2/L there is no guarantee, and on a quadratic bowl with curvature L the iterates really do diverge ([2.15](../15-gradient-descent/README.md) shows this experimentally).

The same idea with the quadratic model gives **Newton's method**: minimize f(x) + ∇fᵀh + ½hᵀHh over h. Its gradient in h is ∇f + Hh, so h = −H⁻¹∇f. On an exact quadratic one Newton step lands on the minimum; on other functions it converges very fast near a minimum and can fail badly far from one (exercise 5).

## Build it

The functions live in [`src/taylor_approx.py`](src/taylor_approx.py).

### Step 1: evaluate a Taylor polynomial and check Lagrange's bound

Build each term (x − a)ᵏ/k! from the previous one, which avoids computing huge factorials.

```python
import math

import numpy as np


def taylor_eval(derivs, a, x):
    """sum_k derivs[k] / k! * (x - a)^k, where derivs[k] is the k-th derivative at a."""
    total, term = 0.0, 1.0
    for k, d in enumerate(derivs):
        if k > 0:
            term *= (x - a) / k
        total += d * term
    return total


print(f"{'n':>2} {'x':>4} {'T_n(x)':>12} {'error':>10} {'Lagrange bound':>15}")
for x in [0.5, 2.0]:
    for n in [1, 2, 4, 8]:
        approx = taylor_eval([1.0] * (n + 1), 0.0, x)          # all derivatives of e^x at 0 are 1
        err = abs(math.exp(x) - approx)
        bound = math.exp(x) * abs(x) ** (n + 1) / math.factorial(n + 1)
        assert err <= bound
        print(f"{n:>2} {x:>4} {approx:>12.8f} {err:>10.2e} {bound:>15.2e}")
```

Expected output:

```text
 n    x       T_n(x)      error  Lagrange bound
 1  0.5   1.50000000   1.49e-01        2.06e-01
 2  0.5   1.62500000   2.37e-02        3.43e-02
 4  0.5   1.64843750   2.84e-04        4.29e-04
 8  0.5   1.64872127   5.66e-09        8.87e-09
 1  2.0   3.00000000   4.39e+00        1.48e+01
 2  2.0   5.00000000   2.39e+00        9.85e+00
 4  2.0   7.00000000   3.89e-01        1.97e+00
 8  2.0   7.38730159   1.75e-03        1.04e-02
```

At x = 0.5 the degree-8 polynomial is correct to 8 digits. At x = 2, four times farther away, the same degree is about 300,000 times less accurate. The bound always holds.

### Step 2: the error shrinks like hⁿ⁺¹

Approximate sin around a = 1 and halve the distance h repeatedly. The ratio of successive errors should approach 2ⁿ⁺¹.

```python
a = 1.0
sin_derivs = [math.sin(a), math.cos(a), -math.sin(a), -math.cos(a)]   # f, f', f'', f'''
for n in [1, 2, 3]:
    errs = [abs(math.sin(a + h) - taylor_eval(sin_derivs[: n + 1], a, a + h))
            for h in [0.1, 0.05, 0.025, 0.0125]]
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    print(f"degree {n}: error ratios when h halves = {np.round(ratios, 2)}  (2^{n + 1} = {2 ** (n + 1)})")
```

Expected output:

```text
degree 1: error ratios when h halves = [4.04 4.02 4.01]  (2^2 = 4)
degree 2: error ratios when h halves = [7.84 7.92 7.96]  (2^3 = 8)
degree 3: error ratios when h halves = [16.1  16.05 16.03]  (2^4 = 16)
```

### Step 3: a series that stops converging

```python
from taylor_approx import log1p_partial_sum

for x in [0.5, 1.0, 1.5]:
    sums = [log1p_partial_sum(x, n) for n in (5, 10, 20, 40)]
    print(f"x = {x}: partial sums", ", ".join(f"{s_:.4f}" for s_ in sums), f"  log(1 + x) = {math.log1p(x):.4f}")
```

Expected output:

```text
x = 0.5: partial sums 0.4073, 0.4054, 0.4055, 0.4055   log(1 + x) = 0.4055
x = 1.0: partial sums 0.7833, 0.6456, 0.6688, 0.6808   log(1 + x) = 0.6931
x = 1.5: partial sums 1.7531, -2.4031, -96.8286, -164192.6411   log(1 + x) = 0.9163
```

At x = 0.5 the sums settle quickly. At x = 1 they converge, but slowly: the error after n terms is about 1/(2n). At x = 1.5 they swing wider and wider: outside its interval of convergence the series is useless however many terms you add.

### Step 4: the quadratic model of a function of two variables

For f(x, y) = eˣ sin y + x² y, the gradient and Hessian are

```text
∇f = (eˣ sin y + 2xy,  eˣ cos y + x²)
H  = [[eˣ sin y + 2y,  eˣ cos y + 2x],
      [eˣ cos y + 2x,  −eˣ sin y   ]]
```

Compare the linear and quadratic models as the step shrinks.

```python
from taylor_approx import quadratic_model


def f2(v):
    x, y = v
    return math.exp(x) * math.sin(y) + x**2 * y


x0 = np.array([0.3, 1.2])
ex, s, c = math.exp(x0[0]), math.sin(x0[1]), math.cos(x0[1])
g = np.array([ex * s + 2 * x0[0] * x0[1], ex * c + x0[0] ** 2])
H = np.array([[ex * s + 2 * x0[1], ex * c + 2 * x0[0]], [ex * c + 2 * x0[0], -ex * s]])
direction = np.array([0.6, -0.8])

print(f"{'|h|':>7} {'linear err':>11} {'quad err':>10}")
for r in [0.2, 0.1, 0.05]:
    h = r * direction
    true = f2(x0 + h)
    lin = f2(x0) + g @ h
    quad = quadratic_model(f2(x0), g, H, h)
    print(f"{r:>7} {abs(true - lin):>11.2e} {abs(true - quad):>10.2e}")
```

Expected output:

```text
    |h|  linear err   quad err
    0.2    1.48e-02   4.16e-03
    0.1    3.19e-03   5.16e-04
   0.05    7.32e-04   6.43e-05
```

Halving the step divides the linear model's error by about 4 (order ‖h‖²) and the quadratic model's by about 8 (order ‖h‖³).

### Step 5: the descent lemma on a real loss

Logistic regression's loss is L-smooth with L = λ_max(XᵀX)/(4n), because the second derivative of log(1 + eᵐ) is at most 1/4. Check that one gradient step never does worse than the descent lemma promises.

```python
from taylor_approx import descent_lemma_bound, logistic_grad, logistic_loss, logistic_smoothness

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
y = np.where(X @ np.array([1.0, -2.0, 0.5]) + 0.5 * rng.normal(size=200) > 0, 1.0, -1.0)
L = logistic_smoothness(X)
print(f"L = {L:.4f}")

w = np.array([2.0, 2.0, -2.0])
f0, g0 = logistic_loss(w, X, y), logistic_grad(w, X, y)
print(f"{'eta * L':>8} {'f after step':>13} {'guaranteed <=':>14}")
for factor in [0.5, 1.0, 1.5, 1.99]:
    eta = factor / L
    after = logistic_loss(w - eta * g0, X, y)
    bound = descent_lemma_bound(f0, g0, eta, L)
    assert after <= bound + 1e-12
    print(f"{factor:>8} {after:>13.4f} {bound:>14.4f}")
print(f"start f = {f0:.4f}")
```

Expected output:

```text
L = 0.2727
 eta * L  f after step  guaranteed <=
     0.5        1.4631         1.6168
     1.0        0.8719         1.4283
     1.5        0.4920         1.6168
    1.99        0.3001         2.1673
start f = 2.1824
```

The true decrease is larger than the guarantee, because L bounds the worst curvature anywhere and the curvature along this step is smaller. As ηL approaches 2 the guarantee shrinks to nothing, while the actual loss may still drop: the lemma is a safe bound, not a prediction.

### Step 6: all orders for a polynomial, and the error rate for a non-polynomial

```python
import torch
from taylor_approx import derivative_tensors, taylor_nd

def cubic(v):                                           # a degree-3 polynomial in two variables
    x, y = v[0], v[1]
    return x**3 + 2 * x**2 * y - x * y**2 + 3 * y + 1

x0c = np.array([1.0, 2.0])
D = derivative_tensors(cubic, x0c, 4)
print("tensor shapes:", [t.shape for t in D])
print("gradient:", np.round(D[1], 6), "  Hessian:", D[2].tolist())
print("4th derivative tensor is zero:", np.allclose(D[4], 0))

delta = np.array([0.7, -1.1])
exact = float(cubic(torch.tensor(x0c + delta)))
for K in (0, 1, 2, 3):
    approx = taylor_nd(D, delta, K)
    print(f"order {K}: Taylor value {approx:9.5f}   error {abs(approx - exact):.6f}")
print("exact f(x0 + delta):", round(exact, 5))

def smooth(v):
    return torch.exp(v[0]) * torch.sin(v[1])

x0s = np.array([0.3, 1.2])
Ds = derivative_tensors(smooth, x0s, 3)
direction = np.array([0.6, -0.8])
print(f"{'|h|':>6} {'order 2 err':>12} {'order 3 err':>12}")
for r in (0.2, 0.1, 0.05):
    truth = float(smooth(torch.tensor(x0s + r * direction)))
    print(f"{r:>6} {abs(taylor_nd(Ds, r * direction, 2) - truth):>12.2e} {abs(taylor_nd(Ds, r * direction, 3) - truth):>12.2e}")
```

Expected output:

```text
tensor shapes: [(), (2,), (2, 2), (2, 2, 2), (2, 2, 2, 2)]
gradient: [7. 1.]   Hessian: [[14.0, 0.0], [0.0, -2.0]]
4th derivative tensor is zero: True
order 0: Taylor value   8.00000   error 4.438000
order 1: Taylor value  11.80000   error 0.638000
order 2: Taylor value  14.02000   error 1.582000
order 3: Taylor value  12.43800   error 0.000000
exact f(x0 + delta): 12.438
   |h|  order 2 err  order 3 err
   0.2     1.85e-03     5.20e-05
   0.1     2.28e-04     3.29e-06
  0.05     2.83e-05     2.07e-07
```

The cubic is reproduced exactly at order 3 (the error drops to rounding level). For the non-polynomial function, halving the step divides the order-2 error by about 8 and the order-3 error by about 16, the rates ‖h‖³ and ‖h‖⁴ from the series.

## Use it

SymPy expands functions symbolically, and NumPy has the numerically careful `log1p` and `expm1`, which exist because of the Taylor series: for tiny x, 1 + x rounds away the digits of x before `log` ever sees them, while log1p(x) ≈ x − x²/2 keeps them.

```python
import sympy as sp

t = sp.symbols("x")
print(sp.series(sp.exp(t), t, 0, 4))
print(sp.series(sp.log(1 + t), t, 0, 5))
print(sp.series(sp.sqrt(1 + t), t, 0, 3))

tiny = 1e-12
print(f"log(1 + x): {math.log(1 + tiny):.15e}")
print(f"log1p(x):   {np.log1p(tiny):.15e}")
print(f"x - x^2/2:  {tiny - tiny**2 / 2:.15e}")
```

Expected output:

```text
1 + x + x**2/2 + x**3/6 + O(x**4)
x - x**2/2 + x**3/3 - x**4/4 + O(x**5)
1 + x/2 - x**2/8 + O(x**3)
log(1 + x): 1.000088900581841e-12
log1p(x):   9.999999999995000e-13
x - x^2/2:  9.999999999995000e-13
```

`log(1 + x)` is wrong in the fifth significant digit because 1 + 10⁻¹² is stored with only about 4 correct digits of the 10⁻¹² part. The two-term Taylor polynomial is correct to every printed digit.

Finally, Newton's method is "minimize the quadratic model" and PyTorch can supply the Hessian. On a quadratic function one step is exact.

```python
import torch
from torch.autograd.functional import hessian

A = torch.tensor([[3.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
b = torch.tensor([1.0, -1.0], dtype=torch.float64)
quad = lambda v: 0.5 * v @ A @ v - b @ v

v = torch.tensor([5.0, 5.0], dtype=torch.float64, requires_grad=True)
quad(v).backward()
step = torch.linalg.solve(hessian(quad, v.detach()), v.grad)
v_new = v.detach() - step
print("one Newton step:", v_new.numpy(), " exact minimizer A^-1 b:", torch.linalg.solve(A, b).numpy())
```

Expected output:

```text
one Newton step: [ 0.6 -0.8]  exact minimizer A^-1 b: [ 0.6 -0.8]
```

## Common mistakes

- **Using an approximation far from its centre.** A Taylor polynomial is a local statement. A degree-8 polynomial of eˣ at 0 is excellent at 0.5 and poor at 5; a learning rate that suits a flat region overshoots in a steep one.
- **Forgetting the factorials.** The coefficient of (x − a)ᵏ is f⁽ᵏ⁾(a)/k!, not f⁽ᵏ⁾(a). Without the ½ the quadratic model has the wrong curvature, and Newton steps are half as long as they should be.
- **Assuming the series converges.** log(1 + x), 1/(1 − x) and arctan x have series that diverge for |x| > 1. Adding terms then makes things worse.
- **Reading the descent lemma as a prediction.** It is a worst-case bound that uses the largest curvature anywhere. Real decreases are usually larger, and a step with η > 2/L is not guaranteed to fail on a non-quadratic function, only not guaranteed to succeed.
- **Writing log(1 + x) or exp(x) − 1 for small x.** Use `log1p` and `expm1`.

## Summary

- Tₙ(x) = Σₖ f⁽ᵏ⁾(a)(x − a)ᵏ/k! matches f's first n derivatives at a.
- Lagrange: the error is f⁽ⁿ⁺¹⁾(ξ)(x − a)ⁿ⁺¹/(n + 1)!, so it shrinks like |x − a|ⁿ⁺¹ near a.
- Several variables: f(x + h) ≈ f(x) + ∇f(x)ᵀh + ½hᵀH(x)h, with error O(‖h‖³).
- Descent lemma for L-smooth f: f(x − η∇f) ≤ f(x) − η(1 − Lη/2)‖∇f‖², so any 0 < η < 2/L decreases f; η = 1/L guarantees a drop of ‖∇f‖²/(2L).
- Newton's method minimizes the quadratic model: h = −H⁻¹∇f, exact in one step on a quadratic.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. §5.1.1 (Taylor series), §5.8 (linearization and multivariate Taylor series, including higher-order derivative tensors). https://mml-book.com
- Nesterov, Y. (2018). *Lectures on Convex Optimization*, 2nd ed. Springer. §1.2 (L-smooth functions and the bound used in the descent lemma). https://doi.org/10.1007/978-3-319-91578-4
- Boyd, S., Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press. §9.3 (gradient descent), §9.5 (Newton's method). https://web.stanford.edu/~boyd/cvxbook/
- Kline, M. (1972). *Mathematical Thought from Ancient to Modern Times*. Oxford University Press. Chapters on 18th-century analysis (Taylor, Maclaurin, Lagrange).
