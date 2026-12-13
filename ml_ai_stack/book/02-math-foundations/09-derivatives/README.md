# 2.9 Derivatives

> Track: **Core** · Time: ~75 min · Prerequisites: [2.1 Functions, algebra, and notation](../01-functions-and-algebra/README.md), [1.7 Floating point and numerical precision](../../01-cs-foundations/07-floating-point/README.md)
>
> You will be able to: explain a derivative as the limit of slopes, derive the derivatives of powers, exp, log, sin and the sigmoid from the definition and the rules, use the derivative to find a minimum, and compute numerical derivatives with forward and central differences, choosing the step size by trading truncation error against rounding error.

**Origin.** Isaac Newton (his "fluxions", worked out in the mid-1660s) and Gottfried Wilhelm Leibniz developed calculus independently; Leibniz published first, in 1684, and the notation dy/dx is his. Joseph-Louis Lagrange introduced the prime notation f′(x) in 1797. In the 1820s Augustin-Louis Cauchy rebuilt calculus on the idea of a limit, and Karl Weierstrass later gave the ε–δ form of limits used today ([Kline 1972](#references)).

## Why this matters

Training a model means changing its parameters so that a loss goes down. The derivative answers the one question every training step asks: if I nudge this parameter a little, how much does the loss change, and in which direction? Gradient descent ([2.15](../15-gradient-descent/README.md)), backpropagation ([2.11](../11-chain-rule-and-jacobians/README.md)) and every optimizer in PyTorch are built from that answer. Numerical derivatives matter just as much in practice: "gradient checking" against a finite difference is how you find out whether a hand-written backward pass is right, and a badly chosen step size makes that check report errors that are not there.

## Intuition

Take f(x) = x² and stand at x = 3, where f(3) = 9. How steep is the curve there? Draw a straight line (a **secant**) from (3, 9) to a nearby point (3 + h, f(3 + h)) and measure its slope:

| h | f(3 + h) | slope (f(3 + h) − f(3)) / h |
| --- | --- | --- |
| 1 | 16 | 7 |
| 0.1 | 9.61 | 6.1 |
| 0.01 | 9.0601 | 6.01 |
| 0.001 | 9.006001 | 6.001 |
| −0.001 | 8.994001 | 5.999 |

The slopes close in on 6 from both sides. Algebra shows why: ((3 + h)² − 9)/h = (6h + h²)/h = 6 + h, which tends to 6 as h shrinks. The number 6 is the slope of the **tangent** line, the line that touches the curve at x = 3 and matches its direction there. That number is the **derivative** f′(3).

Zoom in on any smooth curve far enough and it looks like a straight line. The derivative is the slope of that line. This "locally linear" picture is the whole idea; the rest of the chapter makes it precise and computes it.

## The idea, precisely

### Limits, informally

"The limit of g(h) as h approaches 0 is L", written lim_{h→0} g(h) = L, means g(h) gets as close to L as you like for all h close enough to 0, **without h ever being 0**. For g(h) = 6 + h the limit is 6. Two limits do much of the work below; you can check both numerically in Step 1:

```text
lim_{h→0} (eʰ − 1) / h = 1          lim_{h→0} sin(h) / h = 1      (h in radians)
```

The first is one way to define the number e ≈ 2.71828: it is the base whose exponential has slope exactly 1 at 0. The second is a geometric fact about the unit circle.

A limit can fail to exist. For g(h) = |h|/h, every h > 0 gives 1 and every h < 0 gives −1. The **one-sided limits** are 1 (from the right) and −1 (from the left); since they differ, the limit does not exist.

### The derivative

The **derivative** of f at x is

```text
f′(x) = lim_{h→0} [ f(x + h) − f(x) ] / h,
```

when this limit exists; f is then **differentiable** at x. The fraction inside is the **difference quotient**, the slope of a secant. Other notations: df/dx, (d/dx) f(x), and for time derivatives in physics ẋ. The second derivative f″ is the derivative of f′: it measures how the slope changes, the curvature.

The derivative gives the best straight-line approximation of f near x:

```text
f(x + h) ≈ f(x) + f′(x) · h        for small h.
```

Example: √4.1. With f(x) = √x, f′(x) = 1/(2√x), so √4.1 ≈ 2 + 0.1/4 = 2.025. The true value is 2.02485.

**Kinks.** f(x) = |x| at 0 has difference quotient |h|/h, whose limit does not exist (−1 from the left, +1 from the right). So |x| is continuous at 0 but not differentiable there. ReLU, max(x, 0), has the same kind of kink. Deep learning libraries simply pick a value at the kink (PyTorch uses 0 for both), which is harmless because an input lands exactly on 0 rarely.

### Derivatives from the definition

**Powers.** For a whole number n, expand (x + h)ⁿ with the binomial theorem:

```text
(x + h)ⁿ = xⁿ + n xⁿ⁻¹ h + [terms containing h², h³, ...]

[(x + h)ⁿ − xⁿ] / h = n xⁿ⁻¹ + [terms containing h, h², ...]  →  n xⁿ⁻¹.
```

So (xⁿ)′ = n xⁿ⁻¹. The same rule holds for every real power where xⁿ is defined: (√x)′ = (x^½)′ = ½ x^(−½) and (1/x)′ = −1/x².

**Exponential.** e^(x+h) = eˣ eʰ, so

```text
[e^(x+h) − eˣ] / h = eˣ · (eʰ − 1)/h  →  eˣ · 1 = eˣ.
```

eˣ is its own derivative. This is why ML writes exponentials and logarithms in base e.

**Sine.** With the identity sin(x + h) = sin x cos h + cos x sin h,

```text
[sin(x + h) − sin x] / h = sin x · (cos h − 1)/h + cos x · (sin h)/h  →  sin x · 0 + cos x · 1 = cos x.
```

((cos h − 1)/h → 0 because cos h − 1 = −2 sin²(h/2), so the quotient is −sin(h/2) · sin(h/2)/(h/2), which tends to 0 · 1.) In the same way, (cos x)′ = −sin x.

### The rules

You almost never go back to the limit. Four rules build the derivative of any formula from the derivatives of its parts. For differentiable f and g and a constant c:

| Rule | Formula |
| --- | --- |
| constant multiple and sum | (c f + g)′ = c f′ + g′ |
| product | (f g)′ = f′ g + f g′ |
| quotient | (f / g)′ = (f′ g − f g′) / g²  (where g ≠ 0) |
| chain | (f(g(x)))′ = f′(g(x)) · g′(x) |

**Product rule, derived.** Add and subtract f(x + h) g(x) in the numerator:

```text
f(x+h) g(x+h) − f(x) g(x) = f(x+h) [g(x+h) − g(x)] + g(x) [f(x+h) − f(x)].
```

Divide by h and let h → 0: f(x + h) → f(x) (a differentiable function is continuous), so the limit is f g′ + g f′.

**Chain rule, why.** If g changes by about g′(x) h when x changes by h, and f changes by about f′(u) times any small change in its input u = g(x), then f(g(x)) changes by about f′(g(x)) · g′(x) h. Rates multiply along a chain. (The careful proof handles the case where g(x + h) − g(x) is 0; see [Deisenroth et al. 2020, §5.1.2](#references).) This one rule, applied to many variables at once, is backpropagation ([2.11](../11-chain-rule-and-jacobians/README.md)).

**Logarithm, by the inverse rule.** Let y = ln x, so x = e^y. Differentiate both sides with respect to x using the chain rule: 1 = e^y · y′, so y′ = 1/e^y = 1/x. In general, if f has inverse f⁻¹, then (f⁻¹)′(y) = 1 / f′(f⁻¹(y)) wherever f′ ≠ 0.

The quotient rule follows from the product rule applied to f · (1/g) and the chain rule on 1/g.

### Worked examples

Fully worked: f(x) = x² sin(3x). Product rule with the parts x² and sin(3x), and the chain rule on sin(3x) (outer function sin, inner 3x with derivative 3):

```text
f′(x) = (x²)′ sin(3x) + x² (sin(3x))′ = 2x sin(3x) + 3x² cos(3x).
```

Partly worked: the **sigmoid** σ(z) = 1/(1 + e^(−z)) = (1 + e^(−z))^(−1), which turns any number into a probability ([2.1](../01-functions-and-algebra/README.md)). The power rule on the outside and the chain rule on e^(−z) (derivative −e^(−z)) give

```text
σ′(z) = −(1 + e^(−z))^(−2) · (−e^(−z)) = e^(−z) / (1 + e^(−z))².
```

Split it as [1/(1 + e^(−z))] · [e^(−z)/(1 + e^(−z))]. The first factor is σ(z). Check for yourself that the second is 1 − σ(z). So **σ′(z) = σ(z)(1 − σ(z))**, which is largest, 1/4, at z = 0 and tiny for large |z|. That smallness is the "vanishing gradient" problem of deep sigmoid networks ([8.7](../../08-deep-learning-core/07-activations-and-initialization/README.md)).

The table you will use most (each entry follows from the rules; Step 2 checks them all numerically):

| f(x) | f′(x) | where it appears |
| --- | --- | --- |
| xⁿ | n xⁿ⁻¹ | polynomials, squared error |
| eˣ | eˣ | softmax, likelihoods |
| ln x | 1/x  (x > 0) | log-likelihood, cross-entropy |
| sin x, cos x | cos x, −sin x | positional encodings |
| σ(x) = 1/(1 + e^(−x)) | σ(x)(1 − σ(x)) | logistic regression, gates |
| tanh x | 1 − tanh² x | RNNs, older MLPs |
| softplus(x) = ln(1 + eˣ) | σ(x) | smooth ReLU, losses |
| max(x, 0) (ReLU) | 1 if x > 0, 0 if x < 0 | most neural networks |

One more you will see constantly: the logistic loss for a positive example, ℓ(z) = −ln σ(z), has ℓ′(z) = −σ′(z)/σ(z) = −(1 − σ(z)) = σ(z) − 1. The gradient is "prediction minus label", the same simple form you will meet again for softmax with cross-entropy.

### Using derivatives: minima

At a minimum or maximum of a smooth function inside its domain, the tangent is flat: f′(x) = 0. Such a point is a **critical point**. If also f″(x) > 0 the curve bends upwards there and it is a local minimum; f″(x) < 0 means a local maximum. (f″ = 0 is inconclusive: x³ at 0 is neither.)

ML example: fit a line through the origin, ŷ = w x, to points (xᵢ, yᵢ), i = 1, ..., n, by minimizing the mean squared error

```text
L(w) = (1/n) Σᵢ (w xᵢ − yᵢ)².
L′(w) = (2/n) Σᵢ xᵢ (w xᵢ − yᵢ)          (chain rule: outer (·)², inner w xᵢ − yᵢ with derivative xᵢ)
L′(w) = 0   ⇔   w Σᵢ xᵢ² = Σᵢ xᵢ yᵢ   ⇔   w* = Σᵢ xᵢ yᵢ / Σᵢ xᵢ².
L″(w) = (2/n) Σᵢ xᵢ² > 0, so w* is the minimum.
```

When the equation L′(w) = 0 has no closed-form solution, which is the usual case for neural networks, you instead step downhill along −L′(w) over and over: gradient descent ([2.15](../15-gradient-descent/README.md)).

### Numerical derivatives and their two errors

When you cannot (or do not trust yourself to) differentiate by hand, approximate the limit with a small fixed h:

```text
forward difference:   D₊(h) = [f(x + h) − f(x)] / h
central difference:   D₀(h) = [f(x + h) − f(x − h)] / (2h)
```

How wrong are they? We need one fact from Taylor's theorem ([2.13](../13-taylor-series-and-approximation/README.md) proves it): if f has a continuous second derivative, then

```text
f(x + h) = f(x) + f′(x) h + f″(ξ) h²/2        for some ξ between x and x + h,
```

and with a continuous third derivative, f(x ± h) = f(x) ± f′(x) h + f″(x) h²/2 ± f‴(ξ±) h³/6.

**Truncation error.** Rearranging the first expansion gives D₊(h) = f′(x) + f″(ξ) h/2: the error is proportional to h, written **O(h)** (first order). For the central difference, subtract the two third-order expansions. The f(x) and f″ terms cancel:

```text
f(x + h) − f(x − h) = 2 f′(x) h + [f‴(ξ₊) + f‴(ξ₋)] h³/6
D₀(h) = f′(x) + f‴(ξ̄) h²/6,          ξ̄ some point between x − h and x + h.
```

The error is **O(h²)** (second order). Shrink h by 10 and the forward error drops by 10, the central error by 100. The central difference costs the same two evaluations of f and is far more accurate.

**Rounding error.** So why not take h = 10⁻¹⁵? Because f(x + h) and f(x) are computed in floating point, each with a relative error up to about ε ≈ 2.2 × 10⁻¹⁶ ([1.7](../../01-cs-foundations/07-floating-point/README.md)). For tiny h they are nearly equal, and subtracting them is catastrophic cancellation: the numerator carries an absolute error of up to about 2ε|f(x)|, and dividing by h magnifies it. Adding both effects, with M₂ = |f″| and M₃ = |f‴| near x:

```text
forward:  E₊(h) ≈ M₂ h / 2  +  2 ε |f(x)| / h
central:  E₀(h) ≈ M₃ h² / 6 +    ε |f(x)| / h
```

One term grows with h, the other shrinks, so each total has a best step. Setting the derivative of E with respect to h to zero (calculus on the error itself):

```text
forward:  h* = 2 √(ε |f| / M₂)          ≈ 3 × 10⁻⁸ when |f| ≈ M₂ ≈ 1,   best error ≈ 2√(ε |f| M₂) ≈ 3 × 10⁻⁸
central:  h* = (3 ε |f| / M₃)^(1/3)      ≈ 10⁻⁵ when |f| ≈ M₃ ≈ 1,      best error ≈ 1.5 ε |f| / h* ≈ 4 × 10⁻¹¹
```

The rules of thumb: h ≈ √ε ≈ 10⁻⁸ for forward differences, h ≈ ε^(1/3) ≈ 10⁻⁵ to 10⁻⁶ for central differences, scaled by |x| when |x| is large. The best forward difference keeps about 8 correct digits, the best central difference about 10 to 11. A smaller h is *worse*, not better.

## Build it

The functions live in [`src/derivatives_scratch.py`](src/derivatives_scratch.py).

### Step 1: limits, numerically

```python
import math

import numpy as np

print(f"{'h':>7} {'(e^h - 1)/h':>14} {'sin(h)/h':>12} {'((3+h)^2 - 9)/h':>16}")
for h in [1e-1, 1e-2, 1e-3, 1e-4]:
    print(f"{h:>7.0e} {(math.exp(h) - 1) / h:>14.8f} {math.sin(h) / h:>12.8f} {((3 + h) ** 2 - 9) / h:>16.8f}")
print("|h|/h from the right and the left:", abs(1e-9) / 1e-9, abs(-1e-9) / -1e-9)
```

Expected output:

```text
      h    (e^h - 1)/h     sin(h)/h  ((3+h)^2 - 9)/h
  1e-01     1.05170918   0.99833417       6.10000000
  1e-02     1.00501671   0.99998333       6.01000000
  1e-03     1.00050017   0.99999983       6.00100000
  1e-04     1.00005000   1.00000000       6.00010000
|h|/h from the right and the left: 1.0 -1.0
```

All three quotients approach their limits, 1, 1 and 6, and the errors shrink in proportion to h: (eʰ − 1)/h ≈ 1 + h/2, ((3 + h)² − 9)/h = 6 + h exactly, while sin(h)/h ≈ 1 − h²/6 approaches even faster. The kink of |x| shows up as two different one-sided answers.

### Step 2: check the derivative table

Write each derivative from the table as code, then compare it with a central difference at many points. A relative error of 10⁻⁹ or less means the formula is right; a wrong formula is off in the first digit.

```python
from derivatives_scratch import (central_diff, check_derivative, relu, relu_prime, sigmoid,
                                 sigmoid_prime, softplus, tanh_prime)

table = {
    "x^3":       (lambda x: x**3,                 lambda x: 3 * x**2),
    "exp":       (np.exp,                         np.exp),
    "log":       (np.log,                         lambda x: 1 / x),
    "sin":       (np.sin,                         np.cos),
    "sigmoid":   (sigmoid,                        sigmoid_prime),
    "tanh":      (np.tanh,                        tanh_prime),
    "softplus":  (softplus,                       sigmoid),
    "x^2 sin3x": (lambda x: x**2 * np.sin(3 * x), lambda x: 2 * x * np.sin(3 * x) + 3 * x**2 * np.cos(3 * x)),
    "sin(x^2)":  (lambda x: np.sin(x**2),         lambda x: 2 * x * np.cos(x**2)),
}
xs = np.linspace(-3, 3, 13) + 0.05          # avoid x = 0 exactly
for name, (f, df) in table.items():
    pts = xs[xs > 0.5] if name == "log" else xs   # log needs x > 0; near 0 its f''' = 2/x^3 is huge
    print(f"{name:>10}: worst relative error {check_derivative(f, df, pts):.0e}")

wrong = check_derivative(sigmoid, lambda z: sigmoid(z) * (1 + sigmoid(z)), xs)
print(f"a wrong sigmoid derivative, sigma(1 + sigma): {wrong:.2f}")
```

Expected output:

```text
       x^3: worst relative error 1e-10
       exp: worst relative error 3e-11
       log: worst relative error 1e-10
       sin: worst relative error 2e-11
   sigmoid: worst relative error 5e-12
      tanh: worst relative error 3e-11
  softplus: worst relative error 1e-11
 x^2 sin3x: worst relative error 5e-10
  sin(x^2): worst relative error 6e-10
a wrong sigmoid derivative, sigma(1 + sigma): 0.98
```

The exact small errors depend on rounding and may differ slightly on your machine; their size, 10⁻¹² to 10⁻⁹, will not. The worst cases are the functions with large third derivatives, such as sin(x²) near x = 3, as the central-difference error formula M₃h²/6 above predicts. This is a **gradient check**, the standard way to test a hand-written derivative, and [2.10](../10-partial-derivatives-and-gradients/README.md) extends it to many variables.

### Step 3: truncation error, O(h) versus O(h²)

Differentiate sin at x = 1, where the exact answer is cos 1, with steps from 10⁻¹ to 10⁻⁴, and fit the slope of log(error) against log(h).

```python
from derivatives_scratch import error_order, forward_diff

x0, exact = 1.0, math.cos(1.0)
hs = np.array([1e-1, 1e-2, 1e-3, 1e-4])
err_fwd = np.array([abs(forward_diff(np.sin, x0, h) - exact) for h in hs])
err_cen = np.array([abs(central_diff(np.sin, x0, h) - exact) for h in hs])
for h, ef, ec in zip(hs, err_fwd, err_cen):
    print(f"h={h:.0e}: forward error {ef:.2e} (predicted {math.sin(x0) * h / 2:.2e}), "
          f"central error {ec:.2e} (predicted {math.cos(x0) * h**2 / 6:.2e})")
print(f"fitted order: forward {error_order(hs, err_fwd):.2f}, central {error_order(hs, err_cen):.2f}")
```

Expected output:

```text
h=1e-01: forward error 4.29e-02 (predicted 4.21e-02), central error 9.00e-04 (predicted 9.01e-04)
h=1e-02: forward error 4.22e-03 (predicted 4.21e-03), central error 9.00e-06 (predicted 9.01e-06)
h=1e-03: forward error 4.21e-04 (predicted 4.21e-04), central error 9.01e-08 (predicted 9.01e-08)
h=1e-04: forward error 4.21e-05 (predicted 4.21e-05), central error 9.00e-10 (predicted 9.01e-10)
fitted order: forward 1.00, central 2.00
```

The leading terms of the Taylor analysis, |f″(1)| h/2 = sin(1) h/2 and |f‴(1)| h²/6 = cos(1) h²/6, predict the errors to two or three digits. The fitted orders are 1 and 2: that is what O(h) and O(h²) mean in a measurement.

### Step 4: rounding error, and the best step

Keep shrinking h.

```python
from derivatives_scratch import best_step

print(f"{'h':>7} {'forward error':>14} {'central error':>14}")
for k in range(1, 13):
    h = 10.0 ** -k
    ef = abs(forward_diff(np.sin, x0, h) - exact)
    ec = abs(central_diff(np.sin, x0, h) - exact)
    print(f"{h:>7.0e} {ef:>14.1e} {ec:>14.1e}")
print(f"predicted best h: forward {best_step('forward', math.sin(1), math.sin(1)):.1e}, "
      f"central {best_step('central', math.sin(1), math.cos(1)):.1e}")
```

Expected output:

```text
      h  forward error  central error
  1e-01        4.3e-02        9.0e-04
  1e-02        4.2e-03        9.0e-06
  1e-03        4.2e-04        9.0e-08
  1e-04        4.2e-05        9.0e-10
  1e-05        4.2e-06        1.1e-11
  1e-06        4.2e-07        2.8e-11
  1e-07        4.2e-08        1.9e-10
  1e-08        3.0e-09        2.6e-09
  1e-09        5.3e-08        3.0e-09
  1e-10        5.8e-08        5.8e-08
  1e-11        1.2e-06        1.2e-06
  1e-12        4.3e-05        1.2e-05
predicted best h: forward 3.0e-08, central 1.0e-05
```

Read the columns from the top. The central error falls by 100 per row until h = 10⁻⁵, then rises: rounding has taken over. The forward error falls by 10 per row until about 10⁻⁸, then rises. Both best steps match the formulas. (The very small forward error at 10⁻⁸ is partly luck: rounding errors of different signs happened to cancel. The rows below 10⁻⁵ depend on rounding details and can differ slightly between machines; the U shape will not.) At h = 10⁻¹² cancellation has left only 4 or 5 correct digits of the 16 a float64 holds.

### Step 5: a derivative finds a minimum

Fit ŷ = w x through the origin with the closed form w* = Σxy/Σx², then confirm that the derivative of the loss is zero there and positive curvature makes it a minimum.

```python
from derivatives_scratch import second_diff

x_data = np.array([1.0, 2.0, 3.0, 4.0])
y_data = np.array([2.1, 3.9, 6.2, 7.8])


def mse(w):
    return np.mean((w * x_data - y_data) ** 2)


def mse_prime(w):                          # derived above
    return 2 * np.mean(x_data * (w * x_data - y_data))


w_star = (x_data @ y_data) / (x_data @ x_data)
print(f"w* = {w_star:.4f}   |L'(w*)| below 1e-10: by hand {abs(mse_prime(w_star)) < 1e-10}, "
      f"numerically {abs(central_diff(mse, w_star)) < 1e-10}")
print(f"L''(w*) numerically = {second_diff(mse, w_star):.4f}   by hand 2*mean(x^2) = {2 * np.mean(x_data ** 2):.4f}")
print(f"L(w* - 0.1) = {mse(w_star - 0.1):.5f}  >  L(w*) = {mse(w_star):.5f}  <  L(w* + 0.1) = {mse(w_star + 0.1):.5f}")
```

Expected output:

```text
w* = 1.9900   |L'(w*)| below 1e-10: by hand True, numerically True
L''(w*) numerically = 15.0000   by hand 2*mean(x^2) = 15.0000
L(w* - 0.1) = 0.09925  >  L(w*) = 0.02425  <  L(w* + 0.1) = 0.09925
```

The two losses 0.1 away are equal because L is a parabola in w: L(w* ± d) = L(w*) + (L″/2) d² = 0.02425 + 7.5 · 0.01. Neither derivative prints as exactly 0, which is why the code tests |L′(w*)| < 10⁻¹⁰ instead: rounding leaves values around 10⁻¹⁶ by hand and 10⁻¹³ to 10⁻¹¹ numerically, at the level Step 4 predicts.

## Use it

Three library tools cover the same ground: SymPy differentiates formulas symbolically, PyTorch differentiates code exactly by automatic differentiation, and SciPy's `scipy.differentiate.derivative` computes numerical derivatives with adaptive steps and an error estimate.

```python
import sympy as sp
import torch
from scipy.differentiate import derivative

# 1. Symbolic: SymPy applies the same rules we did.
x_s, z_s = sp.symbols("x z")
print("d/dx x^2 sin(3x) =", sp.diff(x_s**2 * sp.sin(3 * x_s), x_s))
sig = 1 / (1 + sp.exp(-z_s))
print("sigmoid' - sigma(1 - sigma) simplifies to", sp.simplify(sp.diff(sig, z_s) - sig * (1 - sig)))
print("limits:", sp.limit((sp.exp(x_s) - 1) / x_s, x_s, 0), sp.limit(sp.sin(x_s) / x_s, x_s, 0))

# 2. Automatic differentiation: exact derivatives of code, no step size.
x_t = torch.tensor([0.7, -1.3, 2.0], dtype=torch.float64, requires_grad=True)
(x_t**2 * torch.sin(3 * x_t)).sum().backward()
x_np = x_t.detach().numpy()
print("autograd matches the hand derivative:",
      np.allclose(x_t.grad.numpy(), 2 * x_np * np.sin(3 * x_np) + 3 * x_np**2 * np.cos(3 * x_np), rtol=1e-14))

z_t = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64, requires_grad=True)
torch.sigmoid(z_t).sum().backward()
print("autograd sigmoid' matches sigma(1 - sigma):", np.allclose(z_t.grad.numpy(), sigmoid_prime(z_t.detach().numpy())))

k_t = torch.tensor([0.0], requires_grad=True)
(torch.relu(k_t) + torch.abs(k_t)).backward()
print("PyTorch's choice at the kinks of relu and abs, summed:", k_t.grad.item())

# 3. Adaptive numerical derivative with an error estimate.
res = derivative(np.sin, 1.0)
print(f"scipy derivative of sin at 1: error below 1e-12: {abs(res.df - math.cos(1)) < 1e-12}, "
      f"its own error estimate below 1e-10: {res.error < 1e-10}, {res.nfev} evaluations")
```

Expected output:

```text
d/dx x^2 sin(3x) = 3*x**2*cos(3*x) + 2*x*sin(3*x)
sigmoid' - sigma(1 - sigma) simplifies to 0
limits: 1 1
autograd matches the hand derivative: True
autograd sigmoid' matches sigma(1 - sigma): True
PyTorch's choice at the kinks of relu and abs, summed: 0.0
scipy derivative of sin at 1: error below 1e-12: True, its own error estimate below 1e-10: True, 11 evaluations
```

`scipy.differentiate.derivative` beats our best central difference (about 10⁻¹¹) by combining several step sizes into a higher-order formula; exercise 3 builds the simplest version of that idea. For data you only have as samples on a grid, `np.gradient` applies central differences in the interior and one-sided differences at the two ends:

```python
grid = np.linspace(0.5, 1.5, 11)                     # spacing 0.1
slope = np.gradient(np.sin(grid), grid)
err = np.abs(slope - np.cos(grid))
print(f"np.gradient errors: interior max {err[1:-1].max():.1e}, ends {err[0]:.1e} and {err[-1]:.1e}")
```

Expected output:

```text
np.gradient errors: interior max 1.4e-03, ends 2.5e-02 and 5.0e-02
```

The interior error, at most about cos(0.6) · 0.1²/6 = 1.4 × 10⁻³, is second order. The ends use forward and backward differences, with first-order errors of about sin(x) · 0.1/2: 0.025 at x = 0.5 and 0.050 at x = 1.5. Pass `edge_order=2` to get second-order ends too.

In practice: let autograd compute derivatives for training, use SymPy to check a derivation, and use central differences (h ≈ 10⁻⁵ to 10⁻⁶ in float64) to test autograd code or a hand-written backward pass.

## Common mistakes

- **Taking h as small as possible.** h = 10⁻¹² gives a worse derivative than h = 10⁻⁵ because of cancellation (Step 4). Use h ≈ 10⁻⁸ for forward and 10⁻⁵ to 10⁻⁶ for central differences in float64, scaled by |x| for large x.
- **Gradient checking in float32.** With ε ≈ 1.2 × 10⁻⁷ the best central-difference error is only about 10⁻⁵ to 10⁻⁴ (ε^(2/3)), so a correct backward pass can look wrong. Check in float64.
- **Forgetting the inner derivative.** (sin(3x))′ is 3 cos(3x), not cos(3x). Every composite needs the chain rule, even when the inner function is as simple as 3x or −z.
- **Applying the product rule as (fg)′ = f′g′.** For x · x that would give 1 instead of 2x.
- **Checking a derivative at a kink.** Near 0, the central difference of ReLU or |x| mixes both sides and returns something between the two one-sided slopes. Test at points away from kinks, as Step 2 did by shifting the grid off 0.

## Summary

- f′(x) = lim_{h→0} [f(x + h) − f(x)]/h: the slope of the tangent line, so f(x + h) ≈ f(x) + f′(x) h for small h. A kink like |x| at 0 has no derivative.
- Basic derivatives: (xⁿ)′ = nxⁿ⁻¹, (eˣ)′ = eˣ, (ln x)′ = 1/x, (sin x)′ = cos x, σ′ = σ(1 − σ), tanh′ = 1 − tanh².
- Rules: linearity, product (f g)′ = f′g + fg′, quotient, chain (f(g(x)))′ = f′(g(x)) g′(x).
- At a smooth minimum f′ = 0 and f″ > 0; setting L′(w) = 0 gives w* = Σxy/Σx² for a line through the origin.
- Forward differences have error O(h), central differences O(h²); rounding adds about ε|f|/h. Best steps: h ≈ 10⁻⁸ (forward, about 8 digits) and h ≈ 10⁻⁵ (central, about 10 to 11 digits).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. https://mml-book.com. Section 5.1 (differentiation of univariate functions, difference quotient, rules).
- Kline, M. (1972). *Mathematical Thought from Ancient to Modern Times*. Oxford University Press. The chapters on the creation of the calculus and on rigor in analysis.
- Nocedal, J., Wright, S. J. (2006). *Numerical Optimization*, 2nd ed. Springer. Section 8.1 (finite-difference derivative approximations and the choice of step). https://doi.org/10.1007/978-0-387-40065-5
- Stewart, J. (2015). *Calculus: Early Transcendentals*, 8th ed. Cengage. Chapters 2–3 (limits, derivatives, differentiation rules).
- SciPy documentation. `scipy.differentiate.derivative`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.differentiate.derivative.html
