# 2.10 Partial derivatives and gradients

> Track: **Core** · Time: ~60 min · Prerequisites: [2.9 Derivatives](../09-derivatives/README.md), [2.2 Vectors](../02-vectors/README.md), [2.6 Norms, inner products, and projections](../06-norms-inner-products-projections/README.md)
>
> You will be able to: compute partial derivatives and gradients by hand, check them numerically, compute a directional derivative, and explain why the gradient points in the direction of steepest ascent.

**Origin.** The curly ∂ for partial derivatives was used by Adrien-Marie Legendre in 1786, dropped, and brought back for good by Carl Jacobi in 1841 ([Cajori 1929](#references)). The idea that a smooth function of many variables is locally a linear function, which is what a gradient describes, is the modern definition of differentiability found in any multivariable calculus text ([Deisenroth et al. 2020, §5.2](#references)).

## Why this matters

A model has many parameters, from 2 in a straight-line fit to billions in a large language model. The loss is one number that depends on all of them. Training asks, at every step: "if I nudge each parameter a little, which way does the loss go, and how fast?" The answer is the gradient, one partial derivative per parameter. Every optimizer in this book (gradient descent, momentum, Adam) consumes gradients, and every deep learning library exists mainly to compute them. If you cannot compute or check a gradient, you cannot debug a model that refuses to learn.

*Notation.* Chapters 2.2 to 2.7 wrote vectors in bold to separate them from numbers. From this chapter on, vectors and matrices are written in plain type (x, w, ∇f, X); the context says which is which.

## Intuition

Stand on a hillside where the height is f(x, y): x is how far east you are, y how far north. Ask two simple questions:

- Take a tiny step east, keeping y fixed. How much does the height change per metre? That is the **partial derivative** ∂f/∂x.
- Take a tiny step north, keeping x fixed. That rate is ∂f/∂y.

Each question is an ordinary one-variable derivative: freeze every other variable, treat it as a constant, and differentiate.

Take f(x, y) = x² + 3xy at the point (1, 2), where f = 1 + 6 = 7.

| Question | Freeze | Function of one variable | Derivative | Value at (1, 2) |
| --- | --- | --- | --- | --- |
| East slope | y = 2 | x² + 6x | 2x + 6 | 8 |
| North slope | x = 1 | 1 + 3y | 3 | 3 |

Stack the two slopes into a vector and you get the **gradient**, ∇f(1, 2) = (8, 3). It is an arrow on the map (in the x-y plane, not on the hill itself). Two facts make it useful:

1. It points in the direction in which the height rises fastest.
2. Its length, √(8² + 3²) = √73 ≈ 8.54, is how fast the height rises per metre in that direction.

So −∇f points straight downhill. Gradient descent, in [2.15](../15-gradient-descent/README.md), is nothing more than "repeatedly take a small step along −∇f".

## The idea, precisely

### Partial derivatives

Let f map a vector x = (x₁, ..., xₙ) to a real number. The **partial derivative** of f with respect to xᵢ at x is

```text
∂f/∂xᵢ (x) = lim_{h→0} [ f(x₁, ..., xᵢ + h, ..., xₙ) − f(x) ] / h
```

when the limit exists. Only coordinate i moves; the others are constants. All one-variable rules from [2.9](../09-derivatives/README.md) apply unchanged: sum rule, product rule, quotient rule, chain rule.

Worked example. f(x, y, z) = x²y + e^(yz).

```text
∂f/∂x = 2xy                 (y and z are constants; e^(yz) is a constant)
∂f/∂y = x² + z e^(yz)       (chain rule on e^(yz): the inner yz has y-derivative z)
∂f/∂z = y e^(yz)
```

### The gradient

The **gradient** of f at x is the vector of all partial derivatives:

```text
∇f(x) = ( ∂f/∂x₁ (x), ∂f/∂x₂ (x), ..., ∂f/∂xₙ (x) )
```

It has one entry per input, so it has the same shape as x. In this book a gradient is stored as a column vector with the same shape as x, which is also what NumPy code and PyTorch's `.grad` use. Some texts, including Deisenroth et al., write it as a row vector instead; the numbers are the same, only the layout differs. [2.11](../11-chain-rule-and-jacobians/README.md) explains when the layout matters.

### Differentiable means "locally linear"

For one variable, f is differentiable at x if near x the graph looks like a straight line. For many variables, f is **differentiable** at x if near x it looks like a flat plane (a hyperplane in higher dimensions):

```text
f(x + h) = f(x) + ∇f(x) · h + r(h),    where r(h) / ‖h‖ → 0 as h → 0.
```

Here h is a small displacement vector, · is the dot product, and ‖h‖ is the length of h. The linear part ∇f(x)·h predicts the change in f, and the error r(h) shrinks faster than the step. If all partial derivatives exist and are continuous near x, f is differentiable there; every loss function in this book that has a gradient at all meets this condition except at a few kink points (such as ReLU at 0).

Partial derivatives existing is **not** enough. The classic counterexample is f(x, y) = xy / (x² + y²) with f(0, 0) = 0. On both axes f is 0, so ∂f/∂x(0, 0) = ∂f/∂y(0, 0) = 0. But on the diagonal y = x, f(t, t) = 1/2 for every t ≠ 0, so f jumps at the origin and is not even continuous there. Exercise 5 explores it.

### Directional derivatives

The rate of change of f when you move from x along a unit vector u (‖u‖ = 1) is the **directional derivative**

```text
D_u f(x) = lim_{t→0} [ f(x + t u) − f(x) ] / t.
```

Put h = t u into the linear approximation: f(x + t u) − f(x) = t ∇f(x)·u + r(t u). Divide by t and let t → 0; the remainder term vanishes because ‖t u‖ = |t|. So

```text
D_u f(x) = ∇f(x) · u.
```

The partial derivatives are the special cases u = e₁, e₂, ... (the coordinate directions). For the example at (1, 2) with u = (0.6, 0.8): D_u f = 8·0.6 + 3·0.8 = 7.2.

### Why the gradient is the direction of steepest ascent

Which unit direction u makes D_u f(x) = ∇f(x)·u as large as possible? The Cauchy-Schwarz inequality ([2.6](../06-norms-inner-products-projections/README.md)) says a·b ≤ ‖a‖ ‖b‖, with equality exactly when b is a non-negative multiple of a. With ‖u‖ = 1:

```text
∇f(x) · u ≤ ‖∇f(x)‖ · ‖u‖ = ‖∇f(x)‖,
equality  ⇔  u = ∇f(x) / ‖∇f(x)‖      (assuming ∇f(x) ≠ 0).
```

Three conclusions:

- **Steepest ascent:** the gradient direction gives the largest rate, and that rate is ‖∇f(x)‖.
- **Steepest descent:** u = −∇f/‖∇f‖ gives the most negative rate, −‖∇f(x)‖.
- **Level sets:** if u is perpendicular to ∇f(x), the rate is 0. A level set (contour line) {x : f(x) = c} is where f does not change, so the gradient is perpendicular to the contour lines, just as the steepest path on a hiking map crosses contour lines at right angles.

A point where ∇f(x) = 0 is a **stationary point**: no direction changes f to first order. It can be a minimum, a maximum, or a saddle; [2.11](../11-chain-rule-and-jacobians/README.md) uses the Hessian to tell them apart.

### The gradient of a loss

Take a linear model ŷ = w·x with n training examples stacked as rows of a matrix X (shape n × d) and targets y (length n). The mean squared error is

```text
L(w) = (1/n) Σₖ (xₖ·w − yₖ)²
```

where xₖ is row k of X. Differentiate with respect to one weight wⱼ. By the chain rule, the derivative of (xₖ·w − yₖ)² is 2(xₖ·w − yₖ) times the derivative of xₖ·w − yₖ, which is xₖⱼ (only the term xₖⱼ wⱼ depends on wⱼ):

```text
∂L/∂wⱼ = (2/n) Σₖ (xₖ·w − yₖ) xₖⱼ
```

Stack these for j = 1..d. The sum over k of residual times column j is exactly row j of Xᵀr, where r = Xw − y is the vector of residuals:

```text
∇L(w) = (2/n) Xᵀ (X w − y).
```

Two lessons that hold for every model: the gradient of an average loss is the average of the per-example gradients, and each example pushes the weights in proportion to how wrong it is (its residual).

## Build it

The functions live in [`src/partials_gradients.py`](src/partials_gradients.py). We build each from the definitions above.

### Step 1: a numerical partial derivative

Freeze every coordinate but one and use the central difference from [2.9](../09-derivatives/README.md): [f(x + h eᵢ) − f(x − h eᵢ)] / (2h), whose error shrinks like h². A step of about 10⁻⁵ to 10⁻⁶ balances that error against floating-point rounding ([2.9](../09-derivatives/README.md)).

```python
import numpy as np


def partial_derivative(f, x, i, h=1e-6):
    """Central-difference estimate of the i-th partial derivative of f at x."""
    x = np.asarray(x, dtype=float)
    e = np.zeros_like(x)
    e[i] = h
    return (f(x + e) - f(x - e)) / (2 * h)


def f(v):
    x, y = v
    return x**2 + 3 * x * y


p = np.array([1.0, 2.0])
print(f"f(1, 2)     = {f(p):.1f}")
print(f"df/dx(1, 2) = {partial_derivative(f, p, 0):.6f}   (by hand: 2x + 3y = 8)")
print(f"df/dy(1, 2) = {partial_derivative(f, p, 1):.6f}   (by hand: 3x = 3)")
```

Expected output:

```text
f(1, 2)     = 7.0
df/dx(1, 2) = 8.000000   (by hand: 2x + 3y = 8)
df/dy(1, 2) = 3.000000   (by hand: 3x = 3)
```

### Step 2: the full gradient, checked against a hand derivation

A numerical gradient is one partial derivative per coordinate. It costs 2n function evaluations, which is fine for checking but far too slow for training a model with millions of parameters; that is why [2.11](../11-chain-rule-and-jacobians/README.md) introduces backpropagation.

```python
def numerical_gradient(f, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    return np.array([partial_derivative(f, x, i, h) for i in range(x.size)])


def g(v):                        # g(x, y, z) = x^2 y + e^(yz)
    x, y, z = v
    return x**2 * y + np.exp(y * z)


def g_grad(v):                   # derived by hand above
    x, y, z = v
    return np.array([2 * x * y, x**2 + z * np.exp(y * z), y * np.exp(y * z)])


q = np.array([1.0, 0.5, -2.0])
num, exact = numerical_gradient(g, q), g_grad(q)
print("numerical:", np.round(num, 6))
print("by hand:  ", np.round(exact, 6))
print(f"max abs difference: {np.max(np.abs(num - exact)):.1e}")
```

Expected output:

```text
numerical: [1.       0.264241 0.18394 ]
by hand:   [1.       0.264241 0.18394 ]
max abs difference: 2.9e-11
```

A difference around 10⁻¹⁰ or smaller means the hand derivation is right (the exact figure comes from rounding and can vary slightly between machines). A wrong derivation typically disagrees in the first or second digit.

### Step 3: directional derivatives and the steepest direction

Now test the claim D_u f = ∇f·u, then search all directions by brute force and see which one climbs fastest.

```python
def directional_derivative(f, x, u, h=1e-6):
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)                     # only the direction matters
    return (f(x + h * u) - f(x - h * u)) / (2 * h)


grad = numerical_gradient(f, p)
u = np.array([0.6, 0.8])
print(f"D_u f = {directional_derivative(f, p, u):.6f},  grad . u = {grad @ u:.6f}")

angles = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
rates = np.array([directional_derivative(f, p, d) for d in dirs])
best = dirs[np.argmax(rates)]
print("best of 3600 directions:", np.round(best, 3), f"rate {rates.max():.4f}")
print("grad / |grad|:          ", np.round(grad / np.linalg.norm(grad), 3),
      f"|grad| = {np.linalg.norm(grad):.4f}")
perp = np.array([-grad[1], grad[0]])            # perpendicular to the gradient
print(f"rate along a contour line: {directional_derivative(f, p, perp):.1e}")
```

Expected output:

```text
D_u f = 7.200000,  grad . u = 7.200000
best of 3600 directions: [0.936 0.352] rate 8.5440
grad / |grad|:           [0.936 0.351] |grad| = 8.5440
rate along a contour line: 4.4e-10
```

The brute-force winner matches the normalized gradient to within the 0.1° spacing of the search, its rate equals ‖∇f‖ = √73, and moving perpendicular to the gradient changes f by essentially nothing. The tiny leftover is floating-point rounding, so its exact value can differ on your machine; the central difference itself is exact for a quadratic like f.

### Step 4: the gradient of a mean squared error loss

Check the formula ∇L = (2/n) Xᵀ(Xw − y) on random data.

```python
from partials_gradients import mse_grad, mse_loss

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 3))
y = X @ np.array([2.0, -1.0, 0.5]) + 0.1 * rng.normal(size=50)
w = np.zeros(3)

analytic = mse_grad(w, X, y)
numeric = numerical_gradient(lambda v: mse_loss(v, X, y), w)
print("analytic:", np.round(analytic, 4))
print("numeric: ", np.round(numeric, 4))
print("agree:", np.allclose(analytic, numeric, atol=1e-6))
```

Expected output:

```text
analytic: [-5.0599  1.1258 -1.2954]
numeric:  [-5.0599  1.1258 -1.2954]
agree: True
```

At w = 0 the gradient points roughly along −(2, −1, 0.5), the opposite of the true weights: the loss rises fastest when you move away from them, so stepping along −∇L moves toward them.

## Use it

Two tools do this for you. **SymPy** differentiates symbolically, so you can check a hand derivation exactly. **PyTorch** computes exact derivative values (up to floating-point rounding) through any code you run, using the reverse-mode method of [2.11](../11-chain-rule-and-jacobians/README.md).

```python
import sympy as sp
import torch

x_, y_, z_ = sp.symbols("x y z")
g_sym = x_**2 * y_ + sp.exp(y_ * z_)
print("SymPy gradient:", [sp.diff(g_sym, v) for v in (x_, y_, z_)])

t = torch.tensor([1.0, 0.5, -2.0], dtype=torch.float64, requires_grad=True)
out = t[0] ** 2 * t[1] + torch.exp(t[1] * t[2])
out.backward()                        # fills t.grad with the gradient
print("PyTorch gradient:", np.round(t.grad.numpy(), 6))
print("matches by-hand: ", np.allclose(t.grad.numpy(), g_grad(q)))

w_t = torch.zeros(3, dtype=torch.float64, requires_grad=True)
loss = torch.mean((torch.from_numpy(X) @ w_t - torch.from_numpy(y)) ** 2)
loss.backward()
print("MSE gradient matches:", np.allclose(w_t.grad.numpy(), analytic))
```

Expected output:

```text
SymPy gradient: [2*x*y, x**2 + z*exp(y*z), y*exp(y*z)]
PyTorch gradient: [1.       0.264241 0.18394 ]
matches by-hand:  True
MSE gradient matches: True
```

In practice you let PyTorch compute gradients and use a numerical gradient only to test code you wrote yourself: a custom loss, a custom layer, or a from-scratch implementation like the ones in this book. PyTorch ships such a checker as `torch.autograd.gradcheck`.

## Common mistakes

- **Not holding the other variables fixed.** In ∂/∂x of 3xy the y is a constant, so the answer is 3y, not 3y + 3x·(dy/dx). If the variables really depend on each other, you need the chain rule of [2.11](../11-chain-rule-and-jacobians/README.md).
- **Using a non-unit direction.** D_u f = ∇f·u only measures "change per unit distance" when ‖u‖ = 1. With u = (3, 4) you get five times the true rate.
- **Moving uphill by accident.** The gradient points uphill. A minimizer steps along −∇f; a sign slip makes the loss grow every step.
- **Picking a bad step for numerical checks.** h = 10⁻¹² drowns the result in rounding error, h = 10⁻² in approximation error. Use central differences with h around 10⁻⁶ in float64, and never check gradients in float32.
- **Assuming existing partials mean a smooth function.** xy/(x² + y²) has both partials at the origin and is not continuous there. Partials must be continuous for the gradient to describe the function in every direction.

## Summary

- A partial derivative ∂f/∂xᵢ is an ordinary derivative with every other variable frozen.
- The gradient ∇f collects all partials into a vector with the same shape as the input.
- Differentiable means f(x + h) ≈ f(x) + ∇f(x)·h, and then D_u f = ∇f·u for any unit vector u.
- By Cauchy-Schwarz, ∇f points in the direction of steepest ascent with rate ‖∇f‖; −∇f is steepest descent; the gradient is perpendicular to contour lines.
- For mean squared error, ∇L(w) = (2/n) Xᵀ(Xw − y). Check every hand-derived gradient against central differences or `torch.autograd`.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Cajori, F. (1929). *A History of Mathematical Notations*, Vol. II. Open Court. Section on the notation for partial derivatives.
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. §5.2, "Partial Differentiation and Gradients". https://mml-book.com
- Stewart, J. (2015). *Calculus: Early Transcendentals*, 8th ed. Cengage. Chapter 14, "Partial Derivatives" (directional derivatives and the gradient, §14.6).
- PyTorch documentation. `torch.autograd.gradcheck`. https://pytorch.org/docs/stable/autograd.html
