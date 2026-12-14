# 2.11 The chain rule and Jacobians

> Track: **Core** · Time: ~75 min · Prerequisites: [2.10 Partial derivatives and gradients](../10-partial-derivatives-and-gradients/README.md), [2.3 Matrices and linear maps](../03-matrices-and-linear-maps/README.md), [2.7 Eigenvalues and eigenvectors](../07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: write down the Jacobian of a vector function, compose Jacobians with the chain rule, use the Hessian to classify a stationary point, and compute every gradient of a small neural network by hand, matching PyTorch.

**Origin.** The Jacobian is named after Carl Jacobi, who studied determinants of such matrices in 1841 ([Jacobi 1841](#references)). Computing derivatives of a long chain of operations from the output backwards, now called reverse-mode automatic differentiation, was described by Seppo Linnainmaa in 1970 ([Griewank and Walther 2008](#references)); Werbos described it in his 1974 thesis and spelled out its use for training neural networks in 1982 ([Werbos 1982](#references)), and Rumelhart, Hinton and Williams popularized it under the name backpropagation ([Rumelhart et al. 1986](#references)).

## Why this matters

A neural network is a composition: layer after layer, each a function of the previous one's output. The loss depends on the first layer's weights only through everything that comes after them. To get the gradient for those weights you need the chain rule for functions of many variables, and to do it at reasonable cost you need to apply it in the right order. That is backpropagation. When `loss.backward()` returns a gradient full of zeros or NaNs, the chain-rule picture in this chapter is how you find out which link in the chain broke.

## Intuition

One variable first. If u = 3x and y = u², a small change dx changes u by 3·dx, and that changes y by 2u times as much. Rates along a chain multiply: dy/dx = (dy/du)(du/dx) = 2u · 3.

Now let one input reach the output by two roads. A temperature f(x, y) depends on position, and you walk along a path x(t), y(t). In time dt you move dx = x'(t) dt east and dy = y'(t) dt north, and each move changes f by its own partial derivative:

```text
df/dt = ∂f/∂x · dx/dt  +  ∂f/∂y · dy/dt
```

Multiply along each road, then add the roads. Everything below is this rule, organized with matrices.

```mermaid
flowchart LR
    t((t)) -->|dx/dt| x((x))
    t -->|dy/dt| y((y))
    x -->|∂f/∂x| f((f))
    y -->|∂f/∂y| f
```

## The idea, precisely

### The Jacobian

Let f map ℝⁿ to ℝᵐ: n inputs, m outputs f₁, ..., fₘ. Its **Jacobian** at x is the m × n matrix of all first partial derivatives,

```text
J_f(x)[i, j] = ∂fᵢ/∂xⱼ (x)      (row i: output i, column j: input j)
```

It plays the role the derivative plays in one variable: near x,

```text
f(x + h) ≈ f(x) + J_f(x) h.
```

Read it in two ways. Column j says how all outputs move when only input j moves. Row i is the gradient of output i, laid flat. For a scalar function (m = 1) the Jacobian is a single row, the transpose of the gradient of [2.10](../10-partial-derivatives-and-gradients/README.md): J_f = ∇fᵀ.

Three Jacobians to know by heart:

| Function | Jacobian | Why |
| --- | --- | --- |
| f(x) = A x + b, A is m × n | A | fᵢ = Σⱼ Aᵢⱼ xⱼ + bᵢ, so ∂fᵢ/∂xⱼ = Aᵢⱼ |
| f(x) = σ(x) applied elementwise | diag(σ'(x₁), ..., σ'(xₙ)) | output i depends only on input i |
| polar to Cartesian: (r, θ) ↦ (r cos θ, r sin θ) | [[cos θ, −r sin θ], [sin θ, r cos θ]] | differentiate each output in r, then in θ |

The determinant of the polar Jacobian is r cos²θ + r sin²θ = r. A determinant measures how a linear map scales area, so a small patch dr × dθ in polar coordinates covers an area of about r dr dθ in the plane. This is the r that appears when you integrate in polar coordinates, and the same idea, the Jacobian determinant, is what makes normalizing flows (a family of generative models) work.

### The chain rule

Let f: ℝⁿ → ℝᵐ and g: ℝᵐ → ℝᵏ be differentiable, and h = g ∘ f, so h(x) = g(f(x)). Then

```text
J_h(x) = J_g(f(x)) · J_f(x)        shapes: (k × n) = (k × m)(m × n)
```

Derivation in two lines: a small step d in x moves f by about J_f(x) d. That moves g, evaluated at f(x), by about J_g(f(x)) (J_f(x) d). So the linear map for the whole composition is the product of the two matrices. Note the order: the Jacobian of the function applied last is on the left, and the inner dimension m (the number of intermediate variables) is summed over. Entry (i, j) is

```text
∂hᵢ/∂xⱼ = Σₗ ∂gᵢ/∂fₗ · ∂fₗ/∂xⱼ
```

which is the "multiply along each road, add the roads" rule, with one road per intermediate variable fₗ. The path example above is the case n = 1, m = 2, k = 1: a (1 × 2) row times a (2 × 1) column.

Worked example. f(x, y) = xy with x = e^t and y = t². By the chain rule df/dt = y·eᵗ + x·2t = t²eᵗ + 2t eᵗ. Directly, f = t² eᵗ, and the product rule gives the same 2t eᵗ + t² eᵗ.

### The Hessian

For a scalar f: ℝⁿ → ℝ, the **Hessian** is the n × n matrix of second partial derivatives,

```text
H_f(x)[i, j] = ∂²f / ∂xᵢ ∂xⱼ (x).
```

It is the Jacobian of the gradient: differentiate the vector ∇f once more. When the second partials are continuous, the order of differentiation does not matter (Schwarz's theorem), so H is symmetric. Example: f(x, y) = x³ + 2xy² has ∇f = (3x² + 2y², 4xy), and

```text
H = [[6x, 4y],
     [4y, 4x]]          (the two off-diagonal entries agree)
```

The Hessian describes curvature: near x, f(x + h) ≈ f(x) + ∇f·h + ½ hᵀ H h ([2.13](../13-taylor-series-and-approximation/README.md) derives this). At a stationary point the gradient term vanishes, so the shape of ½ hᵀ H h decides what kind of point it is. Because H is symmetric it has real eigenvalues ([2.7](../07-eigenvalues-and-eigenvectors/README.md)), and writing h in its eigenvector basis turns hᵀ H h into Σ λᵢ cᵢ²:

| Eigenvalues of H at a stationary point | Shape | Example at (0, 0) |
| --- | --- | --- |
| all > 0 | local minimum (bowl) | x² + y², H = diag(2, 2) |
| all < 0 | local maximum (dome) | −x² − y² |
| some > 0, some < 0 | saddle | x² − y², H = diag(2, −2) |
| some = 0, rest one sign | the test is inconclusive | x⁴ + y² and −x⁴ + y² share H = diag(0, 2) |

In high-dimensional loss surfaces, most stationary points with a high loss turn out to be saddles rather than local minima ([Dauphin et al. 2014](#references)), so "gradient is zero" seldom means "stuck at a bad minimum".

### Backpropagation is the chain rule in a clever order

A network computes x → z → a → ŷ → L, and its loss L is a single number. The chain rule gives the gradient with respect to the input as a product of Jacobians:

```text
∂L/∂x = J_L(ŷ) · J_ŷ(a) · J_a(z) · J_z(x)
          1 × 1    1 × p    p × p    p × d
```

Matrix multiplication is associative, so you may multiply in any order and get the same answer, but not at the same cost. Starting from the right (forward mode) multiplies big matrices together, or equivalently needs one pass per input direction. Starting from the left (reverse mode) keeps a single row vector, called the upstream gradient, and multiplies it by one Jacobian at a time: every step is a cheap vector-times-matrix product. For a scalar loss, reverse mode computes the gradient with respect to all parameters for a small constant multiple of the cost of one forward pass, however many parameters there are ([Griewank and Walther 2008](#references)). Backpropagation is reverse mode applied to a network.

The tiny network we will differentiate, for one example (x, y) with x ∈ ℝᵈ and p hidden units:

```text
z = W₁ x + b₁          W₁ is p × d, b₁ ∈ ℝᵖ
a = tanh(z)            elementwise
ŷ = w₂ · a + b₂        w₂ ∈ ℝᵖ, b₂ a number
L = (ŷ − y)²
```

Walk backwards. Each line multiplies the upstream gradient by the local derivative of one step:

```text
∂L/∂ŷ  = 2(ŷ − y)
∂L/∂w₂ = ∂L/∂ŷ · a              ∂L/∂b₂ = ∂L/∂ŷ
∂L/∂a  = ∂L/∂ŷ · w₂
∂L/∂z  = ∂L/∂a ⊙ (1 − a²)       ⊙ is elementwise; tanh'(z) = 1 − tanh²(z), the diagonal Jacobian
∂L/∂W₁ = (∂L/∂z) xᵀ             an outer product: entry (i, j) is ∂L/∂zᵢ · xⱼ
∂L/∂b₁ = ∂L/∂z
```

The ∂L/∂W₁ line comes straight from the entry formula: W₁[i, j] affects only zᵢ, with ∂zᵢ/∂W₁[i, j] = xⱼ. Notice that each step reuses values saved during the forward pass (a, ŷ). That is why training stores activations, and why memory, not arithmetic, often limits the batch size.

## Build it

The functions live in [`src/chain_jacobians.py`](src/chain_jacobians.py).

### Step 1: a numerical Jacobian

Each column is a central difference in one input direction.

```python
import numpy as np


def numerical_jacobian(f, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        cols.append((np.atleast_1d(f(x + e)) - np.atleast_1d(f(x - e))) / (2 * h))
    return np.stack(cols, axis=1)              # shape (m outputs, n inputs)


def polar(v):
    r, theta = v
    return np.array([r * np.cos(theta), r * np.sin(theta)])


v = np.array([2.0, np.pi / 6])
J = numerical_jacobian(polar, v)
J_hand = np.array([[np.cos(v[1]), -v[0] * np.sin(v[1])],
                   [np.sin(v[1]), v[0] * np.cos(v[1])]])
print(np.round(J, 6))
print("matches hand formula:", np.allclose(J, J_hand, atol=1e-8))
print(f"det J = {np.linalg.det(J):.6f}  (r = {v[0]})")
```

Expected output:

```text
[[ 0.866025 -1.      ]
 [ 0.5       1.732051]]
matches hand formula: True
det J = 2.000000  (r = 2.0)
```

### Step 2: the chain rule is a matrix product

Compose two vector functions and compare the Jacobian of the composition with the product of the two Jacobians.

```python
def f_inner(x):                          # ℝ³ -> ℝ²
    return np.array([x[0] * x[1], np.sin(x[2]) + x[0]])


def g_outer(u):                          # ℝ² -> ℝ²
    return np.array([u[0] ** 2 + u[1], np.exp(u[0] - u[1])])


x0 = np.array([0.5, -1.0, 2.0])
lhs = numerical_jacobian(lambda x: g_outer(f_inner(x)), x0)          # 2 x 3
rhs = numerical_jacobian(g_outer, f_inner(x0)) @ numerical_jacobian(f_inner, x0)
print("J_(g o f) shape:", lhs.shape)
print("chain rule holds:", np.allclose(lhs, rhs, atol=1e-6))
```

Expected output:

```text
J_(g o f) shape: (2, 3)
chain rule holds: True
```

### Step 3: a numerical Hessian and the second-derivative test

A mixed second difference estimates each entry: [f(x+hᵢ+hⱼ) − f(x+hᵢ−hⱼ) − f(x−hᵢ+hⱼ) + f(x−hᵢ−hⱼ)] / (4h²). A larger step (h = 10⁻⁴) is used because dividing by h² magnifies rounding error.

```python
from chain_jacobians import classify_stationary_point, numerical_hessian


def f2(v):
    x, y = v
    return x**3 + 2 * x * y**2


p = np.array([1.0, 0.5])
print(np.round(numerical_hessian(f2, p), 5), " by hand: [[6, 2], [2, 4]]")


def bumpy(v):                             # stationary points at (1, 0) and (-1, 0)
    x, y = v
    return x**3 - 3 * x + y**2


for point in [(1.0, 0.0), (-1.0, 0.0)]:
    H = numerical_hessian(bumpy, point)
    print(point, "eigenvalues", np.round(np.linalg.eigvalsh(H), 4), "->", classify_stationary_point(H))
```

Expected output:

```text
[[6. 2.]
 [2. 4.]]  by hand: [[6, 2], [2, 4]]
(1.0, 0.0) eigenvalues [2. 6.] -> minimum
(-1.0, 0.0) eigenvalues [-6.  2.] -> saddle
```

### Step 4: backpropagation by hand

Now the tiny network. We compute the gradient with the backward pass written above, then check every entry against central differences of the loss.

```python
from chain_jacobians import mlp_backward, mlp_forward

rng = np.random.default_rng(0)
d, p_hidden = 3, 4
params = {"W1": rng.normal(size=(p_hidden, d)), "b1": rng.normal(size=p_hidden),
          "w2": rng.normal(size=p_hidden), "b2": 0.1}
x_ex, y_ex = np.array([0.5, -1.0, 2.0]), 1.5

loss, cache = mlp_forward(params, x_ex, y_ex)
grads = mlp_backward(params, cache)
print(f"loss = {loss:.6f}")


def loss_after_nudge(name, idx, h):
    q = {k: np.array(v, dtype=float) for k, v in params.items()}
    q[name][idx] += h
    return mlp_forward(q, x_ex, y_ex)[0]


for name in ["W1", "b1", "w2", "b2"]:
    g = np.atleast_1d(np.asarray(grads[name], dtype=float))
    num = np.zeros(g.size)
    for k, idx in enumerate(np.ndindex(np.shape(params[name]))):
        num[k] = (loss_after_nudge(name, idx, 1e-6) - loss_after_nudge(name, idx, -1e-6)) / 2e-6
    print(f"{name:>2}: max |backprop - numerical| = {np.max(np.abs(g.ravel() - num)):.1e}")
```

Expected output:

```text
loss = 5.235461
W1: max |backprop - numerical| = 1.0e-09
b1: max |backprop - numerical| = 5.8e-10
w2: max |backprop - numerical| = 5.8e-10
b2: max |backprop - numerical| = 5.1e-10
```

Every parameter agrees to about 10⁻⁹ or better (the exact tiny values come from rounding and can vary). The backward pass needed one sweep; the numerical check needed two forward passes per parameter, 42 in all for these 21 parameters, and would need two billion for a billion-parameter model.

## Use it

PyTorch builds the chain of operations while the forward pass runs and walks it backwards on `.backward()`. `torch.autograd.functional` also returns whole Jacobians and Hessians.

```python
import torch
from torch.autograd.functional import hessian, jacobian

J_t = jacobian(lambda t: torch.stack([t[0] * torch.cos(t[1]), t[0] * torch.sin(t[1])]),
               torch.tensor(v))
print("torch Jacobian matches:", np.allclose(J_t.numpy(), J_hand))
H_t = hessian(lambda t: t[0] ** 3 + 2 * t[0] * t[1] ** 2, torch.tensor(p))
print("torch Hessian:", H_t.numpy().tolist())

tp = {k: torch.tensor(np.asarray(val, dtype=float), requires_grad=True) for k, val in params.items()}
z = tp["W1"] @ torch.tensor(x_ex) + tp["b1"]
y_hat = tp["w2"] @ torch.tanh(z) + tp["b2"]
loss_t = (y_hat - y_ex) ** 2
loss_t.backward()
print("same loss:", np.isclose(loss_t.item(), loss))
for name in ["W1", "b1", "w2", "b2"]:
    print(f"{name:>2} gradient matches torch:", np.allclose(tp[name].grad.numpy(), grads[name]))
```

Expected output:

```text
torch Jacobian matches: True
torch Hessian: [[6.0, 2.0], [2.0, 4.0]]
same loss: True
W1 gradient matches torch: True
b1 gradient matches torch: True
w2 gradient matches torch: True
b2 gradient matches torch: True
```

## Common mistakes

- **Multiplying Jacobians in the wrong order.** J_(g∘f) = J_g J_f, outer function on the left. If the shapes do not line up, the order is wrong; if they happen to line up (square matrices), the answer is silently wrong.
- **Mixing layouts.** In this book Jacobians are (outputs × inputs) and gradients have the shape of the variable. Some references lay derivatives out the other way (inputs × outputs). Check shapes against a known case, such as f(x) = Ax having Jacobian A, before trusting a formula from a new source.
- **Forgetting that the elementwise Jacobian is diagonal.** Backpropagating through tanh, ReLU or sigmoid is an elementwise product with σ'(z), not a matrix product with a full matrix. Writing out the full diagonal matrix wastes memory and time.
- **Dropping a road in the chain rule.** When a variable is used twice (a residual connection, a weight shared between layers), its gradient is the sum of the contributions from every use. PyTorch accumulates them; hand-written code often keeps only the last.
- **Reading a zero gradient as a minimum.** ∇f = 0 also holds at maxima and saddles. Check the Hessian's eigenvalues, or at least that the loss goes up in every direction you try.

## Summary

- The Jacobian of f: ℝⁿ → ℝᵐ is the m × n matrix of ∂fᵢ/∂xⱼ, and f(x + h) ≈ f(x) + J h.
- Chain rule: J_(g∘f)(x) = J_g(f(x)) J_f(x). Entry by entry: multiply along each path, add the paths.
- The Hessian is the symmetric matrix of second partials; at a stationary point its eigenvalues say minimum (all positive), maximum (all negative) or saddle (mixed).
- Backpropagation multiplies the chain of Jacobians from the loss end, carrying one gradient vector; for a scalar loss this costs a few forward passes regardless of the number of parameters.
- Verify hand-written backward passes with finite differences or `torch.autograd`.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Baydin, A. G., Pearlmutter, B. A., Radul, A. A., Siskind, J. M. (2018). Automatic differentiation in machine learning: a survey. *Journal of Machine Learning Research*, 18(153), 1–43. https://jmlr.org/papers/v18/17-468.html
- Dauphin, Y. N., Pascanu, R., Gulcehre, C., Cho, K., Ganguli, S., Bengio, Y. (2014). Identifying and attacking the saddle point problem in high-dimensional non-convex optimization. *Advances in Neural Information Processing Systems 27*. https://arxiv.org/abs/1406.2572
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. §5.2.2 (chain rule), §5.3 (Jacobians), §5.6 (backpropagation and automatic differentiation), §5.7 (higher-order derivatives). https://mml-book.com
- Werbos, P. J. (1982). Applications of advances in nonlinear sensitivity analysis. In *System Modeling and Optimization*, Lecture Notes in Control and Information Sciences 38, Springer, 762–770.
- Griewank, A., Walther, A. (2008). *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd ed. SIAM. https://doi.org/10.1137/1.9780898717761
- Jacobi, C. G. J. (1841). De determinantibus functionalibus. *Journal für die reine und angewandte Mathematik*, 22, 319–359.
- Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
