# 2.12 Matrix calculus

> Track: **Deep** · Time: ~80 min · Prerequisites: [2.11 The chain rule and Jacobians](../11-chain-rule-and-jacobians/README.md), [2.4 Linear systems and inverses](../04-linear-systems-and-inverses/README.md)
>
> You will be able to: differentiate scalar functions of vectors and matrices without writing out indices, derive the gradient identities ML uses most from three rules, and verify any such identity numerically.

**Origin.** Differentiating with respect to whole matrices by working with differentials, the method used here, was systematized by Jan Magnus and Heinz Neudecker in their book *Matrix Differential Calculus with Applications in Statistics and Econometrics*, first published in 1988 ([Magnus and Neudecker 2019](#references)). The *Matrix Cookbook* of Petersen and Pedersen is the identity list most ML researchers keep open ([Petersen and Pedersen 2012](#references)).

## Why this matters

Papers write gradients like ∇_W L = Xᵀ(XW − Y) in one line. Deriving them index by index takes a page and is easy to get wrong; looking them up is risky because sources use different layouts and silently transpose each other. With the method in this chapter you can derive the gradient of linear regression, ridge regression, a linear layer, softmax cross-entropy or a Gaussian log-likelihood in a few lines, and check the result in seconds. You need this to read the derivations in Parts 5 to 7 and to write custom backward passes.

## Intuition

In one variable, df = f'(x) dx: a small change dx in the input causes a change df in the output, and the derivative is the number in front of dx. The same holds for vectors and matrices. If you can write the change in f as "something paired with dX",

```text
df = Σᵢⱼ Gᵢⱼ dXᵢⱼ,
```

then G, a matrix of the same shape as X, is the gradient: entry (i, j) of G is how much f changes per unit change of Xᵢⱼ. The work is getting df into that form, and three facts about the trace (the sum of the diagonal) do almost all of it.

A tiny example before any theory. f(x) = x₁² + x₁x₂ = xᵀ A x with A = [[1, 1], [0, 0]]. By hand, ∇f = (2x₁ + x₂, x₁). The identity derived below says ∇(xᵀAx) = (A + Aᵀ)x = [[2, 1], [1, 0]] x = (2x₁ + x₂, x₁). Same answer, and it would be the same in 1,000 dimensions.

## The idea, precisely

### Layout

For a scalar f of a matrix X (m × n), the **gradient** ∇_X f is the m × n matrix with entries ∂f/∂Xᵢⱼ. For a vector x it is a vector shaped like x. This "same shape as the variable" layout is what PyTorch stores in `.grad`, and it is the one used throughout this book. Deisenroth et al. use the transposed (numerator) layout, in which the derivative of a scalar with respect to a column vector is a row vector, so their table reads ∂(xᵀBx)/∂x = xᵀ(B + Bᵀ) where ours reads (B + Bᵀ)x. Both are right; mixing them is the classic source of wrong transposes.

### The trace tricks

The trace of a square matrix is tr(M) = Σᵢ Mᵢᵢ. Three facts:

```text
(T1)  Σᵢⱼ Gᵢⱼ Hᵢⱼ = tr(Gᵀ H)                  the "pairing" of two same-shape matrices
(T2)  tr(M) = tr(Mᵀ),   and a scalar equals its own trace: c = tr(c)
(T3)  tr(ABC) = tr(BCA) = tr(CAB)              cyclic: move the last factor to the front
```

T1 says the gradient rule above is df = tr(Gᵀ dX). For vectors it is df = gᵀ dx. So:

```text
Rule:  if df = tr(Gᵀ dX)  then ∇_X f = G.      Equivalently, if df = tr(B dX) then ∇_X f = Bᵀ.
```

### Rules for differentials

A differential dF is the first-order change in F when its inputs change slightly. It obeys the rules you already know, with the order of matrix products kept:

```text
d(A X B) = A dX B                    A, B constant
d(X + Y) = dX + dY
d(X Y)   = dX Y + X dY               product rule, order kept
d(Xᵀ)    = (dX)ᵀ
d tr(X)  = tr(dX)
d(X⁻¹)   = −X⁻¹ dX X⁻¹               differentiate X X⁻¹ = I: dX X⁻¹ + X d(X⁻¹) = 0
d log|det X| = tr(X⁻¹ dX)            Jacobi's formula
```

Jacobi's formula is the one rule here that takes more than a line to prove ([Magnus and Neudecker 2019](#references), ch. 8). A quick check: for X = diag(x₁, ..., xₙ) with positive entries, log det X = Σ log xᵢ, whose change is Σ dxᵢ/xᵢ = tr(X⁻¹ dX).

### Deriving the identities

Each derivation is: write df, use the rules, rearrange with T2 and T3 into tr(B dX), read off ∇ = Bᵀ.

**Linear: f = aᵀx.** df = aᵀ dx, so ∇f = a.

**Quadratic form: f = xᵀAx.** df = dxᵀ A x + xᵀ A dx. The first term is a scalar, so it equals its transpose xᵀAᵀ dx. Hence df = xᵀ(Aᵀ + A) dx and

```text
∇(xᵀ A x) = (A + Aᵀ) x,     which is 2 A x when A is symmetric.
```

**Least squares: f = ‖Ax − b‖².** Let r = Ax − b, so f = rᵀr and dr = A dx. Then df = 2rᵀ dr = 2rᵀA dx, so ∇f = 2Aᵀ(Ax − b). Setting it to zero gives the **normal equations** AᵀA x = Aᵀb.

**Bilinear: f = aᵀXb.** df = aᵀ dX b = tr(aᵀ dX b) = tr(b aᵀ dX) by T3. Read off ∇ = (baᵀ)ᵀ = abᵀ.

**Trace of a product: f = tr(AXB).** df = tr(A dX B) = tr(BA dX), so ∇ = (BA)ᵀ = AᵀBᵀ. With B = I: ∇ tr(AX) = Aᵀ.

**Trace quadratic: f = tr(XᵀAX).** df = tr(dXᵀ A X) + tr(Xᵀ A dX). By T2 the first is tr(XᵀAᵀ dX). So df = tr(Xᵀ(Aᵀ + A) dX) and ∇ = (A + Aᵀ)X. With A = I this gives ∇‖X‖²_F = 2X, where ‖X‖²_F = Σ Xᵢⱼ² = tr(XᵀX) is the squared Frobenius norm.

**Multi-output least squares: f = ‖XW − Y‖²_F in W.** With R = XW − Y, df = 2 tr(Rᵀ dR) = 2 tr(Rᵀ X dW), so ∇_W f = 2XᵀR = 2Xᵀ(XW − Y).

**Log-determinant: f = log|det X|.** df = tr(X⁻¹ dX), so ∇ = X⁻ᵀ (which is X⁻¹ for symmetric X).

**Inverse: f = aᵀX⁻¹b.** df = −aᵀX⁻¹ dX X⁻¹b = −tr(X⁻¹b aᵀX⁻¹ dX), so ∇ = −(X⁻¹baᵀX⁻¹)ᵀ = −X⁻ᵀabᵀX⁻ᵀ.

**Log-sum-exp: f(z) = log Σₖ e^(zₖ).** ∂f/∂zⱼ = e^(zⱼ) / Σₖ e^(zₖ), so ∇f = softmax(z).

**Softmax cross-entropy: L(z) = −Σᵢ yᵢ log softmax(z)ᵢ**, with y a probability vector (one-hot for a single label). Since log softmax(z)ᵢ = zᵢ − logsumexp(z), L = −yᵀz + (Σᵢ yᵢ) logsumexp(z) = −yᵀz + logsumexp(z). Hence

```text
∇_z L = softmax(z) − y.
```

This is the gradient that flows back from the output of every classifier in Parts 6 and 7: predicted probabilities minus true ones.

### The table

All gradients in the same-shape layout. Each row is checked numerically in Build it.

| f | ∇ (same shape as the variable) | Condition |
| --- | --- | --- |
| aᵀx | a | |
| xᵀAx | (A + Aᵀ)x | 2Ax if A symmetric |
| ‖Ax − b‖² | 2Aᵀ(Ax − b) | |
| aᵀXb | abᵀ | |
| tr(AX) | Aᵀ | |
| tr(AXB) | AᵀBᵀ | |
| tr(XᵀAX) | (A + Aᵀ)X | |
| ‖X‖²_F | 2X | |
| ‖XW − Y‖²_F (in W) | 2Xᵀ(XW − Y) | |
| log\|det X\| | X⁻ᵀ | X invertible |
| aᵀX⁻¹b | −X⁻ᵀabᵀX⁻ᵀ | X invertible |
| logsumexp(z) | softmax(z) | |
| −yᵀ log softmax(z) | softmax(z) − y | Σ yᵢ = 1 |

### Derivatives with respect to a matrix: tensors and vectorization

So far the output was a scalar. If the output is a vector or a matrix and the input is a matrix, the derivative has one index per output entry and one per input entry. For F: ℝ^{p×q} → ℝ^{m×n} the derivative is a four-index array with entries ∂Fᵢⱼ/∂Xₖₗ, a tensor of shape (m, n, p, q): **(output shape) followed by (input shape)**. A vector-valued function of a matrix (n = 1, say) has shape (m, p, q), and a scalar of a matrix has just the gradient shape (p, q) we used above.

There is an alternative that keeps everything a matrix: flatten. Stack the entries of X into a vector vec(X) of length pq and those of F into vec(F) of length mn; the derivative is then the ordinary Jacobian of [2.11](../11-chain-rule-and-jacobians/README.md), an mn × pq matrix. The two views hold the same numbers (the tensor is that matrix with its rows and columns reshaped), and neither is a free lunch: the sizes multiply.

**Example 1: f(A) = Ax.** For A ∈ ℝ^{m×n} and a fixed x ∈ ℝⁿ, the output (Ax)ᵢ = Σₖ Aᵢₖxₖ depends on A only through row i, so

```text
∂(Ax)ᵢ / ∂Aⱼₖ = δᵢⱼ xₖ        (δᵢⱼ = 1 if i = j, else 0),     tensor shape (m, m, n).
```

With row-major flattening of A it is the m × mn matrix Iₘ ⊗ xᵀ (a Kronecker product): row i has the vector xᵀ in the block of row i of A, and zeros elsewhere.

**Example 2: F(R) = RᵀR.** For R ∈ ℝ^{m×n}, the entry (RᵀR)ₚq = Σᵢ Rᵢₚ Rᵢq. Differentiate with respect to Rᵢⱼ by the product rule; Rᵢₚ moves when p = j and Rᵢq moves when q = j:

```text
∂(RᵀR)ₚq / ∂Rᵢⱼ = δₚⱼ Rᵢq + Rᵢₚ δqⱼ,        tensor shape (n, n, m, n).
```

**Two more identities** that appear in least squares and in probabilistic models. For a symmetric W and a vector s,

```text
d/ds (x − As)ᵀ W (x − As) = −2 (x − As)ᵀ W A     as a row (numerator layout),
∇ₛ = −2 Aᵀ W (x − As)                             in this book's same-shape layout.
```

(Chain rule: with r = x − As, d(rᵀWr) = 2rᵀW dr and dr = −A ds.) Setting it to zero gives the weighted normal equations AᵀWA s = AᵀWx, which Bayesian linear regression and the Kalman filter reuse. For the determinant of an invertible X,

```text
d det X = det X · tr(X⁻¹ dX)      ⇒      ∇ det X = det X · X⁻ᵀ,
```

which is the table's row log|det X| = X⁻ᵀ multiplied by det X, since d log|det X| = d det X / det X.

**Why frameworks never build these tensors.** A training loss is a scalar L = ℓ(F(X)). With G = ∂L/∂F (same shape as F), the chain rule contracts G with the tensor: ∂L/∂Xₖₗ = Σᵢⱼ Gᵢⱼ ∂Fᵢⱼ/∂Xₖₗ. That sum can be organized so that the big tensor is never formed: the linear-layer backward pass above is exactly this contraction, done directly as GᵀX. For a 1000 × 1000 matrix X and F(X) = X², the full derivative tensor would have 10¹² entries, while the contraction needs only matrix products. PyTorch's `backward()` computes such vector-Jacobian products; `torch.autograd.functional.jacobian` builds the whole tensor and is for checking small cases, as in Step 4.

### Backward pass of a linear layer

PyTorch's `nn.Linear` computes Y = XWᵀ + b for a batch X (n × d_in) and weights W (d_out × d_in). Suppose the layers above have sent back G = ∂L/∂Y (n × d_out). Then dL = tr(Gᵀ dY) with dY = dX Wᵀ + X dWᵀ + 1 dbᵀ (1 is a column of n ones). Take each piece:

```text
dX term:  tr(Gᵀ dX Wᵀ) = tr(Wᵀ Gᵀ dX)                       (T3)        ⇒  ∂L/∂X = (WᵀGᵀ)ᵀ = G W
dW term:  tr(Gᵀ X dWᵀ) = tr(dW Xᵀ G) = tr(Xᵀ G dW)          (T2, T3)    ⇒  ∂L/∂W = (XᵀG)ᵀ = Gᵀ X
db term:  tr(Gᵀ 1 dbᵀ) = dbᵀ (Gᵀ 1)                                     ⇒  ∂L/∂b = Gᵀ 1
```

In summary:

```text
∂L/∂X = G W          (n × d_in)
∂L/∂W = Gᵀ X         (d_out × d_in), a sum of per-example outer products
∂L/∂b = Σ over rows of G
```

Shapes alone almost force these answers: GᵀX is the only product of G and X with W's shape. Shape-checking is a good habit, but it cannot catch a missing factor of 2 or a sign, so verify numerically.

## Build it

The identities live in [`src/matrix_calculus.py`](src/matrix_calculus.py) as a list: each entry has the function, its claimed gradient and a recipe for random inputs.

### Step 1: a gradient checker for any shape

Nudge each entry up and down by h and take the central difference, exactly as in [2.10](../10-partial-derivatives-and-gradients/README.md), but looping over every index of a matrix.

```python
import numpy as np


def numerical_grad(f, X, h=1e-6):
    X = np.array(X, dtype=float)
    G = np.empty_like(X)
    for idx in np.ndindex(X.shape):
        old = X[idx]
        X[idx] = old + h
        fp = f(X)
        X[idx] = old - h
        fm = f(X)
        X[idx] = old
        G[idx] = (fp - fm) / (2 * h)
    return G


# The tiny example from the intuition section.
A = np.array([[1.0, 1.0], [0.0, 0.0]])
x = np.array([0.5, -2.0])
print("numerical:      ", np.round(numerical_grad(lambda v: v @ A @ v, x), 6))
print("(A + A^T) x:    ", (A + A.T) @ x)
print("by hand (2x1 + x2, x1):", np.array([2 * x[0] + x[1], x[0]]))
```

Expected output:

```text
numerical:       [-1.   0.5]
(A + A^T) x:     [-1.   0.5]
by hand (2x1 + x2, x1): [-1.   0.5]
```

### Step 2: verify the whole table

```python
from matrix_calculus import IDENTITIES, check_identity

print(f"{'f':<26}{'gradient':<22}{'max error':>10}")
for ident in IDENTITIES:
    err = max(check_identity(ident, seed) for seed in range(3))
    print(f"{ident['name']:<26}{ident['grad_text']:<22}{err:>10.1e}")
```

Expected output:

```text
f                         gradient               max error
a^T x                     a                        1.8e-10
x^T A x                   (A + A^T) x              9.0e-10
||A x - b||^2             2 A^T (A x - b)          1.6e-09
a^T X b                   a b^T                    8.9e-11
tr(A X)                   A^T                      1.9e-10
tr(A X B)                 A^T B^T                  1.7e-10
tr(X^T A X)               (A + A^T) X              8.1e-10
||X||_F^2                 2 X                      9.8e-10
||X W - Y||_F^2 (in W)    2 X^T (X W - Y)          5.2e-09
log |det X|               X^-T                     9.4e-10
a^T X^-1 b                -X^-T a b^T X^-T         1.1e-10
logsumexp(z)              softmax(z)               1.5e-10
-y . log softmax(z)       softmax(z) - y           1.2e-10
```

Every error is at the level of rounding (10⁻⁸ or smaller; exact values vary by machine). A wrong identity, for example A instead of Aᵀ in tr(AX), gives errors of order 1. Try it: change one `grad` in the source and rerun.

### Step 3: the linear layer, checked against PyTorch

```python
import torch

from matrix_calculus import linear_layer_backward

rng = np.random.default_rng(0)
Xb, W, b = rng.normal(size=(5, 3)), rng.normal(size=(2, 3)), rng.normal(size=2)
target = rng.normal(size=(5, 2))

Xt = torch.tensor(Xb, requires_grad=True)
lin = torch.nn.Linear(3, 2).double()
with torch.no_grad():
    lin.weight.copy_(torch.tensor(W))
    lin.bias.copy_(torch.tensor(b))
Yt = lin(Xt)
Yt.retain_grad()
loss = ((Yt - torch.tensor(target)) ** 2).sum()
loss.backward()

G = Yt.grad.numpy()                       # dL/dY, sent back from the loss
dX, dW, db = linear_layer_backward(Xb, W, G)
print("dL/dX matches:", np.allclose(dX, Xt.grad.numpy()))
print("dL/dW matches:", np.allclose(dW, lin.weight.grad.numpy()))
print("dL/db matches:", np.allclose(db, lin.bias.grad.numpy()))
print("G = 2 (Y - target):", np.allclose(G, 2 * (Xb @ W.T + b - target)))
```

Expected output:

```text
dL/dX matches: True
dL/dW matches: True
dL/db matches: True
G = 2 (Y - target): True
```

### Step 4: Jacobian tensors of matrix-valued functions, checked with autograd

```python
import torch
from matrix_calculus import (contract_with_upstream, det_grad, jacobian_Ax_wrt_A, jacobian_gram_wrt_R,
                             weighted_residual_grad)

rs = np.random.default_rng(5)
m4, n4 = 3, 4
A4, x4 = rs.normal(size=(m4, n4)), rs.normal(size=n4)
T1 = jacobian_Ax_wrt_A(x4, m4)
auto1 = torch.autograd.functional.jacobian(lambda A: A @ torch.tensor(x4), torch.tensor(A4)).numpy()
print("d(Ax)/dA tensor shape:", T1.shape, " matches autograd:", np.allclose(T1, auto1))
print("flattened Jacobian shape:", T1.reshape(m4, m4 * n4).shape, " equals I kron x^T:", np.allclose(T1.reshape(m4, -1), np.kron(np.eye(m4), x4[None, :])))

R4 = rs.normal(size=(5, 3))
T2 = jacobian_gram_wrt_R(R4)
auto2 = torch.autograd.functional.jacobian(lambda R: R.T @ R, torch.tensor(R4)).numpy()
print("d(R^T R)/dR tensor shape:", T2.shape, " matches autograd:", np.allclose(T2, auto2))

# contracting the tensor with an upstream gradient equals the gradient of a scalar loss
G = rs.normal(size=(3, 3))
loss = lambda R: torch.sum(torch.tensor(G) * (R.T @ R))
Rt = torch.tensor(R4, requires_grad=True)
loss(Rt).backward()
print("contraction equals backward():", np.allclose(contract_with_upstream(G, T2), Rt.grad.numpy()),
      " also equals R (G + G^T):", np.allclose(Rt.grad.numpy(), R4 @ (G + G.T)))

# weighted least squares gradient, and the determinant gradient
Wm = rs.normal(size=(5, 5)); Wm = Wm @ Wm.T + np.eye(5)
A5, x5, s5 = rs.normal(size=(5, 3)), rs.normal(size=5), rs.normal(size=3)
numeric = np.array([(((x5 - A5 @ (s5 + e)) @ Wm @ (x5 - A5 @ (s5 + e))) - ((x5 - A5 @ (s5 - e)) @ Wm @ (x5 - A5 @ (s5 - e)))) / 2e-6
                    for e in 1e-6 * np.eye(3)])
print("weighted residual gradient:", np.allclose(weighted_residual_grad(x5, A5, Wm, s5), numeric, atol=1e-5))
X5 = rs.normal(size=(4, 4))
print("grad det X = det(X) X^-T:", np.allclose(det_grad(X5), numerical_grad(np.linalg.det, X5), atol=1e-6))
```

Expected output:

```text
d(Ax)/dA tensor shape: (3, 3, 4)  matches autograd: True
flattened Jacobian shape: (3, 12)  equals I kron x^T: True
d(R^T R)/dR tensor shape: (3, 3, 5, 3)  matches autograd: True
contraction equals backward(): True  also equals R (G + G^T): True
weighted residual gradient: True
grad det X = det(X) X^-T: True
```

## Use it

Setting a gradient to zero solves an optimization problem in closed form. For ridge regression, f(w) = ‖Xw − y‖² + λ‖w‖², the table gives ∇f = 2Xᵀ(Xw − y) + 2λw. Zero gradient means (XᵀX + λI)w = Xᵀy. Compare with NumPy's least-squares solver (λ = 0) and scikit-learn's `Ridge`, which minimizes exactly this objective.

```python
from sklearn.linear_model import Ridge

from matrix_calculus import least_squares_normal_equations

X_reg = rng.normal(size=(100, 4))
y_reg = X_reg @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.1 * rng.normal(size=100)

w_ne = least_squares_normal_equations(X_reg, y_reg)
w_np = np.linalg.lstsq(X_reg, y_reg, rcond=None)[0]
print("OLS, normal equations:", np.round(w_ne, 4))
print("OLS matches lstsq:    ", np.allclose(w_ne, w_np))

lam = 10.0
w_ridge = least_squares_normal_equations(X_reg, y_reg, lam)
sk = Ridge(alpha=lam, fit_intercept=False).fit(X_reg, y_reg)
print("ridge, closed form:   ", np.round(w_ridge, 4))
print("ridge matches sklearn:", np.allclose(w_ridge, sk.coef_))

grad_at_solution = 2 * X_reg.T @ (X_reg @ w_ridge - y_reg) + 2 * lam * w_ridge
print(f"|gradient| at the ridge solution: {np.linalg.norm(grad_at_solution):.1e}")
```

Expected output:

```text
OLS, normal equations: [ 0.9956 -1.9915  0.4994  2.9987]
OLS matches lstsq:     True
ridge, closed form:    [ 0.8844 -1.8308  0.4385  2.6953]
ridge matches sklearn: True
|gradient| at the ridge solution: 1.6e-13
```

Here every weight shrank. In general, ridge is guaranteed to shrink only the norm ‖w‖, not each coordinate: with correlated features an individual coefficient can grow or change sign. For real work, prefer `np.linalg.lstsq` or a QR/Cholesky solver over forming XᵀX when X is badly conditioned; [2.17](../17-numerical-stability/README.md) explains why.

## Common mistakes

- **Mixing layouts.** A formula from a numerator-layout source looks transposed in ours. Before using a formula, test it on a non-square case, where a transpose error changes the shape.
- **Assuming A is symmetric.** ∇(xᵀAx) is (A + Aᵀ)x. Writing 2Ax is right only when A = Aᵀ. Covariance and Hessian matrices are symmetric; a general weight matrix is not.
- **Breaking the product order.** d(XY) = dX Y + X dY, never dX Y + dY X: matrices do not commute. The trace can be rotated cyclically (T3), not shuffled arbitrarily.
- **Forgetting a constraint on X.** log|det X| needs X invertible. For a symmetric matrix such as a covariance, this chapter treats all n² entries as free and gets X⁻¹. If you instead count each off-diagonal pair once (as one parameter), the gradient becomes 2X⁻¹ − diag(X⁻¹). Both are correct for their parametrization; just do not mix them.
- **Trusting shape-checking alone.** Shapes catch transposes, not missing factors of 2 or wrong signs. Always finish with a numerical check.

## Summary

- Gradient layout: ∇_X f has the shape of X; this is PyTorch's `.grad`.
- Recipe: write the differential, reduce it to df = tr(B dX) with the trace rules, read off ∇ = Bᵀ.
- Trace rules: pairing Σ GᵢⱼHᵢⱼ = tr(GᵀH); tr(M) = tr(Mᵀ); tr(ABC) = tr(CAB).
- Core identities: ∇(xᵀAx) = (A + Aᵀ)x, ∇‖Ax − b‖² = 2Aᵀ(Ax − b), ∇ tr(AX) = Aᵀ, ∇ log|det X| = X⁻ᵀ, ∇_z cross-entropy(softmax(z), y) = softmax(z) − y.
- Linear layer Y = XWᵀ + b: ∂L/∂X = GW, ∂L/∂W = GᵀX, ∂L/∂b = column sums of G.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. §5.4 (gradients of vectors and matrices with respect to matrices, as tensors), §5.5 (useful identities). https://mml-book.com
- Magnus, J. R., Neudecker, H. (2019). *Matrix Differential Calculus with Applications in Statistics and Econometrics*, 3rd ed. Wiley. https://doi.org/10.1002/9781119541219
- Petersen, K. B., Pedersen, M. S. (2012). *The Matrix Cookbook*, version of November 15, 2012. Technical University of Denmark. https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf
- Parr, T., Howard, J. (2018). The matrix calculus you need for deep learning. arXiv:1802.01528. https://arxiv.org/abs/1802.01528
