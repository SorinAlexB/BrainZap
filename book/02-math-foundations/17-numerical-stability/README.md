# 2.17 Numerical stability in practice

> Track: **Core** · Time: ~70 min · Prerequisites: [2.9 Derivatives](../09-derivatives/README.md), [2.4 Linear systems and inverses](../04-linear-systems-and-inverses/README.md), [2.8 Singular value decomposition](../08-singular-value-decomposition/README.md)
>
> You will be able to: explain how floating-point numbers round, overflow and cancel, compute log-sum-exp, softmax, sigmoid and binary cross-entropy without NaNs, and use the condition number to predict how many digits a linear solve will lose.

**Origin.** Alan Turing introduced the term "condition number" in a 1948 paper on rounding errors in matrix computations ([Turing 1948](#references)). The floating-point arithmetic every CPU and GPU uses was standardized as IEEE 754 in 1985; William Kahan, its principal architect, received the 1989 Turing Award for his work on numerical analysis ([Goldberg 1991](#references); [Higham 2002](#references)).

## Why this matters

The mathematics of a softmax is perfect; the softmax you code may return `nan` the first time a logit reaches 1,000. A loss that is fine in float64 may overflow in the float16 used to save memory on a GPU. A regression solved through the normal equations may silently lose half of its significant digits. None of these are bugs in the formula. They come from computing with numbers that have about 16 (float64) or 7 (float32) significant digits and a largest value. Every serious ML library ships "stable" versions of a handful of functions for exactly this reason, and you need to know what they do and when to use them.

## Intuition

A float stores a number as a sign, about 16 significant decimal digits (in float64), and an exponent. Three things follow.

1. **Rounding.** 0.1 + 0.2 is stored as 0.30000000000000004. Any single operation is off by at most half a unit in the last digit, about 1 part in 10¹⁶. Harmless on its own.
2. **Overflow and underflow.** e^710 is larger than the largest float64 (about 1.8 × 10³⁰⁸) and becomes `inf`. e^−746 is smaller than the smallest positive float (about 4.9 × 10⁻³²⁴, reached through "subnormal" numbers that give up precision gradually below 2.2 × 10⁻³⁰⁸) and becomes 0. Then inf/inf = nan and log(0) = −inf.
3. **Cancellation.** Subtract two nearly equal numbers and the shared leading digits cancel, leaving only the noisy trailing digits. (1 + 10⁻¹⁵) − 1 gives 1.11 × 10⁻¹⁵, an 11% error, even though each step rounded correctly.

The fixes in this chapter are all one of three moves: rewrite a formula so it never forms a huge intermediate, rewrite it so it never subtracts nearly equal numbers, or pick an algorithm that does not amplify rounding error.

## The idea, precisely

### Floating-point numbers

A normal binary float is ±(1.f₁f₂...f_p)₂ × 2ᵉ with p fraction bits and an exponent e in a fixed range. The key constants (from `numpy.finfo` and `torch.finfo`):

| Format | Machine epsilon ε | Largest value | Smallest normal | Used for |
| --- | --- | --- | --- | --- |
| float64 | 2⁻⁵² ≈ 2.2 × 10⁻¹⁶ | 1.8 × 10³⁰⁸ | 2.2 × 10⁻³⁰⁸ | NumPy default, scientific code |
| float32 | 2⁻²³ ≈ 1.2 × 10⁻⁷ | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | PyTorch default, most training |
| float16 | 2⁻¹⁰ ≈ 9.8 × 10⁻⁴ | 65,504 | 6.1 × 10⁻⁵ | mixed-precision training |
| bfloat16 | 2⁻⁷ ≈ 7.8 × 10⁻³ | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | mixed-precision training, inference |

ε is the gap between 1 and the next larger float. The IEEE standard requires the basic operations (+, −, ×, /, √) to be correctly rounded, so

```text
fl(a ∘ b) = (a ∘ b)(1 + δ),     |δ| ≤ ε/2,
```

for any operation ∘ (barring overflow and underflow). bfloat16 keeps float32's range with far fewer digits; float16 keeps more digits but has a narrow range: it overflows above 65,504 and small gradients underflow below about 6 × 10⁻⁵, which is why float16 training multiplies the loss by a large scale factor before backpropagation and divides the gradients by it afterwards (loss scaling, [Micikevicius et al. 2018](#references)).

### Catastrophic cancellation

Suppose a and b each carry a tiny relative error, at most ε. Then a − b can carry a relative error as large as about ε(|a| + |b|)/|a − b|. When a ≈ b that factor is enormous. Two classic cases in ML code:

- **Variance as E[x²] − E[x]².** For data with mean 10⁹ and standard deviation 1, both terms are about 10¹⁸, and their difference, 1, is far below the rounding error of 10¹⁸ (about 10² in float64). The answer can be anything, even negative. The **two-pass formula**, mean of (x − x̄)², subtracts the mean first and is accurate.
- **1 − cos x for small x.** cos(10⁻⁸) rounds to exactly 1. Use the identity 1 − cos x = 2 sin²(x/2) instead, which never subtracts.

### Log-sum-exp

Many models produce scores z₁, ..., z_k (logits) and need log Σᵢ e^(zᵢ). With z = (1000, 1000), the naive formula overflows: e^1000 = inf. With z = (−1000, −1000) it underflows to log 0 = −inf. The fix: for any constant m,

```text
log Σᵢ e^(zᵢ) = log ( e^m Σᵢ e^(zᵢ − m) ) = m + log Σᵢ e^(zᵢ − m).
```

Choose m = max zᵢ. Then every exponent zᵢ − m is ≤ 0, so nothing overflows, and the largest term is e⁰ = 1, so the sum is at least 1 and its log is finite. For z = (1000, 1000) this gives 1000 + log 2 exactly as it should.

### Softmax and log-softmax

The softmax pᵢ = e^(zᵢ)/Σⱼ e^(zⱼ) is unchanged if you subtract the same m from every zᵢ, because the factor e^(−m) cancels between top and bottom. So the stable softmax is

```text
softmax(z) = softmax(z − max z).
```

For a cross-entropy loss you need log pᵢ. Computing softmax and then log fails when some pᵢ underflows to 0 (log 0 = −inf, and its gradient is nan). The direct formula is exact and stable:

```text
log softmax(z)ᵢ = zᵢ − logsumexp(z).
```

This is why PyTorch's `cross_entropy` takes logits, not probabilities: it calls `log_softmax` internally.

### Sigmoid, softplus and binary cross-entropy

The sigmoid σ(z) = 1/(1 + e^(−z)) overflows e^(−z) for z below about −709. Multiplying top and bottom by e^z gives the equal form e^z/(1 + e^z), which is safe for z < 0. Use the first form for z ≥ 0 and the second for z < 0.

For binary classification with a logit z and label y ∈ {0, 1}, binary cross-entropy is ℓ = −[y log σ(z) + (1 − y) log(1 − σ(z))]. Computing σ(z) first and then taking logs breaks when σ(z) rounds to exactly 1 (z above about 37 in float64, above about 17 in float32): log(1 − 1) = −inf. Simplify first. Define **softplus**(z) = log(1 + e^z). Then

```text
log σ(z)       = −log(1 + e^(−z)) = −softplus(−z)
log(1 − σ(z))  = log σ(−z)         = −softplus(z)          since 1 − σ(z) = σ(−z)
ℓ = y softplus(−z) + (1 − y) softplus(z) = softplus(z) − y z     using softplus(−z) = softplus(z) − z.
```

And softplus itself is computed stably as max(z, 0) + log1p(e^(−|z|)): the exponent is never positive, and `log1p` keeps accuracy when e^(−|z|) is tiny ([2.13](../13-taylor-series-and-approximation/README.md) shows why). This is what PyTorch's `binary_cross_entropy_with_logits` computes; it is why you should feed logits, not sigmoid outputs, to the loss.

### Conditioning: when the problem itself amplifies errors

Some problems are sensitive no matter how carefully you compute. The **condition number** of a problem is the worst-case ratio of the relative change in the answer to the relative change in the input. For solving Ax = b it is

```text
κ(A) = ‖A‖ ‖A⁻¹‖ = σ_max / σ_min           (2-norm; σ are the singular values, see 2.8)
```

and a perturbation of relative size δ in b can change x by a relative κ(A)·δ. Since stored data already carries relative error about ε, expect to lose roughly **log₁₀ κ(A) significant digits**. κ = 10¹⁰ in float64 leaves about 6 correct digits; in float32 it leaves none.

Distinguish two words. A problem is **ill-conditioned** if κ is large: nothing can fix that except reformulating the problem (rescaling features, regularizing). An algorithm is **unstable** if it loses more accuracy than the conditioning forces. The normal equations for least squares, (XᵀX)w = Xᵀy, are an example of the second kind: κ(XᵀX) = κ(X)², so they square the condition number, while QR- and SVD-based solvers such as `np.linalg.lstsq` work with κ(X) ([Higham 2002, ch. 20](#references)). For problems whose fit is close to exact (small residual), as in the Step 5 demo, with κ(X) = 10⁶ the normal equations can lose about 12 digits and `lstsq` about 6. With a large residual the sensitivity of least squares itself has a κ(X)² term, so even QR or SVD solutions can lose about 2·log₁₀ κ digits ([Higham 2002, ch. 20](#references)).

## Build it

The functions live in [`src/numerics_stability.py`](src/numerics_stability.py).

### Step 1: what a float can hold

```python
import numpy as np

print("0.1 + 0.2 =", repr(0.1 + 0.2))
print("float64 eps:", np.finfo(np.float64).eps, " 1 + eps/2 == 1:", 1.0 + np.finfo(float).eps / 2 == 1.0)
print("float32 eps:", np.finfo(np.float32).eps)
print("float16 max:", np.finfo(np.float16).max)
with np.errstate(over="ignore"):
    print("exp(709), exp(710):", np.exp(709.0), np.exp(710.0))
print("exp(-745), exp(-746):", np.exp(-745.0), np.exp(-746.0))
print("(1 + 1e-15) - 1 =", (1 + 1e-15) - 1)
```

Expected output:

```text
0.1 + 0.2 = 0.30000000000000004
float64 eps: 2.220446049250313e-16  1 + eps/2 == 1: True
float32 eps: 1.1920929e-07
float16 max: 6.55e+04
exp(709), exp(710): 8.218407461554972e+307 inf
exp(-745), exp(-746): 5e-324 0.0
(1 + 1e-15) - 1 = 1.1102230246251565e-15
```

### Step 2: cancellation in the variance

```python
from numerics_stability import variance_naive, variance_two_pass

rng = np.random.default_rng(0)
x = 1e9 + rng.normal(size=10_000)          # true variance is about 1
print(f"naive E[x^2] - E[x]^2: {variance_naive(x):.6f}")
print(f"two-pass:              {variance_two_pass(x):.6f}")
print(f"np.var:                {np.var(x):.6f}")
print(f"same data, mean removed first, naive: {variance_naive(x - 1e9):.6f}")
```

Expected output:

```text
naive E[x^2] - E[x]^2: -128.000000
two-pass:              0.996157
np.var:                0.996157
same data, mean removed first, naive: 0.996157
```

The naive result is garbage (the exact value depends on rounding details), while the two-pass value matches NumPy. Shifting the data first, so its mean is near 0, rescues even the naive formula: the problem is cancellation, not the data.

### Step 3: log-sum-exp and softmax

```python
from numerics_stability import (log_softmax, logsumexp, logsumexp_naive, softmax,
                                softmax_naive)

for z in [np.array([1.0, 2.0, 3.0]), np.array([1000.0, 1000.0]), np.array([-1000.0, -1000.0])]:
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        print(f"z = {z}: naive {logsumexp_naive(z)}, stable {logsumexp(z):.6f}")

big = np.array([1000.0, 999.0, 0.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("naive softmax:", softmax_naive(big))
print("stable softmax:", softmax(big))
with np.errstate(divide="ignore"):
    print("log(softmax):", [f"{v:.4f}" for v in np.log(softmax(big))])
print("log_softmax:  ", [f"{v:.4f}" for v in log_softmax(big)])
```

Expected output:

```text
z = [1. 2. 3.]: naive 3.40760596444438, stable 3.407606
z = [1000. 1000.]: naive inf, stable 1000.693147
z = [-1000. -1000.]: naive -inf, stable -999.306853
naive softmax: [nan nan  0.]
stable softmax: [0.73105858 0.26894142 0.        ]
log(softmax): ['-0.3133', '-1.3133', '-inf']
log_softmax:   ['-0.3133', '-1.3133', '-1000.3133']
```

The third softmax entry is e^(−1000) relative to the first, which underflows to 0 as a probability. Its log, −1000.31, is a perfectly ordinary number, and only `log_softmax` gets it.

### Step 4: sigmoid and binary cross-entropy

```python
from numerics_stability import bce_naive, bce_with_logits, sigmoid, sigmoid_naive

z = np.array([-800.0, -40.0, 0.0, 40.0, 800.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("naive sigmoid: ", [f"{v:.3g}" for v in sigmoid_naive(z)])
    naive_slope = np.exp(-z) / (1 + np.exp(-z)) ** 2          # sigma'(z) written naively
print("stable sigmoid:", [f"{v:.3g}" for v in sigmoid(z)])
print("naive sigma'(z):", [f"{v:.3g}" for v in naive_slope])
print("stable sigma(z) sigma(-z):", [f"{v:.3g}" for v in sigmoid(z) * sigmoid(-z)])

logits = np.array([-50.0, -5.0, 0.0, 5.0, 50.0])
labels = np.array([1.0, 1.0, 1.0, 0.0, 0.0])           # the first and last are confidently wrong
with np.errstate(divide="ignore", invalid="ignore"):
    print("BCE via probabilities:", bce_naive(logits, labels))
print("BCE with logits:      ", bce_with_logits(logits, labels))
```

Expected output:

```text
naive sigmoid:  ['0', '4.25e-18', '0.5', '1', '1']
stable sigmoid: ['0', '4.25e-18', '0.5', '1', '1']
naive sigma'(z): ['nan', '4.25e-18', '0.25', '4.25e-18', '0']
stable sigma(z) sigma(-z): ['0', '4.25e-18', '0.25', '4.25e-18', '0']
BCE via probabilities: [50.          5.00671535  0.69314718  5.00671535         inf]
BCE with logits:       [50.          5.00671535  0.69314718  5.00671535 50.        ]
```

A confidently wrong prediction should cost a lot, about |z| = 50, and the logit form says exactly that. Through probabilities, σ(50) rounds to 1, log(1 − 1) = −inf, and the loss is `inf`; one such example makes the whole batch's gradient useless. The sigmoid values agree: 1/(1 + inf) happens to give the right limit 0. The naive formula's trouble shows up one step later, in the derivative: written as e^(−z)/(1 + e^(−z))², it becomes inf/inf = nan at z = −800. The stable form σ(z)σ(−z) equals σ(z)(1 − σ(z)) but avoids the subtraction 1 − σ(z), which would round to 0 at z = 40 and lose the true slope 4.25 × 10⁻¹⁸. A single nan in a gradient spreads to every weight it touches.

### Step 5: condition numbers and lost digits

The Hilbert matrix, Hᵢⱼ = 1/(i + j + 1), is a famous ill-conditioned matrix. Solve Hx = b for a known x and count correct digits.

```python
from numerics_stability import digits_lost

print(f"{'n':>3} {'cond':>9} {'digits lost (pred.)':>20} {'rel. error':>11}")
for n in [4, 8, 12]:
    i = np.arange(n)
    H = 1.0 / (i[:, None] + i[None, :] + 1)
    x_true = np.ones(n)
    x_hat = np.linalg.solve(H, H @ x_true)
    err = np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true)
    print(f"{n:>3} {np.linalg.cond(H):>9.1e} {digits_lost(H):>20.1f} {err:>11.1e}")
```

Expected output:

```text
  n      cond  digits lost (pred.)  rel. error
  4   1.6e+04                  4.2     3.4e-14
  8   1.5e+10                 10.2     6.7e-08
 12   1.6e+16                 16.2     1.3e-01
```

The error stays below about ε·κ and grows with it: with κ near 10¹⁶ (n = 12) almost no digits survive. The exact errors depend on rounding and may differ slightly on your machine; their growth will not.

Now least squares on an ill-conditioned design: polynomial features 1, t, t², ..., t¹⁰ on [0, 1], with exact data so the right answer is known.

```python
t = np.linspace(0, 1, 50)
X = np.vander(t, 11, increasing=True)
w_true = np.ones(11)
y_exact = X @ w_true

w_normal = np.linalg.solve(X.T @ X, X.T @ y_exact)
w_lstsq = np.linalg.lstsq(X, y_exact, rcond=None)[0]
print(f"cond(X) = {np.linalg.cond(X):.1e}, cond(X^T X) = {np.linalg.cond(X.T @ X):.1e}")
print(f"relative error, normal equations: {np.linalg.norm(w_normal - w_true) / np.linalg.norm(w_true):.1e}")
print(f"relative error, lstsq (SVD):      {np.linalg.norm(w_lstsq - w_true) / np.linalg.norm(w_true):.1e}")
```

Expected output:

```text
cond(X) = 2.0e+07, cond(X^T X) = 4.1e+14
relative error, normal equations: 1.0e-03
relative error, lstsq (SVD):      5.5e-10
```

Squaring the condition number cost the normal equations about 6 more digits than `lstsq` lost. (The exact errors vary with the platform's BLAS; the gap between them is the point.) For real polynomial fits, use an orthogonal basis or scale t to [−1, 1]; for linear models in general, standardize features. Both reduce κ itself.

## Use it

SciPy and PyTorch provide all of these, and they agree with ours.

```python
import torch
from scipy.special import expit, log_softmax as sp_log_softmax, logsumexp as sp_logsumexp

z = np.array([1000.0, 999.0, 0.0])
print("logsumexp  ours / scipy / torch:", logsumexp(z), sp_logsumexp(z), torch.logsumexp(torch.tensor(z), 0).item())
print("log_softmax matches scipy:", np.allclose(log_softmax(z), sp_log_softmax(z)))
print("sigmoid matches scipy.special.expit:", np.allclose(sigmoid(np.linspace(-800, 800, 101)), expit(np.linspace(-800, 800, 101))))

tl, ty = torch.tensor(logits), torch.tensor(labels)
torch_bce = torch.nn.functional.binary_cross_entropy_with_logits(tl, ty, reduction="none")
print("BCE with logits matches torch:", np.allclose(bce_with_logits(logits, labels), torch_bce.numpy()))

# float16 overflows early; bfloat16 keeps float32's range with fewer digits.
print("65504 * 2 in float16:", torch.tensor(65504.0, dtype=torch.float16) * 2)
print("same in bfloat16:    ", torch.tensor(65504.0, dtype=torch.bfloat16) * 2)
```

Expected output:

```text
logsumexp  ours / scipy / torch: 1000.3132616875182 1000.3132616875182 1000.3132616875182
log_softmax matches scipy: True
sigmoid matches scipy.special.expit: True
BCE with logits matches torch: True
65504 * 2 in float16: tensor(inf, dtype=torch.float16)
same in bfloat16:     tensor(131072., dtype=torch.bfloat16)
```

The rule of thumb: never write `log(softmax(z))`, `log(sigmoid(z))`, `log(1 + x)`, `exp(x) − 1` or `BCELoss(sigmoid(z), y)` yourself. Use `log_softmax`, `logsigmoid`, `log1p`, `expm1` and `BCEWithLogitsLoss`. bfloat16 printed 131072 rather than 131008 because 65504 itself is rounded to 65536 when stored: bfloat16 keeps only 8 significant bits.

## Common mistakes

- **Feeding probabilities to a loss that expects logits, or the reverse.** `CrossEntropyLoss` and `BCEWithLogitsLoss` apply log-softmax and log-sigmoid themselves. Applying softmax or sigmoid first both loses stability and computes the wrong loss.
- **Adding a tiny epsilon to hide a log(0).** `log(p + 1e-8)` stops the NaN but caps the loss and distorts gradients. Rewrite in log space instead.
- **Computing a variance or correlation as E[x²] − E[x]² in float32.** With a large mean, cancellation can make it negative. Use two-pass or Welford's online method (exercise 3).
- **Solving least squares through XᵀX.** It squares the condition number. Use `lstsq`, QR, or a library solver; standardize features to reduce κ.
- **Comparing floats with `==`.** 0.1 + 0.2 != 0.3. Use `np.isclose` or `math.isclose` with a tolerance that reflects the precision you expect.

## Summary

- float64 has ε ≈ 2.2 × 10⁻¹⁶ (about 16 digits); float32 ε ≈ 1.2 × 10⁻⁷; float16 overflows above 65,504; bfloat16 has float32's range with about 2 to 3 digits.
- Subtracting nearly equal numbers destroys digits: compute variance by two passes, 1 − cos x as 2 sin²(x/2).
- logsumexp(z) = m + log Σ e^(zᵢ − m) with m = max z; softmax(z) = softmax(z − max z); log_softmax = z − logsumexp(z).
- Binary cross-entropy from logits: softplus(z) − yz, with softplus(z) = max(z, 0) + log1p(e^(−|z|)).
- κ(A) = σ_max/σ_min; a solve loses about log₁₀ κ digits. The normal equations square κ; `lstsq` does not.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*, 23(1), 5–48. https://doi.org/10.1145/103162.103163
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM. https://doi.org/10.1137/1.9780898718027
- Blanchard, P., Higham, D. J., Higham, N. J. (2021). Accurately computing the log-sum-exp and softmax functions. *IMA Journal of Numerical Analysis*, 41(4), 2311–2330. https://doi.org/10.1093/imanum/draa038
- Micikevicius, P., et al. (2018). Mixed precision training. *ICLR 2018*. https://arxiv.org/abs/1710.03740
- Turing, A. M. (1948). Rounding-off errors in matrix processes. *The Quarterly Journal of Mechanics and Applied Mathematics*, 1(1), 287–308. https://doi.org/10.1093/qjmam/1.1.287
- IEEE (2019). *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019. https://doi.org/10.1109/IEEESTD.2019.8766229
- PyTorch documentation. `torch.nn.BCEWithLogitsLoss`. https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
