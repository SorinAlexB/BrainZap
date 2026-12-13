# 1.7 Floating point and numerical precision

> Track: **Core** · Time: ~75 min · Prerequisites: [1.6 How computers work](../06-how-computers-work/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: decode a float64, float32, float16 or bfloat16 bit pattern by hand, state each format's range and precision, explain why 0.1 + 0.2 ≠ 0.3, recognize catastrophic cancellation, and compute log-sum-exp and softmax without overflow.

**Origin.** The IEEE 754 standard for binary floating-point arithmetic was published in 1985, with William Kahan as its principal architect; Kahan received the 1989 Turing Award largely for this work. The standard was revised in 2008 (adding the 16-bit format, decimal formats and the fused multiply-add) and in 2019 ([IEEE 2019](#references)). The bfloat16 ("brain floating point") format was introduced by Google Brain and first used in Google's TPUs; [Kalamkar et al. (2019)](#references) evaluated it for deep-learning training.

## Why this matters

Every number in a neural network is a floating-point number, and most of them are stored with far less precision than you might assume. Mixed-precision training keeps activations in 16 bits. A softmax over large logits overflows to `inf` and produces `nan` if computed naively. A variance computed as "mean of squares minus square of mean" can come out negative. A loss that stops decreasing may simply be adding updates too small for float16 to represent. Sums of many numbers are order-dependent, which is one reason GPU training is not bit-for-bit reproducible. These are not edge cases: each one has stopped real training runs. Knowing how floats work turns them from mysteries into bugs you can predict.

## Intuition

Floating point is scientific notation in base 2 with a fixed number of digits. In decimal with 3 significant digits you can write 1.23 × 10⁵ and 1.23 × 10⁻⁵, a huge range, but between 1.00 and 10.0 you only have the numbers 1.00, 1.01, ..., 9.99. Three consequences follow:

1. **Gaps grow with size.** Near 1 the gap between neighbours is 0.01; near 1,000 it is 10. The *relative* gap stays about the same.
2. **Most numbers are rounded.** 1/3 becomes 3.33 × 10⁻¹. In base 2, so does 1/10: 0.1 has an infinitely repeating binary expansion (0.000110011001100...), just as 1/3 repeats in decimal.
3. **Subtraction can destroy digits.** 1.24 − 1.23 = 0.01, a result with one significant digit: if each input carried a rounding error of up to 0.005, the answer could be off by 100%.

## The idea, precisely

### The format

A binary floating-point number has three fields: a **sign** bit s, an **exponent** field e of E bits, and a **fraction** field f of F bits. For a *normal* number (0 < e < 2^E − 1) its value is

```text
value = (−1)^s × (1 + f / 2^F) × 2^(e − bias),      bias = 2^(E−1) − 1
```

The leading 1 is not stored (the *hidden bit*), so the **significand** 1.f has F + 1 bits of precision. Special exponent values:

- e = 0: **subnormal** numbers (−1)^s × (f / 2^F) × 2^(1 − bias), with no hidden 1, filling the gap between 0 and the smallest normal number; f = 0 gives +0 and −0.
- e = all ones: **infinity** if f = 0, **NaN** ("not a number", e.g. 0/0 or inf − inf) otherwise.

The four formats used in ML:

| Format | Bits: sign / exponent / stored fraction | Bias | Precision (bits, F + 1) | Machine epsilon 2^−F | Largest finite | Smallest normal | Decimal digits (about) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float64 (double) | 1 / 11 / 52 | 1023 | 53 | 2⁻⁵² ≈ 2.22 × 10⁻¹⁶ | ≈ 1.80 × 10³⁰⁸ | ≈ 2.23 × 10⁻³⁰⁸ | 15 to 16 |
| float32 (single) | 1 / 8 / 23 | 127 | 24 | 2⁻²³ ≈ 1.19 × 10⁻⁷ | ≈ 3.40 × 10³⁸ | ≈ 1.18 × 10⁻³⁸ | 7 |
| float16 (half) | 1 / 5 / 10 | 15 | 11 | 2⁻¹⁰ ≈ 9.77 × 10⁻⁴ | 65,504 | ≈ 6.10 × 10⁻⁵ | 3 |
| bfloat16 | 1 / 8 / 7 | 127 | 8 | 2⁻⁷ = 7.81 × 10⁻³ | ≈ 3.39 × 10³⁸ | ≈ 1.18 × 10⁻³⁸ | 2 to 3 |

bfloat16 is the top 16 bits of a float32: the same 8-bit exponent and so the same range, but only 7 stored fraction bits (8 bits of precision counting the hidden bit). float16 stores 10 fraction bits (11 bits of precision), 3 more than bfloat16, but has a far narrower range: it overflows above 65,504 and underflows: the smallest positive value is about 6 × 10⁻⁸, and anything below half of that (about 3 × 10⁻⁸) becomes zero, which is where small gradients end up. bfloat16 has float32's range, so it rarely overflows or underflows, which is why it is popular for training. float16 training needs *loss scaling*: multiply the loss (and so every gradient) by a large factor such as 2¹⁶ before backpropagation so that small gradients stay representable, then divide the gradients by it before the update ([Micikevicius et al. 2018](#references)).

### Machine epsilon and rounding

**Machine epsilon** ε is the gap between 1 and the next representable number, 2^−F. Every arithmetic operation (+, −, ×, ÷, √) is **correctly rounded**: it returns the exact result rounded to the nearest representable number, ties going to the one with an even last bit ("round half to even"). So for any operation ⊕ on floats a, b (without overflow or underflow),

```text
fl(a ⊕ b) = (a ⊕ b)(1 + δ),     |δ| ≤ u = ε / 2
```

u is the **unit roundoff**; some books call u itself machine epsilon, so check the definition when comparing sources. Each single operation is accurate to a relative error of about 10⁻¹⁶ in float64. Trouble comes from how errors *combine*.

Two consequences you will meet:

- **Spacing.** The gap between neighbouring floats near x is about ε·|x|. In float32 the integers stop being exact at 2²⁴ = 16,777,216: 16,777,217 rounds to 16,777,216. In float16 the gap reaches 2 at 2,048, so 2,049 is not representable.
- **Absorption.** If |b| < u·|a|, then a + b = a exactly. Adding a learning-rate-sized update of 10⁻⁴ to a float16 weight of 1.0 does nothing, because ε/2 ≈ 4.9 × 10⁻⁴. This is why mixed-precision training keeps a float32 master copy of the weights.

### Catastrophic cancellation

Subtracting two nearly equal numbers is exact (no new rounding), but it exposes the rounding errors already in them. If a and b each carry relative error u and a − b is much smaller than a, the relative error of the difference is about u·|a| / |a − b|, which can be huge. Example: f(x) = (1 − cos x) / x² tends to 1/2 as x → 0. At x = 10⁻⁸, cos x = 1 − 5 × 10⁻¹⁷ rounds to exactly 1.0 in float64, so the naive formula returns 0. The fix is algebra, not more precision: 1 − cos x = 2 sin²(x/2), which has no subtraction.

The same thing happens in statistics. The variance formula Var(x) = mean(x²) − mean(x)² subtracts two huge, nearly equal numbers when the data have a large mean and a small spread. The two-pass formula mean((x − mean(x))²) does not.

### Summation

Adding n numbers one after another can accumulate an error that grows roughly in proportion to n·u in the worst case. Better methods:

- **Pairwise summation** (add in a balanced tree) grows like log₂(n)·u in the worst case. NumPy's `np.sum` uses it for contiguous float arrays.
- **Kahan (compensated) summation** carries the rounding error of each addition into the next, giving an error bound essentially independent of n ([Kahan 1965](#references)). Python's built-in `sum()` uses a compensated algorithm for floats since Python 3.12.
- **`math.fsum`** returns the correctly rounded sum of the exact values.

Floating-point addition is **not associative**: (a + b) + c can differ from a + (b + c). Parallel hardware adds in different orders on different runs, so results can differ in the last bits.

### Preview: log-sum-exp

Classification models output **logits** z₁, ..., z_k and turn them into probabilities with softmax, softmax(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). Cross-entropy needs log Σⱼ exp(zⱼ). Computed directly, exp(1000) overflows to inf. The identity, for any constant m,

```text
log Σⱼ exp(zⱼ) = m + log Σⱼ exp(zⱼ − m)
```

holds because Σ exp(zⱼ) = exp(m)·Σ exp(zⱼ − m). Choosing m = max zⱼ makes the largest exponent exp(0) = 1, so nothing overflows, and at least one term is 1, so the sum cannot underflow to 0 and the log stays finite. This **log-sum-exp trick** is inside every softmax and cross-entropy implementation. [2.17 Numerical stability in practice](../../02-math-foundations/17-numerical-stability/README.md) develops it, together with condition numbers and stable versions of other common formulas.

## Build it

The code is in [`src/fp_bits.py`](src/fp_bits.py). `float_to_bits` gets the bit pattern (from `struct`, NumPy, or for bfloat16 by rounding the float32 pattern), and `bits_to_float` decodes it with the formula above, from scratch.

### Step 1: look inside a float

```python
from fp_bits import FORMATS, FLOAT64, FLOAT32, FLOAT16, BFLOAT16, describe, round_to

print(describe(-6.5, FLOAT32))
for fmt in FORMATS.values():
    print(describe(0.1, fmt))
```

Expected output:

```text
 float32: 1 10000001 10100000000000000000000  exponent 129 - 127 =    2  value -6.5
 float64: 0 01111111011 1001100110011001100110011001100110011001100110011010  exponent 1019 - 1023 =   -4  value 0.1
 float32: 0 01111011 10011001100110011001101  exponent 123 - 127 =   -4  value 0.10000000149011612
 float16: 0 01011 1001100110  exponent 11 - 15 =   -4  value 0.0999755859375
bfloat16: 0 01111011 1001101  exponent 123 - 127 =   -4  value 0.10009765625
```

Decode −6.5 by hand: sign 1 (negative); exponent 10000001₂ = 129, minus the bias 127 gives 2; fraction .101₂ = 1/2 + 1/8 = 0.625, so the significand is 1.625. Value: −1.625 × 2² = −6.5, exact. For 0.1 every format shows the start of the repeating pattern 1001 1001 ..., cut off and rounded; float64 prints as `0.1` only because Python prints the shortest decimal string that rounds back to the same float. The true stored value is slightly above 0.1:

```python
from decimal import Decimal

print(Decimal(0.1))
print(0.1 + 0.2 == 0.3, 0.1 + 0.2, abs((0.1 + 0.2) - 0.3) < 1e-12)
```

Expected output:

```text
0.1000000000000000055511151231257827021181583404541015625
False 0.30000000000000004 True
```

### Step 2: range and precision of each format

```python
print(f"{'format':>8} {'bias':>5} {'epsilon':>10} {'max finite':>11} {'min normal':>11}")
for f in FORMATS.values():
    print(f"{f.name:>8} {f.bias:>5} {f.epsilon:>10.3g} {f.max_value:>11.4g} {f.min_normal:>11.4g}")

print("float16(70000) =", round_to(70_000, FLOAT16), "  float16(2049) =", round_to(2049, FLOAT16))
print("float32(2**24 + 1) =", round_to(2**24 + 1, FLOAT32), "  bfloat16(257) =", round_to(257, BFLOAT16))
print("float16: 1 + 1e-4 =", round_to(1 + 1e-4, FLOAT16), "  bfloat16: 1 + 1e-3 =", round_to(1 + 1e-3, BFLOAT16))
```

Expected output:

```text
  format  bias    epsilon  max finite  min normal
 float64  1023   2.22e-16  1.798e+308  2.225e-308
 float32   127   1.19e-07   3.403e+38   1.175e-38
 float16    15   0.000977    6.55e+04   6.104e-05
bfloat16   127    0.00781    3.39e+38   1.175e-38
float16(70000) = inf   float16(2049) = 2048.0
float32(2**24 + 1) = 16777216.0   bfloat16(257) = 256.0
float16: 1 + 1e-4 = 1.0   bfloat16: 1 + 1e-3 = 1.0
```

(The `.4g` format prints float16's maximum, 65,504, as 6.55e+04.) Each property comes straight from the formula: the largest finite number has the largest normal exponent, e = 2^E − 2, and an all-ones fraction, so it is (2 − 2^−F) × 2^bias; for float16 that is (2 − 2⁻¹⁰) × 2¹⁵ = 65,504.

### Step 3: find machine epsilon by experiment

```python
from fp_bits import machine_epsilon

eps = machine_epsilon()
print(eps, eps == 2.0**-52, 1.0 + eps / 2 == 1.0, 1.0 + eps == 1.0)
```

Expected output:

```text
2.220446049250313e-16 True True False
```

1 + ε/2 is exactly halfway between 1 and 1 + ε; round half to even picks 1, whose last bit is 0.

### Step 4: catastrophic cancellation

```python
from fp_bits import one_minus_cos_naive, one_minus_cos_stable

print(f"{'x':>6} {'naive':>22} {'stable':>22}")
for x in [1e-1, 1e-4, 1e-6, 1e-8]:
    print(f"{x:>6.0e} {one_minus_cos_naive(x):>22.16f} {one_minus_cos_stable(x):>22.16f}")
```

Expected output:

```text
     x                  naive                 stable
 1e-01     0.4995834721974178     0.4995834721974233
 1e-04     0.4999999969612645     0.4999999995833334
 1e-06     0.5000444502911705     0.4999999999999583
 1e-08     0.0000000000000000     0.5000000000000000
```

The true value is 1/2 − x²/24 + ..., so the stable column is right to the last digit shown. The naive column loses about two digits at x = 0.1, half its digits at 10⁻⁴, and all of them at 10⁻⁸. Each step down in x makes 1 − cos x smaller relative to the rounding error in cos x.

The same failure in a variance, with data whose mean is large compared with its spread:

```python
import numpy as np

rng = np.random.default_rng(0)
x = (1e8 + rng.normal(0, 1, 100_000)).astype(np.float64)     # true variance about 1
one_pass = np.mean(x**2) - np.mean(x) ** 2
two_pass = np.mean((x - np.mean(x)) ** 2)
print(f"mean(x^2) - mean(x)^2 = {one_pass:.4f}    mean((x - mean)^2) = {two_pass:.4f}    np.var = {np.var(x):.4f}")
```

Expected output:

```text
mean(x^2) - mean(x)^2 = 2.0000    mean((x - mean)^2) = 1.0003    np.var = 1.0003
```

x² is about 10¹⁶, where neighbouring float64 values are 2 apart, so the one-pass formula can only produce multiples of a couple of units; the answer is garbage. NumPy uses the two-pass formula.

### Step 5: summation error

```python
import math
from fp_bits import kahan_sum

tenths = [0.1] * 10
loop = 0.0
for v in tenths:
    loop += v
print("loop:", loop, "  kahan:", kahan_sum(tenths), "  sum():", sum(tenths), "  fsum:", math.fsum(tenths))

n = 10_000_000
ones = np.full(n, 0.1, dtype=np.float32)
sequential = np.cumsum(ones)[-1]          # cumsum adds left to right: the naive running total
pairwise = ones.sum()                     # np.sum adds pairwise
print(f"float32, 10^7 x 0.1: sequential {sequential:.1f}   pairwise {pairwise:.1f}   exact {n * 0.1:.1f}")
```

Expected output:

```text
loop: 0.9999999999999999   kahan: 1.0   sum(): 1.0   fsum: 1.0
float32, 10^7 x 0.1: sequential 1087937.0   pairwise 1000000.1   exact 1000000.0
```

The running float32 total is off by almost 9%. Once the total is large, each added 0.1 is rounded to a multiple of the total's own spacing: 0.09375 (3 × 2⁻⁵) between 2¹⁸ and 2¹⁹, and 0.125 above 2¹⁹. From 2¹⁹ on, every addition adds 0.125 instead of 0.1, which outweighs the earlier undercount. Pairwise summation keeps partial sums of similar size and stays accurate to float32's 7 digits. (The float32 value of 0.1 is 0.10000000149..., so the exact sum of 10⁷ copies is about 1,000,000.15.)

### Step 6: log-sum-exp and softmax

```python
from fp_bits import logsumexp, logsumexp_naive, softmax

logits = [1000.0, 999.0, 998.0]
try:
    logsumexp_naive(logits)
except OverflowError as err:
    print("naive:", err)
print("stable log-sum-exp:", logsumexp(logits))
print("softmax:", [round(p, 6) for p in softmax(logits)])
print("same as softmax of [2, 1, 0]:", [round(p, 6) for p in softmax([2.0, 1.0, 0.0])])
```

Expected output:

```text
naive: math range error
stable log-sum-exp: 1000.4076059644444
softmax: [0.665241, 0.244728, 0.090031]
same as softmax of [2, 1, 0]: [0.665241, 0.244728, 0.090031]
```

Softmax only depends on differences between logits, so shifting by the maximum changes nothing mathematically and everything numerically. In NumPy the naive version does not raise: `np.exp(1000.0)` returns `inf` with a warning, and inf / inf gives `nan`, which then spreads silently through a training run.

## Use it

Check our decoder against NumPy and PyTorch, which implement these formats natively:

```python
import torch

rng = np.random.default_rng(1)
values = np.concatenate([rng.normal(0, 1, 500), rng.normal(0, 1e4, 500), [0.0, -0.0, 1e-7, 65504.0]])
for v in values:
    assert round_to(v, FLOAT32) == float(np.float32(v))
    assert round_to(v, FLOAT16) == float(np.float16(v))
    assert round_to(v, BFLOAT16) == float(torch.tensor(v, dtype=torch.float32).to(torch.bfloat16))
for name, dt in [("float64", np.float64), ("float32", np.float32), ("float16", np.float16)]:
    info = np.finfo(dt)
    f = FORMATS[name]
    assert (info.eps, info.max, info.smallest_normal) == (f.epsilon, f.max_value, f.min_normal)
bf = torch.finfo(torch.bfloat16)
assert (bf.eps, bf.max, bf.tiny) == (BFLOAT16.epsilon, BFLOAT16.max_value, BFLOAT16.min_normal)
print("decoder agrees with NumPy and PyTorch on", len(values), "values; np.finfo and torch.finfo agree")
```

Expected output:

```text
decoder agrees with NumPy and PyTorch on 1004 values; np.finfo and torch.finfo agree
```

The library tools you will use:

| Task | Use |
| --- | --- |
| compare floats | `math.isclose(a, b, rel_tol=1e-9)`, `np.isclose`, `np.allclose`, `np.testing.assert_allclose`, `pytest.approx`, never `==` on computed results |
| format limits | `np.finfo(np.float32)`, `torch.finfo(torch.bfloat16)`, `np.iinfo` for integers |
| accurate sums | `math.fsum`; `np.sum` (pairwise) rather than a running total |
| log-sum-exp, softmax | `scipy.special.logsumexp`, `scipy.special.softmax`, `torch.logsumexp`, `torch.softmax` |
| log(1 + x), exp(x) − 1 for small x | `np.log1p`, `np.expm1` (both avoid cancellation) |
| cross-entropy from logits | `torch.nn.functional.cross_entropy(logits, target)`: never take `log(softmax(...))` yourself |
| catch nan/inf early | `np.isfinite(x).all()`, `torch.isfinite`, `np.seterr(all="raise")` while debugging |

```python
from scipy.special import logsumexp as sp_logsumexp

z = rng.normal(0, 50, 1_000)
assert math.isclose(logsumexp(z.tolist()), sp_logsumexp(z), rel_tol=1e-12)
assert math.isclose(float(torch.logsumexp(torch.tensor(z), dim=0)), sp_logsumexp(z), rel_tol=1e-12)
print("log1p(1e-10):", np.log1p(1e-10), "  log(1 + 1e-10):", np.log(1 + 1e-10))
```

Expected output:

```text
log1p(1e-10): 9.999999999500001e-11   log(1 + 1e-10): 1.000000082690371e-10
```

`1 + 1e-10` is rounded before the log sees it, which leaves only about 7 of the 16 digits correct (relative error 8 × 10⁻⁸); `log1p` never forms the sum.

## Common mistakes

- **Testing computed floats with `==`.** `0.1 + 0.2 == 0.3` is False. Compare with a tolerance, relative for large values and absolute near zero.
- **Naive softmax or log of softmax.** Overflow gives inf and then nan; `log(softmax(z))` underflows to log(0) = −inf for very negative logits. Use log-sum-exp, `log_softmax`, or the library's cross-entropy on raw logits.
- **Accumulating in low precision.** Summing many float16 or float32 values into a running total of the same type loses digits or stalls. Accumulate in float32 or float64; frameworks do this inside matmuls.
- **Mean-of-squares variance.** E[x²] − E[x]² cancels catastrophically when the mean is large compared with the spread. Use the two-pass formula, Welford's algorithm, or `np.var`.
- **float16 overflow and underflow.** Anything above 65,504 becomes inf, and gradients below about 6 × 10⁻⁸ (the smallest subnormal) become 0. Use bfloat16, or loss scaling with float16.

## Summary

- A float is (−1)^s × 1.f × 2^(e − bias): a sign, an exponent with bias 2^(E−1) − 1, and a fraction with a hidden leading 1. float64 = 1/11/52, float32 = 1/8/23, float16 = 1/5/10, bfloat16 = 1/8/7.
- Machine epsilon 2^−F is the gap after 1.0: about 2.2 × 10⁻¹⁶, 1.2 × 10⁻⁷, 9.8 × 10⁻⁴ and 7.8 × 10⁻³ for the four formats; each operation is correctly rounded, with relative error at most ε/2.
- Range comes from the exponent bits (bfloat16 has float32's range), precision from the fraction bits (float16 is more precise than bfloat16 but overflows at 65,504).
- Catastrophic cancellation: subtracting nearly equal numbers exposes earlier rounding errors. Fix it with algebra (2 sin²(x/2), two-pass variance, `log1p`).
- Sum with pairwise or compensated methods; compute log Σ exp(z) as m + log Σ exp(z − m) with m = max z.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- IEEE (2019). *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019. https://doi.org/10.1109/IEEESTD.2019.8766229
- Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*, 23(1), 5–48. https://doi.org/10.1145/103162.103163
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM. Chapters 2 (floating point) and 4 (summation). https://doi.org/10.1137/1.9780898718027
- Kahan, W. (1965). Further remarks on reducing truncation errors. *Communications of the ACM*, 8(1), 40. https://doi.org/10.1145/363707.363723
- Kalamkar, D. et al. (2019). A study of BFLOAT16 for deep learning training. arXiv:1905.12322. https://arxiv.org/abs/1905.12322
- Micikevicius, P. et al. (2018). Mixed precision training. *ICLR 2018*. arXiv:1710.03740. https://arxiv.org/abs/1710.03740
- Python Software Foundation. Floating-point arithmetic: issues and limitations. https://docs.python.org/3/tutorial/floatingpoint.html
