# 8.8 Optimizers: SGD, momentum, Adam

> Track: **Core** · Time: ~80 min · Prerequisites: [2.15 Optimization and gradient descent](../../02-math-foundations/15-gradient-descent/README.md), [8.5 PyTorch essentials](../05-pytorch-essentials/README.md), [8.7 Activations and initialization](../07-activations-and-initialization/README.md)
>
> You will be able to: write SGD with momentum and Nesterov momentum, AdaGrad, RMSprop, Adam and AdamW from their update rules, derive Adam's bias correction, explain when per-coordinate step sizes help and when they do not, tell L2 regularization from decoupled weight decay, and reproduce `torch.optim` to the last bit.

**Origin.** Stochastic gradient descent goes back to Robbins and Monro's stochastic approximation ([Robbins and Monro 1951](#references)) and momentum to Polyak's heavy-ball method ([Polyak 1964](#references)); [Sutskever et al. (2013)](#references) showed that Nesterov's accelerated gradient ([Nesterov 1983](#references)) works as a momentum method for deep networks. Per-coordinate step sizes came with AdaGrad ([Duchi, Hazan and Singer 2011](#references)) and RMSprop, which Tieleman and Hinton presented in a 2012 Coursera lecture and never published as a paper. Adam ([Kingma and Ba 2015](#references)) combined momentum with RMSprop's scaling, and AdamW ([Loshchilov and Hutter 2019](#references)) fixed how it handles weight decay.

## Why this matters

You train a network with `torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-2)` and believe you have AdamW with decay 0.01. You do not: in PyTorch's `Adam`, `weight_decay` is an L2 penalty added to the gradient, and Adam then divides it by the gradient's running scale. Weights that receive large gradients are barely decayed and weights that receive none are pulled to zero at full speed. Or you switch from Adam to SGD with momentum, keep lr = 1e-3 and conclude that SGD "does not work": its useful learning rates are 10 to 1,000 times larger. Both mistakes come from not knowing what the update rule does. This chapter writes each rule in a few lines of NumPy, checks it against `torch.optim` step for step, and measures what each one buys.

## Intuition

[2.15](../../02-math-foundations/15-gradient-descent/README.md) showed the basic problem: on a long, narrow valley (condition number κ = largest curvature / smallest curvature), gradient descent must use a step small enough for the steep walls, and then crawls along the flat floor. There are two families of fixes.

**Momentum** keeps a running sum of past gradients. Along the floor the gradients agree, so the sum grows and the steps lengthen. Across the valley they alternate in sign and cancel. Momentum does not care which way the valley points.

**Adaptive methods** (AdaGrad, RMSprop, Adam) give every coordinate its own step size: they divide each coordinate of the gradient by a running estimate of that coordinate's typical size. A parameter whose gradients are always large takes the same size of step as one whose gradients are always tiny. That cures a valley whose walls are aligned with the coordinate axes (a badly scaled feature, a rarely active embedding row), but not one that runs diagonally, because then every coordinate sees a mix of steep and flat directions.

Adam is both at once: momentum on the gradient, divided by a running root-mean-square of the gradient.

## The idea, precisely

Notation: θ is the parameter vector, g_t the mini-batch gradient at step t (t = 1, 2, ...), η the learning rate. All operations on vectors are elementwise; squares, square roots and divisions apply coordinate by coordinate.

### SGD, momentum and Nesterov

Plain SGD is θ ← θ − η g_t. The mini-batch gradient is an unbiased estimate of the full gradient whose variance falls like 1/B for batch size B (derived below and checked in Step 7); the noise is why a fixed η never settles exactly at a minimum and why schedules that decay η help ([8.11](../11-training-recipes-and-debugging/README.md)).

**Why 1/B.** Let gᵢ be the gradient of example i's loss, ḡ = (1/n) Σ gᵢ the full gradient and σ² = (1/n) Σ ‖gᵢ − ḡ‖² the per-example variance (total over coordinates). A mini-batch draws B indices i₁, ..., i_B independently and uniformly (sampling with replacement) and averages: ĝ = (1/B) Σₖ g_{iₖ}. Each term has mean ḡ, so E[ĝ] = ḡ (unbiased). The terms are independent, so their variances add, and the 1/B in front of the sum squares to 1/B²: E‖ĝ − ḡ‖² = B σ² / B² = σ²/B. The noise standard deviation therefore falls like 1/√B: halving it takes four times the batch. Real data loaders sample *without* replacement (one epoch is a shuffled pass); the draws are then slightly negatively correlated and the variance becomes (σ²/B) · (n − B)/(n − 1), which is below σ²/B and reaches 0 when B = n (the batch is the whole dataset). For B much smaller than n the factor is close to 1, so σ²/B is the right rule of thumb.

PyTorch writes momentum with a buffer b and coefficient β (default `dampening` 0):

```text
b_t = β b_(t−1) + g_t          (b_1 = g_1)
θ_t = θ_(t−1) − η b_t
```

This is Polyak's heavy ball with velocity v = −η b. If the gradient were a constant g, b_t would approach g/(1 − β): with β = 0.9 the step is 10 times larger than plain SGD's. So **momentum multiplies the effective learning rate by 1/(1 − β)**, and when you add momentum 0.9 you usually divide η by about 10.

**Nesterov momentum** evaluates the gradient at the point the momentum is about to carry you to. [Sutskever et al. (2013)](#references) write it as v_t = β v_(t−1) − η ∇f(θ_(t−1) + β v_(t−1)), θ_t = θ_(t−1) + v_t. Computing a gradient at a shifted point is awkward in a framework, so PyTorch stores the shifted point itself, φ = θ + β v, as the parameter. Substituting (three lines of algebra, exercise 3) gives

```text
b_t = β b_(t−1) + g_t
φ_t = φ_(t−1) − η (g_t + β b_t)
```

with g_t the gradient at the stored parameter φ_(t−1). The only change from heavy ball is that the step uses g_t + β b_t instead of b_t: the current gradient gets an extra look-ahead weight.

### AdaGrad and RMSprop

AdaGrad divides by the root of the *sum* of all past squared gradients:

```text
s_t = s_(t−1) + g_t²
θ_t = θ_(t−1) − η g_t / (√s_t + ε)
```

A coordinate with large past gradients gets small steps; a rarely active one keeps large steps, which is why AdaGrad suits sparse features. Because s_t only grows, the effective step shrinks like 1/√t and can stall a long training run.

RMSprop replaces the sum by an exponential moving average (EMA), so old gradients are forgotten:

```text
s_t = α s_(t−1) + (1 − α) g_t²          (PyTorch default α = 0.99)
θ_t = θ_(t−1) − η g_t / (√s_t + ε)
```

An EMA with coefficient β averages over roughly the last 1/(1 − β) steps: 100 steps for α = 0.99.

### Adam and its bias correction

Adam keeps an EMA of the gradient (the first moment, momentum) and an EMA of its square (the second moment, RMSprop's scale):

```text
m_t = β₁ m_(t−1) + (1 − β₁) g_t           m_0 = 0
v_t = β₂ v_(t−1) + (1 − β₂) g_t²          v_0 = 0
m̂_t = m_t / (1 − β₁ᵗ)
v̂_t = v_t / (1 − β₂ᵗ)
θ_t = θ_(t−1) − η m̂_t / (√v̂_t + ε)
```

The defaults from the paper, also PyTorch's, are η = 10⁻³, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸.

**Why the hats.** Unroll the recursion: m_t = (1 − β₁) Σᵢ₌₁ᵗ β₁^(t−i) gᵢ. If every gᵢ has the same expectation E[g], then

```text
E[m_t] = (1 − β₁) E[g] (1 + β₁ + ... + β₁^(t−1)) = (1 − β₁ᵗ) E[g],
```

using the geometric sum. Starting the average at zero biases it towards zero by exactly the factor 1 − β₁ᵗ, and dividing by that factor removes the bias. The same argument applies to v_t with β₂. The correction matters most for v: with β₂ = 0.999, 1 − β₂ᵗ is still only 0.095 after 100 steps.

**How big is a step.** At t = 1, m̂₁ = g₁ and v̂₁ = g₁², so the first step is η g₁/(|g₁| + ε): exactly η in every coordinate whose gradient is much larger than ε, whatever the gradient's scale. Later, when gradients are consistent, m̂/√v̂ stays close to ±1 and the step stays about η; when they are noisy, m̂ averages towards 0 while √v̂ does not, and the step shrinks. So η in Adam is close to "how far each parameter may move per step", a unit SGD's η does not have. Without the correction the first step would be η (1 − β₁)/√(1 − β₂) ≈ 3.2 η, too large exactly when the estimates are least reliable.

Multiplying the loss by a constant c > 0 multiplies m̂ by c and √v̂ by c, so Adam's path does not change (as long as gradients stay well above ε). SGD's would: its step scales with c.

### Two variants: AdaMax and NAdam

**AdaMax** replaces Adam's second moment by a different norm of the gradient history. Adam's v_t is an exponentially weighted average of g², so √v_t is a weighted ℓ² norm of the past gradients, scaled. Generalize to the ℓᵖ norm, u_t = (β₂ᵖ u_(t−1)ᵖ + (1 − β₂ᵖ)|g_t|ᵖ)^(1/p). As p → ∞ the sum is dominated by its largest term and the limit is a maximum:

```text
u_t = max(β₂ u_(t−1), |g_t|)             u_0 = 0
θ_t = θ_(t−1) − η m̂_t / u_t
```

([Kingma and Ba 2015](#references), section 7.1.) Unlike v_t, u_t needs no bias correction: a maximum started at 0 is already at the scale of the largest recent gradient after one step, so it is not biased towards zero the way an average is. Only m_t is corrected. PyTorch writes the maximum as max(β₂ u, |g| + ε), which also keeps the division finite. A single huge gradient keeps u large for a long time (it decays by β₂ each step), so AdaMax's steps shrink more reliably than Adam's after a spike.

**NAdam** ([Dozat 2016](#references)) applies Nesterov's idea to Adam's first moment: use the momentum a step ahead. Write the Adam update as θ ← θ − η [(β₁ m_(t−1) + (1 − β₁) g_t)/(1 − β₁ᵗ)] / (√v̂ + ε), where the bracket is a blend of the old momentum and the new gradient. Nesterov's trick is to take the momentum of the *next* step, so NAdam's blend uses β₁ m_t, which already contains g_t, in place of β₁ m_(t−1). PyTorch's version also lets the momentum coefficient grow with a schedule, μ_t = β₁ (1 − ½ · 0.96^(t ψ)) with ψ = 0.004, and keeps the running product of the μ's, Π_t = μ₁ μ₂ ⋯ μ_t:

```text
θ_t = θ_(t−1) − η (1 − μ_t)/(1 − Π_t) · g_t/(√v̂_t + ε) − η μ_(t+1)/(1 − Π_t μ_(t+1)) · m_t/(√v̂_t + ε)
```

The first term is the current gradient and the second is the look-ahead momentum.

### L2 regularization is not weight decay, except for SGD

Weight decay shrinks every weight by a constant factor each step: θ ← (1 − ηλ) θ − η g. An L2 penalty adds (λ/2)‖θ‖² to the loss, so its gradient λθ is added to g. For SGD the two are identical:

```text
θ − η (g + λθ) = (1 − ηλ) θ − η g.
```

For Adam they are not. With L2, the term λθ enters m and v and is divided by √v̂ like the rest of the gradient. A weight whose data gradient is large has a large √v̂, so its decay is divided by a large number; a weight with no data gradient has v̂ made of (λθ)² alone, so m̂/√v̂ ≈ 1 and it moves by about η per step towards zero, regardless of λ. [Loshchilov and Hutter (2019)](#references) proposed **decoupled** weight decay, AdamW, which applies the shrink directly:

```text
θ_t = (1 − ηλ) θ_(t−1) − η m̂_t / (√v̂_t + ε)        (m̂, v̂ computed from the data gradient only)
```

PyTorch's `AdamW` multiplies λ by the learning rate as written here (default λ = 0.01); the paper multiplies it by the schedule multiplier only. In PyTorch's `Adam`, `SGD`, `RMSprop` and `Adagrad`, `weight_decay` is the L2 version (unless you pass `decoupled_weight_decay=True` to `Adam`, which makes it AdamW).

### Which one to use

There is no universal winner, and benchmarks that compare optimizers at a single learning rate mostly measure the learning rate. Common practice (as of 2026): AdamW for Transformers and most new architectures; SGD with momentum 0.9 (often Nesterov) for convolutional networks on images, where it often generalizes as well or better ([Wilson et al. 2017](#references)). All of them need a tuned learning rate and usually a schedule ([8.11](../11-training-recipes-and-debugging/README.md)). The memory cost differs: SGD with momentum stores one extra number per parameter, Adam two, which matters when the model has billions of parameters and the optimizer state is a large part of the training memory ([12.13 LoRA and PEFT](../../12-llms/13-lora-and-peft/README.md)).

## Build it

The code is in [`src/optimizers_scratch.py`](src/optimizers_scratch.py). Each optimizer keeps NumPy arrays of parameters and updates them in place in `step(grads)`; the `_update` methods are the formulas above, line for line.

### Step 1: what the EMA and the bias correction do

Feed a constant gradient g = 1 to the two EMAs of Adam and watch the raw and corrected values:

```python
import numpy as np
from optimizers_scratch import (SGD, Adagrad, RMSprop, Adam, AdamW, Adamax, NAdam, quadratic, rotated_quadratic,
                                steps_to_tolerance, compare_with_torch, weight_decay_demo,
                                digits_data, train_mlp, mlp_accuracy)

b1, b2 = 0.9, 0.999
m = v = 0.0
print("   t   m_t     m_hat   v_t     v_hat")
for t in range(1, 1001):
    m = b1 * m + (1 - b1) * 1.0
    v = b2 * v + (1 - b2) * 1.0
    if t in (1, 2, 10, 100, 1000):
        print(f"{t:4d}  {m:.4f}  {m / (1 - b1 ** t):.4f}  {v:.4f}  {v / (1 - b2 ** t):.4f}")
```

Expected output:

```text
   t   m_t     m_hat   v_t     v_hat
   1  0.1000  1.0000  0.0010  1.0000
   2  0.1900  1.0000  0.0020  1.0000
  10  0.6513  1.0000  0.0100  1.0000
 100  1.0000  1.0000  0.0952  1.0000
1000  1.0000  1.0000  0.6323  1.0000
```

The raw m catches up within a few dozen steps; the raw v is still 37% short after 1,000 steps. The corrected values are exactly 1 from the first step, as the derivation promised.

### Step 2: step sizes that do not care about scale

Give SGD and Adam the same single gradient at three very different scales and look at the first step:

```python
for g in [1e-3, 1.0, 1e3]:
    p_sgd, p_adam, p_raw = np.zeros(1), np.zeros(1), np.zeros(1)
    SGD([p_sgd], lr=1e-3).step([np.array([g])])
    Adam([p_adam], lr=1e-3).step([np.array([g])])
    Adam([p_raw], lr=1e-3, bias_correction=False).step([np.array([g])])
    print(f"gradient {g:7.0e}: SGD step {-p_sgd[0]:.1e}   Adam step {-p_adam[0]:.6f}   "
          f"Adam without bias correction {-p_raw[0]:.6f}")
```

Expected output:

```text
gradient   1e-03: SGD step 1.0e-06   Adam step 0.001000   Adam without bias correction 0.003161
gradient   1e+00: SGD step 1.0e-03   Adam step 0.001000   Adam without bias correction 0.003162
gradient   1e+03: SGD step 1.0e+00   Adam step 0.001000   Adam without bias correction 0.003162
```

SGD's step spans six orders of magnitude; Adam's is η every time (the 10⁻³ gradient is still far above ε = 10⁻⁸). Without the correction the first step is (1 − β₁)/√(1 − β₂) = 0.1/0.0316 ≈ 3.16 times η (3.161 for the smallest gradient, where the uncorrected √v ≈ 3 × 10⁻⁵ is no longer huge compared with ε).

### Step 3: narrow valleys, aligned and rotated

On the quadratic f(x) = ½ xᵀ A x with eigenvalues κ and 1, count the steps until f < 10⁻⁸ from x₀ = (1, −0.5). Gradient descent uses its best fixed rate 2/(κ + 1) from 2.15, Nesterov momentum 0.9 with η = 1/κ, and AdaGrad and Adam a fixed η that is *not* retuned for κ. Then rotate the valley by 30°:

```python
print(f"{'':9} {'kappa':>6} {'GD best':>8} {'Nesterov':>9} {'AdaGrad':>8} {'Adam':>6}")
for label, angle in [("aligned", 0.0), ("rotated", np.pi / 6)]:
    for kappa in [10, 100, 1000]:
        f, grad = rotated_quadratic([kappa, 1.0], angle)
        makers = [lambda p: SGD(p, lr=2 / (kappa + 1)),
                  lambda p: SGD(p, lr=1 / kappa, momentum=0.9, nesterov=True),
                  lambda p: Adagrad(p, lr=0.5),
                  lambda p: Adam(p, lr=0.1)]
        counts = [steps_to_tolerance(mk, f, grad, [1.0, -0.5], tol=1e-8, max_steps=20_000) for mk in makers]
        print(f"{label:9} {kappa:6d} " + " ".join(f"{c:8d}" for c in counts))
```

Expected output:

```text
           kappa  GD best  Nesterov  AdaGrad   Adam
aligned       10       50       44       18      164
aligned      100      559       97       20      177
aligned     1000     6159      749       22      189
rotated       10       49       44       63      170
rotated      100      535       98      652      339
rotated     1000     5918      805     6562     1636
```

Read the columns:

- **Gradient descent** needs a number of steps proportional to κ (about 6κ here, for a 10⁻⁸ tolerance; the rate is (κ − 1)/(κ + 1) from 2.15), aligned or not.
- **Nesterov momentum** needs about 5 to 8 times fewer steps at κ ≥ 100, even with β = 0.9 not tuned for κ, and rotation does not matter: momentum treats every direction alike.
- **AdaGrad and Adam** are almost unaffected by κ when the valley is aligned with the axes: dividing each coordinate by its own gradient size undoes the bad scaling. Rotated by 30°, each coordinate mixes the steep and the flat direction, and AdaGrad falls back to gradient-descent speed. Adam slows down too, and at large κ keeps some advantage from its momentum.

Real loss surfaces are neither perfectly aligned nor fully rotated. Per-parameter scaling helps most where whole groups of parameters have systematically different gradient sizes: different layers, embeddings of rare and common tokens, biases versus weights.

### Step 4: matching torch.optim step for step

`compare_with_torch` trains the same 64 → 32 → 10 ReLU network twice from the same float64 start for 100 mini-batch steps on the digits data: once with our optimizer, once with its `torch.optim` counterpart. It returns the largest difference between the two final sets of parameters.

```python
import torch

cases = {
    "SGD":                (lambda p: SGD(p, lr=0.1), lambda p: torch.optim.SGD(p, lr=0.1)),
    "SGD momentum":       (lambda p: SGD(p, lr=0.05, momentum=0.9),
                           lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9)),
    "SGD Nesterov + L2":  (lambda p: SGD(p, lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-3),
                           lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-3)),
    "Adagrad":            (lambda p: Adagrad(p, lr=0.05), lambda p: torch.optim.Adagrad(p, lr=0.05)),
    "RMSprop momentum":   (lambda p: RMSprop(p, lr=1e-3, momentum=0.9),
                           lambda p: torch.optim.RMSprop(p, lr=1e-3, momentum=0.9)),
    "Adam + L2":          (lambda p: Adam(p, lr=1e-3, weight_decay=1e-2),
                           lambda p: torch.optim.Adam(p, lr=1e-3, weight_decay=1e-2)),
    "AdamW":              (lambda p: AdamW(p, lr=1e-3, weight_decay=1e-2),
                           lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=1e-2)),
    "Adamax":             (lambda p: Adamax(p), lambda p: torch.optim.Adamax(p)),
}
for name, (ours, theirs) in cases.items():
    diff = compare_with_torch(ours, theirs, steps=100)
    print(f"{name:>18}: max |ours - torch| after 100 steps = {diff:.1e}")
```

Expected output:

```text
               SGD: max |ours - torch| after 100 steps = 2.2e-16
      SGD momentum: max |ours - torch| after 100 steps = 3.3e-16
 SGD Nesterov + L2: max |ours - torch| after 100 steps = 3.3e-16
           Adagrad: max |ours - torch| after 100 steps = 5.6e-16
  RMSprop momentum: max |ours - torch| after 100 steps = 3.3e-16
         Adam + L2: max |ours - torch| after 100 steps = 1.1e-16
             AdamW: max |ours - torch| after 100 steps = 1.1e-16
            Adamax: max |ours - torch| after 100 steps = 1.7e-16
```

Differences of one or two units in the last place of a float64 after 100 steps: the formulas are the same, including where ε goes (outside the square root, after the bias correction) and that the momentum buffer starts at the first gradient rather than at zero.

NAdam has one more detail that matters for the check. PyTorch stores the running product Π_t as a tensor in the *default dtype* (float32), so even with float64 parameters its update differs from an exact float64 computation by about 10⁻¹⁰. Setting the default dtype to float64 first makes the two agree:

```python
for dtype in (torch.float32, torch.float64):
    torch.set_default_dtype(dtype)
    diff = compare_with_torch(lambda p: NAdam(p), lambda p: torch.optim.NAdam(p), steps=100)
    print(f"NAdam, torch default dtype {str(dtype):>13}: max |ours - torch| after 100 steps = {diff:.1e}")
torch.set_default_dtype(torch.float32)
```

Expected output:

```text
NAdam, torch default dtype torch.float32: max |ours - torch| after 100 steps = 1.2e-10
NAdam, torch default dtype torch.float64: max |ours - torch| after 100 steps = 2.2e-16
```

Adamax, whose state is all float64 here, matches at the 10⁻¹⁶ level like the others.


### Step 5: L2 inside Adam versus AdamW

Two weights start at 1. The data loss gives weight 0 a large gradient that alternates +10, −10 (zero on average, like noise) and gives weight 1 no gradient at all. Decay strength λ = 0.1 and η = 0.01, for 1,000 steps:

```python
print("Adam + L2 :", np.round(weight_decay_demo(decoupled=False), 4))
print("AdamW     :", np.round(weight_decay_demo(decoupled=True), 4))
print("(1 - lr * wd)^1000 =", round((1 - 0.01 * 0.1) ** 1000, 4))
```

Expected output:

```text
Adam + L2 : [ 0.889 -0.   ]
AdamW     : [0.3614 0.3677]
(1 - lr * wd)^1000 = 0.3677
```

With L2, the busy weight's decay term is divided by √v̂ ≈ 10 and it keeps 89% of its value, while the idle weight is driven to zero (in about 100 steps of size η). AdamW shrinks both by the same factor (1 − ηλ) per step, which is what "weight decay 0.1" is supposed to mean; the busy weight differs slightly because its alternating data steps do not cancel exactly.

### Step 6: each optimizer has its own learning-rate range

Train a 64 → 64 → 10 network on 1,347 digits for three epochs with three optimizers over five learning rates, and report the mean training loss over the last epoch:

```python
X, y = digits_data(n=1797)
X_tr, y_tr = X[:1347], y[:1347]
lrs = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
makers = {"SGD": lambda lr: (lambda p: SGD(p, lr=lr)),
          "SGD momentum": lambda lr: (lambda p: SGD(p, lr=lr, momentum=0.9)),
          "Adam": lambda lr: (lambda p: Adam(p, lr=lr))}
print(f"{'lr':>13} " + " ".join(f"{lr:>8.0e}" for lr in lrs))
for name, mk in makers.items():
    cells = []
    for lr in lrs:
        _, losses = train_mlp(mk(lr), X_tr, y_tr, sizes=(64, 64, 10), epochs=3)
        last = np.mean(losses[-21:])                       # 21 mini-batches per epoch
        cells.append(f"{last:8.3f}" if last < 100 else f"{last:8.1e}")
    print(f"{name:>13} " + " ".join(cells))
```

Expected output:

```text
           lr    1e-04    1e-03    1e-02    1e-01    1e+00
          SGD    2.728    2.588    1.635    0.340    0.078
 SGD momentum    2.612    1.737    0.339    0.053  1.3e+05
         Adam    2.448    0.904    0.075    0.742   81.280
```

Each optimizer has a good region, and they sit in different places. SGD with momentum 0.9 behaves like plain SGD with a learning rate ten times larger (compare its row with SGD's row shifted one column right), the 1/(1 − β) factor from the theory, and diverges at η = 1. Adam's best region is around 10⁻³ to 10⁻², where its step of "about η per parameter per step" is sensible for weights of size 0.1 to 1. Any comparison of optimizers that does not tune η for each is a comparison of learning rates.

### Step 7: the 1/B law for mini-batch noise

Check the derivation on a tiny problem: 100 per-example gradients of a one-parameter least-squares loss, and the variance of the mini-batch average over 20,000 random batches, with and without replacement:

```python
import numpy as np

rng = np.random.default_rng(0)
n = 100
x = rng.normal(size=n)
y = 2 * x + rng.normal(size=n)
g = (0 - y) * x                      # per-example gradient of (w x - y)^2 / 2 at w = 0
sigma2 = g.var()                     # population variance (divide by n)
trials = 20000
print(f"full gradient {g.mean():.4f}, per-example variance {sigma2:.3f}")
print("   B   with repl.   sigma2/B   without repl.   sigma2/B * (n-B)/(n-1)")
for B in (1, 4, 16, 64, 100):
    with_r = g[rng.integers(0, n, size=(trials, B))].mean(axis=1)
    without = g[np.argsort(rng.random((trials, n)), axis=1)[:, :B]].mean(axis=1)
    fpc = (n - B) / (n - 1)
    print(f"{B:4d}   {with_r.var():9.4f}  {sigma2 / B:9.4f}   {without.var():12.4f}   {sigma2 / B * fpc:12.4f}")
```

Expected output:

```text
full gradient -1.9114, per-example variance 5.037
   B   with repl.   sigma2/B   without repl.   sigma2/B * (n-B)/(n-1)
   1      4.9349     5.0366         4.9580         5.0366
   4      1.2453     1.2591         1.2368         1.2210
  16      0.3140     0.3148         0.2687         0.2671
  64      0.0785     0.0787         0.0284         0.0286
 100      0.0507     0.0504         0.0000         0.0000
```

With replacement the measured variance matches σ²/B to within the sampling error of 20,000 trials (about 1%). Without replacement it matches σ²/B · (n − B)/(n − 1): at B = 64 of 100 the variance is already 3 times smaller than σ²/B, and at B = n it is exactly 0, because every batch is the whole dataset. A batch 16 times larger cuts the noise standard deviation by 4 (compare B = 4 and B = 64 with replacement: 1.2453 to 0.0785).

## Use it

In PyTorch you pass parameters to the optimizer and call `step()` after `backward()` ([8.5](../05-pytorch-essentials/README.md)). Two features matter in practice. **Parameter groups** give different settings to different parameters; the standard use is to exempt biases and normalization parameters from weight decay. And the optimizer's **state** holds the buffers you have just implemented, which is why checkpoints must save `optimizer.state_dict()` together with the model.

```python
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
decay = [p for n, p in net.named_parameters() if n.endswith("weight")]
no_decay = [p for n, p in net.named_parameters() if n.endswith("bias")]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                         {"params": no_decay, "weight_decay": 0.0}], lr=1e-3)

Xt = torch.tensor(X_tr[:64], dtype=torch.float32)
yt = torch.tensor(y_tr[:64])
w0 = net[0].weight.detach().numpy().copy()
loss = nn.functional.cross_entropy(net(Xt), yt)
loss.backward()
g = net[0].weight.grad.numpy().copy()
opt.step()

ours = AdamW([w0], lr=1e-3, weight_decay=0.01)             # the same step by hand, in float32
ours.step([g])
state = opt.state[net[0].weight]
print("state keys:", sorted(state))
print("exp_avg == our m:", np.allclose(state["exp_avg"].numpy(), ours.m[0]),
      "  exp_avg_sq == our v:", np.allclose(state["exp_avg_sq"].numpy(), ours.v[0]))
print("max |torch weight - ours|:", f"{np.abs(net[0].weight.detach().numpy() - w0).max():.1e}")
```

Expected output:

```text
state keys: ['exp_avg', 'exp_avg_sq', 'step']
exp_avg == our m: True   exp_avg_sq == our v: True
max |torch weight - ours|: 7.5e-09
```

The buffers are the same; the weights agree to float32 rounding (NumPy and PyTorch order a few float32 operations differently).

`torch.optim` also offers `NAdam` and `Adamax` (both implemented above), `RAdam` and `LBFGS`; their documentation pages print each update rule as pseudocode, which you can now read line by line. For large models, PyTorch's optimizers have `foreach` and `fused` implementations that apply the same arithmetic to many tensors at once; they change speed, not the update.

## Common mistakes

- **`Adam(weight_decay=...)` when you meant AdamW.** It is L2 through the adaptive scaling, which decays weights unevenly (Step 5). Use `torch.optim.AdamW`, and exempt biases and norm parameters with parameter groups.
- **Reusing a learning rate across optimizers.** SGD's good η is often 10 to 1,000 times Adam's, and adding momentum β multiplies SGD's effective η by 1/(1 − β). Retune η whenever you change the optimizer or β.
- **Not saving the optimizer state.** Resuming from model weights alone restarts Adam's m and v at zero and its step counter at 1. Save and load `optimizer.state_dict()` too.
- **Treating ε as harmless.** ε = 10⁻⁸ is negligible next to gradients of normal size. When ε is comparable to √v̂ (very small gradients, or a large ε such as 1), the step becomes η m̂/ε for those coordinates: plain momentum SGD with learning rate η/ε, and Adam's scale invariance is gone.
- **Calling `optimizer.step()` before `loss.backward()`, or forgetting `zero_grad()`.** The first applies stale gradients; the second accumulates them, which for Adam silently changes both m and v ([8.11](../11-training-recipes-and-debugging/README.md) shows the symptoms).

## Summary

- SGD: θ ← θ − η g. Momentum (PyTorch form): b ← β b + g, θ ← θ − η b; it multiplies the effective step by 1/(1 − β). Nesterov uses g + β b in the step.
- Mini-batch gradient noise: variance σ²/B with replacement, times (n − B)/(n − 1) without; four times the batch halves the noise standard deviation.
- AdaGrad divides by √(Σ g²) (steps shrink forever); RMSprop by √(EMA of g²).
- Adam: EMAs m and v of g and g², bias-corrected by 1/(1 − βᵗ) because they start at 0; step η m̂/(√v̂ + ε), about η per coordinate and invariant to rescaling the loss. Defaults 10⁻³, 0.9, 0.999, 10⁻⁸.
- Per-coordinate scaling fixes axis-aligned ill-conditioning, not rotated; momentum helps both.
- For SGD, L2 and weight decay are the same; for Adam they are not. AdamW decays as θ ← (1 − ηλ) θ outside the adaptive step.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Robbins, H., Monro, S. (1951). A stochastic approximation method. *The Annals of Mathematical Statistics*, 22(3), 400–407. https://doi.org/10.1214/aoms/1177729586
- Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods. *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17. https://doi.org/10.1016/0041-5553(64)90137-5
- Nesterov, Y. (1983). A method for solving the convex programming problem with convergence rate O(1/k²). *Soviet Mathematics Doklady*, 27, 372–376.
- Sutskever, I., Martens, J., Dahl, G., Hinton, G. (2013). On the importance of initialization and momentum in deep learning. *ICML 2013*, PMLR 28(3), 1139–1147. https://proceedings.mlr.press/v28/sutskever13.html
- Duchi, J., Hazan, E., Singer, Y. (2011). Adaptive subgradient methods for online learning and stochastic optimization. *Journal of Machine Learning Research*, 12, 2121–2159. https://jmlr.org/papers/v12/duchi11a.html
- Tieleman, T., Hinton, G. (2012). Lecture 6.5, rmsprop: divide the gradient by a running average of its recent magnitude. *COURSERA: Neural Networks for Machine Learning*.
- Kingma, D. P., Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR 2015*. https://arxiv.org/abs/1412.6980
- Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*. https://arxiv.org/abs/1711.05101
- Wilson, A. C., Roelofs, R., Stern, M., Srebro, N., Recht, B. (2017). The marginal value of adaptive gradient methods in machine learning. *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1705.08292
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 11, "Training Deep Neural Networks" (section "Faster Optimizers").
- PyTorch documentation: `torch.optim` (each optimizer's page gives its update rule as pseudocode). https://pytorch.org/docs/stable/optim.html
- Dozat, T. (2016). Incorporating Nesterov momentum into Adam. *ICLR 2016 Workshop*.
