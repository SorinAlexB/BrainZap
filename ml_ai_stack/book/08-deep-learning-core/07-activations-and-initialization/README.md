# 8.7 Activations and initialization

> Track: **Core** · Time: ~75 min · Prerequisites: [8.3 Backpropagation by hand](../03-backpropagation-by-hand/README.md), [8.5 PyTorch essentials](../05-pytorch-essentials/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)
>
> You will be able to: list the common activation functions with their derivatives and failure modes, derive the LeCun, Glorot and He initialization variances from one line of variance algebra, predict how a signal grows or shrinks through a deep network, and match your initializers to `torch.nn.init`.

**Origin.** The rule "weight variance 1/fan-in" appears in LeCun, Bottou, Orr and Müller's *Efficient BackProp* ([LeCun et al. 1998](#references)). [Glorot and Bengio (2010)](#references) added the backward pass and proposed the compromise 2/(fan-in + fan-out); [He et al. (2015)](#references) derived 2/fan-in for ReLU networks. ReLU became the default hidden unit after [Nair and Hinton (2010)](#references) and [Glorot, Bordes and Bengio (2011)](#references); GELU ([Hendrycks and Gimpel 2016](#references)) and SiLU ([Elfwing et al. 2018](#references); [Ramachandran et al. 2017](#references), who call it Swish) are the usual choices in Transformers.

## Why this matters

Build a 10-layer ReLU network for the digits data, keep PyTorch's default `nn.Linear` initialization, and train it with a sensible optimiser: the loss sits at ln 10 = 2.303 for every epoch and the test accuracy is about 10%, which is chance. Nothing is wrong with the data, the loss or the optimiser. The signal shrinks by a constant factor at every layer, so by the output it is gone and so are the gradients. Change one line, the initializer, and the same network starts learning in the first epoch and reaches a training loss of 0.002 within 15 epochs. You will reproduce both runs in this chapter and derive the line that fixes it.

## Intuition

Think of a deep network as a chain of amplifiers. Each layer multiplies the typical size of its input by some factor g. After 50 layers the size has been multiplied by g⁵⁰:

| per-layer factor g | after 10 layers | after 50 layers |
| --- | --- | --- |
| 0.5 | 0.001 | 9 × 10⁻¹⁶ |
| 0.9 | 0.35 | 0.005 |
| 1.0 | 1 | 1 |
| 1.1 | 2.6 | 117 |
| 2.0 | 1,024 | 1.1 × 10¹⁵ |

Only g very close to 1 survives depth. The backward pass is another chain of amplifiers (the chain rule multiplies one Jacobian per layer, [8.3](../03-backpropagation-by-hand/README.md)), so gradients **vanish** or **explode** in the same way. The initial weights set g. Initialization schemes are recipes for choosing the weight scale so that g = 1 for the activation function you use.

The activation function enters through two numbers: how much of the input's size it keeps (ReLU zeroes half of a symmetric input) and how large its slope is on average (sigmoid's slope is at most 0.25, so a stack of sigmoids shrinks gradients even with good weights).

## The idea, precisely

### Activation functions

A hidden layer computes z = h W + b and passes φ(z) on, elementwise. The common choices:

| name | φ(z) | φ′(z) | range | notes |
| --- | --- | --- | --- | --- |
| sigmoid | σ(z) = 1/(1 + e⁻ᶻ) | σ(z)(1 − σ(z)) ≤ 1/4 | (0, 1) | saturates; outputs not centred at 0 |
| tanh | (eᶻ − e⁻ᶻ)/(eᶻ + e⁻ᶻ) = 2σ(2z) − 1 | 1 − tanh²(z) ≤ 1 | (−1, 1) | saturates; centred at 0 |
| ReLU | max(0, z) | 1 if z > 0, else 0 | [0, ∞) | cheap; no saturation for z > 0; units can die |
| leaky ReLU | z if z > 0, else a z | 1 or a | ℝ | a small slope (often 0.01) keeps a gradient for z < 0 |
| ELU | z if z > 0, else α(eᶻ − 1) | 1 or α eᶻ | (−α, ∞) | smooth negative part, mean closer to 0 |
| GELU | z Φ(z) | Φ(z) + z φ_N(z) | about [−0.17, ∞) | Φ and φ_N: standard normal CDF and density |
| SiLU (Swish) | z σ(z) | σ(z)(1 + z(1 − σ(z))) | about [−0.28, ∞) | smooth, non-monotonic near z ≈ −1.3 |
| SELU | λ z if z > 0, else λ α (eᶻ − 1), with λ ≈ 1.0507, α ≈ 1.6733 | λ or λ α eᶻ | (−λα, ∞) | scaled ELU; keeps mean 0 and variance 1 under the conditions below |
| PReLU | z if z > 0, else a z, with a learned | 1 or a | ℝ | leaky ReLU whose slope is a trained parameter, one per unit or one per layer |
| RReLU | z if z ≥ 0, else a z, with a ~ U(1/8, 1/3) in training and a = 11/48 at test time | 1 or a | ℝ | leaky ReLU with a random slope; the randomness acts as a regularizer |
| Mish | z tanh(softplus(z)) | tanh(softplus(z)) + z σ(z)(1 − tanh²(softplus(z))) | about [−0.31, ∞) | smooth and non-monotonic, close to SiLU in shape |

(ReLU has no derivative at exactly 0; every library uses 0 there. GELU's minimum is about −0.17 near z = −0.75; SiLU's is about −0.28 near z = −1.28.) The GELU derivative follows from the product rule and Φ′ = φ_N. Many codebases use the approximation GELU(z) ≈ ½ z (1 + tanh(√(2/π)(z + 0.044715 z³))) from the same paper, which is within about 5 × 10⁻⁴ of the exact value.

**SELU and self-normalization.** [Klambauer et al. (2017)](#references) chose λ and α so that, for pre-activations z ~ N(0, 1), the output has mean 0 and variance 1. That point is a stable fixed point of the map (mean, variance) → (mean, variance) that one layer applies: if the incoming activations are a little off, the next layer pulls them back. The guarantee holds only under four conditions: the inputs are standardized, the weights are LeCun normal (variance 1/n_in), the network is a plain stack of dense layers (no skip connections, no batch norm), and any dropout is *alpha dropout*, which sets dropped units to SELU's negative saturation value −λα and then applies an affine map that restores mean 0 and variance 1. Break one of these and the property is lost, which is why SELU is rare outside plain MLPs on tabular data.

PReLU turns the leaky slope into a parameter a. Since φ(z) = a z for z ≤ 0, the gradient of the loss with respect to a is the sum over negative pre-activations of z times the upstream gradient, so a is trained like any weight. RReLU draws a fresh slope from U(1/8, 1/3) for every negative input in training and uses the mean slope, 11/48, at evaluation time, the same train/eval split as dropout. Mish is z tanh(softplus(z)) with softplus(z) = ln(1 + eᶻ); like SiLU it is smooth, non-monotonic and unbounded above.

Three failure modes explain why ReLU-like functions replaced sigmoid and tanh in hidden layers:

- **Saturation.** For |z| large, σ′(z) and tanh′(z) are nearly 0. A unit pushed into saturation passes almost no gradient back, however wrong its output.
- **Small slope.** Even at its best, σ′ = 1/4. Backpropagating through 10 sigmoid layers multiplies the gradient by at most 4⁻¹⁰ ≈ 10⁻⁶ from the slopes alone, so the weights would have to make up the difference.
- **Dead units.** A ReLU unit whose pre-activation is negative for every input outputs 0 and has gradient exactly 0 for all its incoming weights. Gradient descent can never revive it. A large learning rate step or a very negative bias causes this; leaky ReLU, ELU, GELU and SiLU keep a nonzero gradient for z < 0.

Modern large language models often use a **gated** unit in the feed-forward block instead of a plain activation: SwiGLU(x) = SiLU(x W) ⊙ (x V), where ⊙ is the elementwise product ([Shazeer 2020](#references)). It appears in [Part 12](../../12-llms/07-gpt-from-scratch/README.md).

### Variance through one layer, forward

Take one unit of a layer without bias: z = Σᵢ hᵢ wᵢ, a sum over n_in inputs (n_in is the **fan-in**). Assume, as at initialization, that the weights wᵢ are independent of each other and of the inputs, with mean 0 and variance s². Then E[z] = 0 and, because the terms are uncorrelated,

```text
Var(z) = Σᵢ E[hᵢ²] E[wᵢ²] = n_in · s² · E[h²].
```

The quantity that matters is the **second moment** E[h²] of the layer's input, not its variance. The next layer's input is h′ = φ(z), so the whole recursion is

```text
E[h′²] = E[φ(z)²]  with  z ~ (0, n_in s² E[h²]).
```

Now plug in the activation:

- **Linear, or tanh near 0** (φ(z) ≈ z): E[φ(z)²] = Var(z), so the factor per layer is g = n_in s². Setting g = 1 gives **s² = 1/n_in** (LeCun initialization).
- **ReLU:** z is symmetric around 0, so exactly half of its second moment survives: E[max(0, z)²] = ½ E[z²]. The factor is g = ½ n_in s², and g = 1 needs **s² = 2/n_in** (He, or Kaiming, initialization).
- **Leaky ReLU with slope a:** E[φ(z)²] = ½(1 + a²) E[z²], so s² = 2/((1 + a²) n_in).

### Variance through one layer, backward

Let δ = ∂L/∂z for the layer's pre-activations and g′ = ∂L/∂h′ the gradient arriving from above, so δⱼ = φ′(zⱼ) g′ⱼ. The gradient sent down to input i is ∂L/∂hᵢ = Σⱼ wᵢⱼ δⱼ, a sum over the n_out units the input feeds (the **fan-out**). The same algebra gives

```text
Var(∂L/∂h) = n_out · s² · E[φ′(z)²] · Var(∂L/∂h′).
```

For ReLU, E[φ′(z)²] = P(z > 0) = ½, so the backward factor is ½ n_out s², and keeping it at 1 needs s² = 2/n_out. For the linear regime it needs s² = 1/n_out.

### Glorot, He and the uniform versions

The forward pass wants s² = 1/n_in and the backward pass s² = 1/n_out. When the layer is not square both cannot hold, and [Glorot and Bengio (2010)](#references) proposed the average:

```text
Glorot (Xavier):  s² = 2 / (n_in + n_out)      (gain 1: linear, tanh, sigmoid)
He (Kaiming):     s² = 2 / n_in                (ReLU, "fan_in" mode)
                  s² = 2 / n_out               (ReLU, "fan_out" mode: preserves the backward pass)
LeCun:            s² = 1 / n_in                (also the choice for SELU, Klambauer et al. 2017)
```

A uniform distribution U(−a, a) has variance a²/3, so each normal recipe has a uniform twin with a = √3 · s; for Glorot, a = √(6/(n_in + n_out)). PyTorch writes all of these as s = gain / √fan, where fan is n_in, n_out or their average (n_in + n_out)/2, and `calculate_gain` giving 1 for linear and sigmoid, √2 for ReLU, √(2/(1 + a²)) for leaky ReLU, and 5/3 for tanh. For a square layer, He fan-in and fan-out agree, so a deep stack of equal-width ReLU layers keeps both passes stable at once.

Over L layers the per-layer factors multiply: E[h_L²] = E[h_0²] · g₁ g₂ ⋯ g_L. That product is the amplifier chain from the intuition, and it is why a "slightly off" scale is fatal in deep networks and harmless in shallow ones.

**PyTorch's default is not He.** `nn.Linear` initializes its weights with `kaiming_uniform_(a=√5)`. The gain is √(2/(1 + 5)) = √(1/3), so the bound is √(1/3) · √(3/n_in) = 1/√n_in and the variance is s² = 1/(3 n_in). For a ReLU layer that gives g = ½ · n_in · 1/(3 n_in) = 1/6: the root-mean-square (rms) of the signal shrinks by √6 ≈ 2.45 per layer. Ten layers shrink it by about 8,000 (the default biases, also uniform with bound 1/√n_in, add a small constant floor that carries no information about the input). That is the stuck network from "Why this matters". The default works well for shallow networks and for networks with normalization layers ([8.9](../09-normalization/README.md)) or residual connections ([9.2](../../09-architectures/02-modern-cnns-and-resnets/README.md)), which re-scale the signal anyway.

### Why not start at zero

If every weight in a layer starts at the same value (zero, say), every unit in it computes the same output and receives the same gradient, so after any number of updates they are still identical: the layer behaves like a single unit. Random initialization **breaks the symmetry**. Biases do not have this problem (the weights already differ), so they usually start at 0.

## Build it

The code is in [`src/activations_init.py`](src/activations_init.py).

### Step 1: activations and their slopes

```python
import numpy as np
from activations_init import (ACTIVATIONS, gelu, gelu_tanh, calculate_gain, glorot_uniform, glorot_normal,
                              he_normal, he_uniform, torch_default_linear_bound, signal_propagation,
                              second_moment_gain, dead_fraction, deep_relu_mlp, digits_standardized, train_sgd)

z = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
for name in ["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "silu"]:
    f, df = ACTIVATIONS[name]
    fmt = lambda a: " ".join(f"{v:6.3f}" for v in a)
    print(f"{name:>10}  phi: {fmt(f(z))}   phi': {fmt(df(z))}")
grid = np.linspace(-6, 6, 100_001)
print("max |exact GELU - tanh approximation| on [-6, 6]:", f"{np.abs(gelu(grid) - gelu_tanh(grid)).max():.1e}")
```

Expected output:

```text
   sigmoid  phi:  0.018  0.269  0.500  0.731  0.982   phi':  0.018  0.197  0.250  0.197  0.018
      tanh  phi: -0.999 -0.762  0.000  0.762  0.999   phi':  0.001  0.420  1.000  0.420  0.001
      relu  phi:  0.000  0.000  0.000  1.000  4.000   phi':  0.000  0.000  0.000  1.000  1.000
leaky_relu  phi: -0.040 -0.010  0.000  1.000  4.000   phi':  0.010  0.010  0.010  1.000  1.000
      gelu  phi: -0.000 -0.159  0.000  0.841  4.000   phi': -0.001 -0.083  0.500  1.083  1.001
      silu  phi: -0.072 -0.269  0.000  0.731  3.928   phi': -0.053  0.072  0.500  0.928  1.053
max |exact GELU - tanh approximation| on [-6, 6]: 4.7e-04
```

Read the derivative columns: sigmoid's slope is 0.25 at best and 0.018 at z = ±4; tanh's falls from 1 to 0.001. ReLU's is exactly 0 or 1. GELU and SiLU behave like ReLU for large |z| but are smooth near 0 and let a little gradient through for negative inputs.

### Step 2: how much of the signal each activation keeps

The derivation needs two numbers per activation: E[φ(z)²] (the forward factor) and E[φ′(z)²] (the backward factor) for z ~ N(0, 1). Estimate them with a million samples:

```python
print(f"{'activation':>10}  E[phi(z)^2]  E[phi'(z)^2]")
for name in ["linear", "sigmoid", "tanh", "relu", "gelu", "silu"]:
    fwd, bwd = second_moment_gain(name)
    print(f"{name:>10}  {fwd:11.4f}  {bwd:12.4f}")
```

Expected output:

```text
activation  E[phi(z)^2]  E[phi'(z)^2]
    linear       1.0013        1.0000
   sigmoid       0.2936        0.0448
      tanh       0.3946        0.4641
      relu       0.5013        0.5004
      gelu       0.4264        0.4564
      silu       0.3567        0.3800
```

ReLU keeps exactly half in both directions (up to sampling error), which is where the 2 in He's 2/n_in comes from. Sigmoid's backward factor of 0.045 is the small-slope problem in one number: at unit weight scale, each sigmoid layer cuts gradient variance about 20-fold.

### Step 3: a signal through 50 layers

`signal_propagation` pushes a batch of 512 standard-normal vectors through 50 bias-free layers of width 256 with weights N(0, s²), then backpropagates a standard-normal gradient from the top. It returns the rms of the activations after each layer and the rms of the gradient reaching each layer's input.

```python
n = 256
settings = [("tanh", "0.01", 0.01), ("tanh", "1", 1.0), ("tanh", "1/sqrt(n) LeCun", 1 / np.sqrt(n)),
            ("tanh", "(5/3)/sqrt(n)", 5 / 3 / np.sqrt(n)),
            ("relu", "0.01", 0.01), ("relu", "1", 1.0), ("relu", "1/sqrt(n) LeCun", 1 / np.sqrt(n)),
            ("relu", "sqrt(2/n) He", np.sqrt(2 / n))]
print(f"{'':4} {'weight std':>16}   rms(h): layer 1   layer 10   layer 50   | grad rms at input")
for act, label, s in settings:
    a, g = signal_propagation(act, s, depth=50, width=n)
    print(f"{act:4} {label:>16}   {a[0]:15.2e} {a[9]:10.2e} {a[49]:10.2e}   | {g[0]:9.2e}")
```

Expected output:

```text
           weight std   rms(h): layer 1   layer 10   layer 50   | grad rms at input
tanh             0.01          1.56e-01   1.07e-08   1.53e-40   |  1.54e-40
tanh                1          9.75e-01   9.74e-01   9.74e-01   |  2.88e+23
tanh  1/sqrt(n) LeCun          6.27e-01   2.28e-01   9.82e-02   |  1.19e-01
tanh    (5/3)/sqrt(n)          7.59e-01   6.52e-01   6.51e-01   |  9.00e+01
relu             0.01          1.13e-01   4.77e-10   7.02e-48   |  5.70e-48
relu                1          1.13e+01   4.77e+10   7.02e+52   |  5.70e+52
relu  1/sqrt(n) LeCun          7.08e-01   4.34e-02   4.37e-08   |  3.55e-08
relu     sqrt(2/n) He          1.00e+00   1.39e+00   1.47e+00   |  1.19e+00
```

Every row agrees with the variance algebra:

- **ReLU, LeCun** (g = ½): the second moment halves at every layer, so the rms is multiplied by 1/√2 per layer and after 50 layers it is about 2⁻²⁵ ≈ 3 × 10⁻⁸. The printed 4.4 × 10⁻⁸ is that prediction plus the finite-width drift described next. The gradient vanishes at the same rate.
- **ReLU, He** (g = 1): both passes stay near 1. The values drift a little (1.47 at layer 50) because each layer's factor is only 1 *on average*; with finite width the per-layer factors fluctuate and their product does a random walk. Wider layers drift less.
- **N(0, 1) weights** (g = 256 for linear): ReLU explodes to 10⁵²; tanh cannot explode forward because it is bounded, so it saturates at ±1 instead, and the backward pass explodes.
- **Tanh** is the subtle case. With LeCun scale the forward signal decays slowly, because tanh(z) is smaller than z, so g is a little below 1 once z is not tiny. PyTorch's tanh gain 5/3 holds the forward signal steady at about 0.65, but then the backward factor is slightly above 1 and the gradient at the input is 90 times the one at the top. For a saturating activation no single scale makes both passes exactly 1.

### Step 4: dead ReLU units

A unit is dead on a dataset if its pre-activation is negative for every example. Shift the biases of a He-initialized layer down and count:

```python
rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 64))
W = he_normal(64, 256, rng)
for b in [0.0, -2.0, -4.0, -6.0]:
    H = np.maximum(0.0, X @ W + b)
    print(f"bias {b:4.1f}: dead units {dead_fraction(H):.0%}")
```

Expected output:

```text
bias  0.0: dead units 0%
bias -2.0: dead units 0%
bias -4.0: dead units 20%
bias -6.0: dead units 97%
```

Each pre-activation here has standard deviation about √2 ≈ 1.4, so a bias of −6 puts a typical unit more than four standard deviations below zero. A dead unit's incoming weights get gradient exactly 0 (the ReLU slope is 0 for every example), so no amount of training brings it back. In real training the usual cause is one huge update, from a learning rate that is too large or a gradient spike, that pushes many biases far negative at once.

### Step 5: the deep network from "Why this matters"

Now train a 10-hidden-layer, width-128 ReLU network on the digits data (standardized features, 1,347 training images) with the four initializations, using the same mini-batch SGD with momentum for 15 epochs:

```python
import torch

X_tr, X_te, y_tr, y_te = digits_standardized()
for init in ["small", "default", "xavier", "he"]:
    model = deep_relu_mlp(depth=10, width=128, init=init)
    history = train_sgd(model, X_tr, y_tr, epochs=15, lr=0.01, momentum=0.9)
    with torch.no_grad():
        acc = (model(X_te).argmax(1) == y_te).float().mean().item()
    losses = np.array2string(np.round(history[::2], 3), suppress_small=True)  # never switch to 1e-03 style
    print(f"{init:>8}: train loss by epoch {losses}  test acc {acc:.3f}")
```

Expected output (PyTorch 2.15 on CPU; other versions may differ in the last digits):

```text
   small: train loss by epoch [2.303 2.303 2.303 2.303 2.303 2.303 2.303 2.303]  test acc 0.100
 default: train loss by epoch [2.304 2.303 2.303 2.303 2.303 2.303 2.303 2.303]  test acc 0.098
  xavier: train loss by epoch [2.291 2.207 1.154 0.789 0.131 0.081 0.014 0.005]  test acc 0.953
      he: train loss by epoch [1.508 0.358 0.261 0.128 0.058 0.02  0.004 0.002]  test acc 0.951
```

N(0, 0.01²) and the PyTorch default never leave ln 10 = 2.303. By the output layer almost nothing of the input is left, so the network gives (nearly) the same logits for every image, and the best a constant prediction can do on ten balanced classes is ln 10. The gradients that reach the lower layers are shrunk by the same chain of factors, so they are too small to fix this within 15 epochs. Glorot (g = ½ for ReLU when n_in = n_out) shrinks the rms by 2⁻⁵ ≈ 1/32 over 10 layers, which is bad but not fatal: it spends several epochs on the plateau before it escapes. He initialization starts learning in the first epoch.

### Step 6: SELU, PReLU, RReLU and Mish

First, the "signal through 50 layers" experiment again, tracking the mean and variance of the activations rather than only their rms. SELU gets LeCun-normal weights (std 1/√n); ReLU gets He (std √(2/n)); ELU, which SELU is a scaled version of, gets He too:

```python
from activations_init import (layer_moments, selu, mish, rrelu, prelu, d_prelu_slope, alpha_dropout,
                              SELU_LAMBDA, SELU_ALPHA)

print(f"lambda = {SELU_LAMBDA:.4f}, alpha = {SELU_ALPHA:.4f}")
z = np.random.default_rng(1).normal(size=1_000_000)
print(f"one SELU layer on N(0,1): mean {selu(z).mean():+.4f}, variance {selu(z).var():.4f}")
cases = [("selu", "LeCun", lambda n: 1 / np.sqrt(n)), ("relu", "He", lambda n: np.sqrt(2 / n)),
         ("elu", "He", lambda n: np.sqrt(2 / n))]
print(f"{'':5}{'init':>6}   mean after layer 1 / 10 / 50        variance after layer 1 / 10 / 50")
for act, init, s in cases:
    m, v = layer_moments(act, s, depth=50, width=256)
    print(f"{act:5}{init:>6}   " + " ".join(f"{m[i]:+7.3f}" for i in (0, 9, 49)) + "        "
          + " ".join(f"{v[i]:8.3f}" for i in (0, 9, 49)))
```

Expected output:

```text
lambda = 1.0507, alpha = 1.6733
one SELU layer on N(0,1): mean -0.0003, variance 0.9970
       init   mean after layer 1 / 10 / 50        variance after layer 1 / 10 / 50
selu  LeCun    -0.003  -0.000  +0.007           1.003    1.004    0.997
relu     He    +0.563  +0.609  +0.867           0.683    0.787    1.536
elu      He    +0.275  +0.633  +2.136           1.126    3.279   17.541
```

SELU holds both moments at 0 and 1 through all 50 layers, with nothing but the activation and the initialization doing the work. ReLU's mean climbs to about 0.9 because it outputs only non-negative values, and its variance drifts; ELU with He weights is worse, because its slope on the positive side is 1 and the He scale assumes ReLU's halving.

The conditions matter. Replace standard dropout by alpha dropout on SELU activations that already have mean 0 and variance 1:

```python
rng = np.random.default_rng(0)
x = selu(rng.normal(size=1_000_000))
p = 0.1
plain = np.where(rng.random(x.shape) >= p, x, 0.0) / (1 - p)
alpha = alpha_dropout(x, p, rng)
print(f"no dropout     : mean {x.mean():+.3f}, variance {x.var():.3f}")
print(f"plain dropout  : mean {plain.mean():+.3f}, variance {plain.var():.3f}")
print(f"alpha dropout  : mean {alpha.mean():+.3f}, variance {alpha.var():.3f}")
```

Expected output:

```text
no dropout     : mean +0.001, variance 1.001
plain dropout  : mean +0.001, variance 1.112
alpha dropout  : mean +0.002, variance 1.001
```

Plain dropout inflates the variance by about 11%, and that error would compound layer after layer. Now the learned and random slopes, checked against PyTorch:

```python
import torch

zt = torch.linspace(-3, 3, 7, dtype=torch.float64, requires_grad=True)
print("SELU  max diff vs torch:", f"{np.abs(selu(zt.detach().numpy()) - torch.selu(zt).detach().numpy()).max():.1e}")
print("Mish  max diff vs torch:", f"{np.abs(mish(zt.detach().numpy()) - torch.nn.functional.mish(zt).detach().numpy()).max():.1e}")

# PReLU: the slope is a parameter and receives a gradient
layer = torch.nn.PReLU(num_parameters=1, init=0.25).double()
out = layer(zt)
out.sum().backward()
print("PReLU slope gradient (torch):", f"{layer.weight.grad.item():.4f}",
      "| by hand, sum of z over z <= 0:", f"{d_prelu_slope(zt.detach().numpy()).sum():.4f}")

# RReLU: random slope in training, fixed mean slope in evaluation
r = torch.nn.RReLU(lower=1 / 8, upper=1 / 3)
neg = -torch.ones(5)
r.train()
print("RReLU(-1) in training, five calls:", np.round(r(neg).numpy(), 3), "(varies)")
r.eval()
print("RReLU(-1) in evaluation:", np.round(r(neg).numpy(), 4), "= -(1/8 + 1/3)/2 =", round(-(1 / 8 + 1 / 3) / 2, 4))
```

Expected output:

```text
SELU  max diff vs torch: 2.2e-16
Mish  max diff vs torch: 4.4e-16
PReLU slope gradient (torch): -6.0000 | by hand, sum of z over z <= 0: -6.0000
RReLU(-1) in training, five calls: [-0.253 -0.166 -0.279 -0.295 -0.183] (varies)
RReLU(-1) in evaluation: [-0.2292 -0.2292 -0.2292 -0.2292 -0.2292] = -(1/8 + 1/3)/2 = -0.2292
```

In training RReLU's negative slope is a random draw in [1/8, 1/3]; in evaluation it is the fixed mean 11/48. The PReLU gradient equals the sum of the negative inputs, as derived above. In a practical model use `nn.SELU` with `nn.AlphaDropout` and LeCun-normal weights, which is `nn.init.kaiming_normal_(w, nonlinearity="linear")` (std 1/√fan_in).

## Use it

PyTorch has every piece in `torch.nn.init` and `torch.nn.functional`. Two conventions to remember: an `nn.Linear(n_in, n_out)` weight has shape (n_out, n_in), so fan-in is `weight.shape[1]`; and the init functions modify the tensor in place (hence the trailing underscore).

```python
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
w = torch.empty(512, 1024)                      # n_out = 512, n_in = 1024
checks = {
    "xavier_uniform_": (nn.init.xavier_uniform_, {}, np.sqrt(2 / (1024 + 512))),
    "xavier_normal_": (nn.init.xavier_normal_, {}, np.sqrt(2 / (1024 + 512))),
    "kaiming_normal_ relu": (nn.init.kaiming_normal_, {"nonlinearity": "relu"}, np.sqrt(2 / 1024)),
    "kaiming_uniform_ relu": (nn.init.kaiming_uniform_, {"nonlinearity": "relu"}, np.sqrt(2 / 1024)),
    "kaiming fan_out": (nn.init.kaiming_normal_, {"mode": "fan_out", "nonlinearity": "relu"}, np.sqrt(2 / 512)),
}
for name, (fn, kw, s) in checks.items():
    fn(w, **kw)
    print(f"{name:>22}: empirical std {w.std().item():.5f}   formula {s:.5f}")

lin = nn.Linear(1024, 512)
print(f"nn.Linear default: max |w| {lin.weight.abs().max().item():.5f}   bound 1/sqrt(fan_in) "
      f"{torch_default_linear_bound(1024):.5f}   std {lin.weight.std().item():.5f} vs {1 / np.sqrt(3 * 1024):.5f}")
for nl, p in [("linear", None), ("sigmoid", None), ("tanh", None), ("relu", None), ("leaky_relu", 0.2)]:
    assert np.isclose(calculate_gain(nl, p), nn.init.calculate_gain(nl, p))
print("calculate_gain matches torch for linear, sigmoid, tanh, relu, leaky_relu")
```

Expected output:

```text
       xavier_uniform_: empirical std 0.03609   formula 0.03608
        xavier_normal_: empirical std 0.03606   formula 0.03608
  kaiming_normal_ relu: empirical std 0.04417   formula 0.04419
 kaiming_uniform_ relu: empirical std 0.04425   formula 0.04419
       kaiming fan_out: empirical std 0.06250   formula 0.06250
nn.Linear default: max |w| 0.03125   bound 1/sqrt(fan_in) 0.03125   std 0.01801 vs 0.01804
calculate_gain matches torch for linear, sigmoid, tanh, relu, leaky_relu
```

With 524,288 weights the empirical standard deviations agree with the formulas to about three significant digits; that is sampling error. Our NumPy initializers produce the same distributions (the tests check their moments and bounds), but not the same numbers, because NumPy and PyTorch use different random generators.

The activation functions and their derivatives match PyTorch's, with the derivatives checked against autograd:

```python
zt = torch.linspace(-6, 6, 2001, dtype=torch.float64, requires_grad=True)
torch_fns = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu,
             "leaky_relu": F.leaky_relu, "elu": F.elu, "gelu": F.gelu, "silu": F.silu}
worst_f = worst_df = 0.0
for name, tf in torch_fns.items():
    out = tf(zt)
    (grad,) = torch.autograd.grad(out.sum(), zt)
    f, df = ACTIVATIONS[name]
    zn = zt.detach().numpy()
    worst_f = max(worst_f, np.abs(f(zn) - out.detach().numpy()).max())
    worst_df = max(worst_df, np.abs(df(zn) - grad.numpy()).max())
print(f"max |ours - torch| over 7 activations: values {worst_f:.1e}, derivatives {worst_df:.1e}")
print("tanh approximation:", np.abs(gelu_tanh(zn) - F.gelu(zt, approximate="tanh").detach().numpy()).max() < 1e-14)
```

Expected output:

```text
max |ours - torch| over 7 activations: values 1.8e-15, derivatives 1.1e-15
tanh approximation: True
```

In a real model you rarely call the init functions by hand for plain MLPs with normalization, but you do whenever you build a deep network without normalization, change the activation, or write a custom layer. A common pattern is a function passed to `model.apply`:

```python
def init_he(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        nn.init.zeros_(module.bias)

net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
net.apply(init_he)
print(f"first layer std {net[0].weight.std().item():.4f} (target {np.sqrt(2 / 64):.4f}), "
      f"bias all zero: {bool((net[0].bias == 0).all())}")
```

Expected output:

```text
first layer std 0.1770 (target 0.1768), bias all zero: True
```

## Common mistakes

- **Trusting the default init in a deep plain network.** PyTorch's `nn.Linear` default shrinks a ReLU signal by about √6 per layer. Shallow networks and networks with normalization or residual connections hide this; a deep plain MLP does not. If the loss sits at ln K from the first epoch, check the initialization.
- **Using the wrong fan.** `nn.Linear` stores weights as (out, in), NumPy code in this book as (in, out). Computing fan-in from the wrong axis silently gives the wrong scale for non-square layers. Let `nn.init` compute fans from PyTorch tensors.
- **Initializing everything to the same value.** Zero (or any constant) weights keep all units in a layer identical forever. Constant biases are fine; constant weights are not.
- **Sigmoid or tanh hidden layers in a deep network.** They saturate and their slope is at most 1/4 (sigmoid) or 1 (tanh). Use ReLU-family or GELU/SiLU in hidden layers and keep sigmoid for outputs that are probabilities (and even then, feed logits to the loss, [8.6](../06-loss-functions/README.md)).
- **Ignoring dead units.** A run that suddenly stalls after a loss spike may have killed many ReLU units. Count units that are zero on a whole batch; lower the learning rate, clip gradients ([8.11](../11-training-recipes-and-debugging/README.md)) or switch to leaky ReLU or GELU.

## Summary

- One unit's pre-activation variance is n_in · s² · E[h²]; the backward analogue is n_out · s² · E[φ′(z)²] · Var(upstream gradient). Each layer multiplies the signal by a factor g, and depth raises g to the L-th power.
- LeCun: s² = 1/n_in. Glorot: s² = 2/(n_in + n_out). He (ReLU): s² = 2/n_in, because ReLU keeps exactly half of a symmetric input's second moment. Uniform versions use a = √3 · s.
- PyTorch's `nn.Linear` default is U(±1/√n_in), variance 1/(3 n_in): fine for shallow or normalized networks, too small for deep plain ReLU stacks.
- Sigmoid and tanh saturate (sigmoid's slope ≤ 1/4); ReLU does not saturate for z > 0 but units can die; leaky ReLU, ELU, GELU and SiLU keep a gradient for z < 0. GELU = z Φ(z), SiLU = z σ(z).
- Random weights break the symmetry between units; constant weights never do.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- LeCun, Y., Bottou, L., Orr, G. B., Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade*, Lecture Notes in Computer Science 1524, 9–50. Springer. https://doi.org/10.1007/3-540-49430-8_2
- Glorot, X., Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *Proceedings of AISTATS 2010*, PMLR 9, 249–256. https://proceedings.mlr.press/v9/glorot10a.html
- He, K., Zhang, X., Ren, S., Sun, J. (2015). Delving deep into rectifiers: surpassing human-level performance on ImageNet classification. *ICCV 2015*, 1026–1034. https://arxiv.org/abs/1502.01852
- Nair, V., Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. *ICML 2010*, 807–814.
- Glorot, X., Bordes, A., Bengio, Y. (2011). Deep sparse rectifier neural networks. *Proceedings of AISTATS 2011*, PMLR 15, 315–323. https://proceedings.mlr.press/v15/glorot11a.html
- Maas, A. L., Hannun, A. Y., Ng, A. Y. (2013). Rectifier nonlinearities improve neural network acoustic models. *ICML 2013 Workshop on Deep Learning for Audio, Speech and Language Processing*.
- Clevert, D.-A., Unterthiner, T., Hochreiter, S. (2016). Fast and accurate deep network learning by exponential linear units (ELUs). *ICLR 2016*. https://arxiv.org/abs/1511.07289
- Klambauer, G., Unterthiner, T., Mayr, A., Hochreiter, S. (2017). Self-normalizing neural networks. *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1706.02515
- Hendrycks, D., Gimpel, K. (2016). Gaussian error linear units (GELUs). arXiv:1606.08415. https://arxiv.org/abs/1606.08415
- Ramachandran, P., Zoph, B., Le, Q. V. (2017). Searching for activation functions. arXiv:1710.05941. https://arxiv.org/abs/1710.05941
- Elfwing, S., Uchibe, E., Doya, K. (2018). Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. *Neural Networks*, 107, 3–11. https://arxiv.org/abs/1702.03118
- Saxe, A. M., McClelland, J. L., Ganguli, S. (2014). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *ICLR 2014*. https://arxiv.org/abs/1312.6120
- Shazeer, N. (2020). GLU variants improve Transformer. arXiv:2002.05202. https://arxiv.org/abs/2002.05202
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 11, "Training Deep Neural Networks".
- PyTorch documentation: `torch.nn.init`. https://pytorch.org/docs/stable/nn.init.html
- Misra, D. (2020). Mish: a self regularized non-monotonic activation function. *BMVC 2020*. https://arxiv.org/abs/1908.08681
- Xu, B., Wang, N., Chen, T., Li, M. (2015). Empirical evaluation of rectified activations in convolutional network (RReLU). arXiv:1505.00853. https://arxiv.org/abs/1505.00853
