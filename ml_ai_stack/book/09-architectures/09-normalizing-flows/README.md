# 9.9 Normalizing flows

> Track: **Deep** · Time: ~75 min · Prerequisites: [2.11 The chain rule and Jacobians](../../02-math-foundations/11-chain-rule-and-jacobians/README.md), [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [3.9 MLE and MAP](../../03-probability-and-statistics/09-mle-and-map/README.md), [9.7 Autoencoders and VAEs](../07-autoencoders-and-vaes/README.md)
>
> You will be able to: apply the change-of-variables formula, build a RealNVP coupling flow whose log-determinant is a cheap sum, train it by maximum likelihood on 2-D data, and verify its density against an independent Jacobian computation.

**Origin.** Rezende and Mohamed named normalizing flows in 2015 and used them to make variational posteriors more flexible ([Rezende and Mohamed 2015](#references)). Dinh, Krueger and Bengio's NICE (2015) and Dinh, Sohl-Dickstein and Bengio's RealNVP ([Dinh et al. 2017](#references)) introduced coupling layers, which made flows practical density models for images.

## Why this matters

A GAN ([9.8](../08-gans/README.md)) can sample but cannot tell you how likely a data point is. A VAE ([9.7](../07-autoencoders-and-vaes/README.md)) gives only a lower bound on the log-likelihood. A normalizing flow gives the **exact** log-likelihood, exact sampling, and an exact, invertible encoding, all from one network. That makes flows the tool of choice when the density itself is the product: anomaly scores, flexible posteriors in variational inference ([7.9](../../07-statistical-learning-theory/09-variational-inference/README.md)), simulation-based inference in the sciences. The continuous version of the same idea is the starting point of flow matching ([9.11](../11-flow-matching/README.md)).

## Intuition

Start with a 1-D example. Let z be a standard normal and set x = 2z + 1. The map stretches the line by a factor of 2, so x is spread twice as wide, and since total probability must still be 1, the density must be half as high:

| | z | x = 2z + 1 |
| --- | --- | --- |
| value | 0 | 1 |
| density there | 0.399 | 0.399 / 2 = 0.199 |
| interval | [0, 0.1] | [1, 1.2] |
| probability of that interval | ≈ 0.0399 | ≈ 0.0399 (same event) |

That is the whole idea. A flow is an invertible map between data x and a simple base variable z. Wherever the map stretches space, density goes down by the stretch factor; wherever it compresses, density goes up. In D dimensions "stretch factor" means the absolute determinant of the Jacobian matrix: the factor by which a tiny box changes volume.

A good flow for two moons (the data in this chapter) bends the two crescents into one round Gaussian blob. Run it backwards on Gaussian noise and you get crescents.

## The idea, precisely

### Change of variables

Let f: ℝᴰ → ℝᴰ be invertible and differentiable, with differentiable inverse, and z = f(x). If z has density p_Z, then x has density

```text
p_X(x) = p_Z( f(x) ) · | det J_f(x) |        J_f(x)_{ij} = ∂f_i / ∂x_j
log p_X(x) = log p_Z( f(x) ) + log | det J_f(x) |
```

In 1-D this is the familiar p_X(x) = p_Z(f(x))·|f′(x)|: the probability of a small interval [x, x + dx] equals the probability of its image, which has length |f′(x)| dx. For the example above, f(x) = (x − 1)/2, so p_X(1) = p_Z(0)·½.

### Composition

Build f from simple invertible pieces, f = f_K ∘ … ∘ f_1, with x₀ = x and x_k = f_k(x_{k−1}). The chain rule gives J_f = J_{f_K} ⋯ J_{f_1}, and the determinant of a product is the product of determinants, so

```text
log p_X(x) = log p_Z(x_K) + Σ_{k=1..K} log | det J_{f_k}(x_{k-1}) |
```

Training is maximum likelihood: minimise the average of −log p_X(x) over the data, with p_Z = N(0, I). To sample, draw z ~ N(0, I) and compute x = f_1⁻¹(⋯ f_K⁻¹(z)).

### The cost problem, and coupling layers

For a general D × D Jacobian the determinant costs O(D³). An image with 3 × 64 × 64 = 12,288 numbers would need about 2·10¹² operations per determinant per sample. Flow design is the art of building expressive maps whose Jacobians are triangular, because the determinant of a triangular matrix is the product of its diagonal.

The **affine coupling layer** of RealNVP splits the coordinates with a binary mask m into a part that is kept and a part that is changed:

```text
y_kept    = x_kept
y_changed = x_changed ⊙ exp( s(x_kept) ) + t(x_kept)
```

Here s and t are arbitrary neural networks (they never need to be inverted) and ⊙ is element-wise product. The Jacobian of y with respect to x, with kept coordinates first, is

```text
J = [ I                 0                  ]
    [ ∂y_changed/∂x_kept    diag(exp(s(x_kept))) ]
```

It is lower triangular, so log |det J| = Σ s(x_kept): no matrix ever has to be formed. The inverse is just as cheap, because x_kept = y_kept is available to recompute s and t:

```text
x_changed = ( y_changed - t(y_kept) ) ⊙ exp( -s(y_kept) )
```

One layer leaves half the coordinates untouched, so layers alternate masks. With D = 2 our masks are simply "keep x₁" and "keep x₂". NICE, the predecessor, used only the shift t in its coupling layers, which are therefore volume-preserving (log det = 0, exercise 2), plus one final diagonal scaling layer. Glow ([Kingma and Dhariwal 2018](#references)) added learned 1×1 convolutions as the permutation between couplings.

Two implementation details in [`src/flows_scratch.py`](src/flows_scratch.py) matter in practice. The scale is squashed, s = tanh(raw), so one layer can change volume by at most a factor e per coordinate and training cannot blow up. And the last layer of each s, t network starts at zero, so every coupling starts as the identity map.

### Other families, briefly

- **Autoregressive flows** make z_i depend on x_1, …, x_i, again a triangular Jacobian. MAF ([Papamakarios et al. 2017](#references)) evaluates densities in one pass but samples in D sequential passes; IAF ([Kingma et al. 2016](#references)) is the reverse. A coupling layer is the special case that splits the coordinates into just two blocks.
- **Planar flows** ([Rezende and Mohamed 2015](#references)), f(z) = z + u·tanh(wᵀz + b), have log |det J| = log |1 + uᵀψ(z)| with ψ(z) = (1 − tanh²(wᵀz + b))·w, by the matrix determinant lemma det(I + u ψᵀ) = 1 + ψᵀu. They are invertible only if wᵀu ≥ −1, and there is no closed-form inverse, so you can compute log q of points you generated but not of arbitrary data. That is exactly what variational inference needs.
- **Continuous flows** let a neural network define a velocity field and integrate x along it. The log-density then obeys d log p(x(t))/dt = −tr(∂v/∂x) ([Chen et al. 2018](#references)), a trace instead of a determinant. Chapter [9.11](../11-flow-matching/README.md) trains these without simulating the ODE.

The price of all flows is that z has the same dimension as x, and every layer must be a bijection. That limits architectures, and in practice flows have trailed diffusion models in image quality.

## Build it

### Step 1: the 1-D change of variables, checked by sampling

Push standard normal samples through x = exp(z). The formula says p_X(x) = p_Z(log x) · |d log x / dx| = p_Z(log x)/x. Compare it to a histogram of the samples.

```python
import math
import numpy as np
import torch

rng = np.random.default_rng(0)
z = rng.standard_normal(1_000_000)
x = np.exp(z)

edges = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
counts, _ = np.histogram(x, bins=edges)
for lo, hi, c in zip(edges[:-1], edges[1:], counts):
    mid = np.linspace(lo, hi, 10_001)
    pdf = np.exp(-0.5 * np.log(mid) ** 2) / math.sqrt(2 * math.pi) / mid
    formula = pdf.mean() * (hi - lo)           # integral of the formula over the bin
    print(f"P({lo:4.2f} < x < {hi:4.2f}): samples {c / len(x):.4f}, formula {formula:.4f}")
```

Expected output:

```text
P(0.25 < x < 0.50): samples 0.1611, formula 0.1613
P(0.50 < x < 1.00): samples 0.2556, formula 0.2559
P(1.00 < x < 2.00): samples 0.2554, formula 0.2559
P(2.00 < x < 4.00): samples 0.1622, formula 0.1613
```

The formula matches the simulation to the sampling noise of a million draws. Notice the symmetry: log maps [0.5, 1] and [1, 2] to [−0.69, 0] and [0, 0.69], intervals of equal standard-normal probability.

### Step 2: one coupling layer, against a brute-force Jacobian

`AffineCoupling` returns y and the cheap log-determinant Σ s. To check it independently, compute the full 2 × 2 Jacobian with autograd and take its log-determinant. We first give the layer random weights, because a freshly built layer is the identity.

```python
from flows_scratch import AffineCoupling, logdet_bruteforce

torch.manual_seed(0)
layer = AffineCoupling(mask=torch.tensor([1.0, 0.0]), hidden=16)
with torch.no_grad():
    for p in layer.parameters():
        p.normal_(0, 0.3)

x = torch.randn(4, 2)
y, cheap = layer(x)
print("cheap log|det|      :", cheap.detach().numpy().round(5))
print("brute-force log|det|:", logdet_bruteforce(layer, x).numpy().round(5))
print("x_1 unchanged       :", torch.equal(y[:, 0], x[:, 0]))
print("max |inverse(y) - x|:", f"{(layer.inverse(y) - x).abs().max().item():.1e}")
```

Expected output:

```text
cheap log|det|      : [0.85445 0.86696 0.93261 0.85644]
brute-force log|det|: [0.85445 0.86696 0.93261 0.85644]
x_1 unchanged       : True
max |inverse(y) - x|: 1.2e-07
```

The sum of scales equals the log-determinant of the full Jacobian, the kept coordinate is copied exactly, and the inverse recovers x.

### Step 3: train RealNVP on two moons

Two moons from scikit-learn, standardised, 2,000 points for training and 1,000 held out. The flow has 8 coupling layers with alternating masks, each with a 64-unit MLP for s and t. The loss is the negative log-likelihood, in nats per point.

```python
from sklearn.datasets import make_moons
from flows_scratch import RealNVP, train_flow

X, _ = make_moons(3000, noise=0.05, random_state=0)
X = (X - X.mean(0)) / X.std(0)
X_train = torch.tensor(X[:2000], dtype=torch.float32)
X_test = torch.tensor(X[2000:], dtype=torch.float32)

torch.manual_seed(0)
flow = RealNVP(n_layers=8, hidden=64)
losses = train_flow(flow, X_train, steps=2000, lr=1e-3, seed=0)

gauss = torch.distributions.MultivariateNormal(X_train.mean(0), torch.cov(X_train.T))
with torch.no_grad():
    print(f"NLL at start            : {losses[0]:.3f}")
    print(f"flow test NLL           : {-flow.log_prob(X_test).mean().item():.3f}")
    print(f"best Gaussian, test NLL : {-gauss.log_prob(X_test).mean().item():.3f}")
```

Expected output:

```text
NLL at start            : 2.873
flow test NLL           : 1.275
best Gaussian, test NLL : 2.732
```

At the start the flow is the identity, so the model is N(0, I) and its NLL on standardised data is log 2π + ½E‖x‖² ≈ 1.84 + 1 = 2.84 nats (2.873 is the first minibatch's value). After training the flow is about 1.46 nats per point better than any Gaussian on held-out data: it assigns e^{1.46} ≈ 4.3 times the density to a typical test point.

### Step 4: is it really a density?

A density must integrate to 1. Evaluate exp(log p) on a 401 × 401 grid over [−4, 4]² and add it up. Then check the log-determinant of the whole 8-layer stack against brute force, and the inverse.

```python
xs = torch.linspace(-4, 4, 401)
grid = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), dim=-1).reshape(-1, 2)
cell = (xs[1] - xs[0]) ** 2
with torch.no_grad():
    total = (flow.log_prob(grid).exp().sum() * cell).item()
print(f"integral of p over [-4, 4]^2: {total:.4f}")

pts = X_test[:3]
print("stack log|det| (sum of s):", flow(pts)[1].detach().numpy().round(4))
print("stack log|det| (autograd):", logdet_bruteforce(flow, pts).numpy().round(4))
with torch.no_grad():
    z_test, _ = flow(X_test)
    err = (flow.inverse(z_test) - X_test).abs().max().item()
print(f"max round-trip error: {err:.1e}")
```

Expected output:

```text
integral of p over [-4, 4]^2: 1.0000
stack log|det| (sum of s): [1.0632 1.3264 1.1399]
stack log|det| (autograd): [1.0632 1.3264 1.1399]
max round-trip error: 1.7e-06
```

Nothing in training forced the integral to be 1; the change-of-variables formula guarantees it. A round-trip error of 10⁻⁶ is float32 rounding through 16 networks.

### Step 5: sample, and look at the latent space

```python
g = torch.Generator().manual_seed(1)
samples = flow.sample(5000, generator=g)
d_nearest = torch.cdist(samples, X_train).min(dim=1).values
print(f"samples within 0.2 of a training point: {(d_nearest < 0.2).float().mean().item():.3f}")
print("latent mean:", z_test.mean(0).numpy().round(3), " latent std:", z_test.std(0).numpy().round(3))
```

Expected output:

```text
samples within 0.2 of a training point: 0.988
latent mean: [-0.046 -0.089]  latent std: [1.042 0.901]
```

About 99% of samples land on the moons (a standardised moon's cross-section has a standard deviation of about 0.06 to 0.1). Going the other way, the held-out data mapped into z-space have mean near 0 and standard deviation near 1, not exactly, because the fit is imperfect: the flow has "normalized" the data, which is where the name comes from.

### Step 6: a planar flow

```python
from flows_scratch import PlanarFlow

torch.manual_seed(0)
planar = PlanarFlow(dim=2)
z = torch.randn(4, 2)
out, cheap = planar(z)
print("w.u_hat >= -1:", (planar.w @ planar.u_hat()).item() >= -1)
print("matrix determinant lemma:", cheap.detach().numpy().round(5))
print("brute force             :", logdet_bruteforce(planar, z).numpy().round(5))
```

Expected output:

```text
w.u_hat >= -1: True
matrix determinant lemma: [-0.59722 -0.99647 -0.72605 -0.73446]
brute force             : [-0.59722 -0.99647 -0.72605 -0.73446]
```

One dot product replaces a determinant. Exercise 4 shows what goes wrong without the constraint wᵀu ≥ −1.

## Use it

PyTorch's `torch.distributions` implements flows as a base distribution plus a chain of `Transform` objects, each knowing its inverse and `log_abs_det_jacobian`. Build the log-normal of step 1 and a 2-D affine flow that way and compare with closed forms from SciPy and PyTorch.

```python
from scipy import stats
from torch.distributions import (AffineTransform, ExpTransform, Independent,
                                 MultivariateNormal, Normal, TransformedDistribution)

lognormal = TransformedDistribution(Normal(torch.tensor(0.0, dtype=torch.float64), 1.0), [ExpTransform()])
xq = torch.tensor([0.3, 1.0, 2.5], dtype=torch.float64)
print("torch flow  :", lognormal.log_prob(xq).numpy().round(6))
print("scipy lognorm:", stats.lognorm(s=1.0).logpdf(xq.numpy()).round(6))

# x = L z + mu with z ~ N(0, I) is N(mu, L L^T): an affine flow.
L = torch.tensor([[1.0, 0.0], [0.8, 0.5]])
mu = torch.tensor([1.0, -1.0])
base = Independent(Normal(torch.zeros(2), torch.ones(2)), 1)
class Linear2D(AffineTransform):
    """x = mu + L z. AffineTransform only scales element-wise, so override the maps."""
    def _call(self, z):
        return z @ L.T + mu
    def _inverse(self, x):
        return torch.linalg.solve_triangular(L, (x - mu).T, upper=False).T
    def log_abs_det_jacobian(self, z, x):
        return torch.log(torch.abs(torch.diagonal(L))).sum().expand(z.shape[:-1])
affine_flow = TransformedDistribution(base, [Linear2D(0.0, 1.0, event_dim=1)])
pts = torch.tensor([[0.0, 0.0], [1.0, -1.0], [2.0, 0.5]])
print("affine flow :", affine_flow.log_prob(pts).numpy().round(6))
print("closed form :", MultivariateNormal(mu, scale_tril=L).log_prob(pts).numpy().round(6))
```

Expected output:

```text
torch flow  : [-0.439741 -0.918939 -2.255024]
scipy lognorm: [-0.439741 -0.918939 -2.255024]
affine flow : [-8.124729 -1.14473  -2.62473 ]
closed form : [-8.124729 -1.14473  -2.62473 ]
```

PyTorch's transforms point the sampling way, from z to x = g(z), so it computes log p_X(x) = log p_Z(g⁻¹(x)) − log |det J_g(g⁻¹(x))|. That is our formula with g = f⁻¹, since the Jacobian of an inverse map is the inverse matrix and its log-determinant flips sign. For real work, libraries such as `nflows`, `zuko` or `normflows` provide coupling, autoregressive and spline flows on top of the same interface.

## Common mistakes

- **Wrong sign or direction of the log-determinant.** If f maps data to noise, add log |det J_f(x)|; if g maps noise to data, subtract log |det J_g(z)| at z = g⁻¹(x). Mixing the two conventions gives a "density" that does not integrate to 1, which the grid check in step 4 catches at once.
- **Unbounded scales.** Using exp(s) with an unconstrained s lets one layer multiply volume by e^{50}, and the loss becomes NaN. Squash s (tanh, or a soft clamp) and start couplings at the identity.
- **Forgetting to alternate masks.** Stacking couplings that all keep the same coordinates never transforms those coordinates at all.
- **Comparing log-likelihoods on different scales.** Densities of standardised data differ from those of raw data by the log-determinant of the standardisation. Compare models on the same preprocessing, and for images report bits per dimension on dequantised pixels.
- **Trusting planar flows to be invertible** without the wᵀu ≥ −1 reparameterisation.

## Summary

- Change of variables: log p_X(x) = log p_Z(f(x)) + log |det J_f(x)|; a composition adds the log-determinants of its layers.
- General determinants cost O(D³). Flows use layers with triangular Jacobians so the log-determinant is a sum.
- An affine coupling layer keeps half the coordinates and scales and shifts the rest with networks of the kept half: log det = Σ s, inverse in closed form.
- Train by maximum likelihood; sample by inverting. The density is exact, so it integrates to 1 and can be checked against brute-force Jacobians.
- Planar and autoregressive flows trade off cheap density against cheap sampling; continuous flows replace the determinant by a trace and lead to flow matching.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Rezende, D. J., Mohamed, S. (2015). Variational inference with normalizing flows. *ICML 2015*, PMLR 37, 1530–1538. https://arxiv.org/abs/1505.05770
- Dinh, L., Krueger, D., Bengio, Y. (2015). NICE: Non-linear independent components estimation. *ICLR 2015 workshop*. https://arxiv.org/abs/1410.8516
- Dinh, L., Sohl-Dickstein, J., Bengio, S. (2017). Density estimation using Real NVP. *ICLR 2017*. https://arxiv.org/abs/1605.08803
- Kingma, D. P., Dhariwal, P. (2018). Glow: Generative flow with invertible 1x1 convolutions. *NeurIPS 2018*. https://arxiv.org/abs/1807.03039
- Papamakarios, G., Pavlakou, T., Murray, I. (2017). Masked autoregressive flow for density estimation. *NeurIPS 2017*. https://arxiv.org/abs/1705.07057
- Kingma, D. P., Salimans, T., Jozefowicz, R., Chen, X., Sutskever, I., Welling, M. (2016). Improved variational inference with inverse autoregressive flow. *NeurIPS 2016*. https://arxiv.org/abs/1606.04934
- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., Duvenaud, D. (2018). Neural ordinary differential equations. *NeurIPS 2018*. https://arxiv.org/abs/1806.07366
- Grathwohl, W., Chen, R. T. Q., Bettencourt, J., Sutskever, I., Duvenaud, D. (2019). FFJORD: Free-form continuous dynamics for scalable reversible generative models. *ICLR 2019*. https://arxiv.org/abs/1810.01367
- Papamakarios, G., Nalisnick, E., Rezende, D. J., Mohamed, S., Lakshminarayanan, B. (2021). Normalizing flows for probabilistic modeling and inference. *Journal of Machine Learning Research*, 22(57), 1–64. https://jmlr.org/papers/v22/19-1028.html
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 6.7, "Change of Variables/Inverse Transform".
