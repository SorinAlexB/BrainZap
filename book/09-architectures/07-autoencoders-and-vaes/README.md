# 9.7 Autoencoders and VAEs

> Track: **Core** · Time: ~75 min · Prerequisites: [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [6.15 Principal component analysis](../../06-classical-ml/15-pca/README.md), [9.6 Embeddings and representation learning](../06-embeddings-and-representation-learning/README.md)
>
> You will be able to: train an autoencoder and compare it with PCA, derive the ELBO and the closed-form Gaussian KL, check both numerically, explain why the reparameterization trick gives lower-variance gradients, and train a small VAE on digits whose prior samples decode to digit-like images.

**Origin.** Networks trained to reproduce their input through a narrow bottleneck, now called autoencoders, were studied from the 1980s as a way to learn features without labels. [Baldi and Hornik (1989)](#references) proved that a linear autoencoder learns the same subspace as PCA. [Kingma and Welling (2014)](#references) and, independently, [Rezende, Mohamed and Wierstra (2014)](#references) introduced the **variational autoencoder** (VAE): a generative model trained by maximizing a lower bound on the data likelihood, made trainable by the reparameterization trick.

## Why this matters

An autoencoder is the smallest example of a network that compresses and reconstructs, and it is the template for a lot of what follows: latent diffusion models such as Stable Diffusion run their diffusion in the latent space of an autoencoder ([Rombach et al. 2022](#references); see [9.10](../10-diffusion-models/README.md)), and the ELBO you derive here is the same kind of bound that diffusion models ([9.10](../10-diffusion-models/README.md)) and variational inference ([7.9](../../07-statistical-learning-theory/09-variational-inference/README.md)) optimize. If you cannot say what the KL term does or why the sampling step needs a trick, those chapters read as magic. There is also a practical lesson: a model with a perfect reconstruction loss can have a latent space you cannot sample from, and a model with a smooth latent space can produce blurry output. The VAE objective is a deliberate trade between the two.

## Intuition

**Autoencoder.** Squeeze a 64-pixel image through a small **code** of k numbers and ask the network to rebuild the image from the code alone. The encoder f maps x to a code z = f(x); the decoder g maps z back to x̂ = g(z); the loss is the squared difference |x − x̂|². Since only k numbers survive, the network must keep what matters most for rebuilding. With a linear encoder and decoder the best it can do is PCA. With nonlinear layers it can bend the subspace and do better at the same k.

**What an autoencoder cannot do.** Pick a random code and decode it: you usually get garbage, because nothing makes codes of real images fill a region you could sample from. The training only cares about the codes it sees.

**VAE.** Make three changes.

1. The encoder outputs a *distribution* over codes, q(z | x) = N(μ(x), σ²(x)), instead of one point.
2. The decoder is trained on codes *sampled* from that distribution.
3. A penalty keeps every q(z | x) close to a fixed prior p(z) = N(0, I).

Neighbouring codes must now decode to similar images (because the sampling blurs the code), and codes of all images must overlap near the origin (because of the penalty). So a draw from N(0, I) lands where some real image's codes live, and decoding it gives a plausible digit.

```mermaid
flowchart LR
    X["image x"] --> E["encoder"]
    E --> M["mu(x)"]
    E --> S["log sigma^2(x)"]
    M --> Z["z = mu + sigma * eps"]
    S --> Z
    N["eps ~ N(0, I)"] --> Z
    Z --> D["decoder"]
    D --> XH["x_hat"]
    M -. "KL to N(0, I)" .-> K["penalty"]
    S -.-> K
    XH -. "reconstruction error" .-> R["loss"]
```

## The idea, precisely

### The ELBO

A latent-variable model says: draw z ~ p(z), then x ~ p(x | z). The likelihood of a data point is p(x) = ∫ p(x | z) p(z) dz, an integral over all codes that we cannot compute for a neural decoder. Pick any distribution q(z) (later q(z | x)). The following is an identity, valid for every q that puts no mass where the posterior p(z | x) is zero (for Gaussians and other everywhere-positive densities this always holds). Here q is the encoder's approximate posterior and p the generative model; this is the standard VAE notation and differs from the p = data, q = model convention of [3.14](../../03-probability-and-statistics/14-information-theory/README.md). Start from log p(x) = log p(x, z) − log p(z | x), which holds for every z, and average over z ~ q:

```text
log p(x) = E_q[ log p(x, z) − log q(z) ]  +  E_q[ log q(z) − log p(z | x) ]
         =            ELBO(q)             +        KL( q(z) || p(z | x) )
```

(Add and subtract log q(z) inside the average to see the two terms.) A KL divergence is never negative, so

```text
log p(x) >= ELBO(q),   with equality exactly when q(z) = p(z | x).
```

ELBO stands for evidence lower bound ("evidence" is another name for p(x)). Maximizing it over q's parameters both raises the bound and shrinks the gap to the true posterior. A tighter bound averages k importance weights p(x, z)/q(z) inside the log, the importance weighted autoencoder of [Burda et al. (2016)](#references); exercise 3 builds it. Splitting log p(x, z) = log p(x | z) + log p(z) gives the form used in practice:

```text
ELBO(q) = E_{z ~ q}[ log p(x | z) ]  −  KL( q(z | x) || p(z) )
          reconstruction term           regularizer
```

### A Gaussian decoder is squared error

If the decoder outputs a mean x̂(z) and the pixels are independent Gaussians with a fixed standard deviation σ, then

```text
−log p(x | z) = |x − x̂(z)|² / (2σ²) + (D/2) log(2πσ²),      D = number of pixels.
```

So the reconstruction term is squared error scaled by 1/(2σ²), plus a constant. The choice of σ sets the *exchange rate* between reconstruction and KL; we will see what happens when it changes.

### The Gaussian KL in closed form

For the encoder q = N(μ, σ²) and the prior p = N(0, 1) in one dimension (a diagonal Gaussian is a product of such terms, so the KLs add over dimensions):

```text
KL(q || p) = E_q[ log q(z) − log p(z) ]
log q(z)   = −½ log 2π − ½ log σ² − (z − μ)² / (2σ²)
log p(z)   = −½ log 2π − z² / 2
E_q[(z − μ)²] = σ²,     E_q[z²] = μ² + σ²

KL = −½ log σ² − ½ + ½ (μ² + σ²)  =  ½ ( μ² + σ² − 1 − log σ² ).
```

It is 0 only for μ = 0, σ = 1, and it grows when the mean moves away from 0 or the variance moves away from 1. We check it below against numerical integration and against a Monte Carlo average.

### The reparameterization trick

The reconstruction term is an average over z ~ q(z | x), and q depends on the encoder's parameters φ. To train by gradient descent we need the gradient of E_{z ~ q_φ}[f(z)] with respect to φ. The sampling step has no gradient: a random number drawn from a distribution is a number, not a function of φ.

Rewrite the sample as a deterministic function of φ and a parameter-free noise draw:

```text
z = μ + σ ε,    ε ~ N(0, I)      then  z ~ N(μ, σ²),  and  ∂z/∂μ = 1,  ∂z/∂σ = ε.
```

Now f(z) = f(μ + σ ε) is an ordinary function of μ and σ for each fixed ε, so backpropagation flows through it, and the gradient of the average is the average of the gradients: ∇_φ E_ε[f(μ_φ + σ_φ ε)] = E_ε[∇_φ f(μ_φ + σ_φ ε)].

There is an older estimator that works for any distribution, even a discrete one: the **score-function** (or REINFORCE) rule, ∇_φ E_q[f(z)] = E_q[f(z) ∇_φ log q_φ(z)]. It does not need f to be differentiable, but it multiplies f by a noisy score and has much higher variance. A worked example shows how much. Take f(z) = z² and q = N(μ, 1). The exact answer is E[z²] = μ² + 1, whose derivative with respect to μ is 2μ.

- Reparameterized: z = μ + ε, so one sample of the gradient is 2(μ + ε). Its variance is 4 Var(ε) = 4.
- Score function: ∂/∂μ log N(z; μ, 1) = z − μ, so one sample is z²(z − μ). Its mean is also 2μ but its variance is μ⁴ + 14μ² + 15, which is 30 at μ = 1 (derived in [exercise 4](exercises.md)).

Both are unbiased; the first is about 7 times less noisy at μ = 1.

## Build it

The code lives in [`src/autoencoders_vae.py`](src/autoencoders_vae.py). Each step uses it; the key functions are short enough to read in the file.

### Step 1: an autoencoder against PCA

We use scikit-learn's 8×8 digits, scale pixels to [0, 1], and hold out 30% as a test set. Three models with the same code size k: PCA (the best linear reconstruction, from the SVD), a **linear** autoencoder (one linear layer each way), and a small **MLP** autoencoder (one hidden ReLU layer of 64 units each way). We report the per-pixel test mean squared error (MSE).

```python
import numpy as np
import torch
import torch.nn.functional as F
from autoencoders_vae import (digits_data, pca_recon_mse, train_autoencoder, gaussian_kl,
                              kl_numeric_1d, kl_monte_carlo)

Xtr, ytr, Xte, yte = digits_data()
Xte_t = torch.as_tensor(Xte)
print("train", Xtr.shape, "test", Xte.shape, "pixel range", Xtr.min(), Xtr.max())
print(f"{'k':>3} {'PCA':>8} {'linear AE':>10} {'MLP AE':>8}")
for k in (2, 8):
    pca = pca_recon_mse(Xtr, Xte, k)
    lin = train_autoencoder(Xtr, k=k, hidden=0, epochs=60)
    mlp = train_autoencoder(Xtr, k=k, hidden=64, epochs=60)
    with torch.no_grad():
        e_lin = F.mse_loss(lin(Xte_t), Xte_t).item()
        e_mlp = F.mse_loss(mlp(Xte_t), Xte_t).item()
    print(f"{k:>3} {pca:>8.4f} {e_lin:>10.4f} {e_mlp:>8.4f}")
```

Expected output:

```text
train (1257, 64) test (540, 64) pixel range 0.0 1.0
  k      PCA  linear AE   MLP AE
  2   0.0528     0.0569   0.0366
  8   0.0245     0.0257   0.0163
```

Read it as a test of the theory. PCA is the optimum among all linear maps of rank k (the Eckart-Young theorem), so the linear autoencoder can approach it but not beat it, and the gap to PCA is only optimization noise. The MLP is not bound by that limit and does better at both sizes. At k = 2 the nonlinear model's lead is largest: two numbers carry more when they can describe a curved surface.

### Step 2: the Gaussian KL, three ways

The closed form, numerical integration of q(z) log(q(z)/p(z)), and a Monte Carlo average of log q(z) − log p(z) over 200,000 samples from q.

```python
print(f"{'mu':>5} {'sigma':>6} {'closed form':>12} {'integral':>10} {'Monte Carlo':>12}")
for mu, sigma in [(0.0, 1.0), (1.0, 0.5), (-2.0, 2.0), (0.3, 0.1)]:
    closed = gaussian_kl(torch.tensor([mu]), torch.tensor([2 * np.log(sigma)])).item()
    integral = kl_numeric_1d(mu, sigma)
    mc = kl_monte_carlo([mu], [2 * np.log(sigma)])
    print(f"{mu:>5} {sigma:>6} {closed:>12.5f} {integral:>10.5f} {mc:>12.5f}")
```

Expected output:

```text
   mu  sigma  closed form   integral  Monte Carlo
  0.0    1.0      0.00000    0.00000      0.00000
  1.0    0.5      0.81815    0.81815      0.81731
 -2.0    2.0      2.80685    2.80685      2.80993
  0.3    0.1      1.85259    1.85259      1.85140
```

The first two columns agree to the printed digits: the formula is exact. The Monte Carlo column differs in the third decimal or so, as a 200,000-sample average must; its error shrinks like 1/√n. Note the argument of `gaussian_kl` is log σ², the form the encoder will output: predicting log σ² keeps the variance positive without a constraint.

### Step 3: reparameterized against score-function gradients

Estimate d/dμ E[z²] at μ = 1 (true value 2) from 10,000 single-sample estimates of each kind.

```python
from autoencoders_vae import grad_reparam, grad_score

g_rep, g_score = grad_reparam(1.0), grad_score(1.0)
print(f"true gradient       2.000")
print(f"reparameterized     mean {g_rep.mean():.3f}   variance {g_rep.var():.2f}")
print(f"score function      mean {g_score.mean():.3f}   variance {g_score.var():.2f}")
```

Expected output:

```text
true gradient       2.000
reparameterized     mean 2.013   variance 3.98
score function      mean 1.984   variance 27.42
```

Both means sit near 2. The variance of the score-function estimate is many times larger (the sample value varies between runs because its heavy tail makes a 10,000-sample variance noisy; the exact value is 30). In a network with thousands of parameters that noise is the difference between training and not training.

### Step 4: the ELBO where everything is known

To test the bound we need a model where log p(x) and the posterior are known in closed form. Take z ~ N(0, 1) and x | z ~ N(2z + 1, 0.5²). Then x is Gaussian with mean 1 and variance 2² + 0.5² = 4.25, and the posterior p(z | x) is Gaussian too. `LinearGaussian` implements these formulas and the ELBO for any q = N(m, v). We check four things for the observation x = 2.

```python
from autoencoders_vae import LinearGaussian

model, x = LinearGaussian(a=2.0, b=1.0, s=0.5), 2.0
pm, pv = model.posterior(x)
print(f"true log p(x)                            {model.log_px(x):9.4f}")
print(f"ELBO at the exact posterior N({pm:.3f}, {pv:.4f})  {model.elbo(x, pm, pv):9.4f}")
print(f"ELBO with q = prior N(0, 1)              {model.elbo(x, 0.0, 1.0):9.4f}")
print(f"  same ELBO by Monte Carlo               {model.elbo_mc(x, 0.0, 1.0):9.4f}")
print(f"  log p(x) - ELBO                        {model.log_px(x) - model.elbo(x, 0.0, 1.0):9.4f}")
print(f"  KL(q || posterior), closed form        {model.kl_to_posterior(x, 0.0, 1.0):9.4f}")
```

Expected output:

```text
true log p(x)                              -1.7600
ELBO at the exact posterior N(0.471, 0.0588)    -1.7600
ELBO with q = prior N(0, 1)               -10.2258
  same ELBO by Monte Carlo                -10.2440
  log p(x) - ELBO                           8.4657
  KL(q || posterior), closed form           8.4657
```

The ELBO with the best possible q equals log p(x) exactly (the gap is zero), and any worse q gives a lower value. The gap for q = prior is exactly KL(q || posterior), as the identity said, and the Monte Carlo ELBO matches the closed form up to sampling error. A VAE does the same thing with a neural encoder in place of the closed-form posterior: it can only be as tight as the encoder's family lets it.

### Step 5: a tiny VAE on digits

The VAE has an encoder with one hidden layer of 64 units and two heads (μ and log σ²) for k = 8 latent dimensions, and the same decoder as the MLP autoencoder. The loss per example is `negative_elbo`: Gaussian reconstruction with fixed σ = 0.25, plus the closed-form KL. We train with Adam for 60 epochs and report the test reconstruction error computed from the mean code μ, and the **KL per latent dimension**: a dimension whose KL is near 0 is ignored by the decoder (the encoder gives it the prior).

```python
from autoencoders_vae import train_vae, kl_per_dimension, sample_prior

vae, history = train_vae(Xtr, k=8, epochs=60, sigma=0.25)
loss0, rec0, kl0 = history[0]
loss1, rec1, kl1 = history[-1]
print(f"epoch   1: -ELBO {loss0:6.2f} = recon {rec0:6.2f} + KL {kl0:5.2f}")
print(f"epoch  60: -ELBO {loss1:6.2f} = recon {rec1:6.2f} + KL {kl1:5.2f}")
with torch.no_grad():
    mu, _ = vae.encode(Xte_t)
    mse_vae = F.mse_loss(vae.dec(mu), Xte_t).item()
print(f"test per-pixel MSE from the mean code: {mse_vae:.4f}")
print("KL per latent dimension:", kl_per_dimension(vae, Xte).round(2))
```

Expected output:

```text
epoch   1: -ELBO  40.31 = recon  38.21 + KL  2.10
epoch  60: -ELBO -10.49 = recon -17.74 + KL  7.25
test per-pixel MSE from the mean code: 0.0195
KL per latent dimension: [1.3  0.42 1.33 0.82 1.16 1.02 0.   1.21]
```

The loss is negative because the pixels are continuous: a density can exceed 1, and with σ = 0.25 a good reconstruction has density far above 1. What matters is the split: reconstruction improves a lot while the KL rises, because the encoder spends information (nats) to describe the image. The KL values show how many dimensions the model uses.

### Step 6: sampling, and what the exchange rate does

To judge generated images without eyeballing them we use two crude checks. First, the distance from each image to its nearest training image: real held-out digits are close to some training digit, uniform noise is far. Second, a **judge**: a logistic regression fitted on the real training digits, whose mean confidence on an image is high when the image looks like one of the ten digits and whose predicted classes should spread over all ten if the samples are varied. We also repeat the VAE training with larger and smaller σ, which changes the weight 1/(2σ²) on squared error relative to the KL.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
nn = NearestNeighbors(n_neighbors=1).fit(Xtr)
print("judge accuracy on real test digits:", round(clf.score(Xte, yte), 3))

def judge(images):
    images = np.clip(images, 0, 1)
    proba = clf.predict_proba(images)
    dist = nn.kneighbors(images)[0].mean()
    return proba.max(1).mean(), dist, np.bincount(proba.argmax(1), minlength=10)

conf, dist, counts = judge(sample_prior(vae, 1000, seed=1))
print(f"{'images':<14} {'confidence':>10} {'nearest-train dist':>19}")
print(f"{'real test':<14} {judge(Xte)[0]:>10.2f} {judge(Xte)[1]:>19.2f}")
print(f"{'VAE samples':<14} {conf:>10.2f} {dist:>19.2f}")
noise = np.random.default_rng(0).uniform(size=(1000, 64))
print(f"{'uniform noise':<14} {judge(noise)[0]:>10.2f} {judge(noise)[1]:>19.2f}")
print("classes of the VAE samples:", counts)

print(f"{'sigma':>6} {'test MSE':>9} {'KL (nats)':>10} {'active dims':>12} {'confidence':>11}")
for sigma in (0.1, 0.25, 0.5, 1.0):
    m, h = train_vae(Xtr, k=8, epochs=60, sigma=sigma)
    with torch.no_grad():
        mu, _ = m.encode(Xte_t)
        mse = F.mse_loss(m.dec(mu), Xte_t).item()
    kl_dims = kl_per_dimension(m, Xte)
    c, _, _ = judge(sample_prior(m, 1000, seed=1))
    print(f"{sigma:>6} {mse:>9.4f} {h[-1][2]:>10.2f} {(kl_dims > 0.1).sum():>12} {c:>11.2f}")
```

Expected output:

```text
judge accuracy on real test digits: 0.97
images         confidence  nearest-train dist
real test            0.90                1.08
VAE samples          0.66                1.26
uniform noise        0.53                3.56
classes of the VAE samples: [ 98  98 112  93  83 130  95  75 139  77]
 sigma  test MSE  KL (nats)  active dims  confidence
   0.1    0.0158      17.32            8        0.64
  0.25    0.0195       7.25            7        0.66
   0.5    0.0358       2.19            4        0.60
   1.0    0.0742       0.00            0        0.29
```

Prior samples of the σ = 0.25 VAE are almost as close to the training digits as real held-out digits are (1.26 against 1.08, and 3.56 for noise), the judge is more confident on them than on noise but less than on real digits (they are blurry), and every class appears. As σ grows the model stops paying for detail: the KL falls, latent dimensions switch off, and reconstructions get worse. At the extreme the encoder ignores x altogether and outputs the prior for every image; the decoder then produces one blurry average digit. This failure is called **posterior collapse**. Small σ goes the other way: better reconstructions, paid for with a larger KL, meaning more nats of information about each image kept in the code. Choosing σ (equivalently, the weight β on the KL in a β-VAE, [Higgins et al. 2017](#references)) is the central tuning decision. Here the numbers say where the trade lies on this dataset; they would differ on another.

## Use it

PyTorch ships the same pieces. `torch.distributions.Normal` has `rsample()` (the reparameterized draw; plain `sample()` does not track gradients) and `kl_divergence` implements the closed form for pairs of distributions.

```python
from torch.distributions import Independent, Normal, kl_divergence

with torch.no_grad():
    mu, logvar = vae.encode(Xte_t[:5])
q = Independent(Normal(mu, (0.5 * logvar).exp()), 1)
p = Independent(Normal(torch.zeros_like(mu), torch.ones_like(mu)), 1)
print("library KL :", kl_divergence(q, p).numpy().round(4))
print("our KL     :", gaussian_kl(mu, logvar).numpy().round(4))

mu_g = mu.clone().requires_grad_()
z = Normal(mu_g, torch.ones_like(mu_g)).rsample()
z.pow(2).sum().backward()
print("gradient flowed through rsample:", mu_g.grad is not None and bool(mu_g.grad.abs().sum() > 0))
```

Expected output:

```text
library KL : [9.9786 7.3138 9.2509 8.6915 6.041 ]
our KL     : [9.9786 7.3138 9.2509 8.6915 6.041 ]
gradient flowed through rsample: True
```

`Independent(..., 1)` tells PyTorch the last dimension is one multivariate event, so the KL is summed over the 8 latent dimensions as ours is. For the autoencoder baseline, `sklearn.decomposition.PCA` gives the same subspace as `pca_recon_mse`; the tests check that.

## Common mistakes

- **Treating the KL as optional.** Without it (σ → 0 or the KL weight 0) the model is an autoencoder with noise: the codes drift to wherever reconstruction likes them and sampling from N(0, I) gives garbage. Check the KL per dimension; if it is large and the prior samples look wrong, the prior and the aggregate posterior have separated.
- **Predicting σ instead of log σ².** An unconstrained σ can go negative or to exactly 0, and the KL contains log σ². Output log σ² and exponentiate.
- **Sampling without the trick.** Drawing z with `torch.normal(mu, std)` inside the training loop silently cuts the gradient to the encoder (no error is raised). The encoder then never learns, and you see a flat KL. Use `mu + std * eps`.
- **Mixing up sums and means.** The ELBO is a sum over pixels and latent dimensions of per-example terms. If you average the reconstruction over pixels but sum the KL over latent dimensions, you silently change the exchange rate (as if σ were much larger) and often get posterior collapse. Pick one convention, and know which σ it implies.
- **Reading "low loss" as "good samples".** The ELBO is a bound on log p(x), not a measure of sample quality. A model can have a good bound and blurry samples, because a Gaussian decoder with fixed σ averages over plausible images. Judge samples separately, as in step 6.
- **Believing the ELBO value is comparable across σ.** The constant (D/2) log(2πσ²) and the weight on squared error both change with σ. Compare models on the same fixed metric (test MSE, a classifier judge), not on their own losses.

## Summary

- An autoencoder compresses x to a k-dimensional code and reconstructs it. A linear one learns PCA's subspace; a nonlinear one can do better at the same k but gives no way to sample.
- log p(x) = ELBO(q) + KL(q || p(z | x)), so the ELBO is a lower bound that is tight exactly when q is the true posterior.
- ELBO = E_q[log p(x | z)] − KL(q(z | x) || p(z)). With a Gaussian decoder the first term is squared error / (2σ²) plus a constant.
- For q = N(μ, σ²) and p = N(0, 1), KL = ½(μ² + σ² − 1 − log σ²) per dimension, and the dimensions add.
- Reparameterization, z = μ + σε with ε ~ N(0, I), makes sampling differentiable and gives gradient estimates with much lower variance than the score-function rule.
- σ (or β) sets the reconstruction/KL exchange rate. Too much KL weight collapses the posterior; too little leaves a latent space you cannot sample from.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Baldi, P. and Hornik, K. (1989). Neural networks and principal component analysis: learning from examples without local minima. *Neural Networks* 2(1), 53-58.
- Kingma, D. P. and Welling, M. (2014). Auto-encoding variational Bayes. ICLR 2014. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114).
- Rezende, D. J., Mohamed, S. and Wierstra, D. (2014). Stochastic backpropagation and approximate inference in deep generative models. ICML 2014. [arXiv:1401.4082](https://arxiv.org/abs/1401.4082).
- Higgins, I. et al. (2017). beta-VAE: learning basic visual concepts with a constrained variational framework. ICLR 2017.
- Burda, Y., Grosse, R. and Salakhutdinov, R. (2016). Importance weighted autoencoders. ICLR 2016. [arXiv:1509.00519](https://arxiv.org/abs/1509.00519).
- Deisenroth, M. P., Faisal, A. A. and Ong, C. S. (2020). *Mathematics for Machine Learning*, Cambridge University Press. (PCA as the best linear reconstruction; KL and Gaussian identities.)
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*, O'Reilly. (Autoencoders and VAEs chapter.)
- Rombach, R. et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR 2022. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752).
- Eckart, C. and Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika* 1, 211-218.
