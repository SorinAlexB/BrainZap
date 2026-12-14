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

### Autoencoder variants

Several tricks change what an autoencoder is forced to learn. **Tied weights** set the decoder weight to the transpose of the encoder weight, W_dec = W_encᵀ: one matrix used twice, about half the parameters, and a regularizer. **Greedy layer-wise training** builds a deep encoder one layer at a time: train a 64 → 32 → 64 autoencoder, freeze it, train a 32 → 16 → 32 autoencoder on its codes, and stack the encoders; it was the way to train deep networks before good initialization and normalization ([Hinton and Salakhutdinov 2006](#references)), and unsupervised pretraining on plentiful unlabeled data followed by fine-tuning on few labels is the idea behind much of modern representation learning ([9.6](../06-embeddings-and-representation-learning/README.md)). A **convolutional autoencoder** uses Conv2d with stride 2 to downsample, where each layer's output length is ⌊(n + 2p − k)/s⌋ + 1, and ConvTranspose2d to upsample, with output length (n − 1)s − 2p + k + output_padding. A **denoising autoencoder** ([Vincent et al. 2008](#references)) corrupts the input (Gaussian noise, or dropping pixels) and is trained to reconstruct the *clean* image, so it cannot learn the identity and must learn what digits look like. A **sparse autoencoder** uses more hidden units than inputs but penalizes activity: with sigmoid units and target mean activation ρ, the penalty Σ_j KL(ρ ‖ ρ̂_j) = Σ_j [ρ log(ρ/ρ̂_j) + (1 − ρ) log((1 − ρ)/(1 − ρ̂_j))], where ρ̂_j is unit j's mean activation over the batch, pushes ρ̂_j towards ρ. The same idea with an ℓ1 penalty on the hidden units is used to find features inside language models ([16.4](../../16-safety-ethics-law/04-mechanistic-interpretability/README.md)).

### Discrete latent variables

Some data are naturally discrete (words, choices), and discrete codes are also convenient: a sequence of integers can be modelled by a Transformer. The difficulty is that sampling a category is not differentiable. The **Gumbel-max trick**: adding independent Gumbel noise g_k = −log(−log u_k), u_k ~ U(0, 1), to the logits and taking the argmax gives a sample from softmax(logits). Replacing the argmax by a softmax with temperature τ, y = softmax((logits + g)/τ), gives the differentiable **Gumbel-softmax** (concrete) relaxation: as τ → 0 it approaches a one-hot sample, as τ grows it flattens. The **straight-through estimator** uses the hard one-hot in the forward pass and the gradient of the soft sample in the backward pass: y_hard = one_hot + (y − sg(y)). A **VQ-VAE** ([van den Oord et al. 2017](#references)) avoids sampling: an encoder outputs vectors z, each is replaced by the nearest of K learned codebook vectors e_k, and the decoder works from the e's. The argmin is not differentiable either, so the gradient is copied straight through: q = z + sg(e − z), whose value is e and whose gradient with respect to z is the identity. Two extra loss terms train the codebook and the encoder: ‖sg(z) − e‖² moves the code to the encoder outputs assigned to it, and β‖z − sg(e)‖² (commitment, β = 0.25) keeps the encoder output close to its code. An image becomes a short grid of integers, which a Transformer ([9.5](../05-transformer-from-scratch/README.md)) can model one token at a time: the idea behind the original DALL-E and many latent image and audio models.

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

### Step 7: tied weights, denoising, convolutions and sparsity

All in `ae_variants.py`. First tied against untied weights (64 → 32 ReLU units → 64), by parameter count and test MSE, with a check that the tied decoder really uses the encoder's matrix; then a denoising autoencoder against a plain one, tested on corrupted test images (Gaussian noise σ = 0.3, or 30% of pixels dropped); then the shape arithmetic of a convolutional autoencoder; and last a sparse autoencoder with ρ = 0.05.

```python
from ae_variants import (TiedAutoencoder, fit_reconstruction, n_params, ConvAutoencoder, fit_conv, conv_out,
                         conv_transpose_out, gaussian_noise, dropout_noise, SparseAutoencoder, sparse_loss)

mse = lambda model, X: F.mse_loss(model(torch.as_tensor(X)), torch.as_tensor(X)).item()
for tied in (False, True):
    ae = fit_reconstruction(TiedAutoencoder(64, 32, tied=tied), Xtr)
    print(f"{'tied  ' if tied else 'untied'}: {n_params(ae):>5} parameters, test MSE {mse(ae, Xte):.4f}")
tied_ae = ae
print("tied decoder is the encoder matrix transposed:",
      torch.allclose(tied_ae.decode(torch.eye(32)) - tied_ae.dec_bias, tied_ae.enc.weight), "| one weight Parameter:",
      sum(p.dim() == 2 for p in tied_ae.parameters()) == 1)

plain = fit_reconstruction(TiedAutoencoder(64, 32, tied=False), Xtr)
print(f"{'':>26} {'clean test':>10} {'Gaussian noise':>15} {'dropped pixels':>15}")
noisy = {"Gaussian noise": gaussian_noise(torch.as_tensor(Xte), torch.Generator().manual_seed(5)),
         "dropped pixels": dropout_noise(torch.as_tensor(Xte), torch.Generator().manual_seed(5))}
rows = {"plain autoencoder": plain,
        "denoising (Gaussian)": fit_reconstruction(TiedAutoencoder(64, 32, tied=False), Xtr, corrupt=gaussian_noise),
        "denoising (dropout)": fit_reconstruction(TiedAutoencoder(64, 32, tied=False), Xtr, corrupt=dropout_noise)}
print(f"{'input itself':>26} {0.0:>10.4f} " + " ".join(f"{F.mse_loss(v, torch.as_tensor(Xte)).item():>15.4f}" for v in noisy.values()))
for name, m in rows.items():
    with torch.no_grad():
        errs = [F.mse_loss(m(v), torch.as_tensor(Xte)).item() for v in noisy.values()]
    print(f"{name:>26} {mse(m, Xte):>10.4f} " + " ".join(f"{e:>15.4f}" for e in errs))
```

Expected output:

```text
untied:  4192 parameters, test MSE 0.0050
tied  :  2144 parameters, test MSE 0.0031
tied decoder is the encoder matrix transposed: True | one weight Parameter: True
                           clean test  Gaussian noise  dropped pixels
              input itself     0.0000          0.0901          0.0682
         plain autoencoder     0.0073          0.0396          0.0501
      denoising (Gaussian)     0.0134          0.0244          0.0373
       denoising (dropout)     0.0197          0.0825          0.0271
```

The tied model has half the parameters and, here, even a lower error (a regularizer helps a model this over-parameterized). Corruption is the point of the denoising models: on the kind of noise they were trained on they cut the error to 54 to 62% of the plain model's (0.0244 against 0.0396 for Gaussian noise, 0.0271 against 0.0501 for dropped pixels), and they pay for it on clean inputs, where the plain model is better. A model trained against one corruption does not transfer to the other (the dropout-trained one is worse than plain on Gaussian noise). Now the shapes of the convolutional autoencoder, computed by the formulas and read off the model, and its size:

```python
size = 8
for name, (k, s, p, op) in {"conv 1": (3, 2, 1, None), "conv 2": (3, 2, 1, None), "transposed 1": (3, 2, 1, 1), "transposed 2": (3, 2, 1, 1)}.items():
    new = conv_out(size, k, s, p) if op is None else conv_transpose_out(size, k, s, p, op)
    print(f"{name:>12}: {size} -> {new}")
    size = new
cae = fit_conv(ConvAutoencoder(), Xtr)
Xte_img = torch.as_tensor(Xte).view(-1, 1, 8, 8)
with torch.no_grad():
    print("code shape", tuple(cae.enc(Xte_img[:1]).shape), "= 64 numbers | parameters", n_params(cae),
          "| test MSE", f"{F.mse_loss(cae(Xte_img), Xte_img).item():.4f}")

for weight in (0.0, 0.1):
    sp = SparseAutoencoder(64, 64)
    fit_reconstruction(sp, Xtr, forward=lambda m, xin, x: sparse_loss(m, xin, x, rho=0.05, weight=weight))
    with torch.no_grad():
        act = sp.activations(torch.as_tensor(Xte))
    print(f"sparsity weight {weight}: test MSE {mse(sp, Xte):.4f}, mean activation {act.mean():.3f}, "
          f"units with mean activation > 0.2: {int((act.mean(0) > 0.2).sum())} of 64")
```

Expected output:

```text
      conv 1: 8 -> 4
      conv 2: 4 -> 2
transposed 1: 2 -> 4
transposed 2: 4 -> 8
code shape (1, 16, 2, 2) = 64 numbers | parameters 2481 | test MSE 0.0068
sparsity weight 0.0: test MSE 0.0023, mean activation 0.513, units with mean activation > 0.2: 64 of 64
sparsity weight 0.1: test MSE 0.0347, mean activation 0.053, units with mean activation > 0.2: 0 of 64
```

The two conv layers shrink 8 × 8 to 2 × 2 with 16 channels (64 numbers, the same size as the input, so this is a wide code rather than a compressed one); the transposed layers undo the shape exactly. The sparse penalty pulls the mean activation from about 0.5 to the target 0.05, at the price of a higher reconstruction error. Sparsity is a different bottleneck from a narrow code: many units, few active at once.

### Step 8: greedy layer-wise training and unsupervised pretraining

`greedy_stack` follows the layer-wise recipe for layer sizes 64 → 128 → 64 → 32: train the autoencoder 64 → 128 → 64, freeze it and encode the data, train 128 → 64 → 128 on those codes, then 64 → 32 → 64, and stack the three encoders. All of it uses the 1,257 unlabeled training images. We then fine-tune the stacked encoder plus a linear head on only 50 labels (5 per class), against the same architecture trained from random initialization on the same 50 labels, over three random label subsets:

```python
import copy
from ae_variants import greedy_stack, train_classifier, accuracy, labelled_subset
from torch import nn

sizes = (64, 128, 64, 32)
scores = {"pretrained": [], "from scratch": []}
for seed in range(3):
    idx = labelled_subset(ytr, 5, seed)
    stack = greedy_stack(Xtr, sizes=sizes, epochs=100, seed=seed)
    scores["pretrained"].append(accuracy(train_classifier(stack, Xtr[idx], ytr[idx], lr=3e-3, seed=seed), Xte, yte))
    torch.manual_seed(seed)
    scratch = nn.Sequential(*[l for a, b in zip(sizes[:-1], sizes[1:]) for l in (nn.Linear(a, b), nn.ReLU())])
    scores["from scratch"].append(accuracy(train_classifier(scratch, Xtr[idx], ytr[idx], lr=3e-3, seed=seed), Xte, yte))
for name, s in scores.items():
    print(f"{name:>13}: test accuracy per subset {np.round(s, 3)}, mean {np.mean(s):.3f}")
```

Expected output:

```text
   pretrained: test accuracy per subset [0.806 0.778 0.781], mean 0.788
 from scratch: test accuracy per subset [0.759 0.778 0.783], mean 0.773
```

The pretrained network is ahead by about 1.5 points, which is inside the spread between label subsets (several points): on this dataset unsupervised pretraining gives **no reliable gain** at 50 labels. We tried other learning rates, weight decays and depths; none gave a consistent win. The reason is that the digits are small, clean and already almost linearly separable in pixel space, so there is little for a pixel-reconstruction objective to add; pretraining shines when raw inputs are high-dimensional and unlabeled data far outnumber labels, as with the language-model and self-supervised pretraining of [9.6](../06-embeddings-and-representation-learning/README.md) and [Part 12](../../12-llms/01-language-modeling/README.md).

### Step 9: anomaly detection by reconstruction error

Train a model only on "normal" data, then call an input anomalous if it is reconstructed badly. Here the normal class is one digit (we average over each of the ten digits in turn): the models see 70% of that class (about 125 images); the test set is the remaining 30% of the class plus 100 random images of the other nine digits, so it is about two thirds anomalies. We compare an autoencoder with an 8-unit code, PCA with 8 components (score = squared distance to the principal subspace) and an isolation forest ([6.17](../../06-classical-ml/17-anomaly-detection/README.md)), by ROC-AUC and average precision (anomalies are the positive class), averaged over the ten choices of normal class:

```python
from ae_anomaly import compare_detectors, threshold_from_training, pca_fit, pca_scores, pca_scores_by_reconstruction, one_class_split

results = {}
for normal in range(10):
    r, *_ = compare_detectors(normal, seed=0)
    for name, v in r.items():
        results.setdefault(name, []).append(v)
print(f"{'detector':>17} {'ROC-AUC':>8} {'avg precision':>14}")
for name, v in results.items():
    print(f"{name:>17} {np.mean([a for a, _ in v]):>8.3f} {np.mean([b for _, b in v]):>14.3f}")

r, scores, train_scores, y_te = compare_detectors(3, seed=0)
th = threshold_from_training(train_scores["autoencoder"], 95)
flagged = scores["autoencoder"] > th
print(f"normal digit 3, threshold = 95th percentile of the training scores = {th:.3f}: "
      f"{flagged[y_te == 0].mean():.1%} of held-out normal images flagged, {flagged[y_te == 1].mean():.1%} of anomalies caught")
X_tr3, X_te3, _ = one_class_split(3, 0)
mean, V = pca_fit(X_tr3, 8)
print("PCA score equals the squared reconstruction error:", np.allclose(pca_scores(X_te3, mean, V), pca_scores_by_reconstruction(X_te3, mean, V)))
```

Expected output:

```text
         detector  ROC-AUC  avg precision
      autoencoder    0.986          0.992
              PCA    0.996          0.998
 isolation forest    0.980          0.990
normal digit 3, threshold = 95th percentile of the training scores = 3.117: 12.7% of held-out normal images flagged, 93.0% of anomalies caught
PCA score equals the squared reconstruction error: True
```

All three detectors are excellent on this easy problem, and the simplest wins: PCA is at least as good as the autoencoder, which is expected because the autoencoder (trained on about 125 images) is a more flexible model fitted to very little data. Use a nonlinear autoencoder when the normal data lie on a curved surface that a linear subspace misses and there are enough examples to fit it. The threshold rule needs no anomalies at all: a score above the 95th percentile of the normal training scores is flagged, which flags about 5% of the normal *training* images by construction; held-out normal images are reconstructed a little worse than the ones the model was fitted to, so more of them are flagged (12.7% here). Choose the percentile on a held-out normal set if the false-alarm rate matters.

### Step 10: sampling discrete variables

`gumbel_max` samples categories as argmax(logits + Gumbel noise). We check against the softmax probabilities with a chi-square test on 100,000 draws, then look at the Gumbel-softmax relaxation at different temperatures and at the straight-through gradient:

```python
from scipy.stats import chisquare
from discrete_latents import gumbel_max, gumbel_softmax

probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
gen = torch.Generator().manual_seed(0)
draws = gumbel_max(torch.log(probs).expand(100_000, 4), gen)
counts = np.bincount(draws.numpy(), minlength=4)
stat, pval = chisquare(counts, np.array([0.1, 0.2, 0.3, 0.4]) * 100_000)
print("counts:", counts.tolist(), "| expected:", (probs * 100_000).int().tolist(), f"| chi-square p-value {pval:.2f}")

logits = torch.log(probs)
for tau in (5.0, 1.0, 0.1):
    ys = gumbel_softmax(logits.expand(5000, 4), tau, gen=gen)
    print(f"tau {tau:>4}: mean of the sample {np.round(ys.mean(0).numpy(), 3)}, mean max entry {ys.max(1).values.mean():.3f}")

logits = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)
y_hard = gumbel_softmax(logits, tau=1.0, hard=True, gen=torch.Generator().manual_seed(3))
weights = torch.tensor([[1.0, 2.0, 3.0]])
(y_hard * weights).sum().backward()
soft = torch.Generator().manual_seed(3)
l2 = logits.detach().clone().requires_grad_(True)
(gumbel_softmax(l2, tau=1.0, gen=soft) * weights).sum().backward()
print("hard sample:", y_hard.detach().tolist(), "| gradient with straight-through equals the soft sample's gradient:",
      bool(torch.allclose(logits.grad, l2.grad)))
```

Expected output:

```text
counts: [9904, 20131, 30076, 39889] | expected: [10000, 20000, 30000, 40000] | chi-square p-value 0.52
tau  5.0: mean of the sample [0.213 0.245 0.262 0.28 ], mean max entry 0.331
tau  1.0: mean of the sample [0.134 0.221 0.291 0.354], mean max entry 0.613
tau  0.1: mean of the sample [0.106 0.202 0.302 0.39 ], mean max entry 0.953
hard sample: [[1.0, 0.0, 0.0]] | gradient with straight-through equals the soft sample's gradient: True
```

The frequencies match the probabilities (p-value well above 0.05). As τ grows the relaxed sample flattens (each entry tends to 1/4, the largest entry shrinks); as τ falls it approaches a one-hot vector whose mean is the probability vector. The straight-through sample is exactly one-hot, but its gradient is the soft sample's, which makes discrete choices trainable at the cost of a biased gradient estimate.

### Step 11: a tiny VQ-VAE

Each digit is cut into its four 4 × 4 quadrants, and each quadrant becomes one token: an encoder maps it to an 8-dimensional vector, which is replaced by the nearest of K codebook vectors, and the decoder reconstructs the quadrant from the code. First the quantization on a toy codebook, including the straight-through gradient, then the trained VQ-VAE for three codebook sizes:

```python
from discrete_latents import VectorQuantizer, train_vqvae, codebook_usage

vq = VectorQuantizer(4, 2)
vq.codebook.weight.data = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
z = torch.tensor([[0.1, 0.2], [0.9, 0.1], [0.4, 0.9], [2.0, 2.0]], requires_grad=True)
q, loss, idx = vq(z)
print("nearest codes:", idx.tolist(), "| quantized values:", q.detach().tolist())
q.sum().backward()
print("straight-through gradient w.r.t. z:", z.grad.tolist(), "(the identity: all ones)")
print(f"codebook + commitment loss {loss.item():.4f} = (1 + 0.25) * mean squared distance to the assigned codes")

print(f"{'codes K':>12} {'test MSE':>9} {'codes used':>11} {'perplexity':>11}")
for K, reset in [(4, True), (16, True), (64, False), (64, True)]:
    model = train_vqvae(Xtr, n_codes=K, dead_code_reset=reset)
    with torch.no_grad():
        x = torch.as_tensor(Xte)
        mse_vq = F.mse_loss(model(x)[0], x).item()
    used, perplexity, _ = codebook_usage(model, Xte)
    print(f"{str(K) + ('' if reset else ' no reset'):>12} {mse_vq:>9.4f} {used:>11} {perplexity:>11.1f}")
```

Expected output:

```text
nearest codes: [0, 1, 2, 3] | quantized values: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
straight-through gradient w.r.t. z: [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]] (the identity: all ones)
codebook + commitment loss 0.3500 = (1 + 0.25) * mean squared distance to the assigned codes
     codes K  test MSE  codes used  perplexity
           4    0.0697           4         3.3
          16    0.0362          16        15.1
 64 no reset    0.0224          53        47.7
          64    0.0206          64        59.4
```

More codes mean a finer description of each quadrant and a lower reconstruction error: K = 4 gives a blocky image, K = 64 a close copy. All codes are in use (perplexity, the effective number of codes, is near K), which required a fix: codes that go unused are *reset* to current encoder outputs during training. Without it (the "64 no reset" row), only part of the 64 codes are used. This is the usual failure of VQ-VAEs, the **codebook collapse**. The image is now four integers, and a Transformer can model "what token comes next" exactly as it models words.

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
- Hinton, G. E. and Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science* 313, 504-507.
- Vincent, P. et al. (2008). Extracting and composing robust features with denoising autoencoders. ICML 2008.
- Ng, A. (2011). Sparse autoencoder. CS294A lecture notes, Stanford.
- Jang, E., Gu, S. and Poole, B. (2017). Categorical reparameterization with Gumbel-softmax. ICLR 2017. [arXiv:1611.01144](https://arxiv.org/abs/1611.01144).
- Maddison, C. J., Mnih, A. and Teh, Y. W. (2017). The Concrete distribution. ICLR 2017. [arXiv:1611.00712](https://arxiv.org/abs/1611.00712).
- van den Oord, A., Vinyals, O. and Kavukcuoglu, K. (2017). Neural discrete representation learning. NeurIPS 2017. [arXiv:1711.00937](https://arxiv.org/abs/1711.00937).
- Eckart, C. and Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika* 1, 211-218.
