# 9.8 Generative adversarial networks

> Track: **Deep** · Time: ~75 min · Prerequisites: [9.7 Autoencoders and VAEs](../07-autoencoders-and-vaes/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [8.6 Loss functions](../../08-deep-learning-core/06-loss-functions/README.md), [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md)
>
> You will be able to: derive the optimal discriminator and the Jensen-Shannon form of the GAN objective, train a GAN and a WGAN-GP on a 2-D mixture, and measure mode coverage and MMD to tell a good generator from a collapsed one.

**Origin.** Ian Goodfellow and colleagues introduced generative adversarial networks at NIPS 2014 (now called NeurIPS) ([Goodfellow et al. 2014](#references)). Arjovsky, Chintala and Bottou replaced the Jensen-Shannon divergence with the Wasserstein distance in 2017 ([Arjovsky et al. 2017](#references)), and Gulrajani et al. made that practical with a gradient penalty the same year.

## Why this matters

A VAE ([9.7](../07-autoencoders-and-vaes/README.md)) is trained with a pixel-wise reconstruction loss, and its samples tend to be blurry: averaging over plausible outputs is what a squared error rewards. A GAN replaces the hand-written loss with a learned critic that asks a single question, "does this look like the data?", so it is never rewarded for the average of two sharp images. GANs held the state of the art in image synthesis for several years (StyleGAN, [Karras et al. 2019](#references)) before diffusion models overtook them, and the adversarial loss is still used as one ingredient elsewhere, for example in the autoencoder of latent diffusion ([Rombach et al. 2022](#references)). The training is also famously unstable. Knowing the theory tells you which failures to expect and how to detect them, which matters more than any single trick.

## Intuition

Two networks play a game:

- The **generator** G takes random noise z (here a 2-D standard Gaussian) and outputs a fake sample G(z).
- The **discriminator** D takes a sample and outputs the probability that it is real.

D is trained as an ordinary binary classifier: real samples labelled 1, fakes labelled 0. G is trained to make D say "real" on its fakes. G never sees a real sample; everything it learns about the data comes through the gradient of D.

```mermaid
flowchart LR
    Z["noise z ~ N(0, I)"] --> G["generator G"]
    G --> F["fake G(z)"]
    X["real x from the data"] --> D["discriminator D"]
    F --> D
    D --> P["P(real)"]
    P -->|"BCE: real 1, fake 0"| D
    P -->|"make D say 1 on fakes"| G
```

A picture of what goes right and wrong on the toy data of this chapter, eight Gaussian blobs on a circle:

| What the generator does | What you see | What D does |
| --- | --- | --- |
| Covers all eight blobs with the right spread | samples on every blob | outputs about 0.5 everywhere, it cannot tell |
| Puts all samples on two blobs (**mode collapse**) | two dense spots | learns to reject those spots, G jumps to others |
| Spreads samples between blobs | a blurry ring | rejects the gaps, G is pushed onto the blobs |

## The idea, precisely

Let p_data be the data distribution, p_z the noise distribution and p_g the distribution of G(z) for z ~ p_z. The original GAN is the two-player game

```text
min_G max_D  V(D, G) = E_{x~p_data}[ log D(x) ] + E_{z~p_z}[ log(1 - D(G(z))) ]
```

D maximises V: it wants log D(x) large on real data and log(1 − D) large on fakes. This is exactly minus the binary cross-entropy of a classifier, so "maximise V over D" means "train D as a classifier".

### The optimal discriminator

Fix G. Write the second expectation over p_g instead of p_z (G(z) has distribution p_g by definition):

```text
V(D, G) = ∫ [ p_data(x) log D(x) + p_g(x) log(1 - D(x)) ] dx
```

D can be chosen separately at every x, so maximise the integrand pointwise. For constants a, b ≥ 0 (not both 0) the function y ↦ a log y + b log(1 − y) on (0, 1) has derivative a/y − b/(1 − y), which is zero at y = a/(a + b), and it is concave, so that is the maximum. Hence

```text
D*(x) = p_data(x) / ( p_data(x) + p_g(x) )
```

The best discriminator reports the fraction of probability at x that belongs to the data. Equivalently its logit is the log density ratio: log D*/(1 − D*) = log p_data(x) − log p_g(x). That last form is why GAN discriminators are used as density-ratio estimators.

### What the generator minimises

Plug D* back in. Let m = (p_data + p_g)/2. Then D* = p_data/(2m) and 1 − D* = p_g/(2m), so

```text
V(D*, G) = ∫ p_data log( p_data / (2m) ) + ∫ p_g log( p_g / (2m) )
         = -log 4 + KL(p_data || m) + KL(p_g || m)
         = -log 4 + 2 · JSD(p_data || p_g)
```

where JSD(p‖q) = ½ KL(p‖m) + ½ KL(q‖m) is the Jensen-Shannon divergence ([3.14](../../03-probability-and-statistics/14-information-theory/README.md)). JSD ≥ 0 with equality only when p_g = p_data, so the generator's global optimum is p_g = p_data, where D* = ½ everywhere and V = −log 4 ≈ −1.386. This is Theorem 1 of the GAN paper.

Two warnings come with the theorem. It assumes D is optimal at every step, which no finite training run achieves. And it is about the global optimum over all distributions, not about whether gradient steps on network weights reach it.

### The non-saturating generator loss

Write D = σ(ℓ) with ℓ the discriminator's logit and σ the sigmoid. Early in training fakes are easy to spot, so ℓ is very negative on them. Look at the gradient of each candidate generator loss with respect to ℓ:

| Generator loss | Formula | d loss / dℓ | when ℓ → −∞ |
| --- | --- | --- | --- |
| minimax (original) | log(1 − σ(ℓ)) | −σ(ℓ) | → 0, no signal |
| non-saturating | −log σ(ℓ) | −(1 − σ(ℓ)) | → −1, full signal |

Both push ℓ up (the gradient is negative and we minimise), and both have the same fixed point, but the minimax loss gives a vanishing gradient exactly when G is worst. The non-saturating version was proposed in the original paper and is what people mean by "the standard GAN loss".

### Why training is hard

- **Mode collapse.** Hold D fixed and ask what G should do: the generator loss is an average over its samples of a function of D(G(z)), so the best response is to put every sample at the single point where D is most convinced. G only stays spread out because D keeps punishing whatever spot G crowds into. If D lags, G collapses; if D then catches up, G hops to another mode. Exercise 5 shows a two-parameter GAN that collapses to a point mass.
- **No convergence guarantee.** Alternating gradient steps on a min-max game can circle the equilibrium instead of approaching it, the way gradient steps on f(x, y) = xy circle the saddle at 0.
- **Disjoint supports.** Real images live near a thin manifold, and so do early fakes. If the supports do not overlap, JSD(p_data‖p_g) = log 2 no matter how close they are, and a perfect discriminator exists whose gradient is zero almost everywhere ([Arjovsky and Bottou 2017](#references)).

### Practical remedies

Three families of fixes sit on top of the losses above.

- **DCGAN guidelines** ([Radford et al. 2016](#references)). Replace pooling by strided convolutions (discriminator) and fractionally strided, i.e. transposed, convolutions (generator) so both nets learn their own resampling; use no dense hidden layers; put batch norm in both nets except the generator's output layer and the discriminator's input layer; use ReLU in the generator with a tanh output, and LeakyReLU in the discriminator.
- **Show D more than one sample at a time.** A discriminator that scores samples one by one cannot see that a whole batch of fakes is nearly identical. *Minibatch discrimination* ([Salimans et al. 2016](#references)) adds features built from distances between samples in the batch; the cheaper *minibatch standard deviation* layer of [Karras et al. 2018](#references) appends one number: the standard deviation of each feature across the batch, averaged over features. A collapsed batch has a standard deviation near zero, which D can learn to reject. A related trick is *experience replay*: keep a buffer of old fakes and sometimes show D one of those instead of a fresh one, so D does not forget earlier generator outputs and G cannot cycle back to a mode D has forgotten.
- **Grow and style.** *Progressive growing* starts both nets at low resolution (4×4) and adds layers, with a fade-in, as training proceeds, so the early game is easy and stable. StyleGAN ([Karras et al. 2019](#references)) changes the generator: a *mapping network* turns the noise z into an intermediate vector w, a learned constant replaces the input, and w drives every block through **adaptive instance normalization**,

  AdaIN(x_c, w) = s_c(w) · (x_c − μ(x_c)) / σ(x_c) + b_c(w),

  where x_c is one channel (one feature map) of one sample, μ and σ are its spatial mean and standard deviation, and s_c, b_c come from a learned linear map of w. The normalisation erases the channel's own mean and scale, and the style writes new ones: w alone sets the "style" of each block. *Noise inputs* (a per-pixel Gaussian map, scaled by a learned per-channel weight, added after each convolution) supply fine stochastic detail such as hair placement without touching the global style.

### The Wasserstein GAN

The **Wasserstein-1** (earth mover's) distance is the least total "mass × distance" needed to move p_g onto p_data. Its dual form (Kantorovich-Rubinstein) is

```text
W1(p_data, p_g) = sup over 1-Lipschitz f of  E_{p_data}[ f(x) ] - E_{p_g}[ f(x) ]
```

A function f is 1-Lipschitz if |f(x) − f(y)| ≤ ‖x − y‖, which for differentiable f means ‖∇f‖ ≤ 1 everywhere.

A worked example shows why this helps. Let p_data be a point mass at 0 and p_g a point mass at θ:

| θ | JSD | KL(p_data‖p_g) | W1 |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0 |
| 0.1 | log 2 | ∞ | 0.1 |
| 5 | log 2 | ∞ | 5 |

JSD is flat at log 2 for every θ ≠ 0, so its gradient tells G nothing. W1 = |θ| shrinks smoothly as G moves toward the data.

WGAN replaces the discriminator by a **critic** f with an unbounded real output, trained to maximise E_data f − E_g f, and the generator minimises −E_z f(G(z)). The Lipschitz constraint must be enforced somehow. The original paper clipped every weight to a small box. **WGAN-GP** ([Gulrajani et al. 2017](#references)) instead adds a penalty λ·E[(‖∇f(x̂)‖ − 1)²] at random points x̂ on lines between real and fake samples, with λ = 10 in the paper. The penalty is soft: the critic can exceed slope 1 a little, which we will see.

### Judging samples

There is no likelihood to report. In 2-D you can count. Following the ring benchmark of [Metz et al. (2017)](#references), we call a sample **high quality** if it is within 3 standard deviations of a mode centre, and a mode **covered** if it gets at least 20 such samples out of 4,000. A distribution-level number is the **maximum mean discrepancy** ([Gretton et al. 2012](#references)):

```text
MMD²(P, Q) = E k(x, x') + E k(y, y') - 2 E k(x, y),   x, x' ~ P,  y, y' ~ Q
```

with k a Gaussian (RBF) kernel. MMD² is 0 when P = Q and grows as they differ. For images people use FID ([Heusel et al. 2017](#references)), the Fréchet distance between Gaussians fitted to Inception-network features of real and generated images (exercise 4).

## Build it

The code lives in [`src/gan_toy.py`](src/gan_toy.py). We import it rather than paste it, and show the key lines.

### Step 1: check the optimal discriminator on a grid

Take p_data = N(0, 1) and p_g = N(2, 0.5²), compute D* on a fine grid, and evaluate V(D*, G) by a Riemann sum.

```python
import math
import numpy as np
import torch
from gan_toy import gaussian_pdf, optimal_discriminator, gan_value, js_divergence

x = np.linspace(-8, 8, 16001)
dx = x[1] - x[0]
p_data = gaussian_pdf(x, 0.0, 1.0)
p_g = gaussian_pdf(x, 2.0, 0.5)

d_star = optimal_discriminator(p_data, p_g)
jsd = js_divergence(p_data, p_g, dx)
print(f"V(D*, G)          = {gan_value(d_star, p_data, p_g, dx):.6f}")
print(f"-log 4 + 2 * JSD  = {-math.log(4) + 2 * jsd:.6f}")
for c in [0.3, 0.5, 0.7]:
    print(f"V(D = {c}, G)      = {gan_value(np.full_like(x, c), p_data, p_g, dx):.6f}")
```

Expected output:

```text
V(D*, G)          = -0.437680
-log 4 + 2 * JSD  = -0.437680
V(D = 0.3, G)      = -1.560648
V(D = 0.5, G)      = -1.386294
V(D = 0.7, G)      = -1.560648
```

The identity V(D*, G) = −log 4 + 2·JSD holds to six decimals. Any other D does worse; the constant D = 0.5, the optimum only when p_g = p_data, gives exactly −log 4. The two constants 0.3 and 0.7 tie because both densities integrate to 1, so V = log c + log(1 − c) for a constant c.

### Step 2: the logit gradient of the two generator losses

```python
from gan_toy import g_loss_minimax, g_loss_nonsaturating

for logit in [-6.0, -2.0, 0.0, 2.0]:
    l1 = torch.tensor([logit], requires_grad=True)
    g_loss_minimax(l1).backward()
    l2 = torch.tensor([logit], requires_grad=True)
    g_loss_nonsaturating(l2).backward()
    print(f"logit {logit:5.1f}  D = {torch.sigmoid(l1).item():.4f}  "
          f"minimax grad {l1.grad.item():8.4f}  non-saturating grad {l2.grad.item():8.4f}")
```

Expected output:

```text
logit  -6.0  D = 0.0025  minimax grad  -0.0025  non-saturating grad  -0.9975
logit  -2.0  D = 0.1192  minimax grad  -0.1192  non-saturating grad  -0.8808
logit   0.0  D = 0.5000  minimax grad  -0.5000  non-saturating grad  -0.5000
logit   2.0  D = 0.8808  minimax grad  -0.8808  non-saturating grad  -0.1192
```

When the discriminator confidently rejects a fake (logit −6), the minimax loss passes back 0.0025 of a unit of gradient and the non-saturating loss passes back almost a full unit. Both losses are written with `softplus`, because log σ(ℓ) = −softplus(−ℓ) and log(1 − σ(ℓ)) = −softplus(ℓ), which stays finite for any logit where `torch.log(torch.sigmoid(l))` would give −inf.

### Step 3: train a GAN on a ring of eight Gaussians

The data are eight Gaussians with standard deviation 0.1 on a circle of radius 2. Both networks are MLPs with two hidden layers of 64 units. Each iteration does one discriminator step and one generator step with Adam (learning rate 10⁻³, β₁ = 0.5, the choice popularised by DCGAN, [Radford et al. 2016](#references)). The heart of `train_gan` is:

```python
# no-run  (excerpt of train_gan in src/gan_toy.py)
real = sample_real(batch, g)
fake = G(torch.randn(batch, z_dim, generator=g)).detach()   # no gradient into G here
ld = d_loss(D(real), D(fake))                                 # softplus(-real) + softplus(fake)
opt_d.zero_grad(); ld.backward(); opt_d.step()

lg = g_loss_nonsaturating(D(G(torch.randn(batch, z_dim, generator=g))))
opt_g.zero_grad(); lg.backward(); opt_g.step()                # only G's optimizer steps
```

The `.detach()` keeps the discriminator step from updating G. The generator step does backpropagate through D (that is how G learns), but only G's optimizer takes a step, and the stale gradients in D are cleared by `opt_d.zero_grad()` next time.

```python
from gan_toy import ring_of_gaussians, ring_centers, train_gan, sample, mode_report, mmd2_rbf

def real_sampler(n, g):
    return ring_of_gaussians(n, n_modes=8, radius=2.0, std=0.1, generator=g)

centers = ring_centers(8, 2.0)
gan = train_gan(real_sampler, steps=1500, loss="nonsaturating", seed=0)
fake = sample(gan.generator, 4000)
covered, hq, counts = mode_report(fake, centers, std=0.1)
print(f"modes covered: {covered}/8, high-quality fraction: {hq:.3f}")
print("samples per mode:", counts)
```

Expected output:

```text
modes covered: 8/8, high-quality fraction: 0.778
samples per mode: [376, 284, 433, 345, 356, 403, 442, 473]
```

Every mode is covered and about 78% of samples fall within 3σ of a centre. A perfect generator would give 8/8 and about 98.9%, the probability that a 2-D standard Gaussian lands within radius 3 (1 − e^{−4.5}). The rest of our samples sit in the gaps: G has to map one connected blob of noise onto eight separate pieces, and a continuous network cannot do that without leaving some mass on the paths between them.

### Step 4: a distribution-level score

Compare MMD² between our samples and fresh real data with MMD² between two independent real samples (the noise floor) and with a single Gaussian that has the right mean and covariance but no modes.

```python
gen = torch.Generator().manual_seed(7)
real_a = real_sampler(2000, gen)
real_b = real_sampler(2000, gen)
chol = torch.linalg.cholesky(torch.cov(real_a.T))
blob = real_a.mean(0) + torch.randn(2000, 2, generator=gen) @ chol.T   # same mean and covariance

print(f"MMD^2 real vs real    : {mmd2_rbf(real_a, real_b):.4f}")
print(f"MMD^2 GAN vs real     : {mmd2_rbf(fake[:2000], real_a):.4f}")
print(f"MMD^2 Gaussian vs real: {mmd2_rbf(blob, real_a):.4f}")
```

Expected output:

```text
MMD^2 real vs real    : 0.0017
MMD^2 GAN vs real     : 0.0331
MMD^2 Gaussian vs real: 0.1943
```

The GAN is far closer to the data than the moment-matched Gaussian, and still clearly above the noise floor, which matches the 78% high-quality figure.

### Step 5: a WGAN critic measures distance

Before training a WGAN generator, check that a gradient-penalised critic really estimates W1. For p = N(0, 1) and q = N(2, 1) the optimal transport just shifts every point by 2, so W1 = 2, and f(x) = −x is an optimal critic.

```python
from gan_toy import make_mlp, gradient_penalty

torch.manual_seed(0)
g = torch.Generator().manual_seed(0)
critic = make_mlp(1, 64, 1)
opt = torch.optim.Adam(critic.parameters(), lr=1e-3, betas=(0.5, 0.9))
for _ in range(1000):
    p = torch.randn(256, 1, generator=g)
    q = 2 + torch.randn(256, 1, generator=g)
    loss = critic(q).mean() - critic(p).mean() + 10 * gradient_penalty(critic, p, q, g)
    opt.zero_grad(); loss.backward(); opt.step()

p = torch.randn(20000, 1, generator=g)
q = 2 + torch.randn(20000, 1, generator=g)
grid = torch.linspace(-3, 5, 801)[:, None]
with torch.no_grad():
    w1_hat = (critic(p).mean() - critic(q).mean()).item()
    f = critic(grid)[:, 0]
    slope = (f[1:] - f[:-1]) / (grid[1, 0] - grid[0, 0])
print(f"critic estimate of W1: {w1_hat:.3f} (true value 2)")
print(f"largest |slope| of the critic on [-3, 5]: {slope.abs().max().item():.3f}")
```

Expected output:

```text
critic estimate of W1: 2.128 (true value 2)
largest |slope| of the critic on [-3, 5]: 1.135
```

The estimate is about 6% high, and the slope readout says why: the penalty only discourages slopes above 1, it does not forbid them, so the critic is about 1.13-Lipschitz, so it can inflate the distance by up to that factor; here it does so by about 6%. For training a generator this is harmless, because only the direction of the critic's gradient matters. One more trap: the two-sided penalty is zero for slope +1 as well as −1, and a critic that starts with the wrong sign must pass through slope 0, paying the penalty, to flip. With `make_mlp(1, 32, 1)` and the same seed it stays stuck at the wrong sign and reports about −1.4 for W1 between N(0, 1) and N(1.5, 1). A negative estimate is the symptom.

### Step 6: train a WGAN-GP generator

Same ring, same networks, five critic steps per generator step, 1,000 generator steps. We use λ = 1 here rather than the paper's 10, because on this toy it reaches good samples in fewer steps (try λ = 10 yourself).

```python
wgan = train_gan(real_sampler, steps=1000, loss="wgan-gp", n_critic=5, gp_weight=1.0, seed=0)
fake_w = sample(wgan.generator, 4000)
covered_w, hq_w, counts_w = mode_report(fake_w, centers, std=0.1)
print(f"WGAN-GP modes covered: {covered_w}/8, high-quality fraction: {hq_w:.3f}")
print(f"MMD^2 WGAN-GP vs real: {mmd2_rbf(fake_w[:2000], real_a):.4f}")
```

Expected output:

```text
WGAN-GP modes covered: 8/8, high-quality fraction: 0.576
MMD^2 WGAN-GP vs real: 0.0511
```

All modes are covered, but fewer samples are tightly on a blob and MMD² is higher than for the standard GAN. A Wasserstein critic is smooth by construction, so it pushes samples toward the modes less sharply than a classifier that can say "real" only on the blobs. On image data the main win of WGAN-GP is stability across architectures and hyperparameters, which a single toy run cannot show.

### Step 7: the DCGAN recipe, and what it costs

`dcgan_generator` and `dcgan_discriminator` in `src/gan_practice.py` follow the guidelines for 8×8 images: the generator grows a 1×1 noise map to 2×2, 4×4 and 8×8 with transposed convolutions, and the discriminator shrinks the image back to one logit with strided convolutions.

```python
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(1)   # one thread keeps trained numbers identical across machines
from gan_practice import dcgan_generator, dcgan_discriminator

G, D = dcgan_generator(z_dim=16, base=16), dcgan_discriminator(base=16)
x = torch.randn(4, 16, 1, 1)
for layer in G:
    x = layer(x)
    print(f"G {layer.__class__.__name__:<16} -> {tuple(x.shape)}")
img = x
for layer in D:
    x = layer(x)
    print(f"D {layer.__class__.__name__:<16} -> {tuple(x.shape)}")
n = lambda m: sum(p.numel() for p in m.parameters())
print("parameters  G:", n(G), " D:", n(D))
print("dense or pooling layers:", sum(isinstance(m, (nn.Linear, nn.MaxPool2d, nn.AvgPool2d)) for m in list(G) + list(D)))
print("generator output range:", f"[{img.min():.2f}, {img.max():.2f}]", "(tanh keeps it inside [-1, 1])")
```

Expected output:

```text
G ConvTranspose2d  -> (4, 32, 2, 2)
G BatchNorm2d      -> (4, 32, 2, 2)
G ReLU             -> (4, 32, 2, 2)
G ConvTranspose2d  -> (4, 16, 4, 4)
G BatchNorm2d      -> (4, 16, 4, 4)
G ReLU             -> (4, 16, 4, 4)
G ConvTranspose2d  -> (4, 1, 8, 8)
G Tanh             -> (4, 1, 8, 8)
D Conv2d           -> (4, 16, 4, 4)
D LeakyReLU        -> (4, 16, 4, 4)
D Conv2d           -> (4, 32, 2, 2)
D BatchNorm2d      -> (4, 32, 2, 2)
D LeakyReLU        -> (4, 32, 2, 2)
D Conv2d           -> (4, 1, 1, 1)
D Flatten          -> (4, 1)
parameters  G: 10593  D: 8657
dense or pooling layers: 0
generator output range: [-0.96, 0.99] (tanh keeps it inside [-1, 1])
```

After the first layer (a 2×2 kernel that turns the 1×1 noise map into 2×2) every layer changes the size by exactly a factor of two: a kernel of 4, stride 2 and padding 1 doubles a size in a transposed convolution and halves it in a convolution. There is not a single dense or pooling layer, batch norm sits everywhere except the generator's output and the discriminator's input, and the tanh keeps pixels in the range of images scaled to [−1, 1]. The generator is the larger net here only because transposed convolutions carry a full kernel per channel pair.

### Step 8: minibatch standard deviation on the ring

`MinibatchStd` appends one feature to the discriminator's last hidden layer. First check what it computes, then the claim that matters: a batch of identical samples gives zero.

```python
from gan_practice import MinibatchStd

h = torch.randn(64, 5)
out = MinibatchStd()(h)
print("shape:", tuple(h.shape), "->", tuple(out.shape))
print("new column is the same for all samples:", bool((out[:, -1] == out[0, -1]).all()))
print(f"matches mean of per-feature std: {out[0, -1].item():.4f} vs {h.std(0, unbiased=False).mean().item():.4f}")
print("a collapsed batch gives:", f"{MinibatchStd()(torch.full((64, 5), 0.3))[0, -1].item():.5f}")
```

Expected output:

```text
shape: (64, 5) -> (64, 6)
new column is the same for all samples: True
matches mean of per-feature std: 0.9567 vs 0.9567
a collapsed batch gives: 0.00010
```

Now the effect on mode coverage. To make mode collapse likely we use small networks (16 hidden units), 1,500 steps of batch 256 and eight seeds, with the non-saturating loss of Step 3. `train_ring_gan` is that GAN with two switches: `mbstd` adds the layer to D, `replay` feeds D old fakes half of the time.

```python
from gan_practice import train_ring_gan, coverage
from gan_toy import ring_of_gaussians

def real_sampler(n, g):
    return ring_of_gaussians(n, 8, 2.0, 0.1, generator=g)

print(f"{'variant':>18} {'modes covered per seed':>26} {'mean':>6} {'high-quality':>13}")
for name, kw in [("plain", {}), ("minibatch std", dict(mbstd=True)), ("replay", dict(replay=True))]:
    res = [coverage(train_ring_gan(real_sampler, steps=1500, batch=256, seed=s, **kw)[0]) for s in range(8)]
    modes = [r[0] for r in res]
    print(f"{name:>18} {str(modes):>26} {np.mean(modes):>6.2f} {np.mean([r[1] for r in res]):>13.3f}")
```

Expected output:

```text
           variant     modes covered per seed   mean  high-quality
             plain   [8, 8, 7, 8, 8, 2, 7, 7]   6.88         0.138
     minibatch std   [7, 8, 8, 8, 8, 8, 8, 8]   7.88         0.167
            replay   [4, 3, 8, 7, 2, 1, 2, 2]   3.62         0.072
```

With minibatch standard deviation the discriminator separates a collapsed batch from a spread-out one, and the mean number of modes found rises from 6.88 to 7.88 of 8 over the same eight seeds; the one seed that collapsed to 2 modes without the layer (seed 5) found all 8 with it. The effect is real but modest and the experiment is small: the plain GAN already covers all 8 modes on four of the eight seeds, so the gain comes from rescuing the bad runs, and eight seeds are too few to call the gain significant. Experience replay did **not** help here, it made things much worse (3.62 modes): with a small generator that moves fast, old fakes are stale and D spends half of its capacity on samples G no longer produces, which blunts the signal G learns from. Replay was introduced for adversarially trained image refiners with a slowly changing generator; treat it as a tool to try, not a default.

### Step 9: AdaIN and a style-based generator

First the operation itself: after AdaIN every channel of every sample has exactly the mean and standard deviation the style asks for, whatever the input had.

```python
from gan_practice import adain, StyleGenerator, NoiseInput

torch.manual_seed(0)
x = torch.randn(3, 4, 8, 8) * torch.tensor([1.0, 5.0, 0.2, 3.0]).view(1, 4, 1, 1) + torch.tensor([0.0, 10.0, -3.0, 1.0]).view(1, 4, 1, 1)
scale, bias = torch.rand(3, 4) + 0.5, torch.randn(3, 4)
y = adain(x, scale, bias)
print("input channel std (sample 0) :", np.round(x[0].std(dim=(1, 2), unbiased=False).numpy(), 2))
print("style scale (sample 0)       :", np.round(scale[0].numpy(), 2))
print("output channel std (sample 0):", np.round(y[0].std(dim=(1, 2), unbiased=False).numpy(), 2))
print("output mean equals style bias:", torch.allclose(y.mean(dim=(2, 3)), bias, atol=1e-5))
ref = nn.InstanceNorm2d(4, affine=False)(x)
print("scale 1, bias 0 equals nn.InstanceNorm2d:", torch.allclose(adain(x, torch.ones(3, 4), torch.zeros(3, 4)), ref, atol=1e-5))
```

Expected output:

```text
input channel std (sample 0) : [1.04 5.17 0.16 2.56]
style scale (sample 0)       : [0.62 0.85 1.16 0.56]
output channel std (sample 0): [0.62 0.85 1.16 0.56]
output mean equals style bias: True
scale 1, bias 0 equals nn.InstanceNorm2d: True
```

Now the style-based generator, untrained, to see which input does what. It has a mapping network (three layers), a learned 4×4 constant, two blocks of convolution, noise input and AdaIN, and an 8×8 output. We train nothing; we only look at how each input changes the image. The noise weights start at zero, so we set them to 0.1 to see their effect, and we feed `synthesize` the style vector w directly (an untrained mapping network squeezes all its outputs into a small region, which would hide the effect of the style).

```python
G = StyleGenerator(z_dim=16, style_dim=16, channels=8, size=8).eval()
for m in G.modules():
    if isinstance(m, NoiseInput):
        m.weight.data.fill_(0.1)
gen = torch.Generator().manual_seed(1)
w1, w2 = torch.randn(1, 16, generator=gen), torch.randn(1, 16, generator=gen)
noise_a = (torch.randn(1, 1, 4, 4, generator=gen), torch.randn(1, 1, 8, 8, generator=gen))
noise_b = (torch.randn(1, 1, 4, 4, generator=gen), torch.randn(1, 1, 8, 8, generator=gen))
with torch.no_grad():
    base, new_noise, new_style = G.synthesize(w1, noise_a), G.synthesize(w1, noise_b), G.synthesize(w2, noise_a)
rms = lambda a, b: (a - b).pow(2).mean().sqrt().item()
print(f"same w, different noise : RMS change {rms(base, new_noise):.3f}")
print(f"different w, same noise : RMS change {rms(base, new_style):.3f}")
print("image shape:", tuple(base.shape), "| parameters:", sum(p.numel() for p in G.parameters()))
print("blocks driven by the one style vector w:", sum(1 for m in G.modules() if m.__class__.__name__ == "AdaIN"))
```

Expected output:

```text
same w, different noise : RMS change 0.511
different w, same noise : RMS change 0.528
image shape: (1, 1, 8, 8) | parameters: 2681
blocks driven by the one style vector w: 2
```

After AdaIN the channel standard deviations are exactly the style's scales (0.62, 0.85, 1.16, 0.56) although the inputs had 1.04, 5.17, 0.16 and 2.56: the input's own statistics are gone, replaced by the style's. With scale 1 and bias 0 it is `nn.InstanceNorm2d`. In the generator both inputs change the picture, through different paths: w sets a mean and scale for every channel at both blocks (a global, coarse effect), while the noise map is added per pixel before the normalisation (a local effect). On an untrained net, with these particular settings, the two changes are of similar size (0.51 against 0.53 RMS), so the numbers confirm only that both paths are live and independent; separating coarse from fine detail is something training does. The 2,681 parameters are three 16-to-16 mapping layers (816), a 4×4×8 constant (128), two 3×3 convolutions (1,168), two vectors of per-channel noise weights (16), two AdaIN affine maps (544) and a 1×1 output convolution (9); the mapping network is the one part that does not touch a pixel.

## Use it

The chapter's pieces each have a standard counterpart. Check that they agree.

```python
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression

# 1. JSD: SciPy returns the Jensen-Shannon *distance*, the square root of the divergence.
print(f"JSD ours {jsd:.6f}  scipy {jensenshannon(p_data, p_g) ** 2:.6f}")

# 2. Optimal discriminator: for two Gaussians log D*/(1-D*) is quadratic in x,
#    so logistic regression on features (x, x^2) can represent D* exactly.
rng = np.random.default_rng(0)
xr, xf = rng.normal(0, 1, 20000), rng.normal(2, 0.5, 20000)
X = np.concatenate([xr, xf])
y = np.r_[np.ones(20000), np.zeros(20000)]
clf = LogisticRegression(C=1e6).fit(np.c_[X, X ** 2], y)
for xq in [0.0, 1.0, 1.5, 2.0]:
    exact = optimal_discriminator(gaussian_pdf(xq, 0, 1), gaussian_pdf(xq, 2, 0.5))
    fitted = clf.predict_proba([[xq, xq * xq]])[0, 1]
    print(f"x = {xq}: D* = {exact:.3f}, logistic regression = {fitted:.3f}")

# 3. W1 between the two 1-D samples of step 5.
print(f"W1 scipy {wasserstein_distance(p[:, 0].numpy(), q[:, 0].numpy()):.3f}")

# 4. Our discriminator loss is PyTorch's BCE-with-logits with labels 1 and 0.
gl = torch.Generator().manual_seed(1)
r_logit, f_logit = torch.randn(5, 1, generator=gl), torch.randn(5, 1, generator=gl)
bce = torch.nn.BCEWithLogitsLoss()
from gan_toy import d_loss
print(f"d_loss {d_loss(r_logit, f_logit).item():.6f}  BCE {(bce(r_logit, torch.ones(5, 1)) + bce(f_logit, torch.zeros(5, 1))).item():.6f}")
```

Expected output:

```text
JSD ours 0.474307  scipy 0.474307
x = 0.0: D* = 0.999, logistic regression = 0.999
x = 1.0: D* = 0.691, logistic regression = 0.691
x = 1.5: D* = 0.211, logistic regression = 0.213
x = 2.0: D* = 0.063, logistic regression = 0.063
W1 scipy 1.985
d_loss 1.098298  BCE 1.098298
```

A classifier trained on samples recovers D* to about two decimals, the critic's 2.13 sits above SciPy's sample W1 of 1.99 (the Lipschitz overshoot of step 5), and the discriminator loss is ordinary binary cross-entropy. For real image GANs you would use convolutional generators and discriminators (DCGAN-style, [9.1](../01-convolutional-networks/README.md)), spectral normalisation or a gradient penalty, and FID from a library such as `torchmetrics` or `pytorch-fid`, which need a pretrained Inception network and are not used offline here.

## Common mistakes

- **Taking `log(sigmoid(logit))`.** In float32 it returns −inf once the logit drops below about −88 (try `torch.log(torch.sigmoid(torch.tensor(-90.)))`), and gradients go NaN. Work with logits and `softplus` or `BCEWithLogitsLoss`.
- **Forgetting `.detach()` on fakes in the discriminator step**, or stepping both optimizers after one backward pass. Then each player's update leaks into the other's parameters.
- **Reading the losses as progress.** In a GAN, D's and G's losses measure who is winning the game right now, not sample quality. A falling generator loss can mean D has collapsed. Track samples and a metric (mode coverage, MMD, FID) instead.
- **Using a sigmoid on a WGAN critic or batch norm in a WGAN-GP critic.** The critic's output is a real number, and the gradient penalty is defined per sample; batch norm couples samples in a batch and the original authors recommend layer norm or none.
- **Declaring victory from one seed.** GAN outcomes vary across seeds more than most models. Report several.

## Summary

- A GAN trains a generator against a discriminator: min over G, max over D of E log D(x) + E log(1 − D(G(z))).
- For a fixed G the best discriminator is D* = p_data/(p_data + p_g); at D* the generator minimises −log 4 + 2·JSD(p_data‖p_g), which is zero exactly at p_g = p_data.
- Use the non-saturating generator loss −log D(G(z)); the minimax loss has vanishing gradient when D rejects fakes confidently.
- Mode collapse, oscillation and disjoint supports make training unstable. WGAN replaces JSD with W1, estimated by a Lipschitz critic, usually enforced with a gradient penalty.
- Evaluate samples, not losses: mode coverage and MMD on toy data, FID on images.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., Bengio, Y. (2014). Generative adversarial nets. *Advances in Neural Information Processing Systems 27*. https://arxiv.org/abs/1406.2661
- Arjovsky, M., Bottou, L. (2017). Towards principled methods for training generative adversarial networks. *ICLR 2017*. https://arxiv.org/abs/1701.04862
- Arjovsky, M., Chintala, S., Bottou, L. (2017). Wasserstein generative adversarial networks. *ICML 2017*, PMLR 70, 214–223. https://arxiv.org/abs/1701.07875
- Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., Courville, A. (2017). Improved training of Wasserstein GANs. *NeurIPS 2017*. https://arxiv.org/abs/1704.00028
- Metz, L., Poole, B., Pfau, D., Sohl-Dickstein, J. (2017). Unrolled generative adversarial networks. *ICLR 2017*. https://arxiv.org/abs/1611.02163
- Radford, A., Metz, L., Chintala, S. (2016). Unsupervised representation learning with deep convolutional generative adversarial networks. *ICLR 2016*. https://arxiv.org/abs/1511.06434
- Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., Chen, X. (2016). Improved techniques for training GANs. *NeurIPS 2016*. https://arxiv.org/abs/1606.03498
- Karras, T., Aila, T., Laine, S., Lehtinen, J. (2018). Progressive growing of GANs for improved quality, stability, and variation. *ICLR 2018*. https://arxiv.org/abs/1710.10196
- Shrivastava, A., Pfister, T., Tuzel, O., Susskind, J., Wang, W., Webb, R. (2017). Learning from simulated and unsupervised images through adversarial training. *CVPR 2017*. https://arxiv.org/abs/1612.07828
- Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., Hochreiter, S. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *NeurIPS 2017*. https://arxiv.org/abs/1706.08500
- Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., Smola, A. (2012). A kernel two-sample test. *Journal of Machine Learning Research*, 13, 723–773.
- Karras, T., Laine, S., Aila, T. (2019). A style-based generator architecture for generative adversarial networks. *CVPR 2019*. https://arxiv.org/abs/1812.04948
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. *CVPR 2022*. https://arxiv.org/abs/2112.10752
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 18, "Autoencoders, GANs, and Diffusion Models".
