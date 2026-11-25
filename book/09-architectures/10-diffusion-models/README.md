# 9.10 Diffusion models

> Track: **Core** · Time: ~90 min · Prerequisites: [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [9.7 Autoencoders and VAEs](../07-autoencoders-and-vaes/README.md)
>
> You will be able to: derive and verify the closed form of the DDPM forward process, train a noise-prediction network on 2-D data, sample from it with DDPM and DDIM, and test a sampler against the exact optimal denoiser for Gaussian data.

**Origin.** Sohl-Dickstein and colleagues introduced diffusion probabilistic models in 2015, borrowing ideas from non-equilibrium statistical physics ([Sohl-Dickstein et al. 2015](#references)). Ho, Jain and Abbeel's denoising diffusion probabilistic models (DDPM) made them competitive for images in 2020 ([Ho et al. 2020](#references)), and Song et al. unified them with score-based models through stochastic differential equations in 2021 ([Song et al. 2021](#references)).

## Why this matters

Most image, video and audio generators you have heard of since 2022 are diffusion models or close relatives, usually running in the latent space of an autoencoder ([Rombach et al. 2022](#references)). Compared with GANs ([9.8](../08-gans/README.md)) they train with a plain regression loss, they cover all the modes of the data, and their quality scales smoothly with compute. The price is slow sampling: a network evaluation per step, over tens to thousands of steps. Knowing the mechanics lets you read the literature, choose a sampler, and debug a model whose samples come out as noise, which almost always means a mismatch between the training and sampling formulas.

## Intuition

Take a data point and add a little Gaussian noise. Then a little more, and more, until after T steps nothing of the data is left and you hold a sample of pure Gaussian noise. This is the **forward process**. It needs no learning.

Now run the film backwards. Each backward step removes a little noise. If we had a network that, given a noisy point and the noise level, could guess which noise was added, we could start from pure noise and walk back to something that looks like data. This is the **reverse process**, and it is the only learned part.

```mermaid
flowchart LR
    X0["x_0: data"] -->|"add noise"| X1["x_1"] -->|"add noise"| D["..."] -->|"add noise"| XT["x_T: pure noise"]
    XT -.->|"denoise (learned)"| D2["..."] -.->|"denoise"| X1b["x_1"] -.->|"denoise"| X0b["x_0: a new sample"]
```

Why is this easier than a GAN or a flow? Each reverse step only has to undo a tiny amount of noise, and for small steps the reverse of a Gaussian step is itself close to Gaussian. So the hard problem "map noise to data" is broken into T easy problems "denoise a little", all solved by one network that is told which step it is on.

A toy number makes it concrete. With Ho et al.'s schedule, after 100 of 1,000 steps a data point keeps about 95% of its scale and has noise with standard deviation 0.32 added; after 500 steps, 28% and 0.96; after 1,000 steps, 0.6% and 1.00.

## The idea, precisely

### Forward process

Choose a **noise schedule** β_1, …, β_T, small numbers in (0, 1). Ho et al. used T = 1000 and β rising linearly from 10⁻⁴ to 0.02. Each forward step is

```text
q(x_t | x_{t-1}) = N( sqrt(1 - β_t) · x_{t-1},  β_t · I )
```

The scaling by sqrt(1 − β_t) keeps the variance from growing: if x_{t−1} has unit variance, so does x_t, since (1 − β_t) + β_t = 1.

Define α_t = 1 − β_t and ᾱ_t = α_1 α_2 ⋯ α_t. Then you can jump straight to any step:

```text
q(x_t | x_0) = N( sqrt(ᾱ_t) · x_0,  (1 - ᾱ_t) · I ),   i.e.   x_t = sqrt(ᾱ_t) x_0 + sqrt(1 - ᾱ_t) ε,  ε ~ N(0, I)
```

Proof by induction. It holds for t = 1. If x_{t−1} = sqrt(ᾱ_{t−1}) x_0 + sqrt(1 − ᾱ_{t−1}) ε′, then x_t = sqrt(α_t) x_{t−1} + sqrt(1 − α_t) ε″ = sqrt(ᾱ_t) x_0 + [sqrt(α_t(1 − ᾱ_{t−1})) ε′ + sqrt(1 − α_t) ε″]. The bracket is a sum of two independent zero-mean Gaussians, so it is Gaussian with variance α_t − ᾱ_t + 1 − α_t = 1 − ᾱ_t. Step 1 of Build it checks this by simulation.

This closed form is what makes training cheap: to get a training example at step t you never run the chain, you draw one ε.

### Reverse process and the loss

The model is a chain running backwards, p_θ(x_{t−1} | x_t) = N(μ_θ(x_t, t), σ_t² I), started at x_T ~ N(0, I). It is trained, like a VAE, by maximising a lower bound on log p_θ(x_0). After rearranging, the bound is a sum of KL divergences between the model's step and the **forward posterior**, which is a Gaussian we can write down (Bayes' rule on two Gaussians):

```text
q(x_{t-1} | x_t, x_0) = N( μ̃_t, β̃_t I )
μ̃_t = sqrt(ᾱ_{t-1}) β_t / (1 - ᾱ_t) · x_0  +  sqrt(α_t) (1 - ᾱ_{t-1}) / (1 - ᾱ_t) · x_t
β̃_t = (1 - ᾱ_{t-1}) / (1 - ᾱ_t) · β_t
```

The KL between two Gaussians with the same variance σ_t² is ‖μ̃_t − μ_θ‖² / (2σ_t²), so the model must predict μ̃_t. Substitute x_0 = (x_t − sqrt(1 − ᾱ_t) ε)/sqrt(ᾱ_t) into μ̃_t; after simplifying,

```text
μ̃_t = ( x_t - β_t / sqrt(1 - ᾱ_t) · ε ) / sqrt(α_t)
```

Everything here is known at step t except ε, the noise that was added. So parameterise the network to predict the noise, ε_θ(x_t, t), and set μ_θ = (x_t − β_t/sqrt(1 − ᾱ_t) · ε_θ)/sqrt(α_t). Each KL term becomes a weighted ‖ε − ε_θ‖². Ho et al. found that dropping the weights works better for sample quality, which gives the **simple loss**:

```text
L_simple = E_{x_0, t ~ Uniform{1..T}, ε ~ N(0, I)} ‖ ε - ε_θ( sqrt(ᾱ_t) x_0 + sqrt(1 - ᾱ_t) ε,  t ) ‖²
```

Training is regression. Sampling (**ancestral sampling**) is: draw x_T ~ N(0, I), then for t = T, …, 1

```text
x_{t-1} = ( x_t - β_t / sqrt(1 - ᾱ_t) · ε_θ(x_t, t) ) / sqrt(α_t) + σ_t z,    z ~ N(0, I) (z = 0 at t = 1)
```

with σ_t² = β_t or β̃_t; Ho et al. report similar results for both. We use β_t.

### What the network learns: the score

The best possible noise predictor under squared error is the conditional mean ε*(x_t, t) = E[ε | x_t]. A short calculation (Tweedie's formula) shows

```text
E[ ε | x_t ] = - sqrt(1 - ᾱ_t) · ∇_x log p_t(x_t)
```

where p_t is the density of x_t. ∇ log p is called the **score**: it points toward regions of higher density. So a trained ε-network is a scaled estimate of the score of the noisy data at every noise level, and sampling follows the score uphill while injecting noise. This links DDPM to the **score-based** models of Song and Ermon (2019). [Song et al. (2021)](#references) showed that as the steps become infinitely many, the forward process becomes a stochastic differential equation, and that there is a deterministic ODE, the **probability flow ODE**, whose solutions have the same marginals p_t. Flow matching ([9.11](../11-flow-matching/README.md)) starts from that ODE.

For Gaussian data x_0 ~ N(μ, Σ) we can compute ε* exactly. Then x_t ~ N(sqrt(ᾱ_t) μ, ᾱ_t Σ + (1 − ᾱ_t) I), and since (ε, x_t) is jointly Gaussian with Cov(ε, x_t) = sqrt(1 − ᾱ_t) I,

```text
ε*(x_t, t) = sqrt(1 - ᾱ_t) · ( ᾱ_t Σ + (1 - ᾱ_t) I )⁻¹ · ( x_t - sqrt(ᾱ_t) μ )
```

That gives a test of the sampler with no training at all: plug ε* into ancestral sampling and the samples should have mean μ and covariance Σ (Step 2).

### Faster sampling and guidance

- **DDIM** ([Song, Meng and Ermon 2021](#references)) uses the same trained network but a deterministic update: estimate x̂_0 = (x_t − sqrt(1 − ᾱ_t) ε_θ)/sqrt(ᾱ_t), then jump to an earlier step s with x_s = sqrt(ᾱ_s) x̂_0 + sqrt(1 − ᾱ_s) ε_θ. Steps can be skipped, so 50 steps instead of 1,000 is common.
- **Noise schedules.** The linear schedule destroys information quickly at low resolution. Nichol and Dhariwal's **cosine schedule** sets ᾱ_t = cos²(((t/T) + s)/(1 + s) · π/2)/cos²(s/(1 + s) · π/2) with s = 0.008 ([Nichol and Dhariwal 2021](#references)), so the signal fades more gently.
- **Conditioning and guidance.** Give the network a label or text embedding c as an extra input. **Classifier-free guidance** ([Ho and Salimans 2022](#references)) trains with c sometimes dropped and samples with ε̂ = (1 + w) ε_θ(x_t, t, c) − w ε_θ(x_t, t), trading diversity for fidelity to c as w grows.
- **Architecture.** For images ε_θ is a U-Net or a Transformer, and in latent diffusion it runs on a compressed latent rather than pixels. In 2-D, an MLP is enough.

## Build it

The code is in [`src/ddpm_toy.py`](src/ddpm_toy.py). Arrays of the schedule have a dummy entry at index 0, so `alpha_bars[t]` is ᾱ_t for t = 1..T.

### Step 1: verify the closed form by simulation

Fix one data point x_0 = (1.5, −0.5), run the one-step-at-a-time chain 20,000 times, and compare the empirical mean and variance at several t with sqrt(ᾱ_t)·x_0 and 1 − ᾱ_t.

```python
import math
import numpy as np
import torch
from ddpm_toy import linear_schedule, cosine_schedule, forward_chain, q_sample

torch.set_num_threads(1)
sched_lin = linear_schedule(T=1000)
x0 = torch.tensor([1.5, -0.5], dtype=torch.float64).repeat(20_000, 1)
chain = forward_chain(x0, sched_lin, keep=[10, 100, 500, 1000], generator=torch.Generator().manual_seed(0))

print(" t   alpha_bar   mean (sim)        mean (formula)    var (sim)  var (formula)")
for t, xt in chain.items():
    ab = sched_lin.alpha_bars[t].item()
    m_sim, v_sim = xt.mean(0).numpy(), xt.var(0).mean().item()
    m_th = math.sqrt(ab) * np.array([1.5, -0.5])
    print(f"{t:4d}  {ab:.5f}  {np.round(m_sim, 3)}  {np.round(m_th, 3)}  {v_sim:.4f}     {1 - ab:.4f}")
```

Expected output:

```text
 t   alpha_bar   mean (sim)        mean (formula)    var (sim)  var (formula)
  10  0.99811  [ 1.499 -0.5  ]  [ 1.499 -0.5  ]  0.0019     0.0019
 100  0.89702  [ 1.421 -0.47 ]  [ 1.421 -0.474]  0.1040     0.1030
 500  0.07859  [ 0.429 -0.123]  [ 0.421 -0.14 ]  0.9225     0.9214
1000  0.00004  [0.002 0.006]  [ 0.01  -0.003]  1.0125     1.0000
```


Simulation and closed form agree to the sampling noise of 20,000 draws (about ±0.01 on the means). The jump x_t = sqrt(ᾱ_t) x_0 + sqrt(1 − ᾱ_t) ε is exact, not an approximation, so training can sample any t directly with `q_sample`.

### Step 2: test the sampler with the exact denoiser

Before training anything, check the sampling loop. For Gaussian data the optimal ε-predictor is the formula above. If the sampler is right, samples reproduce the data's mean and covariance.

```python
from ddpm_toy import gaussian_eps_oracle, ddpm_sample, ddim_sample

mu = torch.tensor([2.0, -1.0], dtype=torch.float64)
cov = torch.tensor([[1.0, 0.8], [0.8, 0.9]], dtype=torch.float64)
oracle = gaussian_eps_oracle(mu, cov, sched_lin)

g = torch.Generator().manual_seed(0)
s = ddpm_sample(oracle, sched_lin, 20_000, generator=g, dtype=torch.float64)
print("DDPM, 1000 steps : mean", s.mean(0).numpy().round(3), " cov", torch.cov(s.T).numpy().round(3).tolist())
for n_steps in [50, 200]:
    s = ddim_sample(oracle, sched_lin, 20_000, n_steps=n_steps, generator=g, dtype=torch.float64)
    print(f"DDIM, {n_steps:4d} steps : mean", s.mean(0).numpy().round(3), " cov", torch.cov(s.T).numpy().round(3).tolist())
print("target           : mean", mu.numpy(), " cov", cov.numpy().tolist())
```

Expected output:

```text
DDPM, 1000 steps : mean [ 1.995 -1.001]  cov [[0.999, 0.797], [0.797, 0.897]]
DDIM,   50 steps : mean [ 2.003 -0.99 ]  cov [[0.926, 0.752], [0.752, 0.836]]
DDIM,  200 steps : mean [ 1.992 -0.999]  cov [[0.984, 0.796], [0.796, 0.892]]
target           : mean [ 2. -1.]  cov [[1.0, 0.8], [0.8, 0.9]]
```


DDPM recovers the target to about two decimals, so the update formulas and the schedule indexing are right. DDIM gets the mean right but shrinks the covariance by about 7% with 50 steps and by under 2% with 200. DDIM is a first-order solver of an ODE, and its discretisation error falls as the steps get smaller. A sampler bug (an off-by-one in t, a missing sqrt, the wrong sign) shows up here as a wrong mean or covariance, long before you spend compute on training.

### Step 3: train a denoiser on two moons

`EpsNet` is an MLP with three hidden layers of 128 units that receives x_t and a 32-dimensional sinusoidal embedding of t. The training loop is the simple loss, nothing else:

```python
# no-run  (the heart of train_ddpm in src/ddpm_toy.py)
x0 = data[torch.randint(0, len(data), (batch,), generator=g)]
t = torch.randint(1, sched.T + 1, (batch,), generator=g)
eps = torch.randn(x0.shape, generator=g)
loss = ((model(q_sample(x0, t, eps, sched), t) - eps) ** 2).mean()
```

We use the cosine schedule (exercise 3 compares it with the linear one), 4,000 Adam steps with batch 256 and a learning rate of 3·10⁻³ decayed with a cosine curve.

```python
from sklearn.datasets import make_moons
from ddpm_toy import EpsNet, train_ddpm, mmd2_rbf

X, _ = make_moons(3000, noise=0.05, random_state=0)
X = (X - X.mean(0)) / X.std(0)
X_train = torch.tensor(X[:2000], dtype=torch.float32)
X_test = torch.tensor(X[2000:], dtype=torch.float32)

sched = cosine_schedule(T=1000)
torch.manual_seed(0)
model = EpsNet(hidden=128)
losses = train_ddpm(model, X_train, sched, steps=4000, batch=256, lr=3e-3, seed=0)
print(f"loss: first 100 steps {np.mean(losses[:100]):.3f}, last 500 steps {np.mean(losses[-500:]):.3f}")
```

Expected output:

```text
loss: first 100 steps 0.547, last 500 steps 0.408
```


The loss cannot go to 0. At large t the noisy point says almost nothing about which ε was added, so even the perfect predictor has error close to the noise variance there. A loss that plateaus well above zero is normal; judge the model by its samples.

### Step 4: sample and score

```python
def near_data(samples, ref, radius=0.2):
    return (torch.cdist(samples, ref).min(dim=1).values < radius).float().mean().item()

model.eval()
g = torch.Generator().manual_seed(1)
s_ddpm = ddpm_sample(model, sched, 2000, generator=g)
s_ddim = ddim_sample(model, sched, 2000, n_steps=50, generator=g)
s_clip = ddim_sample(model, sched, 2000, n_steps=50, generator=g, clip_x0=3.0)
noise = torch.randn(2000, 2, generator=g)

print(f"{'':16} near data   MMD^2 to test set")
print(f"{'noise':16} {near_data(noise, X_train):.3f}       {mmd2_rbf(noise, X_test):.4f}")
print(f"{'DDPM 1000 steps':16} {near_data(s_ddpm, X_train):.3f}       {mmd2_rbf(s_ddpm, X_test):.4f}")
print(f"{'DDIM 50 steps':16} {near_data(s_ddim, X_train):.3f}       {mmd2_rbf(s_ddim, X_test):.4f}")
print(f"{'DDIM 50, clipped':16} {near_data(s_clip, X_train):.3f}       {mmd2_rbf(s_clip, X_test):.4f}")
print(f"{'train vs test':16} {'':11} {mmd2_rbf(X_train[:2000], X_test):.4f}")
```

Expected output:

```text
                 near data   MMD^2 to test set
noise            0.521       0.0923
DDPM 1000 steps  0.952       0.0083
DDIM 50 steps    0.153       0.4884
DDIM 50, clipped 0.924       0.0136
train vs test                0.0036
```


About 95% of DDPM samples land on the moons, and MMD² to the held-out data is close to the floor set by two real samples.

Plain DDIM fails badly, and the reason is worth knowing. The cosine schedule ends at ᾱ_T ≈ 2·10⁻⁹, so the first DDIM step divides by sqrt(ᾱ_T) ≈ 5·10⁻⁵ when it estimates x̂_0, and any error in ε_θ is multiplied by about 20,000. The stochastic sampler survives because fresh noise is injected at every step; the deterministic one carries the error to the end. Clamping x̂_0 to the range of the data, here [−3, 3], the trick that `diffusers` exposes as `clip_sample`, fixes it: with 20 times fewer network calls, DDIM is close to DDPM.

### Step 5: watch the reverse process

```python
torch.manual_seed(0)
x = torch.randn(2000, 2, generator=torch.Generator().manual_seed(2))
with torch.no_grad():
    for t in range(sched.T, 0, -1):
        tt = torch.full((2000,), t, dtype=torch.long)
        b, a, ab = sched.betas[t].item(), sched.alphas[t].item(), sched.alpha_bars[t].item()
        x = (x - b / math.sqrt(1 - ab) * model(x, tt)) / math.sqrt(a)
        if t > 1:
            x = x + math.sqrt(b) * torch.randn(x.shape)
        if t in (1000, 750, 500, 250, 100, 1):
            print(f"t = {t:4d}: fraction near data {near_data(x, X_train):.3f}, std {x.std(0).numpy().round(2)}")
```

Expected output:

```text
t = 1000: fraction near data 0.477, std [1.24 1.19]
t =  750: fraction near data 0.521, std [1.   1.01]
t =  500: fraction near data 0.549, std [1.   1.02]
t =  250: fraction near data 0.660, std [1.   1.01]
t =  100: fraction near data 0.874, std [1. 1.]
t =    1: fraction near data 0.948, std [1.01 1.  ]
```


For most of the chain the points stay a featureless blob; the moons appear late, in the last few hundred steps, when the noise level is comparable to the width of the moons. This is why schedules that spend more steps at low noise help.

## Use it

Production code uses a library such as Hugging Face `diffusers`, which packages the schedules and samplers ("schedulers") separately from the network. It needs downloads for pretrained models, so the snippet is optional and not run:

```python
# no-run  (optional: pip install diffusers; the toy model above stands in for the U-Net)
from diffusers import DDPMScheduler
scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
scheduler.set_timesteps(1000)
x = torch.randn(2000, 2)
for t in scheduler.timesteps:          # 999, 998, ..., 0 (zero-based)
    eps = model(x, t.repeat(2000) + 1)  # our model counts steps from 1
    x = scheduler.step(eps, t, x).prev_sample
```

What we can check offline is that our closed forms agree with independent standard tools. The forward posterior q(x_{t−1} | x_t, x_0) comes from Bayes' rule on Gaussians, so it must match conditioning the joint Gaussian of (x_{t−1}, x_t) given x_0, computed with plain linear algebra:

```python
from ddpm_toy import posterior_coefficients

t = 300
ab_t, ab_p = sched_lin.alpha_bars[t].item(), sched_lin.alpha_bars[t - 1].item()
a_t = sched_lin.alphas[t].item()
# Given x_0, x_{t-1} ~ N(sqrt(ab_p) x0, 1-ab_p) and x_t = sqrt(a_t) x_{t-1} + noise of variance 1-a_t.
var_prev, var_t, cov_pt = 1 - ab_p, 1 - ab_t, math.sqrt(a_t) * (1 - ab_p)
x0_val, xt_val = 0.7, -0.4
cond_mean = math.sqrt(ab_p) * x0_val + cov_pt / var_t * (xt_val - math.sqrt(ab_t) * x0_val)
cond_var = var_prev - cov_pt ** 2 / var_t
c0, ct, var = posterior_coefficients(sched_lin, t)
print(f"posterior mean: ours {c0 * x0_val + ct * xt_val:.6f}, Gaussian conditioning {cond_mean:.6f}")
print(f"posterior var : ours {var:.6f}, Gaussian conditioning {cond_var:.6f}")

# The cosine schedule against NumPy, straight from the formula.
tt = np.arange(1001)
f = np.cos((tt / 1000 + 0.008) / 1.008 * np.pi / 2) ** 2
print("alpha_bar at t = 250, 500, 750:",
      np.round(sched.alpha_bars[[250, 500, 750]].numpy(), 6), np.round((f / f[0])[[250, 500, 750]], 6))
```

Expected output:

```text
posterior mean: ours -0.392756, Gaussian conditioning -0.392756
posterior var : ours 0.006032, Gaussian conditioning 0.006032
alpha_bar at t = 250, 500, 750: [0.847012 0.493844 0.144272] [0.847012 0.493844 0.144272]
```


Both agree to every printed digit, so the sampler's ingredients are correct independent of our derivation.

## Common mistakes

- **Off-by-one in t.** Training with t in 0..T−1 and sampling with t in 1..T (or the reverse) silently feeds the network the wrong noise level. Fix one convention, as `Schedule` does with its dummy entry at index 0, and test the sampler with the exact Gaussian denoiser.
- **Mixing up α_t and ᾱ_t.** The one-step update uses α_t and β_t; the jump from x_0 and the x̂_0 estimate use ᾱ_t.
- **Judging by the loss.** The simple loss has a high irreducible floor dominated by large t. Two models with the same loss can give very different samples. Look at samples and a sample metric.
- **Forgetting the scale of the data.** The forward process ends at N(0, I) only if the data are on a unit-ish scale. Standardise (or scale images to [−1, 1]) before training.
- **Dividing by a tiny sqrt(ᾱ_t).** Schedules whose ᾱ_T is nearly 0 make the x̂_0 estimate explode at the first deterministic step. Clip x̂_0, or end the schedule at a small positive ᾱ_T.
- **Too few sampling steps for ancestral DDPM.** Skipping steps in the stochastic sampler without re-deriving its variances gives noisy samples; use DDIM or another solver designed for few steps.

## Summary

- Forward process: x_t = sqrt(ᾱ_t) x_0 + sqrt(1 − ᾱ_t) ε with ᾱ_t = Π(1 − β_s), exact by induction, so any t is one draw away.
- Training: regress the added noise, L = E‖ε − ε_θ(x_t, t)‖² with t uniform; this is a reweighted variational bound.
- Sampling: x_{t−1} = (x_t − β_t/sqrt(1 − ᾱ_t) ε_θ)/sqrt(α_t) + σ_t z from t = T down to 1; DDIM is a deterministic shortcut with the same network.
- The optimal ε-predictor is −sqrt(1 − ᾱ_t) times the score ∇ log p_t; diffusion models are score models, and as T → ∞ they become SDEs with a probability-flow ODE.
- Test the sampler with the exact Gaussian denoiser before training; judge models by samples, not by the loss.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., Ganguli, S. (2015). Deep unsupervised learning using nonequilibrium thermodynamics. *ICML 2015*, PMLR 37, 2256–2265. https://arxiv.org/abs/1503.03585
- Ho, J., Jain, A., Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS 2020*. https://arxiv.org/abs/2006.11239
- Song, Y., Ermon, S. (2019). Generative modeling by estimating gradients of the data distribution. *NeurIPS 2019*. https://arxiv.org/abs/1907.05600
- Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., Poole, B. (2021). Score-based generative modeling through stochastic differential equations. *ICLR 2021*. https://arxiv.org/abs/2011.13456
- Song, J., Meng, C., Ermon, S. (2021). Denoising diffusion implicit models. *ICLR 2021*. https://arxiv.org/abs/2010.02502
- Nichol, A., Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. *ICML 2021*. https://arxiv.org/abs/2102.09672
- Ho, J., Salimans, T. (2022). Classifier-free diffusion guidance. arXiv:2207.12598. https://arxiv.org/abs/2207.12598
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. *CVPR 2022*. https://arxiv.org/abs/2112.10752
- Efron, B. (2011). Tweedie's formula and selection bias. *Journal of the American Statistical Association*, 106(496), 1602–1614. https://doi.org/10.1198/jasa.2011.tm11181
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 18, "Autoencoders, GANs, and Diffusion Models".
