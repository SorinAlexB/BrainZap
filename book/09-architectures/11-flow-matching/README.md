# 9.11 Flow matching

> Track: **Deep** · Time: ~75 min · Prerequisites: [9.9 Normalizing flows](../09-normalizing-flows/README.md), [9.10 Diffusion models](../10-diffusion-models/README.md), [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md)
>
> You will be able to: derive the conditional flow matching loss and prove it has the same gradient as the intractable marginal loss, train a velocity network on 2-D data, sample it with an ODE solver, compute log-likelihoods with the divergence, exact up to the ODE solver's error, and straighten its paths with rectified flow so that one step is enough.

**Origin.** Three groups published closely related versions of one idea in autumn 2022, all at ICLR 2023: Lipman, Chen, Ben-Hamu, Nickel and Le named it flow matching ([Lipman et al. 2023](#references)), Liu, Gong and Liu called it rectified flow and added the reflow procedure ([Liu et al. 2023](#references)), and Albergo and Vanden-Eijnden called it stochastic interpolants ([Albergo and Vanden-Eijnden 2023](#references)). Stable Diffusion 3 is a rectified-flow model ([Esser et al. 2024](#references)).

## Why this matters

A continuous normalizing flow ([9.9](../09-normalizing-flows/README.md)) is a neural velocity field whose ODE carries noise to data. It has an exact likelihood and no architectural constraints, but the classic way to train it, maximum likelihood, needs an ODE solve inside every training step, which is slow. Diffusion models ([9.10](../10-diffusion-models/README.md)) train fast with a regression loss but are built around a fixed noising process, and sampling needs many steps. Flow matching keeps the best of both: a plain regression loss with no simulation during training, any path you like between noise and data, and, with straight paths, sampling in very few steps. If you read a recent image, video, audio or protein-structure generation paper, there is a good chance its loss is the one in this chapter.

## Intuition

Pick one noise point x₀ and one data point x₁ and draw the straight line between them. A particle that moves along it from t = 0 to t = 1 at constant speed has velocity x₁ − x₀ the whole way. Do this for many random pairs and you get a cloud of crossing lines: at t = 0 the cloud is Gaussian noise, at t = 1 it is the data.

We want one velocity field v(x, t) that moves the whole cloud the same way. At a point x where many lines cross, each line wants a different velocity. The field cannot follow them all, so the natural choice is their average: **v(x, t) is the average velocity of all lines that pass through x at time t.** The surprising fact this chapter proves is that this averaged field moves the cloud exactly right, at every t, and that a network learns it by plain regression: show it x_t on a random line and ask it to predict that line's velocity x₁ − x₀. Since it cannot know which line it is on, the least-squares answer is the average.

Averaging bends the paths. Particles following the field never cross (an ODE's solutions cannot), so where lines crossed, the particles swerve. Curved paths need many solver steps. Rectified flow straightens them: generate pairs (noise, sample) with the learned flow, then train again on those pairs. Their lines no longer cross much, and a single Euler step goes nearly all the way.

## The idea, precisely

### Probability paths and the continuity equation

Let p₀ = N(0, I) be the noise and p₁ = q the data distribution. A velocity field v(x, t) defines an ODE dx/dt = v(x, t). Pushing every point of p₀ along it gives densities p_t, and they obey the **continuity equation** (conservation of probability mass, as for a fluid):

```text
∂p_t(x)/∂t + ∇·( p_t(x) v(x, t) ) = 0
```

Along a single trajectory this becomes d log p_t(x(t))/dt = −∇·v(x(t), t) = −tr(∂v/∂x), the instantaneous change of variables of [9.9](../09-normalizing-flows/README.md). So the field gives the likelihood:

```text
log p_1(x(1)) = log p_0(x(0)) − ∫₀¹ tr( ∂v/∂x (x(t), t) ) dt
```

### Conditional paths

Fix a data point x₁. The straight-line path from noise to x₁ is

```text
x_t = (1 − t) x₀ + t x₁,    x₀ ~ N(0, I)        so  p_t(x | x₁) = N( t x₁, (1 − t)² I )
u_t(x | x₁) = d x_t / dt = x₁ − x₀ = (x₁ − x) / (1 − t)
```

The **conditional velocity** u_t(x | x₁) moves N(0, I) to a point mass at x₁, so it generates p_t(· | x₁) and satisfies that path's continuity equation. Lipman et al. use the slightly wider σ_t = 1 − (1 − σ_min)t so the path ends at a narrow Gaussian; with σ_min = 0 their "optimal transport path" is this one (exercise 1).

### The marginal field generates the marginal path

Average over the data: p_t(x) = ∫ p_t(x | x₁) q(x₁) dx₁. Define the **marginal velocity** as the posterior average of the conditional velocities:

```text
v*(x, t) = E[ u_t(x | x₁) | x_t = x ] = E[ x₁ − x₀ | x_t = x ]
         = ∫ u_t(x | x₁) p_t(x | x₁) q(x₁) dx₁ / p_t(x)
```

Then v* generates p_t ([Lipman et al. 2023](#references), Theorem 1). The proof is three lines, because the continuity equation is linear in p v:

```text
∂p_t/∂t = ∫ ∂p_t(x|x₁)/∂t q(x₁) dx₁
        = −∫ ∇·( p_t(x|x₁) u_t(x|x₁) ) q(x₁) dx₁
        = −∇·( ∫ p_t(x|x₁) u_t(x|x₁) q(x₁) dx₁ ) = −∇·( p_t v* )
```

So solving dx/dt = v*(x, t) from x(0) ~ N(0, I) gives x(1) ~ q exactly.

### The loss: regress the conditional velocity

We cannot compute v*, which needs the whole data distribution. The **flow matching** loss L_FM(θ) = E_{t, x_t} ‖v_θ(x_t, t) − v*(x_t, t)‖² is therefore out of reach. The **conditional flow matching** loss only needs a pair and a time:

```text
L_CFM(θ) = E_{t ~ U[0,1], x₀ ~ N(0,I), x₁ ~ q} ‖ v_θ(x_t, t) − (x₁ − x₀) ‖²,    x_t = (1 − t) x₀ + t x₁
```

Claim: L_CFM(θ) = L_FM(θ) + const, where the constant does not depend on θ, so the two losses have the same gradients and the same minimiser. Write u = x₁ − x₀ and expand both squares:

```text
L_CFM = E‖v_θ‖² − 2 E[ v_θ(x_t,t) · u ] + E‖u‖²
L_FM  = E‖v_θ‖² − 2 E[ v_θ(x_t,t) · v*(x_t,t) ] + E‖v*‖²
```

The middle terms are equal by the tower rule: E[v_θ(x_t, t) · u] = E[v_θ(x_t, t) · E[u | x_t]] = E[v_θ · v*]. The difference is E‖u‖² − E‖v*‖², which contains no θ. This is the same trick as denoising score matching behind diffusion: regress on a noisy target whose conditional mean is the thing you want.

Two consequences. The loss cannot reach 0: its floor is the conditional variance E‖u − v*‖², large where many lines cross. And training needs no ODE solve: one random pair, one random t, one regression step.

### A closed form to test against

For Gaussian data x₁ ~ N(μ, Σ), everything is jointly Gaussian. x_t has mean tμ and covariance C_t = (1 − t)² I + t² Σ, and Cov(x₁ − x₀, x_t) = tΣ − (1 − t)I, so conditioning a Gaussian ([3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md)) gives

```text
v*(x, t) = μ + ( tΣ − (1 − t) I ) C_t⁻¹ ( x − tμ )
```

It is linear in x. Check the ends: at t = 1 it is x (given x₁ = x, the velocity is x − E[x₀] = x), at t = 0 it is μ − x.

The t = 0 value holds for any data: x₀ is independent of x₁, so v*(x, 0) = E[x₁] − x. **One Euler step from t = 0 to 1 therefore lands every sample on the data mean.** Few-step sampling only works if the paths are nearly straight.

### Rectified flow and reflow

Liu et al. train the same loss and then **reflow**: draw fresh noise z, solve the learned ODE to get x̂ = Φ(z), and train a new field with L_CFM on the fixed pairs (z, x̂) instead of independent pairs. The new coupling has the same marginals, and the authors prove it never increases the transport cost E c(x₁ − x₀) for any convex c. In practice its paths are much straighter, measured by the **straightness** S = ∫₀¹ E‖(x₁ − x₀) − v(x_t, t)‖² dt along the flow, which is 0 only for straight, constant-speed paths. Reflow can be repeated, and the straight flow can then be distilled into a one-step generator.

### Relation to diffusion

Replace the straight line by any Gaussian path x_t = α_t x₁ + σ_t x₀; the conditional velocity becomes α̇_t x₁ + σ̇_t x₀ and the whole derivation goes through. With α and σ taken from the variance-preserving diffusion of [9.10](../10-diffusion-models/README.md), v* is the velocity of the probability-flow ODE of Song et al. (2021), so diffusion's deterministic sampler is one flow-matching model ([Lipman et al. 2023](#references)). Prediction targets convert into each other: with the straight path, E[x₀ | x_t] = ε̂ gives v* = (x − ε̂)/t (exercise 2). Flow matching mostly changes the path (straight lines) and the time weighting, not the kind of model.

## Build it

The code is in [`src/flow_matching_toy.py`](src/flow_matching_toy.py). A velocity function takes `x` of shape (n, d) and `t` of shape (n,).

### Step 1: the exact field moves noise to the data

Take x₁ ~ N(μ, Σ), build the closed-form v*, and integrate dx/dt = v*(x, t) with Euler's method, x ← x + h·v(x, t), for several numbers of steps.

```python
import math
import numpy as np
import torch
from flow_matching_toy import gaussian_velocity_oracle, euler_sample, midpoint_sample

mu = torch.tensor([2.0, -1.0], dtype=torch.float64)
cov = torch.tensor([[1.0, 0.8], [0.8, 0.9]], dtype=torch.float64)
v_star = gaussian_velocity_oracle(mu, cov)

g = torch.Generator().manual_seed(0)
z = torch.randn(20_000, 2, generator=g, dtype=torch.float64)
for n in [1, 2, 5, 20, 100]:
    s = euler_sample(v_star, z, n)
    print(f"Euler {n:3d} steps : mean {s.mean(0).numpy().round(3)}  cov {torch.cov(s.T).numpy().round(3).tolist()}")
s = midpoint_sample(v_star, z, 10)
print(f"midpoint 10 steps: mean {s.mean(0).numpy().round(3)}  cov {torch.cov(s.T).numpy().round(3).tolist()}")
print(f"target           : mean {mu.numpy()}  cov {cov.numpy().tolist()}")
```

Expected output:

```text
Euler   1 steps : mean [ 2. -1.]  cov [[0.0, -0.0], [-0.0, 0.0]]
Euler   2 steps : mean [ 1.996 -1.005]  cov [[0.228, 0.198], [0.198, 0.203]]
Euler   5 steps : mean [ 1.994 -1.008]  cov [[0.593, 0.487], [0.487, 0.531]]
Euler  20 steps : mean [ 1.993 -1.01 ]  cov [[0.894, 0.721], [0.721, 0.801]]
Euler 100 steps : mean [ 1.992 -1.011]  cov [[0.996, 0.799], [0.799, 0.893]]
midpoint 10 steps: mean [ 1.992 -1.011]  cov [[1.022, 0.82], [0.82, 0.917]]
target           : mean [ 2. -1.]  cov [[1.0, 0.8], [0.8, 0.9]]
```

With 100 steps the samples have the target mean and covariance up to the noise of 20,000 draws, which confirms Theorem 1 for this case. One Euler step puts every sample exactly on μ, as predicted. Euler's error falls like 1/n (first order); the midpoint rule, which evaluates the field twice per step, is more accurate after 10 steps (20 evaluations) than Euler after 20.

### Step 2: the conditional loss differs from the marginal loss by a constant

Evaluate both losses for four different fields on the same 200,000 random (x₀, x₁, t). L_FM is computable here only because we know v*.

```python
from flow_matching_toy import interpolate, cfm_loss

n = 200_000
x0 = torch.randn(n, 2, generator=g, dtype=torch.float64)
x1 = mu + torch.randn(n, 2, generator=g, dtype=torch.float64) @ torch.linalg.cholesky(cov).T
t = torch.rand(n, generator=g, dtype=torch.float64)
xt = interpolate(x0, x1, t)
target = v_star(xt, t)

fields = {"exact v*": v_star,
          "zero field": lambda x, t: torch.zeros_like(x),
          "v(x) = x": lambda x, t: x,
          "half of v*": lambda x, t: 0.5 * v_star(x, t)}
print(f"{'field':12} {'L_CFM':>7} {'L_FM':>7} {'difference':>11}")
for name, f in fields.items():
    l_cfm = cfm_loss(f, x0, x1, t).item()
    l_fm = ((f(xt, t) - target) ** 2).sum(-1).mean().item()
    print(f"{name:12} {l_cfm:7.4f} {l_fm:7.4f} {l_cfm - l_fm:11.4f}")
```

Expected output:

```text
field          L_CFM    L_FM  difference
exact v*      2.6772  0.0000      2.6772
zero field    8.8812  6.2028      2.6784
v(x) = x      6.9521  4.2797      2.6724
half of v*    4.2285  1.5507      2.6778
```

The difference is the same for every field, up to Monte Carlo noise of about ±0.005, so minimising the cheap loss minimises the right one. The best possible CFM loss is 2.68, not 0: that is the variance of x₁ − x₀ given x_t, the disagreement between lines through the same point.

### Step 3: train a velocity network on two moons

`VelocityNet` is an MLP with three hidden layers of 128 units; it receives x and sinusoidal features of t. The training step is the loss above and nothing else:

```python
# no-run  (the heart of train_cfm in src/flow_matching_toy.py)
x1 = data[torch.randint(0, len(data), (batch,), generator=g)]
x0 = torch.randn(x1.shape, generator=g)
t = torch.rand(batch, generator=g)
loss = ((model((1 - t)[:, None] * x0 + t[:, None] * x1, t) - (x1 - x0)) ** 2).sum(-1).mean()
```

Same data and split as chapters 9.9 and 9.10: two moons, standardised, 2,000 points for training and 1,000 held out.

```python
from sklearn.datasets import make_moons
from flow_matching_toy import VelocityNet, train_cfm, near_data, mmd2_rbf, straightness

X, _ = make_moons(3000, noise=0.05, random_state=0)
X = (X - X.mean(0)) / X.std(0)
X_train = torch.tensor(X[:2000], dtype=torch.float32)
X_test = torch.tensor(X[2000:], dtype=torch.float32)

torch.manual_seed(0)
model = VelocityNet(hidden=128)
losses = train_cfm(model, X_train, steps=5000, batch=256, lr=3e-3, seed=0)
model.eval()
print(f"loss: first 100 steps {np.mean(losses[:100]):.3f}, last 500 steps {np.mean(losses[-500:]):.3f}")
```

Expected output:

```text
loss: first 100 steps 3.429, last 500 steps 2.768
```

As in diffusion, the loss plateaus far above 0, at the crossing-lines floor. Judge the model by its samples.

### Step 4: sample with few and many steps

```python
z = torch.randn(2000, 2, generator=torch.Generator().manual_seed(1))
print(f"{'Euler steps':>11} {'near data':>10} {'MMD^2 to test':>14}")
for n in [1, 2, 4, 10, 100]:
    s = euler_sample(model, z, n)
    print(f"{n:11d} {near_data(s, X_train):10.3f} {mmd2_rbf(s, X_test):14.4f}")
s1 = euler_sample(model, z, 1)
print("1-step samples: mean", s1.mean(0).numpy().round(3), "std", s1.std(0).numpy().round(3),
      " data mean", X_train.mean(0).numpy().round(3))
print(f"straightness of the learned flow: {straightness(model, z):.3f}")
print(f"MMD^2 train vs test (the floor): {mmd2_rbf(X_train, X_test):.4f}")
```

Expected output:

```text
Euler steps  near data  MMD^2 to test
          1      0.004         2.1685
          2      0.589         0.2631
          4      0.870         0.0584
         10      0.951         0.0125
        100      0.987         0.0057
1-step samples: mean [0.007 0.001] std [0.047 0.054]  data mean [0.001 0.019]
straightness of the learned flow: 0.898
MMD^2 train vs test (the floor): 0.0036
```

With 100 steps about 99% of samples land on the moons and MMD² is close to the floor set by two real samples, comparable to the 1,000-step DDPM of [9.10](../10-diffusion-models/README.md) with a tenth of its network calls. With one step, every sample collapses onto the data mean (a standard deviation of 0.05, against 1 for the data), as the prediction v*(x, 0) = E[x₁] − x says; the small spread is the network's error. The straightness of 0.90 says the paths are far from straight.

### Step 5: log-likelihood through the divergence

The likelihood is exact up to the ODE solver's error: the Gaussian check below needs 100 Runge–Kutta steps to match six decimals. `log_prob_ode` integrates the flow backwards from a data point at t = 1 to t = 0 with the Runge–Kutta 4 method, accumulating the divergence, computed exactly with one autograd pass per dimension. First check it on the Gaussian, where the answer is known in closed form:

```python
from scipy import stats
from flow_matching_toy import log_prob_ode

xq = torch.tensor([[2.0, -1.0], [0.0, 0.0], [3.0, 0.5]], dtype=torch.float64)
print("ODE + divergence:", log_prob_ode(v_star, xq, n_steps=100).numpy().round(6))
print("closed form     :", stats.multivariate_normal(mu.numpy(), cov.numpy()).logpdf(xq.numpy()).round(6))

for n_steps in [20, 50]:
    nll = -log_prob_ode(model, X_test, n_steps=n_steps).mean().item()
    print(f"trained flow, test NLL with {n_steps} RK4 steps: {nll:.3f} nats")
```

Expected output:

```text
ODE + divergence: [ -1.16434  -16.16434   -2.606648]
closed form     : [ -1.16434  -16.16434   -2.606648]
trained flow, test NLL with 20 RK4 steps: 1.218 nats
trained flow, test NLL with 50 RK4 steps: 1.218 nats
```

The ODE likelihood agrees with the Gaussian density to six decimals. The trained model's held-out NLL is 1.22 nats per point; the RealNVP of [9.9](../09-normalizing-flows/README.md) reached 1.275 on the same split. The training never touched a log-determinant: likelihood is a by-product.

### Step 6: reflow to straighten the paths

Generate 10,000 pairs (z, x̂) with the 100-step solver and fine-tune a copy of the model on those fixed pairs.

```python
import copy

z_pairs = torch.randn(10_000, 2, generator=torch.Generator().manual_seed(5))
x_pairs = euler_sample(model, z_pairs, 100)
reflow = copy.deepcopy(model).train()
_ = train_cfm(reflow, x_pairs, steps=2000, batch=256, lr=1e-3, seed=1, noise=z_pairs)
reflow.eval()

print(f"{'Euler steps':>11} {'near data':>10} {'MMD^2 to test':>14}")
for n in [1, 2, 4, 100]:
    s = euler_sample(reflow, z, n)
    print(f"{n:11d} {near_data(s, X_train):10.3f} {mmd2_rbf(s, X_test):14.4f}")
print(f"straightness after reflow: {straightness(reflow, z):.4f}")
print(f"transport cost E|x1 - x0|^2: independent pairs "
      f"{((X_train[:2000] - torch.randn(2000, 2, generator=torch.Generator().manual_seed(6))) ** 2).sum(-1).mean():.3f}, "
      f"reflow pairs {((x_pairs - z_pairs) ** 2).sum(-1).mean():.3f}")
```

Expected output:

```text
Euler steps  near data  MMD^2 to test
          1      0.914         0.0088
          2      0.951         0.0069
          4      0.965         0.0065
        100      0.974         0.0061
straightness after reflow: 0.0031
transport cost E|x1 - x0|^2: independent pairs 4.002, reflow pairs 0.336
```

One Euler step now gives samples comparable to 10 steps of the original model (a better MMD², slightly fewer points on the moons), and the straightness has dropped by a factor of about 300. Independent pairs cost E‖x₁‖² + E‖x₀‖² ≈ 2 + 2 = 4 to transport; the reflow pairs cost a twelfth of that. Reflow is not free: the 100-step model's samples are a little worse than the original's, because the new model can only copy the first model's mistakes plus its own.

## Use it

No standard PyTorch module implements flow matching; libraries such as `torchcfm` and Meta's `flow_matching` package wrap the loss above. What does belong to standard tooling is the ODE solver. SciPy's `solve_ivp` with the adaptive Runge–Kutta 4(5) method chooses its own step sizes to meet a tolerance. Compare its endpoints with ours:

```python
from scipy.integrate import solve_ivp

z_small = z[:200].double()
model64 = copy.deepcopy(model).double()

def rhs(t, y):
    x = torch.from_numpy(y).reshape(-1, 2)
    with torch.no_grad():
        return model64(x, torch.full((len(x),), t, dtype=torch.float64)).reshape(-1).numpy()

sol = solve_ivp(rhs, (0.0, 1.0), z_small.reshape(-1).numpy(), method="RK45", rtol=1e-7, atol=1e-7)
x_ref = torch.from_numpy(sol.y[:, -1]).reshape(-1, 2)
print(f"SciPy RK45 used {sol.nfev} field evaluations")
for name, xs in [("Euler 100", euler_sample(model64, z_small, 100)),
                 ("midpoint 50", midpoint_sample(model64, z_small, 50))]:
    print(f"{name:12}: max distance to SciPy endpoint {(xs - x_ref).norm(dim=1).max().item():.4f}")
```

Expected output:

```text
SciPy RK45 used 1646 field evaluations
Euler 100   : max distance to SciPy endpoint 0.1342
midpoint 50 : max distance to SciPy endpoint 0.0235
```

At the same budget of 100 evaluations the second-order midpoint rule is about 6 times closer to the accurate solution than Euler. The adaptive solver needed 1,646 evaluations to reach its tight tolerance, a reminder of why the number of network calls, not the solver, dominates sampling cost. For a real model you would use a fixed-step solver like these, an adaptive one from `torchdiffeq`, or after reflow and distillation, a single step:

```python
# no-run  (optional: pip install torchdiffeq)
from torchdiffeq import odeint
x1 = odeint(lambda t, x: model(x, t.expand(len(x))), z, torch.tensor([0.0, 1.0]), method="dopri5")[-1]
```

## Common mistakes

- **Mixing time conventions.** Flow-matching papers put noise at t = 0 and data at t = 1; diffusion papers do the opposite, and some flow-matching code (including parts of the rectified-flow literature) flips it again. A model trained in one convention and sampled in the other produces noise. Check with the Gaussian oracle, as in step 1.
- **Expecting the loss to go to zero.** The CFM loss has a floor equal to the conditional variance of x₁ − x₀; a loss of 2.8 on standardised 2-D data is normal. Two models with the same loss can sample very differently.
- **Sampling with one step from an un-rectified model.** v*(x, 0) = E[x₁] − x, so a single Euler step returns the data mean. Few-step sampling needs straight paths (reflow, minibatch optimal-transport coupling, or distillation).
- **Pairing data with noise wrongly in reflow.** Reflow pairs must be (z, Φ(z)) for the same z. Shuffling them, or drawing fresh noise for the generated samples, throws away the straightened coupling and you are back to independent pairs.
- **Computing the likelihood with an estimated trace and too few steps,** then comparing with a model whose likelihood is exact. Report the solver, its step count and whether the divergence was exact or estimated (Hutchinson, [9.9](../09-normalizing-flows/README.md) exercise 5).

## Summary

- Flow matching learns a velocity field v(x, t) whose ODE carries N(0, I) at t = 0 to the data at t = 1.
- With the straight path x_t = (1 − t)x₀ + t x₁, the loss is E‖v_θ(x_t, t) − (x₁ − x₀)‖²; it equals the marginal loss plus a constant, so it learns v*(x, t) = E[x₁ − x₀ | x_t = x], which provably generates the right marginals.
- Training needs no ODE solve; sampling and the likelihood (exact up to the solver error) need one (likelihood via −∫ tr(∂v/∂x) dt).
- v*(x, 0) = E[x₁] − x, so one-step sampling of a plain model collapses to the mean; rectified flow's reflow straightens paths so one or two steps suffice.
- Diffusion's probability-flow ODE is flow matching with a different Gaussian path; flow matching chooses straight paths.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., Le, M. (2023). Flow matching for generative modeling. *ICLR 2023*. https://arxiv.org/abs/2210.02747
- Liu, X., Gong, C., Liu, Q. (2023). Flow straight and fast: Learning to generate and transfer data with rectified flow. *ICLR 2023*. https://arxiv.org/abs/2209.03003
- Albergo, M. S., Vanden-Eijnden, E. (2023). Building normalizing flows with stochastic interpolants. *ICLR 2023*. https://arxiv.org/abs/2209.15571
- Tong, A., Fatras, K., Malkin, N., Huguet, G., Zhang, Y., Rector-Brooks, J., Wolf, G., Bengio, Y. (2024). Improving and generalizing flow-based generative models with minibatch optimal transport. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2302.00482
- Esser, P., Kulal, S., Blattmann, A., et al. (2024). Scaling rectified flow Transformers for high-resolution image synthesis. *ICML 2024*. https://arxiv.org/abs/2403.03206
- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., Duvenaud, D. (2018). Neural ordinary differential equations. *NeurIPS 2018*. https://arxiv.org/abs/1806.07366
- Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., Poole, B. (2021). Score-based generative modeling through stochastic differential equations. *ICLR 2021*. https://arxiv.org/abs/2011.13456
- Lipman, Y., Havasi, M., Holderrieth, P., Shaul, N., Le, M., Karrer, B., Chen, R. T. Q., Lopez-Paz, D., Ben-Hamu, H., Gat, I. (2024). Flow matching guide and code. arXiv:2412.06264. https://arxiv.org/abs/2412.06264
