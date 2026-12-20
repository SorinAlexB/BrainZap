# 8.12 Why deep networks work: expressivity, depth and loss landscapes

> Track: **Deep** · Time: ~85 min · Prerequisites: [8.2 Multilayer perceptrons](../02-multilayer-perceptron/README.md), [8.8 Optimizers](../08-optimizers/README.md), [7.3 Kernels and RKHS](../../07-statistical-learning-theory/03-kernels-and-rkhs/README.md)
>
> You will be able to: count the linear regions of a ReLU network and explain why depth multiplies them while width only adds, build Telgarsky's sawtooth network and show that a shallow network needs exponentially more units for the same function, separate what a network can express from what gradient descent finds, measure the sharpness of a loss surface with Hessian-vector products and power iteration, observe the edge of stability (sharpness rises to 2/η and stops), test linear mode connectivity between trained networks, and show that very wide networks train in the lazy regime where the neural tangent kernel barely moves.

**Origin.** The universal approximation theorem is [Cybenko 1989](#references) and [Hornik 1991](#references). Counting linear regions of ReLU networks is [Montúfar et al. 2014](#references); the depth separation with the sawtooth is [Telgarsky 2016](#references). Hessian-based views of the loss surface include flat minima ([Hochreiter and Schmidhuber 1997](#references)) and sharp minima of large-batch training ([Keskar et al. 2017](#references)); the edge of stability is [Cohen et al. 2021](#references). Mode connectivity is [Garipov et al. 2018](#references) and [Draxler et al. 2018](#references), and linear mode connectivity after a shared start is [Frankle et al. 2020](#references). The neural tangent kernel is [Jacot, Gabriel and Hongler 2018](#references), and lazy versus feature-learning training is [Chizat, Oyallon and Bach 2019](#references). Simon Prince's *Understanding Deep Learning* ([Prince 2023](#references)) covers this material in chapters 3, 4 and 20; this chapter follows its outline with experiments you can run. Generalisation (why these networks do not overfit) is the next chapter, [8.13](../13-generalisation-in-deep-learning/README.md).

## Why this matters

The training recipes of Part 8 work, but without a model of why, every change is guesswork. Three questions explain most of the folklore. Why deep and not wide: depth composes simple pieces into exponentially many, which is why a 20-layer network beats a 1-layer one of the same size. Why the learning rate matters so much: it sets how sharp a valley gradient descent can stay in, so it shapes which solution you get, not just how fast. Why fine-tuning and model merging work: networks that share a pretrained start end up in one connected basin, so averaging their weights is safe ([12.23](../../12-llms/23-model-merging/README.md)). The neural tangent kernel, finally, is the one regime where deep learning is fully understood, and seeing where it fails explains what "feature learning" means.

## Intuition

A ReLU network computes a piecewise linear function: every unit adds a kink. Units in one layer add their kinks; a second layer folds the whole function, so each existing piece can be bent again. Folding a sheet of paper doubles the creases each time; cutting it with more scissors only adds one at a time. Training then has to find such a function by walking downhill on a loss surface whose shape (sharp or flat valleys, connected or separate basins) is itself set by the architecture and the optimiser.

```mermaid
flowchart TD
  arch([Architecture: width and depth]):::client --> expr{"What can it<br/>express?"}
  expr -->|"width: kinks add"| shallow[Shallow: about one linear<br/>piece per unit]:::service
  expr -->|"depth: kinks compose"| deep[Deep: pieces can double<br/>per layer]:::service
  deep -->|"random init, narrow"| stuck[Expressible but not found<br/>by gradient descent]:::risk
  shallow --> train[Training with learning rate η]:::service
  deep --> train
  train -->|"curvature > 2/η"| unstable[Loss blows up along the<br/>sharpest direction]:::risk
  train -->|"sharpness rises to 2/η<br/>and hovers"| eos[Edge of stability:<br/>η selects flatter minima]:::data
  train -->|"width → ∞, NTK scaling"| lazy[Lazy regime: weights barely move,<br/>network = fixed kernel]:::data
  train -->|"shared start"| basin[Solutions joined by<br/>a straight low-loss path]:::data
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Depth decides how much a network can express, the optimiser and learning rate decide which of the expressible functions training reaches, and width decides whether training learns features at all or behaves like a fixed kernel.

## The idea, precisely

**Linear regions.** A network $f(x) = W_L \sigma(W_{L-1} \cdots \sigma(W_1 x + b_1) \cdots)$ with ReLU $\sigma$ is continuous and piecewise linear. For a scalar input, one hidden layer of $m$ units has at most $m + 1$ pieces. A deep network can have up to $\prod_\ell m_\ell$ pieces, exponential in depth: Telgarsky's tent map $t(x) = 2\sigma(x) - 4\sigma(x - \tfrac12)$ on $[0, 1]$ composed $k$ times has $2^k$ pieces with $2k$ hidden units, while any one-hidden-layer network matching it needs at least $2^k - 1$ units.

**Universal approximation.** For any continuous $g$ on a compact set and any $\varepsilon > 0$ there is a one-hidden-layer network with $\sup_x |f(x) - g(x)| < \varepsilon$. It says nothing about how many units are needed or whether training finds them.

**Sharpness.** The largest eigenvalue $\lambda_{\max}$ of the Hessian $H = \nabla^2_\theta L$. Gradient descent with step $\eta$ on a quadratic diverges along any direction with curvature above $2/\eta$. Power iteration $v \leftarrow Hv / \lVert Hv \rVert$ finds $\lambda_{\max}$ using only Hessian-vector products, $Hv = \nabla_\theta(\nabla_\theta L \cdot v)$, at the cost of two backward passes. **Edge of stability:** under full-batch gradient descent, sharpness typically rises (progressive sharpening) until it reaches about $2/\eta$, then hovers there while the loss keeps falling, non-monotonically.

**Linear mode connectivity.** Two solutions $\theta_A, \theta_B$ are linearly connected if the loss along $\theta(\alpha) = (1-\alpha)\theta_A + \alpha\theta_B$ has no barrier: $\max_\alpha L(\theta(\alpha)) - \tfrac12(L(\theta_A) + L(\theta_B)) \approx 0$.

**Neural tangent kernel.** For a scalar network output, $K_\theta(x, x') = \nabla_\theta f(x) \cdot \nabla_\theta f(x')$. Gradient flow on squared error moves the outputs on the training set as $\dot f = -K_\theta (f - y)$. In the NTK parameterisation ($f = \tfrac{1}{\sqrt m} v \cdot \sigma(Wx)$ with unit-variance weights), as the width $m \to \infty$ the kernel stays at its initial value during training and the network is exactly kernel regression with $K$: the *lazy* regime. The relative weight change shrinks like $1/\sqrt m$.

## Build it

The code is in [`src/deep_theory.py`](src/deep_theory.py). Everything runs on small 1-D and 2-D problems so that each quantity can be computed exactly.

### Step 1: counting linear pieces

```python
import copy
import torch
from torch import nn
from deep_theory import *

for depth in [1, 2, 3, 4, 6, 8]:
    net = tent_network(depth)
    print(f"tent network depth {depth}: {n_params(net):3d} parameters, {count_linear_regions(net, 0, 1):4d} linear pieces")
torch.manual_seed(0)
for widths in [[1, 48, 1], [1, 8, 8, 8, 1]]:
    counts = []
    for seed in range(5):
        torch.manual_seed(seed)
        counts.append(count_linear_regions(mlp(widths), -3, 3))
    print(f"random {widths}: {n_params(mlp(widths))} parameters, pieces on [-3, 3] over 5 inits: {counts}")
```

Expected output:

```text
tent network depth 1:   7 parameters,    2 linear pieces
tent network depth 2:  14 parameters,    4 linear pieces
tent network depth 3:  21 parameters,    8 linear pieces
tent network depth 4:  28 parameters,   16 linear pieces
tent network depth 6:  42 parameters,   64 linear pieces
tent network depth 8:  56 parameters,  256 linear pieces
random [1, 48, 1]: 145 parameters, pieces on [-3, 3] over 5 inits: [42, 37, 39, 42, 44]
random [1, 8, 8, 8, 1]: 169 parameters, pieces on [-3, 3] over 5 inits: [15, 16, 11, 16, 18]
```

Each layer of the tent network doubles the number of pieces with only 7 more parameters. Random networks are a different story: a deep random network does not come close to its maximum, and here it has fewer pieces than a shallow network of similar size. The exponential count is what depth *can* do, which is not what a random initialisation does ([Hanin and Rolnick 2019](#references) show the typical count grows with the number of units, not exponentially with depth).

### Step 2: depth separation, and expressible is not learnable

The sawtooth of depth 5 has 32 pieces. The tent network computes it exactly with 35 parameters. How wide must a shallow network be?

```python
x = torch.linspace(0, 1, 2048).unsqueeze(1)
y = sawtooth(x, 5)
print("tent network, depth 5: MSE", float(((tent_network(5)(x) - y) ** 2).mean().detach()))
for width in [8, 16, 32, 64, 128, 512]:
    mse, _ = shallow_relu_lstsq(x, y, width)
    print(f"best shallow net with {width:3d} random kinks: MSE {mse:.5f}")
for widths in [[1, 2, 2, 2, 2, 2, 1], [1, 6, 6, 6, 6, 1], [1, 128, 1]]:
    torch.manual_seed(0)
    net = mlp(widths)
    mse = fit(net, x[::4], y[::4], steps=2000, lr=1e-2)
    print(f"trained {str(widths):22} ({n_params(net):3d} params): MSE {mse:.4f}, pieces {count_linear_regions(net, 0, 1)}")
```

Expected output:

```text
tent network, depth 5: MSE 0.0
best shallow net with   8 random kinks: MSE 0.08278
best shallow net with  16 random kinks: MSE 0.07459
best shallow net with  32 random kinks: MSE 0.05315
best shallow net with  64 random kinks: MSE 0.01670
best shallow net with 128 random kinks: MSE 0.00204
best shallow net with 512 random kinks: MSE 0.00013
trained [1, 2, 2, 2, 2, 2, 1]  ( 31 params): MSE 0.0837, pieces 1
trained [1, 6, 6, 6, 6, 1]     (145 params): MSE 0.0837, pieces 3
trained [1, 128, 1]            (385 params): MSE 0.0748, pieces 33
```

A shallow network with random kinks needs hundreds of units to get close to what 10 hidden units in five layers compute exactly (the target's variance, which predicting the mean would score, is 0.083). But gradient descent from a random start does not find the tent network: the narrow deep networks end at the variance, a flat function, and even 128 trained shallow units fit little of it. Expressivity results say a solution exists; whether training finds it is a separate question, answered in practice by width, residual connections, normalisation and good initialisation ([8.7](../07-activations-and-initialization/README.md), [9.2](../../09-architectures/02-modern-cnns-and-resnets/README.md)).

### Step 3: sharpness and the edge of stability

Train a small tanh network on two spirals with full-batch gradient descent at two learning rates, and measure the top Hessian eigenvalue every 250 steps.

```python
xs, ys = toy_classification(256)
for lr in [0.5, 1.0]:
    torch.manual_seed(0)
    net = mlp([2, 32, 32, 1], act=nn.Tanh)
    hist = train_gd(net, xs, ys, lr=lr, steps=3000, track_every=250)
    print(f"lr {lr}: 2/lr = {2 / lr:.1f}, peak sharpness {max(h[2] for h in hist):.2f}, final accuracy {accuracy(net, xs, ys):.3f}")
    print("   step  loss   sharpness")
    for s, loss, sharp in hist[::2]:
        print(f"   {s:4d}  {loss:.3f}  {sharp:.2f}")
```

Expected output:

```text
lr 0.5: 2/lr = 4.0, peak sharpness 3.93, final accuracy 0.996
   step  loss   sharpness
    250  0.664  1.85
    750  0.645  2.44
   1250  0.495  3.93
   1750  0.165  2.66
   2250  0.051  2.06
   2750  0.023  1.57
lr 1.0: 2/lr = 2.0, peak sharpness 2.19, final accuracy 1.000
   step  loss   sharpness
    250  0.661  2.19
    750  0.382  2.12
   1250  0.040  1.76
   1750  0.015  1.53
   2250  0.008  1.10
   2750  0.005  0.81
```

Sharpness grows during training until it approaches 2/η, then stops growing: at learning rate 0.5 it peaks at 3.93, just under 4; at 1.0 it reaches 2.19, a little above 2, and is pushed straight back down. A larger learning rate cannot stay in a valley sharper than 2/η, so it ends in a flatter region. Late in training, cross-entropy pushes the logits up and the loss surface flattens again. This is why the learning rate is a regulariser and not just a speed knob, and why warmup helps: early sharpness can exceed 2/η of the target rate.

### Step 4: linear mode connectivity

Train two networks from different random inits, and two that share the first 300 SGD steps and then use different data orders. Walk the straight line between each pair.

```python
def trained(init_seed, data_seed, start=None, steps=3000):
    torch.manual_seed(init_seed)
    net = copy.deepcopy(start) if start is not None else mlp([2, 64, 64, 1])
    train_gd(net, xs, ys, lr=0.2, steps=steps, batch=32, seed=data_seed)
    return net

a, b = trained(0, 1), trained(1, 2)
barrier, path = loss_barrier(a, b, xs, ys)
print(f"different inits: accuracies {accuracy(a, xs, ys):.3f} {accuracy(b, xs, ys):.3f}, barrier {barrier:.3f}")
print("  loss along the path:", " ".join(f"{l:.2f}" for l in path))
torch.manual_seed(0)
start = mlp([2, 64, 64, 1])
train_gd(start, xs, ys, lr=0.2, steps=300, batch=32, seed=5)
c, d = trained(0, 1, start, 2700), trained(0, 2, start, 2700)
barrier, path = loss_barrier(c, d, xs, ys)
print(f"shared first 300 steps: barrier {barrier:.4f}")
print("  loss along the path:", " ".join(f"{l:.2f}" for l in path))
```

Expected output:

```text
different inits: accuracies 0.996 0.996, barrier 1.010
  loss along the path: 0.01 0.06 0.27 0.66 0.91 1.03 0.98 0.62 0.24 0.05 0.02
shared first 300 steps: barrier 0.0004
  loss along the path: 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02
```

Two networks from different inits both solve the task, but halfway between them the loss is worse than chance: they sit in different basins (partly because hidden units can be permuted without changing the function). After a short shared start, the networks stay in one basin, whatever the data order, and every point on the straight line between them is as good as the ends. Fine-tuned copies of one pretrained model are in the same situation, which is why weight averaging, model soups and task arithmetic work.

### Step 5: the lazy regime

Fit 20 points with networks in the NTK parameterisation at three widths, and measure how far the weights and the kernel move.

```python
g = torch.Generator().manual_seed(0)
X = torch.randn(20, 2, generator=g)
X = X / X.norm(dim=1, keepdim=True)
Y = torch.sin(3 * X[:, :1])
for width in [16, 256, 4096]:
    net = NTKParamMLP(2, width)
    start, K0 = copy.deepcopy(net), empirical_ntk(net, X)
    opt = torch.optim.SGD(net.parameters(), 0.5)
    for _ in range(500):
        loss = ((net(X) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"width {width:5d}: train MSE {loss.item():.3f}, weights moved {relative_change(start, net):.3f}, "
          f"kernel moved {kernel_change(K0, empirical_ntk(net, X)):.3f}")
```

Expected output:

```text
width    16: train MSE 0.135, weights moved 0.409, kernel moved 0.513
width   256: train MSE 0.116, weights moved 0.105, kernel moved 0.057
width  4096: train MSE 0.100, weights moved 0.034, kernel moved 0.013
```

All three reach a similar training error, but the widest network does it while moving its weights by about 3% and its kernel by about 1%: it is, to good approximation, a fixed kernel machine, and no features were learned. The narrow network changes its kernel by half, which is feature learning. The NTK limit explains why huge networks optimise easily (the problem becomes convex in function space), and also why it is not the whole story: real networks learn features, and networks frozen at their initial kernel generalise worse.

## Use it

PyTorch has Hessian-vector products built in; check ours against `torch.autograd.functional.hvp`, the building block of sharpness-aware tools and of second-order optimisers.

```python
torch.manual_seed(0)
net = mlp([2, 16, 1], act=nn.Tanh)
params = tuple(net.parameters())
v = torch.randn(n_params(net))
ours = hvp(lambda: bce_loss(net, xs, ys), list(params), v)

def loss_of(*ps):
    return nn.functional.binary_cross_entropy_with_logits(torch.func.functional_call(
        net, {n: p for (n, _), p in zip(net.named_parameters(), ps)}, (xs,)).squeeze(1), ys)

shapes = [p.shape for p in params]
vs = torch.split(v, [p.numel() for p in params])
_, theirs = torch.autograd.functional.hvp(loss_of, params, tuple(t.reshape(s) for t, s in zip(vs, shapes)))
theirs = torch.cat([t.reshape(-1) for t in theirs])
print("max difference:", float((ours - theirs).abs().max()))
```

Expected output:

```text
max difference: 5.960464477539063e-08
```

Sharpness-aware minimisation (SAM, [Foret et al. 2021](#references)) uses the same idea in training: it takes the gradient at a point nudged uphill, steering toward flat minima. PyHessian computes the Hessian spectrum of real networks, and libraries such as `neural-tangents` compute infinite-width kernels exactly.

## Common mistakes

- **Reading universal approximation as "one layer is enough".** It guarantees existence, with a width that can be exponential; it says nothing about learnability or generalisation.
- **Confusing maximum and typical expressivity.** Deep networks *can* have exponentially many regions; random and trained ones usually have far fewer.
- **Measuring sharpness on a mini-batch.** The Hessian of one batch is noisy; compute it on a fixed, large set, and compare sharpness only between models at similar loss, since sharpness changes with the scale of the logits.
- **Averaging weights of independently trained networks.** Without a shared start (or a permutation alignment), the midpoint is a bad network.
- **Taking the NTK as a theory of practical deep learning.** It describes very wide networks in a specific scaling; practical networks move far from their initial kernel, and that movement is feature learning.

## Summary

- ReLU networks are piecewise linear; width adds pieces, depth can multiply them (2^k pieces from 2k units in Telgarsky's construction).
- A shallow network needs about one unit per piece; universal approximation hides an exponential width.
- Expressible is not learnable: gradient descent from random init did not find the 35-parameter sawtooth network.
- Sharpness, the top Hessian eigenvalue, is computed with Hessian-vector products and power iteration; under full-batch GD it rises to about 2/η and stops.
- Networks from a shared start are linearly mode connected; from different inits they are separated by a high barrier.
- Very wide networks in the NTK scaling barely move their weights or kernel: they behave like kernel regression.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems*, 2, 303-314.
- Hornik, K. (1991). Approximation capabilities of multilayer feedforward networks. *Neural Networks*, 4(2), 251-257.
- Hochreiter, S., Schmidhuber, J. (1997). Flat minima. *Neural Computation*, 9(1), 1-42.
- Montúfar, G., Pascanu, R., Cho, K., Bengio, Y. (2014). On the number of linear regions of deep neural networks. *NeurIPS 2014*. https://arxiv.org/abs/1402.1869
- Telgarsky, M. (2016). Benefits of depth in neural networks. *COLT 2016*. https://arxiv.org/abs/1602.04485
- Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., Tang, P. T. P. (2017). On large-batch training for deep learning: generalization gap and sharp minima. *ICLR 2017*. https://arxiv.org/abs/1609.04836
- Garipov, T., Izmailov, P., Podoprikhin, D., Vetrov, D., Wilson, A. G. (2018). Loss surfaces, mode connectivity, and fast ensembling of DNNs. *NeurIPS 2018*. https://arxiv.org/abs/1802.10026
- Draxler, F., Veschgini, K., Salmhofer, M., Hamprecht, F. (2018). Essentially no barriers in neural network energy landscape. *ICML 2018*. https://arxiv.org/abs/1803.00885
- Jacot, A., Gabriel, F., Hongler, C. (2018). Neural tangent kernel: convergence and generalization in neural networks. *NeurIPS 2018*. https://arxiv.org/abs/1806.07572
- Chizat, L., Oyallon, E., Bach, F. (2019). On lazy training in differentiable programming. *NeurIPS 2019*. https://arxiv.org/abs/1812.07956
- Hanin, B., Rolnick, D. (2019). Complexity of linear regions in deep networks. *ICML 2019*. https://arxiv.org/abs/1901.09021
- Frankle, J., Dziugaite, G. K., Roy, D., Carbin, M. (2020). Linear mode connectivity and the lottery ticket hypothesis. *ICML 2020*. https://arxiv.org/abs/1912.05671
- Cohen, J., Kaur, S., Li, Y., Kolter, J. Z., Talwalkar, A. (2021). Gradient descent on neural networks typically occurs at the edge of stability. *ICLR 2021*. https://arxiv.org/abs/2103.00065
- Foret, P., Kleiner, A., Mobahi, H., Neyshabur, B. (2021). Sharpness-aware minimization for efficiently improving generalization. *ICLR 2021*. https://arxiv.org/abs/2010.01412
- Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press. https://udlbook.github.io/udlbook/
