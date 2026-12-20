# 8.13 Generalisation in deep learning

> Track: **Deep** · Time: ~80 min · Prerequisites: [8.12 Why deep networks work](../12-why-deep-networks-work/README.md), [6.3 Bias, variance and overfitting](../../06-classical-ml/03-bias-variance-and-overfitting/README.md), [7.2 VC dimension and generalisation](../../07-statistical-learning-theory/02-vc-dimension-and-generalization/README.md)
>
> You will be able to: show that a network that generalises well can also memorise random labels, explain why that breaks capacity-based bounds, watch a network learn clean labels before noisy ones and use that for early stopping, prove and check that gradient descent from zero finds the minimum-norm solution, reproduce double descent as the parameter count passes the number of training points, and find a lottery ticket by magnitude pruning with rewinding.

**Origin.** The puzzle was stated by [Zhang et al. 2017](#references), who trained standard image networks to fit random labels perfectly. That networks fit clean examples before noisy ones is [Arpit et al. 2017](#references). The implicit bias of gradient descent toward minimum-norm and maximum-margin solutions is [Gunasekar et al. 2017](#references) and [Soudry et al. 2018](#references). Double descent is [Belkin et al. 2019](#references), shown for deep networks by [Nakkiran et al. 2020](#references); benign overfitting is [Bartlett et al. 2020](#references). The lottery ticket hypothesis is [Frankle and Carbin 2019](#references), with rewinding from [Frankle et al. 2020](#references). Flatness and PAC-Bayes bounds that do not break on random labels are [Dziugaite and Roy 2017](#references); the large comparison of generalisation measures is [Jiang et al. 2020](#references). [Prince 2023](#references), chapter 20, surveys the area.

## Why this matters

Classical learning theory ([7.1](../../07-statistical-learning-theory/01-pac-learning/README.md), [7.2](../../07-statistical-learning-theory/02-vc-dimension-and-generalization/README.md)) says a model with far more parameters than data points should overfit. Deep networks do have far more parameters, fit their training data perfectly, and still generalise. Knowing why changes practical decisions: it explains why bigger models often generalise better rather than worse, why early stopping is the right defence against label noise, why the optimiser is part of the model, why a test-set curve can get worse before it gets better as you add parameters, and why most weights of a trained network can be pruned ([12.17](../../12-llms/17-distillation/README.md) compresses models for the same reason).

## Intuition

A network big enough to memorise anything does not memorise when there is structure to learn, because gradient descent finds the simple patterns first: they reduce the loss on many examples at once, while each memorised example helps only itself. Among the many weight settings that fit the data, gradient descent also prefers some (small-norm, flat ones) over others. Capacity says what a model *could* fit; generalisation depends on what training actually finds.

```mermaid
flowchart LR
  data([Training data]):::client --> fit{"Model with more<br/>parameters than examples"}
  fit -->|"real labels"| simple[Gradient descent finds<br/>shared patterns first]:::service
  fit -->|"random labels"| memo[Memorises every example,<br/>slowly]:::risk
  simple -->|"keep training on<br/>noisy labels"| noisefit[Fits the noise too:<br/>test accuracy falls]:::risk
  simple -->|"stop when validation<br/>accuracy peaks"| early[Early-stopped model]:::data
  simple --> bias[Implicit bias: minimum norm,<br/>flat regions]:::service
  bias -->|"parameters ≈ examples"| peak[Interpolation threshold:<br/>test error peaks]:::risk
  bias -->|"far more parameters"| second[Second descent:<br/>test error falls again]:::data
  second --> prune[Most weights removable:<br/>lottery tickets]:::service
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

The same network can memorise or generalise; which one happens depends on the data, on how long training runs, and on the solution gradient descent prefers among all those that fit.

## The idea, precisely

**Why capacity bounds fail.** A uniform bound such as the VC bound holds for every function in the class, so it must hold for the network that memorised random labels, whose test error is 90% on ten classes. Any bound that depends only on the architecture and the sample size is therefore vacuous for networks that can fit random labels. Useful bounds must depend on the data and on the particular solution found (its norm, its flatness, its compressibility).

**Implicit bias of gradient descent.** For underdetermined least squares, $\min_w \tfrac{1}{2n}\lVert Aw - b \rVert^2$ with $A \in \mathbb{R}^{n \times d}$, $d > n$, gradient descent from $w_0 = 0$ updates $w$ by multiples of $A^\top(\cdot)$, so $w$ stays in the row space of $A$. The only interpolating solution in the row space is the minimum-norm one, $w^\star = A^+ b = A^\top(AA^\top)^{-1}b$. From $w_0 \neq 0$ it converges to $w^\star$ plus the component of $w_0$ orthogonal to the row space. For logistic loss on separable data, gradient descent converges in direction to the maximum-margin classifier.

**Double descent.** For minimum-norm regression on $p$ random features with $n$ training points, test error follows the classical U shape for $p < n$, peaks at the interpolation threshold $p \approx n$ (where exactly one solution fits and it is wildly sensitive to noise, with a huge norm), and falls again for $p \gg n$ as the minimum-norm interpolant becomes smoother.

**Lottery tickets.** A dense network contains a sparse subnetwork (a mask $m$) that, trained in isolation from the same early weights $\theta_k$, matches the dense network's accuracy. Found by training, pruning the smallest-magnitude weights, and rewinding the rest to $\theta_k$. The same mask with fresh random weights does worse.

## Build it

The code is in [`src/dl_generalisation.py`](src/dl_generalisation.py). The data are scikit-learn's 8×8 handwritten digits (bundled with the library, no download): 1,000 training images and 797 test images.

### Step 1: the same network memorises random labels

Train a two-layer MLP with 512 units (about 300,000 parameters for 1,000 images) on the real labels and on shuffled labels.

```python
import torch
from dl_generalisation import *

Xtr, ytr, Xte, yte = digits()
shuffled = ytr[torch.randperm(len(ytr), generator=torch.Generator().manual_seed(1))]
for name, labels in [("real labels", ytr), ("shuffled labels", shuffled)]:
    model = net(512)
    hist = train(model, Xtr, labels, epochs=75, eval_sets={"train": (Xtr, labels), "test": (Xte, yte)}, every=15)
    print(f"{name}  ({sum(p.numel() for p in model.parameters())} parameters)")
    for ep, a in hist:
        print(f"  epoch {ep:3d}: train {a['train']:.3f}  test {a['test']:.3f}")
```

Expected output:

```text
real labels  (301066 parameters)
  epoch  15: train 0.997  test 0.974
  epoch  30: train 1.000  test 0.975
  epoch  45: train 1.000  test 0.976
  epoch  60: train 1.000  test 0.976
  epoch  75: train 1.000  test 0.976
shuffled labels  (301066 parameters)
  epoch  15: train 0.373  test 0.094
  epoch  30: train 0.677  test 0.084
  epoch  45: train 0.922  test 0.083
  epoch  60: train 0.984  test 0.108
  epoch  75: train 1.000  test 0.112
```

With real labels the network reaches perfect training accuracy within a few epochs and about 97.5% on test. With shuffled labels it also reaches 100% on the training set, more slowly, and 10% on test (chance). Nothing about the architecture or the parameter count distinguishes the two runs, so no bound built on those alone can explain the first one.

### Step 2: clean labels first, noise later

Flip 30% of the training labels to wrong classes and track three accuracies: on the clean training examples, on the flipped ones (against their wrong labels), and on the test set.

```python
noisy, flipped = corrupt_labels(ytr, 0.3)
model = net(512)
hist = train(model, Xtr, noisy, epochs=100, every=10, eval_sets={
    "clean": (Xtr[~flipped], ytr[~flipped]), "flipped": (Xtr[flipped], noisy[flipped]), "test": (Xte, yte)})
print("epoch  clean  memorised flips  test")
for ep, a in hist:
    print(f"{ep:5d}  {a['clean']:.3f}  {a['flipped']:.3f}            {a['test']:.3f}")
best = max(hist, key=lambda h: h[1]["test"])
print(f"best test accuracy {best[1]['test']:.3f} at epoch {best[0]}, final {hist[-1][1]['test']:.3f}")
```

Expected output:

```text
epoch  clean  memorised flips  test
   10  0.978  0.023            0.937
   20  0.993  0.111            0.922
   30  0.986  0.314            0.887
   40  0.986  0.595            0.814
   50  0.987  0.748            0.778
   60  1.000  0.925            0.768
   70  0.997  0.967            0.777
   80  1.000  0.990            0.754
   90  1.000  1.000            0.758
  100  1.000  1.000            0.753
best test accuracy 0.937 at epoch 10, final 0.753
```

For the first 10 epochs the network fits the clean examples and almost none of the flipped ones, and test accuracy is near its best. Then it starts memorising the flips one by one, and every memorised flip costs test accuracy, down by about 18 points. The signal is learned first because it is shared; noise is learned last because each example must be memorised separately. Early stopping on a clean validation set picks the good model; [8.10](../10-regularization-for-deep-nets/README.md) covers the other defences.

### Step 3: gradient descent picks the minimum-norm solution

A linear model with 100 weights and 20 equations has infinitely many exact solutions. Which one does gradient descent find?

```python
g = torch.Generator().manual_seed(0)
A = torch.randn(20, 100, generator=g, dtype=torch.float64)
b = torch.randn(20, generator=g, dtype=torch.float64)
w_gd = gd_least_squares(A, b, lr=0.05, steps=5000)
w_min = torch.linalg.pinv(A) @ b
print(f"from zero:   residual {float((A @ w_gd - b).norm()):.1e}, norm {float(w_gd.norm()):.4f}, "
      f"distance to the minimum-norm solution {float((w_gd - w_min).norm()):.1e}")
w0 = torch.randn(100, generator=g, dtype=torch.float64)
w_r = gd_least_squares(A, b, lr=0.05, steps=5000, w0=w0)
P = torch.linalg.pinv(A) @ A
print(f"from random: residual {float((A @ w_r - b).norm()):.1e}, norm {float(w_r.norm()):.4f}, "
      f"equals w_min + (I - P) w0: {torch.allclose(w_r, w_min + w0 - P @ w0, atol=1e-8)}")
```

Expected output:

```text
from zero:   residual 3.9e-16, norm 0.6384, distance to the minimum-norm solution 1.9e-15
from random: residual 5.9e-15, norm 9.5378, equals w_min + (I - P) w0: True
```

Both runs fit the data exactly, but only the one started from zero finds the smallest solution; the other keeps the part of its initial weights that the data never touch. Nobody added a norm penalty: the optimiser and the initialisation chose. In deep networks the bias is harder to state, but it is the same phenomenon, and it is why initialisation scale and optimiser choice change test accuracy, not just training speed.

### Step 4: double descent

Fit 300 training digits (20% of labels flipped) with minimum-norm regression on a growing number of random ReLU features.

```python
noisy300, _ = corrupt_labels(ytr[:300], 0.2)
print("features  test error  train error  weight norm")
for p, test_err, train_err, norm in double_descent_curve(Xtr[:300], noisy300, Xte, yte,
                                                         [20, 50, 100, 200, 280, 300, 320, 400, 1000, 3000, 10000]):
    print(f"{p:8d}  {test_err:10.3f}  {train_err:11.3f}  {norm:11.1f}")
```

Expected output:

```text
features  test error  train error  weight norm
      20       0.340        0.353          4.9
      50       0.205        0.253         11.0
     100       0.213        0.153        188.7
     200       0.381        0.027        102.3
     280       0.706        0.000        601.1
     300       0.708        0.000       1050.6
     320       0.839        0.000        537.3
     400       0.666        0.000         69.5
    1000       0.346        0.000         15.8
    3000       0.247        0.000          7.3
   10000       0.253        0.000          3.8
```

Up to about 50 features the curve is the classical U: more features help. Then test error climbs to a peak of 84% right where the number of features passes the number of training points (300), the only point where a unique solution fits all labels, noise included, and it needs a huge norm to do so. Past the threshold the model still fits every training label, yet test error falls back as the minimum-norm interpolant gets smoother. With 10,000 features it is back within five points of the best small model, while interpolating every noisy label. This is why "more parameters than data" is not a reason to expect overfitting, and why a model sized near the threshold can be the worst choice. [6.3](../../06-classical-ml/03-bias-variance-and-overfitting/README.md) shows the same curve with plain least squares.

### Step 5: lottery tickets

Train a dense network, prune the smallest weights, and retrain the sparse network from the weights it had after one epoch, or from fresh random weights with the same mask.

```python
print("sparsity  dense  ticket (rewound)  same mask, random init")
for sparsity in [0.8, 0.9, 0.95]:
    dense, ticket, rand = lottery_ticket(Xtr, ytr, Xte, yte, sparsity, epochs=20)
    print(f"{sparsity:8.2f}  {dense:.3f}  {ticket:.3f}             {rand:.3f}")
```

Expected output:

```text
sparsity  dense  ticket (rewound)  same mask, random init
    0.80  0.965  0.969             0.947
    0.90  0.965  0.961             0.939
    0.95  0.965  0.942             0.903
```

With 80% or 90% of the weights removed, the rewound ticket matches the dense network, while the same mask with random weights loses two to three points; at 95% the ticket starts to slip too, but the random reinit loses twice as much. The surviving weights matter together with their early values: the mask alone is not enough. Most of a trained network's parameters are not needed to represent the solution, only to find it.

## Use it

PyTorch ships pruning utilities; global magnitude pruning with `torch.nn.utils.prune` gives the same mask as ours.

```python
import torch.nn.utils.prune as prune

model = net(256)
train(model, Xtr, ytr, epochs=10)
ours = magnitude_masks(model, 0.9)
linears = [(m, "weight") for m in model if isinstance(m, torch.nn.Linear)]
prune.global_unstructured(linears, pruning_method=prune.L1Unstructured, amount=0.9)
theirs = [m.weight_mask for m, _ in linears]
print("masks agree:", all(torch.equal(o, t) for o, t in zip(ours.values(), theirs)))
print(f"test accuracy after pruning 90% without retraining: {acc(model, Xte, yte):.3f}")
```

Expected output:

```text
masks agree: True
test accuracy after pruning 90% without retraining: 0.824
```

Unstructured sparsity rarely speeds up dense hardware by itself; structured pruning (whole channels or heads), quantisation and distillation are what shrink production models, and [14.7](../../14-ml-production/07-edge-deployment/README.md) and [12.17](../../12-llms/17-distillation/README.md) cover them.

## Common mistakes

- **Using parameter counts to predict overfitting.** A network that memorises random labels and one that generalises can have identical size. Measure on held-out data.
- **Training to zero loss on noisy labels.** The network will memorise the noise; stop on a clean validation set, or use a noise-robust loss.
- **Ignoring the optimiser and initialisation.** They choose among the solutions that fit, and so they change test accuracy.
- **Sizing a model at the interpolation threshold.** Test error peaks when parameters ≈ examples; go smaller with regularisation or much larger.
- **Expecting a random sparse network to train as well as a ticket.** The mask and the early weights work together.
- **Trusting one generalisation measure.** Norm and margin bounds often fail to rank models correctly; Jiang et al. found sharpness-based measures among the more predictive, but none is reliable alone.

## Summary

- The same network fits real labels and random labels perfectly; generalisation cannot come from capacity alone.
- Networks learn shared structure first and memorise noise last, which is why early stopping works.
- Gradient descent from zero converges to the minimum-norm interpolating solution: an implicit regulariser.
- Test error peaks when the parameter count reaches the number of training points and falls again beyond it (double descent).
- Pruning by magnitude and rewinding finds sparse lottery tickets that match the dense network; the same mask with random weights does worse.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Zhang, C., Bengio, S., Hardt, M., Recht, B., Vinyals, O. (2017). Understanding deep learning requires rethinking generalization. *ICLR 2017*. https://arxiv.org/abs/1611.03530
- Arpit, D. et al. (2017). A closer look at memorization in deep networks. *ICML 2017*. https://arxiv.org/abs/1706.05394
- Dziugaite, G. K., Roy, D. M. (2017). Computing nonvacuous generalization bounds for deep (stochastic) neural networks with many more parameters than training data. *UAI 2017*. https://arxiv.org/abs/1703.11008
- Gunasekar, S., Woodworth, B., Bhojanapalli, S., Neyshabur, B., Srebro, N. (2017). Implicit regularization in matrix factorization. *NeurIPS 2017*. https://arxiv.org/abs/1705.09280
- Soudry, D., Hoffer, E., Nacson, M. S., Gunasekar, S., Srebro, N. (2018). The implicit bias of gradient descent on separable data. *JMLR*, 19. https://arxiv.org/abs/1710.10345
- Belkin, M., Hsu, D., Ma, S., Mandal, S. (2019). Reconciling modern machine-learning practice and the classical bias-variance trade-off. *PNAS*, 116(32). https://arxiv.org/abs/1812.11118
- Frankle, J., Carbin, M. (2019). The lottery ticket hypothesis: finding sparse, trainable neural networks. *ICLR 2019*. https://arxiv.org/abs/1803.03635
- Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., Sutskever, I. (2020). Deep double descent: where bigger models and more data hurt. *ICLR 2020*. https://arxiv.org/abs/1912.02292
- Bartlett, P. L., Long, P. M., Lugosi, G., Tsigler, A. (2020). Benign overfitting in linear regression. *PNAS*, 117(48). https://arxiv.org/abs/1906.11300
- Frankle, J., Dziugaite, G. K., Roy, D., Carbin, M. (2020). Linear mode connectivity and the lottery ticket hypothesis. *ICML 2020*. https://arxiv.org/abs/1912.05671
- Jiang, Y., Neyshabur, B., Mobahi, H., Krishnan, D., Bengio, S. (2020). Fantastic generalization measures and where to find them. *ICLR 2020*. https://arxiv.org/abs/1912.02178
- Prince, S. J. D. (2023). *Understanding Deep Learning*, chapter 20. MIT Press. https://udlbook.github.io/udlbook/
