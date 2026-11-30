# 8.11 Training recipes and debugging

> Track: **Core** · Time: ~80 min · Prerequisites: [8.5 PyTorch essentials](../05-pytorch-essentials/README.md), [8.6 Loss functions](../06-loss-functions/README.md), [8.8 Optimizers](../08-optimizers/README.md)
>
> You will be able to: run the overfit-one-batch test, find a learning rate with a range test, build warmup and cosine schedules and match them to `torch.optim.lr_scheduler`, read loss curves and gradient norms, and recognize five classic training bugs because you have reproduced each one on a tiny model.

**Origin.** The habit of building a network up from a tiny, checkable version, starting with overfitting a handful of examples, is laid out in Andrej Karpathy's blog post "A Recipe for Training Neural Networks" ([Karpathy 2019](#references)). The learning-rate range test comes from [Smith (2017)](#references). Cosine decay with restarts is from [Loshchilov and Hutter (2017)](#references), and linear warmup was popularized for large-batch training by [Goyal et al. (2017)](#references). Gradient-norm clipping for recurrent networks is from [Pascanu, Mikolov and Bengio (2013)](#references).

## Why this matters

A network that trains badly gives no error message. The loss is a number that does not go down, or goes down and then up, or looks fine while the accuracy is wrong, and the causes range from one missing line (`optimizer.zero_grad()`) to a wrong learning rate to a data problem. Without a method you change five things at once and learn nothing. This chapter gives you the method: a short sequence of checks, each of which rules one family of causes in or out, and a lab where every classic bug is reproduced on a network small enough to train in a fraction of a second, so that you recognize it by its symptoms later.

## Intuition

Debugging a network is debugging a pipeline whose parts you cannot inspect directly, so you test them in order of how much they can break everything else:

```mermaid
flowchart LR
    A["Data and labels<br/>look at examples"] --> B["Loss at init<br/>about ln K?"]
    B --> C["Overfit one batch<br/>loss to about 0?"]
    C --> D["LR range test<br/>pick a rate"]
    D --> E["Train with schedule<br/>watch train and val"]
    E --> F["Read the curves<br/>and gradient norms"]
```

Each stage has a failure it catches. If the first loss is far from ln K (K classes), the output layer or the loss is wrong. If one batch cannot be driven to zero loss, the model, loss, or optimizer wiring is wrong, because a network with enough parameters can memorize 16 examples. If that works but the full data does not train, the learning rate, the schedule or the data pipeline is the suspect. Only when training loss falls do the gap between training and validation loss, and the shape of the curves, tell you about generalization. The rest of the chapter makes each of these checks concrete.

## The idea, precisely

Notation as in [8.8](../08-optimizers/README.md): θ are the parameters, g_t the mini-batch gradient at step t (counting from 0), η the learning rate, K the number of classes.

**Loss at initialization.** A classifier whose outputs are close to uniform has cross-entropy −ln(1/K) = ln K: 2.303 for K = 10. A correctly initialized network starts near that value. A much larger first loss means over-confident random logits (initial weights too big, see [8.7](../07-activations-and-initialization/README.md)); a loss that never leaves ln K means the network has learned nothing beyond the class frequencies.

**Learning-rate range test.** Start at a tiny η and multiply it by a constant factor every mini-batch, so that η_t = η_min (η_max/η_min)^(t/(T−1)) for T steps, recording a smoothed loss. The loss stays flat while η is too small, falls fastest in the useful range, and blows up once η is too large. A common rule of thumb, used in the code below, is to take the rate at the lowest smoothed loss and divide by 10: the lowest point is already at the edge of instability.

**Warmup and cosine decay.** At the start of training, the second-moment estimates of Adam ([8.8](../08-optimizers/README.md)) rest on very few gradients and the early gradients of a freshly initialized network are unrepresentative, so a full-size η can do damage; warmup raises η from near zero to its base value η_base over W steps. After warmup, a cosine decay lowers it smoothly to η_min over the remaining T − W steps. The rule used in this chapter, for step t = 0, 1, ..., T − 1:

```text
η_t = η_base · (t + 1) / W                                          for t < W
η_t = η_min + (η_base − η_min) · (1 + cos(π p)) / 2,  p = (t − W) / (T − W)   for t ≥ W
```

Decay matters because a constant η leaves the parameters bouncing around a minimum with a radius set by the gradient noise ([8.8](../08-optimizers/README.md)); shrinking η shrinks that radius.

**Gradient norm and clipping.** The global gradient norm is ‖g‖ = √(Σ over all parameters of g²). Watching it per step is the cheapest health monitor: a healthy run has a smooth, slowly changing norm; spikes precede loss spikes; a norm of exactly 0 or NaN means dead or broken. Clipping rescales the whole gradient when its norm exceeds a threshold c:

```text
g ← g · min(1, c / (‖g‖ + ε))
```

The direction is unchanged and only the length is capped, so one freak batch cannot throw the parameters far away. A second diagnostic is the update ratio η‖g‖/‖w‖ per weight matrix w: for plain SGD it is the relative size of one step. Around 10⁻³ is a typical healthy value, a rule of thumb rather than a law.

**Train, validation, and what the gap means.** Let L_train and L_val be the mean losses on training and held-out data. Four regimes cover most curves ([Part 7](../../07-statistical-learning-theory/README.md) gives the theory):

| What you see | Usual reading | First things to try |
|---|---|---|
| Both losses flat near their starting value | η too small, or a bug (frozen weights, wrong loss) | Overfit one batch, LR range test |
| Loss jumps up, becomes NaN, or stays at chance after an initial move | η too large | Lower η, warmup, clipping |
| Both fall, then plateau high and close together | Underfitting: too little capacity or training | Wider net, more steps, higher η |
| Train keeps falling, val falls then flattens or rises | Overfitting: the gap is the problem | More data, regularization ([8.10](../10-regularization-for-deep-nets/README.md)), early stopping |

## Build it

All the code is in [`src/training_recipes.py`](src/training_recipes.py); it uses PyTorch with tiny MLPs on the 8×8 digits data, 1,000 images for training and 797 for validation, pixels scaled to [0, 1]. Every experiment is seeded and reruns to the same numbers (to the printed digits, on CPU).

### Step 1: loss at initialization and overfit one batch

```python
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training_recipes import (digits_tensors, make_mlp, evaluate, fit, lr_range_test, suggest_lr,
                              warmup_cosine, global_grad_norm, clip_global_norm, update_ratio,
                              softmax_before_cross_entropy, best_possible_double_softmax_loss, fit_regression, regression_data)

Xtr, ytr, Xva, yva = digits_tensors(n_train=1000)
print("train", tuple(Xtr.shape), "validation", tuple(Xva.shape), " chance loss ln 10 =", round(float(np.log(10)), 3))

model = make_mlp((64,))
print("loss of an untrained network:", round(evaluate(model, Xva, yva)[0], 3))
```

Expected output:

```text
train (1000, 64) validation (797, 64)  chance loss ln 10 = 2.303
loss of an untrained network: 2.312
```

Close to ln 10. Now take the first 16 images and train on only them, full batch, with Adam at 10⁻². Run it once with the correct loss and once with the double-softmax bug of Step 6 (softmax applied before `cross_entropy`, which applies log-softmax itself):

```python
x16, y16 = Xtr[:16], ytr[:16]
for name, loss_fn in [("correct loss", F.cross_entropy), ("softmax before cross_entropy", softmax_before_cross_entropy)]:
    model = make_mlp((64,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    h = fit(model, opt, x16, y16, steps=100, loss_fn=loss_fn)
    print(f"{name:>28}: loss at step 1, 10, 50, 100 = "
          f"{h['loss'][0]:.3f} {h['loss'][9]:.3f} {h['loss'][49]:.3f} {h['loss'][99]:.4f}"
          f"   train accuracy {evaluate(model, x16, y16)[1]:.2f}")
print("floor of the buggy loss, log(1 + 9/e) =", round(best_possible_double_softmax_loss(10), 3))
```

Expected output:

```text
                correct loss: loss at step 1, 10, 50, 100 = 2.292 0.867 0.001 0.0006   train accuracy 1.00
softmax before cross_entropy: loss at step 1, 10, 50, 100 = 2.301 1.909 1.641 1.6406   train accuracy 0.81
floor of the buggy loss, log(1 + 9/e) = 1.461
```

A 64-unit network has more than 4,000 parameters and 16 examples to memorize, so the loss must go to nearly 0 and the accuracy to 1.00. The buggy version cannot: its loss has a floor (and its accuracy stalls below 1.00), because probabilities lie in [0, 1] and the second softmax cannot make the true class more than e times as likely as each wrong one. This is the point of the test: a single batch has no generalization, no data pipeline, and no noise, so any failure to reach about 0 is a wiring bug and not a modelling problem.

### Step 2: the learning-rate range test

`lr_range_test` sweeps η from 10⁻⁵ to 10 over 100 mini-batches of 64 and stops early if the smoothed loss exceeds four times its best value. Run it for SGD with momentum 0.9 and for Adam, and print the smoothed loss at a few rates:

```python
makers = {"SGD momentum 0.9": lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9),
          "Adam": lambda p, lr: torch.optim.Adam(p, lr=lr)}
found = {}
for name, mk in makers.items():
    lrs, losses = lr_range_test(lambda: make_mlp((64,)), mk, Xtr, ytr, lr_min=1e-5, lr_max=10.0, steps=100)
    found[name] = suggest_lr(lrs, losses)
    probe = [int(np.argmin(np.abs(np.log10(lrs) - e))) for e in (-4, -3, -2, -1, 0) if lrs[-1] >= 10.0 ** e * 0.9]
    cells = "  ".join(f"{lrs[i]:.0e}: {losses[i]:.2f}" for i in probe)
    print(f"{name:>17}: swept {len(lrs)} steps up to lr {lrs[-1]:.2f}; lowest loss at lr {lrs[np.argmin(losses)]:.3f}, "
          f"suggested {found[name]:.4f}\n{'':>19}{cells}")
```

Expected output:

```text
 SGD momentum 0.9: swept 93 steps up to lr 3.76; lowest loss at lr 0.705, suggested 0.0705
                   9e-05: 2.32  1e-03: 2.31  9e-03: 2.30  1e-01: 2.12  1e+00: 1.19
             Adam: swept 87 steps up to lr 1.63; lowest loss at lr 0.152, suggested 0.0152
                   9e-05: 2.32  1e-03: 2.29  9e-03: 2.09  1e-01: 0.89  1e+00: 2.84
```

The two curves have the same shape (flat, a drop, a blow-up) in different places, as [8.8](../08-optimizers/README.md) predicted. Check that the suggested rate beats rates a factor of 100 below and 10 above it, by training a fresh network for 300 steps at each:

```python
for name, base in found.items():
    row = []
    for factor in (0.01, 1.0, 10.0):
        model = make_mlp((64,))
        mk = makers[name]
        opt = mk(list(model.parameters()), base * factor)
        h = fit(model, opt, Xtr, ytr, steps=300, batch_size=64)
        row.append(f"lr {base * factor:.4f}: {np.mean(h['loss'][-30:]):.3f}")
    print(f"{name:>17}  mean training loss over the last 30 steps -> " + "   ".join(row))
```

Expected output:

```text
 SGD momentum 0.9  mean training loss over the last 30 steps -> lr 0.0007: 2.190   lr 0.0705: 0.059   lr 0.7055: 0.266
             Adam  mean training loss over the last 30 steps -> lr 0.0002: 1.875   lr 0.0152: 0.021   lr 0.1520: 0.458
```

The suggested value is a starting point, not an optimum: it was found from a 100-step sweep on a different random stream. In both rows it trains far better than a rate 100 times smaller and better than one 10 times larger; that is all the test promises, a rate in the right decade before a proper search.

### Step 3: warmup and cosine decay

First the schedule itself, a handful of values for T = 300 steps, W = 30, η_base = 0.03:

```python
T, W, base = 300, 30, 0.03
for t in (0, 14, 29, 30, 100, 165, 299):
    print(f"step {t:3d}: lr {warmup_cosine(t, T, W, base):.5f}")
```

Expected output:

```text
step   0: lr 0.00100
step  14: lr 0.01500
step  29: lr 0.03000
step  30: lr 0.03000
step 100: lr 0.02529
step 165: lr 0.01500
step 299: lr 0.00000
```

Now train the same two-hidden-layer network with Adam at the same base rate under three schedules (constant, cosine only, warmup plus cosine) and report the training loss of the last 10 steps and the validation loss and accuracy:

```python
for name, W_ in [("constant", None), ("cosine", 0), ("warmup 30 + cosine", 30)]:
    model = make_mlp((64, 64))
    opt = torch.optim.Adam(model.parameters(), lr=base)
    sched = None if W_ is None else (lambda t, W_=W_: warmup_cosine(t, T, W_, base))
    h = fit(model, opt, Xtr, ytr, steps=T, batch_size=64, schedule=sched)
    vl, va = evaluate(model, Xva, yva)
    print(f"{name:>18}: train loss {np.mean(h['loss'][-10:]):.3f}   val loss {vl:.3f}   val acc {va:.3f}")
```

Expected output:

```text
          constant: train loss 0.054   val loss 0.244   val acc 0.945
            cosine: train loss 0.003   val loss 0.076   val acc 0.976
warmup 30 + cosine: train loss 0.002   val loss 0.056   val acc 0.982
```

Decay is the larger effect here: with a constant η = 0.03, Adam's parameters keep bouncing, while decaying to zero lets them settle. Warmup helps a little on this tiny network, and this is a single seed, so do not read more into the gap between the last two rows than that. Warmup earns its keep on deep or large-batch networks and Transformers, where the first updates are the most dangerous ([Goyal et al. 2017](#references)).

### Step 4: reading loss curves

Five runs of the same architecture family on the same data, each with a different problem built in. Every run takes 300 mini-batch steps of 64 images; the overfitting run trains a wide network on 60 images for 600 steps. `fit` logs validation loss every 50 steps.

```python
runs = {
    "healthy":      dict(hidden=(64,), lr=0.1, n=1000, steps=300),
    "lr too small": dict(hidden=(64,), lr=0.001, n=1000, steps=300),
    "lr too large": dict(hidden=(64,), lr=3.0, n=1000, steps=300),
    "underfitting": dict(hidden=(2,), lr=0.1, n=1000, steps=300),
    "overfitting":  dict(hidden=(256, 256), lr=0.1, n=60, steps=600),
}
print(f"{'run':>13} {'train loss':>11} {'val loss':>9} {'best val':>9} {'val acc':>8}")
for name, r in runs.items():
    model = make_mlp(r["hidden"])
    opt = torch.optim.SGD(model.parameters(), lr=r["lr"])
    h = fit(model, opt, Xtr[:r["n"]], ytr[:r["n"]], steps=r["steps"], batch_size=64 if r["n"] > 64 else r["n"],
            Xval=Xva, yval=yva, val_every=50)
    print(f"{name:>13} {np.mean(h['loss'][-10:]):11.3f} {h['val_loss'][-1]:9.3f} {min(h['val_loss']):9.3f} {h['val_acc'][-1]:8.3f}")
```

Expected output:

```text
          run  train loss  val loss  best val  val acc
      healthy       0.306     0.315     0.315    0.922
 lr too small       2.292     2.294     2.294    0.138
 lr too large       2.315     2.326     2.307    0.098
 underfitting       1.930     1.944     1.944    0.207
  overfitting       0.009     0.397     0.391    0.867
```

How to read the rows:

- **Healthy.** Train and validation loss both fall and end close together; validation accuracy is high.
- **Learning rate too small.** After 300 steps the loss has barely left ln 10 = 2.303. The curve is smooth and nearly flat: nothing is wrong except speed. The range test of Step 2 shows this at a glance.
- **Learning rate too large.** The loss stays at about ln 10 and accuracy at chance (0.1): each update overshoots, so the network never settles. In other runs the signature is a loss that rises or turns to NaN, but the diagnosis is the same: lower η, add warmup or clipping.
- **Underfitting.** A two-unit bottleneck cannot represent ten classes. The training loss is itself high and validation is no better: when the training loss is bad, no amount of regularization will help; the model or the optimization is the limit.
- **Overfitting.** The training loss is near zero and the validation loss is more than 40 times higher. Here the validation loss has flattened (best 0.391, last 0.397); in longer runs it often climbs after its minimum, which is the argument for early stopping and for the regularizers of [8.10](../10-regularization-for-deep-nets/README.md).

### Step 5: gradient norms and clipping

Train at a learning rate that is too high for plain SGD (η = 1.5) twice, once raw and once clipping the global gradient norm to 1. The history records the norm before clipping:

```python
for clip in (None, 1.0):
    model = make_mlp((64,))
    opt = torch.optim.SGD(model.parameters(), lr=1.5)
    h = fit(model, opt, Xtr, ytr, steps=300, batch_size=64, clip=clip)
    vl, va = evaluate(model, Xva, yva)
    print(f"clip={clip}: train loss at steps 1, 31, 61, ... = {np.round(h['loss'][::30], 2)}")
    print(f"           largest gradient norm {max(h['grad_norm']):.2f}   val loss {vl:.3f}   val acc {va:.3f}")
```

Expected output:

```text
clip=None: train loss at steps 1, 31, 61, ... = [2.32 1.58 1.97 0.92 2.   1.9  1.52 2.06 1.36 1.77]
           largest gradient norm 4.69   val loss 1.902   val acc 0.213
clip=1.0: train loss at steps 1, 31, 61, ... = [2.32 0.65 0.57 0.09 0.1  0.03 0.02 0.02 0.02 0.02]
           largest gradient norm 2.12   val loss 0.077   val acc 0.975
```

Without clipping, the run never settles; with the same η, clipping to norm 1 turns it into a run that trains. Note that the largest raw gradient norm is only a few units: clipping acts on the occasional large steps, not on typical ones, which is why it can rescue a run without slowing a healthy one (a clip value that is below the typical norm would slow everything). A sensible way to choose c is to log the norms of a healthy run and set c a few times above their median.

The update ratio η‖g‖/‖w‖ per weight matrix, measured on the first mini-batch of a fresh two-hidden-layer network at η = 0.1:

```python
model = make_mlp((64, 64))
F.cross_entropy(model(Xtr[:64]), ytr[:64]).backward()
print("global gradient norm:", round(global_grad_norm(list(model.parameters())), 3))
for name, ratio in update_ratio(model, lr=0.1).items():
    print(f"  {name:10s} update ratio {ratio:.4f}")
```

Expected output:

```text
global gradient norm: 0.215
  0.weight   update ratio 0.0027
  2.weight   update ratio 0.0022
  4.weight   update ratio 0.0050
```

All three layers change by a few thousandths of their size per step: a balanced, healthy picture. A layer whose ratio is a hundred times smaller than the others is barely learning (vanishing gradients, a frozen layer, dead units); a hundred times larger is being rewritten each step.

### Step 6: five classic bugs, each reproduced

Each bug below is a one-line mistake, trains without any error, and has a symptom you can test for.

**Bug 1: forgetting `zero_grad()`.** PyTorch's `backward()` adds to `.grad`, so without `zero_grad()` each step uses the sum of all gradients so far. The `fit` function has a switch for it. Compare at η = 0.5, a rate at which plain SGD still trains when the gradients are reset, and look at the gradient norm:

```python
for zero in (True, False):
    model = make_mlp((64,))
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    h = fit(model, opt, Xtr, ytr, steps=100, batch_size=64, zero_grad=zero)
    vl, va = evaluate(model, Xva, yva)
    print(f"zero_grad={zero!s:5}: grad norm at steps 1, 21, 41, 61, 81 = {np.round(h['grad_norm'][::20], 1)}"
          f"   val loss {vl:.3f}  val acc {va:.3f}")
```

Expected output:

```text
zero_grad=True : grad norm at steps 1, 21, 41, 61, 81 = [0.4 0.8 0.8 1.1 0.8]   val loss 0.222  val acc 0.927
zero_grad=False: grad norm at steps 1, 21, 41, 61, 81 = [0.4 4.4 7.2 9.1 9.7]   val loss 1.506  val acc 0.703
```

Symptom: the reported gradient norm climbs steadily (it is a growing sum of noisy gradients) and the loss is erratic; with a smaller η it can even look like fast progress for a while, which is what makes the bug easy to miss. Test: print `global_grad_norm` for a few steps and expect it to stay roughly constant.

**Bug 2: forgetting `model.eval()`.** Dropout randomly zeroes activations during training. If you evaluate in train mode, predictions are noisy and worse. Train a network with dropout 0.5, then evaluate it both ways:

```python
model = make_mlp((128,), p_drop=0.5)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
fit(model, opt, Xtr, ytr, steps=300, batch_size=64)
with torch.no_grad():
    model.train()
    acc_train_mode = [(model(Xva).argmax(1) == yva).float().mean().item() for _ in range(3)]
    a, b = model(Xva[:1]), model(Xva[:1])
    model.eval()
    acc_eval_mode = [(model(Xva).argmax(1) == yva).float().mean().item() for _ in range(3)]
    c, d = model(Xva[:1]), model(Xva[:1])
print("train mode accuracy, 3 evaluations:", np.round(acc_train_mode, 3))
print("eval mode accuracy,  3 evaluations:", np.round(acc_eval_mode, 3))
print("same image twice, max output difference: train mode", round((a - b).abs().max().item(), 3),
      " eval mode", (c - d).abs().max().item())
```

Expected output:

```text
train mode accuracy, 3 evaluations: [0.95  0.946 0.954]
eval mode accuracy,  3 evaluations: [0.977 0.977 0.977]
same image twice, max output difference: train mode 4.088  eval mode 0.0
```

Symptoms: the same input gives different outputs on two calls, and validation accuracy is lower and jumps between evaluations. The same mistake with `BatchNorm` is worse: in train mode it normalizes with the statistics of the current batch and updates its running averages with your validation data ([8.9](../09-normalization/README.md)). The mirror-image bug, calling `eval()` for validation and never `train()` again, silently turns dropout off for the rest of training; `fit` always calls `train()` and `evaluate` restores the mode it found.

**Bug 3: wrong inputs to the loss.** `F.cross_entropy` expects raw logits and applies log-softmax itself. Passing probabilities from a softmax layer still trains, but slowly and to a worse place:

```python
for name, loss_fn in [("raw logits", F.cross_entropy), ("softmax first", softmax_before_cross_entropy)]:
    model = make_mlp((64,))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    h = fit(model, opt, Xtr, ytr, steps=300, batch_size=64, loss_fn=loss_fn)
    vl, va = evaluate(model, Xva, yva)       # evaluate always applies the correct loss
    print(f"{name:>13}: final training loss {np.mean(h['loss'][-10:]):.3f}   val acc {va:.3f}")
print("the buggy loss cannot go below", round(best_possible_double_softmax_loss(10), 3))
```

Expected output:

```text
   raw logits: final training loss 0.034   val acc 0.974
softmax first: final training loss 1.596   val acc 0.886
the buggy loss cannot go below 1.461
```

Symptom: the training loss stalls at a value that is a suspicious distance above 0 (here above 1.46), while accuracy is still decent, because the ranking of the outputs is intact and only the loss's gradients are squashed. Test: overfit one batch (Step 1). Related bugs of the same family: `nn.NLLLoss` on raw logits instead of log-probabilities, `BCELoss` on logits instead of `BCEWithLogitsLoss`, class indices passed as floats or one-hot where indices are expected.

**Bug 4: shapes that broadcast silently.** A regression model outputs shape (n, 1) and the targets have shape (n,). Subtraction broadcasts them to (n, n), so every prediction is compared with every target. PyTorch's `mse_loss` raises only a warning, which scripts often hide. Fit y = 3 x₁ − 2 x₂ + 1 with a linear layer, once with matching shapes and once with the bug:

```python
for bug in (False, True):
    reported, true_mse = fit_regression(shape_bug=bug)
    print(f"shape bug {bug!s:5}: loss the training loop saw {reported:8.4f}   true mean squared error {true_mse:8.4f}")
print("variance of y (divide by n):", round(float(regression_data()[1].var(unbiased=False)), 4))
```

Expected output:

```text
shape bug False: loss the training loop saw   0.0117   true mean squared error   0.0117
shape bug True : loss the training loop saw  10.3730   true mean squared error  10.3730
variance of y (divide by n): 10.373
```

With the bug the model learns the mean of y (the best constant prediction for the (n, n) loss) and the reported loss equals the variance of y (dividing by n), so the model never uses its input. Test: assert `pred.shape == target.shape` before the loss, and check against a trivial baseline (predict the mean) after training. Anything near the baseline means the model learned nothing.

**Bug 5: unshuffled data.** If the file is sorted by label (or by time, or by source) and you cut mini-batches from it in order, each batch contains mostly one class, and every step drags the model towards the class of that batch:

```python
order = torch.argsort(ytr)                        # sorted by label
for name, X_, y_, shuffle in [("shuffled", Xtr, ytr, True), ("sorted, no shuffle", Xtr[order], ytr[order], False)]:
    model = make_mlp((64,))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    h = fit(model, opt, X_, y_, steps=300, batch_size=64, shuffle=shuffle)
    vl, va = evaluate(model, Xva, yva)
    print(f"{name:>18}: val loss {vl:.3f}  val acc {va:.3f}   mean |loss jump| between steps {np.mean(np.abs(np.diff(h['loss']))):.3f}")
```

Expected output:

```text
          shuffled: val loss 0.315  val acc 0.922   mean |loss jump| between steps 0.052
sorted, no shuffle: val loss 0.577  val acc 0.821   mean |loss jump| between steps 0.301
```

Symptom: a jagged training loss that jumps between steps (each batch is a different class) and worse validation results at the same step count. The `DataLoader(..., shuffle=True)` flag, or a `randperm` each epoch, is the whole cure.

### Step 7: is a network worth it here?

Debugging a network is pointless if a much simpler model would do. On a small table of numbers, the honest comparison is easy to run. We use the diabetes data (442 patients, 10 measurements, a disease-progression score as the target), a 25% test split, and three models:

- OLS on the standardized inputs (11 parameters).
- A lasso whose penalty is chosen by 5-fold cross-validation ([6.4](../../06-classical-ml/04-regularization/README.md)).
- A one-hidden-layer MLP with 64 ReLU units and dropout 0.3, trained by Adam with weight decay on 80% of the training rows. We stop at the epoch with the lowest loss on the other 20% (early stopping, [8.10](../10-regularization-for-deep-nets/README.md)).

```python
import warnings
from diabetes_deep import diabetes_split, fit_lasso_cv, fit_mlp, fit_ols, scores

warnings.filterwarnings("ignore")
rows = {"OLS": [], "lasso (CV)": [], "MLP": []}
for split_seed in range(5):
    Xd_tr, Xd_te, yd_tr, yd_te = diabetes_split(split_seed)
    ols_d, lasso_d = fit_ols(Xd_tr, yd_tr), fit_lasso_cv(Xd_tr, yd_tr)
    mlp_predict, epochs_kept, n_params = fit_mlp(Xd_tr, yd_tr, seed=split_seed)
    rows["OLS"].append(scores(yd_te, ols_d.predict(Xd_te)))
    rows["lasso (CV)"].append(scores(yd_te, lasso_d.predict(Xd_te)))
    rows["MLP"].append(scores(yd_te, mlp_predict(Xd_te)))
    if split_seed == 0:
        n_nonzero = int(np.count_nonzero(lasso_d.coef_))
        first = {"epochs": epochs_kept, "params": n_params}
print(f"{'model':<12} {'test MAE (mean of 5 splits)':>28} {'test R^2':>9}")
for name, res in rows.items():
    print(f"{name:<12} {np.mean([r['mae'] for r in res]):>28.1f} {np.mean([r['r2'] for r in res]):>9.3f}")
print(f"first split: lasso keeps {n_nonzero} of 10 coefficients; the MLP has {first['params']} parameters "
      f"and early stopping kept epoch {first['epochs']}")
```

Expected output:

```text
model         test MAE (mean of 5 splits)  test R^2
OLS                                  43.7     0.428
lasso (CV)                           43.9     0.426
MLP                                  43.7     0.419
first split: lasso keeps 7 of 10 coefficients; the MLP has 769 parameters and early stopping kept epoch 191
```

The three models are within a few percent of each other: the network does not beat the lasso, and its R² is a bit lower on average. It also has 769 parameters against at most 11, it needs a validation split, dropout, weight decay and a stopping rule, its result depends on the seed, and it cannot be read. The lasso's coefficients can be read directly, and it drops 3 of the 10 inputs. On 442 rows with 10 well-behaved features, the relationship between inputs and target is close to linear plus noise, so the extra flexibility of a network has nothing to find and only adds variance.

**When to choose the network.** Occam's razor applies: when two models predict equally well, take the simpler one, since it is cheaper to fit, easier to explain, and easier to check and maintain. A deep network pays for itself when (1) the data are large (tens of thousands of rows or more, so the extra flexibility can be fitted), (2) the inputs are unstructured, such as images, text and audio, where the useful features are not given and must be learned (convolutions and attention, [Part 9](../../09-architectures/README.md)), and (3) interpretation is not the main goal. For a small table of numbers, start with a linear model or a gradient-boosted tree ensemble ([6.12](../../06-classical-ml/12-gradient-boosting/README.md)), and move to a network only when the baseline is clearly beaten on held-out data.

### The debugging checklist

Work down the list and stop at the first failure.

1. **Look at the data.** Plot or print a few inputs with their labels; check shapes, dtypes, label range, and that inputs and labels are shuffled together.
2. **Check the loss at initialization.** About ln K for K balanced classes (for regression with MSE, about the mean of y², which is the variance if the targets are centred). Far from it means a bad output layer, loss, or label encoding.
3. **Overfit one small batch.** Loss to about 0 and accuracy 1.00 in a few hundred steps. If not: loss inputs (Bug 3), shapes (Bug 4), optimizer not given the parameters, `step()` missing, or an architecture bug.
4. **Run a learning-rate range test** and pick η a factor of 10 below the loss minimum.
5. **Use a schedule:** warmup then cosine (or linear) decay.
6. **Log per step:** loss, global gradient norm, learning rate. Check the gradient norm is finite and roughly stable (Bug 1 makes it grow, a vanishing norm means dead layers). Add clipping if you see rare spikes.
7. **Evaluate correctly:** `model.eval()` and `torch.no_grad()` for validation, then `model.train()` again (Bug 2).
8. **Read the curves:** compare train and validation loss as in Step 4, then change one thing at a time.
9. **Make it reproducible** (seeds, [8.5](../05-pytorch-essentials/README.md)), so that a change in the result is caused by your change.

## Use it

PyTorch ships the same tools. `torch.nn.utils.clip_grad_norm_` clips exactly as above; `torch.optim.lr_scheduler.LambdaLR` applies any function of the step as a multiplier of the base rate (so it can run our warmup plus cosine), and `CosineAnnealingLR` is the cosine part alone. Compare them with our versions:

```python
torch.manual_seed(0)
net = make_mlp((64, 64))
F.cross_entropy(net(Xtr[:64]), ytr[:64]).backward()
ours_params = [p.detach().clone() for p in net.parameters()]
grads = [p.grad.clone() for p in net.parameters()]

norm_ours = clip_global_norm(list(net.parameters()), max_norm=0.1)
ours_clipped = [p.grad.clone() for p in net.parameters()]
for p, g in zip(net.parameters(), grads):
    p.grad = g.clone()
norm_torch = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.1).item()
print("norm before clipping: ours %.6f  torch %.6f" % (norm_ours, norm_torch))
print("max |clipped gradient difference|:", max((a - p.grad).abs().max().item() for a, p in zip(ours_clipped, net.parameters())))

opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=base)
lam = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: warmup_cosine(t, T, W, 1.0))
torch_lrs = []
for _ in range(T):
    torch_lrs.append(opt.param_groups[0]["lr"])
    opt.step()
    lam.step()
print("warmup+cosine vs LambdaLR, max difference:", max(abs(a - warmup_cosine(t, T, W, base)) for t, a in enumerate(torch_lrs)))

opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=base)
cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T, eta_min=0.001)
cos_lrs = []
for _ in range(T):
    cos_lrs.append(opt.param_groups[0]["lr"])
    opt.step()
    cos.step()
print("cosine (no warmup, eta_min 0.001) vs CosineAnnealingLR, max difference:",
      f"{max(abs(a - warmup_cosine(t, T, 0, base, min_lr=0.001)) for t, a in enumerate(cos_lrs)):.1e}")
```

Expected output:

```text
norm before clipping: ours 0.214537  torch 0.214537
max |clipped gradient difference|: 0.0
warmup+cosine vs LambdaLR, max difference: 3.469446951953614e-18
cosine (no warmup, eta_min 0.001) vs CosineAnnealingLR, max difference: 4.5e-17
```

Both match (to float rounding). `OneCycleLR` implements a warmup-then-anneal schedule in one object, and `torch.autograd.set_detect_anomaly(True)` locates the operation that first produces a NaN in the backward pass, at a large cost in speed; use it to debug, not to train. For loss curves at scale, log to TensorBoard or Weights & Biases rather than printing; the quantities to log are the ones in the checklist.

## Common mistakes

- **Tuning before the overfit test passes.** Searching learning rates for a pipeline that cannot overfit 16 examples wastes hours; the bug is not in the hyperparameters.
- **Changing several things at once.** If you change the learning rate, the architecture and the augmentation together, a better or worse curve tells you nothing. Change one, rerun with the same seed, compare.
- **Trusting the training loss alone.** A falling training loss shows the optimizer works, not that the model generalizes; and a validation loss computed in train mode or on a leaked split is not a validation loss.
- **Reading noise as signal.** One seed, one mini-batch curve, and a 0.5% accuracy gap on a few hundred validation images prove nothing. Smooth the loss (for example with an EMA), repeat with another seed, and report the spread.
- **Clipping as a cure for a learning rate that is simply too high.** Clipping caps the step length, but a persistently clipped run is training with a different, smaller, effective learning rate; log how often it triggers, and fix the rate if it is nearly always.

## Summary

- Debug in order: look at the data, check the initial loss (about ln K), overfit one batch, run a learning-rate range test, train with warmup and decay, read curves and gradient norms.
- A network with enough capacity must drive one batch to about 0 loss; if it cannot, the bug is in the wiring, not in the hyperparameters.
- Range test: raise η geometrically, smooth the loss, take the rate at the lowest loss divided by about 10.
- Warmup: η_base (t + 1)/W for t < W; cosine: η_min + (η_base − η_min)(1 + cos πp)/2.
- Gradient clipping rescales g by min(1, c/(‖g‖ + ε)); a healthy run has a smooth gradient norm and an update ratio around 10⁻³.
- Classic bugs, all silent: no `zero_grad` (growing gradient norm), no `eval()` (noisy validation), softmax before `cross_entropy` (loss floor), broadcast shapes (model learns the mean), unshuffled batches (jagged loss).
- A network is not automatically the best tool. On 442 rows with 10 features, OLS, a CV lasso and a regularized MLP are within a few percent, and the lasso is simpler, stable and readable (Step 7). Prefer the simpler model when performance is similar; use deep nets for large data and unstructured inputs.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Karpathy, A. (2019). A recipe for training neural networks. Blog post. https://karpathy.github.io/2019/04/25/recipe/
- Smith, L. N. (2017). Cyclical learning rates for training neural networks. *IEEE Winter Conference on Applications of Computer Vision (WACV)*. https://arxiv.org/abs/1506.01186
- Loshchilov, I., Hutter, F. (2017). SGDR: stochastic gradient descent with warm restarts. *ICLR 2017*. https://arxiv.org/abs/1608.03983
- Goyal, P., Dollár, P., Girshick, R., et al. (2017). Accurate, large minibatch SGD: training ImageNet in 1 hour. https://arxiv.org/abs/1706.02677
- Pascanu, R., Mikolov, T., Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML 2013*, PMLR 28(3), 1310–1318. https://proceedings.mlr.press/v28/pascanu13.html
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapters 10 and 11.
- PyTorch documentation: `torch.optim.lr_scheduler`, `torch.nn.utils.clip_grad_norm_`. https://pytorch.org/docs/stable/optim.html
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 10.6 (when to use deep learning) and 10.9.1 (a single-layer network on the Hitters data).
