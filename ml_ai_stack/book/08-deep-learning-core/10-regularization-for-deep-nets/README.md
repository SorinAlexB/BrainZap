# 8.10 Regularization: dropout, weight decay, augmentation

> Track: **Core** · Time: ~75 min · Prerequisites: [8.6 Loss functions](../06-loss-functions/README.md), [8.8 Optimizers](../08-optimizers/README.md), [6.4 Regularization: ridge, lasso, elastic net](../../06-classical-ml/04-regularization/README.md)
>
> You will be able to: write inverted dropout with its backward pass and show that it keeps the expected activation unchanged; tell L2 regularization from decoupled weight decay (AdamW); write label smoothing and its gradient; stop training early with restored best weights; and choose regularizers for a small-data network from what they change.

**Origin.** Weight decay as a way to improve generalization in networks goes back to [Krogh and Hertz (1991)](#references). Dropout was introduced by [Hinton et al. (2012)](#references) and developed in [Srivastava et al. (2014)](#references). Early stopping has long been standard practice; [Prechelt (1998)](#references) compares stopping rules. Label smoothing was used in the Inception-v3 image classifier by [Szegedy et al. (2016)](#references) and studied by [Müller, Kornblith and Hinton (2019)](#references). [Loshchilov and Hutter (2019)](#references) showed that weight decay and L2 regularization stop being the same thing once the optimizer is Adam, and proposed AdamW.

## Why this matters

A network with about 26,000 parameters trained on 100 handwritten digits reaches training loss 0.001 and a test loss of 0.38: it has memorized its training set. Deep networks are almost always in this regime, because they have more parameters than examples or than the data can constrain. The training loss cannot tell you what to do, since it only goes down. Regularizers are the tools that stop the network from fitting everything it is shown, and each one changes a different thing: the loss, the weights, the activations, the data, the training length or the targets. This chapter builds the ones you will use in nearly every project and measures what each one buys on a small digits problem, including the case where it buys nothing.

## Intuition

Overfitting means the network has used its freedom to fit noise and accidents in the training set. There are only a few places to intervene, and every standard regularizer is one of them:

| what changes | regularizer | idea |
| --- | --- | --- |
| the loss | L2 penalty, weight decay | prefer small weights, which give smoother functions |
| the activations | dropout | train with random units removed, so no unit can rely on another |
| the data | augmentation | show label-preserving variations of each example |
| the training length | early stopping | stop while the validation loss is still falling |
| the targets | label smoothing | forbid the network from being infinitely sure |

None is free: each one makes the training fit worse on purpose, hoping the test fit improves. If a network underfits, adding any of them makes it worse. The measure of success is always held-out data, never the training loss.

## The idea, precisely

### Weight decay and L2

Add a penalty on the squared size of the weights to the loss, with strength λ:

```text
L_total(w) = L_data(w) + (λ/2) ‖w‖²        gradient:  ∇L_total = ∇L_data + λ w
```

This is ridge regression ([6.4](../../06-classical-ml/04-regularization/README.md)) applied to a network. One step of gradient descent with learning rate η is

```text
w ← w − η (g + λ w) = (1 − ηλ) w − η g       where g = ∇L_data
```

so every step first **shrinks** every weight by the factor (1 − ηλ), which is why the same idea is called weight decay. From the Bayesian side, minimizing L_total is maximum a posteriori estimation with a Gaussian prior on the weights centred at 0; a stronger penalty is a tighter prior. The two views agree for plain SGD. For Adam they do not. Adam divides the gradient by a running estimate of its size, so with an L2 penalty the term λw is divided too, and weights that happen to have large gradients are decayed less. **Decoupled** weight decay ([Loshchilov and Hutter 2019](#references)) applies the shrink outside the adaptive step:

```text
AdamW:   w ← (1 − ηλ) w,  then the ordinary Adam step with the data gradient g only
```

[Chapter 8.8](../08-optimizers/README.md) derives this and shows the difference on a two-weight example; here we use it. In PyTorch, `Adam(weight_decay=λ)` is the L2 form and `AdamW(weight_decay=λ)` is the decoupled form, and the same number λ means different things in the two. The usual practice is to decay weight matrices and not biases or normalization parameters ([8.9](../09-normalization/README.md)).

### Dropout

During training, **dropout** sets each activation to zero independently with probability p (the drop rate) and multiplies the survivors by 1/(1 − p). For one activation x and a random mask m that is 1 with probability 1 − p and 0 otherwise:

```text
out = x · m / (1 − p)

E[out]    = x · (1 − p) / (1 − p) = x
E[out²]   = x² (1 − p) / (1 − p)² = x² / (1 − p)
Var[out]  = x² / (1 − p) − x² = x² p / (1 − p)
```

The scaling by 1/(1 − p) is what makes this **inverted** dropout: the expected activation is already x during training, so at evaluation time the layer does nothing, and the rest of the network sees the same average signal in both modes. The original formulation ([Srivastava et al. 2014](#references)) trained without the scaling and multiplied the weights by 1 − p at test time; the two are equivalent, and every modern library uses the inverted form. The price is noise: the variance x² p/(1 − p) grows quickly with p (it equals x² at p = 0.5 and 9x² at p = 0.9).

The backward pass uses the same mask: out is a product of x and the fixed number m/(1 − p), so ∂L/∂x = ∂L/∂out · m/(1 − p). Units that were dropped receive no gradient on that step.

Why does it regularize? A unit cannot count on any particular other unit being present, so it has to produce features that are useful on their own, which discourages units from co-adapting to fit noise. A network with n droppable units can be viewed as sharing weights among 2ⁿ thinned networks, and evaluation mode approximates averaging their predictions. Typical drop rates are 0.1 to 0.5, with small values such as 0.1 common in Transformers.

### Monte Carlo dropout

Dropout's randomness need not stop at training time. **Monte Carlo (MC) dropout** keeps the dropout layers active at prediction time, runs T stochastic forward passes on the same input, and averages the softmax outputs:

```text
p̄(y | x) = (1/T) Σₜ softmax(f(x; mₜ)),        mₜ = a fresh dropout mask for each pass
```

The spread of the T outputs (their standard deviation per class) says how much the prediction depends on which units were present, and is used as an uncertainty signal. [Gal and Ghahramani (2016)](#references) showed that this procedure approximates Bayesian inference in a particular model; here that reading is only motivation, and what we measure is what it does: averaging many thinned networks gives probabilities that are less over-confident than the single deterministic pass. The cost is T forward passes. One implementation detail matters: only the dropout layers may be stochastic. Calling `model.train()` also switches batch norm to batch statistics and updates its running averages, which changes the model.

### Max-norm regularization

**Max-norm** constrains the incoming weight vector w of every unit to ‖w‖₂ ≤ r. After each optimizer step, any row of a layer's weight matrix whose norm exceeds r is rescaled to norm r, and rows already inside the ball are left alone: w ← w · min(1, r/‖w‖). It is a projection onto a constraint set rather than a penalty in the loss. [Srivastava et al. (2014)](#references) used it together with dropout and a large learning rate: the noise from dropout and the big steps would otherwise let weights grow without bound, and the constraint keeps the network stable while the large rate explores. In PyTorch the projection is `torch.renorm(W, p=2, dim=0, maxnorm=r)` (it shrinks rows above r and leaves the others).

### Early stopping

Hold out a validation set, evaluate after every epoch, and keep the weights of the epoch with the lowest validation loss. Training stops when the validation loss has not improved for `patience` epochs, and the best weights are restored (not the last ones). It costs nothing but the validation set, and it limits how far the weights can travel from their small initial values. Three details matter: use validation **loss** rather than accuracy, which is noisier; choose patience from the noise in the validation curve, because a patience of 1 stops at the first random bump; and report the final score on a separate **test** set, because picking the best epoch on the validation set has used it.

### Data augmentation

Replace each training example, at every epoch, by a randomly transformed copy that keeps its label: crops, shifts, flips and small rotations for images, noise for audio, word substitutions for text. It enlarges the effective dataset for free and teaches the network the **invariances** you want. The transform must preserve the label and resemble variation that really occurs at test time: flipping a photo of a cat horizontally is harmless, flipping a 6 or a 9 is not, and flipping text is nonsense. Augmentation is applied to training data only.

### Label smoothing

Label smoothing, derived in [8.6](../06-loss-functions/README.md), regularizes the targets: it replaces the one-hot target by t = (1 − ε) · onehot(y) + ε / K (ε = 0.1, K = 4: [0.925, 0.025, 0.025, 0.025]) and uses cross-entropy against t, so the logit gradient is softmax − t and the best margin of the correct class is finite (exercise 3). A side effect is that predicted probabilities are less confident, which sometimes improves calibration and can hurt knowledge distillation ([Müller et al. 2019](#references)).

The code is in [`src/regularization_deepnets.py`](src/regularization_deepnets.py).

## Build it

### Step 1: dropout forward, and its mean and variance

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)
from regularization_deepnets import (dropout_forward, dropout_backward, smoothed_cross_entropy, smoothed_targets,
                                     log_softmax, EarlyStopping, random_shift, digits_small, train_digits)

rng = np.random.default_rng(0)
x = np.array([2.0, -1.0, 0.5, 3.0])
out, mask = dropout_forward(x, 0.5, rng)
print("x      :", x)
print("mask   :", mask)
print("output :", out + 0.0)

draws = dropout_forward(np.tile(x, (200_000, 1)), 0.5, rng)[0]
print("mean over 200,000 draws:", draws.mean(axis=0))
print("variance               :", draws.var(axis=0))
print("theory x^2 p/(1-p)     :", x ** 2 * 0.5 / 0.5)
```

Output:

```text
x      : [ 2.  -1.   0.5  3. ]
mask   : [2. 0. 0. 0.]
output : [4. 0. 0. 0.]
mean over 200,000 draws: [ 2.0024 -0.9999  0.499   3.    ]
variance               : [4.   1.   0.25 9.  ]
theory x^2 p/(1-p)     : [4.   1.   0.25 9.  ]
```

Every output is 0 or x/(1 − p) = 2x, and the averages return x. The variance matches x² p/(1 − p) = x² at p = 0.5. How the noise depends on p, for x = 1:

```python
for p in [0.1, 0.3, 0.5, 0.9]:
    o = dropout_forward(np.full(100_000, 1.0), p, rng)[0]
    print(f"p={p}: mean {o.mean():.3f}  variance {o.var():.3f}  theory {p / (1 - p):.3f}  fraction zero {np.mean(o == 0):.3f}")
```

Output:

```text
p=0.1: mean 0.998  variance 0.112  theory 0.111  fraction zero 0.101
p=0.3: mean 1.000  variance 0.429  theory 0.429  fraction zero 0.300
p=0.5: mean 1.002  variance 1.000  theory 1.000  fraction zero 0.499
p=0.9: mean 0.998  variance 8.986  theory 9.000  fraction zero 0.900
```

### Step 2: dropout backward and evaluation mode

```python
out, mask = dropout_forward(x, 0.5, np.random.default_rng(1))
print("mask:", mask, " gradient to x for dout = 1:", dropout_backward(np.ones(4), mask))
print("evaluation mode returns the input unchanged:", dropout_forward(x, 0.5, rng, training=False)[0] is x)
```

Output:

```text
mask: [2. 2. 0. 2.]  gradient to x for dout = 1: [2. 2. 0. 2.]
evaluation mode returns the input unchanged: True
```

Dropped units get gradient 0; kept ones get 1/(1 − p) = 2, the same factor as the forward pass. Forgetting to switch dropout off at evaluation makes predictions random and noisy, so always call `model.eval()` ([8.9](../09-normalization/README.md) has the same trap for batch norm).

### Step 3: label smoothing

```python
z = np.array([[4.0, 1.0, 0.0, -1.0]]); y = np.array([0])
for eps in [0.0, 0.1]:
    loss, dz = smoothed_cross_entropy(z, y, eps)
    print(f"eps={eps}: target {smoothed_targets(y, 4, eps)[0]}  loss {loss:.4f}  dlogits {dz[0]}")
print("softmax of the logits:", np.exp(log_softmax(z))[0])

print("loss as the margin of the correct logit grows (other logits 0):")
for eps in [0.0, 0.1]:
    print(f"  eps={eps}:", {m: round(smoothed_cross_entropy(np.array([[m, 0.0, 0.0, 0.0]]), y, eps)[0], 4)
                          for m in [2.0, 4.0, 6.0, 10.0]})
```

Output:

```text
eps=0.0: target [1. 0. 0. 0.]  loss 0.0722  dlogits [-0.0696  0.0463  0.017   0.0063]
eps=0.1: target [0.925 0.025 0.025 0.025]  loss 0.3722  dlogits [ 0.0054  0.0213 -0.008  -0.0187]
softmax of the logits: [0.9304 0.0463 0.017  0.0063]
loss as the margin of the correct logit grows (other logits 0):
  eps=0.0: {2.0: 0.3408, 4.0: 0.0535, 6.0: 0.0074, 10.0: 0.0001}
  eps=0.1: {2.0: 0.4908, 4.0: 0.3535, 6.0: 0.4574, 10.0: 0.7501}
```

The softmax is the same in both rows; with ε = 0.1 the gradient on the correct logit is nearly 0 (the network is already close to the smoothed target), while without smoothing it still pushes the logit up. The second part shows the finite optimum: without smoothing the loss keeps falling with the margin; with smoothing it is smallest near ln((4 − 3 · 0.1)/0.1) = ln 37 = 3.6 and rises afterwards.

### Step 4: early stopping

`EarlyStopping.step(val_loss, state)` records one epoch, remembers a deep copy of the best state, and returns True once `patience` epochs have passed without improvement. A validation curve with a minimum and then a rise:

```python
es = EarlyStopping(patience=3)
val_losses = [1.0, 0.8, 0.65, 0.6, 0.62, 0.61, 0.63, 0.7, 0.8]
for epoch, v in enumerate(val_losses):
    if es.step(v, {"epoch": epoch}):
        print(f"stop after epoch {epoch}; best epoch {es.best_epoch} with loss {es.best}; restored state {es.best_state}")
        break
```

Output:

```text
stop after epoch 6; best epoch 3 with loss 0.6; restored state {'epoch': 3}
```

Epochs 4, 5 and 6 are all worse than epoch 3, so the run stops at epoch 6 and the weights of epoch 3 come back. The dip at epoch 5 (0.61, better than 0.62 at epoch 4) did not reset the counter, because only a value below the best so far, 0.60, counts as an improvement.

### Step 5: augmentation by shifting

The digits are 8×8 images. `random_shift` moves each image by up to one pixel in each direction and fills the gap with zeros. One image and a shifted copy (pixel values 0 to 16):

```python
(xtr, ytr), (xva, yva), (xte, yte) = digits_small()
print("train, validation, test sizes:", len(xtr), len(xva), len(xte))
print(np.round(xtr[0] * 16).astype(int))
print(np.round(random_shift(xtr[:1], np.random.default_rng(3), 1)[0] * 16).astype(int))
```

Output:

```text
train, validation, test sizes: 100 300 1397
[[ 0  0  1 13  7  0  0  0]
 [ 0  0  7 14  2  0  0  0]
 [ 0  0 13  5  0  0  0  0]
 [ 0  0 16  3  0  0  0  0]
 [ 0  3 16 10 12 12  3  0]
 [ 0  3 16 11  5  9 12  0]
 [ 0  1 13 11  4 13 11  0]
 [ 0  0  1 12 16 11  2  0]]
[[ 0  0  0  7 14  2  0  0]
 [ 0  0  0 13  5  0  0  0]
 [ 0  0  0 16  3  0  0  0]
 [ 0  0  3 16 10 12 12  3]
 [ 0  0  3 16 11  5  9 12]
 [ 0  0  1 13 11  4 13 11]
 [ 0  0  0  1 12 16 11  2]
 [ 0  0  0  0  0  0  0  0]]
```

The label is unchanged, but on an 8×8 grid one pixel is an eighth of the image, so a shift is a big change. Keep that in mind for the results below.

### Step 6: Monte Carlo dropout

Train a 64-128-128-10 network with dropout 0.3 on 100 digits, then predict the 1,397 test images two ways: one deterministic pass (evaluation mode), and the mean of 100 passes with only the dropout layers stochastic. NLL is the average negative log-probability of the true class; ECE is the expected calibration error of the top-class confidence in 10 bins (as in [6.6](../../06-classical-ml/06-evaluation-metrics/README.md)). Everything is averaged over four seeds.

```python
import torch
from regularization_deepnets import (train_mc_net, mc_predict, nll, top_label_ece, enable_mc_dropout)

rows = []
for seed in range(4):
    net, Xt, yt = train_mc_net(dropout=0.3, seed=seed)
    with torch.no_grad():
        p_det = torch.softmax(net(Xt), dim=1)
    p_mc, p_std = mc_predict(net, Xt, T=100, seed=seed)
    rows.append([nll(p_det, yt), top_label_ece(p_det, yt), (p_det.argmax(1) == yt).float().mean().item(),
                 nll(p_mc, yt), top_label_ece(p_mc, yt), (p_mc.argmax(1) == yt).float().mean().item(),
                 p_std.max(1).values.mean().item()])
r = np.mean(rows, axis=0)
print(f"{'':>20} {'NLL':>6} {'ECE':>6} {'accuracy':>9}")
print(f"{'one deterministic pass':>20} {r[0]:6.3f} {r[1]:6.3f} {r[2]:9.3f}")
print(f"{'MC dropout, T = 100':>20} {r[3]:6.3f} {r[4]:6.3f} {r[5]:9.3f}")
print(f"mean over test images of the largest per-class std across the 100 passes: {r[6]:.3f}")
```

Expected output:

```text
                        NLL    ECE  accuracy
one deterministic pass  0.361  0.046     0.908
 MC dropout, T = 100  0.306  0.013     0.907
mean over test images of the largest per-class std across the 100 passes: 0.105
```

Accuracy is unchanged to within noise, but the log-loss and the calibration error both fall: the single pass was over-confident, and averaging softmax outputs over thinned networks softens it. Now the pitfall. Put batch norm in the network and compare the two ways of turning dropout on:

```python
net, Xt, yt = train_mc_net(dropout=0.3, seed=0, batchnorm=True)
bn = net[1]
before = bn.running_mean.clone()
with torch.no_grad():
    p_before = torch.softmax(net(Xt), dim=1)

enable_mc_dropout(net)                       # dropout stochastic, batch norm still in eval mode
with torch.no_grad():
    for _ in range(20):
        net(Xt)
print("after 20 passes with the helper : running mean moved by", f"{(bn.running_mean - before).abs().max().item():.1e}")

net.train()                                  # the tempting shortcut: everything in training mode
with torch.no_grad():
    for _ in range(20):
        net(Xt)
print("after 20 passes with net.train(): running mean moved by", f"{(bn.running_mean - before).abs().max().item():.1e}")
net.eval()
with torch.no_grad():
    p_after = torch.softmax(net(Xt), dim=1)
print(f"deterministic NLL before {nll(p_before, yt):.3f}, after the shortcut {nll(p_after, yt):.3f}")
```

Expected output:

```text
after 20 passes with the helper : running mean moved by 0.0e+00
after 20 passes with net.train(): running mean moved by 6.6e-02
deterministic NLL before 0.397, after the shortcut 0.377
```

`net.train()` makes batch norm normalize with the statistics of the batch it sees and quietly overwrite its running averages, so the model that comes back from "prediction" is a different model. Here the deterministic NLL moved from 0.397 to 0.377; it happened to improve because the running averages absorbed the statistics of the test batch, which is itself a leak, and on another day the change would hurt.

### Step 7: max-norm

Train the same network with SGD (learning rate 0.2, momentum 0.9), a rate high enough to be unstable on this problem, with and without max-norm after every step. The last column is the largest incoming-weight norm over all units at the end.

```python
from regularization_deepnets import train_max_norm, max_norm_scratch

print(f"{'dropout':>7} {'max-norm r':>10} {'test loss':>9} {'test acc':>8} {'largest unit norm':>17}")
for p in (0.0, 0.3):
    for r in (None, 2.0, 1.0):
        res = np.mean([train_max_norm(lr=0.2, r=r, dropout=p, seed=s) for s in range(4)], axis=0)
        print(f"{p:>7} {'none' if r is None else r:>10} {res[0]:>9.3f} {res[1]:>8.3f} {res[2]:>17.2f}")

W = np.random.default_rng(0).normal(size=(5, 4))
W[0] *= 0.1
mine = max_norm_scratch(W, 1.0)
theirs = torch.renorm(torch.tensor(W), p=2, dim=0, maxnorm=1.0).numpy()
print("row norms before:", np.round(np.linalg.norm(W, axis=1), 3))
print("row norms after :", np.round(np.linalg.norm(mine, axis=1), 3), "| matches torch.renorm:", np.allclose(mine, theirs, atol=1e-6))
```

Expected output:

```text
dropout max-norm r test loss test acc largest unit norm
    0.0       none     1.264    0.688             15.56
    0.0        2.0     0.462    0.900              2.00
    0.0        1.0     0.301    0.912              1.00
    0.3       none     1.161    0.637              9.20
    0.3        2.0     1.588    0.410              2.00
    0.3        1.0     0.374    0.885              1.00
row norms before: [0.067 1.736 1.577 2.746 1.286]
row norms after : [0.067 1.    1.    1.    1.   ] | matches torch.renorm: True
```

Without the constraint, SGD at this rate lets the largest weight vector grow to norm 15 and the net ends at 0.69 accuracy. With r = 1 the same run keeps every unit at norm at most 1 and recovers 0.91. Rows that were already inside the ball (the first row above, norm 0.067) are untouched. With dropout the picture is less clean: r = 2 is not tight enough and the run still fails, and r = 1 helps but does not beat the no-dropout row. In practice r is a hyperparameter to tune together with the learning rate, and it is not a replacement for a lower rate when the rate is simply too high.

## Use it

### PyTorch's dropout, L2 and AdamW, and label smoothing

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
t = torch.ones(100_000)
drop = nn.Dropout(0.3)
drop.train(); o = drop(t)
print(f"train mode: mean {o.mean():.3f}, fraction zero {(o == 0).float().mean():.3f}, nonzero value {o.max():.4f} (1/0.7 = {1 / 0.7:.4f})")
drop.eval(); print("eval mode returns the input:", torch.equal(drop(t), t))
xg = torch.ones(8, requires_grad=True)
og = F.dropout(xg, 0.5); og.sum().backward()
print("gradient equals the scaled mask out/x:", torch.equal(xg.grad, og.detach() / xg.detach()))

z = np.random.default_rng(0).normal(size=(6, 5)); y = np.array([0, 3, 1, 4, 2, 2])
tl = F.cross_entropy(torch.tensor(z), torch.tensor(y), label_smoothing=0.1)
print(f"label smoothing: ours {smoothed_cross_entropy(z, y, 0.1)[0]:.12f}  torch {tl.item():.12f}")
```

Output:

```text
train mode: mean 0.999, fraction zero 0.301, nonzero value 1.4286 (1/0.7 = 1.4286)
eval mode returns the input: True
gradient equals the scaled mask out/x: True
label smoothing: ours 1.884380623141  torch 1.884380623141
```

(Our NumPy mask and PyTorch's come from different random generators, so we compare their statistics and their gradients' structure, not the exact masks.) Now weight decay. PyTorch's `SGD(weight_decay=λ)` adds λw to the gradient, exactly the L2 penalty, and by the algebra above that equals the shrink-then-step form. `AdamW` is "shrink by (1 − ηλ), then take the ordinary Adam step":

```python
c = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)           # loss = sum(c * w^2)
lr, lam = 0.1, 0.5
w_sgd = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
opt = torch.optim.SGD([w_sgd], lr=lr, weight_decay=lam)
w_hand = np.array([1.0, -2.0, 3.0])
for _ in range(30):
    opt.zero_grad(); (c * w_sgd ** 2).sum().backward(); opt.step()
    w_hand = (1 - lr * lam) * w_hand - lr * 2 * c.numpy() * w_hand        # decoupled form
print("SGD(weight_decay) vs shrink-then-step:", f"{np.abs(w_sgd.detach().numpy() - w_hand).max():.1e}")

def run_adam(make_opt, shrink=0.0, steps=30):
    w = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    opt = make_opt([w])
    for _ in range(steps):
        opt.zero_grad(); (c * w ** 2).sum().backward()
        if shrink:
            with torch.no_grad():
                w.mul_(1 - shrink)
        opt.step()
    return w.detach().numpy()

w_l2 = run_adam(lambda p: torch.optim.Adam(p, lr=0.05, weight_decay=lam))
w_adamw = run_adam(lambda p: torch.optim.AdamW(p, lr=0.05, weight_decay=lam))
w_manual = run_adam(lambda p: torch.optim.Adam(p, lr=0.05), shrink=0.05 * lam)
print("Adam(L2)  :", w_l2)
print("AdamW     :", w_adamw)
print("shrink, then Adam (by hand):", w_manual, " max |AdamW - by hand| =", f"{np.abs(w_adamw - w_manual).max():.1e}")
```

Output:

```text
SGD(weight_decay) vs shrink-then-step: 4.9e-19
Adam(L2)  : [-0.1027 -0.6379  1.5804]
AdamW     : [-0.1185 -0.1176  0.5223]
shrink, then Adam (by hand): [-0.1185 -0.1176  0.5223]  max |AdamW - by hand| = 0.0e+00
```

For SGD the two forms agree to rounding error. For Adam the L2 and decoupled versions end at different weights, and AdamW equals the by-hand "shrink, then Adam" exactly. In practice you exempt biases and normalization parameters with parameter groups:

```python
net = nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 10))
decay = [p for n, p in net.named_parameters() if p.ndim >= 2]
no_decay = [p for n, p in net.named_parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-3)
print("decayed tensors:", len(decay), " exempt tensors (biases, norm scale and shift):", len(no_decay))
```

Output:

```text
decayed tensors: 2  exempt tensors (biases, norm scale and shift): 4
```

### What each regularizer buys on 100 digits

The harness `train_digits` trains a 64-128-128-10 ReLU network with Adam or AdamW on 100 training images (batches of 25, 100 epochs), uses a separate validation set for early stopping, and reports the metrics on 1,397 test images. We also score the test images each shifted by up to one pixel, a stand-in for the situation where deployment data are not as well centred as the training data. Everything is averaged over four seeds.

```python
configs = {
    "none":               {},
    "Adam + L2 1e-3":     dict(weight_decay=1e-3),
    "AdamW decay 1.0":    dict(optimizer="adamw", weight_decay=1.0),
    "dropout 0.3":        dict(dropout=0.3),
    "label smoothing .1": dict(label_smoothing=0.1),
    "shift augmentation": dict(augment=True),
    "early stopping 10":  dict(early_stopping=10),
    "all of the above":   dict(optimizer="adamw", weight_decay=1.0, dropout=0.3, augment=True, label_smoothing=0.1),
}
print(f"{'regularizer':>19} {'train loss':>10} {'test loss':>9} {'test acc':>8} {'shifted acc':>11} {'|W|':>6} {'epochs':>6}")
for name, cfg in configs.items():
    r = [train_digits(seed=s, **cfg) for s in range(4)]
    m = lambda k: np.mean([d[k] for d in r])
    print(f"{name:>19} {m('train_loss'):>10.3f} {m('test_loss'):>9.3f} {m('test_acc'):>8.3f} {m('test_acc_shifted'):>11.3f} "
          f"{m('weight_norm'):>6.1f} {m('epochs_run'):>6.0f}")
```

Output (training takes about 15 to 30 seconds on a laptop CPU; your last digits may differ with the PyTorch version):

```text
        regularizer train loss test loss test acc shifted acc    |W| epochs
               none      0.001     0.377    0.907       0.372   16.2    100
     Adam + L2 1e-3      0.007     0.300    0.909       0.358   11.3    100
    AdamW decay 1.0      0.017     0.319    0.907       0.357   12.0    100
        dropout 0.3      0.001     0.375    0.905       0.358   17.5    100
 label smoothing .1      0.098     0.453    0.911       0.359   15.3    100
 shift augmentation      0.058     0.566    0.876       0.841   20.9    100
  early stopping 10      0.018     0.346    0.904       0.379   14.9     42
   all of the above      0.501     0.755    0.835       0.779   12.5    100
```

Read it carefully, because it is a typical outcome rather than a tidy one.

- **The accuracies barely move.** On this easy problem every setting reaches about 0.91, within the seed-to-seed noise of four runs. The effect shows up in the **test loss**: weight decay and early stopping cut it from 0.38 to roughly 0.30 to 0.35, because they stop the logits from growing without need; the weight norm |W| falls with weight decay for the same reason.
- **Label smoothing raises the test cross-entropy.** The test loss is measured against hard labels, and a network trained to output 0.925 instead of nearly 1 pays for it there. Its benefit, if any, is in calibration and in the logits, not in this number.
- **Augmentation costs about three points of accuracy on the unshifted test set and wins on the shifted one** (0.84 against about 0.36). The network has learned that a digit may sit one pixel off, which is what the shifted test measures. Whether that is worth it depends on what deployment data look like.
- **Stacking everything underfits.** Each regularizer was set to a strength that is reasonable alone; together the training loss is 0.50 and accuracy drops. Regularizers add up, so use the weakest combination that closes the train/test gap.
- **Dropout at 0.3 did nothing here.** A small network on a small problem does not need it much; dropout earns its keep in wide layers and in large models.

One lesson holds across all of them: tune a regularizer against a validation set, one at a time, and keep the ones that help. Do not assume that more is better.

## Common mistakes

- **Leaving dropout on at evaluation.** Without `model.eval()` predictions are random and noisy, and they change from call to call. Evaluate twice on the same batch: if the answers differ, dropout (or batch norm) is still in training mode.
- **Treating `Adam(weight_decay=λ)` as AdamW.** It is an L2 penalty fed through Adam's rescaling. Use `AdamW` when you want decoupled decay, and remember that λ in AdamW is multiplied by the learning rate, so values of 0.01 to 0.1 are typical while L2 values are much smaller.
- **Decaying biases and normalization parameters.** Shrinking γ toward 0 changes what the layer computes, not just its smoothness. Put them in a group with `weight_decay=0`.
- **Early stopping on the test set, or restoring the last weights.** Choosing the best epoch by test score leaks the test set into model selection; and stopping without restoring the best state returns weights from `patience` epochs after the optimum.
- **Augmenting the validation or test data, or using transforms that change the label.** Augment only the training data, and check by eye that the label survives every transform (a 6 rotated by 180 degrees is a 9).
- **Regularizing an underfitting model.** If the training loss is high, regularization will not help: make the model larger or train longer first.

## Summary

- Overfitting is a gap between training and held-out loss. Regularizers act on the loss (weight decay), activations (dropout), data (augmentation), training length (early stopping) or targets (label smoothing), and each trades training fit for generalization.
- Weight decay shrinks each weight by (1 − ηλ) per step. It equals an L2 penalty for SGD but not for Adam; use AdamW for decoupled decay and exempt biases and normalization parameters.
- Inverted dropout multiplies kept activations by 1/(1 − p), so E[out] = x and evaluation mode is the identity; the noise variance is x² p/(1 − p), and the backward pass reuses the mask.
- Early stopping keeps the weights from the best validation epoch after `patience` epochs without improvement; augmentation must preserve the label and resemble real variation; label smoothing uses targets (1 − ε) onehot + ε/K and a finite best logit margin.
- Judge regularizers on held-out data, one at a time. On a small easy problem accuracy may not move, test loss and robustness may; combining many can underfit.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Krogh, A. and Hertz, J. A. (1991). A simple weight decay can improve generalization. *Advances in Neural Information Processing Systems 4*, 950-957.
- Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. R. (2012). Improving neural networks by preventing co-adaptation of feature detectors. arXiv:1207.0580. https://arxiv.org/abs/1207.0580
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014). Dropout: a simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15(56), 1929-1958. https://jmlr.org/papers/v15/srivastava14a.html
- Prechelt, L. (1998). Early stopping - but when? In *Neural Networks: Tricks of the Trade*, Lecture Notes in Computer Science 1524, 55-69. Springer.
- Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J. and Wojna, Z. (2016). Rethinking the Inception architecture for computer vision. *CVPR*. arXiv:1512.00567. https://arxiv.org/abs/1512.00567
- Müller, R., Kornblith, S. and Hinton, G. E. (2019). When does label smoothing help? *Advances in Neural Information Processing Systems 32*. arXiv:1906.02629. https://arxiv.org/abs/1906.02629
- Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*. arXiv:1711.05101. https://arxiv.org/abs/1711.05101
- Kingma, D. P. and Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR*. arXiv:1412.6980. https://arxiv.org/abs/1412.6980
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 11, "Training Deep Neural Networks", section on regularization.
- PyTorch documentation: `torch.nn.Dropout`, `torch.optim.AdamW`, `torch.nn.functional.cross_entropy` (`label_smoothing`).
- Gal, Y., Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *ICML 2016*, PMLR 48, 1050–1059. https://proceedings.mlr.press/v48/gal16.html
