# 8.6 Loss functions

> Track: **Core** · Time: ~75 min · Prerequisites: [3.9 Estimation: MLE and MAP](../../03-probability-and-statistics/09-mle-and-map/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [8.3 Backpropagation by hand](../03-backpropagation-by-hand/README.md)
>
> You will be able to: derive mean squared error, mean absolute error and cross-entropy as negative log-likelihoods, predict what each one makes a model estimate, implement them (including the numerically stable logit versions and label smoothing) and match PyTorch's built-in losses to rounding error.

**Origin.** Least squares goes back to Legendre (1805) and Gauss (1809). Peter Huber introduced the loss that bears his name for robust estimation in 1964 ([Huber 1964](#references)). Cross-entropy comes from Shannon's information theory; label smoothing was introduced for image classifiers by [Szegedy et al. 2016](#references).

## Why this matters

The loss is the only thing a network is trained to do. Pick MSE for a target with outliers and the model chases the outliers; pick MAE and it predicts the median, which may not be what the business wanted; compute cross-entropy through a separate softmax or sigmoid and one confident example produces `inf` and then `nan` everywhere. Most "the model trains but is wrong" bugs, and many "the loss is nan" bugs, are loss bugs.

## Intuition

A loss answers "how bad is this prediction?" with a number. Different answers lead to different models.

Suppose a model must predict one constant for these eight delivery times (minutes): 2.0, 2.2, 2.5, 2.7, 3.0, 3.1, 3.4 and one lost parcel at 20.0.

- **Squared error** punishes a miss of 17 minutes 289 times as much as a miss of 1 minute. The best constant is the **mean**, 4.86, which is worse than useless for the seven normal deliveries.
- **Absolute error** punishes misses in proportion. The best constant is the **median**, 2.85. The outlier counts only as "one point above".
- **Huber loss** is squared for small misses and absolute for large ones. Its best constant (2.84 with threshold 1) behaves like the median here, but it stays smooth near zero.

For classification the prediction is a probability, and the natural question is "how surprised were you by the true label?" If you gave the true class probability 0.9, your surprise is −ln 0.9 = 0.105; if you gave it 0.01, it is −ln 0.01 = 4.6. That surprise, averaged over examples, is **cross-entropy**.

## The idea, precisely

### Losses are negative log-likelihoods

Most standard losses come from one recipe ([3.9](../../03-probability-and-statistics/09-mle-and-map/README.md)): choose a probability model for the target given the network's output, then minimise the negative log-likelihood (NLL) of the data.

| target model p(y given output) | NLL per example, constants dropped | name |
| --- | --- | --- |
| Gaussian N(ŷ, σ²), σ fixed | (y − ŷ)² / 2σ² | squared error (MSE) |
| Laplace with location ŷ, scale b | \|y − ŷ\| / b | absolute error (MAE) |
| Bernoulli(p), p = σ(z) | −[y ln p + (1 − y) ln(1 − p)] | binary cross-entropy (BCE) |
| Categorical(p), p = softmax(z) | −ln p_y | cross-entropy (CE) |

For the Gaussian row: −ln[(2πσ²)^(−1/2) exp(−(y − ŷ)²/2σ²)] = (y − ŷ)²/2σ² + ½ ln(2πσ²). With σ fixed the second term is a constant, so minimising the NLL is minimising squared error. The same algebra gives the Laplace row. This view tells you what to change when a loss does not fit: if the noise is heavy-tailed, use a heavy-tailed model (Laplace, Huber, Student-t); if the noise level varies, predict σ too (the full Gaussian NLL, exercise 3).

**What each loss estimates.** Over a fixed input, the constant c minimising E[(y − c)²] is the mean of y (set the derivative −2E[y − c] to zero). The c minimising E|y − c| is a median (the derivative is P(y < c) − P(y > c), zero when half the mass lies on each side). So an MSE-trained network predicts the conditional mean of y given x, an MAE-trained one the conditional median.

**Huber loss**, with threshold δ > 0 and residual r = ŷ − y:

```text
L_δ(r) = ½ r²              if |r| <= δ
       = δ (|r| − ½ δ)     otherwise
dL/dr  = clip(r, −δ, δ)
```

The two pieces meet with equal value and slope at |r| = δ. Its gradient is the residual for small errors (like MSE) and capped at ±δ for large ones (like MAE), so a single outlier cannot dominate an update.

### Binary cross-entropy from logits

A binary classifier outputs one logit z; p = σ(z) = 1/(1 + e⁻ᶻ). Writing 1 − σ(z) = σ(−z) and ln σ(z) = −ln(1 + e⁻ᶻ):

```text
BCE(z, y) = −y ln σ(z) − (1 − y) ln σ(−z)
          = ln(1 + eᶻ) − y z
          = max(z, 0) − y z + ln(1 + e^(−|z|))
dBCE/dz   = σ(z) − y
```

The last form never exponentiates a large positive number and never takes the log of 0. Computing σ(z) first and then its log does both: in float64, σ(40) rounds to exactly 1, and ln(1 − 1) = −∞. That is why PyTorch offers `BCEWithLogitsLoss` and why you should feed it logits, not probabilities.

### Cross-entropy and KL divergence

For K classes, logits z ∈ ℝᴷ, and p = softmax(z):

```text
CE(z, y) = −ln p_y = −z_y + ln Σₖ exp(zₖ) = −(log_softmax(z))_y
dCE/dz   = p − onehot(y)
```

Compute ln Σ exp(zₖ) as m + ln Σ exp(zₖ − m) with m = max z (the log-sum-exp trick), so nothing overflows. PyTorch's `F.cross_entropy` takes logits and does exactly this; `F.nll_loss` takes log-probabilities you computed yourself.

More generally, if the target is a distribution t over classes rather than one label, H(t, p) = −Σₖ tₖ ln pₖ, and ([3.14](../../03-probability-and-statistics/14-information-theory/README.md))

```text
H(t, p) = H(t) + KL(t ‖ p)
```

where H(t) = −Σ tₖ ln tₖ is the entropy of the target and KL(t ‖ p) = Σ tₖ ln(tₖ/pₖ) ≥ 0. The targets are fixed, so minimising cross-entropy is minimising the KL divergence from the target distribution to the model's. With one-hot targets H(t) = 0 and the two are equal. Notation: chapter [3.14](../../03-probability-and-statistics/14-information-theory/README.md) writes the cross-entropy H(p, q) with p the data or target and q the model; here the model's softmax output is p, as in most deep-learning texts, and the target is t, so the same quantity is H(t, p). Read the first slot as the target in both.

**A sanity check worth memorising.** A freshly initialised classifier with small logits predicts nearly uniform probabilities 1/K, so its cross-entropy should start near ln K: 0.693 for 2 classes, 2.303 for 10, 6.908 for 1,000. A first loss far from ln K means a bug or a bad initialisation ([8.11](../11-training-recipes-and-debugging/README.md)).

### Label smoothing

With one-hot targets, CE keeps decreasing as z_y − z_k grows, so a network that classifies the training set perfectly is still pushed to make its logits ever larger and its probabilities ever more extreme. **Label smoothing** with parameter ε replaces the one-hot target by

```text
t = (1 − ε) · onehot(y) + ε / K
```

Now the loss is minimised when p = t exactly, which needs only a finite logit gap: ln[(1 − ε + ε/K) / (ε/K)]. For K = 10 and ε = 0.1 that is ln(0.91/0.01) = ln 91 ≈ 4.51. The gradient becomes p − t.

## Build it

The code is in [`src/losses_scratch.py`](src/losses_scratch.py).

### Step 1: which constant does each loss pick?

```python
import numpy as np
from losses_scratch import (mse, mae, huber, bce_naive, bce_with_logits, bce_with_logits_grad,
                            log_softmax, cross_entropy, cross_entropy_grad, nll, entropy,
                            kl_divergence, gaussian_nll, best_constant, bce_from_probs)

times = np.array([2.0, 2.2, 2.5, 2.7, 3.0, 3.1, 3.4, 20.0])
for loss in ["mse", "mae", "huber"]:
    print(f"{loss:>5}: best constant {best_constant(times, loss):.4f}")
print("Huber with larger thresholds:", [round(best_constant(times, "huber", delta=d), 4) for d in (2, 5)])
```

Expected output:

```text
  mse: best constant 4.8625
  mae: best constant 2.8500
huber: best constant 2.8429
Huber with larger thresholds: [2.9857, 3.4143]
```

As δ grows, Huber behaves more like MSE and the outlier pulls the answer up; as δ shrinks, it behaves like MAE.

### Step 2: the gradients tell the story

The gradient of each regression loss with respect to the prediction, as a function of the residual r = ŷ − y:

```python
residuals = np.array([-20.0, -2.0, -0.5, 0.0, 0.5, 2.0, 20.0])
print("residual:", residuals)
print("MSE   2r:", 2 * residuals)
print("MAE   sign(r):", np.sign(residuals))
print("Huber clip(r, -1, 1):", np.clip(residuals, -1, 1))
```

Expected output:

```text
residual: [-20.   -2.   -0.5   0.    0.5   2.   20. ]
MSE   2r: [-40.  -4.  -1.   0.   1.   4.  40.]
MAE   sign(r): [-1. -1. -1.  0.  1.  1.  1.]
Huber clip(r, -1, 1): [-1.  -1.  -0.5  0.   0.5  1.   1. ]
```

Under MSE the outlier's gradient is 40 times that of a typical point. Under MAE every point pushes equally hard, even when nearly right, which makes it jumpy near the optimum. Huber has the good half of each.

### Step 3: binary cross-entropy, naive versus stable

```python
z = np.array([40.0, -40.0, 3.0])         # logits
y = np.array([0.0, 1.0, 1.0])            # two confidently wrong predictions, one right
print("naive (sigmoid, then log):", bce_naive(z, y))
print("stable, from logits:      ", round(bce_with_logits(z, y), 6))
print("clipped probabilities:    ", round(bce_from_probs(1 / (1 + np.exp(-z)), y, eps=1e-7), 6))
print("gradient (sigmoid(z) - y) / N:", np.round(bce_with_logits_grad(z, y), 6))
```

Expected output:

```text
naive (sigmoid, then log): inf
stable, from logits:       26.682862
clipped probabilities:     10.761593
gradient (sigmoid(z) - y) / N: [ 0.333333 -0.333333 -0.015809]
```

The naive version returns `inf`, and one `inf` in a loss turns every gradient into `nan`. Clipping probabilities avoids the crash but caps each mistake at −ln(10⁻⁷) ≈ 16.1, so it reports the wrong loss (10.76 instead of 26.68: each confident mistake really costs 40) and gives a zero gradient for the clipped examples. The logit form is exact and its gradient is perfectly behaved.

### Step 4: cross-entropy, the ln K check, and KL

```python
rng = np.random.default_rng(0)
logits0 = 0.01 * rng.normal(size=(1000, 10))       # a fresh classifier: tiny logits
labels = rng.integers(0, 10, size=1000)
print(f"CE at initialisation: {cross_entropy(logits0, labels):.4f}  vs ln 10 = {np.log(10):.4f}")

t = np.array([[0.7, 0.2, 0.1]])                    # a soft target
logits = np.array([[2.0, 0.5, -1.0]])
p = np.exp(log_softmax(logits))
ce_soft = -(t * log_softmax(logits)).sum()
print(f"H(t, p) = {ce_soft:.6f}")
print(f"H(t) + KL(t||p) = {entropy(t)[0] + kl_divergence(t, p)[0]:.6f}")
```

Expected output:

```text
CE at initialisation: 2.3025  vs ln 10 = 2.3026
H(t, p) = 0.841311
H(t) + KL(t||p) = 0.841311
```

### Step 5: label smoothing keeps the logits finite

Optimise the logits of a single example directly by gradient descent, with and without smoothing, and watch the gap between the true class's logit and the others.

```python
for eps in [0.0, 0.1]:
    zs = np.zeros((1, 10))
    for _ in range(5000):
        zs -= 5.0 * cross_entropy_grad(zs, np.array([3]), label_smoothing=eps)
    gap = zs[0, 3] - np.delete(zs[0], 3).max()
    print(f"eps={eps}: logit gap after 5000 steps {gap:.3f}, loss {cross_entropy(zs, np.array([3]), eps):.4f}")
print(f"predicted optimal gap for eps=0.1: ln(0.91/0.01) = {np.log(0.91 / 0.01):.3f}")
```

Expected output:

```text
eps=0.0: logit gap after 5000 steps 12.430, loss 0.0000
eps=0.1: logit gap after 5000 steps 4.511, loss 0.5003
predicted optimal gap for eps=0.1: ln(0.91/0.01) = 4.511
```

Without smoothing the gap keeps growing (run longer and it grows further, roughly like the log of the number of steps). With smoothing it settles at the predicted value. The smoothed loss does not go to 0: its minimum is the entropy of t, here 0.5003.

## Use it

Every loss above has a PyTorch counterpart in `torch.nn.functional` (and a class version in `torch.nn`). Compare them on random data in float64.

```python
import torch
import torch.nn.functional as F

rng = np.random.default_rng(1)
pred, target = rng.normal(size=50), rng.normal(size=50) * 3
z_bin, y_bin = rng.normal(size=50) * 5, rng.integers(0, 2, size=50).astype(float)
Z, Y = rng.normal(size=(50, 7)) * 3, rng.integers(0, 7, size=50)
P_t = np.exp(log_softmax(rng.normal(size=(50, 7))))
var = rng.uniform(0.5, 2.0, size=50)
T = lambda a: torch.tensor(a)

checks = {
    "mse":            (mse(pred, target), F.mse_loss(T(pred), T(target))),
    "mae":            (mae(pred, target), F.l1_loss(T(pred), T(target))),
    "huber d=1.5":    (huber(pred, target, 1.5), F.huber_loss(T(pred), T(target), delta=1.5)),
    "bce (probs)":    (bce_from_probs(1 / (1 + np.exp(-z_bin)), y_bin), F.binary_cross_entropy(torch.sigmoid(T(z_bin)), T(y_bin))),
    "bce (logits)":   (bce_with_logits(z_bin, y_bin), F.binary_cross_entropy_with_logits(T(z_bin), T(y_bin))),
    "cross-entropy":  (cross_entropy(Z, Y), F.cross_entropy(T(Z), T(Y))),
    "CE, smooth 0.1": (cross_entropy(Z, Y, 0.1), F.cross_entropy(T(Z), T(Y), label_smoothing=0.1)),
    "nll":            (nll(log_softmax(Z), Y), F.nll_loss(T(log_softmax(Z)), T(Y))),
    "kl (batchmean)": (kl_divergence(P_t, np.exp(log_softmax(Z))).mean(),
                       F.kl_div(T(log_softmax(Z)), T(P_t), reduction="batchmean")),
    "gaussian nll":   (gaussian_nll(pred, var, target), F.gaussian_nll_loss(T(pred), T(target), T(var), full=True)),
}
for name, (ours, theirs) in checks.items():
    print(f"{name:<15} ours {ours:9.6f}   torch {theirs.item():9.6f}   |diff| {abs(ours - theirs.item()):.1e}")
```

Expected output:

```text
mse             ours  7.112591   torch  7.112591   |diff| 0.0e+00
mae             ours  2.099356   torch  2.099356   |diff| 4.4e-16
huber d=1.5     ours  2.214346   torch  2.214346   |diff| 0.0e+00
bce (probs)     ours  1.973371   torch  1.973371   |diff| 0.0e+00
bce (logits)    ours  1.973371   torch  1.973371   |diff| 0.0e+00
cross-entropy   ours  4.567694   torch  4.567694   |diff| 8.9e-16
CE, smooth 0.1  ours  4.544281   torch  4.544281   |diff| 8.9e-16
nll             ours  4.567694   torch  4.567694   |diff| 8.9e-16
kl (batchmean)  ours  2.578027   torch  2.578027   |diff| 4.4e-16
gaussian nll    ours  4.151559   torch  4.151559   |diff| 0.0e+00
```

Two API details that trip people up. `F.kl_div(input, target)` expects `input` to be *log*-probabilities of the model and `target` plain probabilities, and computes KL(target ‖ model); its default `reduction="mean"` divides by the number of elements rather than the batch size, which is why `"batchmean"` is the mathematically correct choice. `F.huber_loss` matches the formula above, while `F.smooth_l1_loss` with parameter β is the same curve divided by β.

The gradients match too:

```python
Zt = torch.tensor(Z, requires_grad=True)
F.cross_entropy(Zt, torch.tensor(Y), label_smoothing=0.1).backward()
print("CE gradient max |diff|:", f"{np.abs(Zt.grad.numpy() - cross_entropy_grad(Z, Y, 0.1)).max():.1e}")
zt = torch.tensor(z_bin, requires_grad=True)
F.binary_cross_entropy_with_logits(zt, torch.tensor(y_bin)).backward()
print("BCE gradient max |diff|:", f"{np.abs(zt.grad.numpy() - bce_with_logits_grad(z_bin, y_bin)).max():.1e}")
```

Expected output:

```text
CE gradient max |diff|: 5.2e-18
BCE gradient max |diff|: 3.5e-18
```

## Common mistakes

- **Softmax before `CrossEntropyLoss`.** `nn.CrossEntropyLoss` applies log-softmax itself. Feeding it probabilities applies softmax twice: the loss stalls at a floor of −1 + ln(e + K − 1) (1.46 for K = 10, exercise 3) and gradients shrink, even when every prediction is right. Feed logits.
- **Sigmoid before `BCELoss` instead of `BCEWithLogitsLoss`.** The separate sigmoid loses precision and can produce `inf` for confident mistakes. Output logits and use the `WithLogits` loss.
- **MSE on heavy-tailed targets.** A few outliers dominate the gradient and the fit. Check the residual distribution; consider Huber or MAE, or transform the target (for example log of prices).
- **Wrong reduction.** `reduction="sum"` makes the gradient scale with the batch size; `F.kl_div` with the default `"mean"` divides by N·K instead of N. Know which one you are using when you compare losses or tune learning rates.
- **One-hot targets where class indices are expected (or the reverse).** `F.cross_entropy` accepts integer labels of shape (N,) or probabilities of shape (N, K); passing float one-hots of shape (N, K) works, but passing integer one-hots or labels of shape (N, 1) does not.

## Summary

- MSE, MAE, BCE and CE are negative log-likelihoods of Gaussian, Laplace, Bernoulli and categorical target models.
- An MSE-trained model predicts the conditional mean, an MAE-trained one the conditional median; Huber caps the gradient at ±δ for robustness.
- Compute BCE and CE from logits: max(z, 0) − yz + ln(1 + e^(−|z|)) and −z_y + logsumexp(z). Gradients: σ(z) − y and softmax(z) − onehot(y).
- Cross-entropy = entropy of the targets + KL(targets ‖ model); a fresh K-class classifier should score about ln K.
- Label smoothing (target (1 − ε)·onehot + ε/K) caps the optimal logit gap at ln[(1 − ε + ε/K)/(ε/K)].

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics*, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732
- Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). Rethinking the Inception architecture for computer vision. *CVPR 2016*, 2818–2826. https://arxiv.org/abs/1512.00567
- Müller, R., Kornblith, S., Hinton, G. (2019). When does label smoothing help? *Advances in Neural Information Processing Systems 32*. https://arxiv.org/abs/1906.02629
- Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*. MIT Press. Section 6.2, "Gradient-Based Learning" (cost functions as maximum likelihood). https://www.deeplearningbook.org
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 8.3, "Parameter Estimation". https://mml-book.com
- PyTorch documentation: `torch.nn.functional` loss functions. https://pytorch.org/docs/stable/nn.functional.html#loss-functions
