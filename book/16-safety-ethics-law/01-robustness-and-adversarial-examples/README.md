# 16.1 Robustness and adversarial examples

> Track: **Core** · Time: ~100 min · Prerequisites: [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [2.10 Partial derivatives and gradients](../../02-math-foundations/10-partial-derivatives-and-gradients/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: derive and implement FGSM and PGD attacks, measure robust accuracy correctly, explain why high-dimensional linear models are fragile, make a classifier more robust with adversarial training, and demonstrate and reason about training-data poisoning, backdoors, model extraction and nearest-neighbour leakage.

**Origin.** Biggio et al. (2013) and Szegedy et al. (2014) showed that tiny, deliberately chosen input changes flip the predictions of trained classifiers; Szegedy et al. named them *adversarial examples*. Goodfellow, Shlens and Szegedy (2015) explained them by the near-linearity of networks and introduced the fast gradient sign method (FGSM). Madry et al. (2018) framed robustness as a min-max problem and made projected gradient descent (PGD) the standard attack and training method ([references](#references)).

## Why this matters

A test-set accuracy of 98% says how a model behaves on inputs drawn like the training data. It says nothing about inputs chosen by someone who wants the model to fail: a spam filter facing spammers, a malware detector facing malware authors, a content filter or LLM facing a user who tries to jailbreak it. Below you will take a digit classifier with 97.6% test accuracy and, by moving every pixel by at most 10% of its range, drive its accuracy down to 31%. Random noise of the same size barely changes it. Robustness has to be measured against an attacker, with an attack strong enough to be credible, or it has not been measured at all.

## Intuition

Take a linear score s(x) = w·x with 64 inputs. Push every input by ε in the direction of the sign of its weight. Each input changes the score by ε·|wᵢ|, and all 64 changes point the same way, so the score moves by ε·(|w₁| + ... + |w₆₄|) = ε‖w‖₁. No single pixel changed much, but the total is large. With a million inputs (a 600 × 600 colour image) the same per-pixel budget moves the score far more. Random ±ε noise, in contrast, mostly cancels: its effect on the score grows only like the square root of the number of inputs.

```mermaid
flowchart LR
    A["clean digit, predicted 3"] --> B["gradient of loss<br/>w.r.t. pixels"]
    B --> C["sign of each entry,<br/>times eps"]
    C --> D["add, clip to [0, 1]"]
    D --> E["looks the same,<br/>predicted 8"]
```

An attack is an optimisation problem over the input with the model's weights fixed. Training adjusts weights to lower the loss; an attack adjusts the input to raise it.

## The idea, precisely

**Threat model.** We fix a classifier with loss L(θ, x, y) (cross-entropy), parameters θ, input x and label y. The attacker may add any perturbation δ in the set

```text
S = { δ : ‖δ‖∞ ≤ ε }        ‖δ‖∞ = maxᵢ |δᵢ|  (largest change of any one pixel)
```

and the result must stay a valid image, x + δ ∈ [0, 1]ᵈ. The attacker's problem is

```text
δ* = argmax_{δ ∈ S}  L(θ, x + δ, y)
```

**Robust accuracy** at radius ε is the fraction of test points that stay correctly classified under the best attack you can find. Any real attack gives an *upper bound* on the true robust accuracy, so stronger attacks give tighter (lower) numbers.

**FGSM.** Replace L by its first-order Taylor expansion around x: L(x + δ) ≈ L(x) + δ·g with g = ∇ₓL(θ, x, y). Maximising δ·g subject to |δᵢ| ≤ ε is done coordinate by coordinate: take δᵢ = ε·sign(gᵢ). So

```text
x_FGSM = clip_[0,1]( x + ε · sign(∇ₓ L(θ, x, y)) )
```

and the linearised loss increases by δ·g = ε Σ|gᵢ| = ε‖g‖₁. The ℓ₁ norm appears because it is the dual norm of ℓ∞.

**The gradient for softmax regression.** For logits z = Wᵀx + b, probabilities p = softmax(z) and cross-entropy L = −log p_y, the chain rule gives ∂L/∂z = p − e_y (e_y is the one-hot vector of y), so

```text
∇ₓ L = W (p − e_y)
```

**PGD.** FGSM takes one step and trusts the linear approximation. PGD takes T smaller steps and after each one projects back into the allowed set:

```text
x⁰ = x + uniform(−ε, ε)          (random start, then project)
x^{t+1} = Π( x^t + α · sign(∇ₓ L(θ, x^t, y)) )
Π(z) = clip(clip(z, x−ε, x+ε), 0, 1)
```

Projection onto an ℓ∞ ball intersected with a box is just elementwise clipping, because both constraints act on each pixel separately. A common choice is α = 2.5ε/T, so the steps can cross the ball and still reach a corner.

**Adversarial training.** Madry et al. replace the usual training objective by the robust one:

```text
min_θ  E_(x,y) [ max_{δ ∈ S} L(θ, x + δ, y) ]
```

Inner maximisation: run PGD on each batch. Outer minimisation: take an ordinary gradient step on the loss at the adversarial points. Danskin's theorem says that, at an exact inner maximiser, the gradient of the inner max with respect to θ is the gradient of L at that maximiser, which is why "attack, then train on the attacked batch" is the right gradient (approximately, because PGD only approximates the max).

## Build it

The from-scratch code lives in [`src/adversarial.py`](src/adversarial.py). We use scikit-learn's bundled 8 × 8 digits (1,797 images, pixel values 0 to 16) scaled to [0, 1], so ε = 0.1 means "each pixel may move by 1.6 grey levels out of 16".

### Step 1: a softmax-regression digit classifier

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from adversarial import (train_softmax, accuracy, input_gradient, fgsm, pgd,
                         robust_accuracy, cross_entropy)

digits = load_digits()
X, y = digits.data / 16.0, digits.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

W, b = train_softmax(X_tr, y_tr, k=10)
print(f"clean test accuracy: {accuracy(W, b, X_te, y_te):.3f}")
```

```text
clean test accuracy: 0.956
```

### Step 2: check the input gradient against finite differences

An attack is only as good as its gradient, so test it first. We nudge one pixel up and down and compare.

```python
x0, y0 = X_te[:1], y_te[:1]
g = input_gradient(W, b, x0, y0)[0]
h, i = 1e-5, 36
e = np.zeros(64); e[i] = h
numeric = (cross_entropy(W, b, x0 + e, y0) - cross_entropy(W, b, x0 - e, y0))[0] / (2 * h)
print(f"analytic {g[i]:.6f}   numeric {numeric:.6f}")
```

```text
analytic 0.071242   numeric 0.071242
```

### Step 3: how far is the decision boundary?

For a linear model we can compute the attack's effect exactly. Take a test digit, its true class c and any other class r. The margin is m = z_c − z_r. Moving each pixel by ε against sign(w_c − w_r) lowers the margin by ε‖w_c − w_r‖₁ (as long as no pixel hits 0 or 1), so the smallest ε that flips c to r is m / ‖w_c − w_r‖₁. Clipping can only make the attacker's job harder, so taking the minimum over r gives a lower bound on the ε needed, which is exact when no clip binds.

```python
def eps_to_flip(W, b, x, c):
    z = x @ W + b
    others = [r for r in range(W.shape[1]) if r != c]
    return min((z[c] - z[r]) / np.abs(W[:, c] - W[:, r]).sum() for r in others)

correct = np.flatnonzero((X_te @ W + b).argmax(axis=1) == y_te)
dists = np.array([eps_to_flip(W, b, X_te[i], y_te[i]) for i in correct])
print(f"median eps to flip over {len(dists)} correct test digits: {np.median(dists):.3f}")
pair_gaps = [np.abs(W[:, c] - W[:, r]).mean() for c in range(10) for r in range(c + 1, 10)]
print(f"mean |w_c - w_r| per pixel, averaged over the 45 class pairs: {np.mean(pair_gaps):.2f}")
```

```text
median eps to flip over 516 correct test digits: 0.112
mean |w_c - w_r| per pixel, averaged over the 45 class pairs: 0.45
```

The median correctly classified digit sits only about 0.11 per pixel from a wrong answer, out of a range of 1. The margin in logits can look comfortable, but it is spent 64 times over: each of the 64 weight differences, about 0.45 on average, contributes ε times its size.

### Step 4: FGSM versus random noise

Same budget, different direction: random ±ε per pixel against the signed gradient.

```python
grad_fn = lambda Z, t: input_gradient(W, b, Z, t)
rng = np.random.default_rng(0)
print(" eps   random   FGSM    PGD")
for eps in [0.05, 0.1, 0.2, 0.3]:
    noisy = np.clip(X_te + eps * rng.choice([-1.0, 1.0], size=X_te.shape), 0, 1)
    acc_rand = accuracy(W, b, noisy, y_te)
    acc_fgsm = accuracy(W, b, fgsm(X_te, y_te, grad_fn, eps), y_te)
    acc_pgd = robust_accuracy(W, b, X_te, y_te, eps, steps=20)
    print(f"{eps:4.2f}   {acc_rand:.3f}   {acc_fgsm:.3f}   {acc_pgd:.3f}")
```

```text
 eps   random   FGSM    PGD
0.05   0.957   0.870   0.870
0.10   0.950   0.683   0.678
0.20   0.922   0.185   0.180
0.30   0.872   0.002   0.002
```

Random noise of size 0.3 costs 8 points; the same budget aimed by the gradient costs 95. For this linear model PGD is barely stronger than FGSM: the loss of softmax regression is close to linear in x along these directions, so the one-step linear approximation is already almost optimal. That changes for neural networks below.

### Step 5: adversarial training

`train_softmax(..., adv_eps=0.1, adv_steps=7)` replaces every full batch with a 7-step PGD batch made against the current weights before each gradient step.

```python
W_adv, b_adv = train_softmax(X_tr, y_tr, k=10, adv_eps=0.1, adv_steps=7)
print("            clean   PGD 0.05  PGD 0.1  PGD 0.2")
for name, (Wm, bm) in [("standard", (W, b)), ("adv-trained", (W_adv, b_adv))]:
    row = [robust_accuracy(Wm, bm, X_te, y_te, e) for e in (0.05, 0.1, 0.2)]
    print(f"{name:11s} {accuracy(Wm, bm, X_te, y_te):.3f}   " + "    ".join(f"{a:.3f}" for a in row))
```

```text
            clean   PGD 0.05  PGD 0.1  PGD 0.2
standard    0.956   0.870    0.678    0.180
adv-trained 0.944   0.893    0.743    0.317
```

Robust accuracy at ε = 0.1 rises from 0.678 to 0.743 and clean accuracy drops 1.2 points. A linear model has little room to be both accurate and robust: its only defence is a smaller ‖w_c − w_r‖₁ relative to the margin. Madry et al. found that robustness needs extra capacity, which the next section confirms.

### Step 6: attacks on the training data and on the model itself

Everything so far attacked a finished model at prediction time (evasion). Two other attack surfaces matter for a deployed system: whoever can influence the **training data** (poisoning), and whoever can send queries to the model (extraction and leakage). [Treveil et al. (2020)](#references), chapter 5, list these among the security risks of ML in production. The code is in [`src/poisoning_extraction.py`](src/poisoning_extraction.py).

**Poisoning by label flipping.** The attacker controls the labels of some training rows. We relabel digit 4 as 9 for a growing share of the class-4 training images (a "region" of input space the attacker cares about), retrain, and compare with the same number of labels flipped at random over the whole training set.

```python
from poisoning_extraction import (add_trigger, agreement, attack_success_rate, backdoor_poison, extract_from_labels,
                                  extract_from_probabilities, flip_labels, one_nn_predict)
from adversarial import predict, softmax

fours = np.flatnonzero(y_tr == 4)
print(f"class-4 training images: {len(fours)}; clean model: accuracy {accuracy(W, b, X_te, y_te):.3f}, "
      f"recall of 4 {np.mean(predict(W, b, X_te)[y_te == 4] == 4):.3f}")
flip_rng = np.random.default_rng(0)
for share in (0.25, 0.5, 1.0):
    rows = flip_rng.choice(fours, int(share * len(fours)), replace=False)
    Wf, bf = train_softmax(X_tr, flip_labels(y_tr, rows, 9), k=10)
    print(f"4 -> 9 on {share:4.0%} of the 4s: accuracy {accuracy(Wf, bf, X_te, y_te):.3f}, "
          f"recall of 4 {np.mean(predict(Wf, bf, X_te)[y_te == 4] == 4):.3f}")
rows = flip_rng.choice(len(y_tr), len(fours), replace=False)
y_rand = y_tr.copy()
y_rand[rows] = (y_tr[rows] + flip_rng.integers(1, 10, len(rows))) % 10
Wr, br = train_softmax(X_tr, y_rand, k=10)
print(f"{len(fours)} labels flipped at random: accuracy {accuracy(Wr, br, X_te, y_te):.3f}, "
      f"recall of 4 {np.mean(predict(Wr, br, X_te)[y_te == 4] == 4):.3f}")
```

Expected output:

```text
class-4 training images: 127; clean model: accuracy 0.956, recall of 4 0.944
4 -> 9 on  25% of the 4s: accuracy 0.935, recall of 4 0.870
4 -> 9 on  50% of the 4s: accuracy 0.911, recall of 4 0.630
4 -> 9 on 100% of the 4s: accuracy 0.846, recall of 4 0.000
127 labels flipped at random: accuracy 0.954, recall of 4 0.963
```

The targeted flip hurts the attacked class far more than the same number of random flips, and the overall accuracy figure hides it: by-class recall is the metric that shows the damage ([6.6](../../06-classical-ml/06-evaluation-metrics/README.md)). Poisoning the training set of an SVM by optimising the injected points was studied by [Biggio, Nelson and Laskov (2012)](#references).

**A backdoor.** A subtler attack leaves ordinary behaviour intact. The attacker stamps a small fixed **trigger** (here the 2 × 2 patch in the bottom-right corner, which is usually dark in this dataset) onto a few percent of the training images and relabels them to a **target class** (0). The model learns the normal task and, in addition, "bright corner means 0". At test time the attacker adds the trigger to any image to steer the prediction. [Gu, Dolan-Gavitt and Garg (2017)](#references) showed this for neural networks (BadNets) and noted that it can arrive through a pretrained model or a training service you do not control. We measure **clean accuracy** (no trigger) and the **attack success rate**: among test images that are not 0, the share classified as 0 once triggered.

```python
print("poisoned share  rows  clean accuracy  attack success rate")
for share in (0.0, 0.01, 0.02, 0.05, 0.1):
    Xp, yp, rows = backdoor_poison(X_tr, y_tr, share, target=0, rng=np.random.default_rng(1))
    Wb, bb = train_softmax(Xp, yp, k=10)
    pred = lambda Z: predict(Wb, bb, Z)
    print(f"{share:>13.0%} {len(rows):>5}  {accuracy(Wb, bb, X_te, y_te):>14.3f}  {attack_success_rate(pred, X_te, y_te, 0):>19.3f}")
```

Expected output:

```text
poisoned share  rows  clean accuracy  attack success rate
           0%     0           0.956                0.000
           1%    13           0.954                0.185
           2%    25           0.956                0.444
           5%    63           0.950                0.866
          10%   126           0.946                0.961
```

With 5% of the rows poisoned the clean accuracy has moved by less than one point, so a test set cannot reveal the backdoor, while the trigger works on about 87% of inputs. Defences are mostly about the pipeline, not the model: know where every training row came from (provenance), do not train on data that strangers can write to without filtering and review (a public chatbot that learned from its users' messages was taught abusive language by coordinated users and quickly withdrawn), screen for rows that are outliers within their class, and check models you did not train yourself, for example by testing whether a small patch changes predictions across classes.

**Model extraction.** Anyone who can query a model can train a copy of it. The attacker needs no training data: random inputs, sent to a prediction API, and the answers as labels. Below the victim is the digit classifier `W, b`. The attacker trains a surrogate on n queries and we measure **agreement** with the victim on real digits. If the API returns only the class, agreement climbs slowly with n. If it returns the probabilities, a softmax regression leaks its own parameters: log pᶜ − log p⁰ = (wᶜ − w⁰)·x + (bᶜ − b⁰) is linear in the unknowns, so 65 queries (64 features plus the intercept) solve for them exactly, as [Tramèr et al. (2016)](#references) showed for logistic models served through prediction APIs.

```python
victim_label = lambda Z: predict(W, b, Z)
victim_proba = lambda Z: softmax(Z @ W + b)
truth = victim_label(X_te)
print("queries   labels only   with probabilities")
for n in (30, 65, 100, 300, 1000, 3000):
    Ws, bs = extract_from_labels(victim_label, n, 64, 10, np.random.default_rng(0))
    Wp, bp = extract_from_probabilities(victim_proba, n, 64, np.random.default_rng(0))
    print(f"{n:>7}   {agreement(predict(Ws, bs, X_te), truth):>11.3f}   {agreement(predict(Wp, bp, X_te), truth):>18.3f}")
```

Expected output:

```text
queries   labels only   with probabilities
     30         0.533                0.811
     65         0.524                1.000
    100         0.587                1.000
    300         0.781                1.000
   1000         0.957                1.000
   3000         0.980                1.000
```

Below 65 queries the linear system is under-determined, and from 65 on the copy is exact: every extra decimal in the output is information. Defences are limits on how much one party can learn: per-client rate limits and quotas, coarse outputs (the class, or a rounded confidence, not the full probability vector), monitoring for query patterns that look like a systematic sweep (many inputs unlike real traffic, which the input guards of [14.6](../../14-ml-production/06-model-serving/README.md) also see), and not exposing a model whose value is the model itself without a legal and commercial plan. For nonlinear models extraction is harder, and an attacker can still reach useful agreement from labels alone.

**Leakage from a nearest-neighbour model.** Some models hold their training data. A 1-nearest-neighbour regressor predicts the target of the closest training row, so anyone who knows a person's attributes (the **quasi-identifiers** of [16.3](../03-privacy-and-federated-learning/README.md)) and can query the model reads their target. Take 400 invented employees with age, years of experience and a postcode area, and a salary that depends on those plus individual noise.

```python
from sklearn.linear_model import Ridge

emp_rng = np.random.default_rng(3)
age = emp_rng.integers(22, 60, 400).astype(float)
exp = np.clip(age - 22 - emp_rng.integers(0, 8, 400), 0, None)
area = emp_rng.integers(1, 30, 400).astype(float)
emp_X = np.c_[age, exp, area]
salary = np.round(30000 + 900 * exp + 150 * area + emp_rng.normal(0, 4000, 400), -1)

ridge = Ridge(alpha=1.0).fit(emp_X, salary)
people = [0, 1, 2]
print("true salary    :", salary[people].tolist())
print("1-NN answer    :", one_nn_predict(emp_X, salary, emp_X[people]).tolist())
print("ridge answer   :", ridge.predict(emp_X[people]).round(-1).tolist())
nn_all, ridge_all = one_nn_predict(emp_X, salary, emp_X), ridge.predict(emp_X)
print("share of the 400 people whose exact salary comes back, 1-NN:", float(np.mean(nn_all == salary)))
print("share of the 400 people whose exact salary comes back, ridge:", float(np.mean(np.abs(ridge_all - salary) < 0.5)))
print("mean absolute error on these people, 1-NN and ridge:", round(float(np.abs(nn_all - salary).mean()), 1),
      round(float(np.abs(ridge_all - salary).mean())))
```

Expected output:

```text
true salary    : [59990.0, 33160.0, 38100.0]
1-NN answer    : [59990.0, 33160.0, 38100.0]
ridge answer   : [57590.0, 31720.0, 34110.0]
share of the 400 people whose exact salary comes back, 1-NN: 0.99
share of the 400 people whose exact salary comes back, ridge: 0.0
mean absolute error on these people, 1-NN and ridge: 48.8 3228
```

The 1-NN model returns the exact salary of nearly everyone, and the smooth model only an estimate. The exceptions are people who share all three attributes with someone else, where the model returns one of the shared salaries: the leak is a property of the memorised rows, and it is exact when the attributes single a person out. Hiding the training file does not help when the model is the training file; this is the memorisation that [16.3](../03-privacy-and-federated-learning/README.md) measures with membership inference and that differential privacy bounds. The same lesson applies to a model that must not reveal training records: do not ship nearest-neighbour or other memorising models over sensitive data without a privacy analysis ([16.6](../06-ai-regulation/README.md) covers the legal side).

**A false comfort to avoid.** It is sometimes claimed that simple models such as logistic regression are immune to adversarial attacks. This chapter shows the opposite: Steps 3 and 4 push a softmax regression from 95.6% to 0.2% accuracy at ε = 0.3, and its linearity is exactly why ε·‖w‖₁ grows with the number of inputs. Simpler models are easier to analyse and to explain, not harder to attack; poisoning and extraction work on them as well, as the experiments above show.

**Security by design.** Treat the model like any other exposed component: authenticate callers, rate-limit them, log queries, restrict who may change training data and model files (see [14.12](../../14-ml-production/12-containers-and-supply-chain-security/README.md) for supply-chain controls), and give outsiders a way to report problems, such as a published contact and, where the organisation can afford it, a bug-bounty programme. Include these threats in the risk register of [14.13](../../14-ml-production/13-ml-risk-and-governance-process/README.md): "adversarial attack" is one of the sources of model risk listed there.

## Use it

With PyTorch, autograd supplies ∇ₓL for any network, so FGSM and PGD are a few lines ([`src/adversarial_torch.py`](src/adversarial_torch.py)). First, check that autograd gives the same input gradient as our formula for the linear model.

```python
import torch
import torch.nn.functional as F
from adversarial_torch import fgsm_torch, pgd_torch, train_torch, accuracy_torch

torch.set_num_threads(1)
xt = torch.tensor(X_te[:5], dtype=torch.float64, requires_grad=True)
loss = F.cross_entropy(xt @ torch.tensor(W) + torch.tensor(b), torch.tensor(y_te[:5]), reduction="sum")
(g_torch,) = torch.autograd.grad(loss, xt)
print("matches W (p - e_y):", np.allclose(g_torch.numpy(), input_gradient(W, b, X_te[:5], y_te[:5]), atol=1e-12))
```

```text
matches W (p - e_y): True
```

Now a one-hidden-layer network (64 → 128 → 10, ReLU), trained normally and with PGD adversarial training at ε = 0.1 (7 PGD steps per mini-batch). Each takes a few seconds on a laptop CPU. On a model this small, fixed overheads hide the (steps + 1)× training cost that dominates on real networks.

```python
Xtr_t, ytr_t = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr)
Xte_t, yte_t = torch.tensor(X_te, dtype=torch.float32), torch.tensor(y_te)

mlp = train_torch(Xtr_t, ytr_t)
mlp_adv = train_torch(Xtr_t, ytr_t, adv_eps=0.1)

print("                  eps   FGSM    PGD-20")
for name, m in [("standard", mlp), ("adv-trained", mlp_adv)]:
    print(f"{name:11s} clean {accuracy_torch(m, Xte_t, yte_t):.3f}")
    for eps in (0.05, 0.1, 0.2):
        a_f = accuracy_torch(m, fgsm_torch(m, Xte_t, yte_t, eps), yte_t)
        a_p = accuracy_torch(m, pgd_torch(m, Xte_t, yte_t, eps, steps=20), yte_t)
        print(f"{'':17s} {eps:4.2f}   {a_f:.3f}   {a_p:.3f}")
```

```text
                  eps   FGSM    PGD-20
standard    clean 0.976
                  0.05   0.809   0.802
                  0.10   0.357   0.311
                  0.20   0.052   0.002
adv-trained clean 0.987
                  0.05   0.954   0.950
                  0.10   0.861   0.841
                  0.20   0.413   0.281
```

Exact digits can differ slightly across PyTorch versions and CPUs; the pattern does not. Three lessons:

1. The more accurate network is *more* fragile than the linear model (0.311 versus 0.678 at ε = 0.1). Clean accuracy and robustness are different properties.
2. On the network, PGD finds failures FGSM misses (0.002 versus 0.052 at ε = 0.2). Always evaluate with a multi-step attack.
3. PGD training lifts robust accuracy at ε = 0.1 from 0.311 to 0.841. At ε = 0.2, beyond the training radius, robustness falls off. On these tiny, easy images clean accuracy even went up; on harder datasets such as CIFAR-10 adversarial training typically costs several points of clean accuracy (Tsipras et al. 2019), and PGD training multiplies training cost by roughly the number of attack steps plus one.

Empirical defences can only be tested, never proven. *Certified* defences prove that no perturbation within a radius changes the prediction; randomized smoothing (Cohen, Rosenfeld and Kolter 2019), which classifies by majority vote over Gaussian-noised copies of the input, is the best-known method that scales to ImageNet-size models; it certifies ℓ₂ radii, and the radii it can certify are much smaller than the radii at which empirical defences still resist attacks.

For real evaluations people use maintained attack suites such as AutoAttack (Croce and Hein 2020), which combine several parameter-free attacks so that a weak, badly tuned attack cannot make a model look robust.

**Beyond ℓ∞ pixels.** The same logic covers ℓ₂ attacks (step along g/‖g‖₂ and project onto an ℓ₂ ball), physical attacks (printed adversarial images still fooled a phone camera in Kurakin et al. 2017), and attacks on LLMs, where an optimiser searches over token strings instead of pixels: Zou et al. (2023) found suffixes that make aligned chat models comply with harmful requests, and those suffixes transferred between models. Natural distribution shift (blur, fog, JPEG compression, new hospitals, new cameras) is a separate and equally real form of fragility; Hendrycks and Dietterich (2019) built corrupted versions of ImageNet to measure it. [Chapter 13.12](../../13-llm-and-agent-engineering/12-guardrails/README.md) covers prompt injection, the LLM-application form of the problem, and [14.8](../../14-ml-production/08-monitoring-and-drift/README.md) covers detecting drift in production.

## Common mistakes

- **Reporting robustness against a weak attack.** One FGSM step, no random start, too few steps or a step size that is too small all overestimate robustness. A useful check: robust accuracy must fall to about zero as ε grows large, and PGD with more steps or restarts must not lower it much further. If it does, your earlier number was wrong.
- **Gradient masking.** Defences that make gradients useless (non-differentiable preprocessing, randomness, saturated softmax) defeat gradient attacks without making the model robust. Athalye, Carlini and Wagner (2018) found that 7 of the 9 white-box defences accepted at ICLR 2018 relied on such obfuscated gradients, and circumvented 6 of them completely and 1 partially. Signs: black-box or transfer attacks work better than white-box ones; robustness does not drop as ε grows.
- **Forgetting the valid-input constraint.** Without clipping to [0, 1] the "adversarial image" is not an image. Without projecting each PGD step back into the ε-ball, the attack silently uses a larger budget.
- **Believing simple models are immune.** The linearity that makes softmax regression easy to analyse is what FGSM exploits (Steps 3 and 4), and poisoning and extraction work on it too. Test every model you ship.
- **Judging a model's integrity by overall test accuracy.** A backdoor or a targeted label flip can leave it unchanged. Check per-class recall, and know where the training data and any pretrained weights came from.
- **Evaluating on the training attack only.** A model trained against 7-step PGD at ε = 0.1 must be tested with a stronger attack (more steps, restarts) and at several radii.
- **Single-step adversarial training without care.** Training only on FGSM examples can lead to "catastrophic overfitting": the model becomes robust to FGSM but not to PGD. A random start and a well-chosen step size help (Wong, Rice and Kolter 2020); check with PGD.

## Summary

- An adversarial example is x + δ with ‖δ‖ small (here ‖δ‖∞ ≤ ε) that the model gets wrong. Robust accuracy is accuracy under the strongest attack you can run, so it is an upper bound.
- FGSM: x + ε·sign(∇ₓL), the exact maximiser of the linearised loss over the ℓ∞ ball; it raises the linearised loss by ε‖∇ₓL‖₁.
- PGD: repeated small signed steps with a random start, each followed by clipping to the ε-ball and the pixel range. It is the standard first-order attack.
- High-dimensional linear pieces make models fragile: ε·‖w‖₁ grows with the number of inputs, while random noise largely cancels.
- Adversarial training, min over θ of the max over δ of the loss, is the most reliable empirical defence; it costs training time, often clean accuracy, and protects mainly at the radius trained for.
- Poisoning changes the training data: a targeted label flip damages one class while overall accuracy hides it, and a backdoor (a small trigger plus a target label on a few percent of rows) leaves clean accuracy intact while the trigger steers predictions.
- Anyone with query access can copy a model: with probabilities, a softmax regression is recovered exactly from d + 1 queries; with labels only, agreement grows with the number of queries. Limit and watch queries, and return coarse outputs.
- A nearest-neighbour model returns training targets verbatim. Linear and other simple models are not immune to adversarial attacks, poisoning or extraction.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Biggio, B., Corona, I., Maiorca, D., Nelson, B., Šrndić, N., Laskov, P., Giacinto, G., Roli, F. (2013). Evasion attacks against machine learning at test time. *ECML PKDD 2013*, LNCS 8190, 387–402. https://doi.org/10.1007/978-3-642-40994-3_25
- Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I., Fergus, R. (2014). Intriguing properties of neural networks. *ICLR 2014*. https://arxiv.org/abs/1312.6199
- Goodfellow, I. J., Shlens, J., Szegedy, C. (2015). Explaining and harnessing adversarial examples. *ICLR 2015*. https://arxiv.org/abs/1412.6572
- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. *ICLR 2018*. https://arxiv.org/abs/1706.06083
- Kurakin, A., Goodfellow, I., Bengio, S. (2017). Adversarial examples in the physical world. *ICLR 2017 Workshop*. https://arxiv.org/abs/1607.02533
- Athalye, A., Carlini, N., Wagner, D. (2018). Obfuscated gradients give a false sense of security: circumventing defenses to adversarial examples. *ICML 2018*. https://arxiv.org/abs/1802.00420
- Tsipras, D., Santurkar, S., Engstrom, L., Turner, A., Madry, A. (2019). Robustness may be at odds with accuracy. *ICLR 2019*. https://arxiv.org/abs/1805.12152
- Hendrycks, D., Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR 2019*. https://arxiv.org/abs/1903.12261
- Cohen, J., Rosenfeld, E., Kolter, J. Z. (2019). Certified adversarial robustness via randomized smoothing. *ICML 2019*. https://arxiv.org/abs/1902.02918
- Croce, F., Hein, M. (2020). Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. *ICML 2020*. https://arxiv.org/abs/2003.01690
- Wong, E., Rice, L., Kolter, J. Z. (2020). Fast is better than free: revisiting adversarial training. *ICLR 2020*. https://arxiv.org/abs/2001.03994
- Biggio, B., Nelson, B., Laskov, P. (2012). Poisoning attacks against support vector machines. *ICML 2012*. https://arxiv.org/abs/1206.6389
- Gu, T., Dolan-Gavitt, B., Garg, S. (2017). BadNets: identifying vulnerabilities in the machine learning model supply chain. https://arxiv.org/abs/1708.06733
- Tramèr, F., Zhang, F., Juels, A., Reiter, M. K., Ristenpart, T. (2016). Stealing machine learning models via prediction APIs. *USENIX Security 2016*. https://arxiv.org/abs/1609.02943
- Treveil, M., and the Dataiku Team (2020). *Introducing MLOps*, O'Reilly. Chapter 5 (machine-learning security: adversarial attacks and other vulnerabilities).
- Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., Fredrikson, M. (2023). Universal and transferable adversarial attacks on aligned language models. https://arxiv.org/abs/2307.15043
