# 3.14 Information theory: entropy, cross-entropy, KL

> Track: **Core** · Time: ~70 min · Prerequisites: [3.3 Random variables and distributions](../03-random-variables/README.md), [3.4 Expectation, variance, covariance](../04-expectation-variance-covariance/README.md), [3.9 Estimation: MLE and MAP](../09-mle-and-map/README.md)
>
> You will be able to: compute entropy, cross-entropy, KL divergence and mutual information by hand and in code, explain why minimizing log loss is maximum likelihood, and use the PyTorch, SciPy and scikit-learn versions without mixing up their conventions.

**Origin.** Claude Shannon founded information theory in "A Mathematical Theory of Communication" (1948), defining entropy as the average information of a source and proving it is the limit of lossless compression ([Shannon 1948](#references)). Solomon Kullback and Richard Leibler introduced the divergence that bears their names in 1951 ([Kullback & Leibler 1951](#references)).

## Why this matters

Train a classifier in PyTorch and the loss is `cross_entropy`. A language model's quality is reported as perplexity, which is an exponentiated cross-entropy. Decision trees choose splits by information gain. Variational autoencoders and knowledge distillation minimize KL divergences, and so does the RLHF penalty that keeps a fine-tuned LLM close to its base model. All of these are the same four quantities. Knowing what they measure tells you why a loss is the right one, why a model with 99% accuracy can have terrible log loss, and why `KL(p‖q)` and `KL(q‖p)` give different models.

## Intuition

**Information is surprise.** Learning that a fair coin landed heads tells you one bit: one yes/no question's worth. Learning that a coin which lands heads 99% of the time landed heads tells you almost nothing; you expected it. Learning it landed tails is a big surprise. Shannon measured the surprise of an outcome with probability p as −log₂ p bits: 1 bit for p = 1/2, 0.0145 bits for p = 0.99, 6.64 bits for p = 0.01.

**Entropy is average surprise.** Average the surprise over outcomes, weighted by how often they happen, and you get the entropy: how unpredictable the source is, and the fewest bits per symbol that any lossless code can use on average.

A concrete case. A weather station reports one of four states with these probabilities, and we want to send reports in binary:

| state | probability | surprise (bits) | good code |
| --- | --- | --- | --- |
| sun | 1/2 | 1 | `0` |
| cloud | 1/4 | 2 | `10` |
| rain | 1/8 | 3 | `110` |
| snow | 1/8 | 3 | `111` |

Giving common states short codes, the average length is ½·1 + ¼·2 + ⅛·3 + ⅛·3 = 1.75 bits, less than the 2 bits of a fixed-length code. 1.75 is also the entropy, so this code is optimal. Here each code length equals the surprise exactly because all probabilities are powers of 1/2.

**Cross-entropy is the cost of using the wrong code.** If you designed the code believing the four states were equally likely (2 bits each) but the true probabilities are as in the table, you pay 2 bits on average instead of 1.75. That average length under the wrong beliefs is the cross-entropy; the 0.25 bits wasted is the KL divergence.

## The idea, precisely

Let p and q be distributions over the same K outcomes. Logs are base 2 for **bits** and base e for **nats** (1 nat = 1/ln 2 ≈ 1.443 bits). Machine-learning libraries use nats. We use 0·log 0 = 0.

```text
surprisal        I(x)     = −log p(x)
entropy          H(p)     = −Σ p(x) log p(x)                  = E_p[−log p(X)]
cross-entropy    H(p, q)  = −Σ p(x) log q(x)                  = E_p[−log q(X)]
KL divergence    KL(p‖q)  = Σ p(x) log( p(x) / q(x) )         = H(p, q) − H(p)
```

**Facts about entropy.** 0 ≤ H(p) ≤ log K. It is 0 exactly when one outcome is certain and log K exactly when p is uniform. For a coin with P(heads) = θ, the **binary entropy** is H(θ) = −θ log θ − (1 − θ) log(1 − θ), with a maximum of 1 bit at θ = 1/2.

**KL is never negative (Gibbs' inequality).** log is concave, so Jensen's inequality E[log Z] ≤ log E[Z] applies with Z = q(X)/p(X) and X ~ p:

```text
−KL(p‖q) = Σ p log(q/p) ≤ log Σ p · (q/p) = log Σ q ≤ log 1 = 0
```

So KL(p‖q) ≥ 0, with equality only when p = q. Two consequences: cross-entropy is always at least the entropy, H(p, q) ≥ H(p); and KL behaves like a distance in that it is zero only for identical distributions. It is not a true distance: it is **not symmetric**, and it can be infinite (whenever q(x) = 0 for some x with p(x) > 0).

**The asymmetry has teeth.** KL(p‖q) averages over p, so it punishes q heavily for putting little mass where p has mass ("mass-covering"). KL(q‖p) averages over q, so it punishes q for putting mass where p has little ("mode-seeking"). Fitting a simple q to a two-peaked p, the first choice spreads q over both peaks, the second locks onto one. Variational inference minimizes KL(q‖p); maximum likelihood minimizes KL(p‖q), as we show next.

**Log loss is cross-entropy, and minimizing it is maximum likelihood.** A classifier outputs a distribution q_θ(y | x). On a dataset of n labelled examples, the average log loss is

```text
L(θ) = −(1/n) Σᵢ log q_θ(yᵢ | xᵢ)
```

That is exactly the cross-entropy between the **empirical distribution** of the labels (all mass on the observed yᵢ) and the model's prediction, averaged over examples. It is also −1/n times the log-likelihood of [3.9](../09-mle-and-map/README.md). So:

```text
minimize log loss  ⇔  minimize cross-entropy  ⇔  maximize likelihood  ⇔  minimize KL(data ‖ model)
```

The last step holds because H(p_data, q_θ) = H(p_data) + KL(p_data‖q_θ), and H(p_data) does not depend on θ. For binary labels the per-example loss is −[y log q + (1 − y) log(1 − q)], the **binary cross-entropy**.

A language model trained this way reports **perplexity** = exp(average cross-entropy in nats). A perplexity of 20 means the model is, on average, as uncertain as a uniform choice among 20 tokens.

**Joint and conditional entropy, and mutual information.** For two discrete variables X and Y, H(X, Y) is the entropy of the joint distribution, and H(X | Y) = H(X, Y) − H(Y) is the average uncertainty left about X once Y is known. The **mutual information**

```text
I(X; Y) = H(X) − H(X | Y) = H(X) + H(Y) − H(X, Y) = KL( p(x, y) ‖ p(x) p(y) )
```

is the reduction in uncertainty about X from learning Y. It is symmetric, non-negative (it is a KL), and zero exactly when X and Y are independent. Unlike correlation, it detects any kind of dependence, not just linear. A decision tree's **information gain** for a split is the mutual information between the split and the label ([6.10](../../06-classical-ml/10-decision-trees/README.md)).

## Build it

The functions live in [`src/information_theory.py`](src/information_theory.py).

### Step 1: entropy in bits

```python
import numpy as np
from information_theory import cross_entropy, entropy, kl_divergence

for name, p in [("fair coin", [0.5, 0.5]), ("biased coin 0.9", [0.9, 0.1]), ("certain", [1.0, 0.0]),
                ("fair 8-sided die", [1 / 8] * 8), ("weather", [1 / 2, 1 / 4, 1 / 8, 1 / 8])]:
    print(f"{name:>17}: H = {entropy(p, base=2):.4f} bits")
```

Expected output:

```text
        fair coin: H = 1.0000 bits
  biased coin 0.9: H = 0.4690 bits
          certain: H = 0.0000 bits
 fair 8-sided die: H = 3.0000 bits
          weather: H = 1.7500 bits
```

### Step 2: the wrong code costs exactly the KL

```python
weather = np.array([1 / 2, 1 / 4, 1 / 8, 1 / 8])
uniform = np.full(4, 1 / 4)
code_lengths = np.array([1, 2, 3, 3])                   # 0, 10, 110, 111
print(f"average length of the good code: {(weather * code_lengths).sum()} bits")
print(f"H(p)        = {entropy(weather, 2):.3f} bits")
print(f"H(p, unif)  = {cross_entropy(weather, uniform, 2):.3f} bits")
print(f"KL(p||unif) = {kl_divergence(weather, uniform, 2):.3f} bits")
print(f"KL(unif||p) = {kl_divergence(uniform, weather, 2):.3f} bits   (not symmetric)")
```

Expected output:

```text
average length of the good code: 1.75 bits
H(p)        = 1.750 bits
H(p, unif)  = 2.000 bits
KL(p||unif) = 0.250 bits
KL(unif||p) = 0.250 bits   (not symmetric)
```

A coincidence: for this pair the two directions happen to agree. Try a less tidy pair:

```python
p3 = np.array([0.8, 0.15, 0.05])
q3 = np.array([0.4, 0.4, 0.2])
print(f"KL(p||q) = {kl_divergence(p3, q3):.4f} nats, KL(q||p) = {kl_divergence(q3, p3):.4f} nats")
print("KL(p||r) with r missing an outcome p uses:", kl_divergence(p3, [0.5, 0.5, 0.0]))
```

Expected output:

```text
KL(p||q) = 0.3381 nats, KL(q||p) = 0.3923 nats
KL(p||r) with r missing an outcome p uses: inf
```

A model that assigns probability 0 to something that happens is infinitely wrong in KL and in log loss. That is why classifiers clip probabilities. Softmax never assigns exactly zero in exact arithmetic, which is why losses are computed from logits (log-softmax) rather than from probabilities.

### Step 3: log loss on a real classifier

Logistic regression on scikit-learn's bundled breast cancer data. We compute the test log loss ourselves and confirm it is the average negative log-likelihood.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from information_theory import binary_log_loss

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5_000)).fit(X_tr, y_tr)
q = clf.predict_proba(X_te)[:, 1]

ours = binary_log_loss(y_te, q)
nll = -np.mean(np.log(np.where(y_te == 1, q, 1 - q)))
print(f"test log loss = {ours:.4f} nats = average NLL {nll:.4f}")
print(f"accuracy = {((q > 0.5) == y_te).mean():.3f}")
print(f"baseline (predict the training base rate {y_tr.mean():.3f}): {binary_log_loss(y_te, np.full_like(q, y_tr.mean())):.4f} nats")
print(f"entropy of the test labels: {entropy([1 - y_te.mean(), y_te.mean()]):.4f} nats")
```

Expected output:

```text
test log loss = 0.0846 nats = average NLL 0.0846
accuracy = 0.959
baseline (predict the training base rate 0.628): 0.6612 nats
entropy of the test labels: 0.6612 nats
```

A model that ignores the inputs and always predicts the base rate has log loss equal to the label entropy: that is the floor for "knowing nothing about x". Our model gets far below it.

### Step 4: confident mistakes dominate log loss

```python
q_bad = q.copy()
worst = np.argmax(np.abs(y_te - q))                     # the test point the model gets most wrong
print(f"worst point: label {y_te[worst]}, predicted P(y=1) = {q[worst]:.4f}, "
      f"its loss = {-np.log(abs(1 - y_te[worst] - q[worst])):.2f} nats")
q_bad[worst] = 1 - 1e-6 if y_te[worst] == 0 else 1e-6     # make that mistake extremely confident
print(f"log loss after one overconfident error: {binary_log_loss(y_te, q_bad):.4f}")
print(f"accuracy unchanged: {((q_bad > 0.5) == y_te).mean():.3f}")
```

Expected output:

```text
worst point: label 0, predicted P(y=1) = 0.9024, its loss = 2.33 nats
log loss after one overconfident error: 0.1517
accuracy unchanged: 0.959
```

One extremely confident wrong answer out of 171 nearly doubled the log loss without changing accuracy. Log loss measures the quality of probabilities, not just of decisions.

### Step 5: mutual information

Weather (rain or dry) and whether a commuter carries an umbrella, as a joint probability table:

```python
from information_theory import joint_table, mutual_information

#                 umbrella, none
joint = np.array([[0.25, 0.05],     # rain
                  [0.10, 0.60]])    # dry
h_rain = entropy(joint.sum(axis=1), 2)
h_joint = entropy(joint.ravel(), 2)
h_umb = entropy(joint.sum(axis=0), 2)
print(f"H(weather) = {h_rain:.4f}, H(weather | umbrella) = {h_joint - h_umb:.4f} bits")
print(f"I(weather; umbrella) = {mutual_information(joint, 2):.4f} bits = {h_rain - (h_joint - h_umb):.4f}")

rng = np.random.default_rng(0)
x = rng.integers(0, 4, size=10_000)
print(f"I for independent variables (sample): {mutual_information(joint_table(x, rng.integers(0, 3, 10_000))):.4f} nats")
print(f"I(X; X mod 2) = {mutual_information(joint_table(x, x % 2), 2):.4f} bits (X mod 2 is one bit of X)")
```

Expected output:

```text
H(weather) = 0.8813, H(weather | umbrella) = 0.5564 bits
I(weather; umbrella) = 0.3249 bits = 0.3249
I for independent variables (sample): 0.0003 nats
I(X; X mod 2) = 1.0000 bits (X mod 2 is one bit of X)
```

Seeing the umbrella removes about 0.32 of the 0.88 bits of uncertainty about the weather. The independent pair's estimate is not exactly zero: plug-in estimates of mutual information from samples are biased upward, a real issue when you rank features by estimated MI.

## Use it

```python
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import log_loss, mutual_info_score
from information_theory import categorical_cross_entropy_from_logits

print("scipy entropy (bits):", stats.entropy(weather, base=2), " ours:", entropy(weather, 2))
print("scipy entropy(p, q) is KL:", round(stats.entropy(p3, q3), 4), " ours:", round(kl_divergence(p3, q3), 4))
print("sklearn log_loss:", round(log_loss(y_te, q), 4), " ours:", round(binary_log_loss(y_te, q), 4))
print("sklearn mutual_info_score (nats):", round(mutual_info_score(x, x % 2), 4),
      " ours:", round(mutual_information(joint_table(x, x % 2)), 4))

torch.manual_seed(0)
logits = torch.randn(5, 3)
labels = torch.tensor([0, 2, 1, 1, 0])
print("torch cross_entropy:", round(F.cross_entropy(logits, labels).item(), 4),
      " ours:", round(categorical_cross_entropy_from_logits(logits.numpy(), labels.numpy()), 4))

# F.kl_div(input, target) computes KL(target || exp(input)): input must be LOG-probabilities of q.
kl_torch = F.kl_div(torch.log(torch.tensor(q3)), torch.tensor(p3), reduction="sum")
print("torch kl_div(log q, p):", round(kl_torch.item(), 4), " = KL(p||q):", round(kl_divergence(p3, q3), 4))
```

Expected output:

```text
scipy entropy (bits): 1.75  ours: 1.75
scipy entropy(p, q) is KL: 0.3381  ours: 0.3381
sklearn log_loss: 0.0846  ours: 0.0846
sklearn mutual_info_score (nats): 0.6931  ours: 0.6931
torch cross_entropy: 1.3412  ours: 1.3412
torch kl_div(log q, p): 0.3381  = KL(p||q): 0.3381
```

`I(X; X mod 2)` is 0.6931 nats = ln 2, which is 1 bit. Note that `F.cross_entropy` takes raw **logits** (it applies log-softmax itself), and `F.kl_div` takes the model's **log-probabilities** first and the target distribution second.

## Common mistakes

- **Mixing bits and nats.** Libraries use natural logs. A "loss of 0.69" for a binary classifier is ln 2: it is guessing 50/50. Divide by ln 2 to get bits.
- **Feeding probabilities where logits are expected.** `torch.nn.functional.cross_entropy` and `nn.CrossEntropyLoss` apply softmax internally. Passing softmax outputs applies it twice, and training quietly gets worse.
- **Getting the KL argument order wrong.** `scipy.stats.entropy(p, q)` is KL(p‖q); `F.kl_div(log_q, p)` is also KL(p‖q), with the arguments the other way round. The directions are different quantities.
- **Assuming every book uses the same letters for cross-entropy.** Here H(p, q) has p as the data or target and q as the model. Some books and libraries swap the letters (the PyTorch-style loss in [8.6](../../08-deep-learning-core/06-loss-functions/README.md) calls the model p and the target t, and writes H(t, p)). Always read the first slot as the distribution you average over, which is the data for a training loss.
- **Judging probabilistic models by accuracy alone.** Step 4: one overconfident error moved log loss a lot and accuracy not at all. Report log loss (or the Brier score) when the probabilities will be used.
- **Trusting small-sample mutual information.** Plug-in MI is biased upward and is never exactly zero on finite data. Compare with a shuffled baseline before calling a feature informative.

## Summary

- Surprisal −log p; entropy H(p) = −Σ p log p is average surprisal and the minimum average code length. Uniform maximizes it at log K.
- Cross-entropy H(p, q) = −Σ p log q ≥ H(p), with p the data or target and q the model; KL(p‖q) = H(p, q) − H(p) ≥ 0 by Jensen, zero only if p = q, asymmetric, possibly infinite.
- Log loss is cross-entropy against the empirical labels; minimizing it is maximum likelihood and minimizes KL(data‖model). Perplexity = exp(cross-entropy).
- Mutual information I(X; Y) = H(X) − H(X | Y) = KL(p(x, y)‖p(x)p(y)) measures any dependence; it is information gain in decision trees.
- Conventions: libraries use nats; PyTorch's cross-entropy takes logits; `kl_div` takes log q first.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423 and 27(4), 623–656. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
- Kullback, S., Leibler, R. A. (1951). On information and sufficiency. *The Annals of Mathematical Statistics*, 22(1), 79–86. https://doi.org/10.1214/aoms/1177729694
- Cover, T. M., Thomas, J. A. (2006). *Elements of Information Theory*, 2nd ed. Wiley. Chapter 2 (entropy, relative entropy, mutual information) and Chapter 5 (data compression).
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 8.3 (maximum likelihood as minimizing the negative log-likelihood). https://mml-book.github.io
- PyTorch documentation: `torch.nn.functional.cross_entropy` and `torch.nn.functional.kl_div`. https://pytorch.org/docs/stable/nn.functional.html
