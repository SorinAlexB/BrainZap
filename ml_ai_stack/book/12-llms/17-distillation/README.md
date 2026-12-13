# 12.17 Knowledge distillation

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [12.11 Decoding and sampling](../11-decoding-and-sampling/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md)
>
> You will be able to: write the distillation loss with temperature and explain the T² factor, show that KL divergence and cross-entropy to the teacher give the same gradient, distil a small classifier and a small language model from a larger teacher, and distinguish token-level from sequence-level distillation.

**Origin.** [Bucilă, Caruana and Niculescu-Mizil (2006)](#references) showed that a small model trained to mimic a large ensemble, on data labelled by the ensemble, can keep most of its accuracy. [Ba and Caruana (2014)](#references) did so for neural networks by matching logits. [Hinton, Vinyals and Dean (2015)](#references) ("Distilling the knowledge in a neural network") introduced the temperature-softened targets and the T² scaling used today. [Kim and Rush (2016)](#references) proposed sequence-level distillation for translation, and [Sanh et al. (2019)](#references) released DistilBERT, a distilled BERT that the authors report as 40% smaller and 60% faster while retaining 97% of BERT's score on language-understanding benchmarks.

## Why this matters

A large model is expensive to serve: memory, latency and cost per token all scale with size. A small model trained on the same labels is cheaper but usually worse. Distillation closes part of that gap by training the small model (the student) on the large model's (the teacher's) outputs instead of, or as well as, the labels. Many deployed small language models are trained this way, and the same idea is used to turn a large reasoning model's outputs into training data for a small one ([12.16](../16-reasoning-models/README.md)). To use it well you need to know what the student actually receives (a full distribution, not a label), why a temperature is involved, what changes when the outputs are sequences, and what distillation cannot do (create capacity the student does not have).

## Intuition

A one-hot label says "this image is a 3" and nothing else. The teacher's output says "this is a 3, a bit like an 8, and not at all like a 1". Those small probabilities describe how classes relate; they are extra information per example, a richer training signal than one label. But a confident teacher gives them tiny numbers (0.9993 for the top class), which the loss barely sees. Dividing the logits by a temperature T > 1 before the softmax flattens the distribution and makes the small probabilities visible.

```mermaid
flowchart LR
    X["input x"] --> TM["teacher (large)"]
    X --> SM["student (small)"]
    TM -- "logits / T, softmax" --> P["soft targets p_T"]
    SM -- "logits / T, softmax" --> Q["student distribution q_T"]
    P --> L["loss: T² · KL(p_T ‖ q_T)<br/>(+ optional label loss)"]
    Q --> L
    L --> U["update student only"]
```

For language models the output is a sequence, not one label. You can distil position by position (the student matches the teacher's next-token distribution), or you can let the teacher write complete outputs and train the student on them as ordinary text. The chain rule of the KL divergence connects the two.

## The idea, precisely

**Soft targets.** For logits z ∈ ℝᴷ and temperature T > 0, `softmax_T(z)_i = exp(z_i / T) / Σ_j exp(z_j / T)`. T = 1 is the ordinary softmax; larger T moves the distribution toward uniform, smaller T toward one-hot. Let v be the teacher's logits and z the student's, with p = softmax_T(v) and q = softmax_T(z).

**The loss.** [Hinton et al. (2015)](#references) combine a soft and a hard term:

```text
L = α · T² · KL( p ‖ q )  +  (1 − α) · CE( y, softmax(z) )          KL(p‖q) = Σ_i p_i log(p_i / q_i)
```

with y the true label, α ∈ [0, 1], and the hard term computed at T = 1. The teacher is fixed. At test time the student runs at T = 1.

**KL versus cross-entropy.** The cross-entropy of q relative to p is H(p, q) = −Σ p_i log q_i = H(p) + KL(p‖q). The entropy H(p) of the teacher's distribution does not depend on the student, so the two losses differ by a constant and have the **same gradient**. "Distil with cross-entropy to the soft targets" and "distil with KL" are the same optimisation; only the reported value differs, and the cross-entropy cannot go below H(p). With a one-hot teacher, H(p) = 0 and both reduce to the ordinary label cross-entropy.

**The gradient and the T² factor.** Differentiating KL(p‖q) with respect to the student logit z_i (the teacher is fixed; q_i = softmax_T(z)_i):

```text
∂ KL(p‖q) / ∂ z_i  =  (1/T) · ( q_i − p_i )
```

For large T, expand exp(x/T) ≈ 1 + x/T and take logits with zero mean over the K classes (shifting all logits by a constant changes no softmax). Then q_i ≈ (1 + z_i/T)/K and p_i ≈ (1 + v_i/T)/K, so

```text
∂ KL / ∂ z_i  ≈  (1 / (K · T²)) · ( z_i − v_i )                 for large T
```

At high temperature, distillation is **logit matching**: the gradient is the difference of the logits, as in [Ba and Caruana (2014)](#references). The gradient of the soft term shrinks like 1/T². Multiplying the soft loss by T² keeps its gradient the same size whatever T, so that the relative weight of the soft and hard terms does not change when you change T. That is the whole purpose of the T² in the loss.

**Sequences.** An autoregressive model writes a response y = (y_1, ..., y_n) given x, with probability p(y | x) = Π_t p(y_t | x, y_<t). The distance between teacher p_T and student p_S over whole sequences is KL(p_T ‖ p_S). By the chain rule of the KL divergence,

```text
KL( p_T(y|x) ‖ p_S(y|x) )  =  E_{y ~ p_T} [ Σ_t  KL( p_T(· | x, y_<t) ‖ p_S(· | x, y_<t) ) ]
```

The prefixes y_<t are drawn from the **teacher**. Two practical recipes follow.

- **Token-level (word-level) distillation.** Take sequences from a training set, run the teacher over them, and minimise the per-position KL on those prefixes. Cheap, but the prefixes come from the data, not from the teacher, so it minimises a different expectation than the right-hand side above.
- **Sequence-level distillation** ([Kim and Rush 2016](#references)). Let the teacher generate outputs and train the student on them as if they were data. Sampling from p_T and minimising the cross-entropy of the sampled sequences is, in expectation, minimising the sequence KL (plus a constant). Kim and Rush instead used the teacher's beam-search output for each input, an approximation of the mode of p_T, and found that students trained that way produced better translations at their own decoding time. Adding the teacher's token distributions on the sampled prefixes (token-level soft targets on teacher samples) removes the sampling noise of the labels while keeping the right prefixes.

Training on the teacher's mode or on beam-search outputs is *biased* toward high-probability text: the student sees less diverse data than the teacher would produce, and its distribution becomes sharper than the teacher's.

**What distillation does not do.** The student cannot represent functions outside its model class. The teacher's soft targets are the best possible *labels* for the student's capacity, but the student's capacity is the limit. And the student is at most as good as its teacher on what the teacher is good at: distillation transfers behaviour, errors included.

## Build it

The code is in [`src/distill_toy.py`](src/distill_toy.py): the losses, a small MLP classifier, and a neural character language model that serves as teacher and student.

### Step 1: what a soft target looks like

Train a teacher (two hidden layers of 128 units) on 900 of the 1,797 digit images of scikit-learn, then look at its output for one test image at different temperatures.

```python
import copy
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.datasets import load_digits
from distill_toy import (CharLM, accuracy, context_matrix, distillation_loss, entropy, fit_classifier, generate_streams,
                         greedy_match, kl_soft, make_mlp, mean_kl, mean_nll, soft_cross_entropy, soft_probs,
                         student_probs, train_char_student)

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16.0, dtype=torch.float32), torch.tensor(y)
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
t_idx, s_idx, test_idx = perm[:900], perm[900:1350], perm[1350:]          # teacher data, student transfer set, test
xt, yt, xs, ys, xte, yte = X[t_idx], y[t_idx], X[s_idx], y[s_idx], X[test_idx], y[test_idx]

teacher = make_mlp(64, (128, 128), 10, seed=0)
fit_classifier(teacher, xt, lambda logits, ix: F.cross_entropy(logits, yt[ix]), epochs=40, seed=0)
print(f"teacher accuracy: train {accuracy(teacher, xt, yt):.3f}  test {accuracy(teacher, xte, yte):.3f}")

with torch.no_grad():
    v = teacher(xs)                                                           # teacher logits on the transfer set
i = int((v.argmax(1) == ys).nonzero()[0])
print("example image, true digit", int(ys[i]))
print("temperature   probability of digits 0..9")
for T in [1, 2, 4, 8]:
    print(f"{T:>11}   " + " ".join(f"{p:.3f}" for p in soft_probs(v[i], T).tolist()))
print("mean top-class probability over the transfer set:", {T: round(soft_probs(v, T).max(1).values.mean().item(), 3) for T in [1, 2, 4, 8]})
```

Expected output:

```text
teacher accuracy: train 1.000  test 0.966
example image, true digit 2
temperature   probability of digits 0..9
          1   0.000 0.001 0.996 0.000 0.000 0.000 0.000 0.000 0.003 0.000
          2   0.000 0.026 0.918 0.001 0.000 0.000 0.003 0.003 0.048 0.000
          4   0.013 0.105 0.629 0.022 0.008 0.002 0.036 0.039 0.144 0.003
          8   0.049 0.139 0.340 0.063 0.039 0.018 0.081 0.085 0.163 0.022
mean top-class probability over the transfer set: {1: 0.974, 2: 0.929, 4: 0.755, 8: 0.443}
```

At T = 1 the teacher is nearly certain, and the other nine numbers are too small to influence a loss. At T = 4 or 8 the ranking among the *wrong* classes is visible: that ranking is what the teacher knows beyond the label.

### Step 2: the loss, and KL versus cross-entropy

```python
torch.manual_seed(0)
z = torch.randn(6, 10, requires_grad=True)             # student logits
w = 3 * torch.randn(6, 10)                             # teacher logits
T = 3.0
g_kl, = torch.autograd.grad(kl_soft(z, w, T), z)
g_ce, = torch.autograd.grad(soft_cross_entropy(z, w, T), z)
H = -(soft_probs(w, T) * torch.log(soft_probs(w, T))).sum(-1).mean()
print("gradient of KL equals gradient of cross-entropy:", torch.allclose(g_kl, g_ce, atol=1e-7))
print(f"KL {kl_soft(z, w, T).item():.4f} + teacher entropy {H.item():.4f} = cross-entropy {soft_cross_entropy(z, w, T).item():.4f}")
print("matches the formula (q - p) / (T * batch):", torch.allclose(g_kl, (soft_probs(z, T) - soft_probs(w, T)).detach() / (T * 6), atol=1e-7))
print("equal logits give zero loss:", abs(kl_soft(w, w, T).item()) < 1e-6)
onehot = torch.eye(10)[torch.randint(0, 10, (6,))] * 40       # a "teacher" so confident it is one-hot at T = 1
print("one-hot teacher: soft CE", round(soft_cross_entropy(z, onehot, 1.0).item(), 4), " label CE", round(F.cross_entropy(z, onehot.argmax(1)).item(), 4))
```

Expected output:

```text
gradient of KL equals gradient of cross-entropy: True
KL 0.3646 + teacher entropy 1.9557 = cross-entropy 2.3203
matches the formula (q - p) / (T * batch): True
equal logits give zero loss: True
one-hot teacher: soft CE 2.1311  label CE 2.1311
```

### Step 3: why the T² factor

Take a fixed student z and teacher v with zero-mean logits, and measure the gradient of the soft term for increasing T. Without the factor the gradient dies like 1/T²; with it the gradient settles to a constant, equal to the logit-matching limit (z − v)/K.

```python
torch.manual_seed(1)
K = 10
z = torch.randn(1, K); z -= z.mean()
v = 2 * torch.randn(1, K); v -= v.mean()
limit = ((z - v) / K).norm().item()
print(f"logit-matching limit |z - v| / K = {limit:.4f}")
print("     T   |grad KL|   T² · |grad KL|")
for T in [1, 2, 4, 8, 16, 32]:
    zz = z.clone().requires_grad_(True)
    g, = torch.autograd.grad(kl_soft(zz, v, T), zz)
    print(f"{T:>6}   {g.norm().item():.6f}   {T * T * g.norm().item():.4f}")
```

Expected output:

```text
logit-matching limit |z - v| / K = 0.4242
     T   |grad KL|   T² · |grad KL|
     1   0.386814   0.3868
     2   0.101785   0.4071
     4   0.025978   0.4157
     8   0.006560   0.4198
    16   0.001648   0.4220
    32   0.000413   0.4231
```

The last column converges to the limit (it is below it for T = 1 because there the expansion is not valid). With the factor, you can change T without re-tuning the learning rate or α.

### Step 4: distil the classifier

The teacher labels a *transfer set* of 450 images. Three students (one hidden layer of 16 units) are trained from different starting points: on 100 true labels; on all 450 true labels; and on the teacher's soft outputs for the 450 images with **no true labels at all** (α = 1), at several temperatures. All are tested on 447 held-out images, three seeds.

```python
with torch.no_grad():
    tl = teacher(xs)

def student_run(kind, seed, T=1.0):
    st = make_mlp(64, (16,), 10, seed=seed)
    if kind == "hard100":
        fit_classifier(st, xs[:100], lambda lg, ix: F.cross_entropy(lg, ys[:100][ix]), epochs=150, seed=seed)
    elif kind == "hard450":
        fit_classifier(st, xs, lambda lg, ix: F.cross_entropy(lg, ys[ix]), epochs=60, seed=seed)
    else:
        fit_classifier(st, xs, lambda lg, ix: distillation_loss(lg, tl[ix], None, T), epochs=60, seed=seed)
    return accuracy(st, xte, yte)

print(f"teacher (900 labels, 2x128 units): test accuracy {accuracy(teacher, xte, yte):.3f}")
for name, kind, T in [("student, 100 true labels", "hard100", 1), ("student, 450 true labels", "hard450", 1),
                      ("distilled, T=1, no labels", "kd", 1), ("distilled, T=2, no labels", "kd", 2),
                      ("distilled, T=4, no labels", "kd", 4), ("distilled, T=8, no labels", "kd", 8)]:
    accs = [student_run(kind, s, T) for s in range(3)]
    print(f"{name:<28} test accuracy {np.mean(accs):.3f}   (seeds: {', '.join(f'{a:.3f}' for a in accs)})")
```

Expected output:

```text
teacher (900 labels, 2x128 units): test accuracy 0.966
student, 100 true labels     test accuracy 0.875   (seeds: 0.888, 0.868, 0.868)
student, 450 true labels     test accuracy 0.922   (seeds: 0.928, 0.919, 0.917)
distilled, T=1, no labels    test accuracy 0.921   (seeds: 0.931, 0.913, 0.919)
distilled, T=2, no labels    test accuracy 0.916   (seeds: 0.926, 0.908, 0.915)
distilled, T=4, no labels    test accuracy 0.909   (seeds: 0.904, 0.911, 0.913)
distilled, T=8, no labels    test accuracy 0.902   (seeds: 0.906, 0.906, 0.895)
```

The student trained only on the teacher's outputs matches the student trained on all 450 true labels and beats the one with 100 labels: the teacher stands in for the labeller on inputs that nobody labelled, which is the setting of Bucilă et al. Two things to read carefully. First, a higher temperature did not help here: T = 1 is as good as any, and T = 8 is worse. The benefit of a temperature depends on how peaked the teacher is and on how much the small probabilities add; this teacher's mean top probability at T = 1 is 0.97, and there is no rule that T = 4 is best. Treat T as a hyperparameter. Second, the differences between T = 1 and T = 2 are within the seed-to-seed spread; three seeds do not rank them.

### Step 5: sequence-level versus token-level, exactly

First the chain rule on a toy where everything can be enumerated: sequences of 2 tokens over a vocabulary of 3, with random teacher and student conditional distributions.

```python
torch.manual_seed(0)
V = 3
def random_lm():
    first = torch.softmax(torch.randn(V), 0)
    second = torch.softmax(torch.randn(V, V), 1)          # second[a] = distribution of token 2 after token 1 = a
    return first, second
pT_first, pT_second = random_lm()
pS_first, pS_second = random_lm()
pT_seq = pT_first[:, None] * pT_second                    # (V, V) joint distribution of sequences
pS_seq = pS_first[:, None] * pS_second
kl_seq = (pT_seq * (pT_seq.log() - pS_seq.log())).sum()
kl_first = (pT_first * (pT_first.log() - pS_first.log())).sum()
kl_second_given_first = (pT_second * (pT_second.log() - pS_second.log())).sum(1)       # one KL per prefix
chain = kl_first + (pT_first * kl_second_given_first).sum()                           # prefixes from the TEACHER
data_prefix = kl_first + kl_second_given_first.mean()                                 # prefixes uniform, as if from data
print(f"sequence KL {kl_seq.item():.5f}   chain rule with teacher prefixes {chain.item():.5f}")
print(f"same per-position KLs with data-like (uniform) prefixes: {data_prefix.item():.5f}  (a different number)")
```

Expected output:

```text
sequence KL 1.86248   chain rule with teacher prefixes 1.86248
same per-position KLs with data-like (uniform) prefixes: 1.89619  (a different number)
```

Now the language model. The corpus is the Shakespeare text of [12.1](../01-language-modeling/README.md), split into 90% training and 10% validation characters. The teacher is a neural character model with an 8-character context (99,470 parameters, trained on the training text). The student has the same input but is about 38 times smaller (2,590 parameters). We train five students:

1. **hard, real text**: ordinary cross-entropy on the training text;
2. **soft, real text** (token-level): KL to the teacher's next-character distribution, at every position of the training text;
3. **teacher samples, hard labels** (sequence-level): 300,000 characters generated by sampling from the teacher, used as training text;
4. **teacher samples, soft** (token-level distillation on the teacher's own prefixes);
5. **teacher greedy text, hard labels**: the teacher's arg-max continuations, the analogue of beam-search outputs.

Four numbers for each: the cross-entropy on real validation text, the KL(teacher‖student) on real validation contexts, the same KL on contexts drawn from fresh teacher samples (this is the sequence-level quantity of the chain rule), and how many leading characters agree between the student's and the teacher's *greedy* continuations of 40 characters (mean over 150 prompts).

```python
text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
data = np.array([chars.index(c) for c in text])
n_train = int(0.9 * len(data))
train, val = data[:n_train], data[n_train:]
C, VOC = 8, len(chars)
trx, try_ = context_matrix(train, C)
vx, vy = context_matrix(val, C)

big = CharLM(VOC, C, d_emb=24, hidden=384, seed=0)
train_char_student(big, trx, try_, None, steps=2000, seed=0)
p_val = student_probs(big, vx)
print(f"teacher: {sum(p.numel() for p in big.parameters()):,} parameters, validation cross-entropy {mean_nll(p_val, vy):.3f} nats, mean entropy {entropy(p_val):.3f}")

rng = np.random.default_rng(0)
starts = rng.integers(0, len(train) - C, 600)
prompts = np.stack([train[s:s + C] for s in starts])
def flatten(streams):
    pairs = [context_matrix(r, C) for r in streams]
    return np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])

sx, sy = flatten(generate_streams(big, prompts, 500, seed=1))                      # sampled teacher text
gx, gy = flatten(generate_streams(big, prompts, 500, greedy=True))                 # greedy teacher text
fresh_x, _ = flatten(generate_streams(big, np.stack([train[s:s + C] for s in rng.integers(0, len(train) - C, 100)]), 200, seed=99))
p_fresh = student_probs(big, fresh_x)
val_prompts = np.stack([val[s:s + C] for s in range(0, len(val) - C - 1, 150)][:150])

setups = [("hard, real text", trx, try_, None), ("soft, real text", trx, None, student_probs(big, trx)),
          ("teacher samples, hard", sx, sy, None), ("teacher samples, soft", sx, None, student_probs(big, sx)),
          ("teacher greedy text, hard", gx, gy, None)]
print(f"{'student (2,590 parameters)':<28}{'val CE':>8}{'KL real':>9}{'KL samples':>12}{'entropy':>9}{'greedy match':>14}")
for name, x, hard, soft in setups:
    st = CharLM(VOC, C, d_emb=4, hidden=24, seed=0)
    train_char_student(st, x, hard, soft, steps=1500, seed=0)
    ps = student_probs(st, vx)
    match = greedy_match(st, big, val_prompts, 40)[1]
    print(f"{name:<28}{mean_nll(ps, vy):>8.3f}{mean_kl(p_val, ps):>9.3f}{mean_kl(p_fresh, student_probs(st, fresh_x)):>12.3f}{entropy(ps):>9.2f}{match:>14.2f}")
```

Expected output:

```text
teacher: 99,470 parameters, validation cross-entropy 1.665 nats, mean entropy 1.378
student (2,590 parameters)    val CE  KL real  KL samples  entropy  greedy match
hard, real text                2.268    0.903       0.836     2.16          1.60
soft, real text                2.245    0.834       0.773     2.22          1.58
teacher samples, hard          2.387    0.983       0.803     2.26          1.31
teacher samples, soft          2.312    0.900       0.752     2.23          1.47
teacher greedy text, hard      5.069    3.661       3.643     1.47          3.55
```

Read it against the theory. The teacher has cross-entropy 1.67 on real text and every student is far above it: a student with 2,590 parameters cannot hold what a 99,470-parameter model does, which is the capacity limit. The **KL real** column shows that soft targets on real text give a closer match to the teacher than hard labels (the student receives the teacher's whole distribution at each position). The **KL samples** column is the sequence-level objective: the student trained on the teacher's own samples with soft token targets does best, better than the same samples with hard labels, which is the variance reduction described above. Training on greedy text is a different thing: it collapses the student toward the teacher's most likely continuations. Its entropy is far lower, its cross-entropy on real text is bad, and it is the only student that follows the teacher's greedy continuations for several characters (3.55 before the first difference, against 1.3 to 1.6 for the others), at the price of everything else. Kim and Rush wanted exactly that for a student decoded with beam search, where the mode is what is read out; for a model that must sample varied text it is the wrong target.

## Use it

PyTorch implements the KL term as `torch.nn.functional.kl_div`, which expects the student's *log*-probabilities and the teacher's probabilities. Check our loss against it:

```python
torch.manual_seed(3)
z, w = torch.randn(5, 10), torch.randn(5, 10)
T = 4.0
ours = kl_soft(z, w, T)
theirs = F.kl_div(F.log_softmax(z / T, dim=-1), F.softmax(w / T, dim=-1), reduction="batchmean")
print("kl_div(batchmean) equals our kl_soft:", torch.allclose(ours, theirs, atol=1e-6))
print("full Hinton loss with alpha=0.5, T=4:", round(distillation_loss(z, w, torch.randint(0, 10, (5,)), T=4.0, alpha=0.5).item(), 4))
```

Expected output:

```text
kl_div(batchmean) equals our kl_soft: True
full Hinton loss with alpha=0.5, T=4: 2.1237
```

Be careful with `reduction`: the default `"mean"` divides by the number of elements (batch times classes), which is not the KL divergence; `"batchmean"` divides by the batch size and is. With a Hugging Face model, distillation is a custom loss in the training loop. This is a sketch of the pattern, as of 2026; it downloads models and does not run here:

```python
# no-run
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

# The teacher must already be fine-tuned on this task; a fresh head would give random soft targets.
teacher = AutoModelForSequenceClassification.from_pretrained("path/to/bert-finetuned-on-your-task").eval()
student = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
T, alpha = 2.0, 0.5

def loss_fn(batch):
    with torch.no_grad():
        t_logits = teacher(**{k: v for k, v in batch.items() if k != "labels"}).logits
    out = student(**{k: v for k, v in batch.items() if k != "labels"})
    soft = F.kl_div(F.log_softmax(out.logits / T, -1), F.softmax(t_logits / T, -1), reduction="batchmean") * T * T
    hard = F.cross_entropy(out.logits, batch["labels"])
    return alpha * soft + (1 - alpha) * hard
```

For language models the same loss is applied per token over the vocabulary, summed over the response positions (masking the prompt). It needs the teacher's logits, so it only works when you run the teacher yourself; if you can only call the teacher through an API that returns text, the available method is sequence-level: collect its outputs and fine-tune the student on them ([12.12](../12-instruction-tuning/README.md)). Check the terms of use of the model provider before training on its outputs.

## Common mistakes

- **Forgetting the T².** Without it, raising T silently turns the distillation term off relative to the hard term (Step 3).
- **Running the student at temperature T at test time.** The temperature is only a training device; at inference the student's logits go through the ordinary softmax (T = 1).
- **Leaving the teacher in training mode.** Dropout makes the soft targets random and noisy; call `teacher.eval()` and compute them under `torch.no_grad()`.
- **Using `kl_div` with the arguments swapped or without log-probabilities.** `F.kl_div(input, target)` wants the student's log-probabilities as `input` and the teacher's probabilities as `target`, and computes KL(target ‖ input). Swapping gives the reverse KL, a different loss.
- **Comparing KL and cross-entropy values.** They differ by the teacher's entropy; compare like with like (Step 2).
- **Expecting distillation to beat the teacher or to fix capacity.** Our 2,590-parameter student stays far above its teacher's cross-entropy however it is trained (Step 5).
- **Distilling on greedy or beam outputs and then sampling from the student.** The student learned the teacher's mode, not its distribution: its samples will be repetitive and its likelihood on real text poor.
- **Assuming a higher temperature is better.** On the digits teacher, T = 1 matched or beat T = 8 (Step 4). Tune T on validation data.

## Summary

- Distillation trains a student on the teacher's output distribution; soft targets at temperature T expose how the teacher ranks the wrong classes.
- Loss: α·T²·KL(p_T ‖ q_T) + (1 − α)·CE(labels). KL and cross-entropy to the teacher have identical gradients. The gradient of the soft term is (q − p)/T, which at high T is the logit difference over K·T², and the T² factor restores its scale.
- A student can learn from teacher labels on unlabelled inputs and match a student trained on true labels (digits, Step 4); a higher T is not automatically better.
- Sequence-level distillation: the sequence KL equals the expected sum of per-position KLs over *teacher* prefixes (chain rule). Training on teacher samples approximates it; adding soft token targets lowers its variance; training on greedy or beam outputs targets the mode, trading diversity for matching the decoding result.
- A small student stays limited by its capacity, however good the teacher.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Bucilă, C., Caruana, R., Niculescu-Mizil, A. (2006). Model compression. *KDD 2006*, 535-541. https://doi.org/10.1145/1150402.1150464
- Ba, J., Caruana, R. (2014). Do deep nets really need to be deep? *NeurIPS 2014*. https://arxiv.org/abs/1312.6184
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the knowledge in a neural network. https://arxiv.org/abs/1503.02531
- Kim, Y., Rush, A. M. (2016). Sequence-level knowledge distillation. *EMNLP 2016*. https://arxiv.org/abs/1606.07947
- Sanh, V., Debut, L., Chaumond, J., Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. https://arxiv.org/abs/1910.01108
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly.
- Huyen, C. (2025). *AI Engineering*. O'Reilly.
