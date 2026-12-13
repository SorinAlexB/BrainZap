# 9.6 Embeddings and representation learning

> Track: **Core** · Time: ~75 min · Prerequisites: [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [6.15 Principal component analysis](../../06-classical-ml/15-pca/README.md), [9.5 The Transformer from scratch](../05-transformer-from-scratch/README.md)
>
> You will be able to: explain an embedding layer as a one-hot matrix product and compute its sparse gradient, learn entity embeddings and check them against the SVD optimum, measure a representation with a linear probe, and train a small contrastive encoder whose features survive a shift that breaks raw pixels.

**Origin.** [Hinton (1986)](#references) trained a network to learn a vector per person in a family tree and found that the vectors encoded nationality and generation without being told to: a **distributed representation**. [Bengio et al. (2003)](#references) learned word vectors jointly with a neural language model, the direct ancestor of the token embeddings in every LLM. [Bengio, Courville and Vincent (2013)](#references) framed **representation learning** as a field: learning the features themselves rather than engineering them.

## Why this matters

Models cannot multiply words, user ids or product codes; they need numbers. Every Transformer starts with an embedding table ([9.5](../05-transformer-from-scratch/README.md)), every recommender stores one vector per user and item, and every retrieval system ([Part 13](../../13-llm-and-agent-engineering/05-advanced-rag/README.md)) ranks documents by the cosine between vectors. You need to know what these vectors are, why only a few rows of a 50,000-row table get a gradient each step, why similarity in an embedding space means only what the training objective made it mean, and how to tell whether a representation is any good before building on it. The last point is where real projects fail: features that are excellent for the task they were trained on can be worse than random ones for the next task.

## Intuition

**One-hot versus dense.** Give each of the 7 days of the week its own column: Monday = (1, 0, 0, 0, 0, 0, 0). This **one-hot** code says only "which one"; every pair of days is equally different. Now give each day 2 learned numbers instead. If the model predicts shop traffic from the day, it pays to place the five weekdays near each other and Saturday near Sunday, because similar inputs then produce similar outputs with fewer parameters. The 2 numbers per day are an **embedding**: a short, dense vector learned so that geometry (distance, angle) reflects whatever the training task cares about.

**A representation is the vector a network computes on the way to its answer.** A digit classifier turns 64 pixels into, say, 32 hidden numbers and then into 10 class scores. Those 32 numbers are a learned representation of the image. If they are good, a very simple model on top (a linear classifier, a nearest-neighbour lookup) can solve new tasks with few labels.

**Two ways to get one.** Train a network on a labelled task and keep its hidden layer (supervised representation learning), or invent a task whose labels come free from the data itself (self-supervised). The second is how word2vec ([10.5](../../10-applied-domains/05-word-embeddings/README.md)), BERT ([12.3](../../12-llms/03-encoder-models-bert/README.md)) and GPT ([12.7](../../12-llms/07-gpt-from-scratch/README.md)) learn: predict a hidden word, or the next one. For images, a common free task is: two randomly altered copies of the same picture should map to nearby vectors, and copies of different pictures to distant ones. That is **contrastive learning**, built below.

```mermaid
flowchart LR
    I["image x"] --> A1["random view 1"]
    I --> A2["random view 2"]
    A1 --> F1["encoder f"]
    A2 --> F2["encoder f (same weights)"]
    F1 --> G1["projection head g"]
    F2 --> G2["projection head g"]
    G1 --> L["NT-Xent: pull the pair together, push other images away"]
    G2 --> L
    F1 -. "kept after training" .-> R["representation f(x)"]
```

## The idea, precisely

**Embedding layer.** For n items and dimension d, an embedding is a learned table W ∈ R^(n×d). Item i is mapped to row i:

```text
embed(i) = W[i] = e_iᵀ W        e_i = one-hot vector of item i (length n)
```

So an embedding layer is a linear layer applied to a one-hot input, computed as a row lookup instead of a matrix product. The gradient follows from the product form. For a batch of ids i_1, …, i_m with output rows o_t = W[i_t] and upstream gradients g_t = ∂L/∂o_t,

```text
∂L/∂W = Σ_t e_{i_t} g_tᵀ        row j of ∂L/∂W = Σ_{t : i_t = j} g_t
```

Rows that were not looked up get exactly zero gradient; a row used twice gets the sum of both gradients. With a 50,000-token vocabulary and a batch that uses 2,000 distinct tokens, 96% of the table's gradient is zero, which is why PyTorch offers sparse gradients for embeddings.

**Embedding followed by a linear layer is a low-rank factorization.** If day i is predicted by `y_hat = V W[i] + b` with V ∈ R^(24×d), then the 7 × 24 matrix of predictions is 1 bᵀ + W Vᵀ: a matrix of rank at most d around a mean row. With equally many samples per day, the best such model (in squared error) is known in closed form: b = the mean of the per-day mean rows and W Vᵀ = the best rank-d approximation of the centred per-day means, given by the truncated SVD (the Eckart-Young theorem behind PCA, [6.15](../../06-classical-ml/15-pca/README.md)). Gradient descent should find the same loss. It does not find the same W: for any invertible d × d matrix A, the pair (W A, V A⁻ᵀ) makes identical predictions. **The coordinates of an embedding mean nothing on their own**; only relations that every equivalent solution shares are meaningful. In practice, which items cluster together is fairly stable, but exact cosine values are not.

**Cosine similarity** between vectors u and v is

```text
cos(u, v) = u · v / (|u| |v|)       in [−1, 1]
```

It ignores length. The plain dot product u · v = |u| |v| cos(u, v) rewards long vectors, so a single long vector can be the top match for every query (exercise 2).

**Linear probe.** To measure a frozen representation f, train a linear classifier (here logistic regression) on f(x) for a few labelled examples and report its test accuracy. A high score means the information is there and **linearly readable**. A k-nearest-neighbour probe (exercise 4) asks instead whether similar inputs land near each other. Both say how useful f is for one task; neither measures "quality" in general.

**Contrastive learning (SimCLR, [Chen et al. 2020](#references)).** Take a batch of B images and make two random views of each with an augmentation t (here: shift by up to a pixel, rescale the ink, add noise). Pass all 2B views through the encoder f and a small projection head g, and L2-normalize: z_k = g(f(view_k)) / |g(f(view_k))|. For each view k let p(k) be the other view of the same image. The NT-Xent loss ("normalized temperature-scaled cross-entropy") is

```text
ℓ_k = − log  exp(z_k · z_p(k) / τ)  /  Σ_{j ≠ k} exp(z_k · z_j / τ)
L   = (1 / 2B) Σ_k ℓ_k
```

Each view must pick out its partner among the 2B − 1 other views: a (2B − 1)-way classification whose label comes free. With random features every candidate is about equally likely, so an untrained model scores about ln(2B − 1); for B = 128 that is ln 255 ≈ 5.54. The loss is NT-Xent, SimCLR's variant of the InfoNCE loss ([van den Oord, Li and Vinyals 2018](#references)). The temperature τ (0.2 here) sharpens the softmax. After training, g is discarded and f(x) is the representation; Chen et al. found the layer before the head transfers better than the head's output. What the encoder learns to ignore is decided by the augmentations: if every pair differs by a shift, it learns to be insensitive to shifts. Chapter [12.5](../../12-llms/05-training-embedding-models/README.md) uses the same loss, under the name InfoNCE, to train text embeddings for retrieval.

**Self-distillation without negatives (DINO, [Caron et al. 2021](#references)).** SimCLR needs many negatives. DINO needs none: a **student** network is trained to match the output of a **teacher** network that has the same architecture and whose weights are an exponential moving average (EMA) of the student's, θ_t ← m θ_t + (1 − m) θ_s with m close to 1. Both map an image to a softmax distribution over K "prototypes". The student sees many augmented views of an image, two large **global** crops and several small **local** crops; the teacher sees only the global ones. The loss is the cross-entropy between the teacher's distribution for a global view and the student's for every *other* view, so a local crop must predict what the whole-image view says:

```text
L = mean over (i, j ≠ i) of  −Σ_k p_t^(i)[k] log p_s^(j)[k],     p_t = softmax((t − c) / τ_t),  p_s = softmax(s / τ_s)
```

Nothing in this loss prevents the trivial solution in which every image gets the same output. Two cheap devices prevent the two kinds of collapse. **Centering** subtracts a running mean c of the teacher's logits (c ← μ c + (1 − μ) mean(t)), which stops any one prototype from dominating for all images but pushes towards the *uniform* distribution. **Sharpening**, a low teacher temperature τ_t (0.04 here against the student's 0.1), pushes the other way, towards one-hot outputs. Each one alone collapses; together they balance. A good diagnostic is the entropy of the batch-averaged teacher distribution: near ln K when many prototypes are used, near 0 when one dominates; compare it with the mean per-image entropy: a healthy model has a sharp output per image (low) and a spread-out average (high).

**Masked autoencoders (MAE, [He et al. 2022](#references)).** Split an image into patches, hide most of them (75%), encode only the *visible* patches, and train a light decoder to reconstruct the pixels of the hidden ones from the encoded visible tokens plus a learned *mask token* at each hidden position. The loss is the mean squared error on the **masked patches only**: the visible ones are given. Because the encoder sees only a quarter of the patches, pretraining is cheap, and because most of the image is missing the task cannot be solved by copying neighbours: the model has to learn what objects look like.

## Build it

The code is in [`src/embeddings_repr.py`](src/embeddings_repr.py).

### Step 1: an embedding is a lookup, and its gradient is sparse

```python
import numpy as np
import torch
torch.set_num_threads(1)   # one thread keeps the trained numbers identical across machines
from torch import nn
from embeddings_repr import one_hot, embed_lookup, embed_lookup_grad

rng = np.random.default_rng(0)
table = rng.normal(size=(5, 3))            # 5 items, 3 numbers each
ids = np.array([3, 0, 3])                  # a sequence that uses item 3 twice
print("lookup equals one-hot @ table:", np.allclose(embed_lookup(ids, table), one_hot(ids, 5) @ table))

grad_out = np.ones((3, 3))                 # pretend dL/d(output) is all ones
emb = nn.Embedding(5, 3)
with torch.no_grad():
    emb.weight.copy_(torch.tensor(table))
emb(torch.tensor(ids)).backward(torch.tensor(grad_out, dtype=torch.float32))
print("our gradient:\n", embed_lookup_grad(ids, grad_out, 5))
print("matches nn.Embedding:", np.allclose(embed_lookup_grad(ids, grad_out, 5), emb.weight.grad.numpy()))
```

```text
lookup equals one-hot @ table: True
our gradient:
 [[1. 1. 1.]
 [0. 0. 0.]
 [0. 0. 0.]
 [2. 2. 2.]
 [0. 0. 0.]]
matches nn.Embedding: True
```

Row 3 was used twice and collects 2; rows 1, 2 and 4 were not used and get nothing.

### Step 2: learn entity embeddings, and compare with the best possible

`day_dataset` simulates a year of hourly shop traffic: each sample is a day id and that day's 24 hourly counts plus noise. Weekdays have morning and evening peaks with small differences from day to day; Saturday and Sunday have one broad midday peak, Sunday a bit quieter. `DayModel` is `nn.Embedding(7, d)` followed by `nn.Linear(d, 24)`, trained by full-batch Adam on squared error.

```python
from embeddings_repr import DAYS, day_dataset, train_day_model, rank_r_mse, cosine_matrix, nearest

ids, Y = day_dataset()
print("samples:", Y.shape)
for dim in (1, 2, 3):
    model, mse = train_day_model(dim)
    print(f"dim {dim}: trained MSE {mse:.4f}, best possible (SVD) {rank_r_mse(Y, ids, dim):.4f}")
```

```text
samples: (364, 24)
dim 1: trained MSE 0.1081, best possible (SVD) 0.1081
dim 2: trained MSE 0.0927, best possible (SVD) 0.0927
dim 3: trained MSE 0.0894, best possible (SVD) 0.0894
```

Training reaches the SVD optimum for every dimension. The noise alone has variance 0.3² = 0.09, so dimension 3 is already at the noise floor; extra dimensions would only fit noise. Dimension 1 can scale one shared hourly profile per day, so Saturday and Sunday can differ in level but not in shape.

### Step 3: look at the learned vectors

```python
model, _ = train_day_model(2)
E = model.emb.weight.detach().numpy()
for d, row in zip(DAYS, E):
    print(d, row.round(2), "nearest:", DAYS[nearest(E, DAYS.index(d))[0]])
print(f"cosine(Mon, Fri) = {cosine_matrix(E)[0, 4]:.3f}, cosine(Mon, Sat) = {cosine_matrix(E)[0, 5]:.3f}")
```

```text
Mon [-1.35  0.53] nearest: Fri
Tue [-1.38  0.56] nearest: Thu
Wed [-1.38  0.6 ] nearest: Thu
Thu [-1.43  0.59] nearest: Tue
Fri [-1.46  0.58] nearest: Mon
Sat [0.64 2.43] nearest: Sun
Sun [0.6  1.62] nearest: Sat
cosine(Mon, Fri) = 1.000, cosine(Mon, Sat) = 0.118
```

Nobody told the model which days are weekends; the structure came from the targets. The five weekdays sit almost on one point, so which weekday is "nearest" to another is decided by tiny differences and by noise; only the two clusters are a stable fact. The exact numbers depend on the random initialization (the A-matrix freedom above).

### Step 4: probe representations of digits, and a transfer surprise

`digits_split` loads scikit-learn's 8 × 8 digits (1,797 images), scales pixels to [0, 1] and holds out a stratified 30% test set. A representation is judged by a linear probe that sees only 10 labelled examples per class. We compare raw pixels, an untrained random encoder (64 → 128 ReLU → 32) and the same encoder trained with labels on digits 0-4 only, then probed on the new digits 5-9.

```python
from embeddings_repr import digits_split, make_encoder, encode, few_labels, linear_probe, train_supervised

X_pool, y_pool, X_test, y_test = digits_split()
print("pool:", X_pool.shape, " test:", X_test.shape)
old, new = y_pool < 5, y_pool >= 5
encoder_04 = train_supervised(X_pool[old], y_pool[old], n_classes=5)
random_encoder = make_encoder(seed=0)
reps = {"raw pixels": lambda A: A,
        "random encoder": lambda A: encode(random_encoder, A),
        "trained on 0-4": lambda A: encode(encoder_04, A)}

tr = np.flatnonzero(new)[few_labels(y_pool[new], 10)]       # 10 labelled examples of each of 5..9
te = y_test >= 5
for name, f in reps.items():
    acc_new = linear_probe(f(X_pool[tr]), y_pool[tr], f(X_test[te]), y_test[te])
    print(f"{name:15s} probe on digits 5-9 with 10 labels each: {acc_new:.3f}")
tr_old = np.flatnonzero(old)[few_labels(y_pool[old], 10)]
acc_old = linear_probe(encode(encoder_04, X_pool[tr_old]), y_pool[tr_old],
                       encode(encoder_04, X_test[~te]), y_test[~te])
print(f"trained on 0-4   probe on digits 0-4 with 10 labels each: {acc_old:.3f}")
```

```text
pool: (1257, 64)  test: (540, 64)
raw pixels      probe on digits 5-9 with 10 labels each: 0.937
random encoder  probe on digits 5-9 with 10 labels each: 0.747
trained on 0-4  probe on digits 5-9 with 10 labels each: 0.710
trained on 0-4   probe on digits 0-4 with 10 labels each: 0.989
```

The supervised encoder is excellent for the classes it was trained on (98.9%) and worse than a random network on new ones. Cross-entropy on 5 classes rewards keeping exactly the information that separates 0-4 and discarding the rest, and what separates a 7 from a 9 was part of "the rest". This is the core lesson of representation learning: **a representation keeps what its objective needed**. Large supervised models transfer well because their training task (for example 1,000 ImageNet classes) needs nearly everything about an image; a 5-class task does not.

### Step 5: self-supervised contrastive learning

`train_contrastive` trains a fresh encoder of the same shape on the pool images without labels, with a ReLU-plus-linear projection head and NT-Xent at τ = 0.2, batch 128, for 100 epochs (a few seconds). We then probe all ten classes with k labels per class, on the test set and on the same test digits moved one pixel to the right.

```python
from embeddings_repr import augment, nt_xent, train_contrastive, shift_images

encoder_ssl, history = train_contrastive(X_pool)          # labels are never used
print("NT-Xent loss by epoch:", [round(history[i], 2) for i in (0, 9, 49, 99)],
      " (ln 255 =", round(np.log(255), 2), ")")
reps["contrastive"] = lambda A: encode(encoder_ssl, A)
X_shift = shift_images(X_test, dx=1)                      # the same test digits, one pixel to the right
print("labels/class  representation   test   test shifted")
for k in (1, 10, 100):
    tr = few_labels(y_pool, k)
    for name in ("raw pixels", "random encoder", "contrastive"):
        f = reps[name]
        clean = linear_probe(f(X_pool[tr]), y_pool[tr], f(X_test), y_test)
        moved = linear_probe(f(X_pool[tr]), y_pool[tr], f(X_shift), y_test)
        print(f"{k:12d}  {name:15s}  {clean:.3f}  {moved:.3f}")
```

```text
NT-Xent loss by epoch: [5.45, 3.76, 2.95, 2.69]  (ln 255 = 5.54 )
labels/class  representation   test   test shifted
           1  raw pixels       0.567  0.248
           1  random encoder   0.463  0.119
           1  contrastive      0.557  0.500
          10  raw pixels       0.906  0.287
          10  random encoder   0.720  0.220
          10  contrastive      0.852  0.670
         100  raw pixels       0.963  0.387
         100  random encoder   0.843  0.235
         100  contrastive      0.911  0.770
```

The first epoch's loss, 5.45, is close to the ln 255 of a model that cannot tell views apart. Read the table honestly:

- On clean test digits, raw pixels win once there are 10 or more labels per class. Centred, size-normalized 8 × 8 digits are an unusually easy case where the input already is a good representation, and our encoder is small and trained briefly.
- Moved by a single pixel, raw pixels collapse to 25-39%, because pixel 20 now holds what pixel 19 held. The contrastive encoder keeps 50-77%: it was trained to give the same vector to shifted copies, so shift-insensitivity is built into its features.
- The random encoder is the control: the gain is from training, not from the architecture.

At scale the same recipe is competitive with supervised training: [Chen et al. (2020)](#references) report a linear probe on SimCLR features of a wide ResNet-50 matching a supervised ResNet-50 on ImageNet (76.5% top-1). The lesson from the table carries over: **the augmentations define what the representation ignores**, so choose them to match the changes your task must be robust to.

### Step 6: DINO, and why it needs centering

`train_dino` trains a student and an EMA teacher (m = 0.996) with the same architecture: the Step 5 encoder plus a small head whose output is the cosine similarity to 64 learned prototypes. Per batch the student sees 2 global views (the Step 5 augmentation) and 4 local views (a random 5×5 window of an augmented image, resized back to 8×8); the teacher sees the two global views. 30 epochs, no labels. We run it with centering and without it, tracking the two entropies of the teacher's output distribution (ln 64 = 4.16 is the maximum):

```python
from dino_mae import train_dino, local_crop, ema_update, dino_loss

print(f"{'':>13} {'epoch':>5} {'mean per-image entropy':>23} {'entropy of the average':>23}")
dino = {}
for centering in (True, False):
    student, teacher, hist = train_dino(X_pool, epochs=30, use_centering=centering)
    dino[centering] = student.eval()
    for e in (0, 9, 29):
        print(f"{'centering' if centering else 'no centering':>13} {e + 1:>5} {hist[e]['per_image_entropy']:>23.2f} {hist[e]['mean_entropy']:>23.2f}")
```

Expected output:

```text
              epoch  mean per-image entropy  entropy of the average
    centering     1                    1.32                    3.73
    centering    10                    1.76                    3.94
    centering    30                    2.94                    4.06
 no centering     1                    1.21                    3.48
 no centering    10                    1.38                    3.06
 no centering    30                    1.09                    1.55
```

Without centering the entropy of the average distribution falls (3.5 to 1.5): a few prototypes take over and every image is assigned to one of them; trained longer it reaches 0 (every image gets the same one-hot output). With centering the average stays high (3.7 to 4.1) and the per-image entropy is lower than it, which is the healthy pattern: each image is peaked, the dataset is spread over many prototypes. Even so, the per-image entropy drifts upward over training, a hint that on a dataset this small the balance is delicate. Now the linear probes of Step 5 on the DINO encoders, with SimCLR from Step 5 beside them:

```python
reps["DINO (centering)"] = lambda A: encode(dino[True].encoder, A)
reps["DINO (no centering)"] = lambda A: encode(dino[False].encoder, A)
print("labels/class  representation        test   test shifted")
for k in (1, 10, 100):
    tr = few_labels(y_pool, k)
    for name in ("contrastive", "DINO (centering)", "DINO (no centering)"):
        f = reps[name]
        clean = linear_probe(f(X_pool[tr]), y_pool[tr], f(X_test), y_test)
        moved = linear_probe(f(X_pool[tr]), y_pool[tr], f(X_shift), y_test)
        print(f"{k:12d}  {name:19s}  {clean:.3f}  {moved:.3f}")
```

Expected output:

```text
labels/class  representation        test   test shifted
           1  contrastive          0.557  0.500
           1  DINO (centering)     0.417  0.169
           1  DINO (no centering)  0.381  0.113
          10  contrastive          0.852  0.670
          10  DINO (centering)     0.681  0.293
          10  DINO (no centering)  0.728  0.220
         100  contrastive          0.911  0.770
         100  DINO (centering)     0.854  0.311
         100  DINO (no centering)  0.870  0.280
```

On this problem DINO is behind SimCLR on both columns, and the no-centering encoder, despite its collapsing teacher, probes about as well as the centered one: the encoder only has to keep images apart for the probe to work, and the collapse here is partial. We should not oversell DINO from this table: it was designed for large Vision Transformers and millions of images, where its features also carry object segmentation. What the experiment shows well is the mechanism: a loss with no negatives needs centering to keep the prototypes in use.

### Step 7: a masked autoencoder

`random_patch_mask(n, ratio, gen, batch)` hides exactly round(ratio · n) patches per image, chosen uniformly (the ranks of random noise). The 8×8 digits are cut into sixteen 2×2 patches, so 75% masking hides 12 and shows 4:

```python
from dino_mae import random_patch_mask, patchify, train_mae, mae_features, TinyMAE

gen = torch.Generator().manual_seed(0)
mask = random_patch_mask(16, 0.75, gen, batch=1)[0]
print("hidden patches:", int(mask.sum()), "of 16 | visible fraction:", float((~mask).float().mean()))
grid = np.where(mask.view(4, 4).numpy(), ".", "#")
print("\n".join(" ".join(r) for r in grid), "   (# visible, . hidden)")
```

Expected output:

```text
hidden patches: 12 of 16 | visible fraction: 0.25
. # . .
. # . #
. # . .
. . . .    (# visible, . hidden)
```

`TinyMAE` embeds each visible patch, adds a position embedding and runs a two-layer Transformer encoder over the **four visible tokens only**; the decoder gets those encodings, a learned mask token at the twelve hidden positions, and one more Transformer layer, and predicts all 64 pixels. Train for 40 epochs on the unlabeled pool (a few seconds) and compare the loss on masked patches of the test images with the trivial predictor "every hidden pixel equals the mean pixel":

```python
mae, history = train_mae(X_pool, epochs=40)
xt = torch.tensor(X_test)
test_mask = random_patch_mask(16, 0.75, torch.Generator().manual_seed(1), len(xt))
_, _, loss = mae.eval()(xt, test_mask)
baseline = ((patchify(xt) - patchify(torch.tensor(X_pool)).mean()) ** 2)[test_mask].mean().item()
print(f"masked-patch MSE: epoch 1 {history[0]:.4f}, epoch 40 {history[-1]:.4f} | test {loss.item():.4f} | mean-pixel predictor {baseline:.4f}")
reps["MAE encoder"] = lambda A: mae_features(mae, A)
tr = few_labels(y_pool, 10)
f = reps["MAE encoder"]
print(f"linear probe, 10 labels per class: MAE {linear_probe(f(X_pool[tr]), y_pool[tr], f(X_test), y_test):.3f} "
      f"(SimCLR {linear_probe(reps['contrastive'](X_pool[tr]), y_pool[tr], reps['contrastive'](X_test), y_test):.3f}, raw pixels {linear_probe(X_pool[tr], y_pool[tr], X_test, y_test):.3f})")
```

Expected output:

```text
masked-patch MSE: epoch 1 0.1764, epoch 40 0.0725 | test 0.0734 | mean-pixel predictor 0.1414
linear probe, 10 labels per class: MAE 0.369 (SimCLR 0.852, raw pixels 0.906)
```

The masked MSE falls to half the mean-pixel baseline, so the model has learned something about what digits look like. The mean of the encoder's tokens is a weak feature for a *linear* probe (0.37 with 10 labels against 0.85 for SimCLR): MAE features are known to need fine-tuning, or a non-linear probe, to show their quality, and a pooled mean of four-token encodings on 8×8 images is a poor test. The point of the MAE here is the data-efficient pretext task: because the encoder only processes 25% of the patches, its cost is a fraction of a full encoder's.

## Use it

PyTorch's `nn.Embedding` is the table of Step 1. Three options matter in practice:

```python
pretrained = torch.tensor(E)                                   # e.g. the day vectors from Step 3
frozen = nn.Embedding.from_pretrained(pretrained, freeze=True)  # reuse vectors, do not train them
print("frozen lookup Sat:", frozen(torch.tensor([5])).numpy().round(2), " trainable:", frozen.weight.requires_grad)

pad = nn.Embedding(10, 4, padding_idx=0)                       # id 0 = padding: zero vector, never updated
pad(torch.tensor([0, 3, 0])).sum().backward()
print("padding row:", pad.weight[0].tolist(), " its gradient:", pad.weight.grad[0].tolist())

sparse = nn.Embedding(50_000, 64, sparse=True)                 # gradient stored as a sparse tensor
sparse(torch.tensor([7, 7, 42])).sum().backward()
print("sparse gradient: layout", sparse.weight.grad.layout, ", rows with entries",
      sorted(set(sparse.weight.grad.coalesce().indices()[0].tolist())))

import torch.nn.functional as F
a, b = torch.tensor(E[:1]), torch.tensor(E[5:6])
print("F.cosine_similarity(Mon, Sat):", round(F.cosine_similarity(a, b).item(), 3),
      " ours:", round(cosine_matrix(E)[0, 5], 3))
```

```text
frozen lookup Sat: [[0.64 2.43]]  trainable: False
padding row: [0.0, 0.0, 0.0, 0.0]  its gradient: [0.0, 0.0, 0.0, 0.0]
sparse gradient: layout torch.sparse_coo , rows with entries [7, 42]
F.cosine_similarity(Mon, Sat): 0.118  ours: 0.118
```

Sparse gradients need an optimizer that accepts them (`torch.optim.SGD`, `torch.optim.SparseAdam`); `torch.optim.Adam` raises an error. `nn.EmbeddingBag` looks up and averages (or sums) a bag of ids in one call, the usual first layer of a bag-of-words model (exercise 3).

For probing, scikit-learn's `LogisticRegression` (used above) and `KNeighborsClassifier(metric="cosine")` are the standard tools. Pretrained embedding models (sentence encoders, CLIP's image and text towers in [10.3](../../10-applied-domains/03-vision-transformers-and-clip/README.md)) are used the same way: freeze, encode, then fit a small model or search by cosine.

## Common mistakes

- **Trusting raw coordinates.** Embedding dimensions have no fixed meaning: any invertible linear map of the table, absorbed by the next layer, gives the same model. Compare clusters and neighbour sets, not "dimension 3 means size".
- **Using dot product when you mean similarity.** Unnormalized dot products favour long vectors; frequent items often have them. Normalize, or know why you did not.
- **Judging a representation only on the task it was trained for.** Step 4's encoder scored 98.9% on its own classes and below a random network on new ones. Probe on the task you care about, with the number of labels you will really have.
- **Leaking labels into a "self-supervised" evaluation.** Pretraining on the test images, or tuning augmentations on test accuracy, inflates probe scores. Keep the test set out of every stage, as `digits_split` does.
- **Augmentations that destroy the label.** Contrastive learning makes the encoder ignore whatever the augmentations change. Rotating digits by 180° would teach it that 6 and 9 are the same.

## Summary

- An embedding layer is a learned table W; looking up row i equals e_iᵀ W, and its gradient is nonzero only on rows that were used (summed over repeats).
- Embedding + linear layer is a rank-d factorization; with balanced data its optimum is the truncated SVD, and the embedding is defined only up to an invertible linear map.
- A representation is judged by what a simple model can do with it on a target task: linear probe, k-NN, few labels.
- Supervised features keep what their objective needed; they can transfer worse than random features to new classes.
- Contrastive learning (NT-Xent/InfoNCE) needs no labels: views of one input attract, other inputs repel; the augmentations decide which changes the representation ignores.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hinton, G. E. (1986). Learning distributed representations of concepts. *Proceedings of the Eighth Annual Conference of the Cognitive Science Society*, 1-12.
- Bengio, Y., Ducharme, R., Vincent, P., Jauvin, C. (2003). A neural probabilistic language model. *Journal of Machine Learning Research*, 3, 1137-1155. https://www.jmlr.org/papers/v3/bengio03a.html
- Bengio, Y., Courville, A., Vincent, P. (2013). Representation learning: a review and new perspectives. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 35(8), 1798-1828. https://arxiv.org/abs/1206.5538
- Guo, C., Berkhahn, F. (2016). Entity embeddings of categorical variables. arXiv:1604.06737. https://arxiv.org/abs/1604.06737
- Chen, T., Kornblith, S., Norouzi, M., Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML 2020*. https://arxiv.org/abs/2002.05709
- van den Oord, A., Li, Y., Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748. https://arxiv.org/abs/1807.03748
- Wang, T., Isola, P. (2020). Understanding contrastive representation learning through alignment and uniformity on the hypersphere. *ICML 2020*. https://arxiv.org/abs/2005.10242
- Eckart, C., Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3), 211-218. https://doi.org/10.1007/BF02288367
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*, O'Reilly. Chapter 2, "Tokens and Embeddings".
- PyTorch documentation: `torch.nn.Embedding`, `torch.nn.EmbeddingBag`. https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
- Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., Joulin, A. (2021). Emerging properties in self-supervised vision transformers. *ICCV 2021*, 9650–9660. https://arxiv.org/abs/2104.14294
- He, K., Chen, X., Xie, S., Li, Y., Dollár, P., Girshick, R. (2022). Masked autoencoders are scalable vision learners. *CVPR 2022*, 16000–16009. https://arxiv.org/abs/2111.06377
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 18, "Autoencoders, GANs, and Diffusion Models" (self-supervised learning).
