# 12.8 Pretraining and scaling laws

> Track: **Core** · Time: ~75 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md), [8.10 Regularization for deep nets](../../08-deep-learning-core/10-regularization-for-deep-nets/README.md)
>
> You will be able to: derive and measure the rule C ≈ 6ND for training compute, set up the standard pretraining recipe (data pipeline, AdamW with warmup and cosine decay, clipping), fit and extrapolate a power law to a sweep of small training runs while knowing how far to trust it, and compute the compute-optimal model size and token count from the Chinchilla loss formula.

**Origin.** Kaplan et al. ([2020](#references)) trained many Transformer language models of different sizes and found that test loss falls as a smooth power law in model size, data and compute. Hoffmann et al. ([2022](#references)) redid the study with a learning-rate schedule matched to each run's length, concluded that model size and training tokens should grow in equal proportion, and trained Chinchilla (70 billion parameters, 1.4 trillion tokens) to show it. The "6ND" compute estimate is the one Kaplan et al. use.

## Why this matters

Pretraining is where almost all of an LLM's compute goes, and the decisions are made before training starts: how many parameters, how many tokens, which learning rate, which data. A mistake costs weeks of cluster time. Scaling laws are the tool that lets a team run a few cheap experiments and decide how to spend an expensive run. They also explain why the field went from "bigger models" (2020) to "more tokens per parameter" (2022 and after), and they give you the vocabulary to read any model card: parameters, tokens, FLOPs, tokens per parameter.

## Intuition

Pretraining is next-token prediction ([12.1](../01-language-modeling/README.md)) run for a long time on a lot of text, with a recipe that keeps it stable. Three ideas matter.

1. **Compute is a product.** Every token that passes through the model costs a fixed number of operations per parameter, so the cost of a run is (parameters) × (tokens) × (a constant). You can buy a given compute budget with a big model on few tokens or a small model on many tokens.
2. **Loss is predictable.** Over a wide range, the loss falls as a straight line on log-log axes when you grow one ingredient and give the others room. Straight lines can be extrapolated, so small runs forecast big ones.
3. **There is an optimum.** For a fixed budget, a model that is too big sees too few tokens and one that is too small has run out of capacity. The best split follows from the shape of the loss surface.

```mermaid
flowchart LR
    A[raw text] --> B[dedupe + filter]
    B --> C[tokenize, add end-of-text]
    C --> D[pack into fixed blocks]
    D --> E[random batches]
    E --> F[forward, loss, backward]
    F --> G[clip gradient norm]
    G --> H[AdamW step, scheduled learning rate]
    H --> E
```

## The idea, precisely

Notation follows [12.7](../07-gpt-from-scratch/README.md): d is the model width, n_layers the number of blocks, V the vocabulary size, T the context length. N is the number of parameters and D the number of training tokens.

### Why C ≈ 6ND

A linear layer with a weight matrix of w entries applied to one token's vector does w multiplications and about w additions: 2w FLOPs (floating-point operations; one multiply-add counts as two). A forward pass through all the weight matrices of a Transformer therefore costs about 2N FLOPs per token, where N counts the weights that sit in matrix multiplies.

The backward pass needs two matrix products per layer: the gradient with respect to the layer's input (to continue backward) and the gradient with respect to its weights (to update them). Each costs as much as the forward product, so backward is about 4N per token. Total per token: 2N + 4N = 6N, and for D tokens

```text
C ≈ 6 N D
```

What it leaves out: the attention score computation (QKᵀ and the weighted sum of values), whose cost per token grows like n_layers · T · d and is not a function of N; element-wise operations; and the embedding lookup (a table read, no multiplication). Kaplan et al. count N *without* the embedding matrices for this reason. When d is large relative to T the neglected terms are small. We measure how small in Step 1.

### Power laws

A power law L(x) = a · x^(−α) becomes a straight line on log-log axes, log L = log a − α log x, so α is the negative slope. Kaplan et al. fitted L(N) ∝ N^(−0.076) in non-embedding parameters when data is not limiting, L(D) ∝ D^(−0.095) in tokens when model size is not limiting, and L ∝ C^(−0.050) along the best-compute frontier (the exponents are approximate). All are small: doubling the parameters lowers the loss by a factor 2^(−0.076) ≈ 0.95, about 5%.

Real losses cannot fall to zero (language has irreducible entropy), so a more careful form adds a floor: L = E + a x^(−α). The floor E is hard to estimate unless data reach close to it; Step 5 shows what goes wrong.

### Kaplan against Hoffmann

Both studies ask: given a compute budget C, how should N and D grow? Kaplan et al. found N_opt ∝ C^0.73, so most of a bigger budget goes into a bigger model, with the data growing slowly. That led to the very large, comparatively under-trained models of 2020 to 2021: Gopher had 280 billion parameters and saw 300 billion tokens ([Rae et al. 2021](#references)).

Hoffmann et al. trained over 400 models, from 70 million to over 16 billion parameters, on 5 to 500 billion tokens, and fitted the optimum in three ways. All three put the exponents of N_opt and D_opt in C close to 0.5, so N and D should grow in equal proportion. They reported that Kaplan's setup used one learning-rate schedule length for runs of different durations, which makes the shorter runs look worse than they are and distorts the fitted optimum. Later analyses ([Pearce and Song 2024](#references), [Porian et al. 2024](#references)) attribute much of the gap to how parameters are counted (with or without embeddings), to the cost of the output layer at small scale, and to unequal tuning of the runs; the details are still a research topic.

The practical summary is the "20 tokens per parameter" rule of thumb: Chinchilla itself sits at 1.4 × 10¹² / 70 × 10⁹ = 20, and the paper's results suggest keeping D ≈ 20 N, so a model with 1 billion parameters should see about 20 billion tokens. This is the optimum for *training compute only*. A model that will serve many requests is cheaper overall if it is smaller and trained on more tokens than this, because inference cost grows with N; modern open models often train far past 20 tokens per parameter for that reason.

### The Chinchilla loss formula and its optimum

Hoffmann et al.'s third approach fits a parametric loss to all runs:

```text
L(N, D) = E + A / N^α + B / D^β
```

with E the loss of an ideal model on infinite data, and the two terms the penalty for finite model size and finite data. Their reported constants are E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28. To find the best split of a budget, put D = C / (6N) into L and set the derivative with respect to N to zero:

```text
dL/dN = −α A N^(−α−1) + β B (C/6)^(−β) N^(β−1) = 0
        ⟹  N_opt^(α+β) = (α A / (β B)) · (C/6)^β
```

so N_opt ∝ C^(β/(α+β)) and D_opt = C / (6 N_opt) ∝ C^(α/(α+β)). The two exponents sum to 1; they are equal exactly when α = β. For the constants above, β/(α+β) = 0.28/0.62 ≈ 0.45. [Exercise 5](exercises.md) asks you to redo this derivation and check it numerically. We will see in Step 6 that these published constants do not by themselves reproduce the 20-tokens-per-parameter rule.

### The pretraining recipe

The recipe in `train` below is the standard one at every scale, with the numbers adjusted:

- **AdamW** ([Loshchilov and Hutter 2019](#references)) with β₂ = 0.95 rather than 0.999, as in GPT-3 ([Brown et al. 2020](#references)), and weight decay on the weight matrices only (biases and LayerNorm gains are not decayed).
- **Linear warmup** of the learning rate, then **cosine decay** to 10% of the peak, over exactly the number of steps the run will take. A schedule sized to the run is the point Hoffmann et al. stress.
- **Global gradient-norm clipping** at 1.0, which turns a rare huge gradient into an ordinary step instead of a loss spike.
- **Data first.** Exact and near-duplicate removal (repeated text is memorised and wastes tokens; [Lee et al. 2022](#references)), quality filters, tokenization, and **packing**: documents are concatenated with an end-of-text token and cut into fixed blocks, so no padding is ever computed.

## Build it

The code is in [`src/scaling_laws.py`](src/scaling_laws.py) (the arithmetic and fits) and [`src/pretrain_gpt.py`](src/pretrain_gpt.py) (a compact GPT, the data pipeline and the training loop). The model is the pre-norm, weight-tied GPT of 12.7 with two differences, both for speed: it uses PyTorch's fused attention, and its linear layers in the attention block have biases. Everything uses the 62-character Shakespeare file from [12.1](../01-language-modeling/README.md).

### Step 1: measure C ≈ 6ND

PyTorch can count the FLOPs of every operation it runs. We count one forward and backward pass of a batch of 8 sequences of 64 tokens (512 tokens), and compare the weight-matrix part with 6 × (weights in matrix multiplies) × tokens, and the total with 6 N tokens where N is the non-embedding parameter count.

```python
import torch
from pretrain_gpt import (TinyConfig, TinyGPT, count_step_flops, load_char_data, matmul_params,
                          non_embedding_params)

train, val, V = load_char_data("../01-language-modeling/data/tinyshakespeare.txt")
print(f"vocabulary {V}, train {len(train):,} tokens, validation {len(val):,} tokens")

tokens = 8 * 64
print(f"{'d':>3} {'N':>8} {'weights':>12} {'6*Wmm*tok':>12} {'attention':>11} {'total':>12} {'6N*tok/total':>13}")
for d in (16, 32, 64):
    cfg = TinyConfig(V, d_model=d)
    model = TinyGPT(cfg)
    f = count_step_flops(model, 8, 64)
    N = non_embedding_params(model)
    print(f"{d:>3} {N:>8,} {f['weights']:>12,} {6 * matmul_params(cfg) * tokens:>12,} "
          f"{f['attention']:>11,} {f['total']:>12,} {6 * N * tokens / f['total']:>13.3f}")
```

```text
vocabulary 62, train 269,881 tokens, validation 29,987 tokens
  d        N      weights    6*Wmm*tok   attention        total  6N*tok/total
 16    6,592   21,921,792   21,921,792  14,680,064   36,601,856         0.553
 32   25,472   81,592,320   81,592,320  29,360,128  110,952,448         0.705
 64  100,096  314,179,584  314,179,584  58,720,256  372,899,840         0.825
```

The weight-matrix FLOPs are exactly 6 × (matrix-multiply weights) × tokens, which is the derivation above. `matmul_params` is 12 d² per layer plus V d for the tied output layer (the output layer multiplies by the embedding matrix, so it costs FLOPs even though N excludes the embeddings). The attention part is extra: it is large for these tiny models, where d is not much bigger than T, and shrinks relative to the rest as d grows (forward attention FLOPs per token grow like n_layers · T · d, weights like n_layers · d²). The last column is how much of the true cost "6N per token" captures: only 55% at d = 16 and 82% at d = 64. For GPT-3 (175 billion parameters, 300 billion tokens) the same rule gives 6 × 175 × 10⁹ × 300 × 10⁹ = 3.15 × 10²³ FLOPs, within a percent of the 3.14 × 10²³ listed in the GPT-3 paper, because its d = 12,288 is large relative to its context length T = 2,048.

### Step 2: the data pipeline

```python
from pretrain_gpt import dedup_exact, pack, quality_ok

docs = [
    "The quick brown fox jumps over the lazy dog today.",
    "the  quick brown fox  jumps over the lazy dog today.",     # same text, different case and spacing
    "12345 ### 6789 !!! 000 ### 111 ???",                         # mostly symbols
    "Short.",
    "A second, different document about training language models on text.",
]
unique = dedup_exact(docs)
clean = [d for d in unique if quality_ok(d)]
print(f"{len(docs)} documents -> {len(unique)} after exact dedup -> {len(clean)} after the quality filter")

EOS = 0
token_docs = [[ord(c) for c in d] for d in clean]
blocks = pack(token_docs, block=32, eos=EOS)
total_tokens = sum(len(d) + 1 for d in token_docs)
print(f"{total_tokens} tokens (with end-of-text) -> blocks of shape {tuple(blocks.shape)}, "
      f"{total_tokens - blocks.numel()} leftover tokens dropped")
```

```text
5 documents -> 4 after exact dedup -> 2 after the quality filter
120 tokens (with end-of-text) -> blocks of shape (3, 32), 24 leftover tokens dropped
```

Near-duplicates (a document that differs by one word) escape exact hashing; [exercise 3](exercises.md) writes a comparison on word 3-gram sets and explains why real pipelines use MinHash. Validation data must be removed from the training text *before* packing, or the validation loss measures memory.

### Step 2b: packing without cross-contamination

`pack` fills every row completely, but it creates two problems that the exact numbers above hide. In a row such as `[doc A, EOT, doc B, EOT]`:

1. **Attention leaks.** A plain causal mask lets every token of B attend to A. At best that is noise; at worst the model learns to rely on a context that never exists at inference, where a prompt starts a fresh document.
2. **Positions continue.** B starts at position 40, not 0. With absolute position embeddings (as here) or rotary embeddings ([12.10](../10-long-context/README.md)), a token at position 40 tells the model "there are 40 tokens of context before me", which is false for the first token of a document. The model sees document starts at every offset in training and always at 0 in use.

The fix, studied by [Krell et al. (2021)](#references) for packed BERT training, is to make the packed row behave like separate documents: a **block-diagonal causal mask** (position i may attend to j if j ≤ i *and* both are in the same document), and **position ids that restart at 0** after every EOT. Document ids are a cumulative count of the EOTs before a position, and the EOT belongs to the document it ends. The functions are in [`src/packing_mask.py`](src/packing_mask.py).

```python
import torch
from packing_mask import block_causal_mask, document_ids, reset_positions

row = torch.tensor([[1, 2, 9, 3, 4, 5, 9, 6]])      # token 9 is the end-of-text token
print("document ids   :", document_ids(row, 9)[0].tolist())
print("position ids   :", reset_positions(row, 9)[0].tolist())
print(block_causal_mask(row, 9)[0].int())
```

```text
document ids   : [0, 0, 0, 1, 1, 1, 1, 2]
position ids   : [0, 1, 2, 0, 1, 2, 3, 0]
tensor([[1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 1]], dtype=torch.int32)
```

Read each row of the matrix as a query: the token at index 3 (the first of document 1) attends only to itself, not to indices 0 to 2. The leak is easy to measure. Change one token of document 0 and look at the logits of document 1 in a fresh model:

```python
from packing_mask import packed_forward
from pretrain_gpt import TinyConfig, TinyGPT

torch.manual_seed(0)
probe_model = TinyGPT(TinyConfig(10, context=8, d_model=16, n_heads=2, n_layers=2)).eval()
changed = row.clone(); changed[0, 0] = 7
with torch.no_grad():
    for isolate in (False, True):
        diff = packed_forward(probe_model, row, 9, isolate) - packed_forward(probe_model, changed, 9, isolate)
        print(f"isolate={isolate!s:5}: largest change in document 1 logits = {diff[0, 3:].abs().max().item():.2e}")
```

```text
isolate=False: largest change in document 1 logits = 7.41e-03
isolate=True : largest change in document 1 logits = 0.00e+00
```

Now train the same tiny GPT twice on the same batches of Shakespeare, with "documents" being the passages between blank lines (about 150 characters each, so most 64-token windows cross a boundary), once with naive packing and once with the mask and reset positions. We score each on 100 held-out documents fed alone from position 0, the situation of a real prompt. For the naive model we also try putting an EOT in front, which is what it always saw before a document in training. The isolated model ignores any such prefix. The loss at an EOT position (predicting the first token of a different document) is dropped from the isolated model's training loss, since nothing in that document predicts it.

```python
import numpy as np
from packing_mask import make_streams, single_document_loss, train_packed

stream, val_docs, V_doc = make_streams(open("../01-language-modeling/data/tinyshakespeare.txt").read())
val_docs = val_docs[:100]
rows = {"naive packing": [], "naive, EOT prefix": [], "mask + reset positions": []}
for seed in range(2):
    for isolate in (False, True):
        torch.manual_seed(seed)
        m = TinyGPT(TinyConfig(V_doc, context=64, d_model=48, n_layers=2))
        train_packed(m, stream, V_doc - 1, steps=300, isolate=isolate, seed=seed)
        if isolate:
            rows["mask + reset positions"].append(single_document_loss(m, val_docs, V_doc - 1, True))
        else:
            rows["naive packing"].append(single_document_loss(m, val_docs, V_doc - 1, False))
            rows["naive, EOT prefix"].append(single_document_loss(m, val_docs, V_doc - 1, False, prefix_eot=True))
for name, vals in rows.items():
    print(f"{name:24s} validation loss on single documents: {np.mean(vals):.3f}  (2 seeds: {', '.join(f'{v:.3f}' for v in vals)})")
```

```text
naive packing            validation loss on single documents: 2.223  (2 seeds: 2.192, 2.255)
naive, EOT prefix        validation loss on single documents: 2.184  (2 seeds: 2.157, 2.212)
mask + reset positions   validation loss on single documents: 1.849  (2 seeds: 1.846, 1.853)
```

Isolation wins by a clear margin in both seeds, although the training losses of the two runs are alike (both are about 2.1): the naive model is trained on a different task from the one it is tested on. The effect is exaggerated here because our documents are short compared with the 64-token window; with documents of thousands of tokens and a long context, the fraction of tokens that sit near a boundary is small, which is why many large pretraining runs accept naive packing. Frameworks that implement the mask for efficiency (variable-length "varlen" attention kernels) do it without materialising the T × T matrix. A cheaper compromise is to cut documents to the window length and pad, which wastes compute on padding tokens.

### Step 3: the learning-rate schedule

```python
from scaling_laws import warmup_cosine

total, warmup, peak = 400, 30, 1e-2
for step in (0, 14, 29, 30, 100, 215, 399):
    print(f"step {step:>3}: lr = {warmup_cosine(step, total, peak, warmup):.5f}")
```

```text
step   0: lr = 0.00033
step  14: lr = 0.00500
step  29: lr = 0.01000
step  30: lr = 0.01000
step 100: lr = 0.00923
step 215: lr = 0.00550
step 399: lr = 0.00100
```

The rate climbs linearly to the peak at step 29, then follows half a cosine down to about 10% of the peak at the last step. Every run below uses a schedule sized to its own length.

### Step 4: a sweep of model sizes

We train five models with the same depth (2 layers) and growing width, all for 400 steps of 32 sequences of 64 tokens: 819,200 tokens each, about three passes over the 270,000-token training text. The learning rate is 10⁻² for all of them, chosen after a quick trial on widths 16 and 64; a real study would retune it for each size (see the mistakes below). Training takes about a minute in total on one CPU thread.

```python
import numpy as np
from pretrain_gpt import train_and_eval

sizes = [8, 16, 32, 64, 96]
runs = [train_and_eval(train, val, V, d, steps=400) for d in sizes]
print(f"{'d':>4} {'N':>8} {'train loss':>11} {'val loss':>9}")
for r in runs:
    print(f"{r['d_model']:>4} {r['N']:>8,} {r['train_loss']:>11.3f} {r['val_loss']:>9.3f}")
N = np.array([r["N"] for r in runs], dtype=float)
L = np.array([r["val_loss"] for r in runs])
```

```text
   d        N  train loss  val loss
   8    1,760       2.551     2.630
  16    6,592       2.395     2.440
  32   25,472       2.187     2.198
  64  100,096       1.928     1.933
  96  223,872       1.807     1.812
```

Larger models reach a lower loss with the same data and the same number of steps. Training and validation losses stay close, so these runs are not overfitting yet; ln V = ln 62 = 4.127 is the loss of a model that knows nothing.

### Step 5: fit, extrapolate, and check

Fit a power law to the four smallest models and predict the largest, which the fit has not seen. The fit is a least-squares line of log L against log N.

```python
from scaling_laws import fit_power_law, fit_power_law_fixed_floor, fit_power_law_with_floor

a, alpha = fit_power_law(N[:4], L[:4])
pred = a * N[4] ** (-alpha)
print(f"fit on 4 sizes: L = {a:.2f} * N^(-{alpha:.4f})")
print(f"predicted loss at N = {N[4]:,.0f}: {pred:.3f}; measured {L[4]:.3f}; error {pred - L[4]:+.3f} nats")

local = np.diff(np.log(L)) / np.diff(np.log(N))
print("local slopes between neighbouring sizes:", np.round(-local, 3))
```

```text
fit on 4 sizes: L = 4.71 * N^(-0.0764)
predicted loss at N = 223,872: 1.840; measured 1.812; error +0.027 nats
local slopes between neighbouring sizes: [0.057 0.077 0.094 0.08 ]
```

The extrapolation to a model 2.2 times larger than the largest training point is off by about 0.03 nats: useful, not exact. The local slopes are not constant (a true power law would give the same number everywhere), so the fit describes a stretch of a curve more than a law. This is a normal feature of tiny runs: the smallest models are held back by capacity, the 400-step budget limits the larger ones, and each point is a single seed, so differences of a few hundredths of a nat between neighbouring points are within what a different seed could change.

Now try a floor. Fixing E at different values gives different exponents, and the fits are about equally good *inside* the data, yet they diverge when extrapolated:

```python
print(f"{'floor E':>8} {'alpha':>7} {'rms log error':>14} {'at d=96':>9} {'at N=1e9':>9}")
for E in (0.0, 0.5, 1.0, 1.5):
    a_E, alpha_E = fit_power_law_fixed_floor(N[:4], L[:4], E)
    fitted = E + a_E * N[:4] ** (-alpha_E)
    rms = np.sqrt(np.mean((np.log(fitted) - np.log(L[:4])) ** 2))
    print(f"{E:>8.1f} {alpha_E:>7.3f} {rms:>14.4f} {E + a_E * N[4] ** (-alpha_E):>9.3f} {E + a_E * 1e9 ** (-alpha_E):>9.3f}")
E_fit, _, alpha_fit = fit_power_law_with_floor(N[:4], L[:4])
print(f"free-floor fit on the same 4 points: E = {E_fit:.3f} (at its lower bound 0), alpha = {alpha_fit:.4f}")
```

```text
 floor E   alpha  rms log error   at d=96  at N=1e9
     0.0   0.076         0.0124     1.840     0.968
     0.5   0.098         0.0139     1.847     1.090
     1.0   0.138         0.0167     1.860     1.270
     1.5   0.236         0.0240     1.885     1.553
free-floor fit on the same 4 points: E = 0.000 (at its lower bound 0), alpha = 0.0749
```

At the size we measured, the predictions agree to within about 0.05; at a billion parameters they differ by more than half a nat. The data cannot tell these floors apart, and the free fit confirms it by running to the edge of its allowed range. Published scaling-law fits constrain the floor with many more points and a much wider range, and still report uncertainty.

### Step 6: data scaling, and where power laws do not apply yet

Hold the model at d = 32 and change only the number of training steps, each run with its own warmup and cosine schedule. The 400-step run is the d = 32 run from Step 4.

```python
steps_list = [50, 100, 200, 400, 800]
by_steps = {400: runs[2]}
for s in steps_list:
    if s not in by_steps:
        by_steps[s] = train_and_eval(train, val, V, 32, steps=s)
D = np.array([by_steps[s]["tokens"] for s in steps_list], dtype=float)
LD = np.array([by_steps[s]["val_loss"] for s in steps_list])
for s, d_, l in zip(steps_list, D, LD):
    print(f"{s:>4} steps  {d_:>10,.0f} tokens  val loss {l:.3f}")
print("local slopes:", np.round(-np.diff(np.log(LD)) / np.diff(np.log(D)), 3))
```

```text
  50 steps     102,400 tokens  val loss 3.048
 100 steps     204,800 tokens  val loss 2.711
 200 steps     409,600 tokens  val loss 2.487
 400 steps     819,200 tokens  val loss 2.198
 800 steps   1,638,400 tokens  val loss 1.882
local slopes: [0.169 0.124 0.179 0.224]
```

The slopes do not settle on one value: the loss is still dropping fast because these runs have barely started learning (character frequencies, then words). The scaling laws of the papers describe the regime after that start, with models trained for thousands of steps or more. This is why a power-law fit to very short runs should not be trusted, and why Hoffmann et al. used 5 to 500 billion tokens and not a few hundred thousand.

### Step 7: compute-optimal sizes from the Chinchilla formula

Now use the published constants. First, the two famous models under the formula and under 6ND:

```python
from scaling_laws import CHINCHILLA, chinchilla_loss, chinchilla_optimal, tokens_per_param_rule, training_flops

for name, n, d_ in [("Chinchilla", 70e9, 1.4e12), ("Gopher", 280e9, 300e9)]:
    print(f"{name:>10}: 6ND = {training_flops(n, d_):.3g} FLOPs, {d_ / n:5.2f} tokens/parameter, "
          f"formula loss {chinchilla_loss(n, d_):.3f}")
print("6ND ratio Chinchilla / Gopher:", round(training_flops(70e9, 1.4e12) / training_flops(280e9, 300e9), 3))
n20, d20 = tokens_per_param_rule(training_flops(70e9, 1.4e12))
print(f"20 tokens/param at Chinchilla's 6ND budget: N = {n20:.3g}, D = {d20:.3g}")
```

```text
Chinchilla: 6ND = 5.88e+23 FLOPs, 20.00 tokens/parameter, formula loss 1.937
    Gopher: 6ND = 5.04e+23 FLOPs,  1.07 tokens/parameter, formula loss 1.993
6ND ratio Chinchilla / Gopher: 1.167
20 tokens/param at Chinchilla's 6ND budget: N = 7e+10, D = 1.4e+12
```

The two models cost the same up to the crudeness of 6ND (the paper states they used the same budget; the simple count differs by 17%), but the formula predicts a lower loss for the model that has seen more tokens, as the paper found for Chinchilla across evaluations. Now the optimum itself, checked against a brute-force search:

```python
import math

print(f"{'C (FLOPs)':>10} {'N_opt':>10} {'D_opt':>10} {'D/N':>6} {'N by grid search':>17}")
for C in (1e18, 1e20, 1e22, 1e24):
    n_opt, d_opt = chinchilla_optimal(C)
    grid = np.exp(np.linspace(math.log(n_opt) - 2, math.log(n_opt) + 2, 40001))
    n_grid = grid[np.argmin(chinchilla_loss(grid, C / 6 / grid))]
    print(f"{C:>10.0e} {n_opt:>10.3g} {d_opt:>10.3g} {d_opt / n_opt:>6.1f} {n_grid:>17.3g}")
print("exponent of C in N_opt:", round(CHINCHILLA['beta'] / (CHINCHILLA['alpha'] + CHINCHILLA['beta']), 3))
```

```text
 C (FLOPs)      N_opt      D_opt    D/N  N by grid search
     1e+18   8.06e+07   2.07e+09   25.7          8.06e+07
     1e+20   6.45e+08   2.58e+10   40.1          6.45e+08
     1e+22   5.16e+09   3.23e+11   62.6          5.16e+09
     1e+24   4.13e+10   4.04e+12   97.7          4.13e+10
exponent of C in N_opt: 0.452
```

The grid search agrees with the closed form, so the algebra is right. But note the D/N column: with these published constants the optimal ratio is not 20 and it grows with C, because the exponents 0.45 and 0.55 differ. At Chinchilla's own budget (about 5.9 × 10²³ FLOPs) this formula suggests a model of roughly 32 billion parameters, not 70 billion (with the rounded constants; the paper's unrounded fit gives about 40 billion, its Table 3 figure, so the answer is sensitive even to rounding). The paper's first two approaches, which give exponents near 0.5, are what support the constant-ratio rule of thumb, and a 2024 replication attempt ([Besiroglu et al. 2024](#references)) reported that the published constants of the third approach are inconsistent with those first two. Treat the exact constants as an illustration of how to derive the optimum, and the "about 20 tokens per parameter" as a rough guide, not a law.

## Use it

Two of our pieces have standard counterparts. The learning-rate schedule is PyTorch's `LinearLR` followed by `CosineAnnealingLR`, chained with `SequentialLR`:

```python
total, warmup, peak = 100, 10, 1e-2
param = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.SGD([param], lr=peak)
sched = torch.optim.lr_scheduler.SequentialLR(
    opt,
    [torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / warmup, end_factor=1.0, total_iters=warmup - 1),
     torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warmup, eta_min=0.1 * peak)],
    milestones=[warmup])
torch_lrs = []
for _ in range(total):
    torch_lrs.append(opt.param_groups[0]["lr"])
    opt.step()
    sched.step()
ours = [warmup_cosine(s, total, peak, warmup) for s in range(total)]
print("largest difference between the two schedules:", f"{max(abs(a - b) for a, b in zip(torch_lrs, ours)):.1e}")
```

```text
largest difference between the two schedules: 1.9e-17
```

The log-log line is an ordinary linear regression, so SciPy's `linregress` gives the same slope and also its standard error:

```python
from scipy import stats

fit = stats.linregress(np.log(N[:4]), np.log(L[:4]))
print(f"linregress: alpha = {-fit.slope:.4f} (ours {alpha:.4f}), standard error {fit.stderr:.4f}")
```

```text
linregress: alpha = 0.0764 (ours 0.0764), standard error 0.0058
```

The standard error describes the scatter of four points around a line; it does not include seed noise or the curvature seen in Step 5, so it understates the real uncertainty.

## Common mistakes

- **Mixing parameter counts.** Kaplan et al. use non-embedding parameters; Hoffmann et al. and most model cards quote total parameters. At small scale the difference changes the fitted exponent and the optimum. Always state which one a number refers to.
- **A learning-rate schedule that does not match the run length.** If a short run is stopped in the middle of a long schedule, its loss is higher than a properly annealed short run would give. Comparing such runs measures the schedule, not the scaling.
- **One learning rate for all sizes.** The best learning rate usually falls as models grow. A sweep that does not retune it penalises the large models and flattens the fitted curve.
- **Extrapolating far, or fitting a floor from a few points.** Interpolation inside the range is reliable; a prediction two orders of magnitude beyond it depends on the unidentified floor and on the curvature. Report an interval, and validate on a held-out larger run.
- **Reading "20 tokens per parameter" as a law of nature.** It is the compute-optimal point for training cost with one data distribution and one architecture. Inference cost, data quality, repeated epochs and the architecture all move it.
- **Leaking validation text.** Near-duplicates between training and validation documents make the validation loss look better than the model deserves.

## Summary

- Training compute is C ≈ 6ND: 2N FLOPs per token forward plus 4N backward, for N weights in matrix multiplies. It ignores attention scores, which matter when d is not much larger than the context length.
- Loss falls roughly as a power law in parameters, tokens and compute (Kaplan et al.: exponents about 0.076, 0.095, 0.050). Straight lines on log-log axes can be extrapolated, but only a short way, and a floor cannot be fitted from a few points.
- Kaplan et al. advised growing the model faster than the data (N_opt ∝ C^0.73); Hoffmann et al. found N and D should grow about equally, giving the rule of thumb of about 20 tokens per parameter for training-compute-optimal models.
- With L = E + A/N^α + B/D^β and D = C/6N, the optimum is N_opt^(α+β) = (αA/βB)(C/6)^β. The published constants of the third fit do not reproduce 20 tokens per parameter by themselves.
- The recipe: dedupe, filter and pack the data; AdamW with decay on matrices only; linear warmup and cosine decay sized to the run; clip the gradient norm at 1.0.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., Amodei, D. (2020). Scaling laws for neural language models. https://arxiv.org/abs/2001.08361
- Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). Training compute-optimal large language models. *NeurIPS 2022*. https://arxiv.org/abs/2203.15556
- Rae, J. W., Borgeaud, S., Cai, T., et al. (2021). Scaling language models: methods, analysis and insights from training Gopher. https://arxiv.org/abs/2112.11446
- Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language models are few-shot learners. *NeurIPS 2020*. https://arxiv.org/abs/2005.14165
- Besiroglu, T., Erdil, E., Barnett, M., You, J. (2024). Chinchilla scaling: a replication attempt. https://arxiv.org/abs/2404.10102
- Pearce, T., Song, J. (2024). Reconciling Kaplan and Chinchilla scaling laws. https://arxiv.org/abs/2406.12907
- Porian, T., Wortsman, M., Jitsev, J., Schmidt, L., Carmon, Y. (2024). Resolving discrepancies in compute-optimal scaling of language models. *NeurIPS 2024*. https://arxiv.org/abs/2406.19146
- Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*. https://arxiv.org/abs/1711.05101
- Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., Carlini, N. (2022). Deduplicating training data makes language models better. *ACL 2022*. https://arxiv.org/abs/2107.06499
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Chapter 5 (pretraining) and appendix D (training-loop refinements).
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly.
- Krell, M. M., Kosec, M., Perez, S. P., Fitzgibbon, A. (2021). Efficient sequence packing without cross-contamination: accelerating large language models without impacting performance. https://arxiv.org/abs/2107.02027
