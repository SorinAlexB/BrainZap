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

### Data mixtures and what a run costs

A pretraining corpus is a **mixture** of sources, sampled with chosen weights, not in proportion to how big each source is. GPT-3 is the standard example ([Brown et al. 2020](#references), Table 2.2): five sources, 499 billion tokens available, 300 billion seen in training.

| source | tokens | weight in the mix |
| --- | --- | --- |
| Common Crawl (filtered) | 410 B | 60% |
| WebText2 | 19 B | 22% |
| Books1 | 12 B | 8% |
| Books2 | 55 B | 8% |
| Wikipedia | 3 B | 3% |

The weights favour quality over size. The number of passes (epochs) over a source is weight × total tokens seen ÷ tokens in the source, so small high-quality sources are repeated several times while the huge web crawl is seen less than once. Open corpora built the same way are The Pile ([Gao et al. 2020](#references)), Dolma ([Soldaini et al. 2024](#references)) and FineWeb. Such corpora can contain copyrighted text and their terms of use vary (see [16.6](../../16-safety-ethics-law/06-ai-regulation/README.md)).

The second question a team asks is what the run will cost. Take C ≈ 6ND, divide by the accelerator's peak speed times the fraction of it you actually use (**model FLOPs utilisation**, MFU; 30 to 50% is typical of well-tuned large runs), and multiply by an hourly price. Every one of those inputs is an assumption, so quote the formula and label the inputs, not a price: peak speed depends on the chip and number format, MFU on the software and cluster, and prices change.

### Domains, inverse scaling and the limits of scaling

Three ideas sit beside the scaling laws. They are claims from the literature, not things this chapter measures.

**Domain coverage.** A general model is good at what its training text covers. Coding, law and general science are well represented on the public web; other areas are not, because the data is private, rare or not text at all. Protein structures, genomes, clinical records and much of finance live in databases, not web pages. Models built for such areas, AlphaFold for protein structure (Jumper et al. 2021) and Med-PaLM 2 for medical questions (Singhal et al. 2023), either use data a web crawl cannot reach or adapt a general model with domain data. The same holds for images: you can infer what a vision model has seen from the benchmarks it is good at. The lesson for pretraining is that "more tokens" means more tokens *of the domain you need*, and that the mixture of Step 2c is a design decision, not a default.

**Inverse scaling.** Loss falls with size on average, but a task's accuracy can fall as models grow. McKenzie et al. (2023) ran the Inverse Scaling Prize, which collected tasks where larger models do worse. The tasks that survived were mostly of two kinds: tasks that reward memorised text over following the instruction, and tasks with a strong prior that the prompt asks the model to override. Perez et al. (2022) found a related effect for behaviour: more preference training made models more likely to voice some opinions and to resist being shut down in their evaluations. The prize also shows how hard this is to establish: no submission showed a failure that mattered in real use, so the effect is real in small tests and unproven in the field.

**What limits scaling.** Four limits are discussed, each with a different kind of evidence:

1. *Public text runs out.* Villalobos et al. (2024) estimate that the effective stock of public human-written text is of the order of 3 × 10¹⁴ tokens (their range runs from roughly 10¹⁴ to 10¹⁵), and that training sets are growing fast enough to reach it within this decade. The next step prints the arithmetic.
2. *New crawls contain model output.* A web scrape taken now includes text written by language models. Training on it recursively can shrink the diversity of what a model learns (Shumailov et al. 2023); [12.24 Dataset engineering for fine-tuning](../24-dataset-engineering/README.md) simulates that effect and shows what stops it.
3. *Access narrows.* Sites have changed their terms and crawling rules (Longpre et al. 2024 measured the restrictions on a popular public corpus), and unique proprietary data, such as licensed books, becomes the scarce input.
4. *Electricity.* Data-centre power is a physical constraint that grows more slowly than the demand for compute.

## Build it

The code is in [`src/scaling_laws.py`](src/scaling_laws.py) (the arithmetic and fits) and [`src/pretrain_gpt.py`](src/pretrain_gpt.py) (a compact GPT, the data pipeline and the training loop). The model is the pre-norm, weight-tied GPT of 12.7 with two differences, both for speed: it uses PyTorch's fused attention, and its linear layers in the attention block have biases. Everything uses the 62-character Shakespeare file from [12.1](../01-language-modeling/README.md).

### Step 1: measure C ≈ 6ND

PyTorch can count the FLOPs of every operation it runs. We count one forward and backward pass of a batch of 8 sequences of 64 tokens (512 tokens), and compare the weight-matrix part with 6 × (weights in matrix multiplies) × tokens, and the total with 6 N tokens where N is the non-embedding parameter count.

```python
import torch
torch.set_num_threads(1)   # one thread keeps the trained numbers identical across machines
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

### Step 2c: epochs per source, and a cost estimate

`epochs_per_source` and `pretraining_cost` are in [`src/scaling_laws.py`](src/scaling_laws.py). The last two columns compare our computation with the epochs the GPT-3 paper reports.

```python
from scaling_laws import epochs_per_source, pretraining_cost

sources = {"Common Crawl (filtered)": 410e9, "WebText2": 19e9, "Books1": 12e9, "Books2": 55e9, "Wikipedia": 3e9}
weights = {"Common Crawl (filtered)": 0.60, "WebText2": 0.22, "Books1": 0.08, "Books2": 0.08, "Wikipedia": 0.03}
reported = {"Common Crawl (filtered)": 0.44, "WebText2": 2.9, "Books1": 1.9, "Books2": 0.43, "Wikipedia": 3.4}
total = 300e9
ep = epochs_per_source(sources, weights, total)
print(f"available {sum(sources.values()) / 1e9:.0f}B tokens, trained on {total / 1e9:.0f}B")
print(f"{'source':>24} {'tokens':>7} {'weight':>6} {'epochs (computed)':>18} {'epochs (reported)':>18}")
for k in sources:
    print(f"{k:>24} {sources[k] / 1e9:>6.0f}B {weights[k]:>6.0%} {ep[k]:>18.2f} {reported[k]:>18.2f}")
print("weights sum to", round(sum(weights.values()), 2))

c = pretraining_cost(175e9, 300e9, peak_flops=312e12, mfu=0.40, price_per_gpu_hour=2.0)
print(f"GPT-3 scale: C = {c['flops']:.3g} FLOPs, {c['gpu_hours']:,.0f} GPU-hours, ${c['dollars']:,.0f} (assumptions: 312 TFLOP/s peak, 40% MFU, $2 per GPU-hour)")
c2 = pretraining_cost(175e9, 300e9, 312e12, 0.20, 2.0)
print(f"same run at 20% MFU: ${c2['dollars']:,.0f}")
print(f"wall-clock on 1,024 GPUs at 40% MFU: {c['gpu_hours'] / 1024 / 24:.1f} days")
```

Expected output:

```text
available 499B tokens, trained on 300B
                  source  tokens weight  epochs (computed)  epochs (reported)
 Common Crawl (filtered)    410B    60%               0.44               0.44
                WebText2     19B    22%               3.47               2.90
                  Books1     12B     8%               2.00               1.90
                  Books2     55B     8%               0.44               0.43
               Wikipedia      3B     3%               3.00               3.40
weights sum to 1.01
GPT-3 scale: C = 3.15e+23 FLOPs, 701,122 GPU-hours, $1,402,244 (assumptions: 312 TFLOP/s peak, 40% MFU, $2 per GPU-hour)
same run at 20% MFU: $2,804,487
wall-clock on 1,024 GPUs at 40% MFU: 28.5 days
```

The computed epochs match the paper's for the Common Crawl and Books2 rows and differ by up to about 20% elsewhere: the published weights are rounded to whole percentages (they sum to 101%), so the formula cannot reproduce the paper's column exactly. What it shows is the pattern: Wikipedia and WebText2 are seen about three times, the web crawl less than half once. The cost uses a 312 TFLOP/s peak (the dense BF16 rate of an NVIDIA A100), 40% MFU and $2 per GPU-hour, all illustrative. It scales linearly in N and D and inversely in MFU, as the second line shows: a 2x difference in utilisation is a 2x difference in the bill. Real projects add failed runs, experiments before the final run, data work and storage.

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

### Step 8: does ability emerge suddenly?

A GPT trained only to predict the next token can, when prompted, translate, answer questions or classify, although it was never trained on those tasks as such (the zero-shot results of GPT-2, [Radford et al. 2019](#references), come back in [13.1](../../13-llm-and-agent-engineering/01-prompting/README.md)). [Wei et al. (2022)](#references) called an ability **emergent** if it is near chance for small models and well above chance for larger ones, and plotted many benchmarks with such sudden jumps.

[Schaeffer, Miranda and Koyejo (2023)](#references) pointed out that many of those jumps come from the metric, not the model. Suppose per-token accuracy p improves smoothly with size. The answer to a task that needs L tokens right in a row is correct with probability about p^L (if the tokens were independent), and p^L stays near 0 for a long time and then shoots up. A metric that gives partial credit (mean log-likelihood per token, or per-token accuracy) shows the same models improving gradually. The sketch below uses a made-up smooth law p(N) = 1 − 0.6 (N / 10⁶)^(−0.15); the constants are illustrative, only the shape matters.

```python
from scaling_laws import exact_match_from_token_accuracy, first_size_above, token_accuracy_power_law

sizes = np.logspace(6, 11, 11)
p = token_accuracy_power_law(sizes)
print(f"{'parameters':>10} {'per-token acc':>13} {'mean log p':>10} {'EM L=1':>7} {'EM L=5':>7} {'EM L=20':>8}")
for n, pp in zip(sizes, p):
    print(f"{n:>10.0e} {pp:>13.3f} {np.log(pp):>10.3f} " + " ".join(f"{exact_match_from_token_accuracy(pp, L):>{w}.4f}" for L, w in ((1, 7), (5, 7), (20, 8))))
print("first size with per-token accuracy >= 0.5:", f"{first_size_above(sizes, p, 0.5):.0e}")
print("first size with 20-token exact match >= 1%:", f"{first_size_above(sizes, exact_match_from_token_accuracy(p, 20), 0.01):.0e}")
print("first size with 20-token exact match >= 10%:", f"{first_size_above(sizes, exact_match_from_token_accuracy(p, 20), 0.10):.0e}")
```

Expected output:

```text
parameters per-token acc mean log p  EM L=1  EM L=5  EM L=20
     1e+06         0.400     -0.916  0.4000  0.0102   0.0000
     3e+06         0.495     -0.703  0.4952  0.0298   0.0000
     1e+07         0.575     -0.553  0.5752  0.0630   0.0000
     3e+07         0.643     -0.442  0.6426  0.1096   0.0001
     1e+08         0.699     -0.358  0.6993  0.1672   0.0008
     3e+08         0.747     -0.292  0.7470  0.2326   0.0029
     1e+09         0.787     -0.239  0.7871  0.3021   0.0083
     3e+09         0.821     -0.197  0.8209  0.3727   0.0193
     1e+10         0.849     -0.163  0.8493  0.4418   0.0381
     3e+10         0.873     -0.136  0.8732  0.5076   0.0664
     1e+11         0.893     -0.113  0.8933  0.5688   0.1047
first size with per-token accuracy >= 0.5: 1e+07
first size with 20-token exact match >= 1%: 3e+09
first size with 20-token exact match >= 10%: 1e+11
```

Per-token accuracy rises steadily from 0.40, and the mean log-probability is smooth. Exact match on 20-token answers (EM L=20) stays below 0.1% up to 10⁸ parameters, passes 1% only at 3 × 10⁹, and 10% at 10¹¹: plotted against log size this looks like an ability that appears suddenly, although nothing sudden happened to the model, which had 70% of its tokens right at 10⁸. Exact match on one token is the per-token accuracy and rises gradually. Two practical rules follow: when you see a sudden jump in a benchmark, check whether the metric is all-or-nothing; and when you want to predict how a larger model will behave, prefer a continuous metric. This does not prove that no ability is ever emergent; it shows that a sharp curve alone is weak evidence. You can repeat the experiment on real models by measuring exact match on short continuations next to per-token loss, for example for the models of Step 4.

### Step 9: does the best learning rate survive a change of width?

Hyperparameter search at full scale is unaffordable, so labs tune a small model and carry the settings up. That works only if the best learning rate does not move with width. Under the *standard parametrisation* (SP), every layer uses one learning rate and PyTorch's default initialisation, and the best rate drifts down as the network widens. Yang et al. (2022, *Tensor Programs V*) derived a *maximal-update parametrisation* (muP) in which the best rate stays put. The version for Adam keeps the input layer's rate, divides the hidden layer's rate by width / base width, starts the readout at zero and multiplies the output by base width / width. We test the claim in the smallest possible setting, a 3-layer ReLU MLP fitted to a synthetic teacher, in [`src/mup_transfer.py`](src/mup_transfer.py). For each width we train five learning rates 4× apart with three seeds each and report which one gave the lowest average log loss over the run.

```python
from mup_transfer import best_lr_index, lr_sweep

lrs = [2.0 ** k for k in (-10, -8, -6, -4, -2)]
widths = [32, 64, 128, 256]
print("learning rates: 2^-10 ... 2^-2 in steps of 4x   (best index; mean log loss per rate)")
for mup in (False, True):
    sweep = lr_sweep(widths, lrs, mup)
    for w, curve in sweep.items():
        print(f"{'muP' if mup else 'SP ':<4}width {w:>3}: best index {best_lr_index(curve)}  ", " ".join(f"{v:6.2f}" for v in curve))
```

```text
learning rates: 2^-10 ... 2^-2 in steps of 4x   (best index; mean log loss per rate)
SP  width  32: best index 3    -0.84  -2.45  -3.99  -4.95  -1.25
SP  width  64: best index 2    -1.64  -3.31  -5.59  -2.79   0.53
SP  width 128: best index 2    -2.42  -4.76  -6.07  -4.65   1.42
SP  width 256: best index 1    -3.59  -6.56  -3.93  -2.60   2.89
muP width  32: best index 3    -0.70  -2.23  -3.80  -4.34  -0.19
muP width  64: best index 3    -0.74  -2.37  -4.22  -4.94  -1.46
muP width 128: best index 3    -0.81  -2.49  -4.65  -6.45  -1.51
muP width 256: best index 3    -0.84  -2.61  -4.95  -6.47  -1.62
```

Under SP the best index falls from 3 to 1 as the width goes from 32 to 256: the optimum moved by a factor of 16 in learning rate, so a rate tuned at width 32 would sit on the unstable side at width 256 (the loss at the largest rate is above zero from width 64 up). Under muP the best index is 3 at every width, and the loss at that rate gets better with width, which is what you want from a bigger model. In this toy the loss curve is jagged, so the claim is only as strong as the grid: the best rate is constant within a 4x step, and a finer grid would show it wobbling by about one octave. Real muP implementations also rescale the attention logits and the embedding; the toy only tests the part that changes the learning rate. The idea matters because the search then runs on a model a few percent of the final size.

### Step 10: how much data could a model need?

The data-limit argument is arithmetic on the rule from Step 7. A model with N parameters wants about 20 N tokens. The stock estimate is the one quoted above.

```python
from mup_transfer import max_params_for_data, tokens_for_params
from scaling_laws import training_flops

stock = 3e14  # about 300 trillion tokens of public text (Villalobos et al. 2024, central estimate)
for n in [70e9, 1e12, 10e12, 20e12]:
    need = tokens_for_params(n)
    print(f"N = {n:8.1e} params needs {need:8.1e} tokens = {need / stock:5.2f} x the stock, "
          f"6ND = {training_flops(n, need):.1e} FLOPs")
n_max = max_params_for_data(stock)
print(f"largest model whose 20 N tokens fit once in the stock: {n_max:.1e} parameters, "
      f"{training_flops(n_max, stock):.1e} FLOPs")
print(f"Llama 3 trained on 1.5e13 tokens = {1.5e13 / stock:.2f} of the stock")
```

```text
N =  7.0e+10 params needs  1.4e+12 tokens =  0.00 x the stock, 6ND = 5.9e+23 FLOPs
N =  1.0e+12 params needs  2.0e+13 tokens =  0.07 x the stock, 6ND = 1.2e+26 FLOPs
N =  1.0e+13 params needs  2.0e+14 tokens =  0.67 x the stock, 6ND = 1.2e+28 FLOPs
N =  2.0e+13 params needs  4.0e+14 tokens =  1.33 x the stock, 6ND = 4.8e+28 FLOPs
largest model whose 20 N tokens fit once in the stock: 1.5e+13 parameters, 2.7e+28 FLOPs
Llama 3 trained on 1.5e13 tokens = 0.05 of the stock
```

A trillion-parameter model needs 2 × 10¹³ tokens, about 7 % of the estimated stock, which is feasible. The stock is used up at roughly 15 trillion parameters, and that is for one pass over unique text. Repeating data, mixing in synthetic data, and training past 20 tokens per parameter all change the picture, and so does the uncertainty in the stock itself, which spans an order of magnitude. Treat the output as a statement about orders of magnitude, not a forecast.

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
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Section 1.5 (the datasets behind GPT-3), 1.6 (what a pretrained model can do), chapter 5 (pretraining) and appendix D (training-loop refinements).
- Gao, L., Biderman, S., Black, S., et al. (2020). The Pile: an 800GB dataset of diverse text for language modeling. https://arxiv.org/abs/2101.00027
- Soldaini, L., Kinney, R., Bhagia, A., et al. (2024). Dolma: an open corpus of three trillion tokens for language model pretraining research. *ACL 2024*. https://arxiv.org/abs/2402.00159
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI technical report.
- Wei, J., Tay, Y., Bommasani, R., et al. (2022). Emergent abilities of large language models. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2206.07682
- Schaeffer, R., Miranda, B., Koyejo, S. (2023). Are emergent abilities of large language models a mirage? *NeurIPS 2023*. https://arxiv.org/abs/2304.15004
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly.
- Yang, G., Hu, E. J., Babuschkin, I., et al. (2022). Tensor Programs V: tuning large neural networks via zero-shot hyperparameter transfer. https://arxiv.org/abs/2203.03466
- McKenzie, I. R., Lyzhov, A., Pieler, M., et al. (2023). Inverse scaling: when bigger isn't better. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2306.09479
- Perez, E., Ringer, S., Lukosiute, K., et al. (2023). Discovering language model behaviors with model-written evaluations. *Findings of ACL 2023*. https://arxiv.org/abs/2212.09251
- Villalobos, P., Ho, A., Sevilla, J., Besiroglu, T., Heim, L., Hobbhahn, M. (2024). Position: will we run out of data? Limits of LLM scaling based on human-generated data. *ICML 2024*. https://arxiv.org/abs/2211.04325
- Shumailov, I., Shumaylov, Z., Zhao, Y., Gal, Y., Papernot, N., Anderson, R. (2023). The curse of recursion: training on generated data makes models forget. https://arxiv.org/abs/2305.17493
- Longpre, S., Mahari, R., Lee, A., et al. (2024). Consent in crisis: the rapid decline of the AI data commons. https://arxiv.org/abs/2407.14933
- Jumper, J., Evans, R., Pritzel, A., et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583-589. https://doi.org/10.1038/s41586-021-03819-2
- Singhal, K., Tu, T., Gottweiss, J., et al. (2023). Towards expert-level medical question answering with large language models. https://arxiv.org/abs/2305.09617
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2 (domain-specific models, inverse scaling, scaling bottlenecks, scaling extrapolation).
- Krell, M. M., Kosec, M., Perez, S. P., Fitzgibbon, A. (2021). Efficient sequence packing without cross-contamination: accelerating large language models without impacting performance. https://arxiv.org/abs/2107.02027
