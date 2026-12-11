# 12.10 Long context and positional encodings

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [9.5 The Transformer from scratch](../../09-architectures/05-transformer-from-scratch/README.md)
>
> You will be able to: count the compute and memory of attention and of the KV cache for a model configuration, write and test rotary position embeddings (RoPE), extend a trained model to a longer context with position interpolation, explain what a sliding window does to cost and to reach, and describe the "lost in the middle" finding without overstating it.

**Origin.** [Vaswani et al. (2017)](#references) gave the Transformer fixed sinusoidal position signals. [Su et al. (2021)](#references) proposed rotary position embeddings, which rotate queries and keys by a position-dependent angle so that attention scores depend on relative distance; RoPE is used in the Llama family and many other open models. [Press et al. (2022)](#references) introduced ALiBi, a distance penalty added to the scores, and showed that a model trained on short sequences can be evaluated on longer ones. [Chen et al. (2023)](#references), with a concurrent community proposal by the user kaiokendev, extended RoPE models to longer contexts by squeezing positions back into the trained range ("position interpolation"). [Beltagy et al. (2020)](#references) (Longformer) and [Child et al. (2019)](#references) used local attention patterns, and [Jiang et al. (2023)](#references) (Mistral 7B) made a sliding window with a rolling cache part of a popular open model. [Liu et al. (2023)](#references) measured how well language models use what is in a long context.

## Why this matters

A model advertised with a 128,000-token context window raises three separate questions. Can the position mechanism represent position 100,000 at all, if training never went beyond 4,000? What does it cost: how many FLOPs for attention, and how many gigabytes for the KV cache of one conversation? And does the model use a fact placed at token 60,000 as well as one placed at token 100? The first question is about positional encodings, the second is arithmetic you can do from a configuration file, and the third is an empirical question that has a more careful answer than "yes, it has 128k context". This chapter gives you the tools for all three, using a tiny model you train yourself.

## Intuition

Attention without a causal mask treats its input as a set: swap two tokens and, without position information, the output for the other tokens does not change. A causal mask leaks some order, but not reliably, so position has to be injected. Early models added a vector to each token embedding (a fixed table, or a learned one). That ties the model to the positions it saw in training: a learned table has no row 5,000 if training stopped at 4,096.

RoPE injects position differently. Take a query vector and cut it into pairs of numbers. Treat each pair as a point in the plane and rotate it by an angle proportional to the token's position, with a different speed for each pair. Do the same to keys. When a query at position m meets a key at position n, the two rotations combine into one rotation by an angle proportional to m − n. The score then depends on the *distance* between the tokens, not on where they sit.

```mermaid
flowchart LR
    Q["query q at position m"] --> RQ["rotate each pair by m * theta_i"]
    K["key k at position n"] --> RK["rotate each pair by n * theta_i"]
    RQ --> D["dot product"]
    RK --> D
    D --> S["score depends on (m - n) and on q, k"]
```

Cost is the second problem. Attention compares every token with every earlier token, so its work grows with the square of the length, while the rest of the layer grows linearly. Two remedies are common. A *sliding window* lets each token look only at the last W tokens, which makes the work linear in length; deep stacks still pass information further than W, one window per layer. And during generation the model keeps the keys and values of all earlier tokens. This is the **KV cache**: each new token needs the keys and values of every earlier token at every layer, and they do not change once computed, so the model stores them instead of recomputing the whole prefix at each step. The cache grows with every token generated, and at long context it, not the weights, becomes the memory problem (covered in depth in [12.18](../18-inference-optimization/README.md)).

## The idea, precisely

### The cost of attention

For a sequence of n tokens and model width d, one Transformer block does, counting a multiply-add as two FLOPs:

```text
attention scores  Q Kᵀ        : 2 · n · n · d
weighted values   softmax · V : 2 · n · n · d          => 4 n² d  (all n² score entries counted)
projections       W_q W_k W_v W_o   : 4 · 2 n d²  = 8 n d²
feed-forward      d -> 4d -> d      : 2 · 2 n d · 4d = 16 n d²    => 24 n d² for the layers that do not look across tokens
```

The quadratic term overtakes the linear term when 4n²d = 24nd², that is at **n = 6d**. For d = 4096 that is n = 24,576 tokens. Below it, attention is a minor cost; far above it, attention dominates. A causal kernel can skip the upper triangle and halve the first number, which changes the crossover to 12d but not the shape.

There is a second cost, in memory. If the n × n score matrix of every head is stored, a layer needs `heads · n² · bytes`. For 32 heads and n = 32,768 in 16-bit numbers that is 64 GiB for one layer of one sequence. FlashAttention ([Dao et al. 2022](#references)) computes exactly the same result without ever storing that matrix, by processing blocks of scores and keeping running softmax statistics; its FLOPs are still quadratic, but its memory is linear.

### Sinusoidal, rotary and ALiBi positions

**Sinusoidal.** Vaswani et al. add a fixed vector to the input: `PE(p, 2i) = sin(p / 10000^(2i/d))` and `PE(p, 2i+1) = cos(p / 10000^(2i/d))`. Because sin a sin b + cos a cos b = cos(a − b), the dot product `PE(p) · PE(p+k) = Σ_i cos(k θ_i)` depends only on the offset k. But that dot product is a property of the raw vectors; after the learned projections W_q and W_k and the layers below, the relative structure is no longer guaranteed.

**RoPE.** Write a query as d/2 complex numbers z_i = q_{2i} + i·q_{2i+1}, and a key as w_i likewise. Rotating the pair by the angle p θ_i is multiplication by e^{i p θ_i}. With speeds `θ_i = b^(−2i/d)` and base b = 10,000 (as in the original paper), the score between a query at position m and a key at position n is

```text
score(m, n) = Σ_i Re[ (z_i e^{i m θ_i}) · conj(w_i e^{i n θ_i}) ]
            = Σ_i Re[ z_i conj(w_i) e^{i (m − n) θ_i} ]
```

The two absolute positions have disappeared; only m − n remains. The first pair rotates fastest (θ_0 = 1 radian per token, a full turn every 2π ≈ 6.28 tokens) and the last pair slowest. Fast pairs resolve small distances; slow pairs vary over thousands of tokens and act as a coarse ruler. Rotation does not change a vector's length, so RoPE adds no parameters and changes no norm. It is applied to q and k only, inside every attention layer, not to the token embedding.

**ALiBi.** Press et al. skip rotations. They add a bias `−s_h · (i − j)` to the score of query i and key j, with a fixed slope s_h for each head h, so that distant tokens are penalised linearly. The slopes for 8 heads are the geometric sequence 1/2, 1/4, ..., 1/256. With no learned or rotated position at all, nothing in the model refers to an absolute position, and the paper reports good behaviour on sequences longer than those seen in training.

### Why RoPE models fail beyond the trained length, and position interpolation

Suppose training used positions 0 to L−1. A pair with wavelength shorter than L has, during training, gone through many full turns: every phase has been seen with every partner. A pair with wavelength *longer* than L has only covered part of a turn. At position 3L it reaches angles never seen in training, and the network's response to that part of the circle was never fitted. This is a mechanism, not the only one: the model may also rely on the lower layers behaving in ways tied to the trained lengths. Whatever the cause, perplexity beyond the trained length typically rises sharply; we measure it below.

**Position interpolation (PI).** Instead of feeding positions up to L′ > L, feed p·(L/L′). Every angle then lies within the trained range, at the price of making neighbouring tokens look closer together: the model sees positions that are no longer integers, and distance 1 is now worth L/L′. Chen et al. found that a short fine-tune (on the order of a thousand steps at the longer length) recovers quality, and extended Llama models from 2,048 up to 32,768 tokens. Later methods change the base b or scale each frequency by its own factor (the "NTK-aware" scaling and YaRN, [Peng et al. 2023](#references)) so that fast pairs, which carry local information, are not squeezed.

### Sliding windows

Let each token attend only to the previous W tokens, itself included. The mask allows (i, j) when 0 ≤ i − j < W. Attention cost per layer becomes about `4 n W d` FLOPs, linear in n. Information still travels farther: layer 1 mixes in tokens up to W − 1 steps back; in layer 2 those tokens carry what *they* mixed in, so the reach is 2(W − 1), and after ℓ layers the reach is

```text
reach = ℓ · (W − 1)
```

The paper on Mistral 7B uses W = 4096 with 32 layers, a theoretical reach of about 131 thousand tokens. This is an upper limit on where information *can* come from, not a guarantee that a fact 100,000 tokens back survives 24 compressions; the Mistral authors present it as a theoretical attention span. In generation, only the last W keys and values of each layer are ever needed, so the KV cache is a ring buffer of fixed size, however long the text.

### KV-cache memory

For each token, each layer stores one key and one value vector for each *key-value head*:

```text
bytes = 2 (K and V) · layers · kv_heads · head_dim · tokens · batch · bytes_per_value
```

Models with grouped-query attention ([Ainslie et al. 2023](#references)) use fewer key-value heads than query heads: queries still have h heads, but a group of query heads shares one key-value head. This divides the cache by h / kv_heads and is one of the main reasons modern models can serve long contexts at all.

### "Lost in the middle"

[Liu et al. (2023)](#references) (published in TACL, 2024) tested language models on two tasks in which one piece of relevant information sits among distractors: multi-document question answering (the document with the answer is placed among others at a chosen position) and retrieving the value for a key from a long list of key-value pairs. For the models they tested at the time, accuracy was highest when the relevant information was at the very beginning or the very end of the input, and lower when it was in the middle, giving a U-shaped curve. Accuracy also fell as the input grew. Models with a longer advertised window were not clearly better at using the context than their shorter-window counterparts on these tasks.

What this shows is narrow: for those models, those tasks and those prompts, position of the evidence mattered. It does not show that every model has the same U shape, that the middle is "forgotten" by a particular mechanism, or that the effect has not been reduced in later models trained on long inputs. The paper's own practical advice is mild: place important information at the start or the end, and note that more retrieved documents do not always help. Measure your own model with your own task instead of assuming. The Build section has a small piece of arithmetic that shows why sharp retrieval gets harder as the context grows; it illustrates difficulty, not the U shape.

## Build it

The code is in [`src/long_context.py`](src/long_context.py): cost functions, the three positional encodings, masks, and a tiny rotary GPT (2 layers, d = 48, 4 heads) that works at any length because it has no position table.

### Step 1: where the FLOPs and the memory go

```python
import torch

torch.set_num_threads(1)                    # the book's numbers are reproduced single-threaded
from long_context import (RopeConfig, RopeGPT, alibi_bias, alibi_slopes, apply_rope, attention_flops, causal_mask,
                          crossover_length, dense_layer_flops, influence_by_distance, kv_cache_bytes, loss_by_position,
                          margin_for_weight, receptive_field, rope_frequencies, rope_wavelengths, score_matrix_bytes,
                          sinusoidal_encoding, softmax_weight_on_match, train_rope_gpt)

d = 4096
print(f"d_model = {d}: attention FLOPs equal the other matmuls at n = {crossover_length(d):,.0f} tokens")
print("      n   attention / other   attention with window 4096 / other   score matrix, 32 heads, fp16")
for n in [2_048, 8_192, 32_768, 131_072]:
    full = attention_flops(n, d) / dense_layer_flops(n, d)
    win = attention_flops(n, d, window=4096) / dense_layer_flops(n, d)
    print(f"{n:>7,}   {full:>17.2f}   {win:>34.2f}   {score_matrix_bytes(n, 32) / 2**30:>10.2f} GiB")
```

```text
d_model = 4096: attention FLOPs equal the other matmuls at n = 24,576 tokens
      n   attention / other   attention with window 4096 / other   score matrix, 32 heads, fp16
  2,048                0.08                                 0.08         0.25 GiB
  8,192                0.33                                 0.17         4.00 GiB
 32,768                1.33                                 0.17        64.00 GiB
131,072                5.33                                 0.17      1024.00 GiB
```

Doubling the length doubles the "other" cost but quadruples the attention cost, so the ratio doubles. With a window of 4096 the ratio stops growing once n passes the window and stays at 4096 / (6·4096) = 0.17: attention cost is then linear in n. The last column is why unfused attention is unusable at long length: 32 heads at 131,072 tokens would need 1,024 GiB for the scores of a single layer. Fused kernels never write them out.

### Step 2: RoPE, and the relative-position property

```python
torch.manual_seed(0)
q, k = torch.randn(8), torch.randn(8)
def score(m, n):
    qm = apply_rope(q[None, :], torch.tensor([float(m)]))[0]
    kn = apply_rope(k[None, :], torch.tensor([float(n)]))[0]
    return (qm @ kn).item()

print("same distance 3, different absolute positions:")
for m in [3, 10, 100, 1000]:
    print(f"  m={m:>4}, n={m - 3:>4}   score {score(m, m - 3):.6f}")
print("same positions swapped to distance -3:        ", f"{score(10, 13):.6f}")
print("no rotation (position 0 for both):            ", f"{(q @ k).item():.6f}")
x = torch.randn(5, 8)
r = apply_rope(x, torch.arange(5.0))
print("RoPE keeps vector lengths:", torch.allclose(x.norm(dim=-1), r.norm(dim=-1), atol=1e-6))
print("first pair turns once every", round(rope_wavelengths(8)[0].item(), 2), "tokens; the pair speeds are", [round(v, 4) for v in rope_frequencies(8).tolist()])
```

```text
same distance 3, different absolute positions:
  m=   3, n=   0   score 1.178293
  m=  10, n=   7   score 1.178293
  m= 100, n=  97   score 1.178293
  m=1000, n= 997   score 1.178293
same positions swapped to distance -3:         1.585057
no rotation (position 0 for both):             -0.526053
RoPE keeps vector lengths: True
first pair turns once every 6.28 tokens; the pair speeds are [1.0, 0.1, 0.01, 0.001]
```

The score depends on m − n and not on m or n separately, as derived above. Swapping the order gives a different score (distance −3 is not distance +3), so RoPE keeps direction information. The speeds fall geometrically, from 1 radian per token down to 0.001 radian per token for the four pairs of this 8-dimensional vector with base 10,000.

The same check for the other two schemes: sinusoidal vectors have a dot product that depends on the offset only, and ALiBi is a bias that is a function of the offset by construction.

```python
pe = sinusoidal_encoding(64, 16)
print("sinusoidal PE(p)·PE(p+5), for p = 0, 10, 40:", [round(float(pe[p] @ pe[p + 5]), 5) for p in (0, 10, 40)])
print("ALiBi slopes for 8 heads:", [round(float(s), 5) for s in alibi_slopes(8)])
b = alibi_bias(5, 8)
print("ALiBi bias of head 0, query 4, keys 0..4:", [round(float(v), 4) for v in b[0, 4]])
```

```text
sinusoidal PE(p)·PE(p+5), for p = 0, 10, 40: [6.13704, 6.13704, 6.13704]
ALiBi slopes for 8 heads: [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.01562, 0.00781, 0.00391]
ALiBi bias of head 0, query 4, keys 0..4: [-2.0, -1.5, -1.0, -0.5, -0.0]
```

### Step 3: what happens beyond the trained length

Train the tiny rotary GPT on the Shakespeare characters of [12.1](../01-language-modeling/README.md), with windows of 64 characters, then measure the loss at each position of 256-character windows. Positions 0 to 63 are inside the trained range, positions 64 to 255 are not.

```python
text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
data = torch.tensor([chars.index(c) for c in text])
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
V = len(chars)

torch.manual_seed(0)
base = RopeGPT(RopeConfig(V))
train_rope_gpt(base, train_data, context=64, steps=500)

def report(tag, model, length=256):
    lp = loss_by_position(model, val_data, length)
    print(f"{tag:<34}  positions 0-63: {lp[:64].mean():.3f}   64-127: {lp[64:128].mean():.3f}   128-255: {lp[128:].mean():.3f}")

report("trained on 64, evaluated as is", base)
print("wavelengths of the 6 rotating pairs of one head (d_head = 12):", [round(v, 1) for v in rope_wavelengths(12).tolist()])
```

```text
trained on 64, evaluated as is      positions 0-63: 1.851   64-127: 3.001   128-255: 3.585
wavelengths of the 6 rotating pairs of one head (d_head = 12): [6.3, 29.2, 135.4, 628.3, 2916.4, 13536.7]
```

Inside the trained range the loss is 1.85 nats per character. Beyond it, the loss climbs to 3.0 and then 3.6, far worse than anywhere inside the range. Look at the wavelengths: the last four pairs have wavelengths of 135, 628, 2,916 and 13,537 positions, all above the trained length of 64. Over 64 positions they covered only part of one turn, so beyond position 64 they reach angles never seen in training. In this tiny model that is a plausible reason for the jump, and the numbers are consistent with it; we have not proved it by ablation.

### Step 4: position interpolation, with and without fine-tuning

Evaluate the same model with positions squeezed by 64/256 = 0.25, so that position 255 is presented as 63.75. Then fine-tune it for 100 steps on windows of 256 with the squeezed positions, and compare with fine-tuning for 100 steps on the longer windows *without* squeezing.

```python
import copy
interp = copy.deepcopy(base)
interp.pos_scale = 64 / 256
report("PI scale 0.25, no fine-tuning", interp)
train_rope_gpt(interp, train_data, context=256, steps=100, batch_size=8, lr=1e-3, seed=1)
report("PI scale 0.25, 100 steps at 256", interp)

extrap = copy.deepcopy(base)
train_rope_gpt(extrap, train_data, context=256, steps=100, batch_size=8, lr=1e-3, seed=1)
report("no scaling, 100 steps at 256", extrap)
```

```text
PI scale 0.25, no fine-tuning       positions 0-63: 2.862   64-127: 2.895   128-255: 2.894
PI scale 0.25, 100 steps at 256     positions 0-63: 1.940   64-127: 1.968   128-255: 1.996
no scaling, 100 steps at 256        positions 0-63: 1.871   64-127: 2.024   128-255: 2.192
```

Three things are visible. First, squeezing the positions without any training removes the blow-up (about 2.9 everywhere instead of 3.0 to 3.6) but hurts the positions the model handled well (1.85 became 2.86): neighbouring characters now look a quarter as far apart, and this model never learned that. Second, 100 steps of fine-tuning recover most of it: the loss is about 1.94 to 2.00 across all 256 positions, flat in position. Third, the same 100 steps without squeezing also help, but the loss still rises with position (1.87, 2.02, 2.19). This is one seed on a model with 6 rotation pairs, so read it as an illustration of the method and its direction, not a measurement of its size; Chen et al. report the effect on Llama models of 7B to 65B parameters. Squeezing every frequency by the same factor is also crude: the fast pairs, which tell neighbours apart, are shrunk along with the slow ones, which is what the NTK-aware and YaRN refinements try to avoid.

### Step 5: sliding windows, cost and reach

First the mask. Then a direct measurement of reach: for a model with window W and ℓ layers, how far back does the *gradient* of the last output reach in the input? A distance with exactly zero influence cannot matter.

```python
print(causal_mask(6, window=3).int())
W, n_layers = 4, 2
torch.manual_seed(0)
tiny = RopeGPT(RopeConfig(V, n_layers=n_layers, window=W))
infl = influence_by_distance(tiny, seq_len=16)
nonzero = [j for j, v in enumerate(infl.tolist()) if v > 0]
print("distances with non-zero influence:", nonzero, " predicted reach:", receptive_field(W, n_layers))
print("Mistral 7B: window 4096, 32 layers -> reach", f"{receptive_field(4096, 32):,}")
```

```text
tensor([[1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1]], dtype=torch.int32)
distances with non-zero influence: [0, 1, 2, 3, 4, 5, 6]  predicted reach: 6
Mistral 7B: window 4096, 32 layers -> reach 131,040
```

The influence is exactly zero beyond ℓ(W − 1) = 6 tokens, as derived. Now train a model with a window of 16 characters instead of full attention and evaluate it at lengths it was not trained on:

```python
torch.manual_seed(0)
windowed = RopeGPT(RopeConfig(V, window=16))
train_rope_gpt(windowed, train_data, context=64, steps=500)
report("window 16, trained on 64", windowed)
print("attention FLOPs at n = 256, d = 48 per layer: full", f"{attention_flops(256, 48):,.0f}", " window 16:", f"{attention_flops(256, 48, 16):,.0f}")
```

```text
window 16, trained on 64            positions 0-63: 1.817   64-127: 1.859   128-255: 1.888
attention FLOPs at n = 256, d = 48 per layer: full 12,582,912  window 16: 786,432
```

The windowed model's loss rises only slightly with position (1.82 at positions 0 to 63, 1.86 at 64 to 127, 1.89 at 128 to 255) because every token only ever sees its 16 nearest predecessors, so a longer text creates no distance the model has not seen: every relative distance in the score is below 16, whatever the position. The price is that it cannot use anything further than the reach, which is why character-level text with a short window is a fair test here but a long-document question is not.

### Step 5b: sparse attention patterns

A window is one way to drop most of the n × n score matrix. The Sparse Transformer ([Child et al. 2019](#references)) showed two others that keep long-range paths while using about n√n pairs. Both are causal, and both use a stride l, usually about √n:

- **Strided:** position i attends to the previous l positions (a local band) and to every l-th position further back (i − l, i − 2l, ...). The strided keys act like a coarse summary of the far past.
- **Fixed:** the text is cut into blocks of l positions. Position i attends to its own block (up to i) and to the last c positions of every earlier block, the "summary columns" that carry a block's information forward.

In the paper the two parts are usually split between heads or layers; we take their union in a single mask. The masks are in [`src/sparse_attention_masks.py`](src/sparse_attention_masks.py). Counting the attended pairs for the strided mask: query i has min(i + 1, l) local keys and ⌊i / l⌋ strided ones, so the total is Σ_i [min(i + 1, l) + ⌊i / l⌋], about n·l + n²/(2l). With l = √n that is about 1.5 n√n, against n(n + 1)/2 for dense attention.

```python
import math
from sparse_attention_masks import (banded_mask, dense_mask, fixed_mask, masked_reference, reach_of_last_token,
                                    sdpa_with_mask, strided_mask, strided_pairs_formula)

print(strided_mask(8, 3).int())
print("     n  stride    strided pairs     dense pairs   strided / n^1.5   strided / dense")
for n in [64, 256, 1024, 4096]:
    l = int(math.sqrt(n))
    pairs = strided_pairs_formula(n, l)
    assert n > 1024 or pairs == int(strided_mask(n, l).sum())      # formula against the mask itself
    print(f"{n:6d} {l:7d} {pairs:16,d} {n * (n + 1) // 2:15,d} {pairs / n ** 1.5:17.3f} {pairs / (n * (n + 1) // 2):17.3f}")
```

```text
tensor([[1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
     n  stride    strided pairs     dense pairs   strided / n^1.5   strided / dense
    64       8              708           2,080             1.383             0.340
   256      16            5,896          32,896             1.439             0.179
  1024      32           48,144         524,800             1.469             0.092
  4096      64          389,152       8,390,656             1.484             0.046
```

The pair count divided by n^1.5 settles near 1.5, so the cost grows as n√n: at n = 4,096 the strided mask keeps about 5% of the dense pairs, and the share keeps shrinking as n grows. A sparse mask is only worth it if information can still travel: a token must be able to depend on distant tokens through the stack of layers. Measure the **reach** of the last position, by walking down the layers and asking which positions it can depend on:

```python
n, l = 256, 16
stacks = {
    "1 strided layer": [strided_mask(n, l)],
    "2 strided layers": [strided_mask(n, l)] * 2,
    "4 banded layers (window 16)": [banded_mask(n, l)] * 4,
    "2 fixed layers": [fixed_mask(n, l)] * 2,
    "banded + dense (alternating, GPT-3 style)": [banded_mask(n, l), dense_mask(n)],
    "dense + banded": [dense_mask(n), banded_mask(n, l)],
}
for name, masks in stacks.items():
    print(f"{name:44s} last token depends on {reach_of_last_token(masks):3d} of {n} positions")
```

```text
1 strided layer                              last token depends on  31 of 256 positions
2 strided layers                             last token depends on 256 of 256 positions
4 banded layers (window 16)                  last token depends on  61 of 256 positions
2 fixed layers                               last token depends on 256 of 256 positions
banded + dense (alternating, GPT-3 style)    last token depends on 256 of 256 positions
dense + banded                               last token depends on 256 of 256 positions
```

One strided layer reaches only 31 positions (the band of 16 plus 15 strided positions), yet two strided layers reach everything: any distance d factors as a·l + b with b < l, so one hop of the stride followed by a short local hop lands on it. Banded layers reach only L(W − 1) + 1 positions after L layers, as derived above. A single dense layer anywhere in the stack gives full reach, because that layer can look at everything and every position can look at itself. GPT-3 ([Brown et al. 2020](#references)) alternates dense layers with locally banded sparse layers for this reason, trading some of the cost saving for full reach. The sparse masks go straight into PyTorch's attention, and agree with an explicit masked softmax:

```python
torch.manual_seed(0)
q, k, v = (torch.randn(1, 2, 64, 16) for _ in range(3))
for name, m in [("strided", strided_mask(64, 8)), ("fixed", fixed_mask(64, 8)), ("banded", banded_mask(64, 8))]:
    err = (sdpa_with_mask(q, k, v, m) - masked_reference(q, k, v, m)).abs().max().item()
    print(f"{name:8s} {int(m.sum()):5d} of {64 * 65 // 2} pairs kept; max difference to the reference {err:.1e}")
```

```text
strided    708 of 2080 pairs kept; max difference to the reference 4.8e-07
fixed      512 of 2080 pairs kept; max difference to the reference 2.4e-07
banded     484 of 2080 pairs kept; max difference to the reference 2.4e-07
```

Writing the mask as a dense boolean matrix does not save any compute: it only defines the pattern. The savings need a kernel that computes only the kept blocks, as the Sparse Transformer's block-sparse kernels and later libraries do; the mask here is how you define and test the pattern.

### Step 6: KV-cache arithmetic for real configurations

The configurations are the published ones: Llama 2 7B (32 layers, 32 key-value heads, head dimension 128), Llama 2 70B (80 layers, 8 key-value heads) and Mistral 7B (32 layers, 8 key-value heads), with 16-bit values ([Touvron et al. 2023](#references); [Jiang et al. 2023](#references)).

```python
models = {"Llama 2 7B (32 KV heads)": (32, 32, 128), "Llama 2 70B (8 KV heads)": (80, 8, 128), "Mistral 7B (8 KV heads)": (32, 8, 128)}
print(f"{'model':<26}{'per token':>12}{'4,096 tokens':>14}{'32,768':>10}{'131,072':>10}")
for name, (L, kv, hd) in models.items():
    per_tok = kv_cache_bytes(L, kv, hd, 1)
    row = "".join(f"{kv_cache_bytes(L, kv, hd, n) / 2**30:>{w}.2f}" for n, w in [(4096, 14), (32768, 10), (131072, 10)])
    print(f"{name:<26}{per_tok / 1024:>9.0f} KiB{row}")
print("Mistral 7B rolling buffer, window 4096:", round(kv_cache_bytes(32, 8, 128, 4096) / 2**30, 2), "GiB per sequence, at any text length")
print("Llama 2 70B shape, 16 sequences of 32,768 tokens:", round(kv_cache_bytes(80, 8, 128, 32768, batch=16) / 2**30, 1), "GiB")
```

```text
model                        per token  4,096 tokens    32,768   131,072
Llama 2 7B (32 KV heads)        512 KiB          2.00     16.00     64.00
Llama 2 70B (8 KV heads)        320 KiB          1.25     10.00     40.00
Mistral 7B (8 KV heads)         128 KiB          0.50      4.00     16.00
Mistral 7B rolling buffer, window 4096: 0.5 GiB per sequence, at any text length
Llama 2 70B shape, 16 sequences of 32,768 tokens: 160.0 GiB
```

Values in GiB (2³⁰ bytes) for one sequence. Llama 2 7B has no grouping, so its cache is four times that of an 8-head model of the same depth and width: 512 KiB per token, 2 GiB for a 4,096-token conversation. The 70B model, with 80 layers but only 8 key-value heads, needs 320 KiB per token, less than the 7B model's 512 KiB although it is ten times larger. At 131,072 tokens an architecture shaped like Llama 2 70B would need 40 GiB for the cache of one sequence, and 16 sequences of 32k would need 160 GiB: more than the weights in 8-bit precision (about 70 GB), and more than one 80 GB accelerator holds. This is why long-context serving is limited by memory and why quantizing the cache, sharing key-value heads and windowing are all used.

### Step 7: why long contexts make sharp retrieval harder

One query, one key that matches it, and n − 1 distractors whose scores are all equal. The softmax weight on the match is e^Δ / (e^Δ + n − 1) when the match's score is Δ above the rest.

```python
print("margin needed to put weight 0.5 on the single matching key:")
for n in [10, 100, 1_000, 10_000, 100_000]:
    print(f"  n = {n:>7,}   margin {margin_for_weight(0.5, n):.2f}   (weight with margin 5: {softmax_weight_on_match(5, n):.3f})")
```

```text
margin needed to put weight 0.5 on the single matching key:
  n =      10   margin 2.20   (weight with margin 5: 0.943)
  n =     100   margin 4.60   (weight with margin 5: 0.600)
  n =   1,000   margin 6.91   (weight with margin 5: 0.129)
  n =  10,000   margin 9.21   (weight with margin 5: 0.015)
  n = 100,000   margin 11.51   (weight with margin 5: 0.001)
```

The margin must grow like ln n to keep the same weight: from 2.2 at 10 keys to 11.5 at 100,000 (a fixed margin of 5 gives 0.94 weight at 10 keys and 0.001 at 100,000). Real distractors are not equal, and models can build large margins with learned sharp heads, so this is an illustration of a scaling pressure, not a model of the "lost in the middle" curve. The measured U shape depends on the models and the data; here we only see that retrieval among more candidates asks more of the scores.

### Step 8: faster attention: tiling with an online softmax, and linear attention

FlashAttention's trick is exact. Process the keys in blocks; for each query row keep the running maximum m, the running normaliser l = Σ exp(s − m) and the running weighted sum of values. When a new block raises the maximum, the old sums are multiplied by exp(m_old − m_new) and everything stays consistent. The n × n matrix never exists: only an n × block piece does. `tiled_attention` in [`src/fast_attention.py`](src/fast_attention.py) does this in plain torch (a real kernel does the same arithmetic in fast on-chip memory, which is where the speed comes from).

```python
from fast_attention import (flops_linear, flops_softmax, linear_attention, linear_attention_recurrent,
                            make_linear_gpt, tiled_attention)

torch.manual_seed(0)
q, k, v = (torch.randn(2, 4, 256, 32) * 3 for _ in range(3))        # large scores on purpose
for causal in (False, True):
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    for block in (16, 64):
        out, peak = tiled_attention(q, k, v, block, causal, return_stats=True)
        print(f"causal={causal!s:<5} block={block:>2}  max |tiled - sdpa| = {(out - ref).abs().max():.1e}   largest score piece {peak:,} of {256 * 256:,} entries")
```

Expected output:

```text
causal=False block=16  max |tiled - sdpa| = 1.1e-05   largest score piece 4,096 of 65,536 entries
causal=False block=64  max |tiled - sdpa| = 1.2e-05   largest score piece 16,384 of 65,536 entries
causal=True  block=16  max |tiled - sdpa| = 1.1e-05   largest score piece 4,096 of 65,536 entries
causal=True  block=64  max |tiled - sdpa| = 1.1e-05   largest score piece 16,384 of 65,536 entries
```

The result is equal to PyTorch's fused attention to rounding error, for both masks, while the largest score piece held at once is a fraction of the full matrix. Cost in FLOPs is unchanged (still quadratic); what changes is memory traffic and storage, which is why FlashAttention is faster in practice.

Linear attention changes the arithmetic instead. Replace exp(q·k) by a product of positive feature maps, φ(q)·φ(k) with φ(x) = elu(x) + 1. Then Σ_j φ(q)·φ(k_j) v_j = φ(q)(Σ_j φ(k_j) v_jᵀ): the sum in brackets is a d × d matrix that does not depend on the query, so the cost is about 4nd² instead of 4n²d. In the causal case the bracket becomes a prefix sum S_t = S_{t−1} + φ(k_t) v_tᵀ, so the layer is a recurrence with a fixed-size state, like an RNN at inference time.

```python
torch.manual_seed(0)
q, k, v = (torch.randn(1, 2, 64, 8, dtype=torch.float64) for _ in range(3))
par = linear_attention(q, k, v, causal=True)
rec = linear_attention_recurrent(q, k, v)
print("parallel form vs recurrence, max difference:", f"{(par - rec).abs().max():.1e}")
print("n where linear attention becomes cheaper than softmax (d = 64):", next(n for n in range(1, 10_000) if flops_linear(n, 64) < flops_softmax(n, 64)))
```

Expected output:

```text
parallel form vs recurrence, max difference: 4.4e-16
n where linear attention becomes cheaper than softmax (d = 64): 65
```

The recurrence and the parallel form agree to rounding error, so one set of weights can be trained in parallel and run token by token with a state of d × d numbers. Linear attention is cheaper once n > d (here 65); below that, the d² term costs more.

How much quality is lost? Swap the softmax of the Step 3 model for the causal linear rule (same weights layout, same rotary positions) and train it identically:

```python
torch.manual_seed(0)
lin = make_linear_gpt(RopeConfig(V))
train_rope_gpt(lin, train_data, context=64, steps=500)
report("softmax, trained on 64", base)
report("linear attention, trained on 64", lin)
```

Expected output:

```text
softmax, trained on 64              positions 0-63: 1.851   64-127: 3.001   128-255: 3.585
linear attention, trained on 64     positions 0-63: 2.286   64-127: 2.495   128-255: 2.588
```

Inside the trained range the linear model is clearly worse (2.29 against 1.85 nats per character): a positive-feature average cannot make the sharp, selective lookups that softmax can (Step 7 is the same pressure seen from the other side). Beyond the trained range its loss grows by only 0.3 nats instead of 1.7. This is one seed and one small model; read it as "cheaper and gentler, but less accurate", which matches why production models keep softmax attention (with FlashAttention-style kernels) and use linear or state-space layers only in part of the stack.

### Step 9: a needle-in-a-haystack harness

Claims about a context length ("supports 128k tokens") are tested with a *needle in a haystack*: hide one fact at a chosen depth in filler text of a chosen length, ask for it, and record whether the model finds it, for every depth and length. The harness is model-agnostic; here the "model" is the one-head retrieval reader of Step 7, in [`src/niah_kv.py`](src/niah_kv.py). The context holds n (key, value) pairs of random unit keys; the query is the needle's key; scores are `beta * cosine` and the reader answers with the value that gets the most attention weight. We run two readers on a grid of 5 depths and 4 lengths, 20 seeded trials per cell: a *neutral* reader, and one with a U-shaped position bonus that favours the two ends, as if the model attended most to the start and the end.

```python
from niah_kv import niah_grid

lengths, depths = [100, 1000, 5000, 20000], [0.0, 0.25, 0.5, 0.75, 1.0]
for name, bonus in [("neutral reader", 0.0), ("ends-favouring reader", 2.0)]:
    grid = niah_grid(lengths, depths, beta=7.0, edge_bonus=bonus, trials=20)
    print(name, "(rows: depth, columns: context length)")
    print("depth   " + "".join(f"{L:>8,}" for L in lengths))
    for d, row in zip(depths, grid):
        print(f"{d:5.2f}   " + "".join(f"{v:8.2f}" for v in row))
```

```text
neutral reader (rows: depth, columns: context length)
depth        100   1,000   5,000  20,000
 0.00       1.00    1.00    1.00    0.00
 0.25       1.00    1.00    1.00    0.00
 0.50       1.00    1.00    1.00    0.00
 0.75       1.00    1.00    1.00    0.00
 1.00       1.00    1.00    1.00    0.00
ends-favouring reader (rows: depth, columns: context length)
depth        100   1,000   5,000  20,000
 0.00       1.00    1.00    1.00    1.00
 0.25       1.00    1.00    0.50    0.00
 0.50       1.00    0.95    0.00    0.00
 0.75       1.00    1.00    0.30    0.00
 1.00       1.00    1.00    1.00    1.00
```

The neutral reader's failure depends only on length: the score margin of 7 beats the distractors up to a few thousand keys and fails at 20,000 at every depth, as Step 7's ln n rule predicts (ln 20,000 is about 9.9). The second grid shows what a depth effect looks like: the first and last rows survive because the position bonus lifts those keys, while the middle rows fail first. The two grids have different shapes, which is the harness's job: a single average over cells would hide the difference. Real harnesses insert a sentence into prose and score the model's answer. Needle tests are easy to pass by design (one fact, an exact match), so a good result shows a floor, not general long-context ability; harder variants hide several needles or require combining them.

### Step 10: designing the KV cache smaller

Step 6 showed that the cache grows with context length and dominates memory at long lengths. Besides fewer key-value heads and a sliding window, two layout choices cut it further, and both are one line of arithmetic. In *cross-layer sharing* (Brandon et al. 2024), every group of `s` consecutive layers reuses one layer's keys and values, so only ceil(L / s) layers store a cache. In *local/global interleaving*, used in some open models and in published serving reports, only every g-th layer attends to the whole context and the rest attend to a window of w tokens, so their cache stops growing after w tokens.

```python
from long_context import kv_cache_bytes
from niah_kv import kv_cache_interleaved, kv_cache_shared

GiB = 2 ** 30
L, kv, hd, seq = 80, 8, 128, 131_072  # the Llama 2 70B shape of Step 6
print(f"baseline                          {kv_cache_bytes(L, kv, hd, seq) / GiB:6.2f} GiB")
print(f"share every 2 layers              {kv_cache_shared(L, kv, hd, seq, share_every=2) / GiB:6.2f} GiB")
print(f"share every 4 layers              {kv_cache_shared(L, kv, hd, seq, share_every=4) / GiB:6.2f} GiB")
for g in (2, 6):
    c = kv_cache_interleaved(L, kv, hd, seq, window=4096, global_every=g)
    print(f"1 global layer per {g}, window 4096 {c / GiB:6.2f} GiB   ({c / kv_cache_bytes(L, kv, hd, seq):.1%} of baseline)")
```

```text
baseline                           40.00 GiB
share every 2 layers               20.00 GiB
share every 4 layers               10.00 GiB
1 global layer per 2, window 4096  20.62 GiB   (51.6% of baseline)
1 global layer per 6, window 4096   7.55 GiB   (18.9% of baseline)
```

Sharing divides the cache by s. Interleaving saves more as the context grows, because the local layers stop growing: at 131,072 tokens with one global layer in six, the cache is about a fifth of the baseline. What you give up differs. Sharing removes the per-layer freedom to look at different things; local layers cannot see beyond w tokens, so a fact outside the window must travel through a global layer. Both change training, not just serving, so they are choices made when a model is designed, unlike the cache quantization of [12.18](../18-inference-optimization/README.md), which can be applied to a trained model.

## Use it

Hugging Face `transformers` implements RoPE scaling as a configuration option. The names change between versions (as of 2026, check the documentation of your version), so this is a sketch and does not run here:

```python
# no-run
from transformers import AutoConfig, AutoModelForCausalLM

cfg = AutoConfig.from_pretrained("meta-llama/Llama-2-7b-hf")      # downloads a configuration; needs access
cfg.rope_scaling = {"type": "linear", "factor": 4.0}               # position interpolation: positions divided by 4
cfg.max_position_embeddings = 4 * 4096
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf", config=cfg)
# fine-tune briefly on long documents; without it quality drops, as in Step 4.
```

PyTorch's `torch.nn.functional.scaled_dot_product_attention` dispatches to fused (FlashAttention-style) kernels where available, and accepts a boolean mask such as the sliding-window mask of this chapter. Compare our manual RoPE with the standard half-split formulation used by many libraries, which pairs element i with element i + d/2 instead of the neighbour 2i + 1. The two are the same rotation with the coordinates permuted, so a model trained with one convention cannot load weights from the other without permuting `W_q` and `W_k`:

```python
def apply_rope_halves(x, positions, base=10000.0):
    d = x.shape[-1]
    theta = rope_frequencies(d, base).to(x.dtype)
    ang = positions.to(x.dtype)[:, None] * theta[None, :]
    cos, sin = torch.cos(ang), torch.sin(ang)
    a, b = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)

x = torch.randn(7, 8)
pos = torch.arange(7.0)
perm = torch.cat([torch.arange(0, 8, 2), torch.arange(1, 8, 2)])        # neighbours-in-pairs order -> halves order
print("same rotation after permuting coordinates:", torch.allclose(apply_rope(x, pos)[:, perm], apply_rope_halves(x[:, perm], pos), atol=1e-6))
```

```text
same rotation after permuting coordinates: True
```

## Common mistakes

- **Reading the advertised context window as the usable one.** A model can accept 128k tokens and still use the middle of them poorly ([Liu et al. 2023](#references)). Test retrieval at several depths on your own data.
- **Forgetting that cache size scales with the key-value heads, not the query heads.** Using the number of attention heads in the formula overestimates the cache of a grouped-query model by h / kv_heads (a factor of 8 for Llama 2 70B, which has 64 query heads and 8 key-value heads).
- **Interpolating positions and not fine-tuning.** Step 4: squeezing without training removes the blow-up but costs quality at short range.
- **Counting the sliding-window reach as perfect memory.** ℓ(W − 1) is where information can come from, after passing through ℓ layers of compression; it is not a guarantee of recall.
- **Mixing RoPE conventions.** Pairing neighbours (2i, 2i+1) and pairing halves (i, i + d/2) are different layouts of the same rotation; loading weights across them without permuting breaks the model silently.
- **Applying RoPE to values or to the embeddings.** Only queries and keys are rotated, so that the rotation shows up in the dot product.
- **Assuming attention dominates the cost at every length.** Below n = 6d the matrix products that do not look across tokens cost more (attention is a quarter of them at n = 1.5d); the quadratic term takes over only at long length.

## Summary

- Attention compares all token pairs: about 4n²d FLOPs per layer against 24nd² for the rest of the block, equal at n = 6d. Unfused attention also stores heads·n² scores; FlashAttention avoids that without changing the result, by tiling with an online softmax (running max and normaliser, Step 8). Linear attention replaces the softmax by feature maps, costs 4nd² and runs as a recurrence, at a loss in accuracy.
- RoPE rotates pairs of coordinates of q and k by angle p·θ_i with θ_i = b^(−2i/d); the score depends on the distance m − n only. Sinusoidal vectors have this property for their raw dot product, and ALiBi has it by construction.
- A RoPE model degrades beyond its trained length, most likely because slow pairs reach unseen angles; position interpolation divides positions by L′/L to stay in range, and a short fine-tune restores quality.
- A window of W tokens makes attention cost linear in n and gives reach ℓ(W − 1) after ℓ layers; the KV cache becomes a fixed-size ring buffer.
- KV cache bytes = 2 · layers · kv_heads · head_dim · tokens · batch · bytes. Grouped-query attention divides it by h / kv_heads.
- "Lost in the middle" is a measured effect for particular models and tasks in 2023: accuracy was highest for evidence at the start or end of the input. Do not generalise it without testing your own model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2021). RoFormer: enhanced Transformer with rotary position embedding. https://arxiv.org/abs/2104.09864
- Press, O., Smith, N. A., Lewis, M. (2022). Train short, test long: attention with linear biases enables input length extrapolation. *ICLR 2022*. https://arxiv.org/abs/2108.12409
- Chen, S., Wong, S., Chen, L., Tian, Y. (2023). Extending context window of large language models via positional interpolation. https://arxiv.org/abs/2306.15595
- Peng, B., Quesnelle, J., Fan, H., Shippole, E. (2023). YaRN: efficient context window extension of large language models. https://arxiv.org/abs/2309.00071
- Child, R., Gray, S., Radford, A., Sutskever, I. (2019). Generating long sequences with sparse Transformers. https://arxiv.org/abs/1904.10509
- Beltagy, I., Peters, M. E., Cohan, A. (2020). Longformer: the long-document Transformer. https://arxiv.org/abs/2004.05150
- Jiang, A. Q., et al. (2023). Mistral 7B. https://arxiv.org/abs/2310.06825
- Touvron, H., et al. (2023). Llama 2: open foundation and fine-tuned chat models. https://arxiv.org/abs/2307.09288
- Ainslie, J., et al. (2023). GQA: training generalized multi-query Transformer models from multi-head checkpoints. *EMNLP 2023*. https://arxiv.org/abs/2305.13245
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. (2022). FlashAttention: fast and memory-efficient exact attention with IO-awareness. *NeurIPS 2022*. https://arxiv.org/abs/2205.14135
- Katharopoulos, A., Vyas, A., Pappas, N., Fleuret, F. (2020). Transformers are RNNs: fast autoregressive Transformers with linear attention. *ICML 2020*. https://arxiv.org/abs/2006.16236
- Milakov, M., Gimelshein, N. (2018). Online normalizer calculation for softmax. https://arxiv.org/abs/1805.02867
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 17, "Speeding Up Transformers" (FlashAttention, linear attention).
- Liu, N. F., et al. (2024). Lost in the middle: how language models use long contexts. *Transactions of the Association for Computational Linguistics*, 12, 157-173. https://arxiv.org/abs/2307.03172
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly.
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning.
- Brown, T. B. et al. (2020). Language models are few-shot learners. *NeurIPS 2020*. https://arxiv.org/abs/2005.14165
- Brandon, W., Mishra, M., Nrusimha, A., Panda, R., Ragan-Kelley, J. (2024). Reducing transformer key-value cache size with cross-layer attention. https://arxiv.org/abs/2405.12981
- Gemma Team (2024). Gemma 2: improving open language models at a practical size. https://arxiv.org/abs/2408.00118 (alternating local and global attention layers)
- Kamradt, G. (2023). Needle in a haystack: pressure testing LLMs. https://github.com/gkamradt/LLMTest_NeedleInAHaystack
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2 (context length and context efficiency, redesigning attention).
