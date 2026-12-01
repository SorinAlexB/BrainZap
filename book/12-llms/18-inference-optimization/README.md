# 12.18 Inference: KV cache, quantization, speculative decoding

> Track: **Core** · Time: ~75 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [12.11 Decoding and sampling](../11-decoding-and-sampling/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: add a KV cache to a GPT and prove it gives the same logits, estimate a model's KV-cache memory and its decoding speed limit from its config, quantize weights to int8 and int4 and measure the cost in loss, and implement speculative decoding that provably samples from the target model's distribution.

**Origin.** Caching the keys and values of earlier positions is standard practice in autoregressive Transformer decoding; Shazeer (2019) showed that reading this cache from memory dominates decoding cost and proposed multi-query attention to shrink it, and Pope et al. (2023) analysed inference cost at scale. Speculative decoding was introduced independently by Leviathan, Kalman and Matias (2023) and by Chen et al. (2023) at DeepMind. Dettmers et al. (2022, LLM.int8()) made 8-bit inference of large LLMs practical ([references](#references)).

## Why this matters

Training happens once; inference happens every time a user sends a message. Most of an LLM product's compute bill, and all of its latency, is inference. A naive generation loop (re-running the model on the whole text for every new token, as in [12.7](../07-gpt-from-scratch/README.md)) does quadratic work, runs out of memory at long contexts, and leaves a GPU almost idle while it waits for weights to arrive from memory. The three techniques here are in every serious serving stack (vLLM, TensorRT-LLM, llama.cpp, the hosted APIs): knowing what each one does, and what it costs, lets you read a serving config, size the hardware, and pick a quantized model without guessing.

## Intuition

Generating text has two phases.

1. **Prefill.** The prompt is known, so all its positions go through the model in one parallel pass, like training. This is compute-heavy and efficient.
2. **Decode.** Tokens come one at a time, because each depends on the previous one. Every step needs all the weights but does little arithmetic with each: at batch size 1, each weight is used for one multiply and one add per token.

The second phase is the slow one, and it is slow for a surprising reason: not arithmetic but **memory traffic**. Each new token reads every weight from memory once. A 7-billion-parameter model in 16-bit floats is 14 GB; an NVIDIA A100 GPU reads memory at roughly 2 TB/s, so one token costs at least 14 / 2000 s = 7 ms, a ceiling of about 140 tokens per second, while its arithmetic units (about 312 trillion 16-bit operations per second) sit mostly idle. Each of the three techniques attacks this:

| technique | what it removes | what it costs |
| --- | --- | --- |
| KV cache | recomputing keys and values of the whole prefix at every step | memory that grows with context length × batch |
| quantization | bytes per weight (16 bits to 8 or 4) | a small, measurable loss of accuracy |
| speculative decoding | one full model pass per token | a draft model; gains depend on how often it agrees |

```mermaid
flowchart LR
    P["prompt"] --> PF["prefill: one parallel pass, fills the KV cache"]
    PF --> D["decode step: 1 new token in, read cache, append its K and V"]
    D --> D
    D --> O["output"]
```

## The idea, precisely

Notation follows [12.7](../07-gpt-from-scratch/README.md): n_layers layers, width d, h heads of width d_h = d / h, vocabulary V, N parameters.

**KV cache.** In causal attention, the output at position t is Σ_{j ≤ t} softmax_j(q_t · k_j / √d_h) v_j. The keys k_j and values v_j of earlier positions depend only on tokens ≤ j, and the causal mask means they never change when later tokens arrive. So store them: at step t compute q_t, k_t, v_t for the new token only, append k_t, v_t to the cache, and attend over the cache. The logits are mathematically identical to recomputing everything.

Work for generating n tokens after a prompt of length P:

```text
without cache:  Σ_{t = P}^{P + n − 1} t  ≈ nP + n²/2   token positions through the network
with cache:     P + (n − 1)                           (prefill once, then one position per step)
```

Attention itself still reads all t cached keys at step t, so its cost per step grows with t, but everything else (the projections and the MLPs, about 2N operations per token) is paid once per token.

The cache's size, with n_kv key-value heads (n_kv = h for standard attention), sequence length T, batch B, and b bytes per number:

```text
KV bytes = 2 · n_layers · n_kv · d_h · T · B · b          (the 2 is keys and values)
```

For Llama 2 7B (32 layers, 32 heads of width 128, context 4,096, Touvron et al. 2023) in 16-bit, that is 512 KiB per token and 2 GiB for one full-length sequence, so a batch of 8 needs 16 GiB, more than the 13.5 GB of weights. **Multi-query attention** (MQA, Shazeer 2019) shares one key-value head across all query heads; **grouped-query attention** (GQA, Ainslie et al. 2023) shares each among a group. Llama 2 70B uses GQA with 8 KV heads for 64 query heads, so its cache per token (80 layers: 320 KiB) is smaller than the 7B model's despite being 10 times larger. Serving systems also manage the cache in fixed-size blocks like virtual-memory pages (**PagedAttention**, Kwon et al. 2023, the core of vLLM) and schedule the batch one decode step at a time, so a finished sequence leaves and a waiting request joins immediately (iteration-level scheduling, Yu et al. 2022, now usually called **continuous batching**).

**Quantization.** Store each weight as a small integer plus a shared floating-point scale. Symmetric absmax quantization to b bits, with q_max = 2^(b−1) − 1 (127 for int8, 7 for int4):

```text
s = max |w| / q_max                 one scale per tensor, or one per row ("per channel")
code = clamp(round(w / s), −q_max, q_max)
ŵ = code · s                        so |w − ŵ| ≤ s / 2 for every weight
```

The error bound s / 2 depends on the *largest* weight in the group. One outlier inflates s for everyone, and small weights round to 0; per-channel scales confine the damage to one row. Smaller groups (for example 128 weights per scale, common for 4-bit formats) shrink errors further at the cost of storing more scales. This is **weight-only** quantization: activations stay in floating point and weights are dequantized just before the multiply, which is what helps memory-bound decoding. Quantizing activations as well enables integer matrix multiplies, but activations are harder: Dettmers et al. (2022) found that in models beyond about 6.7B parameters a few hidden dimensions carry very large activation values, and LLM.int8() keeps those dimensions in 16-bit. Methods such as GPTQ (Frantar et al. 2023) and AWQ (Lin et al. 2024) choose the rounding or the scales using a little calibration data, which matters most at 4 bits and below.

**Speculative decoding.** Let p be the target model's next-token distribution and q a cheaper draft model's. Each round:

1. The draft samples γ tokens x₁…x_γ one after another (cheap).
2. The target scores the prefix plus all γ drafts in **one** forward pass, which gives p at every one of the γ + 1 positions. Because decoding is memory-bound, scoring γ + 1 positions costs about the same as scoring one.
3. Walk through the drafts. Accept x_i with probability min(1, p(x_i) / q(x_i)). At the first rejection, sample a replacement from the residual distribution r(x) ∝ max(0, p(x) − q(x)) and stop. If all γ are accepted, sample one bonus token from the target's last distribution.

**Why the output follows p exactly.** For one position, the probability of emitting token x is

```text
P(x) = q(x) · min(1, p(x)/q(x))  +  (1 − α) · r(x)
     = min(q(x), p(x))           +  (1 − α) · max(0, p(x) − q(x)) / (1 − α)
     = min(p(x), q(x)) + max(0, p(x) − q(x))  =  p(x)
```

where α = Σ_x min(p(x), q(x)) is the probability that a draft is accepted, so 1 − α = Σ_x max(0, p(x) − q(x)) is exactly the normaliser of r. (α = 1 − TV(p, q), one minus the total-variation distance.) Every emitted token, accepted or resampled, is a draw from p, so speculative decoding is a pure speed-up: no quality is lost. With greedy decoding (p and q one-hot), it reduces to "keep the drafts up to the first one the target disagrees with, then take the target's token", and the output equals plain greedy decoding token for token.

If each draft is accepted independently with probability α, the number of tokens per target pass is 1 + α + α² + … + α^γ (Leviathan et al. 2023):

```text
E[tokens per target pass] = (1 − α^(γ+1)) / (1 − α)
```

With α = 0.8 and γ = 4 that is 3.36 tokens per pass. The draft costs something too; exercise 4 works out the best γ.

## Build it

Everything is in [`src/infer_opt.py`](src/infer_opt.py). The model, `CachedGPT`, is the GPT of 12.7 with one change: its attention accepts the keys and values of earlier positions and returns them extended.

### Step 1: a small model to optimise

Train a 2-layer character-level GPT on the Shakespeare text from [12.1](../01-language-modeling/README.md) for 600 steps, about 20 to 40 seconds on a laptop CPU. It is undertrained (12.7 trains for 1,800 steps and reaches 1.59 nats per character), which does not matter for this chapter: every check below holds for any weights.

```python
import math
import numpy as np
import torch

torch.set_num_threads(1)                    # the book's numbers are reproduced single-threaded
from infer_opt import (CachedGPT, CharTokenizer, GPTConfig, count_parameters, eval_loss, train_lm,
                       greedy_no_cache, greedy_with_cache, kv_cache_bytes)

text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text))
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

torch.manual_seed(0)
model = CachedGPT(GPTConfig(vocab_size=tok.vocab_size, context_length=64, d_model=64, n_heads=4, n_layers=2))
losses = train_lm(model, train_data, steps=600, lr=3e-3)
base_loss = eval_loss(model, val_data)
print(f"{count_parameters(model):,} parameters, val loss {base_loss:.2f} nats/char")
```

Expected output (the second decimal can vary):

```text
107,776 parameters, val loss 2.09 nats/char
```

### Step 2: the cache gives the same logits

Run a 64-character text through the model twice: once in a single pass, and once as a 7-character prefill followed by 57 single-token steps that each read and extend the cache.

```python
seq = torch.tensor([tok.encode(text[1000:1064])])
full_logits, _ = model(seq)

with torch.no_grad():
    logits, cache = model(seq[:, :7])                    # prefill
    pieces = [logits]
    for t in range(7, 64):
        logits, cache = model(seq[:, t:t + 1], cache)    # one new token, cache grows by one
        pieces.append(logits)
inc_logits = torch.cat(pieces, dim=1)
print("cache shape per layer (keys):", tuple(cache[0][0].shape))
print("max |difference| in logits:", f"{(inc_logits - full_logits).abs().max().item():.1e}")
```

Expected output:

```text
cache shape per layer (keys): (1, 4, 64, 16)
max |difference| in logits: 3.3e-06
```

The cache holds, per layer, keys of shape (batch, heads, positions, d_h); values have the same shape. The difference is float32 rounding (the two paths add numbers in a different order), not an error: about 10⁻⁶ on logits of size 1 to 10 (the exact value varies by machine).

### Step 3: how much work the cache saves

```python
prompt = tok.encode("ROMEO:\n")
out_a, work_a = greedy_no_cache(model, prompt, 57)
out_b, work_b = greedy_with_cache(model, prompt, 57)
print("same text:", out_a == out_b)
print("positions processed: no cache", work_a, "| with cache", work_b)
print(repr(tok.decode(out_b)))
```

Expected output:

```text
same text: True
positions processed: no cache 1995 | with cache 63
'ROMEO:\nThat the the the the the the the the the the the the the '
```

1995 = 7 + 8 + … + 63, the quadratic sum from the formula; 63 = 7 + 56. (The repetitive text is greedy decoding on a weak model, the failure [12.11](../11-decoding-and-sampling/README.md) explains, not a bug.) At this toy size Python overhead hides much of the saving in wall-clock time; for a real model with a 4,000-token context the ratio of work is in the thousands.

Now the memory side, with the configurations from the formula section:

```python
GiB = 2 ** 30
llama7 = kv_cache_bytes(n_layers=32, n_kv_heads=32, d_head=128, seq_len=1)
llama70 = kv_cache_bytes(n_layers=80, n_kv_heads=8, d_head=128, seq_len=1)
print(f"per token: 7B {llama7 / 1024:.0f} KiB, 70B (GQA) {llama70 / 1024:.0f} KiB")
print(f"7B, 4,096 tokens x batch 8: {kv_cache_bytes(32, 32, 128, 4096, batch=8) / GiB:.0f} GiB")
print(f"decode ceiling for 14 GB of weights at 2 TB/s: {2e12 / 14e9:.0f} tokens/s")
```

Expected output:

```text
per token: 7B 512 KiB, 70B (GQA) 320 KiB
7B, 4,096 tokens x batch 8: 16 GiB
decode ceiling for 14 GB of weights at 2 TB/s: 143 tokens/s
```

Batching is how servers escape the ceiling: one read of the weights serves every sequence in the batch. The KV cache is what limits the batch size, which is why GQA and paged caches matter.

### Step 4: quantize the weights

First the core operation on a tiny matrix, including an outlier:

```python
from infer_opt import quantize_symmetric, dequantize, quantize_model

w = torch.tensor([[0.10, -0.42, 0.05, 0.31],
                  [0.02, 0.01, -0.03, 8.00]])            # the second row has an outlier
for per_channel in (False, True):
    codes, scale = quantize_symmetric(w, bits=8, per_channel=per_channel)
    err = (dequantize(codes, scale) - w).abs().amax(dim=1)
    print(f"per_channel={per_channel!s:5} codes {codes.tolist()}  max error per row {err.numpy().round(4)}")
```

Expected output:

```text
per_channel=False codes [[2, -7, 1, 5], [0, 0, 0, 127]]  max error per row [0.026 0.03 ]
per_channel=True  codes [[30, -127, 15, 94], [0, 0, 0, 127]]  max error per row [0.0009 0.03  ]
```

With one scale for the whole matrix (8.00 / 127 = 0.063), the first row's weights get only a handful of levels (codes 1 to 7) and the second row's small weights all become 0. Per-row scales give the first row the full range of 255 levels and cut its error about 30-fold, to below its own scale's bound 0.42 / 127 / 2 = 0.0017. The second row still loses its small weights, because they share a row with the outlier: that is the problem LLM.int8() and AWQ address.

Now the whole model, at 8 and 4 bits:

```python
fp32_bytes = 4 * count_parameters(model)
print(f"float32        {fp32_bytes:>7,} bytes  val loss {base_loss:.3f}")
for bits in (8, 4):
    for per_channel in (True, False):
        q_model, nbytes = quantize_model(model, bits=bits, per_channel=per_channel)
        label = f"int{bits} " + ("per-row" if per_channel else "per-tensor")
        print(f"{label:<14} {nbytes:>7,} bytes  val loss {eval_loss(q_model, val_data):.3f}")
```

Expected output:

```text
float32        431,104 bytes  val loss 2.090
int8 per-row   117,112 bytes  val loss 2.091
int8 per-tensor 112,056 bytes  val loss 2.091
int4 per-row    63,928 bytes  val loss 2.120
int4 per-tensor  58,872 bytes  val loss 2.264
```

Int8 is free here: the loss moves in the third decimal. Int4 with per-row scales costs 0.03 nats per character; int4 with one scale per tensor costs 0.17, more than five times as much, for a 8% smaller file. The pattern (8 bits nearly lossless, 4 bits needs fine-grained scales or smarter rounding) is what large models show as well, though the exact numbers differ. The byte counts include the scales and the float32 biases and LayerNorm parameters, so the int8 model is 3.7 times smaller rather than exactly 4.

**From these toy formats to GGUF.** llama.cpp stores quantized models in the GGUF format: one file holding the tensors, the architecture hyper-parameters and the tokenizer, so nothing else is needed to run it. Its names describe block layouts. `Q8_0` is our int8 scheme with a scale per block of 32 weights (stored as fp16) instead of one per row; `Q4_0` is the same at 4 bits; the `K` formats (`Q4_K`, `Q6_K`) group weights into superblocks of 256 whose block scales are themselves stored in 6 or 8 bits, the same idea as the double quantization of Step 7. A suffix `_S`, `_M` or `_L` in a name such as `Q4_K_M` says that a mix of layouts is used, with a few sensitive tensors kept at higher precision. The cost of the scales is easy to compute from the layouts:

```python
from gguf_sizes import BLOCK_FORMATS, bits_per_weight, file_size_gb, mixed_size_gb

print(f"{'format':6} {'bits/weight':>11} {'7B file, GB':>12}")
for fmt in BLOCK_FORMATS:
    print(f"{fmt:6} {bits_per_weight(fmt):11.4f} {file_size_gb(7, fmt):12.2f}")
print(f"a Q4_K_M-style mix (80% Q4_K, 20% Q6_K): {mixed_size_gb(7, {'Q4_K': 0.8, 'Q6_K': 0.2}):.2f} GB, "
      f"{(0.8 * bits_per_weight('Q4_K') + 0.2 * bits_per_weight('Q6_K')):.2f} bits per weight")
```

Expected output:

```text
format bits/weight  7B file, GB
F16        16.0000        14.01
Q8_0        8.5000         7.44
Q5_0        5.5000         4.82
Q4_0        4.5000         3.94
Q4_K        4.5000         3.94
Q6_K        6.5625         5.75
a Q4_K_M-style mix (80% Q4_K, 20% Q6_K): 4.30 GB, 4.91 bits per weight
```

So "4-bit" files are really 4.5 bits per weight or more, and "8-bit" files are 8.5. The mix is illustrative: the exact share of tensors kept at higher precision depends on the model.

### Step 5: speculative decoding, checked on a toy

Before using a real model, check the claim that the output follows p exactly. Take a 4-token vocabulary, a fixed target p and a draft q that is clearly different, and run 100,000 one-draft rounds.

```python
from infer_opt import acceptance_rate, expected_tokens_per_step, verify_token, speculative_step

p = np.array([0.5, 0.3, 0.15, 0.05])
q = np.array([0.25, 0.25, 0.25, 0.25])
rng = np.random.default_rng(0)
first = []
for _ in range(100_000):
    x = int(rng.choice(4, p=q))                          # the draft proposes
    first.append(verify_token(p, q, x, rng)[1])          # the target accepts or resamples
print("emitted:", (np.bincount(first, minlength=4) / len(first)).round(3), " target p:", p)
print("acceptance rate alpha:", round(acceptance_rate(p, q), 6))
```

Expected output:

```text
emitted: [0.501 0.301 0.149 0.049]  target p: [0.5  0.3  0.15 0.05]
acceptance rate alpha: 0.7
```

The emitted tokens follow p, not q, to within sampling noise (the standard error of a frequency near 0.5 from 100,000 draws is 0.0016). By hand: α = min(0.5, 0.25) + min(0.3, 0.25) + 0.15 + 0.05 = 0.7.

Now whole rounds with γ = 3 drafts, where the formula for tokens per target pass applies exactly because p and q do not depend on the prefix:

```python
gamma = 3
target_fn = lambda seq: np.tile(p, (gamma + 1, 1))       # same p at every position
draft_fn = lambda seq: q
counts = [len(speculative_step(target_fn, draft_fn, [], gamma, rng)) for _ in range(20_000)]
print(f"tokens per target pass: simulated {np.mean(counts):.3f}, formula {expected_tokens_per_step(0.7, gamma):.3f}")
```

Expected output:

```text
tokens per target pass: simulated 2.541, formula 2.533
```

### Step 6: speculative decoding with the GPT

A real draft must be much cheaper than the target. The cheapest possible one is a bigram table (the next character given only the previous one, from [12.1](../01-language-modeling/README.md)). The target is our GPT, sampled at temperature 1.

```python
from infer_opt import bigram_probs, gpt_target_fn, speculative_generate

bigram = bigram_probs(train_data.tolist(), tok.vocab_size)
draft_fn = lambda seq: bigram[seq[-1]]
for gamma in (1, 2, 4):
    out, calls = speculative_generate(gpt_target_fn(model, gamma), draft_fn, prompt, 57, gamma,
                                      np.random.default_rng(0))
    print(f"gamma={gamma}: 57 tokens in {calls} target passes ({57 / calls:.2f} tokens per pass)")

# How often would a bigram draft be accepted, position by position, along one text?
alphas = [acceptance_rate(gpt_target_fn(model, 0)(out[:i])[0], bigram[out[i - 1]]) for i in range(7, 64)]
print(f"mean acceptance rate {np.mean(alphas):.2f}")
print(repr(tok.decode(out)))
```

Expected output (the pass counts vary with the seed and your PyTorch build):

```text
gamma=1: 57 tokens in 33 target passes (1.73 tokens per pass)
gamma=2: 57 tokens in 28 target passes (2.04 tokens per pass)
gamma=4: 57 tokens in 22 target passes (2.59 tokens per pass)
mean acceptance rate 0.65
'ROMEO:\nNou sadfor goan it nheey, slatin.\n\nSesve dof weel.\nFo kno'
```

(The pass counts are random and will change with the seed or your PyTorch build; the text is a sample from the GPT, not from the bigram table.) A bigram draft is accepted about 65% of the time by this small GPT, so each target pass yields about 2 to 2.6 tokens instead of 1. In practice the draft is a small model of the same family (for example a 1B model drafting for a 70B one); Leviathan et al. report 2 to 3 times faster decoding on T5-XXL with no change to the outputs.

### Step 7: 4-bit NormalFloat and double quantization

Uniform int4 spends its 15 levels evenly between −max and +max, but weights are roughly bell-shaped: most are near zero, a few are large. NF4 ([Dettmers et al. 2023](#references)) puts the 16 levels at quantiles of a standard normal (so each level is equally likely to be chosen by normal data) and rescales them to [−1, 1], with an exact zero. Weights are cut into blocks of 64, each block is divided by its absmax, and every value takes the nearest level. Double quantization then stores the float32 block scales in 8 bits (after subtracting their mean), which drops the cost of the scales from 0.5 to about 0.13 bits per weight. The code is in [`src/nf4_quant.py`](src/nf4_quant.py).

```python
from nf4_quant import bits_per_weight, int4_levels, mse, nf4_levels, quantize_dequantize

print("NF4 levels:", " ".join(f"{v:+.3f}" for v in nf4_levels().tolist()))
torch.manual_seed(0)
g = torch.randn(512, 512)
for name, lv in (("int4 absmax blocks", int4_levels()), ("NF4", nf4_levels())):
    print(f"Gaussian weights, {name:<18} MSE {mse(quantize_dequantize(g, lv), g):.5f}")
print(f"NF4 + double quantization       MSE {mse(quantize_dequantize(g, nf4_levels(), double=True), g):.5f}")
print(f"bits per weight: single {bits_per_weight():.3f}, double {bits_per_weight(double=True):.3f}")
```

Expected output:

```text
NF4 levels: -1.000 -0.696 -0.525 -0.395 -0.284 -0.185 -0.091 +0.000 +0.080 +0.161 +0.246 +0.338 +0.441 +0.563 +0.723 +1.000
Gaussian weights, int4 absmax blocks MSE 0.01161
Gaussian weights, NF4                MSE 0.00849
NF4 + double quantization       MSE 0.00849
bits per weight: single 4.500, double 4.127
```

On Gaussian weights NF4 has a 27% lower mean squared error than uniform int4 with the same blocks (0.0085 against 0.0116), as the design predicts. Double quantization changes the error by less than the digits shown, and cuts the storage from 4.5 to 4.127 bits per weight: 4 bits for the code, 8/64 for the 8-bit scale and 32/(64 · 256) for the second-level scale.

Now the trained GPT, with the same two level sets applied to every weight matrix in blocks of 64, and the per-row int4 of Step 4 for reference:

```python
import copy

def quantize_gpt(levels, double=False):
    q = copy.deepcopy(model)
    with torch.no_grad():
        for p in q.parameters():
            if p.dim() == 2:
                p.copy_(quantize_dequantize(p, levels, double=double))
    return q

W = model.blocks[0].ff[0].weight.detach()
print("one trained matrix, MSE: int4", f"{mse(quantize_dequantize(W, int4_levels()), W):.2e}", " NF4", f"{mse(quantize_dequantize(W, nf4_levels()), W):.2e}")
print(f"float32                 val loss {base_loss:.3f}")
print(f"int4 per-row (Step 4)   val loss {eval_loss(quantize_model(model, bits=4)[0], val_data):.3f}")
print(f"int4 blocks of 64       val loss {eval_loss(quantize_gpt(int4_levels()), val_data):.3f}")
print(f"NF4 blocks of 64        val loss {eval_loss(quantize_gpt(nf4_levels()), val_data):.3f}")
print(f"NF4 + double quant.     val loss {eval_loss(quantize_gpt(nf4_levels(), double=True), val_data):.3f}")
```

Expected output:

```text
one trained matrix, MSE: int4 3.06e-05  NF4 2.26e-05
float32                 val loss 2.090
int4 per-row (Step 4)   val loss 2.120
int4 blocks of 64       val loss 2.118
NF4 blocks of 64        val loss 2.118
NF4 + double quant.     val loss 2.118
```

On a trained matrix the reconstruction error is again about a quarter lower with NF4 (2.3e-5 against 3.1e-5). The validation loss, however, does not separate the two: both land at 2.118, slightly better than per-row int4 (2.120) because 64-weight blocks are finer than rows of 64 to 256 weights, and only 0.03 above float32. A 0.7e-5 difference in weight error is below what this small model's loss can resolve; the advantage of NF4 is a statement about the weight distribution, and shows up in loss mainly for large models at 4 bits. Note that the numbers are for one trained model and one evaluation set.

### Step 8: the same bytes, which model?

When memory is the limit, you can fit either a big model squeezed to few bits or a small model kept at 8 bits. We settle it on this chapter's models. The big model is the 107,776-parameter GPT of Step 1, quantized with per-row scales to 4, 3 and 2 bits. For each byte budget we train a smaller GPT (narrower, same depth), quantize it to 8 bits and compare validation loss.

```python
import math

budgets = {bits: quantize_model(model, bits=bits)[1] for bits in (4, 3, 2)}
small = {}
for bits, d_model in [(4, 44), (3, 40), (2, 32)]:
    torch.manual_seed(0)
    m = CachedGPT(GPTConfig(vocab_size=tok.vocab_size, context_length=64, d_model=d_model, n_heads=4, n_layers=2))
    train_lm(m, train_data, steps=600, lr=3e-3)
    q8, nbytes = quantize_model(m, bits=8)
    small[bits] = (d_model, count_parameters(m), nbytes, eval_loss(q8, val_data))
print(f"{'budget':>8}  {'big model, int-N':>20}   small model, int8")
for bits in (4, 3, 2):
    big_loss = eval_loss(quantize_model(model, bits=bits)[0], val_data)
    d, p, nb, sl = small[bits]
    print(f"{budgets[bits]:>7,}B  int{bits}: loss {big_loss:.3f}      d_model {d} ({p:,} params, {nb:,} B): loss {sl:.3f}")
```

Expected output:

```text
  budget      big model, int-N   small model, int8
 63,928B  int4: loss 2.120      d_model 44 (52,976 params, 59,552 B): loss 2.299
 50,632B  int3: loss 2.272      d_model 40 (44,320 params, 50,344 B): loss 2.301
 37,336B  int2: loss 3.146      d_model 32 (29,312 params, 34,232 B): loss 2.372
```

At 4 bits per weight the big model (loss 2.120) is far ahead of the 8-bit small one (2.299), which also uses fewer bytes (59,552 against 63,928; the width of a trained model can only be chosen in steps, so each small model sits at or below its budget). At 3 bits the two are nearly level (2.272 against 2.301, with the small model 300 bytes under budget): the big model is only a hair ahead. At 2 bits the big model collapses to 3.146, a full 0.77 nats worse than the small model at the same budget. So on this model the rule of thumb holds in its weak form, keep at least about 3 to 4 bits per weight and below that prefer a smaller model at higher precision; it does not say 4 bits is a hard limit, and a larger model, a better method (per-block scales as in Q4_K, or NF4) or a calibrated one such as GPTQ or AWQ moves the break-point. These are single runs of one model family and each small model had one training run, so the 0.03 gap at 3 bits is not evidence of an order.

## Use it

PyTorch's fake-quantization op computes exactly our per-channel quantize-dequantize:

```python
W = model.blocks[0].ff[0].weight.detach()
codes, scale = quantize_symmetric(W, bits=8, per_channel=True)
ref = torch.fake_quantize_per_channel_affine(W, scale.flatten(), torch.zeros(W.shape[0], dtype=torch.int32),
                                             axis=0, quant_min=-127, quant_max=127)
print("matches torch fake-quantize:", torch.equal(ref, dequantize(codes, scale)))
```

Expected output:

```text
matches torch fake-quantize: True
```

And a single decode step with a cache is ordinary attention of one query over all cached keys, which `F.scaled_dot_product_attention` computes (no causal mask is needed, because every cached position is in the past):

```python
import torch.nn.functional as F

attn = model.blocks[0].attn
x = torch.randn(1, 10, 64)
with torch.no_grad():
    _, layer_cache = attn(x[:, :9])                      # cache for 9 positions
    ours, (K, V) = attn(x[:, 9:], layer_cache)           # step 10
    q = attn.W_q(x[:, 9:]).view(1, 1, 4, 16).transpose(1, 2)
    ref = attn.out_proj(F.scaled_dot_product_attention(q, K, V).transpose(1, 2).reshape(1, 1, 64))
print("matches scaled_dot_product_attention:", torch.allclose(ours, ref, atol=1e-6))
```

Expected output:

```text
matches scaled_dot_product_attention: True
```

In practice you rarely write these yourself. Hugging Face `transformers` keeps a KV cache by default (`use_cache=True`), loads 8-bit and 4-bit weights through the bitsandbytes library, and runs speculative decoding as "assisted generation". This needs model downloads and, for bitsandbytes, usually a GPU, so it does not run in the book (API as of 2025):

```python
# no-run
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
target = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B",
                                              quantization_config=BitsAndBytesConfig(load_in_8bit=True))
draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")   # same tokenizer as the target
ids = tok("The KV cache stores", return_tensors="pt").input_ids
out = target.generate(ids, max_new_tokens=50, do_sample=True, assistant_model=draft)
print(tok.decode(out[0]))
```

For 4-bit weights the same library offers NF4 with double quantization directly (needs a GPU and a download, so it does not run here):

```python
# no-run
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model4 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", quantization_config=cfg)
```

The weights are stored in 4 bits and dequantized block by block to bfloat16 inside each matrix multiplication, so the saving is in memory, not in arithmetic.

Serving engines (vLLM, TensorRT-LLM, SGLang, llama.cpp) add paged KV caches, continuous batching and fused low-bit kernels on top.

The same files are loaded for inference with `llama-cpp-python`, which downloads or reads a GGUF file, so the call does not run in the book:

```python
# no-run
from llama_cpp import Llama

llm = Llama(
    model_path="models/llama-7b.Q4_K_M.gguf",   # the quantization level is part of the file name
    n_gpu_layers=-1,                            # offload every layer to the GPU if memory allows; 0 keeps all on CPU
    n_ctx=4096,                                 # context window; the KV cache grows with it
)
out = llm("Q: What is a KV cache? A:", max_tokens=64, temperature=0.0)
print(out["choices"][0]["text"])
```

Choosing a file is a trade between bytes and quality. Our Step 8 supports a common rule of thumb: keep at least 4 bits per weight; below that, a smaller model at higher precision tends to be better for the same memory. Check it on your own task, since the break-point depends on the model and the quantization method.

## Common mistakes

- **Wrong positions after the cache.** The new token at step t must get position embedding t (or rotary angle t), not 0. The cache then looks fine but the logits drift; compare cached and uncached logits, as in Step 2, whenever you touch decoding code.
- **Forgetting the cache's memory.** A model that fits on a GPU can still run out of memory at long context or large batch: compute 2 · n_layers · n_kv · d_h · T · B · b before choosing a batch size.
- **Quantizing with one scale per tensor at 4 bits.** A single outlier sets the scale for millions of weights. Use per-channel or per-group scales, and measure the loss or task accuracy before and after, as in Step 4, rather than trusting a file name.
- **Resampling from p instead of the residual.** After a rejection, sampling from p (rather than max(0, p − q) normalised) over-weights tokens the draft already proposes, and the output no longer follows p (exercise 5). The point of the residual is to make up exactly the probability the acceptance step left out.
- **Draft and target with different tokenizers.** The target verifies draft *token ids*; they must come from the same vocabulary, which is why drafts are usually small models of the same family (some libraries can translate between tokenizers, at extra cost).

## Summary

- Decoding is memory-bound: each token reads all weights once, so time per token ≥ model bytes / memory bandwidth at batch size 1.
- A KV cache stores past keys and values; logits are identical, work per token drops from O(t) positions to 1, and memory is 2 · n_layers · n_kv · d_h · T · B · b bytes. MQA and GQA shrink it by sharing KV heads.
- Symmetric quantization: s = max|w| / (2^(b−1) − 1), code = round(w / s), error ≤ s / 2. Int8 weights are nearly lossless; int4 needs per-channel or per-group scales or calibration (GPTQ, AWQ).
- Speculative decoding: accept draft x with probability min(1, p(x)/q(x)), else resample from max(0, p − q); the output follows p exactly. Acceptance rate α = Σ min(p, q).
- Expected tokens per target pass with γ drafts: (1 − α^(γ+1)) / (1 − α).
- NF4 puts 16 levels (with an exact zero) at normal quantiles, scales blocks of 64 by their absmax, and has lower error than uniform int4 on bell-shaped weights; double quantization stores the block scales in 8 bits, 4.5 to 4.127 bits per weight.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Shazeer, N. (2019). Fast Transformer decoding: one write-head is all you need. https://arxiv.org/abs/1911.02150
- Pope, R., Douglas, S., Chowdhery, A., Devlin, J., Bradbury, J., Levskaya, A., Heek, J., Xiao, K., Agrawal, S., Dean, J. (2023). Efficiently scaling Transformer inference. *MLSys 2023*. https://arxiv.org/abs/2211.05102
- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., Sanghai, S. (2023). GQA: training generalized multi-query Transformer models from multi-head checkpoints. *EMNLP 2023*. https://arxiv.org/abs/2305.13245
- Touvron, H., Martin, L., Stone, K., et al. (2023). Llama 2: open foundation and fine-tuned chat models. https://arxiv.org/abs/2307.09288
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention. *SOSP 2023*. https://arxiv.org/abs/2309.06180
- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., Chun, B.-G. (2022). Orca: a distributed serving system for Transformer-based generative models. *OSDI 2022*. https://www.usenix.org/conference/osdi22/presentation/yu
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). LLM.int8(): 8-bit matrix multiplication for Transformers at scale. *NeurIPS 2022*. https://arxiv.org/abs/2208.07339
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. *NeurIPS 2023*. https://arxiv.org/abs/2305.14314
- Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2023). GPTQ: accurate post-training quantization for generative pre-trained Transformers. *ICLR 2023*. https://arxiv.org/abs/2210.17323
- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., Han, S. (2024). AWQ: activation-aware weight quantization for LLM compression and acceleration. *MLSys 2024*. https://arxiv.org/abs/2306.00978
- Leviathan, Y., Kalman, M., Matias, Y. (2023). Fast inference from Transformers via speculative decoding. *ICML 2023*. https://arxiv.org/abs/2211.17192
- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., Jumper, J. (2023). Accelerating large language model decoding with speculative sampling. https://arxiv.org/abs/2302.01318
- NVIDIA (2020). NVIDIA A100 Tensor Core GPU datasheet (312 TFLOPS dense BF16/FP16; 1.6 to 2.0 TB/s memory bandwidth depending on the model). https://www.nvidia.com/en-us/data-center/a100/
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 9, inference optimization.
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Appendix B, "Mixed Precision and Quantization" (quantizing LLMs with bitsandbytes).
