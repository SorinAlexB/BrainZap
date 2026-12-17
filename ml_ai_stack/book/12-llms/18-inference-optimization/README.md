# 12.18 Inference: KV cache, quantization, speculative decoding

> Track: **Core** · Time: ~100 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [12.11 Decoding and sampling](../11-decoding-and-sampling/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: add a KV cache to a GPT and prove it gives the same logits, estimate a model's KV-cache memory and its decoding speed limit from its config, quantize weights to int8 and int4 and measure the cost in loss, implement speculative decoding that provably samples from the target model's distribution, judge a quantized model by how far its predictions move (KL divergence and top-1 agreement) rather than by loss alone, measure a draft's acceptance rate, plan whether a model, format and context fit a device, and choose between Ollama, LM Studio, llama.cpp, vLLM, SGLang and TensorRT-LLM.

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

### Step 9: ternary weights

Step 4 stopped at 4 bits. The limit of the idea is to keep three values per weight: -1, 0 and +1, times one scale. That is log₂ 3 ≈ 1.58 bits per weight, and a matrix multiply with such weights needs only additions and subtractions. BitNet b1.58 (Ma et al. 2024) uses *absmean* scaling: with γ = mean(|W|), each weight becomes γ · clip(round(W / γ), −1, 1). [`src/ternary_quant.py`](src/ternary_quant.py) applies it to every weight matrix inside the blocks of our GPT (attention and MLP; embeddings stay in full precision, as in the paper).

```python
import copy
from ternary_quant import BITS_PER_TERNARY_WEIGHT, ternarize_model, ternary_qat

tern, zero_share = ternarize_model(model)
print(f"bits per ternary weight: {BITS_PER_TERNARY_WEIGHT:.3f}   share of block weights set to 0: {zero_share:.2f}")
print(f"val loss: full precision {base_loss:.3f}   ternary after training {eval_loss(tern, val_data):.3f}")
```

```text
bits per ternary weight: 1.585   share of block weights set to 0: 0.32
val loss: full precision 2.090   ternary after training 2.694
```

Rounding a model that was trained in full precision to three levels hurts a lot: the loss rises by about 0.6 nats, where 4-bit NF4 in Step 7 cost almost nothing. The real method does not round after training. It *trains with the ternary weights in the forward pass*: the optimiser keeps full-precision "master" weights, the forward pass uses their ternary version, and the gradient passes straight through the rounding (a straight-through estimator). This is quantization-aware training. We approximate it by continuing from the trained model for 300 steps, and compare against 300 more steps of ordinary full-precision training so that the extra steps are not the explanation.

```python
more = copy.deepcopy(model)
train_lm(more, train_data, steps=300, lr=1e-3)
qat = ternary_qat(model, train_data, steps=300, lr=1e-3)
print(f"full precision, 300 more steps       val loss {eval_loss(more, val_data):.3f}")
print(f"ternary, trained with the rounding   val loss {eval_loss(qat, val_data):.3f}   (weights are exactly -g, 0, +g)")
```

```text
full precision, 300 more steps       val loss 1.982
ternary, trained with the rounding   val loss 2.080   (weights are exactly -g, 0, +g)
```

After training with the rounding in the loop the ternary model recovers most of the gap (2.69 to 2.08, against 1.98 for the full-precision control), which is the BitNet claim at toy scale: the network learns weights that survive being ternary. A gap of about 0.1 nats remains. Two cautions. This is a 100,000-parameter model on one corpus, and the paper's claim concerns models trained that way from scratch at billions of parameters. And the speed and energy gains come from hardware or kernels that exploit the additions-only multiply; storing ternary weights in PyTorch float tensors, as we do, saves nothing.

### Step 10: faster decoding without a draft model

Speculative decoding (Step 5) needs a second model. Three techniques get more tokens per target pass without one. All keep the greedy output exactly, so the check is equality with plain greedy decoding. [`src/parallel_decoding.py`](src/parallel_decoding.py) defines a target as a function that returns the arg-max prediction at the last m positions from one forward pass.

**Prompt lookup** (inference with reference). When the answer repeats material from the prompt, as in editing, summarising with quotes or code changes, the draft can be copied from the prompt: find the most recent earlier occurrence of the last n tokens (longest n first) and propose the k tokens that followed it. The target verifies them in one pass and keeps the prefix that agrees with its own greedy choices, plus one token of its own. We test it on an edit task with a scripted target that rewrites a 100-character passage with three characters changed, and then check losslessness on the real GPT.

```python
from parallel_decoding import (gpt_argmax_fn, jacobi_decode, plain_greedy, prompt_lookup_generate, scripted_target,
                               candidate_tree, tree_mask, tree_depths)

source = tok.encode(text[2000:2100])
edited = list(source)
for i in (30, 55, 80):
    edited[i] = tok.encode("#")[0] if "#" in tok.chars else 0
fake = scripted_target(len(source), edited)
out, calls, accepted = prompt_lookup_generate(fake, source, len(edited), k=8)
print(f"edit task: {len(edited)} new tokens in {calls} target passes ({len(edited) / calls:.1f} per pass), "
      f"{accepted} drafted tokens accepted, output exact: {out[len(source):] == edited}")

fn = gpt_argmax_fn(model)
ref, plain_calls = plain_greedy(fn, prompt, 40)
got, calls, accepted = prompt_lookup_generate(fn, prompt, 40, k=8)
print(f"real GPT: same text as greedy: {got == ref}   passes {calls} against {plain_calls}")
```

```text
edit task: 100 new tokens in 19 target passes (5.3 per pass), 81 drafted tokens accepted, output exact: True
real GPT: same text as greedy: True   passes 16 against 40
```

On the edit task 100 tokens take 19 passes (about 5 per pass): the drafts are accepted until one of the three edits breaks a match, and each break costs a pass or two. The real GPT also needs fewer passes than tokens (16 for 40), for a reason that is not a compliment to the model: its greedy text falls into a repeating loop (as in [12.11](../11-decoding-and-sampling/README.md)), and a loop is the easiest thing to draft from the context. Output equals greedy in both runs. Where the text neither repeats nor copies, the draft is empty and nothing is saved, so this is a technique for workloads that copy.

**Jacobi decoding.** To produce the next k greedy tokens at once, start from k arbitrary guesses and recompute every guess in one parallel pass, each from the prefix plus the guesses before it. Repeat until a pass changes nothing. The first entry is right after one pass (it only depends on the prefix); the second is right after two, and so on, so the window reaches the greedy answer in at most k passes and a final confirming one. There is a speedup only when entries become correct earlier than that bound, which happens when the guesses are good.

```python
ref40, _ = plain_greedy(fn, prompt, 40)
for k in (4, 8, 16):
    window, passes = jacobi_decode(fn, prompt, k)
    print(f"k = {k:>2}: {passes} parallel passes (bound {k + 1}); equals greedy: {window == ref40[len(prompt):len(prompt) + k]}")
```

```text
k =  4: 5 parallel passes (bound 5); equals greedy: True
k =  8: 7 parallel passes (bound 9); equals greedy: True
k = 16: 15 parallel passes (bound 17); equals greedy: True
```

The window always equals the greedy tokens, which is the guarantee. With the arbitrary start used here it needs nearly k passes, close to the worst case, so almost nothing is saved: the method pays off only when guesses are good (for example when initialised from a lookup draft), and it spends k times the compute per pass.

**Medusa** (Cai et al. 2024) adds extra prediction heads to the model: head j predicts the token j + 1 steps ahead. The top candidates of each head form a *tree* of possible continuations, and the target scores the whole tree in one pass using a *tree attention mask*: a node may attend to itself and its ancestors, so every branch sees exactly the causal history that branch would have if it were a plain sequence. Position ids are the node depths. Build the mask for two heads with two candidates each (a root, two children, four grandchildren):

```python
parents = candidate_tree([2, 2])
print("parents:", parents, " depths:", tree_depths(parents))
print(tree_mask(parents).int())
```

```text
parents: [-1, 0, 0, 1, 1, 2, 2]  depths: [0, 1, 1, 2, 2, 2, 2]
tensor([[1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 0, 0],
        [1, 0, 1, 0, 0, 1, 0],
        [1, 0, 1, 0, 0, 0, 1]], dtype=torch.int32)
```

Row i lists the nodes that node i can see. Node 3 (a grandchild under node 1) sees the root, node 1 and itself, and does not see node 2 or the other branch. Within each root-to-leaf branch the mask is the usual lower-triangular causal mask. After scoring, the longest branch whose tokens match the target's own choices is accepted. The tests check that property for the tree.

### Step 11: int8 key-value cache, and paged allocation

Step 3 showed the cache growing with the text. Two remedies are at the system level. **Quantizing the cache** stores each key and value vector as int8 codes with one scale per head and position (absmax / 127), and dequantizes when attention reads it. We run the cache of Step 2 through that at every step, so every entry the model reads has been through int8, and compare the logits with the full-precision pass.

```python
from kv_cache_extras import kv_bytes, logits_with_int8_cache, simulate_allocation

seq = torch.tensor([tok.encode(text[1000:1064])])
with torch.no_grad():
    exact, _ = model(seq)
approx = logits_with_int8_cache(model, seq)
print(f"max |logit difference| {(approx - exact).abs().max().item():.3f}   "
      f"same arg-max token at {(approx.argmax(-1) == exact.argmax(-1)).float().mean().item():.0%} of positions")
for name, (L, h, d) in {"this model": (2, 4, 16), "Llama 2 7B shape": (32, 32, 128)}.items():
    ratio = kv_bytes(L, h, d, 1000, True) / kv_bytes(L, h, d, 1000, False)
    print(f"{name:<17} int8 cache with fp16 scales: {ratio:.1%} of the fp16 cache")
```

```text
max |logit difference| 0.037   same arg-max token at 100% of positions
this model        int8 cache with fp16 scales: 56.2% of the fp16 cache
Llama 2 7B shape  int8 cache with fp16 scales: 50.8% of the fp16 cache
```

The logits move by a few hundredths and every greedy choice is unchanged. The cache shrinks to a little over half, not exactly half, because each vector carries a 2-byte scale: 18 bytes against 32 for our 16-dimensional heads, and 130 against 256 for 128-dimensional ones. Published work goes further, to 4 bits and below, with calibration for the outlier channels that keys have (Hooper et al. 2024).

**Paging.** Cache memory is the other half of the problem. A request's final length is unknown when it starts, so a simple server must either reserve the maximum length up front (most of it unused), or give each request an exact run and suffer when requests finish at different times and leave holes that are too small. PagedAttention (Kwon et al. 2023) borrows from operating systems: memory is cut into fixed blocks, each request has a *block table* listing its blocks wherever they are, and a new block is taken only when the last one fills. We simulate 3,000 random arrivals (16 to 512 tokens) and departures on a 4,096-slot cache with three policies.

```python
print(f"{'policy':<10}{'admitted':>9}{'refused':>9}{'refused despite enough free slots':>36}{'tokens / slots held':>21}")
for kind in ("paged", "exact", "reserved"):
    s = simulate_allocation(kind)
    print(f"{kind:<10}{s.admitted:>9}{s.refused:>9}{s.refused_with_enough_total_space:>36}{sum(s.utilisation) / len(s.utilisation):>21.2f}")
```

```text
policy     admitted  refused   refused despite enough free slots  tokens / slots held
paged          1361      296                                   0                 0.97
exact          1345      318                                 285                 1.00
reserved       1329      344                                   0                 0.53
```

The `reserved` policy wastes about half of what it holds. The `exact` policy wastes nothing inside its runs but is refused 285 times although the free slots in total would have fitted the request: free space exists but in pieces (external fragmentation). The paged policy has neither problem, wasting only the unused tail of each request's last 16-slot block. The test suite checks the invariants a real allocator needs: no block is ever owned by two requests, and a refused request changes nothing.

### Step 12: did quantization change the answers?

Steps 4, 7 and 8 judged each format by validation loss. Loss is an average over the true next token, and two models can have the same average while disagreeing on many individual predictions. Two measures compare the quantized model with the original directly, at every position: the **KL divergence** KL(p_ref ‖ p_q) between their next-token distributions (0 when they are identical), and **top-1 agreement**, the share of positions where both would pick the same greedy token. Dutta et al. (2024) found that compressed LLMs can keep their benchmark accuracy while a noticeable share of individual answers *flip* from right to wrong and back, which only these distance measures reveal; llama.cpp's perplexity tool reports the same two numbers for GGUF files. The code is in [`src/serving_choices.py`](src/serving_choices.py).

```python
from serving_choices import quant_drift

candidates = {"int8 per-row": quantize_model(model, bits=8)[0],
              "NF4 blocks of 64": quantize_gpt(nf4_levels()),
              "int4 per-row": quantize_model(model, bits=4)[0],
              "int3 per-row": quantize_model(model, bits=3)[0],
              "int2 per-row": quantize_model(model, bits=2)[0]}
print(f"{'format':<18}{'loss':>7}{'Δloss':>8}{'KL mean':>9}{'KL p99':>8}{'top-1 agree':>13}")
for name, qm in candidates.items():
    d = quant_drift(model, qm, val_data)
    print(f"{name:<18}{d.loss_q:7.3f}{d.loss_q - d.loss_ref:+8.3f}{d.kl:9.4f}{d.kl_p99:8.3f}{d.top1_agree:13.1%}")
```

Expected output:

```text
format               loss   Δloss  KL mean  KL p99  top-1 agree
int8 per-row        2.109  +0.000   0.0002   0.002        99.1%
NF4 blocks of 64    2.136  +0.027   0.0331   0.251        87.4%
int4 per-row        2.138  +0.029   0.0252   0.196        89.3%
int3 per-row        2.274  +0.166   0.1573   1.071        73.7%
int2 per-row        3.154  +1.045   1.0169   5.370        40.6%
```

Int8 is what the loss said, nearly lossless: 99% of greedy choices are unchanged. The two 4-bit formats tell the real story. Their losses differ by 0.002, so by loss they are tied, yet NF4 moves the distribution about 30% further on this model and changes the greedy token at one position in eight. A loss rise of 0.03 sounds harmless, and it hides that one prediction in nine is different. The 99th percentile matters too: a few positions move far more than the mean, and those are where a quantized model says something the original would not. In practice: compute KL and agreement on text from your own traffic, and look at a sample of the positions with the largest KL before shipping a format. This toy model is far smaller than any served LLM, so the ranking of NF4 and per-row int4 here says nothing about large models; the method is what carries over.

### Step 13: how often is a draft accepted?

Speculative decoding's gain depends on the acceptance rate α, and α is not a property of the draft alone: it depends on the target, on the text and on the sampling temperature. We measure it for two drafts against the GPT of Step 1, over random windows of validation text: the bigram table of Step 6 and a 1-layer GPT trained the same way. At temperature 0 (greedy decoding) a draft token is accepted exactly when both models' argmax agree.

```python
from serving_choices import acceptance_profile

bigram_t = torch.tensor(bigram, dtype=torch.float32)
torch.manual_seed(0)
small_draft = CachedGPT(GPTConfig(vocab_size=tok.vocab_size, context_length=64, d_model=32, n_heads=4, n_layers=1))
train_lm(small_draft, train_data, steps=600, lr=3e-3)
print(f"draft model: {count_parameters(small_draft):,} parameters "
      f"({count_parameters(small_draft) / count_parameters(model):.0%} of the target)")
print(f"{'draft':<14}{'greedy':>8}{'T=0.5':>8}{'T=1.0':>8}{'T=1.5':>8}   share of positions with alpha < 0.3 at T=1")
for name, d in (("bigram table", bigram_t), ("1-layer GPT", small_draft)):
    row = [acceptance_profile(model, d, val_data, t).mean().item() for t in (0, 0.5, 1.0, 1.5)]
    low = (acceptance_profile(model, d, val_data, 1.0) < 0.3).float().mean().item()
    print(f"{name:<14}" + "".join(f"{a:8.2f}" for a in row) + f"   {low:.0%}")
```

Expected output:

```text
draft model: 16,704 parameters (15% of the target)
draft           greedy   T=0.5   T=1.0   T=1.5   share of positions with alpha < 0.3 at T=1
bigram table      0.54    0.59    0.67    0.73   4%
1-layer GPT       0.64    0.66    0.74    0.79   1%
```

Three things to read off. A draft that sees more context agrees more often: the 1-layer GPT beats the bigram table at every temperature, by 0.06 to 0.10. Acceptance rises with temperature here, because flatter distributions overlap more (Σ min(p, q) is 1 when both are uniform); that does not make a high temperature a speed setting, since temperature is chosen for the output, and with a large, confident target the greedy agreement of a good draft is usually the higher one. And α varies by position: easy continuations (the rest of a common word) are accepted almost always and hard ones rarely, which is why serving engines report acceptance per request and why the best number of draft tokens differs by workload (exercise 4 turns a measured α and the draft's cost into the best γ). Production drafts are of three kinds: a small model of the same family, extra heads or a small network trained on the target's own hidden states (Medusa, Step 10; EAGLE, Li et al. 2024), and draft-free n-gram or prompt lookup (Step 10).

### Step 14: will it fit on this device?

Before choosing a runtime, check the memory. A served model needs its weights, the KV cache of every sequence it holds (Step 3), and an allowance for activations and the runtime itself. We plan Llama 3.1 8B (8.03 billion parameters, 32 layers, 8 key-value heads of width 128, Grattafiori et al. 2024) on three devices, picking the highest-precision format that fits: GGUF formats for a laptop or a single desktop GPU run through llama.cpp, Ollama or LM Studio, and the checkpoint formats a GPU server loads (bf16, FP8, int4 AWQ) for an 80 GB data-centre card.

```python
from serving_choices import GIB, GGUF_FORMATS, GPU_FORMATS, memory_plan, pick_format

llama8 = dict(n_layers=32, n_kv_heads=8, d_head=128)
cases = [("16 GB laptop", 16, 8_192, 1, GGUF_FORMATS), ("24 GB GPU", 24, 8_192, 1, GGUF_FORMATS),
         ("24 GB GPU", 24, 131_072, 1, GGUF_FORMATS), ("80 GB GPU", 80, 32_768, 8, GPU_FORMATS),
         ("80 GB GPU", 80, 32_768, 16, GPU_FORMATS), ("80 GB GPU", 80, 131_072, 16, GPU_FORMATS)]
for device, gb, ctx, batch, formats in cases:
    mem = gb * 1e9 / GIB                                   # vendors count 10^9 bytes; we count GiB
    p = pick_format(8.03, mem, formats, context=ctx, batch=batch, **llama8)
    head = f"{device:<13}{ctx:>8,} tokens x {batch:<3}"
    if p is None:
        print(f"{head}nothing fits in {mem:.1f} GiB")
        continue
    print(f"{head}{p.fmt:<9}{p.weights_gib:5.1f} + KV {p.kv_gib:5.1f} + 1.0 = {p.total_gib:5.1f} of {mem:.1f} GiB")
p = memory_plan(8.03, "bf16", context=32_768, batch=16, memory_gib=80e9 / GIB, kv_bytes=1, **llama8)
print(f"bf16 weights with an 8-bit KV cache, 16 x 32,768 tokens: {p.total_gib:.1f} GiB, fits: {p.fits}")
```

Expected output:

```text
16 GB laptop    8,192 tokens x 1  Q8_0       7.9 + KV   1.0 + 1.0 =   9.9 of 14.9 GiB
24 GB GPU       8,192 tokens x 1  F16       15.0 + KV   1.0 + 1.0 =  17.0 of 22.4 GiB
24 GB GPU     131,072 tokens x 1  Q5_K       5.1 + KV  16.0 + 1.0 =  22.1 of 22.4 GiB
80 GB GPU      32,768 tokens x 8  bf16      15.0 + KV  32.0 + 1.0 =  48.0 of 74.5 GiB
80 GB GPU      32,768 tokens x 16 fp8        7.5 + KV  64.0 + 1.0 =  72.5 of 74.5 GiB
80 GB GPU     131,072 tokens x 16 nothing fits in 74.5 GiB
bf16 weights with an 8-bit KV cache, 16 x 32,768 tokens: 48.0 GiB, fits: True
```

Three lessons. A "16 GB" device has 14.9 GiB, and the operating system and other programs take part of a laptop's share, so leave headroom. At long context the cache, not the weights, decides: on the 24 GB card the full 128K window costs 16 GiB of cache and forces the weights down to 5.5 bits. And on a server, where many sequences share one GPU, the cache dominates entirely: 16 sequences of 32K tokens need 64 GiB of cache against 15 GiB of bf16 weights, so the planner falls back to FP8 weights, while an 8-bit KV cache (Step 11) keeps bf16 weights and still leaves 26 GiB free for more sequences. That is why `--kv-cache-dtype fp8` is one of the first options people reach for in vLLM. The 1 GiB allowance is a rough guess; real runtimes need more for CUDA graphs and large batches, which is why vLLM claims a fixed share of the GPU (`--gpu-memory-utilization`, 0.9 by default) and fills what remains after the weights with cache blocks.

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

### Running open models yourself

The same model can be run by very different programs, and the choice follows from who uses it and on what hardware. Every runtime below speaks the OpenAI-compatible HTTP API, so application code written against one (see [13.20](../../13-llm-and-agent-engineering/20-the-ai-engineering-toolbox/README.md)) moves to another by changing a base URL.

```mermaid
flowchart TD
    Start([An open-weight model to run]):::client --> Who{"Who sends requests?"}:::note
    Who -->|"one developer, a laptop or desktop"| Local{"Command line or GUI?"}:::note
    Who -->|"many users, one or more data-centre GPUs"| Server{"Which hardware and team?"}:::note
    Local -->|"CLI and an API for apps"| Ollama["Ollama: pulls GGUF builds, default Q4_K_M, API on port 11434"]:::service
    Local -->|"desktop app, browse and compare files"| LMS["LM Studio: GGUF via llama.cpp (MLX on Apple silicon), server on port 1234"]:::service
    Local -->|"embedded in your own program"| LCPP["llama.cpp or llama-cpp-python"]:::service
    Server -->|"default choice, any recent GPU"| VLLM["vLLM: paged KV cache, continuous batching, FP8 and AWQ, speculative decoding"]:::infra
    Server -->|"heavy prefix sharing, structured output"| SGL["SGLang: RadixAttention prefix cache"]:::infra
    Server -->|"NVIDIA only, last 10 to 30 percent of speed"| TRT["TensorRT-LLM: fused kernels, FP8 and FP4, in-flight batching"]:::infra
    Ollama -->|"model larger than memory"| Spill["layers spill to CPU: tokens per second collapse"]:::risk
    VLLM -->|"KV blocks exhausted under load"| Preempt["requests preempted and recomputed: latency spikes"]:::risk
    TRT -.->|"for fleets, autoscaling and routing"| Fleet["14.14 LLM serving at scale"]:::note
    classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
    classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
    classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
    classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
    classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Local runtimes trade throughput for convenience and read GGUF files; server runtimes batch many users onto a GPU and read safetensors checkpoints; the red boxes are the two failures you will meet first.*

| Runtime | Model files | Built for | What it does with this chapter's ideas |
|---|---|---|---|
| Ollama | GGUF (its library tags are mostly Q4_K_M) | One user, quick local use and app prototyping | KV cache, quantized weights, optional quantized KV cache; little batching |
| LM Studio | GGUF; MLX on Apple silicon | A desktop GUI to find, compare and serve models | Lets you pick the quantization file, the context length and GPU offload per model |
| llama.cpp | GGUF | Embedding inference in your own program, CPUs, edge devices | All the GGUF formats of Step 4, speculative decoding with a draft model |
| vLLM | Hugging Face safetensors, including FP8, AWQ and GPTQ checkpoints | A shared server under load | PagedAttention (Step 11), continuous batching, prefix caching, FP8 KV cache, speculative decoding |
| SGLang | safetensors | Agent and multi-call workloads that reuse prompts | A radix-tree prefix cache, fast constrained decoding |
| TensorRT-LLM | safetensors, optimised per GPU | Peak throughput on NVIDIA GPUs | Fused attention and GEMM kernels, FP8 and NVFP4, in-flight batching, speculative decoding |

The local path is a few commands (as of December 2026; none of this runs in the book, because each one downloads gigabytes):

```bash
# no-run
ollama pull llama3.1:8b              # a Q4_K_M GGUF build of Llama 3.1 8B
ollama run llama3.1:8b "What is a KV cache?"
# The default context window is short: raise it in a Modelfile, then build a named variant.
printf 'FROM llama3.1:8b\nPARAMETER num_ctx 16384\nPARAMETER temperature 0.2\n' > Modelfile
ollama create llama8-16k -f Modelfile

lms get                               # LM Studio: search and download a model file
lms load <model> --context-length=16384 --gpu=max
lms server start                      # OpenAI-compatible server, http://localhost:1234/v1 by default
```

On a GPU server, vLLM takes the same decisions as command-line flags: which checkpoint (an FP8 or AWQ build sets the weight format), how much of the GPU to claim, the cache's precision and length, and an optional draft:

```bash
# no-run
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --kv-cache-dtype fp8 \
  --speculative-config '{"method": "draft_model", "model": "meta-llama/Llama-3.2-1B-Instruct", "num_speculative_tokens": 4}'
```

Other `method` values replace the draft model with an n-gram lookup (`ngram`), EAGLE-style heads trained for the target (`eagle3`) or a model's own multi-token-prediction layers (`mtp`). vLLM reports the accepted and drafted token counts in its metrics, which gives α for your traffic; set `num_speculative_tokens` from that measured α, as in exercise 4, and turn speculation off if α is low or the server is already compute-bound at a large batch (Step 3: verifying drafts costs arithmetic, which a busy server no longer has spare).

**GPU optimisation with TensorRT-LLM.** NVIDIA's library goes one level lower. It replaces PyTorch's general kernels with ones written for each GPU generation: attention, the matrix multiplies and the operations around them are *fused* so intermediate results stay in on-chip memory instead of making a round trip through HBM (the memory-bound argument of Step 3, applied inside one layer); the decode loop is captured as CUDA graphs so the CPU stops launching hundreds of small kernels per token; and FP8 and 4-bit floating-point (NVFP4, on Blackwell GPUs) matrix multiplies run on the tensor cores directly instead of dequantizing to 16 bits first, so low precision saves arithmetic as well as memory. Its Python API mirrors vLLM's:

```python
# no-run
from tensorrt_llm import LLM, SamplingParams

llm = LLM(model="nvidia/Qwen3-8B-FP8")        # a checkpoint quantized to FP8 with NVIDIA's Model Optimizer
for out in llm.generate(["The KV cache stores"], SamplingParams(temperature=0.8, top_p=0.95)):
    print(out.outputs[0].text)
```

and `trtllm-serve <model>` starts an OpenAI-compatible server. The cost is portability: it runs only on NVIDIA GPUs, and some features arrive for the newest generation first. Measure before switching: on many workloads a tuned vLLM is close enough, and the benchmark method of [14.14](../../14-ml-production/14-llm-serving-at-scale/README.md) (TTFT and time per output token at a target load, with output quality checked on the same run) is how to decide. What a kernel is and why fusion helps is in [14.4](../../14-ml-production/04-gpu-programming-basics/README.md).

## Common mistakes

- **Wrong positions after the cache.** The new token at step t must get position embedding t (or rotary angle t), not 0. The cache then looks fine but the logits drift; compare cached and uncached logits, as in Step 2, whenever you touch decoding code.
- **Forgetting the cache's memory.** A model that fits on a GPU can still run out of memory at long context or large batch: compute 2 · n_layers · n_kv · d_h · T · B · b before choosing a batch size.
- **Quantizing with one scale per tensor at 4 bits.** A single outlier sets the scale for millions of weights. Use per-channel or per-group scales, and measure the loss or task accuracy before and after, as in Step 4, rather than trusting a file name.
- **Resampling from p instead of the residual.** After a rejection, sampling from p (rather than max(0, p − q) normalised) over-weights tokens the draft already proposes, and the output no longer follows p (exercise 5). The point of the residual is to make up exactly the probability the acceptance step left out.
- **Judging a quantized model by its average loss.** Two formats with the same loss can change different numbers of answers (Step 12). Compare the quantized model with the original on your own prompts: KL divergence, top-1 agreement, and a read of the positions that moved most.
- **Planning memory for the weights only.** At long context or many concurrent users the KV cache is larger than the weights (Step 14). Plan both, count GiB rather than marketing GB, and leave headroom for the runtime.
- **Turning on speculative decoding without measuring α.** Acceptance depends on the draft, the target, the text and the temperature (Step 13). Read the accepted and drafted counts from the server, and switch speculation off where α is low or the GPU is already busy.
- **Draft and target with different tokenizers.** The target verifies draft *token ids*; they must come from the same vocabulary, which is why drafts are usually small models of the same family (some libraries can translate between tokenizers, at extra cost).

## Summary

- Decoding is memory-bound: each token reads all weights once, so time per token ≥ model bytes / memory bandwidth at batch size 1.
- A KV cache stores past keys and values; logits are identical, work per token drops from O(t) positions to 1, and memory is 2 · n_layers · n_kv · d_h · T · B · b bytes. MQA and GQA shrink it by sharing KV heads.
- Symmetric quantization: s = max|w| / (2^(b−1) − 1), code = round(w / s), error ≤ s / 2. Int8 weights are nearly lossless; int4 needs per-channel or per-group scales or calibration (GPTQ, AWQ).
- Speculative decoding: accept draft x with probability min(1, p(x)/q(x)), else resample from max(0, p − q); the output follows p exactly. Acceptance rate α = Σ min(p, q).
- Expected tokens per target pass with γ drafts: (1 − α^(γ+1)) / (1 − α).
- Judge a quantized model by its distance from the original: mean and tail KL divergence and top-1 agreement. Equal losses can hide different numbers of changed predictions.
- Acceptance α depends on the draft (more context, more agreement), the text (it varies by position) and the temperature; measure it on your traffic before choosing γ.
- Memory = weights (parameters × bits per weight / 8) + KV cache (per sequence) + runtime allowance. At long context or high concurrency the cache dominates, which is why an FP8 KV cache and paged allocation matter.
- Local runtimes (Ollama, LM Studio, llama.cpp) read GGUF and serve one user; server runtimes (vLLM, SGLang, TensorRT-LLM) read safetensors and batch many. All speak the OpenAI-compatible API.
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
- Dutta, A., Krishnan, S., Kwatra, N., Ramjee, R. (2024). Accuracy is not all you need. *NeurIPS 2024*. https://arxiv.org/abs/2407.09141
- Li, Y., Wei, F., Zhang, C., Zhang, H. (2024). EAGLE: speculative sampling requires rethinking feature uncertainty. *ICML 2024*. https://arxiv.org/abs/2401.15077
- Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). The Llama 3 herd of models. https://arxiv.org/abs/2407.21783
- vLLM project. *Speculative decoding* and *Quantization* documentation. https://docs.vllm.ai/en/stable/features/speculative_decoding/
- Ollama. *Modelfile reference*. https://github.com/ollama/ollama/blob/main/docs/modelfile.md
- LM Studio. *lms command-line interface*. https://lmstudio.ai/docs/cli
- NVIDIA. *TensorRT-LLM quick start guide*. https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html
- Ma, S., Wang, H., Ma, L., et al. (2024). The era of 1-bit LLMs: all large language models are in 1.58 bits. https://arxiv.org/abs/2402.17764
- Yang, N., Ge, T., Wang, L., et al. (2023). Inference with reference: lossless acceleration of large language models. https://arxiv.org/abs/2304.04487
- Santilli, A., Severino, S., Postolache, E., et al. (2023). Accelerating transformer inference for translation via parallel decoding. *ACL 2023*. https://arxiv.org/abs/2305.10427
- Song, Y., Meng, C., Liao, R., Ermon, S. (2021). Accelerating feedforward computation via parallel nonlinear equation solving. *ICML 2021*. https://arxiv.org/abs/2002.03629
- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., Dao, T. (2024). Medusa: simple LLM inference acceleration framework with multiple decoding heads. *ICML 2024*. https://arxiv.org/abs/2401.10774
- Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., Gholami, A. (2024). KVQuant: towards 10 million context length LLM inference with KV cache quantization. https://arxiv.org/abs/2401.18079
