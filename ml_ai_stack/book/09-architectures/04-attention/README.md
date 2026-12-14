# 9.4 Attention

> Track: **Core** · Time: ~75 min · Prerequisites: [9.3 RNNs and LSTMs](../03-rnns-and-lstms/README.md), [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)
>
> You will be able to: compute attention by hand, implement scaled dot-product attention with causal and padding masks and multi-head attention in NumPy that match `torch.nn.functional.scaled_dot_product_attention` and `torch.nn.MultiheadAttention` to 1e-12, and explain the √d_k scaling and the quadratic cost.

**Origin.** Attention entered deep learning in neural machine translation: [Bahdanau, Cho and Bengio (2015)](#references) let an RNN decoder look back at all encoder states instead of a single summary vector, and [Luong et al. (2015)](#references) simplified the scoring to a dot product. [Vaswani et al. (2017)](#references) then built the Transformer from attention alone, introducing scaled dot-product attention and multi-head attention in the form used today.

## Why this matters

The encoder-decoder RNNs of 2014 ([Sutskever et al. 2014](#references); [Cho et al. 2014](#references)) squeezed a whole source sentence into one fixed-size vector before translating it, and quality dropped on long sentences. Attention removed that bottleneck: at every output step the model computes which inputs are relevant and reads a weighted mix of them. Every large language model today is a stack of attention layers, so its cost (quadratic in sequence length), its masks (which decide what a model may see) and its numerics (why we divide by √d_k) are things you will meet in every chapter of [Part 12](../../12-llms/01-language-modeling/README.md).

## Intuition

Think of a dictionary lookup that is soft. You have a **query** (what you are looking for), a set of **keys** (labels on the stored items) and **values** (the items themselves). A hard lookup returns the value whose key equals the query. Attention instead scores every key by its similarity to the query, turns the scores into weights that sum to 1 with a softmax, and returns the weighted average of the values.

A worked example with d = 2:

```text
query q = [1, 0]
keys    k1 = [1, 0]   k2 = [0, 1]   k3 = [1, 1]
values  v1 = 10       v2 = 20       v3 = 50
```

1. Dot products q·k: 1, 0, 1.
2. Divide by √d = √2: 0.7071, 0, 0.7071.
3. Softmax: e^0.7071 = 2.028, e^0 = 1, so the weights are 2.028/5.056 = 0.401, 1/5.056 = 0.198, 0.401.
4. Output: 0.401·10 + 0.198·20 + 0.401·50 = 28.02.

The output leans towards the values whose keys point the same way as the query. Nothing here is learned yet; in a network, the queries, keys and values are learned linear projections of the inputs.

**Self-attention** is the case where queries, keys and values all come from the same sequence: every token looks at every other token and builds a new representation of itself from what it finds. **Cross-attention** takes queries from one sequence (the decoder's output so far) and keys and values from another (the encoded source sentence).

```mermaid
flowchart LR
    X["inputs X<br/>(T × E)"] --> Q["Q = X W_q"]
    X --> K["K = X W_k"]
    X --> V["V = X W_v"]
    Q --> S["scores Q Kᵀ / √d_k<br/>(T × T)"]
    K --> S
    S --> M["+ mask<br/>(−∞ where blocked)"]
    M --> P["softmax per row"]
    P --> O["weights · V"]
    V --> O
    O --> Y["outputs (T × d_v)"]
```

## The idea, precisely

**Scaled dot-product attention.** For queries Q (T_q × d_k), keys K (T_k × d_k) and values V (T_k × d_v),

```text
Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) V
```

where the softmax runs along each row, so each query's weights over the T_k keys sum to 1. The output has one row of size d_v per query.

**Why divide by √d_k.** Suppose the entries of q and k are independent with mean 0 and variance 1. Then q·k = Σ_{i=1}^{d_k} q_i k_i is a sum of d_k terms, each with mean 0 and variance E[q_i² k_i²] = E[q_i²]E[k_i²] = 1. Variances of independent terms add, so Var(q·k) = d_k and the typical score is about √d_k in size. For d_k = 512 that is about 23: the softmax of numbers spread that widely is almost one-hot. The softmax's Jacobian, diag(p) − p pᵀ, is then nearly zero, so almost no gradient flows through it. Dividing by √d_k brings the variance back to 1 whatever the head size ([Vaswani et al. 2017](#references), footnote 4).

**Masks.** A mask sets chosen scores to −∞ before the softmax, so their weights become exactly 0.

- A **causal mask** blocks key j for query i whenever j > i. A language model trained to predict the next token must not see it, and with this mask every position of a sequence can be trained in parallel without cheating.
- A **padding mask** blocks keys that are padding in a batch of sequences of different lengths.

**Multi-head attention.** One attention pattern per layer is limiting: a token may need to look at the previous word for grammar and at a distant name for meaning. With model width E and h heads of size d = E/h, project the inputs h times, run attention in each head separately, concatenate and project back:

```text
head_j = Attention(X_q W_q^(j), X_k W_k^(j), X_v W_v^(j))       W^(j) of shape (E × d)
MultiHead = Concat(head_1, ..., head_h) W_o                       W_o of shape (E × E)
```

In code, the h projections of size d are one E × E matrix whose output is reshaped into h pieces, so multi-head attention costs about the same as single-head attention of width E.

**Additive attention.** Bahdanau et al. scored a decoder state q against an encoder state k with a small network, `score(q, k) = w_vᵀ tanh(W_q q + W_k k)`. The dot product is cheaper and maps onto matrix multiplies, which is why it won.

**Attention in a recurrent encoder-decoder.** In the encoder-decoder of [9.3](../03-rnns-and-lstms/README.md) the encoder RNN reads the input and the decoder RNN starts from its final hidden state, so the whole input must fit into one vector of H numbers. Bahdanau attention gives the decoder access to *all* encoder states h₁ ... h_T. At decoder step i, the previous decoder state s_{i−1} is scored against every encoder state with the additive score, the scores are turned into weights by a softmax over the encoder positions, and the context vector c_i is the weighted sum:

```text
e_ij = vᵀ tanh(W_s s_{i−1} + W_h h_j),     α_i = softmax_j(e_ij),     c_i = Σ_j α_ij h_j
s_i  = GRU([embedding(y_{i−1}); c_i], s_{i−1}),     output logits from [s_i; c_i]
```

The weights α_ij, collected for all output steps, form an (T_dec × T_enc) **alignment matrix**: row i says which input positions produced output i. For translation it is roughly diagonal with reorderings; for reversing a sequence it must be anti-diagonal. Training uses *teacher forcing*, the decoder receives the true previous token y_{i−1} rather than its own guess, and decoding at test time is *greedy*: feed back the most likely token.

**No notion of order.** Self-attention treats its inputs as a set: permute the input tokens and the outputs are permuted the same way, with the same values. Word order has to be injected separately, with positional encodings ([9.5](../05-transformer-from-scratch/README.md)).

**Cost.** Q Kᵀ has T_q·T_k entries and each takes d_k multiply-adds; multiplying by V costs the same again. For self-attention over T tokens that is 2·T²·d per head: doubling the context quadruples the attention cost, and storing the T × T weights naively needs T² numbers per head.

## Build it

The code is in [`src/attention_core.py`](src/attention_core.py).

### Step 1: the worked example

```python
import numpy as np

def softmax(a, axis=-1):
    a = a - a.max(axis=axis, keepdims=True)      # subtracting the max avoids overflow, same result
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)

def attention(q, k, v, mask=None):
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)  # True = allowed
    w = softmax(scores)
    return w @ v, w

q = np.array([[1.0, 0.0]])
k = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
v = np.array([[10.0], [20.0], [50.0]])
out, w = attention(q, k, v)
print("weights:", w.round(3), " output:", out.round(2))
```

```text
weights: [[0.401 0.198 0.401]]  output: [[28.02]]
```

### Step 2: check against PyTorch

`torch.nn.functional.scaled_dot_product_attention` (SDPA) is PyTorch's fused implementation. It accepts any leading batch and head dimensions.

```python
import torch
torch.set_num_threads(1)   # one thread keeps the trained numbers identical across machines
import torch.nn.functional as F

rng = np.random.default_rng(0)
Q, K, V = rng.normal(size=(2, 3, 5, 4)), rng.normal(size=(2, 3, 7, 4)), rng.normal(size=(2, 3, 7, 6))
ours, w = attention(Q, K, V)
ref = F.scaled_dot_product_attention(torch.tensor(Q), torch.tensor(K), torch.tensor(V)).numpy()
print("output shape:", ours.shape, " matches SDPA:", np.allclose(ours, ref, atol=1e-12))
print("rows of weights sum to 1:", np.allclose(w.sum(-1), 1.0))
```

```text
output shape: (2, 3, 5, 6)  matches SDPA: True
rows of weights sum to 1: True
```

Shape (2, 3, 5, 6): batch 2, 3 heads, 5 queries, values of size 6.

### Step 3: why the √d_k

Draw random unit-variance queries and keys and look at the spread of the raw and scaled scores, and at how peaked the resulting softmax is.

```python
print(f"{'d_k':>5} {'std raw':>8} {'std scaled':>10} {'max weight raw':>14} {'max weight scaled':>17}")
for d in [4, 64, 512]:
    qs, ks = rng.normal(size=(1000, d)), rng.normal(size=(1000, 16, d))
    raw = np.einsum("nd,nkd->nk", qs, ks)            # 1000 queries, 16 keys each
    scaled = raw / np.sqrt(d)
    print(f"{d:5d} {raw.std():8.2f} {scaled.std():10.2f} "
          f"{softmax(raw).max(-1).mean():14.3f} {softmax(scaled).max(-1).mean():17.3f}")
```

```text
  d_k  std raw std scaled max weight raw max weight scaled
    4     2.01       1.00          0.435             0.241
   64     8.06       1.01          0.844             0.245
  512    22.35       0.99          0.939             0.242
```

The raw standard deviation grows like √d_k (√4 = 2, √64 = 8, √512 ≈ 22.6), and with d_k = 512 the softmax puts 94% of its weight on a single key on average: it has nearly saturated. The scaled scores have variance 1 at every size and keep a stable, soft distribution.

### Step 4: masks

```python
from attention_core import causal_mask

print(causal_mask(4).astype(int))
x = rng.normal(size=(1, 4, 3))
out_c, w_c = attention(x, x, x, causal_mask(4))
print(w_c[0].round(2))
ref = F.scaled_dot_product_attention(*(torch.tensor(a) for a in (x, x, x)), is_causal=True).numpy()
print("matches SDPA with is_causal=True:", np.allclose(out_c, ref, atol=1e-12))
```

```text
[[1 0 0 0]
 [1 1 0 0]
 [1 1 1 0]
 [1 1 1 1]]
[[1.   0.   0.   0.  ]
 [0.09 0.91 0.   0.  ]
 [0.39 0.27 0.34 0.  ]
 [0.13 0.37 0.2  0.3 ]]
matches SDPA with is_causal=True: True
```

The first token can only attend to itself, so its weight is 1. Every row still sums to 1 over the keys it may see.

### Step 5: multi-head attention against `nn.MultiheadAttention`

`MultiHeadAttention` in `src/` stores its parameters exactly as PyTorch does: `in_proj_weight` stacks W_q, W_k, W_v into one (3E × E) matrix, and `out_proj` is W_o. We copy our random weights into a PyTorch module and compare, once for cross-attention with a padding mask and once for causal self-attention.

```python
from torch import nn
from attention_core import MultiHeadAttention

E, heads = 8, 2
mha = MultiHeadAttention(E, heads, np.random.default_rng(1))
mha.in_proj_bias = rng.normal(size=3 * E)
mha.out_proj_bias = rng.normal(size=E)

ref_mha = nn.MultiheadAttention(E, heads, batch_first=True).double()
with torch.no_grad():
    ref_mha.in_proj_weight.copy_(torch.tensor(mha.in_proj_weight))
    ref_mha.in_proj_bias.copy_(torch.tensor(mha.in_proj_bias))
    ref_mha.out_proj.weight.copy_(torch.tensor(mha.out_proj_weight))
    ref_mha.out_proj.bias.copy_(torch.tensor(mha.out_proj_bias))

x = rng.normal(size=(2, 5, E))                 # 2 sequences of 5 tokens (decoder side)
memory = rng.normal(size=(2, 7, E))            # 2 sequences of 7 tokens (encoder side)
pad = np.zeros((2, 7), dtype=bool)
pad[1, 4:] = True                              # the second memory sequence has only 4 real tokens

o, w = mha(x, memory, memory, key_padding_mask=pad)
ro, rw = ref_mha(*(torch.tensor(a) for a in (x, memory, memory)), key_padding_mask=torch.tensor(pad))
print("cross-attention matches:", np.allclose(o, ro.detach().numpy(), atol=1e-12),
      np.allclose(w, rw.detach().numpy(), atol=1e-12))
print("weight on padding keys:", w[1, :, 4:].max())

o, w = mha(x, x, x, attn_mask=causal_mask(5))
ro, rw = ref_mha(*(torch.tensor(a) for a in (x, x, x)), attn_mask=torch.tensor(~causal_mask(5)))
print("causal self-attention matches:", np.allclose(o, ro.detach().numpy(), atol=1e-12))
```

```text
cross-attention matches: True True
weight on padding keys: 0.0
causal self-attention matches: True
```

Note the `~` in the last call: for a boolean `attn_mask`, `nn.MultiheadAttention` uses **True = blocked**, the opposite of SDPA's True = allowed. Its `key_padding_mask` also uses True = ignore. Mixing these conventions up is a classic silent bug (the model trains, but may look at the future).

### Step 6: attention ignores order

```python
x = rng.normal(size=(1, 6, E))
perm = np.array([3, 0, 5, 1, 4, 2])
out, _ = mha(x, x, x)
out_perm, _ = mha(x[:, perm], x[:, perm], x[:, perm])
print("shuffling the inputs just shuffles the outputs:", np.allclose(out_perm, out[:, perm], atol=1e-12))
```

```text
shuffling the inputs just shuffles the outputs: True
```

"dog bites man" and "man bites dog" would get the same set of output vectors. The next chapter adds positional information to fix this.

### Step 7: a GRU encoder-decoder, with and without attention

`Seq2SeqGRU` is a GRU encoder and a GRU decoder (hidden size 64) trained with teacher forcing to reverse a sequence of digits, the task of [9.5](../05-transformer-from-scratch/README.md), at lengths 5, 10 and 20. With `use_attention=False` the decoder sees the input only through the encoder's final state. We train each model for 1,500 Adam steps on fresh batches of 64 and report greedy-decoding accuracy on 1,000 new sequences (chance for a whole sequence is 10⁻ᴸ). This takes about two minutes.

```python
import torch
from gru_attention import Seq2SeqGRU, AdditiveAttention, train_reversal_gru, reversal_accuracy_gru, reversal_data

models = {}
print(f"{'length':>6} {'no attention: token / sequence':>32} {'attention: token / sequence':>30}")
for length in (5, 10, 20):
    row = []
    for att in (False, True):
        model, losses = train_reversal_gru(att, length, steps=1500)
        models[(att, length)] = model
        row.append(reversal_accuracy_gru(model, length))
    print(f"{length:>6} {row[0][0]:>20.3f} / {row[0][1]:<9.3f} {row[1][0]:>18.3f} / {row[1][1]:<9.3f}")
```

Expected output:

```text
length   no attention: token / sequence    attention: token / sequence
     5                0.986 / 0.957                  1.000 / 1.000    
    10                0.869 / 0.561                  0.999 / 0.999    
    20                0.383 / 0.001                  0.962 / 0.905    
```

Without attention, accuracy collapses as the sequence grows: by length 20 the whole-sequence accuracy is essentially zero (0.001) (a token accuracy of 0.38 is far above the 0.1 of guessing, but one wrong digit spoils the sequence). The single 64-number vector cannot hold 20 digits in order. With attention each output step looks up the one input position it needs, so length hardly matters. The learned alignment is the anti-diagonal; print it for the length-10 attention model on one sequence (weights rounded to one decimal, rows are output steps, columns input positions):

```python
model = models[(True, 10)]
src, _, tgt = reversal_data(1, 10, torch.Generator().manual_seed(5))
pred, weights = model.greedy_decode(src, 10)
print("input  :", src[0].tolist())
print("output :", pred[0].tolist(), "| reversed input:", src[0].flip(0).tolist())
print("alignment matrix (row = output step, column = input position):")
for row in weights[0]:
    print(" ".join(f"{v:.1f}" for v in row.tolist()))
print("argmax input position per output step:", weights[0].argmax(1).tolist())
print("each row sums to 1:", bool(torch.allclose(weights.sum(-1), torch.ones(1, 10), atol=1e-5)))
```

Expected output:

```text
input  : [1, 4, 7, 5, 6, 0, 2, 3, 8, 4]
output : [4, 8, 3, 2, 0, 6, 5, 7, 4, 1] | reversed input: [4, 8, 3, 2, 0, 6, 5, 7, 4, 1]
alignment matrix (row = output step, column = input position):
0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0
0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.1 0.9
0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.9 0.0
0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.8 0.1 0.0
0.0 0.0 0.0 0.0 0.0 0.1 0.9 0.0 0.0 0.0
0.0 0.0 0.0 0.0 0.0 0.9 0.0 0.0 0.0 0.0
0.0 0.0 0.0 0.0 0.9 0.0 0.0 0.0 0.0 0.0
0.0 0.0 0.0 0.9 0.0 0.0 0.0 0.0 0.0 0.0
0.0 0.1 0.8 0.0 0.0 0.0 0.0 0.0 0.0 0.0
0.1 0.6 0.2 0.0 0.0 0.0 0.0 0.0 0.0 0.0
argmax input position per output step: [9, 9, 8, 7, 6, 5, 4, 3, 2, 1]
each row sums to 1: True
```

The weights lie along the anti-diagonal: the first output step reads the end of the input and the last output step the beginning, with each row sharply peaked and summing to 1. It is shifted by one column (output step 2 peaks at input position 8, not 7; the argmax list reads 9, 9, 8, ..., 1). One reading: the encoder reads left to right, so its state at position j has already absorbed the digits before j, and the model is free to read the digit it needs from the neighbouring state. Attention made the model *interpretable* here: the matrix is a picture of the algorithm. The cost is that the decoder now does T_enc extra work per output step, and the sequential decoder loop cannot be parallelized across time, which is what the Transformer of [9.5](../05-transformer-from-scratch/README.md) changed.

## Use it

In real models you call `F.scaled_dot_product_attention` (or a module that calls it). It dispatches to fused kernels such as FlashAttention ([Dao et al. 2022](#references)), which compute exactly the same result in tiles without ever storing the T × T weight matrix. That matters because the matrix grows quadratically:

```python
from attention_core import attention_flops

print(f"{'T':>8} {'MACs per head (d=128)':>22} {'weights per head, fp16':>23}")
for T_ in [1_024, 8_192, 131_072]:
    gib = T_ * T_ * 2 / 2**30
    print(f"{T_:8,d} {attention_flops(T_, 128):22.2e} {gib:20.3f} GiB")
```

```text
       T  MACs per head (d=128)  weights per head, fp16
   1,024               2.68e+08                0.002 GiB
   8,192               1.72e+10                0.125 GiB
 131,072               4.40e+12               32.000 GiB
```

Per head and per layer: a model with 32 heads would need 32 times that just to store one layer's weights at 131,072 tokens. A fused kernel needs memory linear in T instead; the compute stays quadratic.

SDPA also accepts `is_causal=True` (faster than passing an explicit mask), boolean or additive float masks, `dropout_p` for attention dropout during training, and `enable_gqa=True` for grouped-query attention, where several query heads share one key/value head to save memory at inference (exercise 4).

## Common mistakes

- **Opposite mask conventions.** SDPA's boolean `attn_mask`: True = attend. `nn.MultiheadAttention`'s boolean `attn_mask` and `key_padding_mask`: True = blocked. Test a new model by changing a future token and checking that earlier outputs do not move (the tests in [`tests/test_attention.py`](tests/test_attention.py) do this).
- **Forgetting the scale.** Without 1/√d_k, attention tends to train with small heads and to stall with large ones, because the softmax saturates (learned projections can partly rescale, but the default start is bad).
- **A fully masked row.** If padding blocks every key for some query, the softmax of all −∞ is 0/0 = NaN, and NaNs spread through the whole batch. Keep at least one key visible (for example the token itself) or zero out such rows explicitly.
- **Softmax over the wrong axis.** Weights must sum to 1 over keys (the last axis of Q Kᵀ), not over queries. Check `w.sum(-1)`.
- **Assuming attention knows positions.** Without positional information a Transformer cannot tell word order, as Step 6 shows.

## Summary

- Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V: a soft lookup that returns a weighted average of values, weighted by query-key similarity.
- Scaling by √d_k keeps the scores at variance 1 (a dot product of d_k unit-variance terms has variance d_k), so the softmax does not saturate.
- Masks set scores to −∞: causal masks block the future, padding masks block filler tokens. Conventions for True differ between PyTorch APIs.
- Multi-head attention runs h attentions of width E/h in parallel and mixes them with W_o, at about the cost of one.
- Self-attention is permutation-equivariant and costs O(T²·d) per head: quadratic in sequence length.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR 2015*. https://arxiv.org/abs/1409.0473
- Luong, M.-T., Pham, H., Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. *EMNLP 2015*. https://arxiv.org/abs/1508.04025
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1706.03762
- Sutskever, I., Vinyals, O., Le, Q. V. (2014). Sequence to sequence learning with neural networks. *Advances in Neural Information Processing Systems 27*. https://arxiv.org/abs/1409.3215
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*. https://arxiv.org/abs/1406.1078
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *Advances in Neural Information Processing Systems 35*. https://arxiv.org/abs/2205.14135
- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., Sanghai, S. (2023). GQA: Training generalized multi-query Transformer models from multi-head checkpoints. *EMNLP 2023*. https://arxiv.org/abs/2305.13245
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*, Manning. Chapter 3, "Coding attention mechanisms".
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*, O'Reilly. Chapter 3, "Looking Inside Large Language Models".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*, O'Reilly. Chapter 14, "Natural Language Processing with RNNs and Attention" (encoder-decoder with attention).
- PyTorch documentation: `torch.nn.functional.scaled_dot_product_attention` and `torch.nn.MultiheadAttention`. https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
