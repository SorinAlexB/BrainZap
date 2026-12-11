# 9.5 The Transformer from scratch

> Track: **Core** · Time: ~90 min · Prerequisites: [9.4 Attention](../04-attention/README.md), [8.9 Batch norm and layer norm](../../08-deep-learning-core/09-normalization/README.md), [9.2 Modern CNNs and residual networks](../02-modern-cnns-and-resnets/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: build a complete encoder-decoder Transformer (positional encodings, layer norm, encoder and decoder layers, masks, greedy decoding) that matches `torch.nn.Transformer` to 1e-12, count its parameters by hand, and train it to reverse digit sequences with over 98% exact-match accuracy in about 30 seconds on a CPU.

**Origin.** [Vaswani et al. (2017)](#references), a team at Google, proposed the Transformer in "Attention is all you need": an encoder-decoder for machine translation with no recurrence and no convolution, only attention, feed-forward layers, residual connections and layer normalization. It set new BLEU records on the WMT 2014 English-German and English-French benchmarks while training much faster than recurrent models.

## Why this matters

Every model in [Part 12](../../12-llms/01-language-modeling/README.md) is a Transformer or a close variant: BERT is its encoder alone, GPT is its decoder alone, and vision Transformers feed it image patches. When a large model misbehaves you need to know where each piece sits: whether layer norm comes before or after the residual add, which mask the decoder uses, how positions enter, what the decoder is fed during training versus generation. These details are small in code and large in effect. A wrong mask lets a model read the answer during training and fail at test time; a missing positional encoding makes "dog bites man" and "man bites dog" identical.

## Intuition

[9.4](../04-attention/README.md) built multi-head attention: each token builds a new vector from a weighted average of the others. The Transformer wraps that operation in a repeating **layer** and stacks the layers.

An **encoder layer** does two things to every token vector:

1. **Mix** information across tokens with self-attention.
2. **Think** about each token on its own with a small two-layer MLP, the **feed-forward network** (FFN), applied identically at every position.

Each of the two steps is wrapped in a **residual connection** (add the input back, as in ResNets) and a **layer normalization** (rescale each vector to mean 0, variance 1). Residuals let a deep stack start close to the identity and keep gradients flowing; layer norm keeps the scale of the vectors stable from layer to layer.

A **decoder layer** has the same parts plus one: after its own self-attention, it uses **cross-attention** to read the encoder's output. Its self-attention is **causal**: position i may only look at positions up to i, so the decoder can be trained to predict every next token in parallel without seeing it.

```mermaid
flowchart TB
    S["source tokens"] --> SE["embedding × √d + positions"]
    SE --> E1["encoder layer: self-attention → add & norm → FFN → add & norm"]
    E1 --> EN["× N layers"]
    EN --> MEM["memory: one vector per source token"]
    T["target tokens, shifted right (BOS first)"] --> TE["embedding × √d + positions"]
    TE --> D1["decoder layer: causal self-attention → add & norm → cross-attention to memory → add & norm → FFN → add & norm"]
    MEM --> D1
    D1 --> DN["× N layers"]
    DN --> OUT["linear → softmax over the vocabulary"]
```

Training uses **teacher forcing**: to learn to output `7 3 9`, the decoder is fed `BOS 7 3` and trained to predict `7 3 9`, one prediction per position, all in one forward pass. At generation time there is no correct answer to feed, so the decoder runs once per output token and is fed its own previous predictions.

The running example of this chapter is a task an RNN finds hard and a Transformer finds easy: **reverse a sequence of 8 digits**. To produce output position i the decoder must look up source position 7 − i, which is exactly what attention does.

## The idea, precisely

Write E (also called d_model) for the width of every token vector, h for the number of heads, d_ff for the hidden width of the FFN and N for the number of layers. The paper's base model has E = 512, h = 8, d_ff = 2048, N = 6.

**Embeddings.** Each token id indexes a row of a learned table of shape (vocabulary × E). The paper multiplies the embedding by √E before adding positions, and shares one table between the source embedding, the target embedding and the output layer.

**Sinusoidal positional encoding.** Attention ignores order ([9.4](../04-attention/README.md), Step 6), so position is added to the input. For position pos and i = 0, …, E/2 − 1,

```text
PE[pos, 2i]     = sin(pos · ω_i)
PE[pos, 2i + 1] = cos(pos · ω_i)        with ω_i = 1 / 10000^(2i / E)
```

Each pair of coordinates is a clock hand turning at its own speed, from one radian per position (ω_0 = 1) down to about 1/10000 radian per position. Two facts follow from sin and cos addition formulas:

- PE[pos + k] is a fixed linear function (a rotation of every pair by k·ω_i) of PE[pos], the same for every pos. The paper chose sinusoids hoping this makes relative offsets easy to learn (exercise 2).
- The dot product PE[p] · PE[p + k] = Σ_i cos(k ω_i) depends only on the offset k, not on p.

The paper reports that learned position embeddings worked about as well. As of 2025, most open LLMs use rotary embeddings (RoPE) instead ([12.10](../../12-llms/10-long-context/README.md)).

**Layer normalization** ([Ba et al. 2016](#references)) normalizes each token vector x ∈ R^E over its own E coordinates:

```text
LN(x) = γ ⊙ (x − μ) / sqrt(σ² + ε) + β,     μ = (1/E) Σ_j x_j,   σ² = (1/E) Σ_j (x_j − μ)²
```

with learned γ, β ∈ R^E and ε = 10⁻⁵. Unlike batch norm it uses no batch statistics, so it behaves the same in training and inference and for any sequence length.

**Feed-forward network**, applied to each position separately:

```text
FFN(x) = W_2 ReLU(W_1 x + b_1) + b_2,     W_1: d_ff × E,  W_2: E × d_ff
```

**Residual + norm, two placements.** The paper uses **post-LN**: x ← LN(x + Sublayer(x)). Most models since GPT-2 use **pre-LN**: x ← x + Sublayer(LN(x)), plus one final LN after the last layer. With pre-LN there is an un-normalized path from input to output through the residual adds, and [Xiong et al. (2020)](#references) showed that this makes gradients at initialization better behaved, so deep pre-LN models train without the learning-rate warmup that post-LN needs. Our code supports both (`norm_first`).

**Encoder layer** (post-LN form), for input X of shape (T_src × E):

```text
H = LN_1( X + MHA(X, X, X) )
Y = LN_2( H + FFN(H) )
```

**Decoder layer**, for target vectors Z (T_tgt × E) and encoder output M (the **memory**, T_src × E):

```text
A = LN_1( Z + MHA(Z, Z, Z, causal mask) )
B = LN_2( A + MHA(A, M, M) )            queries from the decoder, keys and values from the encoder
Y = LN_3( B + FFN(B) )
```

**Output and loss.** A final linear layer maps each decoder vector to vocabulary logits, and the loss is the cross-entropy between position i's logits and target token i, averaged over positions. With the target `y_1 … y_n`, the decoder input is `BOS y_1 … y_{n−1}` (the target shifted right by one), so position i predicts y_i having seen only BOS and y_1 … y_{i−1}.

**Counting parameters.** Multi-head attention has four E × E matrices plus four bias vectors: 4E² + 4E. The FFN has 2·E·d_ff + d_ff + E. A layer norm has 2E. So

```text
encoder layer = (4E² + 4E) + (2·E·d_ff + d_ff + E) + 2·2E
decoder layer = 2(4E² + 4E) + (2·E·d_ff + d_ff + E) + 3·2E
```

For our toy model, E = 64, d_ff = 128: 33,472 per encoder layer and 50,240 per decoder layer. Exercise 1 turns this into a function and applies it to the paper's model. Note that the number of heads does not appear: splitting E into heads changes what the layer computes, not how many weights it has.

**Training recipe of the paper.** Adam with β_2 = 0.98, a learning rate that warms up linearly for 4,000 steps and then decays like 1/√step (exercise 3), dropout 0.1 and label smoothing 0.1 (exercise 4). The base model trained for 100,000 steps, about 12 hours on 8 GPUs.

## Build it

The code is in [`src/transformer_tiny.py`](src/transformer_tiny.py). Attention, layer norm, positional encodings and the layers are written out; only `nn.Linear`, `nn.Embedding` and `nn.Parameter` come from PyTorch. Parameter names copy PyTorch's, so weights can be moved across and the two implementations compared.

### Step 1: positional encodings

```python
import torch
from torch import nn
from transformer_tiny import sinusoidal_positions

pe = sinusoidal_positions(50, 16).double()
print("shape:", tuple(pe.shape))
print("PE[1, :6] =", pe[1, :6].numpy().round(4))
print("PE[p] . PE[p + 3] for p = 0, 10, 40:", [round((pe[p] @ pe[p + 3]).item(), 4) for p in (0, 10, 40)])
print("PE[p] . PE[p + 9] for p = 0, 10, 40:", [round((pe[p] @ pe[p + 9]).item(), 4) for p in (0, 10, 40)])
```

```text
shape: (50, 16)
PE[1, :6] = [0.8415 0.5403 0.311  0.9504 0.0998 0.995 ]
PE[p] . PE[p + 3] for p = 0, 10, 40: [5.5431, 5.5431, 5.5431]
PE[p] . PE[p + 9] for p = 0, 10, 40: [3.7091, 3.7091, 3.7091]
```

At position 1 the first pair is (sin 1, cos 1) = (0.8415, 0.5403) and the second turns more slowly, ω_1 = 10000^(−2/16) ≈ 0.316. The dot product between two positions depends only on how far apart they are, and here it falls as they move apart: 8 (the number of pairs) at offset 0, 5.5431 at offset 3, 3.7091 at offset 9. Check one value by hand: the offset-3 value is Σ cos(3ω_i) over the eight pairs.

### Step 2: layer norm

```python
from transformer_tiny import LayerNorm

torch.manual_seed(0)
x = torch.randn(3, 5, 16, dtype=torch.float64) * 4 + 2
ln = LayerNorm(16).double()
with torch.no_grad():
    ln.weight.copy_(torch.randn(16))
    ln.bias.copy_(torch.randn(16))
ref = nn.LayerNorm(16).double()
ref.load_state_dict(ln.state_dict())
y = LayerNorm(16).double()(x)
print("matches nn.LayerNorm:", torch.allclose(ln(x), ref(x), atol=1e-12))
print("per-token mean and std after LN (gamma = 1, beta = 0):",
      round(y.mean(-1).abs().max().item(), 12), round(y.std(-1, unbiased=False).mean().item(), 4))
```

```text
matches nn.LayerNorm: True
per-token mean and std after LN (gamma = 1, beta = 0): 0.0 1.0
```

### Step 3: encoder and decoder layers against PyTorch

PyTorch's `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer` implement the same equations. Because our parameter names match theirs, `load_state_dict` copies all weights across. We turn dropout off and compare both layer-norm placements.

```python
from transformer_tiny import EncoderLayer, DecoderLayer

E, H, FF = 16, 4, 32
x = torch.randn(3, 5, E, dtype=torch.float64)       # encoder input: batch 3, 5 tokens
z = torch.randn(3, 6, E, dtype=torch.float64)       # decoder input: batch 3, 6 tokens
causal = nn.Transformer.generate_square_subsequent_mask(6, dtype=torch.float64)
for norm_first in (False, True):
    ref_enc = nn.TransformerEncoderLayer(E, H, FF, dropout=0.0, batch_first=True, norm_first=norm_first)
    ref_dec = nn.TransformerDecoderLayer(E, H, FF, dropout=0.0, batch_first=True, norm_first=norm_first)
    ref_enc, ref_dec = ref_enc.double().eval(), ref_dec.double().eval()
    enc, dec = EncoderLayer(E, H, FF, norm_first).double(), DecoderLayer(E, H, FF, norm_first).double()
    enc.load_state_dict(ref_enc.state_dict())
    dec.load_state_dict(ref_dec.state_dict())
    err_enc = (enc(x) - ref_enc(x)).abs().max().item()
    err_dec = (dec(z, x) - ref_dec(z, x, tgt_mask=causal, tgt_is_causal=True)).abs().max().item()
    print(f"{'pre-LN ' if norm_first else 'post-LN'}: encoder error below 1e-12: {err_enc < 1e-12}, decoder error below 1e-12: {err_dec < 1e-12}")
print("causal mask given to PyTorch (0 = allowed, -inf = blocked), first rows:")
print(causal[:3, :4])
```

```text
post-LN: encoder error below 1e-12: True, decoder error below 1e-12: True
pre-LN : encoder error below 1e-12: True, decoder error below 1e-12: True
causal mask given to PyTorch (0 = allowed, -inf = blocked), first rows:
tensor([[0., -inf, -inf, -inf],
        [0., 0., -inf, -inf],
        [0., 0., 0., -inf]], dtype=torch.float64)
```

Agreement to rounding error in float64 (the exact errors, around 1e-16, vary with the machine, so the code prints only the comparison). PyTorch here takes an additive float mask, a third convention next to the two boolean ones of [9.4](../04-attention/README.md).

### Step 4: the full model, and a causality test

`Seq2SeqTransformer` stacks N encoder and N decoder layers between the embeddings and the output layer. It is pre-LN by default, with the extra final layer norms. A test that catches most masking bugs: change one target token and check that no logit at an earlier position moves.

```python
from transformer_tiny import Seq2SeqTransformer, count_parameters, reversal_batch, VOCAB, BOS

torch.manual_seed(0)
model = Seq2SeqTransformer(VOCAB, d_model=64, n_heads=4, d_ff=128, n_layers=2)
print("parameters:", f"{count_parameters(model):,}")
print("by hand   :", f"{2 * 33_472 + 2 * 50_240 + 2 * VOCAB * 64 + (64 * VOCAB + VOCAB) + 4 * 64:,}")

src, tgt_in, tgt = reversal_batch(2, 8, torch.Generator().manual_seed(1))
print("src   :", src[0].tolist())
print("tgt_in:", tgt_in[0].tolist(), " (BOS = 10)")
print("tgt   :", tgt[0].tolist())
model.eval()
with torch.no_grad():
    logits = model(src, tgt_in)
    changed = tgt_in.clone()
    changed[:, 5] = (changed[:, 5] + 1) % 10
    logits2 = model(src, changed)
moved = (logits2 - logits).abs().amax(dim=(0, 2))
print("logits shape:", tuple(logits.shape))
print("largest change per position after editing input position 5:", moved.numpy().round(3))
```

```text
parameters: 169,803
by hand   : 169,803
src   : [5, 9, 4, 8, 3, 3, 1, 1]
tgt_in: [10, 1, 1, 3, 3, 8, 4, 9]  (BOS = 10)
tgt   : [1, 1, 3, 3, 8, 4, 9, 5]
logits shape: (2, 8, 11)
largest change per position after editing input position 5: [0.    0.    0.    0.    0.    1.69  0.021 0.023]
```

Positions 0 to 4 are untouched: they cannot see position 5. The by-hand count adds the two layer types, the source and target embeddings (11 × 64 each), the output layer and the two final layer norms.

### Step 5: train on reversal

Each step draws a fresh batch of 64 random sequences, runs the model with teacher forcing and takes one Adam step on the cross-entropy. 1,000 steps take about 30 seconds on one CPU thread.

```python
from transformer_tiny import train_reversal, reversal_accuracy

model, losses = train_reversal(steps=1000, lr=2e-3, seed=0)
print(f"loss: step 1 {losses[0]:.3f}, mean of last 50 steps {sum(losses[-50:]) / 50:.4f}")
tok_acc, seq_acc = reversal_accuracy(model)
print(f"greedy decoding on 1,000 new sequences: token accuracy {tok_acc:.3f}, whole sequence {seq_acc:.3f}")
src, _, tgt = reversal_batch(3, 8, torch.Generator().manual_seed(7))
pred = model.greedy_decode(src, BOS, 8)
for s, p in zip(src.tolist(), pred.tolist()):
    print(s, "->", p)
```

```text
loss: step 1 2.523, mean of last 50 steps 0.0152
greedy decoding on 1,000 new sequences: token accuracy 0.996, whole sequence 0.982
[5, 2, 1, 6, 3, 7, 7, 9] -> [9, 7, 7, 3, 6, 1, 2, 5]
[8, 1, 8, 1, 8, 7, 2, 0] -> [0, 2, 7, 8, 1, 8, 8, 1]
[6, 2, 3, 8, 6, 0, 5, 1] -> [1, 5, 0, 6, 8, 3, 2, 6]
```

The starting loss 2.523 is about ln 11 = 2.398: an untrained model is close to uniform over the 11 tokens. Random guessing would get a whole 8-digit sequence right with probability 10⁻⁸; the model gets 98% of them. These numbers vary slightly across PyTorch versions and machines.

`greedy_decode` runs the decoder 8 times, each time on the whole prefix generated so far, and appends the most likely token. Recomputing the prefix every step is wasteful; [12.18](../../12-llms/18-inference-optimization/README.md) caches the keys and values instead.

### Step 6: look inside the cross-attention

Each `MultiHeadAttention` keeps its last attention weights. For reversal, output position i should read source position 7 − i.

```python
src, tgt_in, _ = reversal_batch(1, 8, torch.Generator().manual_seed(5))
with torch.no_grad():
    model(src, tgt_in)
w = model.decoder[-1].multihead_attn.last_weights[0].mean(0)   # average over heads: (8 queries, 8 keys)
print("source position read most by each output position:", w.argmax(-1).tolist())
print("weight on that position:", w.max(-1).values.numpy().round(2))
```

```text
source position read most by each output position: [7, 6, 5, 4, 3, 2, 1, 0]
weight on that position: [0.82 0.53 0.54 0.45 0.34 0.49 0.56 0.47]
```

The last decoder layer has learned the anti-diagonal: a content-independent lookup by position, which only works because positions were added to the embeddings.

### Step 7: remove the positional encodings

```python
model_np, losses_np = train_reversal(steps=1000, lr=2e-3, seed=0, use_positions=False)
tok_acc, seq_acc = reversal_accuracy(model_np)
print(f"without positions: last-50 loss {sum(losses_np[-50:]) / 50:.3f}, "
      f"token accuracy {tok_acc:.3f}, whole sequence {seq_acc:.3f}")
```

```text
without positions: last-50 loss 1.154, token accuracy 0.206, whole sequence 0.002
```

Without positions the encoder sees the source as an unordered bag of digits, so it cannot know which digit came last. The decoder still learns something, since its causal mask leaks a little positional information (position i can count how many tokens it sees), and it knows which digits are present: token accuracy 21% beats the 10% of guessing, but whole sequences are almost never right.

## Use it

PyTorch ships the whole architecture as `nn.Transformer`. It contains the encoder and decoder stacks only; embeddings, positional encodings and the output layer are up to you. `to_torch_transformer` builds one and copies our weights into it:

```python
from transformer_tiny import to_torch_transformer

torch.manual_seed(0)
ours = Seq2SeqTransformer(VOCAB).double().eval()
ref = to_torch_transformer(ours).eval()
src, tgt_in, _ = reversal_batch(4, 8, torch.Generator().manual_seed(1))
mask = nn.Transformer.generate_square_subsequent_mask(8, dtype=torch.float64)
with torch.no_grad():
    a = ours(src, tgt_in)
    b = ours.out(ref(ours._embed(ours.src_embed, src), ours._embed(ours.tgt_embed, tgt_in),
                     tgt_mask=mask, tgt_is_causal=True))
print("nn.Transformer logits match ours:", torch.allclose(a, b, atol=1e-12))
print("parameters in nn.Transformer:", f"{sum(p.numel() for p in ref.parameters()):,}")
```

```text
nn.Transformer logits match ours: True
parameters in nn.Transformer: 167,680
```

The difference, 169,803 − 167,680 = 2,123, is exactly our two embedding tables (1,408) and output layer (715), which `nn.Transformer` leaves out.

Points to remember when using `nn.Transformer` or its layers:

- Pass `batch_first=True`, or every tensor is (T, batch, E).
- The decoder needs `tgt_mask` (use `nn.Transformer.generate_square_subsequent_mask`); forgetting it is the classic bug, and the model then gets near-zero training loss and garbage generations. Padding goes in `src_key_padding_mask`, `tgt_key_padding_mask` and `memory_key_padding_mask` with True = padding.
- `nn.Transformer` always adds a final layer norm after each stack, even with `norm_first=False`, which the paper's post-LN model does not have.
- Dropout defaults to 0.1; call `model.eval()` before comparing outputs.

Encoder-only models (BERT, [12.3](../../12-llms/03-encoder-models-bert/README.md)) drop the decoder; decoder-only models (GPT, [12.7](../../12-llms/07-gpt-from-scratch/README.md)) drop the encoder and the cross-attention and feed source and target as one sequence under a causal mask.

## Common mistakes

- **Missing or inverted causal mask.** Training loss falls suspiciously fast, generation is nonsense. Test it as in Step 4: edit a later token and check that earlier logits do not move.
- **Training and generating with different inputs.** The decoder input during training must be the target shifted right with BOS in front. Feeding the unshifted target lets position i copy y_i; forgetting BOS at generation time shifts every position by one.
- **Forgetting positional information.** The model still trains, and Step 7 shows how badly it does on anything that depends on order.
- **Comparing outputs in train mode.** Dropout makes two forward passes differ. Use `model.eval()` and dropout 0 when testing equivalence.
- **Deep post-LN without warmup.** Post-LN stacks can diverge early in training at a learning rate that a pre-LN stack handles; use warmup, or pre-LN.

## Summary

- A Transformer layer = attention (mix across tokens) + position-wise FFN (process each token), each with a residual connection and layer norm; the encoder uses self-attention, the decoder adds causal self-attention and cross-attention to the encoder output.
- Order enters only through positional encodings; sinusoidal ones make PE[p] · PE[p + k] depend only on k and PE[p + k] a rotation of PE[p].
- Post-LN: x ← LN(x + f(x)) as in the paper. Pre-LN: x ← x + f(LN(x)) plus a final LN, the common modern choice, more stable when deep.
- Training is teacher forcing on the target shifted right, all positions at once; generation runs the decoder once per new token on its own outputs.
- Parameters per encoder layer ≈ 4E² + 2·E·d_ff, independent of the number of heads; a 170k-parameter Transformer learns digit reversal in 1,000 steps.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1706.03762
- Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer normalization. arXiv:1607.06450. https://arxiv.org/abs/1607.06450
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*. https://arxiv.org/abs/1512.03385
- Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., Liu, T.-Y. (2020). On layer normalization in the Transformer architecture. *ICML 2020*. https://arxiv.org/abs/2002.04745
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI technical report (GPT-2; moves layer norm to the input of each sub-block).
- Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). Rethinking the Inception architecture for computer vision. *CVPR 2016* (label smoothing). https://arxiv.org/abs/1512.00567
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*, Manning. Chapter 4, "Implementing a GPT model from scratch to generate text".
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*, O'Reilly. Chapter 3, "Looking Inside Large Language Models".
- PyTorch documentation: `torch.nn.Transformer`, `torch.nn.TransformerEncoderLayer`, `torch.nn.TransformerDecoderLayer`. https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html
