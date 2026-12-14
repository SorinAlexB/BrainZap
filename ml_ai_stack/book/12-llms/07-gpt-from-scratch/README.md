# 12.7 A GPT from scratch

> Track: **Core** · Time: ~90 min · Prerequisites: [12.1 Language modeling](../01-language-modeling/README.md), [12.2 Tokenization](../02-tokenization/README.md), [9.4 Attention](../../09-architectures/04-attention/README.md), [9.5 The Transformer from scratch](../../09-architectures/05-transformer-from-scratch/README.md), [8.9 Normalization](../../08-deep-learning-core/09-normalization/README.md)
>
> You will be able to: write every part of a GPT-style decoder-only Transformer in PyTorch, count its parameters exactly, train it on a real text on a laptop CPU, and generate from it.

**Origin.** The Transformer was introduced for translation by Vaswani et al. in 2017 ([Vaswani et al. 2017](#references)). Radford et al. at OpenAI kept only its decoder, pretrained it as a next-token language model and fine-tuned it for downstream tasks, calling it GPT ([Radford et al. 2018](#references)). GPT-2 moved layer normalization to the input of each sub-block and scaled the recipe to 1.5 billion parameters ([Radford et al. 2019](#references)). This chapter follows the GPT-2 design, as in Raschka's book ([Raschka 2024](#references)).

## Why this matters

Every model in the rest of this part, and the agents in Part 13, is this architecture with more layers, more data and a few refinements. Once you have written it yourself you can read a model card ("32 layers, d_model 4096, 32 heads, context 8192") and know what each number does, estimate memory and compute from it, and debug training instead of guessing.

## Intuition

A GPT reads a sequence of token ids and outputs, at every position, a probability distribution over the next token. Inside, each token is a vector that is refined by a stack of identical blocks. Each block does two things:

1. **Attention: gather.** Each position looks back at all earlier positions and pulls in information from the ones that matter. In "the queen ... she", the vector for "she" can pull in "queen". The causal mask forbids looking ahead, so the model can be trained to predict every position at once without cheating.
2. **Feed-forward: think.** Each position, alone, passes its vector through a small MLP.

Both are added to a running "residual stream", so each block makes a small edit instead of rewriting the representation.

```mermaid
flowchart TB
    ids["token ids (B, T)"] --> emb["token embedding + position embedding (B, T, d)"]
    emb --> b1
    subgraph b1["block (repeated n_layers times)"]
        direction TB
        ln1[LayerNorm] --> attn["causal multi-head attention"] --> add1(("+"))
        ln2[LayerNorm] --> ff["feed-forward d to 4d to d, GELU"] --> add2(("+"))
        add1 --> ln2
    end
    b1 --> lnf["final LayerNorm"] --> head["linear head d to V (tied to the embedding)"] --> logits["logits (B, T, V)"]
```

(Each "+" also receives the block's input: x + Attn(LN(x)), then x + FF(LN(x)).)

## The idea, precisely

Shapes: B is the batch size, T the sequence length (at most the context length), d the model width, h the number of heads, d_h = d / h the head width, V the vocabulary size.

**Embeddings.** Token ids become rows of a learned V × d matrix; a learned context_length × d matrix gives each position its own vector, and the two are added: x₀ = E_tok[ids] + E_pos[0..T−1], shape (B, T, d). Without position vectors attention would be blind to word order (exercise 5; other position schemes are in [12.10](../10-long-context/README.md)).

**Causal self-attention.** For each head, three learned d × d_h maps give queries, keys and values: Q = X W_q, K = X W_k, V = X W_v, each (T, d_h). Then

```text
scores = Q Kᵀ / √d_h                        (T, T): how much position i wants position j
scores[i, j] = −∞ for j > i                  the causal mask: no looking ahead
A = softmax(scores, along each row)          each row is a distribution over positions ≤ i
head = A V                                   (T, d_h): weighted average of earlier values
MultiHead(X) = concat(head_1, ..., head_h) W_o + b_o
```

Dividing by √d_h keeps the scores' variance near 1 when the entries of q and k have variance 1 (a dot product of d_h such terms has variance d_h), so the softmax does not saturate at initialisation. Several heads let different positions be gathered for different reasons.

**Dropout.** A GPT has three places where dropout (probability p, [8.10](../../08-deep-learning-core/10-regularization-for-deep-nets/README.md)) can go: on the attention weights right after the softmax, on the sum of token and position embeddings, and on the output of each residual branch (attention and feed-forward) before it is added back to the stream. All three use inverted scaling: surviving entries are multiplied by 1/(1−p), so activations keep the same expected size and `model.eval()` can simply switch dropout off. One consequence is that in training mode a row of the dropped attention matrix no longer sums to 1 (it does in expectation); in evaluation mode it does. GPT-2 used p = 0.1. Many recent large models pretrain with p = 0, because a single pass over a corpus far larger than the model rarely overfits; dropout comes back when you fine-tune on small data. Step 2b measures all this.

**The mask is a buffer.** The causal mask is a fixed Boolean matrix, not something to learn. Our attention layer builds it once for the full context length and stores it with `register_buffer(..., persistent=False)` ([8.5, Step 12](../../08-deep-learning-core/05-pytorch-essentials/README.md)): it moves to the GPU with the model, but it is not a parameter (so the count below ignores it) and not saved in checkpoints. `forward` slices it to the current length T.

**Layer normalization** rescales each token vector to mean 0 and variance 1 over its d features, then applies a learned scale γ and shift β: LN(x) = γ ⊙ (x − mean(x)) / √(var(x) + ε) + β, with ε = 10⁻⁵.

**Feed-forward.** FF(x) = W₂ GELU(W₁ x + b₁) + b₂ with W₁ of shape 4d × d. GELU(x) = x·Φ(x), where Φ is the standard normal CDF; GPT-2 uses the approximation 0.5x(1 + tanh(√(2/π)(x + 0.044715x³))).

**Block (pre-norm).** x ← x + Attn(LN₁(x)); x ← x + FF(LN₂(x)). The original Transformer normalised after the addition ("post-norm"); putting LN first leaves a clean identity path through the residual stream and trains more stably in deep stacks ([Xiong et al. 2020](#references)).

**Head and loss.** After a final LN, logits = x E_tokᵀ: the output layer reuses the embedding matrix (**weight tying**, [Press and Wolf 2017](#references)), which saves V·d parameters. The loss is the mean cross-entropy between the logits at every position t and the true token at t + 1, so one sequence of length T gives T training examples.

**Parameter count.** Per block: W_q, W_k, W_v (3d², no bias here), W_o and b_o (d² + d), two LayerNorms (4d), and the FF (4d² + 4d + 4d² + d), in total 12d² + 10d. With tied weights:

```text
N = n_layers (12 d² + 10 d) + V d + context_length · d + 2 d
```

For GPT-2 small (V = 50,257, context 1,024, d = 768, 12 layers) this is 124,412,160. GPT-2 also had biases on W_q, W_k, W_v, which adds 3d per block, 27,648 in total. The 12d² per layer term dominates large models, which is why "parameters ≈ 12 · n_layers · d²" is a good rule of thumb.

**Generation.** Feed a prompt, take the logits at the last position, sample a token (temperature and top-k are covered in [12.11](../11-decoding-and-sampling/README.md)), append it, repeat; crop the input to the last context_length tokens when it gets too long.

## Build it

All components are in [`src/gpt_scratch.py`](src/gpt_scratch.py). We use characters as tokens, so the vocabulary is the 62 characters of the Shakespeare file from [12.1](../01-language-modeling/README.md) and the results are comparable with the n-gram models there.

### Step 1: data and batches

```python
import math
import torch
torch.set_num_threads(1)   # one thread keeps the trained numbers identical across machines
from gpt_scratch import (GPT, GPTConfig, CausalSelfAttention, CharTokenizer, LayerNorm, gelu,
                         count_parameters, estimate_loss, get_batch, train_gpt)

text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text))
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"vocab {tok.vocab_size}, train {len(train_data):,} tokens, val {len(val_data):,} tokens")

x, y = get_batch(train_data, context_length=16, batch_size=2, generator=torch.Generator().manual_seed(0))
print(repr(tok.decode(x[0])))
print(repr(tok.decode(y[0])))
```

```text
vocab 62, train 269,881 tokens, val 29,987 tokens
' this peace.\n\nME'
'this peace.\n\nMEN'
```

The target y is the input shifted by one character: at every position, the label is the next character.

`get_batch` draws random offsets, so there is no notion of an epoch. The alternative is a sliding window over the text: a `Dataset` whose item i is the window starting at i · stride. `TokenWindowDataset` in `src/` does this; with N tokens and window length L it has ⌊(N − L − 1) / stride⌋ + 1 items. On a 19-character string with L = 8:

```python
from torch.utils.data import DataLoader
from gpt_scratch import TokenWindowDataset

short = tok.encode("To be, or not to be")
for stride in (1, 8):
    ds = TokenWindowDataset(short, max_length=8, stride=stride)
    print(f"stride {stride}: {len(ds)} windows")
    for i in range(2):
        wx, wy = ds[i]
        print("  x", repr(tok.decode(wx)), " y", repr(tok.decode(wy)))

for stride in (1, 64):
    print(f"Shakespeare training text, L = 64, stride {stride}: {len(TokenWindowDataset(train_data, 64, stride)):,} windows")
loader = DataLoader(TokenWindowDataset(train_data, 64, 64), batch_size=24, shuffle=True, drop_last=True,
                    generator=torch.Generator().manual_seed(0))
xb, yb = next(iter(loader))
print("one batch:", tuple(xb.shape), tuple(yb.shape), "batches per epoch:", len(loader))
```

Expected output:

```text
stride 1: 11 windows
  x 'To be, o'  y 'o be, or'
  x 'o be, or'  y ' be, or '
stride 8: 2 windows
  x 'To be, o'  y 'o be, or'
  x 'r not to'  y ' not to '
Shakespeare training text, L = 64, stride 1: 269,817 windows
Shakespeare training text, L = 64, stride 64: 4,216 windows
one batch: (24, 64) (24, 64) batches per epoch: 175
```

The stride sets the trade-off. With stride 1 there are the most windows, and each character sits in up to 64 different inputs, so one "epoch" shows the same text 64 times over and, on a small corpus, invites memorisation. With stride = L the windows are disjoint and every character is predicted once per epoch. Strides in between overlap partially. Chapter [12.8](../08-pretraining-and-scaling-laws/README.md) packs documents into fixed-length rows instead, and the training loop below keeps `get_batch` for simplicity.

### Step 2: causal attention on a tiny input

One attention layer with d = 8 and 2 heads, applied to 5 random token vectors:

```python
torch.manual_seed(0)
cfg_tiny = GPTConfig(vocab_size=10, context_length=5, d_model=8, n_heads=2)
attn = CausalSelfAttention(cfg_tiny)
with torch.no_grad():                      # bigger weights than the 0.02-scale init, to see clear patterns
    for W in (attn.W_q, attn.W_k):
        W.weight.normal_(0, 0.4)
out = attn(torch.randn(1, 5, 8))
print("output shape:", tuple(out.shape))
print("attention weights of head 0 (row = query position, column = key position):")
print(attn.last_weights[0, 0].numpy().round(2))
print("row sums:", attn.last_weights[0, 0].sum(-1).numpy().round(4))
```

```text
output shape: (1, 5, 8)
attention weights of head 0 (row = query position, column = key position):
[[1.   0.   0.   0.   0.  ]
 [0.31 0.69 0.   0.   0.  ]
 [0.27 0.52 0.21 0.   0.  ]
 [0.65 0.09 0.18 0.08 0.  ]
 [0.1  0.17 0.15 0.2  0.37]]
row sums: [1. 1. 1. 1. 1.]
```

Everything above the diagonal is exactly 0: position 0 can only attend to itself, position 4 to all five. Each row sums to 1.

### Step 2b: dropout, in training and in evaluation

Build a small GPT with `dropout=0.1` (untrained: we only look at the mechanics) and run one 32-character sequence through it. The attention layer keeps both the weights from the softmax (`last_weights`) and the weights it actually used after dropout (`last_dropped`).

```python
torch.manual_seed(0)
drop_cfg = GPTConfig(vocab_size=tok.vocab_size, context_length=64, d_model=64, n_heads=4, n_layers=2, dropout=0.1)
drop_model = GPT(drop_cfg)
xs = data[:32].unsqueeze(0)
layer = drop_model.blocks[0].attn
allowed = ~layer.mask[:32, :32]                      # positions a query may attend to

drop_model.train()
drop_model(xs)
used = layer.last_dropped[0]                         # (heads, 32, 32)
print("train mode, last query's row sums, head 0:", used[0].sum(-1)[-4:].numpy().round(3))
print(f"train mode, share of allowed weights that are exactly 0: {((used == 0) & allowed).sum().item() / (allowed.sum().item() * 4):.3f}")
print("train mode, two forward passes identical:", torch.equal(drop_model(xs)[0], drop_model(xs)[0]))
total = 0.0
for _ in range(500):
    drop_model(xs)
    total += layer.last_dropped[0, 0].sum(-1)[-1].item()
print(f"train mode, mean row sum over 500 passes: {total / 500:.3f}")

drop_model.eval()
drop_model(xs)
print("eval mode, row sums, head 0:", layer.last_dropped[0, 0].sum(-1)[-4:].numpy().round(3))
print("eval mode, two forward passes identical:", torch.equal(drop_model(xs)[0], drop_model(xs)[0]))
```

Expected output:

```text
train mode, last query's row sums, head 0: [0.959 1.111 1.038 1.077]
train mode, share of allowed weights that are exactly 0: 0.093
train mode, two forward passes identical: False
train mode, mean row sum over 500 passes: 1.001
eval mode, row sums, head 0: [1. 1. 1. 1.]
eval mode, two forward passes identical: True
```

In training mode about one tenth of the allowed weights are exactly zero (the share varies a little with the random draw), a row sums to a little above or below 1, and two passes over the same input give different logits; averaged over many draws a row sums to about 1, which is the point of the 1/(1−p) scaling. In evaluation mode everything is deterministic and rows sum to exactly 1. Forgetting `model.eval()` before measuring validation loss or sampling is the usual way to get noisy results from a model with dropout.

### Step 3: layer norm and GELU

```python
x = torch.randn(3, 64) * 5 + 2
with torch.no_grad():
    y = LayerNorm(64)(x)
print("after LayerNorm: mean", y.mean(-1).abs().max().item() < 1e-5, "| var", y.var(-1, unbiased=False).numpy().round(4))
print("GELU(-3, -1, 0, 1, 3) =", gelu(torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])).numpy().round(4))
```

```text
after LayerNorm: mean True | var [1. 1. 1.]
GELU(-3, -1, 0, 1, 3) = [-0.0036 -0.1588  0.      0.8412  2.9964]
```

GELU is close to ReLU far from 0 but smooth near it, and slightly negative for moderately negative inputs.

### Step 4: assemble the model and check it before training

```python
torch.manual_seed(0)
cfg = GPTConfig(vocab_size=tok.vocab_size, context_length=64, d_model=64, n_heads=4, n_layers=2)
model = GPT(cfg)

def param_formula(c):
    return c.n_layers * (12 * c.d_model**2 + 10 * c.d_model) + c.vocab_size * c.d_model \
        + c.context_length * c.d_model + 2 * c.d_model

print(f"parameters: {count_parameters(model):,} (formula {param_formula(cfg):,})")
print(f"initial val loss {estimate_loss(model, val_data):.3f}, ln V = {math.log(tok.vocab_size):.3f}")

gpt2_small = GPTConfig(vocab_size=50257, context_length=1024, d_model=768, n_heads=12, n_layers=12)
print(f"GPT-2 small by the formula: {param_formula(gpt2_small):,}")
```

```text
parameters: 107,776 (formula 107,776)
initial val loss 4.130, ln V = 4.127
GPT-2 small by the formula: 124,412,160
```

Two checks before spending compute. The count matches the formula, so there is no stray layer (the causal mask is a buffer, not a parameter, so it is not counted). The initial loss is close to ln 62, so the untrained model predicts nearly uniformly, as it should with small random weights.

### Step 5: train

The training loop in `train_gpt` is the standard pretraining recipe in miniature: random windows of 64 characters, batch 24, AdamW with weight decay 0.1 on the matrices only, a learning rate that warms up linearly for 50 steps and then follows a cosine down to 10% of its peak, and gradient-norm clipping at 1.0. [12.8](../08-pretraining-and-scaling-laws/README.md) explains each choice. 1,800 steps of batch 24 take about a minute and a half on one CPU thread.

```python
losses = train_gpt(model, train_data, steps=1800, batch_size=24, lr=5e-3, log_every=300, val_data=val_data)
val_loss = estimate_loss(model, val_data)
print(f"final val loss {val_loss:.3f} nats/char, perplexity {math.exp(val_loss):.2f}")
```

```text
step     0  train loss 4.129  val loss 4.108
step   300  train loss 2.526  val loss 2.268
step   600  train loss 2.025  val loss 1.957
step   900  train loss 1.813  val loss 1.774
step  1200  train loss 1.689  val loss 1.679
step  1500  train loss 1.607  val loss 1.619
step  1799  train loss 1.558  val loss 1.590
final val loss 1.590 nats/char, perplexity 4.90
```

(Your numbers will differ slightly in the later digits: floating-point sums depend on the CPU and the PyTorch build.) The loss falls fast at first, as the model learns character frequencies and common pairs, then slowly as it learns words and the layout of a play. The printed train loss is averaged over the steps since the previous line, so early on it lags behind the current model's val loss; that is why train is above val at step 300 and is not a sign of a bug.

How does it compare with chapter 12.1? The measurements are comparable, not identical: the GPT's loss is estimated on 1,280 fixed random 64-character windows of the validation text, so each position is predicted from a context of 1 to 64 characters, while the 12.1 numbers use the full validation text.

| model | parameters | val perplexity |
| --- | --- | --- |
| uniform | 0 | 62 |
| 4-gram, add-0.01 | 8,028 contexts × 62 counts | 5.22 |
| MLP, 8-character window | 165,374 | 5.46 |
| this GPT, 64-character context | 107,776 | 4.90 |

With fewer parameters than the MLP, the GPT is better than both, by a modest margin over the 4-gram. It can use a 64-character context, and attention lets it choose which earlier characters matter instead of treating a fixed window uniformly.

### Step 6: generate

```python
prompt = torch.tensor([tok.encode("GLOUCESTER:\n")])
out = model.generate(prompt, max_new_tokens=200, temperature=0.8, generator=torch.Generator().manual_seed(42))
print(tok.decode(out[0]))
```

A sample (yours will vary, because sampling draws random numbers and the trained weights differ slightly across machines):

```text
GLOUCESTER:
No, not the made noble to me felle the Loved I nord.

Third Citizen:
The you know should an presence that the are the please
preason and may cere harged all fin
This rear treator just
Devery larts to 
```

The model has learned spelling of common words, punctuation, capitalised speaker names followed by a colon and a newline, and the rhythm of verse lines. It has not learned meaning: at 108 thousand parameters and 270 thousand characters, that is all the data supports. GPT-2 small is about 1,000 times larger and trained on more than 100,000 times more text.

### Step 7: load the published GPT-2 weights

Our class and the published GPT-2 compute the same function, but the checkpoint stores its tensors under other names and in other layouts. Loading is therefore a name-and-shape mapping, and each of the following is a bug if missed (see [`src/gpt2_weights.py`](src/gpt2_weights.py)):

| GPT-2 tensor | shape | goes to |
| --- | --- | --- |
| `wte`, `wpe` | (V, d), (1024, d) | token and position embeddings (the head is tied to `wte`) |
| `h.i.ln_1`, `h.i.ln_2`, `ln_f` (weight, bias) | (d,) | our LayerNorm `scale` and `shift` |
| `h.i.attn.c_attn` weight, bias | (d, 3d), (3d,) | fused: split along the output axis into W_q, W_k, W_v, in that order |
| `h.i.attn.c_proj` | (d, d) | `out_proj` |
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | (d, 4d), (4d, d) | the two feed-forward layers |

- **Transposes.** GPT-2's `Conv1D` layers store weights as (in, out), while `nn.Linear` stores (out, in). Every matrix must be transposed. For a square matrix (the attention projections) a missed transpose raises no shape error; it just computes a different function.
- **Fused q, k, v.** One (d, 3d) matrix and one 3d bias hold the three maps side by side.
- **q, k, v biases.** GPT-2 has them, so the config needs `qkv_bias=True` (this is why the count in Step 4 is 27,648 short for GPT-2 small; exercise 1).
- **The rest of the recipe.** Context length 1,024, layer-norm ε = 10⁻⁵, the tanh form of GELU and weight tying are what our code already does.

A helper `assign` that raises on a shape mismatch turns many silent mistakes into errors, but not the square-matrix one, so a numerical check is also needed. The published sizes differ only in the config:

```python
from gpt2_weights import (GPT2_SIZES, assign, export_gpt2_state_dict, gpt2_config, gpt2_param_count,
                          load_gpt2_state_dict)

print(f"{'size':>7} {'d':>5} {'layers':>6} {'heads':>5} {'parameters':>14}")
for size, (d_, n_layers_, n_heads_) in GPT2_SIZES.items():
    print(f"{size:>7} {d_:>5} {n_layers_:>6} {n_heads_:>5} {gpt2_param_count(gpt2_config(size)):>14,}")
```

Expected output:

```text
   size     d layers heads     parameters
  small   768     12    12    124,439,808
 medium  1024     24    16    354,823,168
  large  1280     36    20    774,030,080
     xl  1600     48    25  1,557,611,200
```

These match the published sizes (about 124 M, 355 M, 774 M and 1.56 B). To test the mapping without downloading a checkpoint, we round-trip: write a randomly initialised model's weights in the GPT-2 layout, load them into a second model with different weights, and require identical logits.

```python
def random_gpt(seed):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(vocab_size=50, context_length=16, d_model=32, n_heads=4, n_layers=2, qkv_bias=True))
    with torch.no_grad():
        for prm in m.parameters():
            prm.normal_(0, 0.3)                    # large random values, so every tensor matters
    return m.eval()

src_model, dst_model = random_gpt(0), random_gpt(1)
ids = torch.randint(0, 50, (2, 10))
print(f"before loading, max logit difference: {(src_model(ids)[0] - dst_model(ids)[0]).abs().max().item():.3f}")
sd = export_gpt2_state_dict(src_model)
print("fused c_attn weight:", tuple(sd["transformer.h.0.attn.c_attn.weight"].shape),
      "| mlp.c_fc weight:", tuple(sd["transformer.h.0.mlp.c_fc.weight"].shape))
load_gpt2_state_dict(dst_model, sd)
print(f"after loading, max logit difference:  {(src_model(ids)[0] - dst_model(ids)[0]).abs().max().item():.1e}")

bad = dict(sd)                                     # simulate forgetting the transpose of one square matrix
bad["transformer.h.0.attn.c_proj.weight"] = sd["transformer.h.0.attn.c_proj.weight"].T.contiguous()
load_gpt2_state_dict(dst_model, bad)
print(f"transpose forgotten on attn.c_proj (no error!), difference: {(src_model(ids)[0] - dst_model(ids)[0]).abs().max().item():.3f}")
try:
    assign(dst_model.blocks[0].ff.fc1.weight, sd["transformer.h.0.mlp.c_fc.weight"], "mlp.c_fc.weight")
except ValueError as err:
    print("a non-square matrix without the transpose is caught:", err)
```

Expected output:

```text
before loading, max logit difference: 2.221
fused c_attn weight: (32, 96) | mlp.c_fc weight: (32, 128)
after loading, max logit difference:  0.0e+00
transpose forgotten on attn.c_proj (no error!), difference: 1.345
a non-square matrix without the transpose is caught: shape mismatch for mlp.c_fc.weight: model (128, 32) vs checkpoint (32, 128)
```

After the round trip the logits agree exactly. Forgetting one transpose on a square matrix passes every shape check and gives wrong logits, which is why a loading routine is verified by comparing outputs, not shapes.

## Use it

PyTorch has fused versions of the pieces. Check that ours compute the same thing.

```python
import torch.nn.functional as F

torch.manual_seed(1)
attn = CausalSelfAttention(cfg)
x = torch.randn(2, 20, cfg.d_model)
B, T, D = x.shape
q, k, v = (W(x).view(B, T, cfg.n_heads, D // cfg.n_heads).transpose(1, 2) for W in (attn.W_q, attn.W_k, attn.W_v))
fused = attn.out_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
print("attention matches F.scaled_dot_product_attention (1e-5):", (attn(x) - fused).abs().max().item() < 1e-5)

ref_ln = torch.nn.LayerNorm(cfg.d_model)
print("LayerNorm matches torch.nn.LayerNorm (1e-5):", (LayerNorm(cfg.d_model)(x) - ref_ln(x)).abs().max().item() < 1e-5)
print("GELU matches F.gelu(approximate='tanh') (1e-6):", (gelu(x) - F.gelu(x, approximate="tanh")).abs().max().item() < 1e-6)
```

```text
attention matches F.scaled_dot_product_attention (1e-5): True
LayerNorm matches torch.nn.LayerNorm (1e-5): True
GELU matches F.gelu(approximate='tanh') (1e-6): True
```

`F.scaled_dot_product_attention` gives the same result and, on a GPU, can dispatch to memory-efficient kernels such as FlashAttention ([12.10](../10-long-context/README.md)). In real projects you would use it, `nn.LayerNorm` and `F.gelu`, and you would usually load a pretrained model rather than train one. With the Hugging Face `transformers` library (optional, downloads about 500 MB of weights, so it does not run in the book):

```python
# no-run
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
print(sum(p.numel() for p in model.parameters()))  # GPT-2 small: our formula plus the q, k, v biases
ids = tok("To be, or not to be", return_tensors="pt").input_ids
print(tok.decode(model.generate(ids, max_new_tokens=20, do_sample=True)[0]))
```

The model inside is the same as ours: token and position embeddings, 12 pre-norm blocks, a tied head. Raschka (2024, chapter 5) loads the original GPT-2 weights into a from-scratch model of this design. With Step 7 you can do the same from the Hugging Face copy of the weights (same tensors; no TensorFlow needed). This block downloads about 500 MB, so it is optional and does not run here:

```python
# no-run  (optional: pip install transformers; downloads the GPT-2 small weights)
from transformers import AutoTokenizer, GPT2LMHeadModel
from gpt2_weights import gpt2_config, load_gpt2_state_dict

hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
mine = GPT(gpt2_config("small")).eval()
load_gpt2_state_dict(mine, hf.state_dict())
ids = AutoTokenizer.from_pretrained("gpt2")("To be, or not to be", return_tensors="pt").input_ids
print((mine(ids)[0] - hf(ids).logits).abs().max())       # expect about 1e-4 or smaller
out = mine.generate(ids, max_new_tokens=20, temperature=0.8, top_k=40)
```

GPT-2 medium is the same code with `gpt2_config("medium")`; a supervised fine-tuning run on a real base model ([12.12](../12-instruction-tuning/README.md)) starts exactly like this.

## Common mistakes

- **A wrong or missing causal mask.** Training loss drops toward 0 because each position can see its own target; generation is garbage. Test that changing a future token does not change earlier outputs (the tests do this).
- **Masking with 0 instead of −∞ before the softmax.** A score of 0 still gets weight e⁰. Mask scores with −∞ (or a very negative number), or mask the weights after softmax and renormalise.
- **Forgetting to shift targets.** If y = x, the model learns to copy its input and the loss looks great. The label at position t is token t + 1.
- **Reshaping heads incorrectly.** `view(B, T, h, d_h).transpose(1, 2)` is right; `view(B, h, T, d_h)` silently mixes positions and features. Compare against `F.scaled_dot_product_attention`.
- **Not checking the initial loss.** It should be about ln V. Much larger means the logits are too big at initialisation (for example, a missing small-std init).

## Summary

- A GPT is token + position embeddings, n_layers pre-norm blocks x + Attn(LN(x)), x + FF(LN(x)), a final LN and a tied linear head.
- Causal attention: softmax(QKᵀ/√d_h + mask) V with −∞ above the diagonal; heads are concatenated and projected.
- Training is next-token cross-entropy at every position; targets are the inputs shifted by one.
- Parameters ≈ n_layers · 12d² + V·d; GPT-2 small has 124.4 million with this formula.
- Before training, check the parameter count and that the initial loss is about ln V.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). Attention is all you need. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762
- Radford, A., Narasimhan, K., Salimans, T., Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI technical report. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI technical report. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., Liu, T.-Y. (2020). On layer normalization in the Transformer architecture. *ICML 2020*. https://arxiv.org/abs/2002.04745
- Press, O., Wolf, L. (2017). Using the output embedding to improve language models. *EACL 2017*. https://arxiv.org/abs/1608.05859
- Hendrycks, D., Gimpel, K. (2016). Gaussian error linear units (GELUs). https://arxiv.org/abs/1606.08415
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Chapters 2 to 5: section 2.6 (sliding windows with a stride), 3.5 and 4.5 (dropout and the causal-mask buffer), 5.5 (loading GPT-2 weights).
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. (2014). Dropout: a simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15, 1929–1958.
- Hugging Face `transformers`, GPT-2 model documentation (tensor names of the `gpt2` checkpoint). https://huggingface.co/docs/transformers/model_doc/gpt2
- Karpathy, A. nanoGPT. https://github.com/karpathy/nanoGPT
