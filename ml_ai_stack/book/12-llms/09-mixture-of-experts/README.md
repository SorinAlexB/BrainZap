# 12.9 Mixture of experts

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [12.8 Pretraining and scaling laws](../08-pretraining-and-scaling-laws/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: write a sparse mixture-of-experts layer with top-k routing and expert capacity, compute and test the load-balancing loss, count total versus active parameters, and explain what the router learns and how it fails.

**Origin.** Mixtures of experts were introduced by [Jacobs, Jordan, Nowlan and Hinton (1991)](#references): several small networks and a gating network that decides how to weight them. [Shazeer et al. (2017)](#references) made the gate *sparse*, evaluating only the top few experts per example, and trained an LSTM language model with thousands of experts and 137 billion parameters. [Lepikhin et al. (2021)](#references) (GShard, top-2 routing with an auxiliary balancing loss) and [Fedus, Zoph and Shazeer (2022)](#references) (Switch Transformer, a single expert per token and a simplified balancing loss, the one we derive below) brought it to the Transformer. [Jiang et al. (2024)](#references) released Mixtral 8x7B, an open-weight model that made sparse models mainstream.

## Why this matters

A dense Transformer spends the same compute on every token, and every parameter takes part in every forward pass. The scaling laws of [12.8](../08-pretraining-and-scaling-laws/README.md) say quality grows with parameters and data, so you would like many parameters; compute per token, however, is what you pay for at training and serving time. A mixture of experts (MoE) breaks the link: the feed-forward part of each block is replaced by E parallel feed-forward "experts", and a small router sends each token to only k of them. The model has E times the feed-forward parameters, but each token pays for k. Several large open-weight models released since late 2023 are MoE models (Mixtral, DeepSeek-V3 and others; as of 2025), so reading a model card, estimating memory and latency, or debugging a training run increasingly means understanding routers, capacity and balance ([Alammar and Grootendorst 2024](#references), chapter 3, gives a visual introduction).

## Intuition

In a Transformer block the attention layer mixes information across tokens, and the feed-forward layer then transforms each token on its own. The feed-forward layer holds about two thirds of a block's parameters (8d² of 12d²; see [12.7](../07-gpt-from-scratch/README.md)). MoE replaces *that* layer.

```mermaid
flowchart LR
    X["token vector x"] --> R["router: logits = W_r x"]
    R --> T["pick top-k experts<br/>and their gate weights"]
    T --> E1["expert 1"]
    T --> E2["expert 2"]
    T -.-> E3["expert 3 (idle for this token)"]
    T -.-> E4["expert 4 (idle for this token)"]
    E1 --> S["y = sum of gate * expert output"]
    E2 --> S
```

Three questions follow, and they structure the chapter. How are the gate weights computed so that the router can learn? What stops the router from sending everything to one favourite expert? And what happens when too many tokens want the same expert in one batch? The answers are the gate formulas, the load-balancing loss and the capacity factor.

## The idea, precisely

**The layer.** For one token vector x ∈ ℝᵈ, a router with weights W_r ∈ ℝ^(E×d) computes logits ℓ = W_r x. Let S be the set of the k largest logits. With gate weights g_i for i ∈ S, the output is

```text
y(x) = Σ_{i ∈ S}  g_i(x) · Expert_i(x),        Expert_i(x) = W₂ᵢ GELU(W₁ᵢ x + b₁ᵢ) + b₂ᵢ
```

Experts outside S are not evaluated at all, which is where the savings come from. There are two common choices for the gates:

```text
softmax over the chosen logits:   g_i = exp(ℓ_i) / Σ_{j∈S} exp(ℓ_j)     (Shazeer 2017, Mixtral)   gates sum to 1
full-softmax probability:         g_i = p_i = exp(ℓ_i) / Σ_{j=1..E} exp(ℓ_j)   (Switch, k = 1)    gates sum to ≤ 1
```

With k = 1 the first rule gives g = 1 for every token, so the router's output would not influence the layer's output and the router would receive no gradient from the language-model loss. The Switch Transformer therefore uses the second rule: the output is scaled by the probability p_i, and increasing p_i changes the output. We check this below.

**Load balancing.** Left alone, routers collapse: an expert that happens to do well early gets more tokens, trains more, does better, and the others starve. Switch adds an auxiliary loss. For a batch of N tokens let

```text
f_i = (number of routing assignments to expert i) / (N·k)       fraction of the load, Σ f_i = 1
P_i = (1/N) Σ_x p_i(x)                                          mean router probability, Σ P_i = 1
L_balance = E · Σ_i f_i · P_i                                   (multiplied by a weight α, typically about 0.01)
```

f_i is a count, not differentiable; P_i is smooth. The gradient therefore flows through P: ∂L/∂p_i(x) = E·f_i / N, so the router is pushed to lower the probability of the experts that already receive a large share, in proportion to that share. With perfectly uniform routing f_i = P_i = 1/E and L = E · E · (1/E²) = 1; if all tokens go to one expert with probability 1, L = E. [Fedus et al. (2022)](#references) define f with the top-1 choice; dividing by N·k is the natural generalisation to top-k (so that L = 1 in the balanced case for any k). Note that L is a *proxy*, not a bound: a skewed load can sometimes score below 1 if the probabilities are arranged against it (a counterexample is tested in this chapter's tests), which is why one also monitors the loads f_i directly.

[Shazeer et al. (2017)](#references) used two losses, both on the *soft* gate values: an importance loss, the squared coefficient of variation of the total gate weight per expert, CV² = Var(Importance) / Mean(Importance)²; and a load loss with a smooth estimate of how many examples reach each expert, enabled by noise added to the router logits ("noisy top-k gating"). [Zoph et al. (2022)](#references) add the router z-loss, the mean of (log Σ_j exp ℓ_j)², which keeps logits small and the softmax stable in bfloat16.

**Capacity.** On accelerators every expert processes a fixed-size buffer, so an expert can take at most

```text
capacity = ceil( capacity_factor · k · N / E )
```

tokens per batch. With capacity factor 1 the buffer exactly fits a perfectly balanced batch; more buffer wastes compute and memory, less drops more tokens. A token that overflows an expert's buffer is *dropped* from that expert: its feed-forward contribution is zero for that slot, and the residual connection passes the token on unchanged ([Fedus et al. 2022](#references)). Which tokens are kept is a design choice; we serve all first choices before second choices, then in token order.

**Parameters: total versus active.** With one expert of width d_ff costing 2·d·d_ff + d_ff + d weights, an MoE layer has

```text
total  = E · (2·d·d_ff + d_ff + d) + d·E        (all experts and the router; all must sit in memory)
active = k · (2·d·d_ff + d_ff + d) + d·E        (what one token uses; sets the FLOPs per token)
```

Compute per token tracks the active parameters, memory tracks the total. That is the bargain: more capacity per FLOP, at the price of memory and of the engineering of dispatching tokens across devices (an all-to-all exchange; see [14.5](../../14-ml-production/05-distributed-training/README.md)).

## Build it

The code is in [`src/moe_layer.py`](src/moe_layer.py). The tiny language model reuses the attention, layer norm and character tokenizer of [12.7](../07-gpt-from-scratch/README.md).

### Step 1: top-k gates

Four tokens and four experts, with hand-picked router logits. Token 2 is a near-tie (all four logits within 0.02); token 1 strongly prefers expert 3.

```python
import torch
from moe_layer import (CharTokenizer, MoEConfig, MoEGPT, MoELayer, assign_with_capacity, eval_loss, expert_capacity,
                       expert_params, importance_loss, load_balancing_loss, moe_ffn_params, router_z_loss, top_k_gates,
                       train_moe)

logits = torch.tensor([[2.0, 1.0, 0.0, -1.0],
                       [0.0, 0.5, 0.4, 3.0],
                       [1.0, 1.0, 1.01, 1.02],
                       [-1.0, 2.5, 2.4, 0.0]])
r3 = lambda t: [[round(v, 3) for v in row] for row in t.tolist()]
for k, renorm in [(2, True), (2, False), (1, True), (1, False)]:
    gates, idx, probs = top_k_gates(logits, k, renorm)
    print(f"k={k} renormalize={renorm!s:5}  experts {idx.tolist()}  gates {r3(gates)}")
print("full softmax of token 0:", r3(probs)[0])
```

```text
k=2 renormalize=True   experts [[0, 1], [3, 1], [3, 2], [1, 2]]  gates [[0.731, 0.269], [0.924, 0.076], [0.502, 0.498], [0.525, 0.475]]
k=2 renormalize=False  experts [[0, 1], [3, 1], [3, 2], [1, 2]]  gates [[0.644, 0.237], [0.829, 0.068], [0.253, 0.251], [0.496, 0.449]]
k=1 renormalize=True   experts [[0], [3], [3], [1]]  gates [[1.0], [1.0], [1.0], [1.0]]
k=1 renormalize=False  experts [[0], [3], [3], [1]]  gates [[0.644], [0.829], [0.253], [0.496]]
full softmax of token 0: [0.644, 0.237, 0.087, 0.032]
```

With `renormalize=True` the two gates of a token sum to 1 and, for k = 1, the gate is exactly 1. With `renormalize=False` the gate is the plain softmax probability (0.64 for token 0 with k = 1, because the other three experts together hold the remaining 36% of the probability). Token 2 is nearly a tie, and the router picks experts 3 and 2 with gates of about 0.50 each; had its logits been exactly equal, `torch.topk` would have broken the tie in a way PyTorch does not specify, which is why a real system needs a deterministic tie rule or a little noise in the router.

### Step 2: why Switch scales by the probability

Does the router receive a gradient from the output when k = 1? Compare the two gate rules on the same layer.

```python
torch.manual_seed(0)
x = torch.randn(32, 8)
for renorm in [True, False]:
    layer = MoELayer(d_model=8, d_ff=16, n_experts=4, k=1, renormalize=renorm)
    y, stats = layer(x)
    y.pow(2).sum().backward()                    # any loss that depends on the layer output
    print(f"k=1 renormalize={renorm!s:5}  router gradient norm: {layer.router.weight.grad.norm().item():.2e}")
```

```text
k=1 renormalize=True   router gradient norm: 0.00e+00
k=1 renormalize=False  router gradient norm: 9.42e-01
```

With the normalised gate the output does not depend on the router weights at all (apart from *which* expert wins, which is not differentiable), so the gradient is exactly zero and the router could only be trained through the auxiliary loss. Scaling by the probability gives it a path. For k ≥ 2 the renormalised gates still depend on the *differences* of the chosen logits, so the router learns either way.

### Step 3: the layer against a loop

The layer groups tokens by expert and processes each group once. A loop that handles one token at a time is the definition:

```python
torch.manual_seed(0)
layer = MoELayer(d_model=8, d_ff=16, n_experts=4, k=2, renormalize=True)
with torch.no_grad():
    layer.router.weight.normal_(std=1.0)         # a confident router, so the choice matters
x = torch.randn(10, 8)
y, stats = layer(x)

def one_token(layer, v):
    gates, idx, _ = top_k_gates(layer.router(v[None]), layer.k, layer.renorm)
    outs = [layer.experts[int(e)].forward(v[None])[0] for e in idx[0]]
    return sum(g * o for g, o in zip(gates[0], outs))

ref = torch.stack([one_token(layer, v) for v in x])
print("grouped dispatch equals the per-token loop:", torch.allclose(y, ref, atol=1e-6))
print("tokens per expert (first choice and second choice):", torch.bincount(stats["idx"].flatten(), minlength=4).tolist())
```

```text
grouped dispatch equals the per-token loop: True
tokens per expert (first choice and second choice): [6, 4, 7, 3]
```

### Step 4: the load-balancing loss

First the three reference values from the derivation, then a gradient check of the formula ∂L/∂p_i(x) = E·f_i/N.

```python
E, N = 4, 8
uniform_probs = torch.full((N, E), 1 / E)
uniform_idx = torch.arange(N).remainder(E).unsqueeze(1)                       # tokens spread evenly
print("uniform routing        :", load_balancing_loss(uniform_probs, uniform_idx, E).item())

collapsed_probs = torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1)
collapsed_idx = torch.zeros(N, 1, dtype=torch.long)
print("everything on expert 0 :", load_balancing_loss(collapsed_probs, collapsed_idx, E).item(), "(= E)")

soft_collapsed = torch.tensor([[0.4, 0.2, 0.2, 0.2]]).repeat(N, 1)            # argmax is always expert 0
print("soft preference for 0  :", round(load_balancing_loss(soft_collapsed, collapsed_idx, E).item(), 4), "(= E * 1 * 0.4)")

probs = torch.softmax(torch.randn(N, E, generator=torch.Generator().manual_seed(1)), -1).requires_grad_(True)
idx = probs.detach().argmax(1, keepdim=True)
load_balancing_loss(probs, idx, E).backward()
f = torch.bincount(idx.flatten(), minlength=E).float() / N
print("autograd matches E * f_i / N:", torch.allclose(probs.grad, (E * f / N).expand(N, E)))
print("loads f =", [round(v, 2) for v in f.tolist()])
```

```text
uniform routing        : 1.0
everything on expert 0 : 4.0 (= E)
soft preference for 0  : 1.6 (= E * 1 * 0.4)
autograd matches E * f_i / N: True
loads f = [0.5, 0.25, 0.25, 0.0]
```

The soft preference case shows the point of using P rather than only f: with the same hard routing (everything to expert 0) the loss is 1.6 instead of 4 because the router is less confident, and training can reduce the loss by making the probabilities more even *before* the hard decisions change.

### Step 5: capacity and dropped tokens

How many tokens does a given capacity factor drop? Simulate 1,024 tokens and 8 experts with top-1 routing, once with uniformly random routing and once with a skewed router in which expert 0 is 8 times as popular as each of the others:

```python
N, E = 1024, 8
g = torch.Generator().manual_seed(0)
balanced = torch.randint(0, E, (N, 1), generator=g)
weights = torch.tensor([8.0] + [1.0] * (E - 1))                                 # expert 0 is 8 times as popular
skewed = torch.multinomial(weights / weights.sum(), N, replacement=True, generator=g).unsqueeze(1)

print("capacity factor  capacity  dropped (random routing)  dropped (skewed)")
for cf in [1.0, 1.25, 1.5, 2.0, 4.0]:
    cap = expert_capacity(N, E, 1, cf)
    d1 = 1 - assign_with_capacity(balanced, E, cap).float().mean().item()
    d2 = 1 - assign_with_capacity(skewed, E, cap).float().mean().item()
    print(f"{cf:>15}  {cap:>8}  {d1:>24.3f}  {d2:>16.3f}")
print("skewed load shares:", [round(v, 3) for v in (torch.bincount(skewed.flatten(), minlength=E) / N).tolist()])
```

```text
capacity factor  capacity  dropped (random routing)  dropped (skewed)
            1.0       128                     0.033             0.422
           1.25       160                     0.000             0.391
            1.5       192                     0.000             0.359
            2.0       256                     0.000             0.297
            4.0       512                     0.000             0.047
skewed load shares: [0.547, 0.068, 0.07, 0.061, 0.067, 0.043, 0.068, 0.075]
```

Even with perfectly *random* routing, a capacity factor of 1 drops a few per cent of the tokens, because chance fluctuations push some experts above the average. A factor around 1.25 to 1.5 removes most of that. The skewed router needs a factor of 4 or more to drop little: this is the practical reason for the balancing loss, since a collapsed router forces either big buffers or many dropped tokens.

### Step 6: counting parameters

```python
d, d_ff, E, k = 48, 192, 4, 2
total, active = moe_ffn_params(d, d_ff, E, k)
layer = MoELayer(d, d_ff, E, k)
print("MoE layer parameters (counted):", sum(p.numel() for p in layer.parameters()), " formula total:", total)
print("one expert:", expert_params(d, d_ff), " active per token with k =", k, ":", active, f"({active / total:.0%} of the layer)")

# Mixtral 8x7B, from the configuration table of Jiang et al. (2024).
dm, L, dff, heads, kv, vocab, E, k = 4096, 32, 14336, 32, 8, 32000, 8, 2
dh = dm // heads
attn = dm * (heads * dh) + 2 * dm * (kv * dh) + (heads * dh) * dm              # W_q, W_k and W_v, W_o without biases
expert = 3 * dm * dff                                                           # SwiGLU expert: gate, up and down matrices
router = dm * E
embed = 2 * vocab * dm                                                          # input embedding and output head, not tied
total = L * (attn + E * expert + router) + embed
active = L * (attn + k * expert + router) + embed
print(f"Mixtral 8x7B  total {total / 1e9:.2f} B parameters, active per token {active / 1e9:.2f} B")
```

```text
MoE layer parameters (counted): 74880  formula total: 74880
one expert: 18672  active per token with k = 2 : 37536 (50% of the layer)
Mixtral 8x7B  total 46.70 B parameters, active per token 12.88 B
```

These match the 47 billion total and 13 billion active parameters of the Mixtral paper (46.7 billion and 12.9 billion in Mistral AI's release announcement; norm weights, about 0.27 million in all, are left out here). The model is called "8x7B" but is not eight 7B models: the attention and embeddings are shared, and only the feed-forward layers are replicated. To serve it, all 46.7 billion parameters must be in memory (about 93 GB in 16-bit precision), while each token costs the compute of a model of about 13 billion.

### Step 7: train a dense model and two MoE models

Character-level language modelling on the Shakespeare file from [12.1](../01-language-modeling/README.md), with a small GPT (2 layers, d = 48, context 32) in three variants that have the *same number of active feed-forward parameters per token*: dense with d_ff = 192; MoE with 4 experts of d_ff = 192 and top-1 routing; MoE with 4 experts of d_ff = 96 and top-2 routing (smaller, more numerous activations). All use a balancing weight of 0.01. Each trains for 500 steps, about 15 seconds.

```python
text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text))
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
V = tok.vocab_size

def build(seed=0, **kw):
    torch.manual_seed(seed)
    return MoEGPT(MoEConfig(V, **kw))

models = {"dense d_ff=192": build(dense=True),
          "MoE 4 experts, top-1": build(k=1, d_ff=192),
          "MoE 4 experts, top-2, d_ff=96": build(k=2, d_ff=96, renormalize=True)}
print(f"{'model':<32}{'total params':>13}{'val loss':>10}  final balance loss")
for name, m in models.items():
    hist = train_moe(m, train_data, steps=500, aux_weight=0.01)
    print(f"{name:<32}{sum(p.numel() for p in m.parameters()):>13,}{eval_loss(m, val_data):>10.3f}  {sum(hist['aux'][-20:]) / 20:.3f}")
```

```text
model                            total params  val loss  final balance loss
dense d_ff=192                         60,864     2.187  0.000
MoE 4 experts, top-1                  173,280     2.145  1.028
MoE 4 experts, top-2, d_ff=96          98,784     2.106  1.025
```

Both MoE models reach a lower validation loss than the dense model with the same active feed-forward size, and the balance loss stays close to its floor of 1, meaning the load is spread. They have more total parameters (the feed-forward layers hold 4 times as many weights in the top-1 model and 2 times as many in the top-2 model), which is the capacity the router lets them use at no extra compute per token. This is one seed on a tiny model: the direction agrees with the literature, but one seed cannot establish it here, and its size is not a general result. In the literature the advantage appears at equal *training compute* and grows with scale ([Fedus et al. 2022](#references)).

### Step 8: what the balancing weight does

Train the top-1 MoE again for 250 steps with balancing weight α = 0, 0.01 and 0.1, and look at the share of tokens each expert of the *first* layer receives on validation data:

```python
def layer_loads(m, data, layer=0):
    g = torch.Generator().manual_seed(7)
    from moe_layer import get_batch
    x, y = get_batch(data, m.cfg.context_length, 64, g)
    m.eval()
    with torch.no_grad():
        m(x, y)
    m.train()
    return [round(v, 2) for v in m.last_stats[layer]["load"].tolist()]

print("alpha   val loss   expert loads (layer 0)            expert loads (layer 1)")
for alpha in [0.0, 0.01, 0.1]:
    m = build(k=1, d_ff=192)
    train_moe(m, train_data, steps=250, aux_weight=alpha)
    print(f"{alpha:<7}{eval_loss(m, val_data):>9.3f}   {str(layer_loads(m, val_data, 0)):<32}  {layer_loads(m, val_data, 1)}")
```

```text
alpha   val loss   expert loads (layer 0)            expert loads (layer 1)
0.0        2.427   [0.07, 0.48, 0.0, 0.44]           [0.11, 0.38, 0.36, 0.15]
0.01       2.421   [0.23, 0.28, 0.33, 0.16]          [0.51, 0.17, 0.21, 0.11]
0.1        2.447   [0.24, 0.26, 0.21, 0.29]          [0.22, 0.31, 0.27, 0.2]
```

Without the loss (α = 0) the first layer sends 92% of the tokens to experts 1 and 3 and none to expert 2: that expert is dead, its parameters are never trained, and the model has effectively three experts of which two do almost all the work. With α = 0.01 the first layer spreads out, but the second layer still has one expert with half of the tokens. With α = 0.1 both layers are close to uniform. Stronger balancing may cost a little loss (here 2.447 against 2.421, within noise for one seed and 250 steps); a possible reason is that the best assignment for the task need not be uniform. A typical weight is of order 0.01 ([Fedus et al. 2022](#references) use 0.01), and the auxiliary term is added to the language-model loss with that weight, as `train_moe` does.

### Step 9: what does an expert specialise in?

For the top-1 MoE of step 7, count which expert each character is sent to. Characters are grouped into classes, and every row of the table shows how the class is distributed over the experts of layer 0 (the router sees only token and position embeddings plus one attention layer there) and layer 1.

```python
from moe_layer import get_batch

m = models["MoE 4 experts, top-1"]
g = torch.Generator().manual_seed(11)
x, y = get_batch(val_data, m.cfg.context_length, 128, g)
m.eval()
with torch.no_grad():
    m(x, y)
chars = [tok.chars[i] for i in x.flatten().tolist()]
klass = lambda c: ("vowel" if c in "aeiouAEIOU" else "space" if c == " " else "newline" if c == "\n"
                   else "punct" if c in ".,;:!?'-" else "upper" if c.isupper() else "consonant")
classes = ["vowel", "consonant", "upper", "space", "newline", "punct"]
for layer in range(2):
    routed = m.last_stats[layer]["idx"][:, 0].tolist()
    print(f"layer {layer}: share of each character class sent to expert 0 1 2 3")
    for cl in classes:
        sel = [e for c, e in zip(chars, routed) if klass(c) == cl]
        shares = [sel.count(e) / len(sel) for e in range(4)]
        print(f"  {cl:<10} n={len(sel):>5}   " + "  ".join(f"{s:.2f}" for s in shares))
```

```text
layer 0: share of each character class sent to expert 0 1 2 3
  vowel      n= 1134   0.84  0.01  0.00  0.15
  consonant  n= 1726   0.00  0.32  0.67  0.01
  upper      n=  273   0.00  0.16  0.12  0.72
  space      n=  614   0.00  0.95  0.00  0.05
  newline    n=  144   0.00  0.00  0.00  1.00
  punct      n=  205   0.00  0.01  0.78  0.21
layer 1: share of each character class sent to expert 0 1 2 3
  vowel      n= 1134   0.17  0.40  0.13  0.30
  consonant  n= 1726   0.21  0.20  0.36  0.23
  upper      n=  273   0.17  0.04  0.10  0.69
  space      n=  614   1.00  0.00  0.00  0.00
  newline    n=  144   0.53  0.00  0.42  0.06
  punct      n=  205   0.29  0.09  0.18  0.44
```

The first layer, whose router sees little more than the character itself, has sorted the alphabet by *type*: 84% of vowels go to expert 0, two thirds of consonants to expert 2, 95% of spaces to expert 1, every newline to expert 3 and most capitals to expert 3, punctuation mostly to expert 2. Nobody told the router these classes exist; it found that grouping characters this way makes the experts' jobs easier. In the second layer, where the router sees contextual hidden states, the pattern is less clean (spaces still all go to expert 0) because tokens are already described by their context rather than their identity. The authors of Mixtral report a similar picture for their model: no obvious assignment of experts by topic, but regularities tied to syntax and to the identity of tokens ([Jiang et al. 2024](#references)).

## Use it

PyTorch has no sparse MoE layer, so the library comparison here is for the loss and the model families. The balancing loss is often written with one-hot masks instead of `bincount`; the two forms agree (some implementations also skip the division by k, which makes a balanced top-2 model show a loss of 2 instead of 1, so compare absolute values only after checking the convention):

```python
torch.manual_seed(2)
E, N, k = 8, 64, 2
probs = torch.softmax(3 * torch.randn(N, E), -1)
idx = probs.topk(k, dim=-1).indices
mask = torch.nn.functional.one_hot(idx, E).float()          # (N, k, E)
f_onehot = mask.sum(1).mean(0) / k                          # share of assignments per expert
loss_onehot = E * (f_onehot * probs.mean(0)).sum()
print("bincount form:", round(load_balancing_loss(probs, idx, E).item(), 6), "  one-hot form:", round(loss_onehot.item(), 6))

# The same layer on 4 experts with and without capacity: tokens over capacity contribute only through the residual.
layer = MoELayer(d_model=8, d_ff=16, n_experts=4, k=1, capacity_factor=0.5)
with torch.no_grad():
    layer.router.weight.normal_(std=2.0)
x = torch.randn(32, 8)
y, s = layer(x)
dropped = ~s["keep"].squeeze(1)
print(f"capacity {expert_capacity(32, 4, 1, 0.5)} per expert: dropped {int(dropped.sum())} of 32 tokens;"
      f" their layer output is exactly zero: {bool((y[dropped] == 0).all())}")
```

```text
bincount form: 1.009382   one-hot form: 1.009382
capacity 4 per expert: dropped 19 of 32 tokens; their layer output is exactly zero: True
```

To work with real MoE checkpoints you use Hugging Face `transformers` (optional, downloads a configuration or weights, so it does not run in the book). The configuration of Mixtral exposes exactly the quantities of this chapter:

```python
# no-run
from transformers import AutoConfig

cfg = AutoConfig.from_pretrained("mistralai/Mixtral-8x7B-v0.1")
print(cfg.num_local_experts, cfg.num_experts_per_tok)      # 8 experts, top-2
print(cfg.router_aux_loss_coef)                              # weight of the load-balancing loss (alpha)
# model(..., output_router_logits=True) returns the router logits and adds the auxiliary loss to the output
```

Training MoE models at scale needs expert parallelism: experts live on different devices and tokens travel there and back in an all-to-all exchange, which is where the capacity buffer (fixed shapes) and the balance (equal work per device) come from. Libraries such as DeepSpeed and Megatron-LM provide it ([14.5](../../14-ml-production/05-distributed-training/README.md)).

## Common mistakes

- **Counting only active parameters when sizing hardware.** Memory holds *all* experts. A 47B-parameter MoE needs the memory of a 47B model even though each token costs about as much as a 13B one. Latency can also be worse than the FLOPs suggest, because tokens in one batch touch many different experts.
- **Comparing a dense and an MoE model at equal *total* parameters.** The MoE model is meant to match a dense model of the same *active* parameters (equal compute per token) at higher quality. Equal total parameters would put the MoE model at a disadvantage in compute.
- **Normalising the gates for k = 1.** The gate is then 1, the router gets no gradient from the output, and only the auxiliary loss trains it (step 2).
- **Skipping the balancing loss, or only watching the average.** Check the per-expert loads f_i, in every layer. A loss that looks fine can hide dead experts (step 8). Also check them on realistic data, because a router that balances a random batch can still be uneven on a domain-specific one.
- **Reading routing as topic specialisation.** The Mixtral paper's routing analysis found no clear division by subject, and step 9 shows specialisation by token type in our small model. Do not expect "the maths expert".
- **Choosing the capacity factor without measuring drops.** Log the dropped fraction. At serving time many systems avoid dropping altogether by processing every assigned token, at the price of irregular shapes.

## Summary

- MoE replaces each feed-forward layer by E experts and a router; each token goes to the top-k experts and the outputs are mixed with gate weights. Compute per token follows the active parameters, memory the total.
- Gates: softmax over the chosen logits (k ≥ 2; Shazeer, Mixtral) or the full-softmax probability (Switch, k = 1). For k = 1 a normalised gate would be constant and the router would learn nothing from the output.
- Balancing: L = E·Σ f_i P_i with f the load fractions and P the mean router probabilities; L = 1 for uniform routing and L = E for collapse; the gradient lowers the probability of overloaded experts. Shazeer's importance loss (CV²) and Zoph's z-loss are related regularisers. Always monitor the loads themselves.
- Capacity = ceil(cf · k · N / E) per expert; overflow tokens skip the expert and travel on the residual. Even random routing drops tokens at cf = 1; skewed routing needs large buffers.
- Mixtral 8x7B: 46.7B total, 12.9B active, by arithmetic on its published configuration.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Jacobs, R. A., Jordan, M. I., Nowlan, S. J., Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79-87. https://doi.org/10.1162/neco.1991.3.1.79
- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., Dean, J. (2017). Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. *ICLR 2017*. https://arxiv.org/abs/1701.06538
- Lepikhin, D., et al. (2021). GShard: scaling giant models with conditional computation and automatic sharding. *ICLR 2021*. https://arxiv.org/abs/2006.16668
- Fedus, W., Zoph, B., Shazeer, N. (2022). Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity. *Journal of Machine Learning Research*, 23(120), 1-39. https://jmlr.org/papers/v23/21-0998.html
- Zoph, B., et al. (2022). ST-MoE: designing stable and transferable sparse expert models. https://arxiv.org/abs/2202.08906
- Zhou, Y., et al. (2022). Mixture-of-experts with expert choice routing. *NeurIPS 2022*. https://arxiv.org/abs/2202.09368
- Jiang, A. Q., et al. (2024). Mixtral of experts. https://arxiv.org/abs/2401.04088
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 3.
