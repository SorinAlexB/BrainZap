# 16.4 Mechanistic interpretability

> Track: **Deep** · Time: ~80 min · Prerequisites: [9.4 Attention](../../09-architectures/04-attention/README.md), [9.5 The Transformer from scratch](../../09-architectures/05-transformer-from-scratch/README.md), [6.20 Interpretability: feature importance and SHAP](../../06-classical-ml/20-interpretability/README.md)
>
> You will be able to: train a tiny transformer and read its algorithm out of its attention patterns and weights, apply a logit lens, direct logit attribution, linear probes and activation patching, and explain what each does and does not prove; build a toy model of superposition and recover its features with a sparse autoencoder.

**Origin.** The programme of reverse-engineering neural networks into human-readable circuits was set out by Olah et al. (2020, "Zoom In"). Elhage et al. (2021) gave the mathematical framework for transformer circuits and Olsson et al. (2022) described induction heads, an attention circuit behind in-context copying. Linear probes for intermediate layers go back to Alain and Bengio (2016); the logit lens was a 2020 blog post by nostalgebraist. Activation patching grew out of causal mediation analysis (Vig et al., 2020; Meng et al., 2022) and was used to find a circuit in GPT-2 small by Wang et al. (2023). Elhage et al. (2022) built the toy model of superposition, and Bricken et al. (2023) and Cunningham et al. (2023) trained sparse autoencoders to undo it ([references](#references)).

## Why this matters

A model that passes every test can still be right for the wrong reason, and tests only tell you about the inputs you tried. Interpretability asks what computation the weights implement, so that you can check it, debug it and, ideally, trust it on inputs you have never seen. The field is young. What works well today is small, controlled cases: a model trained on a task whose algorithm you can write down, where you can check your reading of the circuit against the truth. That is what this chapter does. Results on large language models exist (the references point to some), but they rest on the same tools, which is why it is worth knowing what each tool measures and where it can mislead you.

## Intuition

Treat the network as a program you are trying to read. A transformer has a convenient structure for that: every layer **reads from and writes to a shared vector**, the **residual stream**, so the final prediction is a sum of contributions that each head and layer added. Two questions organise everything:

- *Where does the information live?* (probes, logit lens)
- *What causes the output?* (attribution, ablation, patching)

The first can only show that information is present. The second intervenes on the model and watches the output, which is the only kind of evidence that something is *used*.

We study a model small enough to read completely. Its task is key-value lookup: the input is `k1 v1 k2 v2 k3 v3 q`, three distinct keys each followed by a value, and then a query that repeats one of the keys. The output is the value that followed that key. To do this, the model needs two steps that no single attention layer can do alone: first, at each value, find out which key came right before it; second, at the query, find the value whose stored key matches.

```mermaid
flowchart LR
    subgraph "Layer 0"
      A["head that attends to the<br/>previous token: copy the key<br/>into the value position"]
    end
    subgraph "Layer 1"
      B["at the query: attend to the<br/>value whose stored key<br/>equals the query, copy it"]
    end
    A --> B --> C["logits: the value"]
```

That diagram is our *hypothesis*. The chapter tests it with five tools. A hypothesis that the tools do not support is wrong, however neat.

## The idea, precisely

### The model and its exact decomposition

Our transformer has no layer norm and no MLP, only attention. For an input of T tokens, the residual stream starts as `x⁰ = E[tokens] + P[positions]`. Layer ℓ has H heads. Head h computes

```text
q = x Wq,  k = x Wk,  v = x Wv                  (each T × d_head)
A = softmax( q kᵀ / √d_head + causal mask )     (the attention pattern, T × T)
head output = A v Wo                            (T × d_model)
```

and the layer adds the sum of its heads' outputs to the stream. The logits are `x_final · W_U`. Because everything is added and nothing is normalised,

```text
x_final = x⁰ + Σ_{ℓ,h} head_output(ℓ, h)       and       logits = x_final W_U
```

exactly, so the logit of any token is a sum of one term per component. Real transformers have layer norms and MLPs, which make this only approximately true; that is a reason our toy case is easier than a production model, not a different method.

A head has two nearly independent jobs (Elhage et al., 2021): the **QK circuit** (`Wq Wkᵀ`) decides *where* to look, and the **OV circuit** (`Wv Wo`) decides *what to write* once it looks.

### The five tools

1. **Reading the attention pattern and the weights.** Cheap and often suggestive. Caveat: an attention weight says where information is read from, not how much the output depends on it.
2. **Logit lens** (nostalgebraist, 2020). Multiply the residual stream at an earlier point by the final unembedding `W_U` and read off the prediction. It shows the layer at which the answer first becomes readable. In models with layer norm before the unembedding, the lens must include it; later work trains a small affine map per layer instead (Belrose et al., 2023, the "tuned lens"). We have no layer norm, so the plain lens is the right one here.
3. **Direct logit attribution (DLA).** Project each component's output onto the direction `W_U[:, a] − W_U[:, b]` for the correct token a and a rival b. Because the logits are a sum, the terms add up to the logit difference exactly. DLA only counts direct effects: a head in layer 0 that helps layer 1 gets no credit here.
4. **Linear probes** (Alain and Bengio, 2016). Fit a linear classifier from a layer's activations to a property (here: the key that precedes a value). High accuracy means the property is linearly decodable there. It does not mean the model uses it, and a flexible probe can learn the property itself rather than read it (Hewitt and Liang, 2019). Always include a place where the answer must be chance.
5. **Activation patching** (also called causal tracing or interchange intervention). Run the model on a *clean* prompt and a *corrupted* prompt that differ in one controlled way, then copy one activation from one run into the other and see how the output changes. We measure the **logit difference** between the clean answer a and the corrupted answer b, `LD = logit[a] − logit[b]`, and report the fraction restored:

```text
restored = (LD_patched − LD_corrupt) / (LD_clean − LD_corrupt)
```

0 means the component carried nothing relevant, 1 means it carries everything that distinguishes the two runs. Patching clean into corrupt (*denoising*) tests whether a component is sufficient to restore the behaviour; patching corrupt into clean (*noising*) tests whether it is necessary. These can disagree when several components do the same job (Heimersheim and Nanda, 2024 discuss how to choose and read them).

### Superposition and sparse autoencoders

Can a layer with m dimensions hold more than m features? If features are **sparse**, meaning each is rarely active, then yes, approximately. Write the directions as vectors in R^m; if two feature directions are not orthogonal, activating one slightly activates the other (**interference**), but when features seldom co-occur the interference is rare and cheap. This is **superposition**. Elhage et al. (2022) studied a toy model with n features x ∈ [0, 1]ⁿ, a bottleneck of m < n dimensions and a ReLU output:

```text
h = W x   (W is m × n),         x̂ = ReLU( Wᵀ h + b ),         loss = mean (x̂ − x)²
```

where each feature is zero with probability S (the **sparsity**) and uniform on [0, 1] otherwise. Column i of W is the direction of feature i. If S = 0, the best the model can do is keep about m dimensions' worth of features, with no interference. As S grows, the model stores more and more features at the cost of interference.

If the hidden vectors h of such a model are all we observe, how do we recover the n feature directions? A **sparse autoencoder** (SAE) learns an over-complete dictionary: it encodes `f = ReLU(W_enc (h − b_dec) + b_enc)` into d_dict > m latents, decodes `ĥ = W_dec f + b_dec`, and is trained to minimise reconstruction error plus an L1 penalty that makes f sparse:

```text
loss = mean ‖h − ĥ‖²  +  λ · mean ‖f‖₁
```

The columns of `W_dec` are held at unit norm; otherwise the model could shrink f and grow W_dec to dodge the penalty. If the data really is a sparse combination of directions, the dictionary that reconstructs well *and* is sparse should be those directions (Bricken et al., 2023; Cunningham et al., 2023). Our advantage is that we know the true directions, so we can measure recovery by cosine similarity; on a real language model nobody has that ground truth, which is the central difficulty of the method.

## Build it

The code is in [`src/mechinterp.py`](src/mechinterp.py) (model, cache, tools) and [`src/superposition.py`](src/superposition.py) (toy model and SAE).

### Step 1: train the model

```python
import numpy as np
import torch
from mechinterp import (ablate_head_accuracy, accuracy, attention_on_matching_value,
                        direct_logit_attribution, logit_lens, make_batch, ov_copy_score,
                        patch_head, probe_features, qk_match_matrix, swap_two_keys, train_model)

torch.manual_seed(0)
model = train_model(steps=1500, seed=0)
print("accuracy:", accuracy(model))
tokens, answers = make_batch(np.random.default_rng(7), 1000)
print("example:", tokens[0].tolist(), "-> answer", answers[0].item())
```

```text
accuracy: 1.0
example: [5, 14, 4, 14, 7, 9, 5] -> answer 14
```

Tokens 0 to 7 are keys, 8 to 15 are values. In the example the query (last token) is a key that appears in the context; the answer is the value that followed it. A two-layer, two-head model with a 32-dimensional residual stream solves the task in about ten seconds on a CPU.

### Step 2: read the attention

If layer 0 contains a "previous token" head, then at each value position (1, 3, 5) it should put most weight on the position just before. For layer 1, measure the attention that the last position pays to the value following the matching key:

```python
cache = {}
with torch.no_grad():
    model(tokens, cache=cache)
pat0 = cache["pattern.0"].mean(0)               # average over the 1000 prompts
for h in range(2):
    prev = [pat0[h, i, i - 1].item() for i in (1, 3, 5)]
    self_ = [pat0[h, i, i].item() for i in (1, 3, 5)]
    print(f"L0H{h}: weight on previous token {np.round(prev, 2)}, on itself {np.round(self_, 2)}")
for h in range(2):
    print(f"L1H{h}: attention on the matching value:", round(attention_on_matching_value(model, tokens, 1, h), 3))
```

```text
L0H0: weight on previous token [0.9  0.92 0.94], on itself [0.1  0.04 0.03]
L0H1: weight on previous token [0.15 0.04 0.01], on itself [0.85 0.87 0.89]
L1H0: attention on the matching value: 0.964
L1H1: attention on the matching value: 0.96
```

Head L0H0 is a previous-token head: from each value position it looks at the key before it. L0H1 mostly looks at its own position. Both layer-1 heads put about 96% of their attention on the right value, the one the answer is copied from. The hypothesis is consistent with attention, which is suggestive but not yet evidence.

### Step 3: read the circuit from the weights

The OV circuit of a layer-1 head, seen through the embedding and unembedding of the value tokens, says what the head writes when it reads a value token. A positive diagonal means "copy": reading token v raises the logit of v. The QK circuit, seen through the key that L0H0 stored, says which query matches which stored key; a high diagonal means "match equal keys". Both are approximations from the weights alone (we ignore positional terms and other heads).

```python
for h in range(2):
    S = qk_match_matrix(model, layer=1, head=h)
    off = (S.sum() - S.diag().sum()) / 56
    print(f"L1H{h}: OV copy score {ov_copy_score(model, 1, h):.2f};  "
          f"QK diagonal {S.diag().mean():.1f} vs off-diagonal {off:.1f};  "
          f"argmax on diagonal for {int((S.argmax(1) == torch.arange(8)).sum())}/8 keys")
```

```text
L1H0: OV copy score 2.99;  QK diagonal 7.7 vs off-diagonal -0.8;  argmax on diagonal for 8/8 keys
L1H1: OV copy score 2.65;  QK diagonal 6.1 vs off-diagonal -0.6;  argmax on diagonal for 8/8 keys
```

This is the whole algorithm, read from parameters: L1 heads match the query against keys that L0H0 wrote into the value positions, then copy the value they find. Notice what we did not do: we did not run any data: this evidence is independent of the input distribution, and for the same reason it cannot show that the model uses these pathways on real inputs. That needs interventions.

### Step 4: logit lens and direct logit attribution

We use the corrupted prompts of the next step to define a rival token b (the value that would be right if two keys had been swapped), and look at the clean prompts' correct answer a.

```python
rng = np.random.default_rng(7)
corrupt, ans_a, ans_b = swap_two_keys(tokens, rng)
keep = ans_a != ans_b
clean, corrupt, ans_a, ans_b = tokens[keep], corrupt[keep], ans_a[keep], ans_b[keep]
print("prompts with distinct clean/corrupt answers:", len(clean))

stages = ["embedding", "after layer 0", "after layer 1"]
for name, logits in zip(stages, logit_lens(model, clean)):
    print(f"logit lens, {name:14s}: correct token is top-1 for {(logits.argmax(-1) == ans_a).float().mean():.3f} of prompts")

dla = direct_logit_attribution(model, clean, ans_a, ans_b)
print({k: round(v, 2) for k, v in dla.items()})
```

```text
prompts with distinct clean/corrupt answers: 890
logit lens, embedding     : correct token is top-1 for 0.109 of prompts
logit lens, after layer 0 : correct token is top-1 for 0.269 of prompts
logit lens, after layer 1 : correct token is top-1 for 1.000 of prompts
{'embed': -0.04, 'L0H0': 0.02, 'L0H1': -0.01, 'L1H0': 7.45, 'L1H1': 6.17}
```

The answer is hardly readable before layer 1 acts (0.27 after layer 0, where chance is 0.125) and fully readable after it. Direct attribution agrees: the two layer-1 heads supply essentially all of the logit difference, and the embedding and layer-0 heads contribute almost nothing directly. The layer-0 heads matter indirectly, through what they feed to layer 1, and DLA cannot see that. Patching can.

### Step 5: probes with a chance baseline

At a value position (position 1) can we decode which key came before it? At layer 0's input, that vector is just the value's embedding plus a position embedding: no key information exists, so a probe must be at chance. After layer 0 the previous-token head has copied the key in.

```python
from sklearn.linear_model import LogisticRegression

probe_tokens, _ = make_batch(np.random.default_rng(11), 4000)
key_labels = probe_tokens[:, 0].numpy()
for stage in ("resid_pre.0", "resid_pre.1", "resid_final"):
    X = probe_features(model, probe_tokens, stage, position=1)
    probe = LogisticRegression(max_iter=2000).fit(X[:3000], key_labels[:3000])
    print(f"{stage:12s} held-out probe accuracy for the preceding key: {probe.score(X[3000:], key_labels[3000:]):.3f}")
```

```text
resid_pre.0  held-out probe accuracy for the preceding key: 0.118
resid_pre.1  held-out probe accuracy for the preceding key: 1.000
resid_final  held-out probe accuracy for the preceding key: 1.000
```

Chance is 0.125. The probe at the input is at chance, and after layer 0 it is perfect. The probe locates *where* the key information appears, which matches the weights reading of Step 3. It does not by itself show that layer 1 relies on it. For that, intervene.

### Step 6: activation patching and ablation

Clean prompt: the original. Corrupted prompt: the query's key is swapped with another key in the context, so the same query now points to a different value (the tokens, and their counts, are unchanged). We patch each head's output, one position at a time, from the clean run into the corrupted run and report the fraction of the logit difference restored:

```python
print("restored fraction; columns are positions 0..6 (6 = the query)")
for layer in range(2):
    for head in range(2):
        row = [patch_head(model, clean, corrupt, layer, head, pos, ans_a, ans_b) for pos in range(7)]
        print(f"L{layer}H{head}", " ".join(f"{v:5.2f}" for v in row))
```

```text
restored fraction; columns are positions 0..6 (6 = the query)
L0H0  0.00  0.33  0.00  0.31  0.00  0.33 -0.00
L0H1 -0.00  0.00 -0.00  0.00 -0.00  0.00  0.00
L1H0  0.00  0.00  0.00  0.00  0.00  0.00  0.55
L1H1  0.00  0.00  0.00  0.00  0.00  0.00  0.45
```

Only two groups of cells light up. Patching L0H0 at the value positions (1, 3, 5) restores about a third of the effect at each: on every prompt exactly two of the three pairs were disturbed and each of the two accounts for half the effect, so a given position matters in two thirds of the prompts and restores half of the effect there (2/3 × 1/2 = 1/3). The three positions together account for the whole effect. Patching the layer-1 heads at the query position restores a share each, and the two shares sum to about 1: the late heads split the copying job. L0H1 and the other positions do nothing in this test. This is causal evidence for the previous-token head and the two late heads, which the attention patterns only suggested.

Patching asks "is this component sufficient to restore the behaviour?". Ablation asks "is it necessary?". Zero out a head's output everywhere and measure accuracy on fresh prompts:

```python
test_tokens, test_answers = make_batch(np.random.default_rng(5), 2000)
for layer in range(2):
    for head in range(2):
        print(f"ablate L{layer}H{head}: accuracy {ablate_head_accuracy(model, test_tokens, test_answers, layer, head):.3f}")
```

```text
ablate L0H0: accuracy 0.438
ablate L0H1: accuracy 0.784
ablate L1H0: accuracy 0.955
ablate L1H1: accuracy 0.979
```

Removing L0H0 cuts accuracy from 1.0 to 0.44, so it is the critical early head. Removing a single late head costs little: the other still copies, and half the logit difference is still enough to keep the argmax. (The patching shares add to 1 for a different reason: layer 1 writes directly to the logits, so each head's restored share is its direct contribution.) Removing L0H1 costs more than patching suggested (accuracy 0.78): zero ablation puts the stream in a state the model never saw, so it breaks things the head does not normally do. This is the standard warning about zero ablation; replacing the head's output with its mean is gentler (exercise 3). Another seed we tried distributed the layer-0 work differently between the two heads, so a circuit story from one training run needs checking on others before it is called a property of the task.

### Step 7: superposition

Twenty features, five hidden dimensions, four sparsity levels. For each we train the toy model, count features whose written direction has norm above 0.9 ("represented"), and compare the loss with the best scheme that never shares a dimension: store 5 features exactly and output the mean for the other 15.

```python
from superposition import (keep_top_features_loss, reconstruction_loss,
                           represented_features, train_toy)

n, m = 20, 5
for S in (0.0, 0.5, 0.9, 0.97):
    toy = train_toy(n, m, S, steps=3000, seed=0)
    print(f"sparsity {S:4.2f}: represented {represented_features(toy):2d}/20   "
          f"loss {reconstruction_loss(toy, S):.4f}   no-superposition baseline {keep_top_features_loss(n, m, S):.4f}")
```

```text
sparsity 0.00: represented  0/20   loss 0.0628   no-superposition baseline 0.0625
sparsity 0.50: represented 10/20   loss 0.0714   no-superposition baseline 0.0781
sparsity 0.90: represented 19/20   loss 0.0136   no-superposition baseline 0.0231
sparsity 0.97: represented 20/20   loss 0.0021   no-superposition baseline 0.0073
```

With dense features (S = 0) no feature is represented cleanly and the loss only equals the baseline: nothing is gained by sharing. At S = 0 the model still uses all 5 dimensions (the squared column norms of W sum to about 5), but because every feature is equally important it spreads them over a 5-dimensional subspace rather than picking 5 features; Elhage et al. see "the top m features" because their features have decaying importance. At S = 0.5 the model packs 10 features into 5 dimensions and beats the baseline; at S = 0.9 it packs 19, and at S = 0.97 all 20, at about a third of the baseline loss. Five dimensions cannot hold 20 orthogonal directions, so these directions overlap and the model is tolerating interference to reduce its loss. The representation of one feature is spread across many dimensions, so looking at individual neurons would be misleading: the features are directions, not coordinates.

### Step 8: a sparse autoencoder recovers the features

Take the S = 0.97 model, generate 100,000 hidden vectors, and train SAEs with a 40-latent dictionary. Ground truth is the toy model's own W: for each true feature direction we find the closest decoder column by cosine similarity.

```python
from superposition import feature_recovery, sparse_features, train_sae

toy = train_toy(n, m, 0.97, steps=3000, seed=0)
x = sparse_features(np.random.default_rng(1), 100_000, n, 0.97)
with torch.no_grad():
    acts = toy.hidden(x)
print("mean squared norm of the hidden vectors:", round(acts.pow(2).sum(1).mean().item(), 3))
for l1 in (0.03, 0.1, 0.3):
    sae = train_sae(acts, d_dict=40, l1=l1, steps=6000)
    with torch.no_grad():
        recon, f = sae(acts[:20000])
        mse = (acts[:20000] - recon).pow(2).sum(1).mean().item()
        l0 = (f > 1e-3).float().sum(1).mean().item()
    cos = feature_recovery(toy.W.detach(), sae)
    print(f"l1={l1:<5}  reconstruction error {mse:.3f}  active latents {l0:.2f}  "
          f"mean best cosine {cos.mean():.3f}  true features recovered (cos > 0.95): {int((cos > 0.95).sum())}/20")

rand = torch.nn.functional.normalize(torch.randn(5, 40, generator=torch.Generator().manual_seed(0)), dim=0)
true = torch.nn.functional.normalize(toy.W.detach(), dim=0)
print("random 40-direction dictionary: mean best cosine", round((true.T @ rand).max(1).values.mean().item(), 3))
```

```text
mean squared norm of the hidden vectors: 0.26
l1=0.03   reconstruction error 0.001  active latents 3.34  mean best cosine 0.853  true features recovered (cos > 0.95): 2/20
l1=0.1    reconstruction error 0.005  active latents 2.58  mean best cosine 0.842  true features recovered (cos > 0.95): 3/20
l1=0.3    reconstruction error 0.042  active latents 1.15  mean best cosine 0.993  true features recovered (cos > 0.95): 20/20
random 40-direction dictionary: mean best cosine 0.812
```

Everything hinges on the penalty. With a weak L1 term the SAE reconstructs the vectors almost perfectly with many latents active, but the latents are mixtures: only a few true features are recovered. With λ = 0.3 it recovers all 20 directions (mean cosine 0.99) at a price: the reconstruction error is about 16% of the mean squared norm, because the L1 penalty shrinks the activations. A random dictionary of the same size gets a mean best cosine of 0.81 (last line), so 0.99 is far from chance, while the two weak-penalty dictionaries (0.84 and 0.85) are barely better than random. The lessons carry over to real SAEs: sparsity versus reconstruction is a trade-off you choose, in practice an over-complete dictionary is needed to find the true features reliably (a 20-latent dictionary got stuck below full recovery in our trials), and, unlike here, with real models there is no ground truth to compare against. Variants such as top-k SAEs (Gao et al., 2024) drop the L1 penalty and so avoid its shrinkage; exercise 5 builds one.

## Use it

Our attention was written by hand so that every head's output could be read and replaced. Check it against PyTorch's fused attention:

```python
import torch.nn.functional as F

with torch.no_grad():
    x0 = cache["resid_pre.0"]
    q, k, v = (x0 @ W[0][0] for W in (model.W_Q, model.W_K, model.W_V))
    z = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], is_causal=True)[:, 0]
    print("matches torch attention to 1e-5:", bool(torch.allclose(z @ model.W_O[0][0], cache["head_out.0"][:, :, 0], atol=1e-5)))
```

```text
matches torch attention to 1e-5: True
```

For real pretrained models, researchers use libraries that add the same hooks to existing architectures. TransformerLens (Nanda and contributors) is one; it needs downloaded weights, so the snippet below is optional and not run here:

```python
# no-run  (needs `pip install transformer_lens` and a download; check the library's docs, the API may have changed)
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2")
logits, cache = model.run_with_cache("When Mary and John went to the store, John gave a drink to")
print(cache["pattern", 0].shape)   # layer-0 attention patterns
```

## Common mistakes

- **Reading attention as explanation.** Attention weights show where information is read, not what the output depends on. Confirm with an intervention.
- **Probing without a baseline.** A probe that decodes a property shows only that it is decodable. Include a layer where the answer must be chance, compare against a probe on a shuffled or control task, and use a weak (linear) probe.
- **Trusting one corruption.** Patching results depend on how you corrupt the input and on whether you denoise or noise. Use more than one corruption and report both directions when they matter, and remember that backup components can hide an important head.
- **Zero ablation as ground truth.** It creates activations the model never produced. Prefer mean or resampled ablation and say which you used.
- **Calling a direction a neuron.** In superposition a feature is a direction across many neurons; per-neuron analysis then finds mixtures. Check for polysemantic units before naming a neuron.
- **Believing an SAE feature because its label sounds right.** On real models, SAE features are a lens whose quality depends on the dictionary size and the sparsity penalty, and a reconstruction that loses accuracy may omit what matters. Check that substituting the SAE reconstruction into the model keeps the loss near the original (exercise 6 does this on the toy model).
- **Generalising from one trained model.** A circuit found in one seed may differ in the next. Say "this model", not "the task".

## Summary

- A transformer's residual stream is a sum of what each component wrote; in an attention-only model without layer norm the logits are an exact sum, so direct logit attribution is exact.
- Attention patterns and weights give hypotheses; the QK circuit says where a head looks, the OV circuit what it writes.
- The logit lens shows when an answer becomes readable; probes show where a property is decodable; neither shows use.
- Activation patching and ablation intervene on the model: denoising tests sufficiency, noising tests necessity, and both depend on the choice of corrupted prompt.
- With sparse features, a layer can store more features than dimensions (superposition) by tolerating interference; features are directions, not neurons.
- Sparse autoencoders try to recover those directions with a sparse, over-complete dictionary; recovery depends on the sparsity penalty and dictionary size, and on real models there is no ground truth to check it against.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Olah, C., Cammarata, N., Schubert, L., Goh, G., Petrov, M., Carter, S. (2020). Zoom in: an introduction to circuits. Distill. https://distill.pub/2020/circuits/zoom-in/
- Elhage, N., et al. (2021). A mathematical framework for transformer circuits. Transformer Circuits Thread. https://transformer-circuits.pub/2021/framework/index.html
- Olsson, C., et al. (2022). In-context learning and induction heads. Transformer Circuits Thread. https://arxiv.org/abs/2209.11895
- Elhage, N., et al. (2022). Toy models of superposition. Transformer Circuits Thread. https://arxiv.org/abs/2209.10652
- Alain, G., Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. https://arxiv.org/abs/1610.01644
- Hewitt, J., Liang, P. (2019). Designing and interpreting probes with control tasks. EMNLP 2019. https://arxiv.org/abs/1909.03368
- nostalgebraist (2020). Interpreting GPT: the logit lens. LessWrong blog post.
- Belrose, N., et al. (2023). Eliciting latent predictions from transformers with the tuned lens. https://arxiv.org/abs/2303.08112
- Vig, J., et al. (2020). Investigating gender bias in language models using causal mediation analysis. NeurIPS 2020.
- Meng, K., Bau, D., Andonian, A., Belinkov, Y. (2022). Locating and editing factual associations in GPT. NeurIPS 2022. https://arxiv.org/abs/2202.05262
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., Steinhardt, J. (2023). Interpretability in the wild: a circuit for indirect object identification in GPT-2 small. ICLR 2023. https://arxiv.org/abs/2211.00593
- Heimersheim, S., Nanda, N. (2024). How to use and interpret activation patching. https://arxiv.org/abs/2404.15255
- Bricken, T., et al. (2023). Towards monosemanticity: decomposing language models with dictionary learning. Transformer Circuits Thread. https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Cunningham, H., Ewart, A., Riggs, L., Huben, R., Sharkey, L. (2023). Sparse autoencoders find highly interpretable features in language models. https://arxiv.org/abs/2309.08600
- Gao, L., et al. (2024). Scaling and evaluating sparse autoencoders. https://arxiv.org/abs/2406.04093
