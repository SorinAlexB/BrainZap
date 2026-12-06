# 10.7 Multimodal models

> Track: **Deep** · Time: ~105 min · Prerequisites: [10.3 Vision Transformers and CLIP](../03-vision-transformers-and-clip/README.md), [9.4 Attention](../../09-architectures/04-attention/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md)
>
> You will be able to: explain why fusing modalities by concatenation can fail, implement the CLIP (InfoNCE) and sigmoid contrastive losses and check them against independent computations, train a two-tower model on synthetic paired features and use it for retrieval and zero-shot classification, describe and build the three standard ways of feeding images to a language model (prefix tokens, gated cross-attention and a query resampler), and combine several representations of one row (words, an embedding bag, text-derived tabular features, bucketed numbers), measuring each by ablation and catching a leaking input with permutation importance.

**Origin.** Combining modalities has a long history; [Baltrušaitis, Ahuja and Morency (2019)](#references) survey it and give the taxonomy used below. The current wave started when contrastive pretraining on web image-text pairs worked at scale: CLIP ([Radford et al. 2021](#references)) and ALIGN ([Jia et al. 2021](#references)); [SigLIP](#references) (Zhai et al. 2023) replaced the softmax loss with a pairwise sigmoid. Language models that see images followed: Flamingo ([Alayrac et al. 2022](#references)) with gated cross-attention, BLIP-2 ([Li et al. 2023](#references)) with a query transformer, and LLaVA ([Liu et al. 2023](#references)) with a plain projection into the language model's input.

## Why this matters

Most real data is not one modality: a product has a photo, a title and reviews; a clinical record has scans and notes; a video has frames, sound and subtitles. Two problems recur. First, how to *combine* signals so the model can use relations between them, not just each one separately. Second, how to get data: labelled multimodal data is rare, but loosely paired data (captions, alt text, subtitles) is plentiful, and a contrastive loss turns it into supervision. These two ideas are the heart of CLIP-style retrieval, of text-conditioned image generation, and of every multimodal chat model.

## Intuition

**Fusion.** Suppose a model must decide whether a photo and a caption *agree*. The photo alone says nothing about agreement, and neither does the caption alone; the answer lives in their relation. A model that scores each modality separately and adds the scores (**late fusion**) cannot see relations, and neither can a linear model on concatenated features (**early fusion** with a linear head), because a linear function of the concatenation is a sum of a function of the image and a function of the text. You need an interaction: a multiplicative term, a nonlinear network on the concatenation, or attention from one modality to the other. Step 1 shows this with a labelled example where every unimodal and every additive model is at chance.

**Contrastive alignment.** Take a batch of N matching (image, caption) pairs. Encode each image and caption into vectors and compute all N² cosine similarities. The N diagonal entries are matches, the N² − N others are mismatches for free. Train the encoders so that each image is most similar to its own caption among the N captions, and each caption to its own image. Both encoders end up in one shared space where "dog photo" and "a photo of a dog" are close, which gives retrieval and, by embedding class names as captions, classification without class labels (**zero-shot**).

**Vision-language models.** A language model reads a sequence of token embeddings. An image is converted into a short sequence of embeddings in the same space (a vision encoder, then a small adapter), and the language model reads them like words, or looks at them through extra attention layers.

```mermaid
flowchart LR
    I[image] --> V[vision encoder]
    V --> A["adapter: projector, resampler, or cross-attention keys and values"]
    A --> L[language model]
    T[text tokens] --> L
    L --> O[answer tokens]
```

## The idea, precisely

**Fusion strategies.** Let x be image features and y text features.

```text
early (concatenate):    f([x ; y])                  a nonlinear f can model interactions; a linear f cannot
late (combine outputs): g(a(x), b(y))               with g = sum or average: no interactions
multiplicative:         x yᵀ  (outer product), or (W x) ⊙ (V y)
cross-attention:        text tokens are queries, image tokens are keys and values
```

A linear model on [x ; y] computes wᵀx + vᵀy, a sum of a function of x and a function of y. A linear model on the outer product x yᵀ computes Σ_ij w_ij x_i y_j, which is bilinear: it can express "x and y have the same sign".

**InfoNCE and CLIP.** Let u_i and v_i be the L2-normalized image and text embeddings of pair i, and s_ij = s · u_i · v_j the scaled cosine similarity, where s = 1/τ is the inverse of the temperature τ, as in [10.3](../03-vision-transformers-and-clip/README.md) (CLIP learns it; it is stored as log s so it stays positive). The row loss treats row i as an N-way classification of which text goes with image i, the column loss does the same for texts:

```text
L = ½ · [ (1/N) Σ_i ( −s_ii + log Σ_j exp(s_ij) )   +   (1/N) Σ_j ( −s_jj + log Σ_i exp(s_ij) ) ]
```

Three facts. (1) With all s equal, each softmax is uniform and L = log N. (2) The gradient with respect to a logit in one row is softmax_ij − [i = j]: it raises the matching logit and lowers each wrong one in proportion to how likely the model finds it, so *hard negatives dominate*. (3) The one-directional InfoNCE loss with N − 1 negatives is a lower bound on the mutual information between the paired variables: I(image; text) ≥ log N − L (van den Oord et al. 2018). The bound can never exceed log N, which is one reason contrastive models want large batches: CLIP used N = 32,768.

**Sigmoid loss (SigLIP).** Replace the softmax over the batch with an independent binary decision for every pair, using a learnable scale t and bias b:

```text
L_sig = −(1/N) Σ_{i,j} log σ( z_ij · (t · u_i·v_j + b) ),    z_ii = +1, z_ij = −1 for i ≠ j
```

Each pair is its own logistic regression, so no term needs a sum over the whole batch, which simplifies distributed training. Negatives outnumber positives N − 1 to 1, and the learnable bias b absorbs that imbalance.

**Three recipes for a language model that sees.**

- *Prefix tokens (LLaVA-style).* A vision encoder (usually frozen and pretrained, often CLIP's image tower) turns the image into patch embeddings. A projector (a linear layer in the first LLaVA, an MLP in later versions) maps them to the language model's embedding size, and they are placed in the input sequence before the text. The language model's ordinary self-attention does the fusion. LLaVA trains in two stages: first only the projector on image-caption pairs, then the projector and the language model on visual instruction data. Cost: every image patch is a token, so the context grows by the number of patches.
- *Gated cross-attention (Flamingo-style).* New layers are inserted into a frozen language model; text hidden states are queries and image tokens are keys and values. Each layer's output is multiplied by tanh(g) with a learned gate g initialized to 0, so the model starts exactly as the text-only language model and image influence grows during training. Flamingo also puts a **Perceiver Resampler** in front, which compresses a variable number of image features into a fixed small number of tokens.
- *Query transformer (BLIP-2).* A small transformer with K learned query vectors (32 in the paper) attends to frozen image features and outputs K vectors, which are fed to a frozen language model as a prefix. It is a trainable bottleneck between two frozen models.

All three are the same idea: make image information available in the language model's own representation space, and train a small adapter instead of the whole system.

**More members of the family.** The three recipes above are the ones used by today's systems. Five earlier or neighbouring designs show the same pieces in other combinations.

- *Captioning with visual attention (Show, Attend and Tell).* A CNN turns the image into a grid of L feature vectors a_1..a_L (one per location). An LSTM writes the caption word by word; at each step its hidden state h_{t−1} scores every location, e_{t,l} = f(a_l, h_{t−1}), the scores are softmaxed into weights α_{t,l}, and the *context vector* ẑ_t = Σ_l α_{t,l} a_l is fed to the LSTM with the previous word. It is Bahdanau attention ([9.4](../../09-architectures/04-attention/README.md)) with image locations in place of source words, and the weights α show where the model "looked" when it wrote each word.
- *VideoBERT.* Frame features from a video network are clustered with k-means into a vocabulary of K "visual words", so a video becomes a sequence of discrete tokens like text. A BERT-style encoder ([12.3](../../12-llms/03-encoder-models-bert/README.md)) then reads one sequence of text tokens and video tokens, with a separator between them, and is trained with masked-token prediction plus a linking task (do this text and this clip belong together?).
- *ViLBERT.* Two streams, one Transformer for image-region features and one for text, with **co-attentional layers** in between: in the image stream the queries come from the image and the keys and values from the text, and the other way round in the text stream. Each modality keeps its own depth and width, and fusion happens only at the exchange layers. The pretraining tasks are masked region/word prediction and image-text alignment.
- *DALL·E.* A discrete VAE (the idea of [9.7](../../09-architectures/07-autoencoders-and-vaes/README.md)'s VQ-VAE and Gumbel-softmax) turns a 256×256 image into a 32×32 grid of tokens from a codebook of 8,192 entries; an autoregressive Transformer is trained on the sequence [text tokens, image tokens] and, given text, samples the image tokens one at a time, which the dVAE decoder turns back into pixels. DALL·E 2 changes the recipe: a *prior* maps the CLIP text embedding to a CLIP image embedding, and a diffusion decoder ([9.10](../../09-architectures/10-diffusion-models/README.md), with classifier-free guidance) generates the image from that embedding.
- *BLIP.* One model with three objectives on image-text pairs: an image-text contrastive loss (ITC, as CLIP), an image-text matching loss (ITM: a binary classifier on a fused encoder, trained with hard negatives chosen by ITC similarity) and a language-modelling loss (LM) for captioning. It also bootstraps its data: a captioner writes synthetic captions for web images, a filter built with ITM removes noisy pairs, and the cleaned set trains the next model.

**Perceiver.** Self-attention costs O(N²) in the number of inputs, which rules out pixels or audio samples as direct tokens. The Perceiver keeps a small, fixed array of M learned latent vectors and builds the model around them. One *cross-attention* layer has the latents as queries and the N inputs as keys and values, costing O(N·M); then ordinary self-attention is applied to the latents only, costing O(M²) per layer and independent of N. The output is always M vectors, however large N is. Inputs carry no order of their own, so position features (e.g. Fourier features of the pixel coordinates) are added to them. **Perceiver IO** adds a decoder with the same trick in reverse: a set of *output queries*, one per desired output (a class, a pixel, a word), cross-attends to the latents, so the model can emit any number of outputs, of any shape, from the same latent array.

## Build it

The code is in [`src/multimodal_fusion.py`](src/multimodal_fusion.py) and, for Step 9, [`src/perceiver.py`](src/perceiver.py). Everything is synthetic and tiny.

### Step 1: why concatenation fails

Image features are s₁·u + noise and text features are s₂·v + noise, with random signs s₁, s₂ and fixed directions u, v. The label is 1 when s₁ = s₂ (the modalities "agree"). Each modality alone carries no information about the label.

```python
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

torch.set_num_threads(1)   # same thread count everywhere, so the printed numbers reproduce

import multimodal_fusion as mm

img_tr, txt_tr, y_tr = mm.make_xor_modalities(2000, seed=0)
img_te, txt_te, y_te = mm.make_xor_modalities(1000, seed=1)
outer = lambda a, b: np.einsum("ni,nj->nij", a, b).reshape(len(a), -1)

def accuracy(features_tr, features_te, model):
    return model.fit(features_tr, y_tr).score(features_te, y_te)

lr = lambda: LogisticRegression(max_iter=2000)
print(f"image only, logistic regression:         {accuracy(img_tr, img_te, lr()):.3f}")
print(f"text only, logistic regression:          {accuracy(txt_tr, txt_te, lr()):.3f}")
print(f"concatenation, logistic regression:      {accuracy(np.hstack([img_tr, txt_tr]), np.hstack([img_te, txt_te]), lr()):.3f}")
p_img = lr().fit(img_tr, y_tr).predict_proba(img_te)[:, 1]
p_txt = lr().fit(txt_tr, y_tr).predict_proba(txt_te)[:, 1]
print(f"late fusion (average of unimodal probs): {(((p_img + p_txt) / 2 > 0.5) == y_te).mean():.3f}")
print(f"outer-product features, logistic reg.:   {accuracy(outer(img_tr, txt_tr), outer(img_te, txt_te), lr()):.3f}")
mlp = MLPClassifier((32,), max_iter=1000, random_state=0)
print(f"concatenation, small MLP:                {accuracy(np.hstack([img_tr, txt_tr]), np.hstack([img_te, txt_te]), mlp):.3f}")
```

Expected output:

```text
image only, logistic regression:         0.500
text only, logistic regression:          0.484
concatenation, logistic regression:      0.498
late fusion (average of unimodal probs): 0.506
outer-product features, logistic reg.:   1.000
concatenation, small MLP:                1.000
```

Everything additive sits at chance (the label is balanced, so 0.5 is chance); anything with an interaction is near perfect. Real multimodal tasks sit between these extremes, but the lesson holds: fusion needs a path for the modalities to interact.

### Step 2: InfoNCE, checked three ways

`info_nce` uses `logsumexp`. The reference works in float64 NumPy through explicit softmax probabilities, and PyTorch's `cross_entropy` is the third check.

```python
g = torch.Generator().manual_seed(0)
img_emb, txt_emb = torch.randn(8, 16, generator=g), torch.randn(8, 16, generator=g)
scale = 10.0

mine = mm.info_nce(img_emb, txt_emb, scale).item()
ref = mm.info_nce_reference(img_emb.numpy(), txt_emb.numpy(), scale)
logits = scale * F.normalize(img_emb, dim=-1) @ F.normalize(txt_emb, dim=-1).T
target = torch.arange(8)
torch_ce = ((F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2).item()
print(f"from scratch {mine:.6f} | float64 reference {ref:.6f} | F.cross_entropy {torch_ce:.6f}")

print(f"scale 0 gives exactly log N: {mm.info_nce(img_emb, txt_emb, 0.0).item():.5f} = log 8 = {np.log(8):.5f}")
print("random embeddings, scale 10:", round(mine, 3), "(above log N: in 16 dimensions the softmax is confidently wrong)")
print("identical embeddings, scale 50: loss < 1e-6:", bool(mm.info_nce(img_emb, img_emb, 50.0).item() < 1e-6))
print("huge scale stays finite:", bool(torch.isfinite(mm.info_nce(img_emb, txt_emb, 1e4))))
```

Expected output:

```text
from scratch 3.202767 | float64 reference 3.202767 | F.cross_entropy 3.202767
scale 0 gives exactly log N: 2.07944 = log 8 = 2.07944
random embeddings, scale 10: 3.203 (above log N: in 16 dimensions the softmax is confidently wrong)
identical embeddings, scale 50: loss < 1e-6: True
huge scale stays finite: True
```

### Step 3: the gradient

For the row loss, ∂L/∂s_ij = (softmax(s_i)_j − [i = j]) / N. We confirm with autograd.

```python
s = torch.randn(5, 5, generator=g).requires_grad_(True)
row_loss = (torch.logsumexp(s, dim=1) - s.diagonal()).mean()
row_loss.backward()
formula = (torch.softmax(s.detach(), dim=1) - torch.eye(5)) / 5
print("autograd equals (softmax - identity) / N:", torch.allclose(s.grad, formula, atol=1e-6))
print("each row of the gradient sums to 0:", bool(torch.allclose(formula.sum(1), torch.zeros(5), atol=1e-6)))
print("diagonal (pull together) is negative, off-diagonal (push apart) is positive:",
      bool((formula.diagonal() < 0).all()), bool((formula[~torch.eye(5, dtype=bool)] > 0).all()))
```

Expected output:

```text
autograd equals (softmax - identity) / N: True
each row of the gradient sums to 0: True
diagonal (pull together) is negative, off-diagonal (push apart) is positive: True True
```

### Step 4: train a two-tower model on paired features

The data come from a shared latent z in R⁸: the "image" is a linear map of z plus noise (32 numbers), the "text" is tanh of another linear map plus noise (24 numbers). Neither encoder sees z, and there are no labels. The only signal is which image goes with which text. Two small MLPs map both to 16 dimensions.

```python
torch.manual_seed(0)
img_tr, txt_tr, _ = mm.make_paired(2000, seed=0)
img_te, txt_te, _ = mm.make_paired(500, seed=1)

model = mm.TwoTower()
losses = mm.train_two_tower(model, img_tr, txt_tr, steps=300, batch=64)
print(f"loss: {losses[0]:.3f} -> {losses[-1]:.3f}   (log 64 = {np.log(64):.3f}; learned scale {model.scale().item():.1f})")

with torch.no_grad():
    for n in (100, 500):
        i2t, t2i = mm.recall_at_1(model.image(img_te[:n]), model.text(txt_te[:n]))
        print(f"retrieval among {n:>3} held-out pairs: image->text {i2t:.2f}, text->image {t2i:.2f}   (chance {1 / n:.3f})")
```

Expected output:

```text
loss: 6.276 -> 0.070   (log 64 = 4.159; learned scale 30.8)
retrieval among 100 held-out pairs: image->text 0.97, text->image 0.93   (chance 0.010)
retrieval among 500 held-out pairs: image->text 0.82, text->image 0.80   (chance 0.002)
```

Retrieval gets harder as the gallery grows, because there are more distractors. Chance is 1/n.

Now the effect of the number of negatives. We train the same model with batches of 4, 16, 64 and 256 pairs (the number of pairs in the batch is N).

```python
print(f"{'batch N':>8} {'retrieval among 100':>20}")
for n in (4, 16, 64, 256):
    torch.manual_seed(0)
    m = mm.TwoTower()
    mm.train_two_tower(m, img_tr, txt_tr, steps=300, batch=n)
    with torch.no_grad():
        print(f"{n:>8} {mm.recall_at_1(m.image(img_te[:100]), m.text(txt_te[:100]))[0]:>20.2f}")
```

Expected output:

```text
 batch N  retrieval among 100
       4                 0.50
      16                 0.85
      64                 0.97
     256                 0.97
```

With only 3 negatives per image, picking the right one is easy even for poor embeddings, so the loss gives little pressure to separate similar items; more negatives force finer distinctions. (This is at fixed steps, so larger batches also see more data.)

### Step 5: zero-shot classification

Make 10 "classes" that the model never saw as labelled classes: centres c_k in latent space. Images of class k are generated from c_k plus latent noise. The "prompt" of class k is the text feature generated from c_k alone (the analogue of the caption "a photo of a {class}"). Classify each image by the most similar prompt embedding.

```python
rng = np.random.default_rng(5)
centres = 1.5 * rng.standard_normal((10, 8))
labels = np.repeat(np.arange(10), 50)
z_test = np.repeat(centres, 50, axis=0) + 0.3 * rng.standard_normal((500, 8))
class_images, _, _ = mm.make_paired(500, seed=2, z=z_test)
_, class_prompts, _ = mm.make_paired(10, seed=3, z=centres, noise=0.0)

with torch.no_grad():
    sim = F.normalize(model.image(class_images), dim=-1) @ F.normalize(model.text(class_prompts), dim=-1).T
pred = sim.argmax(1).numpy()
print(f"zero-shot accuracy over 10 classes: {(pred == labels).mean():.3f}   (chance 0.100)")
```

Expected output:

```text
zero-shot accuracy over 10 classes: 0.996   (chance 0.100)
```

No classifier was trained. The model learned a shared space from pairs, and new classes are just new text.

### Step 6: the sigmoid loss

```python
g = torch.Generator().manual_seed(1)
a, b = torch.randn(7, 5, generator=g), torch.randn(7, 5, generator=g)
t, bias = 10.0, -5.0
mine = mm.sigmoid_loss(a, b, t, bias).item()
logits = t * F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T + bias
bce = F.binary_cross_entropy_with_logits(logits, torch.eye(7), reduction="sum").item() / 7
print(f"sigmoid loss {mine:.6f} | binary cross-entropy over all pairs {bce:.6f}")
```

Expected output:

```text
sigmoid loss 5.398875 | binary cross-entropy over all pairs 5.398875
```

It is exactly a binary cross-entropy over the N² similarity matrix, with the identity as the label matrix.

### Step 7: building blocks of a vision-language model

First the **gated cross-attention** layer: at initialization the gate is 0, so the output equals the input. Then the **query resampler**: any number of image tokens in, a fixed number out.

```python
torch.manual_seed(0)
layer = mm.GatedCrossAttention(d_model=16, n_heads=4)
x, image_tokens = torch.randn(3, 5, 16), torch.randn(3, 7, 16)
out = layer(x, image_tokens)
print("output equals input at initialization:", torch.equal(out, x))
(out ** 2).sum().backward()
print("gate gradient is nonzero:", layer.gate.grad.abs().item() > 0,
      "| attention weights get zero gradient for now:", layer.attn.in_proj_weight.grad.abs().max().item() == 0.0)

resampler = mm.QueryResampler(d_model=16, n_queries=4)
for n_tokens in (9, 100):
    print(f"{n_tokens:>3} image tokens ->", tuple(resampler(torch.randn(2, n_tokens, 16)).shape), "(batch, queries, dim)")
```

Expected output:

```text
output equals input at initialization: True
gate gradient is nonzero: True | attention weights get zero gradient for now: True
  9 image tokens -> (2, 4, 16) (batch, queries, dim)
100 image tokens -> (2, 4, 16) (batch, queries, dim)
```

The tanh gate is the design trick: a frozen pretrained language model is not disturbed at the first step, and the first gradient only moves the gate.

### Step 8: images as tokens, and why layout matters

A toy visual question: a 2×2 image of four patches, each patch one of 6 colours (a fixed random direction plus noise). The question names a patch (0 to 3) and the answer is its colour. We train four models on fresh random batches: the prefix recipe (patches projected and placed in front of the question token in a small Transformer), the cross-attention recipe, a prefix model without position embeddings, and a late-fusion baseline that averages the patch features.

```python
rows = []
for name, make in (("prefix tokens (LLaVA-style)", lambda: mm.PrefixVLM()),
                   ("gated cross-attention (Flamingo-style)", lambda: mm.CrossAttentionVLM()),
                   ("prefix tokens, no position info", lambda: mm.PrefixVLM(use_position=False)),
                   ("average patches + question (late fusion)", lambda: mm.PooledBaseline())):
    torch.manual_seed(0)
    m = make()
    mm.train_patch_model(m, steps=500)
    rows.append((name, sum(p.numel() for p in m.parameters()), mm.patch_accuracy(m)))
print(f"{'model':<44} {'params':>7} {'accuracy':>9}")
for name, n_params, acc in rows:
    print(f"{name:<44} {n_params:>7} {acc:>9.3f}")
```

Expected output:

```text
model                                         params  accuracy
prefix tokens (LLaVA-style)                    27238     1.000
gated cross-attention (Flamingo-style)          8455     1.000
prefix tokens, no position info                27078     0.433
average patches + question (late fusion)        3142     0.454
```

The two models that keep patches as separate, position-aware tokens solve the task exactly. The other two see which colours are present but not where, so they can only guess among the colours present in the image, which is right less than half the time here (about 45%). Note also what the cross-attention variant shows: the question token alone is a query that finds the right patch, with about a third of the parameters of the prefix model here.

### Step 9: a Perceiver reads 4,096 inputs with 32 latents

`Perceiver(d_input, n_latents=32, dim=64, n_self=2)` reads inputs of any length. We feed a 64×64 "image" (N = 4,096 pixels, each with a grey value and Fourier position features) and check three things: the output shape does not depend on N, the multiplication count grows linearly with N (counted with PyTorch's FLOP counter, halved to count multiply-adds, and compared with the formula `perceiver_macs`), and Perceiver IO returns exactly as many outputs as there are queries.

```python
from torch.utils.flop_counter import FlopCounterMode
from perceiver import Perceiver, PerceiverIO, fourier_positions, perceiver_macs, full_attention_macs

torch.manual_seed(0)
d_in = 1 + fourier_positions(2).shape[1]                  # grey value + position features
net = Perceiver(d_input=d_in, n_latents=32, dim=64, n_self=2).eval()
mlp = 3 * 32 * (64 * 128 + 128 * 64)                       # the three MLPs, not in the attention formula
print(f"{'inputs N':>9} {'output shape':>14} {'counted multiplies':>19} {'formula + MLPs':>15} {'full self-attention':>20}")
for side in (16, 32, 64):
    n = side * side
    x = torch.cat([torch.randn(1, n, 1), fourier_positions(side)[None]], -1)
    with FlopCounterMode(display=False) as fc:
        out = net(x)
    counted = fc.get_total_flops() // 2
    print(f"{n:>9} {str(tuple(out.shape)):>14} {counted:>19,} {perceiver_macs(n, d_in, 32, 64, 2) + mlp:>15,} {full_attention_macs(n, 64):>20,}")

io = PerceiverIO(d_input=d_in, d_query=8, d_out=3, n_latents=32, dim=64).eval()
x = torch.cat([torch.randn(1, 4096, 1), fourier_positions(64)[None]], -1)
for q in (1, 10, 4096):
    print(f"Perceiver IO with {q:>4} output queries -> output shape {tuple(io(x, torch.randn(1, q, 8)).shape)}")
```

Expected output:

```text
 inputs N   output shape  counted multiplies  formula + MLPs  full self-attention
      256    (1, 32, 64)           4,816,896       4,816,896           12,582,912
     1024    (1, 32, 64)           9,830,400       9,830,400          150,994,944
     4096    (1, 32, 64)          29,884,416      29,884,416        2,214,592,512
Perceiver IO with    1 output queries -> output shape (1, 1, 3)
Perceiver IO with   10 output queries -> output shape (1, 10, 3)
Perceiver IO with 4096 output queries -> output shape (1, 4096, 3)
```

The output is 32 × 64 for every N, and the counted multiplications equal the formula to the digit. Going from 1,024 to 4,096 inputs (4×) adds 20.1 M multiplications after 5.0 M for 256 to 1,024: linear in N, as O(N·M) says (the cross-attention products are 2·M·N·D = 16.8 M of the 29.9 M at N = 4,096, the rest being the key and value projections of the inputs, which are also linear in N). Self-attention applied directly to the 4,096 pixels would need 2.2 billion, 74 times more, and its cost would grow fourfold for every doubling of the image side. The latent self-attention blocks cost the same at every N because they never see the inputs. Perceiver IO returns exactly as many outputs as queries (1, 10 or 4,096) from the same 32 latents, so a class label, a few tokens and a full-resolution pixel map are all just different query sets.

### Step 10: retrieval over pictures

Retrieval-augmented generation ([13.4](../../13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)) is not limited to text. A gallery of pictures can be searched by a text query if the query and the pictures share an embedding space, which is what the two-tower model of Step 4 learns. [`src/multimodal_rag.py`](src/multimodal_rag.py) builds a gallery of 400 "pictures" (feature vectors made from an object and a colour plus noise) with imperfect captions: about half of them name the colour, about 15 percent say nothing useful ("a photo from the trip"). A query asks for an object and a colour, such as "red boat". We retrieve in three ways: BM25 over the captions, the two-tower model (trained on 2,000 other pictures, with the query as a multi-hot over the 13 words), and the two fused with reciprocal rank fusion. A picture counts as a match only if object and colour both match.

```python
import multimodal_rag as mr

torch.set_num_threads(1)
retriever = mr.train_retriever()
gallery, captions, obj, col = mr.make_gallery(400, seed=5)
bm = mr.CaptionBM25(captions)
with torch.no_grad():
    gallery_emb = retriever.image(gallery)
print("captions that name the colour:", f"{np.mean([any(c in cap for c in mr.COLOURS) for cap in captions]):.0%}",
      "| captions that say nothing useful:", f"{np.mean([cap.startswith('a photo') for cap in captions]):.0%}")

rows = {"captions (BM25)": [], "two-tower": [], "both (RRF)": []}
grounded = {k: [] for k in rows}
for o in range(len(mr.OBJECTS)):
    for c in range(len(mr.COLOURS)):
        ranks = {"captions (BM25)": mr.rank_by_captions(bm, o, c), "two-tower": mr.rank_by_two_tower(retriever, gallery_emb, o, c)}
        ranks["both (RRF)"] = mr.rrf([ranks["captions (BM25)"], ranks["two-tower"]])
        for name, r in ranks.items():
            rows[name].append(mr.precision_and_recall(r, obj, col, o, c))
            grounded[name].append(mr.grounded_answer(r, captions, obj, col, o, c)[1])
print(f"{'retriever':18s} {'precision@10':>13s} {'recall@30':>10s} {'grounded answers':>17s}")
for name in rows:
    p, r = np.mean(rows[name], axis=0)
    print(f"{name:18s} {p:>13.3f} {r:>10.3f} {np.mean(grounded[name]):>17.2f}")
print(mr.grounded_answer(mr.rank_by_two_tower(retriever, gallery_emb, 0, 0), captions, obj, col, 0, 0))
```

Expected output:

```text
captions that name the colour: 44% | captions that say nothing useful: 13%
retriever           precision@10  recall@30  grounded answers
captions (BM25)            0.488      0.646              0.82
two-tower                  0.890      1.000              1.00
both (RRF)                 0.710      0.908              0.93
('a boat by the water; a red boat by the water; a boat by the water', True)
```

Searching the captions finds only what the captions say: it ranks the pictures captioned "a red boat" first, and the red boats whose caption omits the colour or says nothing sit far down the list, so less than two thirds of the matching pictures appear in the top 30. The two-tower model searches the pictures themselves and finds all of them. The last line is the toy generator: it answers by quoting the captions of the top three pictures, and the answer is grounded when all three really are red boats. With caption retrieval nearly one answer in five is not (0.82 grounded); and note that a caption-quoting generator is limited by its captions even when retrieval is perfect (the quoted text above may say only "a boat by the water"). A real multimodal generator would be given the retrieved pictures themselves, or captions written for the question at hand.

Fusing the two rankings did not help here: the caption ranking is much worse than the picture ranking, and rank fusion gives it an equal vote. Fusion helps when the retrievers are comparably good and fail on different queries ([13.5](../../13-llm-and-agent-engineering/05-advanced-rag/README.md)); otherwise measure it, as there. Two caveats on the setup: the training pairs contain many repeats of the same object-colour pair (40 combinations in a batch of 64), the duplicate-negative problem from the common mistakes below, which holds the loss above its floor but did not stop retrieval from working; and a real system would use a trained image-text model with a text encoder that reads sentences, not a multi-hot over a 13-word vocabulary.

### Step 11: one model, several representations of the same row

A real row is rarely one kind of thing. A forum question has *text*, a few *numbers about the text*, a *count of tags* and a number about the *asker*. This step builds one small model that reads the same row through several representations at once, measures what each representation is worth by switching it off, shows what a bag of words cannot see (word order), and then shows how to catch a view that is worth too much. The code is in [`src/multimodal_repr.py`](src/multimodal_repr.py).

The task is "will this question get an answer?". The data are synthetic. Twenty informative words (ten lean toward answered questions, ten toward unanswered ones) are hidden among 98 noise words; a question mark ends 70% of answered questions and 40% of unanswered ones; answered questions have more tags; the asker's reputation helps most in the middle of its range. One extra token, id 119, is an **annotation** that was added by a reviewer: it appears in 90% of answered and 10% of unanswered questions in the training and validation data (a leak), but in half of everything in the test data.

| View | How it is built | What it keeps |
| --- | --- | --- |
| bag of words | a 0/1 column per vocabulary token, a linear layer | which tokens occur, one weight per token |
| embedding bag | `nn.EmbeddingBag` averages a learned 8-number vector per token, then a linear layer | the same information in a small learned space ([9.6](../../09-architectures/06-embeddings-and-representation-learning/README.md)) |
| text-derived tabular features | length, distinct words, ends with "?", number of tags, each standardized | cheap summaries a person would think of |
| reputation as a number | log reputation, standardized, one weight | a monotone trend |
| reputation in buckets | 8 quantile buckets (edges from training rows), one learned weight per bucket | any shape, such as a peak in the middle |

```python
import torch
torch.set_num_threads(1)
from multimodal_repr import (SPURIOUS, VOCAB, accuracy, fit_review_model, make_reviews, token_importance)

train_r = make_reviews(3000, seed=0)
valid_r = make_reviews(1000, seed=1)
test_r = make_reviews(1000, seed=2, leak=0.5)          # the annotation token is now unrelated to the label

combos = [("bag of words only", ("bow",)),
          ("embedding bag only", ("bag",)),
          ("tabular text features only", ("stats",)),
          ("reputation as a number only", ("price_num",)),
          ("reputation in buckets only", ("price",)),
          ("words + tabular features", ("bow", "stats")),
          ("words + reputation number", ("bow", "price_num")),
          ("words + reputation buckets", ("bow", "price")),
          ("all: words + tabular + buckets", ("bow", "stats", "price")),
          ("all, with both text views", ("bow", "bag", "stats", "price"))]
print(f"{'views switched on':<32} {'validation':>10} {'clean test':>11}")
models = {}
for name, use in combos:
    net, enc = fit_review_model(train_r, use)
    models[name] = (net, enc)
    print(f"{name:<32} {accuracy(net, enc, valid_r):>10.3f} {accuracy(net, enc, test_r):>11.3f}")
```

Expected output:

```text
views switched on                validation  clean test
bag of words only                     0.901       0.673
embedding bag only                    0.904       0.679
tabular text features only            0.700       0.720
reputation as a number only           0.566       0.588
reputation in buckets only            0.707       0.708
words + tabular features              0.904       0.716
words + reputation number             0.899       0.679
words + reputation buckets            0.910       0.724
all: words + tabular + buckets        0.915       0.759
all, with both text views             0.913       0.761
```

Read the table in two columns. On validation, the words give 0.90 and the other views add little, so a lazy reading says "text is the whole story". The clean test column says otherwise: the word models lose more than 20 points, because most of the 0.90 came from the annotation token, which no longer means anything. What remains is the real signal, and there the representations matter. The tabular text features alone (0.72) now beat the words (0.67), because question mark and tag count are real signals while the words' score was mostly a leak. The reputation as a number is close to useless (0.59), since the effect peaks in the middle and no single slope fits a peak; 8 buckets reach 0.71. Combining views helps: words + buckets 0.72, and words + tabular features + buckets 0.76, better than the best single view (0.72). Adding the embedding bag to the bag of words changes nothing (0.761 against 0.759).

**When does a bag of words win, and when is something else needed?** With a vocabulary of 120 tokens and a strong single-word signal, a linear layer over a multi-hot bag and a mean-pooled embedding bag do the same job (0.90 against 0.90 on validation above), and the bag has no embedding size to choose and no extra parameters, so it is the first thing to try. Embeddings earn their keep when the vocabulary is too large for a column per token, or when they are pretrained on far more text than you have labels for. Neither of the two sees **word order**, which matters for negation. Below, each sentence has one sentiment word, and in 40% of sentences it follows the word "not"; the label flips with it.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from multimodal_repr import bigram_features, make_negation_task, unigram_features

neg_tr, neg_y = make_negation_task(3000, seed=0)
neg_te, neg_yte = make_negation_task(1000, seed=1)
for name, make in [("linear on a bag of words", lambda: LogisticRegression(max_iter=2000)),
                   ("MLP on a bag of words", lambda: MLPClassifier((16,), max_iter=800, random_state=0))]:
    print(f"{name:<34} test accuracy {make().fit(unigram_features(neg_tr), neg_y).score(unigram_features(neg_te), neg_yte):.3f}")
print(f"{'linear plus a not-good bigram':<34} test accuracy {LogisticRegression(max_iter=2000).fit(bigram_features(neg_tr), neg_y).score(bigram_features(neg_te), neg_yte):.3f}")
```

Expected output:

```text
linear on a bag of words           test accuracy 0.563
MLP on a bag of words              test accuracy 1.000
linear plus a not-good bigram      test accuracy 1.000
```

A linear model on the bag of words cannot represent negation: "good" and "not good" both contain "good", and the single weight on "good" cannot be positive in one and negative in the other (0.56, near chance). Two fixes work. Adding the bigram "not good" and "not bad" as columns makes the problem linear again (1.00). A small MLP on the same bag also reaches 1.00, but here for a reason that should not be over-read: each sentence has exactly one sentiment word, so the presence of "not" together with the sentiment word determines the label without any order. With several sentiment words in a sentence, only an order-aware representation (bigrams, a convolution, a sequence model) would work. The mean-pooled embedding bag of the table above is order-blind in the same way as the bag of words.

Now find the view that is too good. **Permutation importance** shuffles one input across the rows of a held-out set and measures the accuracy lost; an input the model leans on loses a lot. For a token, "shuffle" means shuffling which rows contain it, keeping how many do.

```python
net_all, enc_all = models["all, with both text views"]
imp = token_importance(net_all, enc_all, valid_r, range(VOCAB))
ranked = sorted(imp.items(), key=lambda kv: -kv[1])[:4]
print("token  accuracy lost when its presence is shuffled")
for tok, loss in ranked:
    print(f"{tok:>5}  {loss:.3f}" + ("   <- the planted annotation token" if tok == SPURIOUS else ""))

# remove the suspect token from every row and refit
strip = lambda data: ([[t for t in row if t != SPURIOUS] for row in data[0]], data[1], data[2], data[3])
net_s, enc_s = fit_review_model(strip(train_r), ("bow", "bag", "stats", "price"))
print(f"\nwithout the token: validation {accuracy(net_s, enc_s, strip(valid_r)):.3f}, clean test {accuracy(net_s, enc_s, strip(test_r)):.3f}")
```

Expected output:

```text
token  accuracy lost when its presence is shuffled
  119  0.160   <- the planted annotation token
   16  0.009
  118  0.008
   15  0.006

without the token: validation 0.840, clean test 0.845
```

The shuffle test points straight at token 119: shuffling it costs 0.16 accuracy, 18 times the next token. A single input that outweighs the rest should be explained before it is celebrated; here it is a leak. With the token removed and the model refitted, validation falls to 0.84 and the clean test agrees (0.845), so the number we report is now one we expect in production. The ablation table and the importance check answer different questions: ablation says what a *representation* is worth, importance says which *input value* the model depends on.

## Use it

For real image-text models the standard tool is the Hugging Face `transformers` library; it needs a download, so the snippet is optional, and model names and APIs change (as of 2026).

```python
# no-run
# Optional: pretrained CLIP for zero-shot classification (downloads weights).
# from PIL import Image
# from transformers import CLIPModel, CLIPProcessor
# model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
# processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
# inputs = processor(text=["a photo of a cat", "a photo of a dog"], images=Image.open("pet.jpg"),
#                    return_tensors="pt", padding=True)
# probs = model(**inputs).logits_per_image.softmax(dim=-1)     # shape (1, 2)
```

Under the hood `logits_per_image` is the matrix s of Step 2 with the learned scale already applied. In your own code, the comparison that matters is the one we ran: `info_nce` against `F.cross_entropy` on the logit matrix (Step 2) and `sigmoid_loss` against `F.binary_cross_entropy_with_logits` (Step 6). For a multimodal LLM, the practical choice among the three recipes is mostly about cost and data: prefix tokens are simplest and give the language model full access to the image, at a cost of extra context length; resamplers and cross-attention cap the number of image tokens.

## Common mistakes

- **Concatenating and hoping.** A linear head on concatenated features cannot model "x agrees with y". Add an interaction (MLP, bilinear, attention) and test with Step 1's recipe.
- **Forgetting to normalize.** CLIP's loss uses cosine similarity. Without L2 normalization the loss can be reduced by growing norms rather than aligning directions.
- **Temperature too small or too large.** The scale s = 1/τ multiplies cosines in [−1, 1]; with s near 1 the softmax cannot become peaked, and a huge s makes gradients vanish for all but the hardest negatives. CLIP learns it (as log s, clamped).
- **Duplicate items in a batch.** Two captions of the same concept make the "negative" a true match, which puts a floor under the loss. Deduplicate or use a loss that allows several positives.
- **Reading zero-shot accuracy as general ability.** It depends on the prompts and on whether the class names appeared in the training captions. Evaluate with several prompt templates.
- **Losing the layout.** Pooling image tokens before fusion discards where things are (Step 8). If the task needs localization or counting, keep tokens separate and position-aware.
- **Unfreezing everything at once.** In recipes that attach adapters to frozen models, training all weights at the start can destroy the pretrained behaviour; the gate initialized at 0 and the two-stage LLaVA schedule exist to avoid that.

## Summary

- Fusion needs an interaction path: additive models (late fusion with sums, linear heads on concatenation) cannot represent relations between modalities; outer products, MLPs and attention can.
- The CLIP loss is a symmetric N-way cross-entropy over the cosine-similarity matrix scaled by a learned temperature; it equals log N when all logits are equal, and its logit gradient is softmax − identity, so hard negatives matter most.
- InfoNCE with N − 1 negatives lower-bounds mutual information by log N − L, which is why bigger batches help.
- The sigmoid loss turns each pair into an independent binary decision, with the same trained encoders and no batch-wide normalization.
- Contrastive pretraining on pairs gives retrieval and zero-shot classification with no class labels: new classes are just new text.
- Vision-language models feed image information to a language model as prefix tokens, through gated cross-attention, or through a learned-query resampler; all start by training a small adapter between pretrained encoders (LLaVA then fine-tunes the language model as well), and keep image tokens separate and position-aware.

- A text query can retrieve pictures through the shared embedding space, which finds pictures whose captions omit what the query asks for; caption search finds only what the captions say. Measure each retriever, and each fusion of them, on its own.
- One model can read a row through several representations (bag of words, embedding bag, tabular text features, a number and its buckets); switch each off to measure what it is worth, and shuffle one input to find a leak that makes a validation score look better than the world will deliver.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

1. Baltrušaitis, T., Ahuja, C., Morency, L.-P. (2019). Multimodal machine learning: a survey and taxonomy. IEEE Transactions on Pattern Analysis and Machine Intelligence 41(2), 423-443.
2. Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021. arXiv:2103.00020.
3. Jia, C., et al. (2021). Scaling up visual and vision-language representation learning with noisy text supervision (ALIGN). ICML 2021. arXiv:2102.05918.
4. Zhai, X., Mustafa, B., Kolesnikov, A., Beyer, L. (2023). Sigmoid loss for language image pre-training (SigLIP). ICCV 2023. arXiv:2303.15343.
5. van den Oord, A., Li, Y., Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748.
6. Alayrac, J.-B., et al. (2022). Flamingo: a visual language model for few-shot learning. NeurIPS 2022. arXiv:2204.14198.
7. Li, J., Li, D., Savarese, S., Hoi, S. (2023). BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models. ICML 2023. arXiv:2301.12597.
8. Liu, H., Li, C., Wu, Q., Lee, Y. J. (2023). Visual instruction tuning (LLaVA). NeurIPS 2023. arXiv:2304.08485.
9. Xu, K., et al. (2015). Show, attend and tell: neural image caption generation with visual attention. ICML 2015. arXiv:1502.03044.
10. Sun, C., Myers, A., Vondrick, C., Murphy, K., Schmid, C. (2019). VideoBERT: a joint model for video and language representation learning. ICCV 2019. arXiv:1904.01766.
11. Lu, J., Batra, D., Parikh, D., Lee, S. (2019). ViLBERT: pretraining task-agnostic visiolinguistic representations for vision-and-language tasks. NeurIPS 2019. arXiv:1908.02265.
12. Ramesh, A., et al. (2021). Zero-shot text-to-image generation (DALL-E). ICML 2021. arXiv:2102.12092.
13. Ramesh, A., Dhariwal, P., Nichol, A., Chu, C., Chen, M. (2022). Hierarchical text-conditional image generation with CLIP latents (DALL-E 2). arXiv:2204.06125.
14. Li, J., Li, D., Xiong, C., Hoi, S. (2022). BLIP: bootstrapping language-image pre-training for unified vision-language understanding and generation. ICML 2022. arXiv:2201.12086.
15. Jaegle, A., et al. (2021). Perceiver: general perception with iterative attention. ICML 2021. arXiv:2103.03206.
16. Jaegle, A., et al. (2022). Perceiver IO: a general architecture for structured inputs and outputs. ICLR 2022. arXiv:2107.14795.
17. Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 16, "Vision and Multimodal Transformers".
18. Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 2, "Data Representation Design Patterns" (Multimodal Input).
