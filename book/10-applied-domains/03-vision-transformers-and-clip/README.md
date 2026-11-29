# 10.3 Vision Transformers and CLIP

> Track: **Core** · Time: ~75 min · Prerequisites: [9.5 The Transformer from scratch](../../09-architectures/05-transformer-from-scratch/README.md), [10.1 Image classification and transfer learning](../01-image-classification-and-transfer/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md)
>
> You will be able to: turn an image into a sequence of patch tokens, build and train a small Vision Transformer, implement CLIP's contrastive loss and verify it independently, and classify images "zero-shot" from text prompts.

**Origin.** The Vision Transformer (ViT) of [Dosovitskiy et al. (2021)](#references) showed that a standard Transformer encoder applied to a sequence of 16×16 image patches matches or beats strong CNNs, provided it is pretrained on enough data. In the same year CLIP ([Radford et al. 2021](#references)) trained an image encoder and a text encoder together on about 400 million image-caption pairs from the web, with a contrastive loss in the family introduced as InfoNCE by [van den Oord et al. (2018)](#references), and showed that the result can classify images into categories it was never explicitly trained on.

## Why this matters

Most current vision and multimodal systems are built from these two ideas. Image generators are conditioned on CLIP-like text embeddings; multimodal LLMs feed ViT patch tokens into a language model ([10.7](../07-multimodal-models/README.md)); image search engines rank photos by the cosine similarity between a CLIP image embedding and a query's text embedding. If you know how patches become tokens and how the contrastive loss pulls matching pairs together, you can read the architecture section of almost any recent vision paper.

## Intuition

**ViT: an image is a sentence of patches.** Cut a 224×224 image into a 14×14 grid of 16×16 patches. Flatten each patch (16·16·3 = 768 numbers) and map it with one shared linear layer to a vector: that vector is a "word". The 196 patch words, plus one extra learned token called [CLS] whose final state summarises the image, go through an ordinary Transformer encoder. Because attention ignores order, each token also gets a learned *position embedding* that says where its patch came from.

A CNN builds in two assumptions: nearby pixels matter most (locality) and the same pattern means the same thing anywhere (translation equivariance). ViT builds in almost none; every patch can attend to every other from layer one. That is why ViT needs more data: what a CNN gets for free, ViT must learn. Dosovitskiy et al. found ViT a few points behind comparable ResNets when trained only on ImageNet's 1.3 million images, about level after pretraining on ImageNet-21k (about 14 million images), and ahead after pretraining on JFT-300M (about 300 million).

**CLIP: learn from captions, not labels.** Take a batch of N images and their N captions. Encode all images and all captions into the same space, and compute the N×N table of similarities. The diagonal holds the true pairs. The loss asks every image to pick out its own caption among the N, and every caption to pick out its own image. Nobody had to define classes; the captions supply the supervision. After training, "classification" means writing one caption per class ("a photo of a dog", "a photo of a cat", ...) and picking the caption closest to the image. That is **zero-shot** classification.

```mermaid
flowchart LR
    I[N images] --> IE[image encoder ViT] --> IV[N unit vectors]
    T[N captions] --> TE[text encoder] --> TV[N unit vectors]
    IV --> S[N x N cosine similarities times scale]
    TV --> S
    S --> L[cross-entropy along rows and columns, targets on the diagonal]
```

## The idea, precisely

**Patch embedding.** An image x ∈ ℝ^(C×H×W) with patch size p gives P = (H/p)(W/p) patches x_1, ..., x_P ∈ ℝ^(C·p²). With E ∈ ℝ^(C·p² × D), a learned [CLS] vector x_cls ∈ ℝ^D and position embeddings E_pos ∈ ℝ^((P+1)×D), the input sequence is

```text
z_0 = [x_cls ; x_1 E ; x_2 E ; ... ; x_P E] + E_pos          shape (P + 1) x D
```

Multiplying each flattened patch by the same matrix E is exactly a convolution with kernel size p and stride p, which is how most code implements it. ViT then applies L pre-norm Transformer blocks (z ← z + MSA(LN(z)); z ← z + MLP(LN(z))) and classifies from LN applied to the final [CLS] state. ViT-B/16, the base model, has L = 12, D = 768, 12 heads, an MLP width of 3,072 and about 86 million parameters. For a 224×224 image, P = 196, so attention costs grow with 197² per layer; halving the patch size quadruples P.

**CLIP's loss.** Let u_i and v_i be the L2-normalised image and text embeddings of pair i in a batch of N, and τ a temperature (CLIP learns s = 1/τ, starting at τ = 0.07 and clipping s at 100). With logits ℓ_ij = s · u_iᵀ v_j,

```text
L_image→text = (1/N) Σ_i  −log( exp(ℓ_ii) / Σ_j exp(ℓ_ij) )      (softmax over row i)
L_text→image = (1/N) Σ_j  −log( exp(ℓ_jj) / Σ_i exp(ℓ_ij) )      (softmax over column j)
L = (L_image→text + L_text→image) / 2
```

Each term is the cross-entropy of an N-way classification whose correct answer is the matching pair, which is the InfoNCE form. Two facts follow directly. The loss is log N when all logits are equal (every option equally likely), so a bigger batch is a harder task with more negatives; CLIP used N = 32,768. And the temperature sets how peaked the softmax is: with unit vectors, cosine similarities lie in [−1, 1], so without a large s even a perfect alignment could not push the probabilities near 1.

**Worked example.** N = 2, s = 1. Images u_1 = (1, 0), u_2 = (0, 1); texts v_1 = (1, 0), v_2 = (0.6, 0.8). Logits [[1, 0.6], [0, 0.8]].

```text
row 1: log(e^1 + e^0.6) − 1     = 0.5130      column 1: log(e^1 + e^0) − 1       = 0.3133
row 2: log(e^0 + e^0.8) − 0.8   = 0.3711      column 2: log(e^0.6 + e^0.8) − 0.8 = 0.5981
L = ((0.5130 + 0.3711)/2 + (0.3133 + 0.5981)/2) / 2 = 0.4489
```

With s = 10 the same embeddings give L ≈ 0.036: the ranking is right, and the temperature decides how confident the softmax is about it.

**Zero-shot classification.** For classes c = 1..K write prompts t_c, embed them once as v_c, and predict argmax_c u(x)ᵀ v_c. CLIP's paper reports that its best model, ViT-L/14 at 336-pixel resolution, reaches 76.2% top-1 zero-shot on ImageNet, about the accuracy of a ResNet-50 trained on ImageNet's 1.28 million labelled images, without using any of them.

## Build it

The code lives in [`src/vit_clip.py`](src/vit_clip.py). We use scikit-learn's 8×8 digits as images.

### Step 1: patches

```python
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)   # same thread count everywhere, so the printed numbers reproduce

from vit_clip import (NUMBER_WORDS, TEST_TEMPLATE, TRAIN_TEMPLATES, PatchEmbedding, TinyCLIP,
                      TinyViT, build_vocab, caption, clip_loss, clip_loss_reference, encode_text,
                      patchify, train_classifier, train_clip, zero_shot_predict)

img = torch.arange(16.0).reshape(1, 1, 4, 4)
print(img[0, 0])
print(patchify(img, 2)[0])
```

Expected output:

```text
tensor([[ 0.,  1.,  2.,  3.],
        [ 4.,  5.,  6.,  7.],
        [ 8.,  9., 10., 11.],
        [12., 13., 14., 15.]])
tensor([[ 0.,  1.,  4.,  5.],
        [ 2.,  3.,  6.,  7.],
        [ 8.,  9., 12., 13.],
        [10., 11., 14., 15.]])
```

Four 2×2 patches in reading order, each flattened row by row. Getting this reshape wrong (for example `images.reshape(n, -1, p * p)`, which slices whole rows) produces "patches" that are strips, and the model still trains, just worse. Test it on a toy image like this one.

### Step 2: a patch embedding is a strided convolution

```python
torch.manual_seed(0)
pe = PatchEmbedding(in_channels=3, patch=4, dim=8)
conv = nn.Conv2d(3, 8, kernel_size=4, stride=4)
with torch.no_grad():
    conv.weight.copy_(pe.proj.weight.reshape(8, 3, 4, 4))
    conv.bias.copy_(pe.proj.bias)
x = torch.randn(2, 3, 16, 16)
via_conv = conv(x).flatten(2).transpose(1, 2)          # (N, D, 4, 4) -> (N, 16, D)
print(pe(x).shape, "max difference:", (pe(x) - via_conv).abs().max().item() < 1e-5)
print("tokens for a 224x224 image, patch 16:", (224 // 16) ** 2, "+ 1 [CLS]")
```

Expected output:

```text
torch.Size([2, 16, 8]) max difference: True
tokens for a 224x224 image, patch 16: 196 + 1 [CLS]
```

### Step 3: train a tiny ViT

Our ViT has 2×2 patches (16 tokens plus [CLS]), width 32, 2 layers and 4 heads.

```python
digits = load_digits()
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(digits.target)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

torch.manual_seed(0)
vit = TinyViT(image_size=8, patch=2, dim=32, depth=2, heads=4, n_classes=10)
print("parameters:", sum(p.numel() for p in vit.parameters()))
losses = train_classifier(vit, X_train, y_train, epochs=20)
with torch.no_grad():
    acc = (vit(X_test).argmax(1) == y_test).float().mean().item()
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}, test accuracy {acc:.3f}")
```

Expected output:

```text
parameters: 18218
loss 2.361 -> 0.063, test accuracy 0.944
```

A fair result for a model with no convolution at all, but plain logistic regression on the 64 raw pixels scores 0.969 on the same split (exercise 3). On small data, weak built-in assumptions are a handicap; ViT's advantage only appears with large pretraining data.

### Step 4: the CLIP loss, checked independently

Our `clip_loss` uses PyTorch's `F.cross_entropy` on the similarity matrix and its transpose. `clip_loss_reference` recomputes it with plain Python loops and a hand-written log-sum-exp. First the worked example, then random embeddings.

```python
u = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
v = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
print(f"worked example, s=1: {clip_loss(u, v, 1.0).item():.4f}, s=10: {clip_loss(u, v, 10.0).item():.4f}")

g = torch.Generator().manual_seed(0)
a, b = torch.randn(8, 5, generator=g), torch.randn(8, 5, generator=g)
ours = clip_loss(a, b, 14.3).item()
ref = clip_loss_reference(a.numpy(), b.numpy(), 14.3)
print(f"random batch: torch {ours:.6f}, loops {ref:.6f}")
print(f"log N = log 8 = {np.log(8):.3f}; the loss at s = 1e-6 is {clip_loss(a, b, 1e-6).item():.3f}")
a512, b512 = torch.randn(8, 512, generator=g), torch.randn(8, 512, generator=g)
print(f"same scale 14.3, random 512-dimensional embeddings: {clip_loss(a512, b512, 14.3).item():.3f}")
```

Expected output:

```text
worked example, s=1: 0.4489, s=10: 0.0364
random batch: torch 9.757744, loops 9.757744
log N = log 8 = 2.079; the loss at s = 1e-6 is 2.079
same scale 14.3, random 512-dimensional embeddings: 2.270
```

As s → 0 all logits become equal and the loss is exactly log N, the "no information" value. In 5 dimensions random unit vectors have large cosines, so at scale 14.3 the softmax is confidently wrong and the loss is far above log N. In CLIP's 512 dimensions random cosines are about ±1/√512 ≈ 0.04, the logits are typically around ±0.6, and the initial loss is close to log N (2.270 against 2.079 in the last line above); that is why starting at s = 14.3 is safe. A large scale only pays off once the embeddings are aligned.

### Step 5: a tiny CLIP and zero-shot classification

The second "modality" is short captions built from templates such as "a handwritten seven" or "digit 7". The text encoder averages word embeddings and applies an MLP; the image encoder is a TinyViT. During training each image is paired with a caption from one of six random templates. At test time we use a template the model has never seen, "a picture of a {word}", and classify every test image by its nearest prompt. No classifier is trained.

```python
vocab = build_vocab()
print("training captions for a 7:", [caption(7, t) for t in TRAIN_TEMPLATES[:3]])
print("zero-shot prompt:", caption(7, TEST_TEMPLATE))
torch.manual_seed(0)
clip = TinyCLIP(len(vocab), out_dim=16)
losses = train_clip(clip, X_train, y_train, vocab, epochs=20)
pred = zero_shot_predict(clip, X_test, vocab)
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}, learned scale {clip.scale().item():.1f}")
print(f"zero-shot accuracy with an unseen template: {(pred == y_test).float().mean().item():.3f}")
```

Expected output:

```text
training captions for a 7: ['a photo of the digit seven', 'a handwritten seven', 'the number seven']
zero-shot prompt: a picture of a seven
loss 4.374 -> 2.022, learned scale 12.8
zero-shot accuracy with an unseen template: 0.907
```

Why did the loss stop near 2 instead of 0? With 10 classes and a batch of 64, each image shares its class with about 6 captions in the batch. An image cannot tell which of those same-class captions is "its own", so even a perfect model spreads its probability over them, and the loss cannot go much below the average of log(number of same-class captions in the batch). We can compute that floor directly:

```python
rng = np.random.default_rng(0)
floors = []
for _ in range(200):
    batch = rng.choice(y_train.numpy(), size=64, replace=False)
    counts = np.bincount(batch, minlength=10)
    floors.append(np.mean(np.log(counts[batch])))
print(f"loss floor from same-class captions: about {np.mean(floors):.2f}")
```

Expected output:

```text
loss floor from same-class captions: about 1.92
```

Our final loss (2.02) is close to this floor. Real captions are far more diverse, so such exact duplicates are rarer, but semantically similar captions in one batch are a real source of noise in CLIP training (they are "false negatives").

## Use it

PyTorch's `nn.TransformerEncoderLayer(norm_first=True)` is the pre-norm block that ViT uses, and our TinyViT is built from it. For real work you load pretrained weights. These blocks need the `transformers` or `timm` packages and a download, so they are optional and not run here:

```python
# no-run
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
labels = ["dog", "cat", "car"]
inputs = processor(text=[f"a photo of a {c}" for c in labels], images=Image.open("pet.jpg"),
                   return_tensors="pt", padding=True)
with torch.no_grad():
    out = model(**inputs)
probs = out.logits_per_image.softmax(dim=-1)      # logits_per_image = scale * cosine similarities
print(dict(zip(labels, probs[0].tolist())))

# A pretrained ViT classifier with timm:
import timm
vit = timm.create_model("vit_base_patch16_224", pretrained=True)   # ViT-B/16, about 86M parameters
```

Compare `logits_per_image` with our `clip_loss`: it is the same `scale * u @ v.T` matrix, and the training loss in the `transformers` implementation is the same symmetric cross-entropy.

## Common mistakes

- **Forgetting to normalise embeddings.** Without L2 normalisation the dot product rewards long vectors, and the model can lower the loss by inflating norms instead of aligning directions.
- **Forgetting the temperature, or fixing it badly.** With s = 1 cosine logits in [−1, 1] give soft, almost uniform probabilities and weak gradients. Learn it (in log space) and clip it, as CLIP does.
- **Wrong patch order.** A reshape that does not match the convolution's patch layout silently scrambles patches. Check on a toy image as in Step 1.
- **Training a ViT from scratch on a small dataset and concluding "ViTs don't work".** Without large-scale pretraining or strong augmentation, CNNs usually win on small data. Start from pretrained weights.
- **Treating zero-shot accuracy as prompt-independent.** Results change with the prompt wording; CLIP's authors averaged many prompt templates ("prompt ensembling") to gain accuracy. Report the prompts you used.

## Summary

- ViT turns an image into P = (H/p)(W/p) patch tokens with one shared linear map (a conv with kernel = stride = p), adds a [CLS] token and position embeddings, and runs a standard Transformer encoder.
- ViT has weaker built-in assumptions than a CNN, so it needs large pretraining data, and then it matches or beats CNNs.
- CLIP trains an image encoder and a text encoder so that matching pairs have high cosine similarity: symmetric cross-entropy over the N×N similarity matrix with a learned temperature.
- Zero-shot classification: embed one prompt per class and pick the most similar one.
- A random model's contrastive loss is about log N; duplicates of the same concept in a batch put a floor under the loss.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*. https://arxiv.org/abs/2010.11929
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *ICML 2021*, PMLR 139. https://arxiv.org/abs/2103.00020
- van den Oord, A., Li, Y., Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748. https://arxiv.org/abs/1807.03748
- Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1706.03762
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 16, "Vision and Multimodal Transformers".
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 9, "Multimodal Large Language Models".
