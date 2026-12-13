# 10.1 Image classification and transfer learning

> Track: **Core** · Time: ~75 min · Prerequisites: [9.1 Convolutional neural networks](../../09-architectures/01-convolutional-networks/README.md), [9.2 Modern CNNs and residual networks](../../09-architectures/02-modern-cnns-and-resnets/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: train an image classifier end to end, reuse a network trained on one task for another by linear probing or fine-tuning, and predict which of the two will win for a given amount of labelled data.

**Origin.** Reusing features learned on one task for another is much older than deep learning ([Pan and Yang 2010](#references) survey the field). For CNNs, [Donahue et al. (2014)](#references) and [Razavian et al. (2014)](#references) showed that the activations of a network trained on ImageNet were strong generic features for other vision tasks, and [Yosinski et al. (2014)](#references) measured how transferable each layer is: early layers learn general edge- and blob-like filters, later layers become specific to the original classes.

## Why this matters

You have 200 labelled photos of defective parts and a deadline. Training a CNN from random weights on 200 images gives a model that memorises the training set and fails on new photos. Starting from a network that already learned edges, textures and shapes from a million images, and teaching it only your 200, often gives a usable model in minutes. Most practical vision models start from pretrained weights, and the same recipe (pretrain on a lot of generic data, adapt on a little task data) is how language models are used too ([12.4](../../12-llms/04-fine-tuning-encoders/README.md), [12.13](../../12-llms/13-lora-and-peft/README.md)).

## Intuition

A CNN is two parts glued together:

- a **backbone** (the conv layers) that turns pixels into a feature vector: "there is a vertical stroke here, a closed loop there";
- a **head** (usually one linear layer) that turns the feature vector into class scores.

The backbone is the expensive part to learn and the part that transfers. Strokes and loops are useful for any digit, not only the ones the network was trained on. So for a new task you keep the backbone and replace the head. Then you choose how much of the backbone you let change:

| Strategy | What is trained | Needs | Risk |
| --- | --- | --- | --- |
| From scratch | everything, from random weights | lots of target data | overfits small data |
| Linear probe (feature extraction) | only the new head | very little data, cheap | features may not fit the new task |
| Fine-tuning | the new head and the backbone, backbone with a small learning rate | some data | can destroy good features if the learning rate is too high |

```mermaid
flowchart LR
    A[Pretrain on a big source task] --> B[Keep the backbone]
    B --> C[Replace the head]
    C --> D{How much target data?}
    D -- very little --> E[Freeze backbone, train head]
    D -- more --> F[Fine-tune all, small LR for backbone]
```

In this chapter we cannot download ImageNet weights (everything runs offline), so we build the whole story at small scale: pretrain a small CNN on digits 0 to 4, then transfer it to digits 5 to 9 with only five labelled images per class.

## The idea, precisely

**Image classification.** An input image is a tensor x of shape (C, H, W): C channels (1 for grey, 3 for RGB), height H, width W. A classifier f_θ maps x to a vector of K scores (logits) z = f_θ(x). The softmax p_k = exp(z_k) / Σ_j exp(z_j) turns them into class probabilities, and training minimises the average cross-entropy −log p_y over the training set, where y is the true class ([8.6](../../08-deep-learning-core/06-loss-functions/README.md)).

**Transfer learning.** Write the network as f_θ(x) = h_W(g_φ(x)): a backbone g with parameters φ and a head h with parameters W. Pretraining finds φ_src, W_src on a source task. For a target task with K' classes:

1. Replace the head with a new, randomly initialised h_W' that outputs K' scores.
2. **Linear probe:** keep φ = φ_src fixed and train only W'. This is exactly multinomial logistic regression on the fixed features g_φsrc(x), a convex problem.
3. **Fine-tuning:** start at φ = φ_src and train both φ and W'. Use a smaller learning rate for φ than for W' (called *discriminative* learning rates): the head starts random and must move far, the backbone starts good and should move little.

**Why it helps with little data.** With n target examples and P free parameters, a model can fit the n labels in many ways, most of which do not generalise. Pretraining does two things. Freezing removes free parameters (our probe trains 325 instead of 23,621). Fine-tuning starting from φ_src, with few steps and a small learning rate, keeps φ near a point that already encodes useful structure, which acts like a strong prior.

**When it fails.** Transfer helps when the source and target share low-level structure (natural photos to other natural photos). The further apart they are (photos to X-rays, photos to spectrograms), the more of the backbone has to change, and the closer fine-tuning comes to training from scratch.

**Why transfer is mostly an image and text practice.** Pretraining pays off when many tasks share the same kind of input with the same meaning: every photograph is a grid of pixels in which edges and textures mean the same thing, and every sentence is made of words with shared meanings. Tables are different. One table has columns for loan amounts, another for sensor readings, and a column's name, units and meaning change from dataset to dataset, so there is no common input to pretrain on and no shared "low-level structure" to reuse; each task also has its own target. That is why a table is usually modelled from scratch (see [6.12](../../06-classical-ml/12-gradient-boosting/README.md)). The exception is self-supervised pretraining on large collections of tables, which learns from the tables themselves without labels; it exists, but it is much less settled than image and text pretraining, and tuned tree ensembles remain a strong default.

## Build it

The functions live in [`src/transfer_cnn.py`](src/transfer_cnn.py).

### Step 1: two tasks from one dataset

scikit-learn's digits are 1,797 images of 8×8 pixels. Classifying them is too easy to show anything (a small CNN reaches about 0.89 test accuracy on the five-class task of Step 4 from 5 plain 8×8 images per class), so we make the problem harder in a realistic way: each digit is pasted at a random position on a 16×16 canvas with noise, like an object somewhere in a photo.

```python
import copy

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)   # same thread count everywhere, so the printed numbers reproduce

from transfer_cnn import (SmallCNN, accuracy, confusion_matrix_scratch, count_params,
                          extract_features, freeze, load_digit_tasks, make_cluttered,
                          predict, train)

d = load_digit_tasks(n_per_class=5, seed=0)
xs_train = make_cluttered(d["xs_train"], seed=1, copies=3)   # each source digit at 3 positions
ys_train = d["ys_train"].repeat(3)
xs_test = make_cluttered(d["xs_test"], seed=2)
xt_train = make_cluttered(d["xt_train"], seed=3)
xt_test = make_cluttered(d["xt_test"], seed=4)
yt_train, yt_test = d["yt_train"], d["yt_test"]
print("source train", tuple(xs_train.shape), "source test", tuple(xs_test.shape))
print("target train", tuple(xt_train.shape), "target test", tuple(xt_test.shape))
print("target train labels:", yt_train.tolist())
```

Expected output:

```text
source train (2154, 1, 16, 16) source test (183, 1, 16, 16)
target train (25, 1, 16, 16) target test (871, 1, 16, 16)
target train labels: [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4]
```

Target labels 0 to 4 stand for digits 5 to 9. We have 25 labelled target images in total.

### Step 2: the model and its parameter count

The backbone has three 3×3 conv layers with 16, 32 and 64 channels and ends in a *global max pool*: for each of the 64 channels it keeps the strongest response anywhere in the image, so the feature vector depends much less on where the digit is (not exactly zero: zero padding and pooling grids still make the border special). A conv layer with c_in input channels, c_out output channels and a k×k kernel has c_in·c_out·k² weights plus c_out biases.

```python
model = SmallCNN(n_classes=5)
by_hand = (1 * 16 * 9 + 16) + (16 * 32 * 9 + 32) + (32 * 64 * 9 + 64) + (64 * 5 + 5)
print("parameters:", count_params(model), "by hand:", by_hand)
print("head only:", count_params(model.head))
```

Expected output:

```text
parameters: 23621 by hand: 23621
head only: 325
```

### Step 3: pretrain on the source task

```python
torch.manual_seed(0)
pretrained = SmallCNN(n_classes=5)
losses = train(pretrained, xs_train, ys_train, epochs=15, lr=2e-3)
print(f"loss: first epoch {losses[0]:.3f}, last epoch {losses[-1]:.3f}")
print(f"source test accuracy: {accuracy(pretrained, xs_test, d['ys_test']):.3f}")
```

Expected output:

```text
loss: first epoch 1.543, last epoch 0.004
source test accuracy: 0.984
```

The backbone now detects the strokes of 0 to 4. It has never seen a 5, 6, 7, 8 or 9.

### Step 4: three ways to learn the target task from 25 images

All three get the same 25 images; the probe and the fine-tuned model also start from the same random head. A small helper keeps the comparison fair.

```python
def new_head(net, seed):
    """Copy a network and give it a fresh, seeded 5-class head."""
    net = copy.deepcopy(net)
    torch.manual_seed(seed)
    net.head = nn.Linear(64, 5)
    return net


# (a) from scratch: random backbone, everything trained
torch.manual_seed(1)
scratch = SmallCNN(n_classes=5)
train(scratch, xt_train, yt_train, epochs=100, lr=1e-3)

# (b) linear probe: frozen pretrained backbone, only the head trained
probe = new_head(pretrained, seed=1)
freeze(probe.features)
print("probe trains", count_params(probe, trainable_only=True), "parameters")
train(probe, xt_train, yt_train, epochs=100, lr=1e-2)

# (c) fine-tune: everything trained, backbone 30x slower than the head
finetuned = new_head(pretrained, seed=1)
groups = [{"params": finetuned.features.parameters(), "lr": 3e-4},
          {"params": finetuned.head.parameters(), "lr": 1e-2}]
train(finetuned, xt_train, yt_train, epochs=100, param_groups=groups)

for name, net in [("from scratch", scratch), ("linear probe", probe), ("fine-tune", finetuned)]:
    print(f"{name:>12}: target test accuracy {accuracy(net, xt_test, yt_test):.3f}")
```

Expected output:

```text
probe trains 325 parameters
from scratch: target test accuracy 0.315
linear probe: target test accuracy 0.635
   fine-tune: target test accuracy 0.668
```

Chance is 0.2. From scratch, 25 noisy images are not enough to learn stroke detectors that work at every position. Both transfer strategies roughly double the accuracy, using the same 25 images. The exact numbers can differ slightly with another PyTorch version or CPU; the ordering is stable across seeds (exercise 3 checks it).

### Step 5: more target data shrinks the advantage

Transfer is a substitute for data. Give every strategy 50 images per class (250 in total) instead of 5 and the picture changes.

```python
d50 = load_digit_tasks(n_per_class=50, seed=0)
xt50, yt50 = make_cluttered(d50["xt_train"], seed=3), d50["yt_train"]
xt50_test, yt50_test = make_cluttered(d50["xt_test"], seed=4), d50["yt_test"]

torch.manual_seed(1)
scratch50 = SmallCNN(n_classes=5)
train(scratch50, xt50, yt50, epochs=40, lr=1e-3)
probe50 = new_head(pretrained, seed=1)
freeze(probe50.features)
train(probe50, xt50, yt50, epochs=40, lr=1e-2)
ft50 = new_head(pretrained, seed=1)
train(ft50, xt50, yt50, epochs=40, param_groups=[
    {"params": ft50.features.parameters(), "lr": 3e-4},
    {"params": ft50.head.parameters(), "lr": 1e-2}])
for name, net in [("from scratch", scratch50), ("linear probe", probe50), ("fine-tune", ft50)]:
    print(f"{name:>12}: {accuracy(net, xt50_test, yt50_test):.3f}")
```

Expected output:

```text
from scratch: 0.828
linear probe: 0.760
   fine-tune: 0.848
```

With 250 images, training from scratch beats the frozen backbone: the features learned for 0 to 4 are good but not ideal for 5 to 9, and a probe cannot change them. Fine-tuning, which can adapt them, is still best. This is the usual pattern at full scale too: probes win with very little data or compute, fine-tuning wins once you have a few hundred examples per class, and with enough data from-scratch training catches up.

### Step 6: read the errors with a confusion matrix

Accuracy hides *which* classes are confused. The confusion matrix C has C[i, j] = number of test images of true class i predicted as class j.

```python
pred = predict(finetuned, xt_test)
cm = confusion_matrix_scratch(yt_test, pred, n_classes=5)
print("rows = true digit 5..9, columns = predicted digit 5..9")
print(cm)
per_class = cm.diagonal() / cm.sum(axis=1)
print("per-class recall:", np.round(per_class, 2))
```

Expected output:

```text
rows = true digit 5..9, columns = predicted digit 5..9
[[110   5   8  31  23]
 [  2 162   1  11   0]
 [  3   4 120  24  23]
 [ 21   5  20 101  22]
 [ 45   4   8  29  89]]
per-class recall: [0.62 0.92 0.69 0.6  0.51]
```

The 6s are easy (recall 0.92). The 9s are the hardest: 45 of them are called 5, which share the lower curve and, at 8×8 resolution, a similar closed upper part. Errors like these tell you what extra data to collect; a single accuracy number does not.

## Use it

**A linear probe is logistic regression.** Since the backbone is frozen, we can extract the 64-dimensional features once and hand them to scikit-learn. This is how probes are run at scale: features are computed once and cached, and any classifier can be trained on top in seconds.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

f_train = extract_features(pretrained, xt_train)
f_test = extract_features(pretrained, xt_test)
clf = LogisticRegression(max_iter=5000, C=1.0).fit(f_train, yt_train.numpy())
print("feature shape:", f_train.shape)
print(f"sklearn probe accuracy: {clf.score(f_test, yt_test.numpy()):.3f}")
assert (confusion_matrix(yt_test, pred) == cm).all()
print("confusion matrix matches sklearn")
```

Expected output:

```text
feature shape: (25, 64)
sklearn probe accuracy: 0.599
confusion matrix matches sklearn
```

The sklearn probe (0.599) and our Adam-trained head (0.635) are in the same range, far above from-scratch training. They differ because sklearn adds an L2 penalty (C = 1.0) and solves to convergence, while we ran 100 epochs of Adam with no penalty.

**With real pretrained weights.** At full scale you download a backbone trained on ImageNet (about 1.28 million training images in 1,000 classes, [Russakovsky et al. 2015](#references)) through `torchvision`. torchvision is not part of this book's requirements and the weights need a download, so this block is optional and not run:

```python
# no-run
import torch
from torch import nn
from torchvision import models, transforms

weights = models.ResNet18_Weights.DEFAULT          # ImageNet-trained ResNet-18
net = models.resnet18(weights=weights)
for p in net.parameters():                         # linear probe: freeze everything...
    p.requires_grad_(False)
net.fc = nn.Linear(net.fc.in_features, 10)         # ...then a new trainable head (512 -> 10)

preprocess = weights.transforms()                  # resize, crop to 224, ImageNet normalisation
# Equivalent by hand: transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# To fine-tune instead: unfreeze, and give the backbone a smaller learning rate.
for p in net.parameters():
    p.requires_grad_(True)
opt = torch.optim.AdamW([
    {"params": [p for n, p in net.named_parameters() if not n.startswith("fc.")], "lr": 1e-4},
    {"params": net.fc.parameters(), "lr": 1e-3},
])
```

Two details matter in practice. First, use the *same preprocessing* the backbone was trained with (input size, mean and standard deviation per channel); otherwise its features are computed on inputs it has never seen. Second, BatchNorm layers ([8.9](../../08-deep-learning-core/09-normalization/README.md)) keep running statistics that `model.train()` keeps updating even when the weights are frozen. For a pure linear probe, keep the backbone in `eval()` mode.

## Common mistakes

- **Fine-tuning with the from-scratch learning rate.** Large updates in the first steps, driven by a random head, wreck the pretrained features. Use a learning rate 10 to 100 times smaller for the backbone, or train the head alone first for a few epochs, then unfreeze.
- **Mismatched preprocessing.** Feeding 0-255 pixels to a backbone trained on normalised inputs, or BGR images to an RGB model, silently costs accuracy. Copy the pretrained model's transforms.
- **Freezing the wrong thing.** Setting `requires_grad=False` is what freezes a weight; an optimizer built before freezing simply skips it, because its gradient stays `None`. The real traps are forgetting to set the flag at all, or leaving BatchNorm in `train()` mode so its running statistics keep changing. Count trainable parameters, as in Step 4.
- **Judging on one seed with tiny data.** With 25 training images, test accuracy can move several points between seeds. Compare strategies over a few seeds.
- **Leaking target test data into pretraining.** If the "source" dataset contains your test images (common with web-scraped pretraining sets), the transfer result is inflated. Check for overlap.

## Summary

- A classifier is a backbone (features) plus a head (class scores). The backbone transfers; the head is task-specific and gets replaced.
- Linear probe: freeze the backbone, train a new head. It is logistic regression on fixed features: cheap, robust, best with very little data.
- Fine-tuning: train everything, with a smaller learning rate for the backbone. Usually the best once you have a few hundred labelled examples.
- Pretraining is a substitute for target data: its advantage is largest with few examples and shrinks as data grows.
- Match the pretrained model's preprocessing, and freeze BatchNorm statistics when probing.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Pan, S. J., Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering*, 22(10), 1345–1359. https://doi.org/10.1109/TKDE.2009.191
- Donahue, J., Jia, Y., Vinyals, O., Hoffman, J., Zhang, N., Tzeng, E., Darrell, T. (2014). DeCAF: A deep convolutional activation feature for generic visual recognition. *ICML 2014*. https://arxiv.org/abs/1310.1531
- Razavian, A. S., Azizpour, H., Sullivan, J., Carlsson, S. (2014). CNN features off-the-shelf: an astounding baseline for recognition. *CVPR Workshops 2014*. https://arxiv.org/abs/1403.6382
- Yosinski, J., Clune, J., Bengio, Y., Lipson, H. (2014). How transferable are features in deep neural networks? *Advances in Neural Information Processing Systems 27*. https://arxiv.org/abs/1411.1792
- Russakovsky, O., et al. (2015). ImageNet Large Scale Visual Recognition Challenge. *International Journal of Computer Vision*, 115(3), 211–252. https://doi.org/10.1007/s11263-015-0816-y
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 12, "Deep Computer Vision Using Convolutional Neural Networks".
- PyTorch. torchvision models and pretrained weights. https://pytorch.org/vision/stable/models.html
