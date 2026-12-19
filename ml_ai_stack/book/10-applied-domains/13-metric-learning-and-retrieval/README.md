# 10.13 Metric learning, face recognition and image retrieval

> Track: **Deep** · Time: ~80 min · Prerequisites: [9.6 Embeddings and representation learning](../../09-architectures/06-embeddings-and-representation-learning/README.md), [12.5 Training embedding models with contrastive learning](../../12-llms/05-training-embedding-models/README.md), [13.3 Embeddings and vector search](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)
>
> You will be able to: explain why recognising people or products never seen in training needs an embedding rather than a classifier, train embeddings with a softmax baseline, a batch-hard triplet loss and an ArcFace margin, evaluate verification with ROC, equal error rate and TAR at a fixed FAR, run 1:N identification with an open-set rejection threshold, score image retrieval with mAP and recall@k and improve it with query expansion, and find near-duplicate images with a perceptual hash.

**Origin.** Learning a distance from pairs started with siamese networks for signatures ([Bromley et al. 1993](#references)) and the contrastive loss of [Hadsell, Chopra and LeCun 2006](#references). FaceNet ([Schroff et al. 2015](#references)) made the triplet loss with online mining the standard for faces; [Hermans et al. 2017](#references) showed that batch-hard mining with P × K sampling works best for person re-identification. Margin-based softmax losses (SphereFace, CosFace, and ArcFace by [Deng et al. 2019](#references)) then overtook triplets for faces. [Musgrave et al. 2020](#references) found that, with fair tuning, many newer losses barely beat the old ones. Query expansion for retrieval is from [Chum et al. 2007](#references). Text embeddings trained contrastively are in [12.5](../../12-llms/05-training-embedding-models/README.md) and approximate nearest-neighbour indexes in [13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md); this chapter is the vision side and the evaluation protocols that go with it.

## Why this matters

A face unlock, a passport gate, a "find similar products" button, a shop's re-identification of shoppers across cameras, a reverse image search, a copyright filter that spots re-uploads: in all of them the set of identities is open. New people enrol every day, and you cannot retrain a classifier each time. The fix is to learn an embedding in which images of the same identity are close and different identities are far, then compare embeddings. How you train it, and especially how you pick the decision threshold and measure errors, decides whether the system lets the wrong person in or keeps the right one out. Face recognition is also a high-stakes use of ML: error rates that differ across demographic groups have caused wrongful arrests, so the evaluation protocol is not a detail.

## Intuition

A classifier draws boundaries between the classes it was trained on, and has nothing to say about a new class. An embedding instead places every image as a point on a sphere. Training pulls the photos of one identity together and pushes identities apart, so the *geometry* generalises: a person never seen in training still gets a tight cluster, away from everyone else.

```mermaid
flowchart LR
  subgraph train["Training: known identities"]
    imgs([Labelled photos]):::client --> net[CNN embedder]:::service
    net -->|"normalise"| loss{"Loss"}:::service
    loss -->|"softmax / ArcFace margin"| net
    loss -->|"triplet: hardest positive<br/>vs hardest negative"| net
  end
  subgraph deploy["Deployment: new identities"]
    enrol([Enrolment photo]):::client --> net2[Same embedder]:::service
    probe([Probe photo]):::client --> net2
    net2 --> gal[(Gallery of<br/>embeddings)]:::data
    net2 --> cmp{"Cosine similarity<br/>above threshold?"}:::service
    gal --> cmp
    cmp -->|"yes"| match[Same identity / top result]:::service
    cmp -->|"no"| unk[Unknown person]:::service
    cmp -->|"threshold too low"| fa[False accept:<br/>wrong person let in]:::risk
    cmp -->|"threshold too high"| fr[False reject:<br/>right person kept out]:::risk
  end
  net -.->|"same weights"| net2
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Training only ever sees known identities; deployment compares embeddings of new ones, and the single threshold on the right is what turns similarity into a decision, with an error on each side of it.

## The idea, precisely

**Closed and open set.** A closed-set task has a fixed list of classes. In an open-set task, test identities are disjoint from training identities, so the model must output something comparable (an embedding f(x), normalised to unit length) and decisions are made by similarity s(a, b) = f(a) · f(b).

**Three ways to train f.**

- *Softmax baseline*: train a classifier over the training identities, then throw away the last layer and use the features. Simple and strong, but nothing in the loss asks same-identity features to be close in angle.
- *Triplet loss*: for an anchor a, a positive p (same identity) and a negative n, minimise max(0, d(a, p) − d(a, n) + margin). Most random triplets are already satisfied and give no gradient, so *mining* matters: with **P × K batches** (P identities, K images each), **batch-hard** mining uses each anchor's farthest positive and closest negative in the batch.
- *ArcFace*: normalise both embeddings and class weights so the logit is s · cos θ_j, and add an angular margin m to the true class: s · cos(θ_y + m). The network must place each image at least m radians closer to its own class centre than the decision boundary, which tightens clusters. s (a scale, here 16) keeps the softmax from being too flat on unit vectors.

**Verification (1:1).** "Are these two photos the same person?" Compute s(a, b) for genuine pairs (same identity) and impostor pairs (different). For a threshold τ: false accept rate FAR = fraction of impostor pairs with s ≥ τ; true accept rate TAR = fraction of genuine pairs with s ≥ τ; false reject rate FRR = 1 − TAR. The ROC curve plots TAR against FAR over all τ. Summaries: the **equal error rate** (EER), where FAR = FRR, and **TAR at FAR = 10⁻³** (or 10⁻⁶ for a phone unlock), because security systems are operated at a fixed, tiny false accept rate. The threshold must be chosen on validation data and then fixed.

**Identification (1:N).** Enrol a gallery of known identities (one or a few images each; average their embeddings into a *template*). For a probe, return the identity of the most similar gallery entry. *Closed-set* identification reports rank-1 accuracy. *Open-set* identification also rejects the probe as "unknown" when the best similarity is below τ, and is scored by the detection-and-identification rate against the false alarm rate on probes of people who are not enrolled.

**Retrieval.** Rank a database by similarity to a query. **Recall@k**: fraction of queries with at least one relevant item in the top k. **Average precision** for one query: the mean of precision@k at the rank of each relevant item; **mAP** averages over queries and rewards putting *all* relevant items early. **Average query expansion**: re-query with the normalised mean of the query and its top few results, which pulls in matches that look less like the query but more like its neighbours.

**Near-duplicates.** For copies of the same image (re-encoded, resized, brightened), a learned model is overkill. A **perceptual hash** such as dHash shrinks the image to 8 × 9, records whether each pixel is brighter than its right neighbour (64 bits), and compares hashes by Hamming distance.

## Build it

The code is in [`src/metric_retrieval.py`](src/metric_retrieval.py). Each synthetic "identity" is a smooth random 16 × 16 pattern; each "photo" of it is rotated, zoomed, shifted, re-lit, sometimes partly occluded, and noisy. Training uses 300 identities with 40 photos each; testing uses 50 *different* identities with 10 photos each.

### Step 1: open-set data and a pixel baseline

```python
import numpy as np
import torch
from metric_retrieval import *

xtr, ytr = make_identities(300, 40, seed=0)
xte, yte = make_identities(50, 10, seed=1, offset=1000)
y = yte.numpy()
print("train", tuple(xtr.shape), "identities", len(ytr.unique()), "| test", tuple(xte.shape),
      "identities", len(yte.unique()), "| shared identities:", len(set(ytr.tolist()) & set(y.tolist())))

def pixels(x):
    z = x.reshape(len(x), -1).numpy()
    z = z - z.mean(1, keepdims=True)
    return z / np.linalg.norm(z, axis=1, keepdims=True)

def report(name, z):
    s, same = pair_scores(z, y)
    tar, thr = tar_at_far(s, same, 0.01)
    g, p = split_gallery_probe(y)
    rank1 = (identify(z[g], y[g], z[p]) == y[p]).mean()
    print(f"{name:12} EER {equal_error_rate(s, same):.3f} | TAR@FAR=1% {tar:.3f} (threshold {thr:.2f}) | rank-1 {rank1:.3f}")

s, same = pair_scores(pixels(xte), y)
print(f"genuine pairs {same.sum()}, impostor pairs {(~same).sum()}")
report("raw pixels", pixels(xte))
```

Expected output:

```text
train (12000, 1, 16, 16) identities 300 | test (500, 1, 16, 16) identities 50 | shared identities: 0
genuine pairs 2250, impostor pairs 122500
raw pixels   EER 0.092 | TAR@FAR=1% 0.705 (threshold 0.51) | rank-1 0.713
```

No test identity was seen in training, so a classifier over the 300 training identities could never output the right answer. Raw pixel correlation already does something, because photos of one pattern are correlated, but rotation, shifts and occlusion break it often. Note the imbalance: impostor pairs outnumber genuine ones 100 to 1, which is why accuracy is useless here and FAR is measured separately.

### Step 2: three ways to learn the embedding

```python
models = {}
for method in ("softmax", "triplet", "arcface"):
    models[method] = train_embedder(xtr, ytr, method)
    report(method, embed(models[method], xte))
```

Expected output:

```text
softmax      EER 0.036 | TAR@FAR=1% 0.903 (threshold 0.61) | rank-1 0.900
triplet      EER 0.032 | TAR@FAR=1% 0.909 (threshold 0.59) | rank-1 0.916
arcface      EER 0.040 | TAR@FAR=1% 0.888 (threshold 0.47) | rank-1 0.902
```

All three learned embeddings beat pixels by a wide margin on people they have never seen: the network learned which variations do not change identity. The three losses end up close to each other, which is the honest finding of the metric-learning "reality check": the loss matters less than the data, the sampling and fair tuning.

### Step 3: choosing the threshold, and identification with unknowns

The operating point is chosen on validation identities, not on the test set. We enrol 25 test identities and treat the other 25 as strangers who must be rejected.

```python
zva = embed(models["arcface"], make_identities(50, 10, seed=2, offset=2000)[0])
yva = np.repeat(np.arange(50), 10)
sv, samev = pair_scores(zva, yva)
_, thr = tar_at_far(sv, samev, 0.01)
print(f"threshold for FAR = 1% on validation identities: {thr:.3f}")

z = embed(models["arcface"], xte)
s, same = pair_scores(z, y)
print(f"on test identities at that threshold: FAR {np.mean(s[~same] >= thr):.4f}, TAR {np.mean(s[same] >= thr):.3f}")

enrolled = y < 1025
for n_gal in (1, 3):
    g, p = split_gallery_probe(y, n_gallery=n_gal)
    g = g[enrolled[g]]
    ids = np.unique(y[g])
    templates = np.stack([z[g][y[g] == i].mean(0) for i in ids])
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    pred = identify(templates, ids, z[p], threshold=thr)
    known = enrolled[p]
    print(f"{n_gal} enrolment photo(s): known probes identified {np.mean(pred[known] == y[p][known]):.3f},",
          f"wrongly accepted as someone {np.mean(pred[known] != y[p][known]) - np.mean(pred[known] == -1):.3f},",
          f"strangers falsely accepted {np.mean(pred[~known] != -1):.3f}")
```

Expected output:

```text
threshold for FAR = 1% on validation identities: 0.454
on test identities at that threshold: FAR 0.0119, TAR 0.898
1 enrolment photo(s): known probes identified 0.942, wrongly accepted as someone 0.036, strangers falsely accepted 0.147
3 enrolment photo(s): known probes identified 0.989, wrongly accepted as someone 0.006, strangers falsely accepted 0.160
```

A threshold picked on other identities transfers roughly, not exactly; in deployment you re-check FAR on fresh data and per demographic group. Averaging three enrolment photos into a template raises the identification rate, because a single photo might be the occluded or badly lit one; the smoother templates also match strangers slightly more often. The stranger false-accept rate is far above the 1% pair FAR: each stranger is compared with all 25 enrolled people and only needs to beat the threshold once, which is why 1:N systems need much stricter thresholds than 1:1.

### Step 4: retrieval, mAP and query expansion

Every test image queries all the others.

```python
for method in ("softmax", "triplet", "arcface"):
    z = embed(models[method], xte)
    m, r1 = retrieval_metrics(z, y, z, y, k=1, exclude_self=True)
    _, r5 = retrieval_metrics(z, y, z, y, k=5, exclude_self=True)
    zqe = query_expansion(z, z, top=3)
    mqe, _ = retrieval_metrics(zqe, y, z, y, k=1, exclude_self=True)
    print(f"{method:8} mAP {m:.3f}, recall@1 {r1:.3f}, recall@5 {r5:.3f} | with query expansion: mAP {mqe:.3f}")
print("AP of ranking [rel, not, rel, not]:", average_precision(np.array([1, 0, 1, 0])))
```

Expected output:

```text
softmax  mAP 0.915, recall@1 0.988, recall@5 0.998 | with query expansion: mAP 0.945
triplet  mAP 0.937, recall@1 0.996, recall@5 1.000 | with query expansion: mAP 0.963
arcface  mAP 0.898, recall@1 0.992, recall@5 1.000 | with query expansion: mAP 0.938
AP of ranking [rel, not, rel, not]: 0.8333333333333333
```

Recall@5 is almost perfect while mAP is lower: the first match is usually right, but some of the nine other photos of the person are ranked below strangers. Query expansion lifts mAP for free by searching again from the neighbourhood of the first results (the query itself is in the database here, so its top hit is itself; real systems use the top results excluding the query).

### Step 5: near-duplicates with a perceptual hash

```python
from scipy import ndimage as ndi
protos = identity_prototypes(200, seed=5)
dup, other = [], []
for i in range(100):
    copy = ndi.zoom(ndi.zoom(protos[i] * 1.3 + 0.4, 2, order=1), 0.5, order=1)
    dup.append(hamming(dhash(protos[i]), dhash(copy)))
    other.append(hamming(dhash(protos[i]), dhash(protos[100 + i])))
print(f"re-encoded copies: mean {np.mean(dup):.1f} bits differ (max {max(dup)});",
      f"different images: mean {np.mean(other):.1f} (min {min(other)}) of 64")
photo_hd = [hamming(dhash(xte[i, 0].numpy()), dhash(xte[i + 1, 0].numpy())) for i in range(0, 500, 10)]
print(f"two different photos of the same identity: mean {np.mean(photo_hd):.1f} bits")
```

Expected output:

```text
re-encoded copies: mean 8.2 bits differ (max 13); different images: mean 31.9 (min 19) of 64
two different photos of the same identity: mean 22.8 bits
```

A threshold around 16 bits separates re-encoded copies from different images perfectly, at a cost of a few microseconds per comparison. But two genuinely different photos of the same identity look as different to the hash as unrelated images: hashing finds copies, embeddings find identities.

## Use it

Real systems: InsightFace (ArcFace models trained on millions of identities) for faces, timm or DINOv2 backbones fine-tuned with `pytorch-metric-learning` for products and re-identification, an approximate nearest-neighbour index such as FAISS ([13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)) for galleries of millions, and pHash or PDQ for duplicate detection. scikit-learn's nearest-neighbour search must agree with our retrieval:

```python
from sklearn.neighbors import NearestNeighbors
z = embed(models["arcface"], xte)
nn_ = NearestNeighbors(n_neighbors=2, metric="cosine").fit(z)
ours = np.argsort(-(z @ z.T), axis=1)[:, 1]
print("top-1 neighbours agree with scikit-learn:", np.array_equal(nn_.kneighbors(z)[1][:, 1], ours))
from sklearn.metrics import roc_curve, auc
s, same = pair_scores(z, y)
far, tar, _ = roc_curve(same, s)
print(f"ROC AUC {auc(far, tar):.4f}; EER from scikit-learn's curve {far[np.argmin(np.abs(far - (1 - tar)))]:.3f}")
```

Expected output:

```text
top-1 neighbours agree with scikit-learn: True
ROC AUC 0.9917; EER from scikit-learn's curve 0.041
```

## Common mistakes

- **Evaluating on identities seen in training.** That measures closed-set classification; an open-set system must be tested on disjoint identities.
- **Reporting accuracy over all pairs.** Impostor pairs dominate, so "always say different" scores 99%. Report EER and TAR at a fixed FAR.
- **Tuning the threshold on the test set.** Choose it on validation identities, fix it, and re-check FAR in deployment and per demographic group.
- **Using the 1:1 threshold for 1:N search.** With N enrolled people, a stranger has N chances to be falsely accepted.
- **Triplets without mining**, or batches with one image per identity: most triplets are easy and give no gradient, and batch-hard mining needs P × K sampling.
- **Forgetting to normalise embeddings** before cosine similarity or ArcFace; magnitudes then dominate the comparison.
- **Treating face recognition as only a technical problem.** It needs consent, legal review, and error rates checked across groups.

## Summary

- Open-set recognition needs an embedding compared by similarity, because test identities were never classes in training.
- Softmax features, batch-hard triplets and ArcFace all beat raw pixels on unseen identities; with fair tuning they end up close.
- Verification is judged by the ROC curve, EER and TAR at a fixed FAR, with a threshold chosen on validation identities.
- 1:N identification improves with averaged templates, but strangers are falsely accepted far more often than the pair FAR suggests.
- Retrieval is scored by recall@k and mAP; query expansion improves mAP without training. Perceptual hashes find copies, not identities.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., Shah, R. (1993). Signature verification using a "siamese" time delay neural network. *NeurIPS 1993*.
- Hadsell, R., Chopra, S., LeCun, Y. (2006). Dimensionality reduction by learning an invariant mapping. *CVPR 2006*. https://doi.org/10.1109/CVPR.2006.100
- Chum, O., Philbin, J., Sivic, J., Isard, M., Zisserman, A. (2007). Total recall: automatic query expansion with a generative feature model for object retrieval. *ICCV 2007*.
- Schroff, F., Kalenichenko, D., Philbin, J. (2015). FaceNet: a unified embedding for face recognition and clustering. *CVPR 2015*. https://arxiv.org/abs/1503.03832
- Hermans, A., Beyer, L., Leibe, B. (2017). In defense of the triplet loss for person re-identification. https://arxiv.org/abs/1703.07737
- Deng, J., Guo, J., Xue, N., Zafeiriou, S. (2019). ArcFace: additive angular margin loss for deep face recognition. *CVPR 2019*. https://arxiv.org/abs/1801.07698
- Musgrave, K., Belongie, S., Lim, S.-N. (2020). A metric learning reality check. *ECCV 2020*. https://arxiv.org/abs/2003.08505
- Grother, P., Ngan, M., Hanaoka, K. (2019). Face Recognition Vendor Test part 3: demographic effects. NIST IR 8280. https://doi.org/10.6028/NIST.IR.8280
