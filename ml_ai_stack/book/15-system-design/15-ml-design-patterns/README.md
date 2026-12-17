# 15.15 ML design patterns

> Track: **Core** · Time: ~80 min · Prerequisites: [15.14 ML system design](../14-ml-system-design/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md), [14.6 Model serving](../../14-ml-production/06-model-serving/README.md)
>
> You will be able to: name the 30 patterns of the standard ML design-pattern catalogue and the problem each solves, and implement and test nine of the most useful ones (Hashed Feature, Embeddings, Feature Cross, Rebalancing, Checkpoints, Transform, Repeatable Splitting, Feature Store, Model Versioning).

**Origin.** The idea of a named, reusable solution to a recurring design problem comes from architecture (Alexander et al. 1977) and entered software through Gamma et al. (1994). Lakshmanan, Robinson and Munn (2020) collected 30 such patterns for machine learning, drawn from practice at Google Cloud and from the literature. This chapter follows their catalogue and names, with its own code and examples ([references](#references)).

## Why this matters

Most ML failures in production are not about the algorithm. A categorical feature gets a new value at serving time and the pipeline crashes. A model is trained on standardized inputs and served with raw ones. Training crashes after nine hours and starts over. A feature table is joined on "latest value" and quietly leaks the future. Each of these has a known, boring fix, and the fixes have names. Knowing the names lets you recognise the problem in a design review and say what to do about it in one sentence.

## Intuition

A pattern has four parts: a **problem** (what goes wrong), a **solution** (what to do), the reason it works, and the **trade-offs** (what it costs). The catalogue groups them by where in the lifecycle the problem appears.

```mermaid
flowchart LR
    A[Data representation<br/>1-4] --> B[Problem representation<br/>5-10]
    B --> C[Model training<br/>11-15]
    C --> D[Resilient serving<br/>16-20]
    D --> E[Reproducibility<br/>21-27]
    E --> F[Responsible AI<br/>28-30]
```

The catalogue, in the book's order. The last column points to the chapter that covers the topic in this book. A star marks the nine patterns built and tested below; the rest are built in [15.20](../20-ml-design-patterns-problem-representation/README.md), [15.21](../21-ml-design-patterns-training-and-reproducibility/README.md) and [15.22](../22-ml-design-patterns-resilient-serving/README.md), or in the chapter named in the last column.

| # | Pattern | Problem it solves | Covered in |
| --- | --- | --- | --- |
| 1 | Hashed Feature | high-cardinality or open-vocabulary categorical inputs | ★ below, [5.5 step 4b](../../05-data-science/05-feature-engineering/README.md#step-4b-hashing-embeddings-and-crosses-in-more-depth) |
| 2 | Embeddings | high-cardinality inputs where closeness matters | ★ below, [5.5 step 4b](../../05-data-science/05-feature-engineering/README.md#step-4b-hashing-embeddings-and-crosses-in-more-depth), [13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md) |
| 3 | Feature Cross | model too simple to see feature interactions | ★ below, [5.5 step 4b](../../05-data-science/05-feature-engineering/README.md#step-4b-hashing-embeddings-and-crosses-in-more-depth) |
| 4 | Multimodal Input | which of several representations to use: use all of them | [10.7](../../10-applied-domains/07-multimodal-models/README.md), [9](../../09-architectures/README.md) |
| 5 | Reframing | recast the output (regression as classification, or the reverse) | [15.20 steps 1 to 4](../20-ml-design-patterns-problem-representation/README.md) |
| 6 | Multilabel | several labels apply to one example: multi-hot target, one sigmoid per label | [15.20 step 7](../20-ml-design-patterns-problem-representation/README.md), [6.6](../../06-classical-ml/06-evaluation-metrics/README.md) |
| 7 | Ensembles | bias and variance on small and medium problems | [15.20 step 11](../20-ml-design-patterns-problem-representation/README.md), [6](../../06-classical-ml/README.md) |
| 8 | Cascade | a problem that splits into a series of models, with one error feeding the next | [15.20 step 8](../20-ml-design-patterns-problem-representation/README.md) |
| 9 | Neutral Class | labels that are essentially arbitrary near the boundary: add a third class | [15.20 step 9](../20-ml-design-patterns-problem-representation/README.md) |
| 10 | Rebalancing | heavily imbalanced classes | ★ below, [15.20 step 10](../20-ml-design-patterns-problem-representation/README.md) |
| 11 | Useful Overfitting | learning a deterministic, physics-like function: no need to generalise | [15.21 steps 1 to 4](../21-ml-design-patterns-training-and-reproducibility/README.md) |
| 12 | Checkpoints | lost progress in long training jobs | ★ below, [15.21 steps 5 to 7](../21-ml-design-patterns-training-and-reproducibility/README.md) |
| 13 | Transfer Learning | too little data to train a large model from scratch | [10.1](../../10-applied-domains/01-image-classification-and-transfer/README.md), [8](../../08-deep-learning-core/README.md) |
| 14 | Distribution Strategy | training too slow on one machine | [14.5](../../14-ml-production/05-distributed-training/README.md) |
| 15 | Hyperparameter Tuning | searching for the best hyperparameters | [6](../../06-classical-ml/README.md) |
| 16 | Stateless Serving Function | serving thousands of requests per second | [15.22 steps 1 and 2](../22-ml-design-patterns-resilient-serving/README.md), [14.6](../../14-ml-production/06-model-serving/README.md) |
| 17 | Batch Serving | predicting for very many instances at once | [15.22 step 3](../22-ml-design-patterns-resilient-serving/README.md), [14.6](../../14-ml-production/06-model-serving/README.md) |
| 18 | Continued Model Evaluation | models degrade after deployment | [15.22 steps 5 to 8](../22-ml-design-patterns-resilient-serving/README.md), [14.8](../../14-ml-production/08-monitoring-and-drift/README.md) |
| 19 | Two-Phase Predictions | big models on small devices: cheap step on the device, heavy step in the cloud | [15.22 step 9](../22-ml-design-patterns-resilient-serving/README.md), [14.7](../../14-ml-production/07-edge-deployment/README.md) |
| 20 | Keyed Predictions | match each prediction to its input in a large batch job | [15.22 steps 3 and 4](../22-ml-design-patterns-resilient-serving/README.md) |
| 21 | Transform | training and serving must apply identical feature transformations | ★ below |
| 22 | Repeatable Splitting | train, validation and test splits that stay stable | ★ below, [15.21 steps 8 and 9](../21-ml-design-patterns-training-and-reproducibility/README.md) |
| 23 | Bridged Schema | old and new data with different schemas | [15.21 steps 10 and 11](../21-ml-design-patterns-training-and-reproducibility/README.md) |
| 24 | Windowed Inference | features computed over a sliding window of a stream | [15.21 step 12](../21-ml-design-patterns-training-and-reproducibility/README.md), [15.10](../10-stream-processing/README.md) |
| 25 | Workflow Pipeline | each ML step a separate, trackable unit | [14.9](../../14-ml-production/09-mlops-pipelines-and-ci-cd/README.md) |
| 26 | Feature Store | features recomputed ad hoc by every team | ★ below, [14.17](../../14-ml-production/17-feature-pipelines-and-feature-stores/README.md) |
| 27 | Model Versioning | updating a model without breaking existing clients | ★ below, [15.22 step 10](../22-ml-design-patterns-resilient-serving/README.md) |
| 28 | Heuristic Benchmark | explaining model quality with a simple baseline | below, [6.6](../../06-classical-ml/06-evaluation-metrics/README.md#heuristic-benchmarks) |
| 29 | Explainable Predictions | knowing why a model predicted what it did | [6.20](../../06-classical-ml/20-interpretability/README.md), [15.22 step 1](../22-ml-design-patterns-resilient-serving/README.md) |
| 30 | Fairness Lens | unequal treatment of groups | [16.2](../../16-safety-ethics-law/02-fairness/README.md) |

### The catalogue as a map

Patterns rarely appear alone: the solution to one creates the problem the next one solves. The edges below are the interactions that matter most in practice.

```mermaid
flowchart LR
    HF[1 Hashed Feature] <--> EM[2 Embeddings]
    EM <--> FC[3 Feature Cross]
    HF <--> FC
    HF <-->|hash the same key| RS[22 Repeatable Splitting]
    RF[5 Reframing] --> CA[8 Cascade]
    CA --> RB[10 Rebalancing]
    RF --> RB
    KP[20 Keyed Predictions] <--> CE[18 Continued Model Evaluation]
    KP <--> BS[17 Batch Serving]
    FS[26 Feature Store] <--> TR[21 Transform]
    FS <--> WI[24 Windowed Inference]
    FS <--> MV[27 Model Versioning]
    CK[12 Checkpoints] <--> TL[13 Transfer Learning]
    HT[15 Hyperparameter Tuning] <--> BR[23 Bridged Schema]
    HT <--> EM
    HT <--> HF
```

Read an edge as "if you use one, expect to think about the other". Hashed Feature and Repeatable Splitting both hash a key, so keep their salts separate. Reframing a regression as classification and cascading models produce rare classes, which brings in Rebalancing. Keys let predictions be joined to labels later (Continued Model Evaluation) and to inputs in a batch job (Batch Serving). A Feature Store serves the same definitions to Transform, to window state and to versioned models. Checkpoints are the usual starting point of Transfer Learning. The embedding size, the bucket count and the number of bridged old rows are all hyperparameters to tune.

Which patterns recur by kind of problem, in our wording:

| Kind of problem | Patterns that recur |
| --- | --- |
| Text and language | Hashed Feature or Embeddings for the vocabulary, Transform (tokenizer shipped with the model), Transfer Learning, Multilabel (tags), Neutral Class (sentiment and arbitrary labels), Repeatable Splitting by document |
| Images and video | Transfer Learning, Checkpoints, Distribution Strategy, Multimodal Input, Rebalancing for rare defects, Explainable Predictions |
| Predictive analytics and sensors | Windowed Inference, Feature Store, Bridged Schema, Reframing (quantiles and bins), Cascade, Two-Phase Predictions, Continued Model Evaluation, Heuristic Benchmark |
| Recommendation | Embeddings, Feature Cross, Hashed Feature, Cascade (candidates then ranker), Keyed Predictions, a label that is not a proxy (Reframing), Fairness Lens |
| Fraud and anomaly detection | Rebalancing and anomaly scores, Cascade, Windowed Inference, Continued Model Evaluation (the adversary adapts), Two-Phase Predictions |

The new chapters [15.20](../20-ml-design-patterns-problem-representation/README.md), [15.21](../21-ml-design-patterns-training-and-reproducibility/README.md) and [15.22](../22-ml-design-patterns-resilient-serving/README.md) build the patterns this chapter only names.

## The idea, precisely

Four short derivations carry the code below.

**Hash collisions.** Hash each of n distinct category values into B buckets, uniformly and independently. A given value shares its bucket with no other value with probability (1 − 1/B)^(n−1), so the chance that it collides with at least one other is

```text
P(collision) = 1 − (1 − 1/B)^(n − 1)
```

With n = B this is about 1 − 1/e ≈ 0.63. A hashed feature trades vocabulary management for this error. It must use a *fixed* algorithm: Python's built-in `hash` is salted per process, so training and serving would disagree.

**Embedding lookup is a matrix product.** Multiplying a one-hot row by a table W (vocabulary × d) selects one row of W. Frameworks implement the lookup directly and skip the multiplication, and training updates only the rows that were used.

**Why a cross helps.** A linear model scores x with w·x. If the label is the exclusive-or of two binary features, no additive score can separate it: it can order at most 3 of the 4 combinations correctly, and a symmetric XOR gives it nothing to learn from. A new feature that is 1 only for one combination gives each combination its own weight, at the price of n_a · n_b columns.

**Rebalancing shifts probabilities.** Suppose the true positive rate is π and we resample so the training rate is π′. The model learns P′(y = 1 | x), and by Bayes' rule resampling multiplies the odds P(y = 1 | x) / P(y = 0 | x) by the constant [π′/(1 − π′)] / [π/(1 − π)]. To recover calibrated probabilities, multiply the model's odds by the inverse constant:

```text
odds_true = odds_model · [π / (1 − π)] / [π′ / (1 − π′)]
```

## Build it

The code is in [`src/mlpat_representation.py`](src/mlpat_representation.py), [`src/mlpat_training.py`](src/mlpat_training.py) and [`src/mlpat_reproducibility.py`](src/mlpat_reproducibility.py).

### Pattern 1: Hashed Feature

*Going deeper: collision probability for any pair, skew, how many buckets, hash bits as features and the int64 `abs` trap are in [5.5 step 4b](../../05-data-science/05-feature-engineering/README.md#step-4b-hashing-embeddings-and-crosses-in-more-depth).*


```python
import numpy as np
from mlpat_representation import (stable_hash, expected_collision_fraction, measured_collision_fraction,
                                  one_hot_matmul, cooccurrence_embeddings, cosine_matrix,
                                  bucketize, feature_cross)

users = [f"user{i}" for i in range(1000)]
print("same hash twice:", stable_hash("hello", 1000), stable_hash("hello", 1000))
print("buckets  predicted  measured")
for B in (100, 1000, 10000):
    print(f"{B:>7}  {expected_collision_fraction(1000, B):>9.3f}  {measured_collision_fraction(users, B):>8.3f}")
```

```text
same hash twice: 741 741
buckets  predicted  measured
    100      1.000     0.999
   1000      0.632     0.635
  10000      0.095     0.111
```

An unseen value at serving time simply lands in some bucket, so the model never crashes and never needs a vocabulary file. The price is collisions. They are unavoidable when B is smaller than the number of values, and they hurt most when a rare value shares a bucket with a frequent one. The bucket count is a hyperparameter: increase it until validation quality stops improving.

### Pattern 2: Embeddings

*Going deeper: an embedding-size sweep (a matrix-factorization experiment) is in [5.5 step 4b](../../05-data-science/05-feature-engineering/README.md#step-4b-hashing-embeddings-and-crosses-in-more-depth); the best size is found by tuning, not by a rule of thumb.*


A one-hot lookup and a table row are the same thing, and a table can be learned so that related items get nearby vectors. Here items 0-4, 5-9 and 10-14 are three "topics"; baskets mostly contain items of one topic, and 30% of baskets have one random item swapped in as noise.

```python
table = np.random.default_rng(0).normal(size=(6, 3))
ids = np.array([4, 0, 4])
print("one-hot @ table equals row lookup:", np.allclose(one_hot_matmul(ids, table), table[ids]))

rng = np.random.default_rng(0)
topics = [list(range(0, 5)), list(range(5, 10)), list(range(10, 15))]
baskets = []
for _ in range(600):
    b = list(rng.choice(topics[rng.integers(3)], 3, replace=False))
    if rng.random() < 0.3:
        b[0] = int(rng.integers(15))
    baskets.append(list(dict.fromkeys(int(i) for i in b)))

E = cooccurrence_embeddings(baskets, n_items=15, dim=3)
S = cosine_matrix(E)
topic = np.repeat(np.arange(3), 5)
same = topic[:, None] == topic[None, :]
not_self = ~np.eye(15, dtype=bool)
print(f"mean cosine within a topic {S[same & not_self].mean():.3f}, across topics {S[~same].mean():.3f}")
```

```text
one-hot @ table equals row lookup: True
mean cosine within a topic 0.988, across topics 0.420
```

Fifteen one-hot columns became three numbers per item, and the structure that matters (topic) survived: items of a topic are nearly parallel. The across-topic cosine is positive, not zero, because the leading SVD direction is shared by all items that appear in baskets at all; what matters is the gap. The same idea at scale is how word vectors, recommender item vectors and the token embeddings of [Part 12](../../12-llms/README.md) are built. Trade-offs: the dimension d is a hyperparameter (one rule of thumb is the fourth root of the vocabulary size, a starting point and not a law), and information not useful for the training task is thrown away.

### Pattern 3: Feature Cross

*Going deeper: sparse and redundant crosses, an embedding of a cross with a shared low-rank readout, and an L1 penalty on a fine grid cross are in [5.5 step 4b](../../05-data-science/05-feature-engineering/README.md#step-4b-hashing-embeddings-and-crosses-in-more-depth).*


Synthetic data: the label is 1 when x and y have different signs (the exclusive-or problem).

```python
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
xy = rng.uniform(-1, 1, (4000, 2))
label = ((xy[:, 0] > 0) ^ (xy[:, 1] > 0)).astype(int)
tr, te = slice(0, 3000), slice(3000, None)

bx, by = bucketize(xy[:, 0], [0.0]), bucketize(xy[:, 1], [0.0])
onehot_each = np.hstack([np.eye(2)[bx], np.eye(2)[by]])
crossed = feature_cross(bx, 2, by, 2)

for name, F in [("raw x, y", xy), ("bucketized, no cross", onehot_each), ("bucketized and crossed", crossed)]:
    acc = LogisticRegression().fit(F[tr], label[tr]).score(F[te], label[te])
    print(f"{name:<24} accuracy {acc:.3f}")
```

```text
raw x, y                 accuracy 0.517
bucketized, no cross     accuracy 0.517
bucketized and crossed   accuracy 1.000
```

Raw coordinates are at chance, and so is the bucketized version without a cross: an additive model could in principle get 3 of the 4 quadrants right, but logistic regression minimises log loss, and for this symmetric problem the best additive fit is to predict 0.5 everywhere. The cross gives each quadrant its own weight. The cost is multiplicative growth in columns, so crossing a 1,000-value feature with a 1,000-value feature gives a million columns; combine the cross with hashing to cap it (`hashed_cross` in the module).

### Pattern 10: Rebalancing

About 2% of examples are positive. Accuracy is useless here (always answering "negative" scores 98%), so we report recall, precision and average precision, which ignores the threshold.

```python
from sklearn.metrics import precision_score, recall_score, average_precision_score
from mlpat_training import (make_imbalanced, downsample_majority, upsample_minority,
                            balanced_class_weights, prior_correct)

X, y = make_imbalanced(20000, 0.02, seed=0)
Xt, yt = make_imbalanced(20000, 0.02, seed=1)

def report(name, model):
    p = model.predict_proba(Xt)[:, 1]
    yhat = p >= 0.5
    print(f"{name:<16} recall {recall_score(yt, yhat):.3f}  precision {precision_score(yt, yhat):.3f}  "
          f"AP {average_precision_score(yt, p):.3f}  mean prob {p.mean():.4f}")

report("as is", LogisticRegression().fit(X, y))
Xd, yd = downsample_majority(X, y)
down = LogisticRegression().fit(Xd, yd)
report("downsampled", down)
report("upsampled", LogisticRegression().fit(*upsample_minority(X, y)))
w = balanced_class_weights(y)
report("class weights", LogisticRegression(class_weight=w).fit(X, y))
print("weights:", {k: round(v, 2) for k, v in w.items()}, "| downsampled size:", len(yd))
print(f"true rate in test {yt.mean():.4f}")
p = down.predict_proba(Xt)[:, 1]
print(f"downsampled model: mean prob {p.mean():.4f}, after prior correction {prior_correct(p, 0.5, y.mean()).mean():.4f}")
```

```text
as is            recall 0.396  precision 0.765  AP 0.594  mean prob 0.0199
downsampled      recall 0.910  precision 0.149  AP 0.592  mean prob 0.1668
upsampled        recall 0.910  precision 0.149  AP 0.594  mean prob 0.1608
class weights    recall 0.910  precision 0.150  AP 0.593  mean prob 0.1598
weights: {0: 0.51, 1: 25.77} | downsampled size: 776
true rate in test 0.0190
downsampled model: mean prob 0.1668, after prior correction 0.0191
```

Two lessons. First, all three remedies mostly move the decision boundary rather than the model's ability to rank: the ranking barely changes (average precision 0.592 to 0.594) while recall jumps from 0.40 to 0.91 and precision falls from 0.77 to 0.15. Rebalancing is a choice of operating point, so pick the threshold by the cost of each error, and compare against a [heuristic benchmark](#pattern-28-heuristic-benchmark-in-one-line). Second, the rebalanced models' probabilities are inflated by a factor you can compute: the mean predicted probability 0.167 is far above the true rate 0.019, and the prior correction of the derivation above brings it back to 0.019. Downsampling throws data away (here, 98% of the majority class); upsampling and weights keep it but make training slower or noisier.

### Pattern 10, continued: SMOTE, synthetic minority examples

Upsampling repeats minority rows, so the model sees exact copies and can memorize them. **SMOTE** (Synthetic Minority Over-sampling Technique, [Chawla et al. 2002](#references)) instead *creates* new minority points. For each point to make: pick a minority row x at random, pick one of its k nearest *minority* neighbours x′ (k = 5 is usual), and return x + u·(x′ − x), where u is drawn from [0, 1). The original paper draws one scalar u per point, which places the new point on the line segment between the two parents. Drawing a separate u for every feature (an element-wise product) places it anywhere in the box spanned by the parents; both variants are in use, and the code below has both. The number of points to create is fixed by the **target ratio** r = (minority count) / (majority count): r = 1 balances the classes, r = 0.5 stops at one minority row for every two majority rows.

One rule is easy to break: **resample inside the training folds only.** The test (or validation) rows must stay untouched and keep the real class mix. If you oversample the whole data set first and then split, synthetic points built from a row that ends up in the test fold sit in the training data, and the model is tested on rearrangements of what it has seen.

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from mlpat_smote import (cv_scores_resample_first, cv_scores_with_resampling, resample_to_ratio, smote_points)

# 1. Geometry of a synthetic point
X_min = X[y == 1]
pts_box, a, b = smote_points(X_min, 1000, k=5, per_feature=True, seed=0)
inside = np.all((pts_box >= np.minimum(X_min[a], X_min[b])) & (pts_box <= np.maximum(X_min[a], X_min[b])))
pts_seg, a2, b2 = smote_points(X_min, 1000, k=5, per_feature=False, seed=0)
t = (pts_seg - X_min[a2]) / np.where(X_min[b2] - X_min[a2] == 0, 1, X_min[b2] - X_min[a2])
print("per-feature u: every new point inside the box of its parents:", bool(inside))
print("scalar u: one u per point:", bool(np.allclose(t, t[:, [0]])), f"| u range [{t[:, 0].min():.3f}, {t[:, 0].max():.3f}]")

# 2. The target ratio sets how many points are created
for r in (0.25, 0.5, 1.0):
    Xr, yr, _ = resample_to_ratio(X, y, target_ratio=r)
    print(f"target ratio {r:<4}: {len(y)} rows -> {len(yr)} rows, minority/majority = {yr.sum() / (yr == 0).sum():.3f}")

# 3. The same test set and remedies as above
for name, kwargs in [("random oversample", dict(method="random")), ("SMOTE, scalar u", dict(per_feature=False)),
                     ("SMOTE, per-feature u", dict(per_feature=True))]:
    Xr, yr, _ = resample_to_ratio(X, y, 1.0, **kwargs)
    report(name, LogisticRegression().fit(Xr, yr))
report("class weights", LogisticRegression(class_weight=w).fit(X, y))

# 4. Where to resample: inside the folds, or before the split
Xc, yc = make_classification(1500, 8, n_informative=3, n_redundant=0, weights=[0.95], class_sep=0.8,
                             flip_y=0.02, random_state=0)
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xc, yc))
smote = lambda a, b, s: resample_to_ratio(a, b, 1.0, seed=s)
for model_name, make in [("decision tree", lambda: DecisionTreeClassifier(random_state=0)),
                    ("5-nearest neighbours", lambda: KNeighborsClassifier(5))]:
    honest, used = cv_scores_with_resampling(make, Xc, yc, folds, smote, average_precision_score)
    leaky = cv_scores_resample_first(make, Xc, yc, 5, smote, average_precision_score)
    print(f"{model_name:>20}: average precision, SMOTE inside folds {np.mean(honest):.3f}, SMOTE before splitting {np.mean(leaky):.3f}")
print("fold 0: synthetic points built from", len(used[0]), "training rows;",
      "any from the test fold:", bool(set(used[0]) & set(folds[0][1])))
```

Expected output:

```text
per-feature u: every new point inside the box of its parents: True
scalar u: one u per point: True | u range [0.002, 0.998]
target ratio 0.25: 20000 rows -> 24515 rows, minority/majority = 0.250
target ratio 0.5 : 20000 rows -> 29418 rows, minority/majority = 0.500
target ratio 1.0 : 20000 rows -> 39224 rows, minority/majority = 1.000
random oversample recall 0.910  precision 0.149  AP 0.594  mean prob 0.1608
SMOTE, scalar u  recall 0.910  precision 0.151  AP 0.594  mean prob 0.1582
SMOTE, per-feature u recall 0.910  precision 0.151  AP 0.594  mean prob 0.1582
class weights    recall 0.910  precision 0.150  AP 0.593  mean prob 0.1598
       decision tree: average precision, SMOTE inside folds 0.141, SMOTE before splitting 0.787
5-nearest neighbours: average precision, SMOTE inside folds 0.183, SMOTE before splitting 0.949
fold 0: synthetic points built from 70 training rows; any from the test fold: False
```

The geometry checks match the description. The third group of lines repeats the lesson of the previous section: on this easy two-blob problem SMOTE, random oversampling and class weights give essentially the same recall, precision and average precision, because all of them mostly move the operating point; SMOTE does not add information the minority sample lacks, it interpolates inside it. Its extra value shows when the model is flexible enough to memorize repeated rows, or when the minority class has real structure that interpolation can fill. The last block is the point to remember: with SMOTE applied before splitting, cross-validated average precision looks far better than it is (0.79 against 0.14 for a decision tree), because test folds contain synthetic points whose parents and neighbours were in training. Inside the folds the estimate is honest.

### Pattern 12: Checkpoints

A logistic-regression trainer with momentum and random mini-batches. A checkpoint must hold *everything* the next step depends on: the weights, the momentum buffer, the step counter and the state of the random generator that picks batches.

```python
import tempfile
from pathlib import Path
from mlpat_training import init_state, train_steps, save_checkpoint, load_checkpoint, TrainState

rng = np.random.default_rng(0)
Xc = rng.normal(size=(500, 3))
yc = (Xc @ [1, -2, 0.5] + rng.normal(0, 0.5, 500) > 0).astype(int)

straight = train_steps(init_state(3, seed=7), Xc, yc, n_steps=200)

first = train_steps(init_state(3, seed=7), Xc, yc, n_steps=80)       # "crash" after 80 steps
path = Path(tempfile.mkdtemp()) / "ckpt.pkl"
save_checkpoint(first, path)
resumed = train_steps(load_checkpoint(path), Xc, yc, n_steps=120)    # restart, finish the remaining 120

print("full checkpoint resumes exactly:", np.array_equal(straight.w, resumed.w))

partial = load_checkpoint(path)                                       # weights only: reset momentum and RNG
weights_only = TrainState(partial.w.copy(), np.zeros(3), partial.step, init_state(3, seed=7).rng_state)
bad = train_steps(weights_only, Xc, yc, n_steps=120)
print("weights-only resume identical:", np.array_equal(straight.w, bad.w),
      f"(max difference {np.abs(straight.w - bad.w).max():.3f})")
```

```text
full checkpoint resumes exactly: True
weights-only resume identical: False (max difference 0.259)
```

Saving only the weights still gives a usable model, but the run is no longer the run you started, which makes results impossible to reproduce and bugs hard to localise. In real frameworks, the same holds for the optimizer state (Adam keeps two running averages per weight) and the learning-rate schedule. `save_checkpoint` writes to a temporary file and renames it, so a crash mid-write cannot corrupt the last good checkpoint. Keeping several checkpoints also lets you pick the best epoch afterwards (early stopping). Never unpickle a file you did not write: loading a pickle can run arbitrary code.

### Pattern 21: Transform

Training standardises two features. At serving time a single request arrives. If the serving code recomputes the mean and standard deviation from the request, the result is meaningless; the training statistics must travel with the model.

```python
from mlpat_reproducibility import StandardizeTransform, split_of, FeatureStore, ModelRegistry

rng = np.random.default_rng(0)
X_train = rng.normal([50, 3], [10, 1], (1000, 2))
transform = StandardizeTransform().fit(X_train)

request = np.array([[60.0, 4.0]])
print("stored statistics:     ", transform.apply(request).round(2))
print("statistics of request: ", ((request - request.mean(axis=0)) / (request.std(axis=0) + 1e-9)).round(2))

restored = StandardizeTransform.from_json(transform.to_json())   # shipped next to the model
print("round-trips through JSON:", np.allclose(restored.apply(request), transform.apply(request)))
```

```text
stored statistics:      [[1.01 1.05]]
statistics of request:  [[0. 0.]]
round-trips through JSON: True
```

The recomputed version maps every request to zero: the model would see the same input for everyone. Keep the transformation and the model in one deployable artifact (scikit-learn's `Pipeline` does this, see below) or use the model framework's own transform layers. This is the main defence against training-serving skew ([15.14](../14-ml-system-design/README.md)).

### Pattern 22: Repeatable Splitting

`random_split` with a seed is repeatable only while the data are unchanged. Splitting by a hash of a key is repeatable across languages, machines and data growth, and it keeps all rows of one entity (a patient, a user) in the same split, which prevents leakage between near-duplicate rows.

```python
from collections import Counter

keys = [f"patient{i}" for i in range(10000)]
split = {k: split_of(k) for k in keys}
print(dict(Counter(split.values())))

keys_later = keys + [f"patient{i}" for i in range(10000, 12000)]     # 2000 new patients arrive
print("old patients keep their split:", all(split_of(k) == split[k] for k in keys))
print("new patients:", dict(Counter(split_of(k) for k in keys_later[10000:])))
```

```text
{'train': 7991, 'val': 976, 'test': 1033}
old patients keep their split: True
new patients: {'train': 1594, 'val': 208, 'test': 198}
```

The proportions are 80/10/10 up to hashing noise. Choose the key so that rows which must not be separated share it. A shuffled split by row would put one patient's visits on both sides of the train-test line. If the key is a date, you get a time split: all rows of one day stay together.

### Pattern 26: Feature Store

A churn example. For each user we log a "complaints" counter over time. Churners complain more before they leave, but also much more *after* they leave. If a training job joins each label with the *latest* value in the store, it sees the after-the-fact spike. A point-in-time join asks what the store held when the label was created.

```python
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
n = 2000
churned = rng.random(n) < 0.5
t_label = rng.uniform(50, 100, n)
store = FeatureStore()
for u in range(n):
    before = float(rng.poisson(1.5 if churned[u] else 1.0))
    store.write(f"u{u}", t_label[u] - 5, before)
    if churned[u]:
        store.write(f"u{u}", t_label[u] + 10, before + 3 + rng.poisson(6))

naive = np.array([store.latest(f"u{u}") for u in range(n)])
point_in_time = np.array([store.as_of(f"u{u}", t_label[u]) for u in range(n)])
print(f"AUC with latest value    {roc_auc_score(churned, naive):.3f}")
print(f"AUC with point-in-time   {roc_auc_score(churned, point_in_time):.3f}")
```

```text
AUC with latest value    1.000
AUC with point-in-time   0.618
```

The naive join gives a perfect score that is pure leakage, and the model would collapse in production, where the future is not available. The honest number is 0.618. A real feature store adds an offline store (for training, with this time travel) and an online store (low-latency latest values for serving), computes each feature once from one definition for both, and documents ownership and freshness. The industrial tools are heavier but the contract is exactly `as_of`.

### Pattern 27: Model Versioning

Deploy a new model next to the old one, send it a small share of traffic, and let old clients pin the version they were built against.

```python
registry = ModelRegistry()
registry.register("v1", lambda x: 2 * x)
registry.register("v2", lambda x: 2 * x + 1)
registry.set_traffic({"v1": 0.9, "v2": 0.1})

routed = Counter(registry.route(f"req{i}") for i in range(20000))
print({v: round(c / 20000, 3) for v, c in sorted(routed.items())})
print("same request id, same version:", registry.route("req5") == registry.route("req5"))
print("pinned client:", registry.predict(3, "req5", pinned="v1"))
print("unpinned client:", registry.predict(3, "req5"))
```

```text
{'v1': 0.901, 'v2': 0.099}
same request id, same version: True
pinned client: ('v1', 6)
unpinned client: ('v1', 6)
```

Hashing the request id makes the split deterministic (the hash carries its own salt, "route:", so that traffic assignment is independent of the data split of Pattern 22: with the same unsalted hash, the users routed to the new version would be exactly the users with the lowest split percentiles, all in training), so one user does not flip between versions across requests when the id is a user id. Compare outcomes between versions to decide on promotion, and keep the old version until no client pins it. [14.9](../../14-ml-production/09-mlops-pipelines-and-ci-cd/README.md) covers canary and shadow deployments, which build on this.

### Pattern 28: Heuristic Benchmark in one line

Before trusting any metric, compute the same metric for something trivial. The rebalancing example above: "always predict negative" has accuracy 0.981 and recall 0, and "predict the base rate" has an average precision equal to the base rate, 0.019. The model's 0.59 average precision means something only next to that number.

## Use it

Libraries already provide several of these patterns. Compare our versions.

```python
from sklearn.feature_extraction import FeatureHasher
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.utils.class_weight import compute_class_weight

# Hashed Feature: sklearn hashes with MurmurHash3 into a power-of-two number of columns.
H = FeatureHasher(n_features=1024, input_type="string").transform([["user1"], ["user2"], ["user1"]])
print("FeatureHasher: equal inputs give equal rows:", (H[0] != H[2]).nnz == 0)

# Rebalancing: class weights agree with ours.
sk = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
print("class weights agree:", np.allclose(sk, [balanced_class_weights(y)[0], balanced_class_weights(y)[1]]))

# Transform: scaler and model in one object, so serving cannot forget the scaling.
pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, (X_train[:, 0] > 50).astype(int))
print("Pipeline scaler mean matches ours:", np.allclose(pipe[0].mean_, transform.mean))

# Feature Cross: a degree-2 polynomial adds all pairwise products, a numeric cousin of the categorical cross.
P = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False).fit_transform(xy)
print("x*y feature gives accuracy", round(LogisticRegression().fit(P[tr], label[tr]).score(P[te], label[te]), 3))
```

```text
FeatureHasher: equal inputs give equal rows: True
class weights agree: True
Pipeline scaler mean matches ours: True
x*y feature gives accuracy 1.0
```

`imbalanced-learn` (not installed here) offers many resampling methods, including SMOTE, which synthesises minority examples by interpolating between neighbours. `torch.nn.Embedding` is the learnable table of pattern 2, and `torch.save` of a dictionary with `model.state_dict()`, `optimizer.state_dict()` and the epoch number is the checkpoint of pattern 12. Model registries (for example the one in MLflow) cover pattern 27, workflow orchestrators cover pattern 25, and Feast is an open-source feature store; none of these is installed for this book.

## Common mistakes

- **Using Python's `hash()` for feature hashing or splitting.** It is salted per process (for strings), so every restart changes the features. Use a fixed algorithm and test it on known values.
- **Reporting accuracy after rebalancing.** The class mix of the evaluation set must stay the real one, and the metric must not be dominated by the majority. Resample only the training set, never the test set, and read recall, precision and average precision.
- **Trusting rebalanced probabilities.** After resampling or weighting, predicted probabilities are no longer calibrated. Correct them or recalibrate on untouched data before using them in expected-cost decisions.
- **Checkpointing only the weights.** Resuming without optimizer and data-order state silently changes the run.
- **Joining features on "latest".** Any join between events and slowly changing features needs a timestamp condition; otherwise training sees the future.
- **Treating hash bits as features.** Two values whose hashes share many bits are not similar; a model that reads the bits learns spurious similarity. Feed the hashed *bucket* to a one-hot or embedding ([5.5 step 4b](../../05-data-science/05-feature-engineering/README.md#step-4b-hashing-embeddings-and-crosses-in-more-depth)).
- **Applying every pattern.** Each one adds machinery. Use a pattern when you can name the problem it solves in your system.

## Summary

- The catalogue has 30 patterns in six groups: data representation, problem representation, model training, resilient serving, reproducibility, responsible AI. Each names a problem, a solution and a trade-off.
- Hashed Feature buckets a fixed hash of the value: no vocabulary, unseen values handled, collisions with probability 1 − (1 − 1/B)^(n−1). Embeddings map high-cardinality inputs to a few learned numbers. A Feature Cross gives each combination its own weight, at multiplicative cost.
- Rebalancing mostly changes the operating point (the ranking barely changes), and distorts probabilities by a known constant odds factor.
- Checkpoints must store weights, optimizer state, step and RNG state to resume exactly. Transform ships the training-time statistics with the model.
- Repeatable Splitting hashes a key; Feature Stores join by point in time; Model Versioning routes traffic by version and lets clients pin one.
- SMOTE creates synthetic minority points x + u·(x′ − x) between a minority row and one of its k nearest minority neighbours (one scalar u per point on a segment, or u per feature inside the parents' box), up to a target class ratio. Resample inside the training folds only; resampling before the split leaks parents and neighbours into the test folds.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Alexander, C., Ishikawa, S., Silverstein, M. (1977). *A Pattern Language*. Oxford University Press.
- Gamma, E., Helm, R., Johnson, R., Vlissides, J. (1994). *Design Patterns: Elements of Reusable Object-Oriented Software*. Addison-Wesley.
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A., Attenberg, J. (2009). Feature hashing for large scale multitask learning. *ICML 2009*. https://arxiv.org/abs/0902.2206
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly Media.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357. https://doi.org/10.1613/jair.953
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 5, section "Strategies for Imbalanced Data" (data generation).
