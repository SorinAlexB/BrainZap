# 5.5 Feature engineering

> Track: **Core** · Time: ~80 min · Prerequisites: [5.2 Data cleaning](../02-data-cleaning/README.md), [5.3 Exploratory data analysis](../03-exploratory-data-analysis/README.md). Helpful: [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md) (we use a linear model as a black box here)
>
> You will be able to: scale and transform numeric features, encode categories with one-hot, target and hashing encoders, encode cyclical time, build features inside a scikit-learn pipeline so nothing leaks, and measure what each feature step is worth with cross-validation.

**Origin.** Target encoding of high-cardinality categories, with shrinkage of rare categories toward the overall mean, was described by Daniele Micci-Barreca ([Micci-Barreca 2001](#references)). The hashing trick for mapping unbounded vocabularies into a fixed number of columns was analyzed by Kilian Weinberger and colleagues ([Weinberger et al. 2009](#references)); Lakshmanan, Robinson and Munn catalog it as the "Hashed Feature" design pattern ([Lakshmanan et al. 2020](#references)).

## Why this matters

A model sees only numbers, and the numbers you give it decide what it can learn easily. A linear model given `month` as 1 to 12 thinks December and January are as far apart as possible. Given `neighborhood` coded as 0 to 39, it assumes neighborhood 30 is "more" than neighborhood 10. Given a right-skewed `area` against a log-scale target, it must approximate a curve with a line. Each of these fixes is a few lines of code, and on the dataset below they move the cross-validated R² from 0.59 to 0.91. The same steps done carelessly leak the target into the features and produce a model that scores well in development and fails in production.

Three terms are used from here on; each is covered fully in Part 6, and the short versions are enough for this chapter. **R²** is 1 − Σ(y − ŷ)² / Σ(y − ȳ)², where ŷ is the prediction and ȳ the mean of y: 1 is a perfect fit, 0 is no better than always predicting the mean, and a negative value is worse than that ([6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md)). **Cross-validation** splits the rows into K folds; for each fold it fits the model on the other K − 1 folds and scores it on the held-out one, then reports the mean and spread of the K scores ([6.7 Cross-validation and tuning](../../06-classical-ml/07-cross-validation-and-tuning/README.md)). **Ridge** is least squares with a small penalty, alpha × Σw², on the weights, which keeps them stable when features are correlated ([6.4 Regularization](../../06-classical-ml/04-regularization/README.md)). A linear model is used as a black box that turns features into a prediction.

## Intuition

Our data is 2,000 synthetic apartment listings from [`src/features_scratch.py`](src/features_scratch.py). Because we generated them, we know the truth:

```text
log(rent) = 2.6 + 0.9·log(area) + (effect of the neighborhood) + 0.08·[balcony]
            + 0.05·cos(2π(month − 7)/12) + noise
```

The raw columns are `area` (m², right-skewed), `rooms`, `neighborhood` (40 levels, some rare), `month` (1 to 12), `balcony` (yes/no), and `agent_id` (400 levels with no effect at all). Each engineered feature brings the data closer to the form of that equation:

| Raw column | Problem for a linear model | Engineered feature |
| --- | --- | --- |
| `area` | the target depends on log(area) | `log(area)`, then standardized |
| `neighborhood` | codes are labels, not quantities | one 0/1 column per neighborhood, or a target encoding |
| `month` | 12 and 1 are neighbors, not opposites | (sin, cos) of the angle 2π·month/12 |
| `agent_id` | 400 levels, most seen a handful of times | hashing, or nothing, because it carries no signal |

In real data you do not know the equation, but EDA ([5.3](../03-exploratory-data-analysis/README.md)) and domain knowledge suggest the same moves: skewed positive quantities get logs, categories get encodings, cycles get circles.

## The idea, precisely

**The fit/transform contract.** A feature transformer has parameters learned from data (a mean, a category list, a table of target means). `fit` learns them from the training rows only; `transform` applies the frozen parameters to any rows, including validation, test, and production data. Breaking this is **leakage**: test rows influence the features the model trains on, and the test score stops measuring performance on unseen data.

**Scaling.**

```text
standardization   z = (x − μ) / σ           μ, σ: training mean and standard deviation
min-max           x' = (x − min) / (max − min)
```

Scaling does not change what a linear model can represent, but it matters for anything that compares magnitudes across features: regularization penalties ([6.4](../../06-classical-ml/04-regularization/README.md)), distances in k-nearest neighbors, and gradient descent. Tree models are unaffected by any monotone transformation of a single feature.

**Log transform.** For a positive, right-skewed x, log(x) turns multiplicative effects into additive ones: if rent ∝ area^0.9 then log(rent) = 0.9·log(area) + const, a straight line. Use log(1 + x) when x can be 0.

**One-hot encoding.** A category with k levels becomes k columns, the column of the row's level set to 1 and the rest 0. For an unregularized linear model with an intercept, the k columns always sum to 1, which duplicates the intercept (the "dummy variable trap"); drop one column or use regularization. A level not seen in training becomes all zeros.

**Target encoding.** Replace level c by an estimate of the target mean in that level. With n_c training rows in level c, level mean ȳ_c, and overall mean ȳ, the **m-estimate** is

```text
enc(c) = (n_c · ȳ_c + m · ȳ) / (n_c + m)
```

a weighted average that trusts the level mean when n_c is large and falls back to ȳ when n_c is small. m acts like m imaginary rows at the overall mean. This is one column instead of k, which helps when k is large.

The catch: a row's own target is part of ȳ_c. For a level with 2 rows, the encoding is largely that row's own target, so a model learns "the encoding predicts the target" from pure memorization. The fix is **cross-fitting**: split the training rows into K folds and encode each fold's rows with statistics computed on the other K − 1 folds. Only at prediction time is the encoder fitted on all training rows.

**Hashing.** Map level v to column h(v) mod B for a fixed hash function h and B columns, optionally multiplying by a sign taken from the hash so that collisions cancel on average ([Weinberger et al. 2009](#references)). No vocabulary is stored and unseen levels need no special case, but different levels can share a column. With k levels in B buckets and a uniform hash, a given level shares its bucket with at least one other level with probability

```text
1 − (1 − 1/B)^(k − 1)
```

For k = 400: 32% at B = 1,024 and 0.6% at B = 65,536. The hash must be stable across processes and machines. Python's built-in `hash()` of a string is not: it is randomized per process unless `PYTHONHASHSEED` is set.

**Cyclical features.** Map a value t with period P to the point (sin(2πt/P), cos(2πt/P)) on the unit circle. Neighbors in time are neighbors in the plane, and a linear model on (sin, cos) can represent any shifted cosine a·cos(2π(t − t₀)/P), because a·cos(θ − θ₀) = a·cos θ₀·cos θ + a·sin θ₀·sin θ.

**Crosses.** A feature cross is the product of two features, or the joint category of two categoricals ("neighborhood × balcony"). It lets a linear model represent interactions it otherwise cannot ([Lakshmanan et al. 2020](#references), "Feature Cross").

## Build it

### Step 1: scaling, learned on training rows only

```python
import numpy as np
import pandas as pd
from features_scratch import StandardScalerScratch, make_rentals

df = make_rentals()
y = np.log(df["rent"].to_numpy())
is_train = np.random.default_rng(1).random(len(df)) < 0.7
print(df.head(3).to_string())
print(f"{is_train.sum()} train rows, {(~is_train).sum()} test rows")

area = df[["area"]].to_numpy()
sc = StandardScalerScratch().fit(area[is_train])
z = sc.transform(area)
print(f"train mean {sc.mean_[0]:.2f}, std {sc.scale_[0]:.2f}")
print(f"scaled train: mean {z[is_train].mean():.3f}, std {z[is_train].std():.3f};"
      f" scaled test: mean {z[~is_train].mean():.3f}, std {z[~is_train].std():.3f}")
```

Expected output:

```text
    area  rooms neighborhood  month  balcony agent_id    rent
0  123.6      4          N17      5     True     A126  1412.0
1   77.3      2          N16      3     True     A320   624.0
2   75.3      2          N38      1     True     A240   739.0
1408 train rows, 592 test rows
train mean 64.52, std 23.77
scaled train: mean 0.000, std 1.000; scaled test: mean -0.060, std 0.941
```

The training rows have mean exactly 0 and standard deviation 1 by construction. The test rows do not, and they should not: they were scaled with the training parameters, as production data will be.

### Step 2: categories as one-hot columns

```python
from features_scratch import OneHotScratch

hood = df["neighborhood"].to_numpy()
oh = OneHotScratch().fit(hood[is_train])
H = oh.transform(hood)
print(H.shape, "levels seen in training:", len(oh.categories_))
print("row sums:", np.unique(H.sum(axis=1)))
print(oh.transform(["N05", "N99"]).sum(axis=1))
```

Expected output:

```text
(2000, 39) levels seen in training: 39
row sums: [1.]
[1. 0.]
```

Only 39 of the 40 neighborhoods occur in the data at all (our generator made some very rare), and all 39 happen to appear in the training rows. A level the encoder never saw, like "N99", becomes a row of zeros. In production that means "no neighborhood information", which is the safe default.

### Step 3: target encoding, and why cross-fitting matters

We encode `agent_id`, which has no effect on rent, and see whether a model can be fooled into thinking it does.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from features_scratch import TargetEncoderScratch

agent = df["agent_id"].to_numpy()
print("rows per agent in training: median", int(np.median(pd.Series(agent[is_train]).value_counts())))

for label, cross_fit in [("naive", False), ("cross-fitted", True)]:
    te = TargetEncoderScratch(m=1.0)
    x_tr = te.fit_transform(agent[is_train], y[is_train]) if cross_fit else \
        te.fit(agent[is_train], y[is_train]).transform(agent[is_train])
    x_te = te.transform(agent[~is_train])
    lr = LinearRegression().fit(x_tr.reshape(-1, 1), y[is_train])
    print(f"{label:13s} train R2 {r2_score(y[is_train], lr.predict(x_tr.reshape(-1, 1))):+.3f}"
          f"   test R2 {r2_score(y[~is_train], lr.predict(x_te.reshape(-1, 1))):+.3f}")
```

Expected output:

```text
rows per agent in training: median 3
naive         train R2 +0.266   test R2 -0.226
cross-fitted  train R2 +0.001   test R2 -0.005
```

The naive encoding makes a useless column look like it explains a quarter of the variance on the training data; on the test data it is worse than predicting the mean (negative R²). With cross-fitting, the training score honestly says "nothing here", and the test score agrees. A larger m would shrink the naive leak but not remove it.

### Step 4: hashing and cyclical time

```python
from features_scratch import cyclical, hash_features

Hh = hash_features(agent, n_buckets=64)
print(Hh.shape, "distinct agents:", len(set(agent)), " non-empty buckets:", int((np.abs(Hh).sum(axis=0) > 0).sum()))
k, B = len(set(agent)), 64
print(f"chance an agent shares its bucket: {1 - (1 - 1 / B) ** (k - 1):.3f}")

C = cyclical([12, 1, 6, 7], period=12)
dist = lambda a, b: float(np.linalg.norm(C[a] - C[b]))
print(f"Dec-Jan distance {dist(0, 1):.3f}, Jun-Jul {dist(2, 3):.3f}, Jan-Jul {dist(1, 3):.3f}")
```

Expected output:

```text
(2000, 64) distinct agents: 399  non-empty buckets: 64
chance an agent shares its bucket: 0.998
Dec-Jan distance 0.518, Jun-Jul 0.518, Jan-Jul 2.000
```

399 agents (one of the 400 ids was never drawn) in 64 buckets must collide, and the formula says nearly every agent shares its bucket. That is fine for a column with no signal and a disaster for an important one: choose B much larger than the number of levels you care about. On the circle, December and January are exactly as close as June and July, and January and July are at opposite ends.

## Use it

### scikit-learn's transformers give the same numbers

```python
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

sk_sc = StandardScaler().fit(area[is_train])
sk_oh = OneHotEncoder(handle_unknown="ignore").fit(hood[is_train].reshape(-1, 1))
sk_te = TargetEncoder(smooth=1.0, target_type="continuous").fit(agent[is_train].reshape(-1, 1), y[is_train])
sk_fh = FeatureHasher(n_features=64, input_type="string")

print(np.allclose(sk_sc.transform(area), z),
      np.allclose(sk_oh.transform(hood.reshape(-1, 1)).toarray(), H),
      np.allclose(sk_te.transform(agent.reshape(-1, 1))[:, 0],
                  TargetEncoderScratch(m=1.0).fit(agent[is_train], y[is_train]).transform(agent)),
      np.allclose(sk_fh.transform([[a] for a in agent]).toarray(), Hh))
```

Expected output:

```text
True True True True
```

All four agree exactly. scikit-learn's `TargetEncoder` with a numeric `smooth` is the m-estimate above, and its `fit_transform` cross-fits automatically (5 folds by default; pass a splitter such as `cv=KFold(5, shuffle=True, random_state=0)` for reproducible folds), while `fit(...).transform(...)` does not: use `fit_transform` on training data. `FeatureHasher` uses the same 32-bit MurmurHash3 as our `hash_features`.

### Pipelines: each step is worth this much

A `ColumnTransformer` applies a different transformer to each group of columns; a `Pipeline` chains it with a model. Inside cross-validation the whole pipeline is refit on each training fold, so every statistic (means, categories, target encodings) is learned without seeing the validation fold.

```python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

log_area = make_pipeline(FunctionTransformer(np.log), StandardScaler())
month_circle = FunctionTransformer(lambda m: cyclical(np.asarray(m).ravel(), 12))
hood_onehot = OneHotEncoder(handle_unknown="ignore")
steps = {
    "raw numbers": [("num", StandardScaler(), ["area", "rooms", "month", "balcony"])],
    "+ log(area)": [("log", log_area, ["area"]), ("num", StandardScaler(), ["rooms", "month", "balcony"])],
    "+ one-hot neighborhood": [("log", log_area, ["area"]), ("num", StandardScaler(), ["rooms", "month", "balcony"]),
                               ("hood", hood_onehot, ["neighborhood"])],
    "+ cyclical month": [("log", log_area, ["area"]), ("num", StandardScaler(), ["rooms", "balcony"]),
                         ("hood", hood_onehot, ["neighborhood"]), ("month", month_circle, ["month"])],
    "target-encoded hood": [("log", log_area, ["area"]), ("num", StandardScaler(), ["rooms", "balcony"]),
                            ("hood", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=0)),
                             ["neighborhood"]),
                            ("month", month_circle, ["month"])],
}
cv = KFold(5, shuffle=True, random_state=0)
for name, cols in steps.items():
    pipe = make_pipeline(ColumnTransformer(cols), Ridge(alpha=1.0))
    r2 = cross_val_score(pipe, df, y, cv=cv, scoring="r2")
    print(f"{name:24s} R2 = {r2.mean():.3f} ± {r2.std():.3f}")
```

Expected output:

```text
raw numbers              R2 = 0.587 ± 0.016
+ log(area)              R2 = 0.618 ± 0.016
+ one-hot neighborhood   R2 = 0.899 ± 0.004
+ cyclical month         R2 = 0.907 ± 0.005
target-encoded hood      R2 = 0.896 ± 0.005
```

The neighborhood is by far the most valuable feature, as the generating equation says (its effects have standard deviation 0.25 on the log scale, more than anything except area). log(area) and the cyclical month each add a little; the month effect is small in the truth (±0.05), so its gain is small too. Target encoding compresses 40 one-hot columns into one and does about as well; with 4,000 neighborhoods instead of 40 it would be the only practical choice of the two.

Feature engineering is the step where the most leakage happens in practice, and pipelines are the cheapest protection: if every learned transformation sits inside the pipeline, cross-validation and the final fit cannot see data they should not. The full workflow, from split to tuned model, is [6.21 Capstone: an end-to-end tabular ML project](../../06-classical-ml/21-capstone-tabular-project/README.md); see also [Géron (2025), chapter 2](#references).

## Common mistakes

- **Fitting transformers on all the data.** Scaling, imputing, or target-encoding before the split leaks test information. Put every learned step in a `Pipeline`.
- **Target encoding without cross-fitting.** Rare levels encode their own targets; the model memorizes them. Use `TargetEncoder.fit_transform` on training data (it cross-fits) and smoothing.
- **Category codes as numbers.** `LabelEncoder` output fed to a linear model invents an order. Use one-hot, target, or hashing encodings (tree models tolerate arbitrary codes better, but still prefer meaningful ones).
- **Unstable hashing.** `hash("abc") % B` changes between Python processes. Use a fixed hash such as MurmurHash3 or one from `hashlib`, and keep B well above the number of important levels.
- **Features from the future.** A feature computed with information not available at prediction time ("total purchases this month" for a prediction made on the 3rd) looks great offline and fails live. For each feature, ask when its value becomes known.

## Summary

- Learn every feature statistic on training rows only (`fit`) and apply it unchanged everywhere (`transform`); pipelines enforce this inside cross-validation.
- Logs straighten multiplicative relationships; standardization puts features on a common scale for penalties, distances and gradients.
- One-hot for low-cardinality categories, target encoding (m-estimate, cross-fitted) for high cardinality, hashing when the vocabulary is unbounded.
- Cyclical values go on the unit circle as (sin, cos); crosses let linear models represent interactions.
- Measure each feature step with cross-validation instead of assuming it helps.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations Newsletter*, 3(1), 27–32. https://doi.org/10.1145/507533.507538
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A., Attenberg, J. (2009). Feature hashing for large scale multitask learning. *Proceedings of the 26th International Conference on Machine Learning*, 1113–1120. https://doi.org/10.1145/1553374.1553516
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 2, "Data Representation Design Patterns" (Hashed Feature, Feature Cross), and chapter 6, "Transform".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2, "End-to-End Machine Learning Project" (feature scaling, custom transformers, pipelines).
- scikit-learn developers. Preprocessing data; Target Encoder. https://scikit-learn.org/stable/modules/preprocessing.html
