# 5.5 Feature engineering

> Track: **Core** · Time: ~125 min · Prerequisites: [5.2 Data cleaning](../02-data-cleaning/README.md), [5.3 Exploratory data analysis](../03-exploratory-data-analysis/README.md). Helpful: [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md) (we use a linear model as a black box here)
>
> You will be able to: scale and transform numeric features (ratios, bins, RBF similarity, a transformed target), write your own scikit-learn transformer, encode categories with one-hot, target and hashing encoders, encode cyclical time, build features inside a scikit-learn pipeline so nothing leaks, choose between clipping, power transforms and rank transforms for a skewed column, turn list-valued columns into features, size a hash space and an embedding, measure what each feature step is worth with cross-validation, and rank features by a filter or a model, choose how many to keep by accuracy, churn and running cost, and do the selection inside the cross-validation loop.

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

### Step 4b: hashing, embeddings and crosses in more depth

#### Hashing: collisions, skew, bucket count and what not to do

The code is in [`src/features_hashing_extra.py`](src/features_hashing_extra.py).

**Some collision is unavoidable, sooner than you think.** The single-value formula above is the chance that *one* value collides. The chance that *some* pair among n values collides is the birthday problem, `1 − Π_{i<n} (1 − i/B)`: with B = 100,000 buckets and only n = 350 values it is already 0.46. More buckets cannot remove collisions, only make them rarer.

```python
import numpy as np, torch
torch.set_num_threads(1)
from features_hashing_extra import (any_collision_prob, simulate_any_collision, find_colliding_salt, salted_bucket,
                                 cross_fitted_rate, zipf_categories, hash_bits, int64_abs_demo)
from features_hashing_extra import stable_hash
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

for n, B in [(23, 365), (350, 100_000)]:
    print(f"n = {n:>3}, B = {B:>7}: formula {any_collision_prob(n, B):.3f}, simulation {simulate_any_collision(n, B, trials=4000):.3f}")
```

Expected output:

```text
n =  23, B =     365: formula 0.507, simulation 0.494
n = 350, B =  100000: formula 0.457, simulation 0.444
```

The simulation agrees with the formula (small differences are Monte Carlo noise). A group of 23 people has a shared birthday with probability 0.51, and 350 values hashed into 100,000 buckets collide somewhere with probability 0.46. No realistic bucket count makes collisions disappear; it only makes them rarer and, as the next experiment shows, you should care *who* collides.

**When not to hash.** If the vocabulary is small and known (50 countries, 12 months) and you do not need to handle new values, use a vocabulary and a one-hot: it has no collisions. Hash when the set is open, huge or growing, and a rare collision is cheaper than a vocabulary to maintain.

**Skew.** The damage is not the number of collisions but *who* collides. Take three values: A is 90% of rows with click rate 0.5, B and C are 5% each with rates 0.1 and 0.9. With two buckets, a salt is found for which A and B share one bucket and C has the other.

```python
salt = find_colliding_salt("A", "B", "C")
rng_sk = np.random.default_rng(0)
vals = rng_sk.choice(["A", "B", "C"], 20000, p=[0.9, 0.05, 0.05])
true_rate = {"A": 0.5, "B": 0.1, "C": 0.9}
y_sk = (rng_sk.random(20000) < np.vectorize(true_rate.get)(vals)).astype(int)
X_sk = np.eye(2)[[salted_bucket(v, 2, salt) for v in vals]]
fit_plain = LogisticRegression(C=1e4).fit(X_sk, y_sk)
p_plain = fit_plain.predict_proba(X_sk)[:, 1]
# the remedy: add a cross-fitted per-value rate as a second column (reusing 5.5's idea of target encoding)
X_agg = np.c_[X_sk, cross_fitted_rate(vals, y_sk)]
p_agg = LogisticRegression(C=1e4, max_iter=1000).fit(X_agg, y_sk).predict_proba(X_agg)[:, 1]
print("value  true rate  hashed bucket only  with the per-value rate column")
for v in "ABC":
    print(f"{v:>5}  {true_rate[v]:9.2f}  {p_plain[vals == v].mean():18.3f}  {p_agg[vals == v].mean():29.3f}")
```

Expected output:

```text
value  true rate  hashed bucket only  with the per-value rate column
    A       0.50               0.479                          0.500
    B       0.10               0.479                          0.093
    C       0.90               0.914                          0.915
```

A and B share a bucket, so the model sees one bucket whose rate is dominated by A (0.48): it predicts B at 0.479 where the truth is 0.10, an error of 0.38 for a value that was only 5% of the rows. C has the other bucket and is fine. With the cross-fitted per-value rate as a second column, B comes back to 0.093 and A is 0.500.

The rare value B inherits the frequent value A's rate, an error of 0.38 for exactly the rows nobody has much data on. The aggregate column restores it. The column is the **cross-fitted rate** of [5.5](#step-3-target-encoding-and-why-cross-fitting-matters): each row's value comes from the other folds, so it does not leak the row's own label.

**How many buckets?** Sweep B against validation log-loss; there is no formula. A common starting point is about five values per bucket. The answer also depends on regularization: the same long-tailed column (2,000 values, 4,000 training rows) with a strong and with a weak L2 penalty.

```python
vals_z, y_z = zipf_categories(2000, 14000, seed=0)
tr_z, va_z = slice(0, 4000), slice(4000, 14000)
print("buckets   validation log-loss: strong L2 (C = 1)   weak L2 (C = 100)")
for B in (16, 64, 256, 1024, 4096):
    idx = np.array([stable_hash(v, B) for v in vals_z])
    Xz = np.zeros((len(vals_z), B)); Xz[np.arange(len(vals_z)), idx] = 1
    losses = [log_loss(y_z[va_z], LogisticRegression(C=C, max_iter=500).fit(Xz[tr_z], y_z[tr_z]).predict_proba(Xz[va_z])[:, 1]) for C in (1.0, 100.0)]
    print(f"{B:>7}   {losses[0]:33.4f}   {losses[1]:17.4f}")
print(f"training rows {4000}, distinct values among them {len(set(vals_z[tr_z]))}; log-loss of the constant base rate {log_loss(y_z[va_z], np.full(10000, y_z[tr_z].mean())):.4f}")
```

Expected output:

```text
buckets   validation log-loss: strong L2 (C = 1)   weak L2 (C = 100)
     16                              0.6190              0.6191
     64                              0.6086              0.6107
    256                              0.5852              0.6153
   1024                              0.5628              0.6786
   4096                              0.5489              0.6777
training rows 4000, distinct values among them 1251; log-loss of the constant base rate 0.6303
```

With strong regularization the loss keeps falling as buckets are added (down to 0.5489 at 4,096), because every extra bucket separates more values and the penalty protects the rare ones. With weak regularization the best is 64 buckets (0.6107); beyond 256 the model overfits the rare values and gets *worse than the constant base rate* (0.6303): 0.6786 at 1,024. About five values per bucket would be 2,000 / 5 = 400 buckets, a reasonable first guess in either column and not the optimum of either. Sweep it.

**Do not use the hash bits as features.** It is tempting to feed the 64 bits of the hash to a model instead of a bucket id. Two unrelated values then share about half of their bits, so the model ties their predictions together for no reason in the data.

```python
names = [f"user{i}" for i in range(800)]
bits = np.array([hash_bits(v) for v in names])
rng_b = np.random.default_rng(1)
pairs = rng_b.integers(0, 800, (3000, 2)); pairs = pairs[pairs[:, 0] != pairs[:, 1]]
shared = (bits[pairs[:, 0]] == bits[pairs[:, 1]]).sum(axis=1)
print(f"bits shared by two unrelated values: mean {shared.mean():.1f} of 64, sd {shared.std():.1f}, range {shared.min()} to {shared.max()}")

rates = rng_b.beta(1, 4, 800)
rows = rng_b.integers(0, 800, 60000); y_b = (rng_b.random(60000) < rates[rows]).astype(int)
seen = rows < 400
lin = LogisticRegression(C=100, max_iter=500).fit(bits[rows[seen]], y_b[seen])
score_b = lin.decision_function(bits)
print(f"correlation of the model's score with each name's true rate: seen names {np.corrcoef(score_b[:400], rates[:400])[0, 1]:+.2f}, unseen names {np.corrcoef(score_b[400:], rates[400:])[0, 1]:+.2f}")
both = pairs[(pairs < 400).all(axis=1)]
sh = (bits[both[:, 0]] == bits[both[:, 1]]).sum(axis=1)
print(f"correlation of shared bits with |score difference|: {np.corrcoef(sh, np.abs(score_b[both[:, 0]] - score_b[both[:, 1]]))[0, 1]:+.2f}; "
      f"with |true rate difference|: {np.corrcoef(sh, np.abs(rates[both[:, 0]] - rates[both[:, 1]]))[0, 1]:+.2f}")
```

Expected output:

```text
bits shared by two unrelated values: mean 31.9 of 64, sd 3.9, range 19 to 44
correlation of the model's score with each name's true rate: seen names +0.38, unseen names +0.04
correlation of shared bits with |score difference|: -0.09; with |true rate difference|: +0.01
```

Two unrelated values share about 32 of 64 bits (sd 3.9), and in this data set pairs went from 19 to 44 shared bits, none of which means anything. A linear model on the bits can partly memorise the names it saw (correlation +0.38 with their true rates) and knows nothing about unseen names (+0.04). It also ties predictions together by shared bits: the more bits two names share, the closer their scores are (−0.09), even though shared bits say nothing about their true rates (+0.01). A bucket id has none of this accidental geometry.

**Fingerprint or cryptographic hash.** Both are deterministic: the same input gives the same output on every machine and in every run. (A hash that "changes between runs" is Python's salted built-in `hash`, or a hash with an explicit random seed.) A cryptographic hash (MD5 is broken for security, SHA-256 is not) is designed so that an adversary cannot find collisions or invert it, and pays for that in speed; for feature buckets you want a *fingerprint* hash that is fast and spreads values evenly, such as MurmurHash3 (scikit-learn uses it) or FarmHash.

```python
import hashlib, zlib
from sklearn.utils import murmurhash3_32

candidates = {"md5": lambda s: hashlib.md5(s.encode()).digest(), "sha256": lambda s: hashlib.sha256(s.encode()).digest(),
              "blake2b (8 bytes)": lambda s: hashlib.blake2b(s.encode(), digest_size=8).digest(),
              "crc32 (a checksum)": lambda s: zlib.crc32(s.encode()), "murmurhash3": lambda s: murmurhash3_32(s, seed=0)}

def bucket(f, s, n_buckets=1000):
    h = f(s)
    return (int.from_bytes(h, "big") if isinstance(h, bytes) else h) % n_buckets

for name, f in candidates.items():
    used = len({bucket(f, f"user{i}") for i in range(10_000)})
    print(f"{name:<20} same output for the same input: {f('user1') == f('user1')};  buckets of 1,000 used by 10,000 values: {used}")
```

Expected output:

```text
md5                  same output for the same input: True;  buckets of 1,000 used by 10,000 values: 1000
sha256               same output for the same input: True;  buckets of 1,000 used by 10,000 values: 1000
blake2b (8 bytes)    same output for the same input: True;  buckets of 1,000 used by 10,000 values: 1000
crc32 (a checksum)   same output for the same input: True;  buckets of 1,000 used by 10,000 values: 1000
murmurhash3          same output for the same input: True;  buckets of 1,000 used by 10,000 values: 999
```

Every one of them is deterministic: the output of the same input is the same every time, and for 10,000 values nearly all of 1,000 buckets are used (a fast, even spread is what a feature hash needs). They differ in speed, which this block does not time because timings vary with the machine: on the machine used to write this chapter, the cryptographic ones (SHA-256, BLAKE2b) took about 360 and 380 ns per short string, against about 120 ns for MurmurHash3 and about 110 ns for a plain CRC-32 checksum. A checksum is not a good feature hash (it is built to detect corruption, not to spread values evenly), so the usual choice is a fast fingerprint hash.

**Order of operations.** Hash functions in other languages and libraries often return a signed 64-bit integer, and the buckets come from `abs(h) % B`. The absolute value of the smallest signed integer does not exist: in 64-bit arithmetic `abs(−2⁶³)` wraps to itself and stays negative, and a negative index crashes or, worse, silently wraps. Take the modulo first, then the absolute value, and fix one convention for training and serving, because Python's modulo and C's differ for negative numbers. Python's own integers never overflow.

```python
wrapped, mod_first, python_int = int64_abs_demo()
print("np.abs(np.int64(-2**63)) =", wrapped, "(still negative)")
print("np.int64(-2**63) % 1000, then abs:", mod_first, "| Python abs(-2**63) % 1000:", python_int, "(a different bucket: fix one convention)")
```

Expected output:

```text
np.abs(np.int64(-2**63)) = -9223372036854775808 (still negative)
np.int64(-2**63) % 1000, then abs: 192 | Python abs(-2**63) % 1000: 808 (a different bucket: fix one convention)
```

`abs` of the smallest 64-bit integer is itself, and negative. Taking the modulo first gives 192; Python's `abs(-2**63) % 1000` gives 808. Neither is wrong, but they are different buckets, so whichever convention training used must be the one serving uses.

**Empty buckets.** Some buckets never receive a training row. With an L2 penalty their weight has nothing pushing it away from 0 and stays there, so a *new* value that hashes into such a bucket gets a neutral contribution, not a random one.

```python
vals_e, y_e = zipf_categories(300, 2000, seed=3)
B_e = 1000
Xe = np.zeros((len(vals_e), B_e)); Xe[np.arange(len(vals_e)), [stable_hash(v, B_e) for v in vals_e]] = 1
fit_e = LogisticRegression(C=1.0, max_iter=500).fit(Xe, y_e)
empty = np.flatnonzero(Xe.sum(axis=0) == 0)
print(f"{len(empty)} of {B_e} buckets received no training row; largest absolute weight among them: {np.abs(fit_e.coef_[0, empty]).max():.6f}")
```

Expected output:

```text
747 of 1000 buckets received no training row; largest absolute weight among them: 0.000000
```

747 of the 1,000 buckets never saw a training row, and their weights are exactly zero (to six decimals). A new value that lands in one of them gets a neutral contribution from the hashed feature, which is the safest possible default.

#### Embeddings: how many dimensions?

The fourth-root rule (vocabulary^(1/4)) is only a starting point. The dimension of an embedding is a hyperparameter: too small cannot hold the structure, large adds nothing or overfits. A factorization model is the cleanest place to see it: 300 users, 300 items, a true rating that is a dot product of two vectors of length 4, 15% of the entries observed with noise (sd 0.3), and a held-out set of other entries. The model is `user_embedding · item_embedding` with embedding size d; the fourth root of 300 is 4.2.

```python
from features_hashing_extra import fit_factorization

rng_mf = np.random.default_rng(0)
nu, ni, k_true = 300, 300, 4
Uf, Vf = rng_mf.normal(size=(nu, k_true)), rng_mf.normal(size=(ni, k_true))
Rf = Uf @ Vf.T / np.sqrt(k_true)
obs = rng_mf.random((nu, ni)) < 0.15
ui, ii = np.nonzero(obs); r_obs = Rf[ui, ii] + rng_mf.normal(0, 0.3, len(ui))
held = (rng_mf.random((nu, ni)) < 0.05) & ~obs
uh, ih = np.nonzero(held); r_held = Rf[uh, ih] + rng_mf.normal(0, 0.3, len(uh))
print(f"{len(ui)} observed entries, {len(uh)} held-out; noise variance 0.09 is the floor")
print("  d   held-out MSE, no weight decay   held-out MSE, weight decay 0.001")
for d in (1, 2, 4, 8, 16, 32, 64):
    row = []
    for wd in (0.0, 1e-3):
        net_mf = fit_factorization(ui, ii, r_obs, nu, ni, d, epochs=300, weight_decay=wd)
        with torch.no_grad():
            row.append(float(np.mean((net_mf(torch.tensor(uh), torch.tensor(ih)).numpy() - r_held) ** 2)))
    print(f"{d:>3}   {row[0]:29.3f}   {row[1]:33.3f}")
```

Expected output:

```text
13612 observed entries, 3770 held-out; noise variance 0.09 is the floor
  d   held-out MSE, no weight decay   held-out MSE, weight decay 0.001
  1                           0.846                               0.842
  2                           0.586                               0.603
  4                           0.107                               0.230
  8                           0.182                               0.230
 16                           0.452                               0.230
 32                           0.909                               0.230
 64                           1.401                               0.230
```

Without weight decay the held-out error is lowest at d = 4 (0.107, near the noise floor of 0.09), 0.182 at d = 8 and then climbs to 1.401 at d = 64 as the model memorises the observed entries. Below the true rank (d = 1 and 2) it underfits (0.846 and 0.586). With weight decay the curve is flat at 0.230 from d = 4 on, since the extra directions are pushed to zero.

Here the data have rank 4, so the sweep finds d = 4 and the rule of thumb happens to agree; with real data the sweep, on held-out data, is what decides. Without weight decay, a bigger d overfits more and more (the training error goes to zero). With a small weight decay the extra directions are shrunk away and the error stays flat for every d of 4 or more, at a cost: the penalty biases the fit (0.23 against 0.107 at d = 4).

#### Crosses: sparse and redundant crosses

Three things go wrong with a cross, all about *cells*.

**Few rows per cell.** A cross of day of week (7) by hour (24) has 168 cells. With 600 training rows there are about 3.6 rows per cell, and the one-hot cross is the per-cell average of very few noisy values. Embedding the cross id and reading it out through a *shared* linear layer to several outputs forces the 168 × 5 table of cell effects to be low-rank. Here the true table has rank 2 (two latent factors times five product loadings), and `Embedding(168, 2)` has 2 numbers per cell instead of 5.

```python
from features_hashing_extra import make_rank2_demand, one_hot_cross_estimate, fit_cross_embedding

cell_tr, y_tr, table = make_rank2_demand(600, seed=0)
cell_te, y_te, _ = make_rank2_demand(20000, seed=1)
print(f"{600 / 168:.1f} training rows per cell; cells with no training row: {168 - len(set(cell_tr.tolist()))}")
mse_truth = lambda p: np.mean((p - table[cell_te]) ** 2)
print(f"one-hot cross (per-cell mean)            error vs the true cell effects {mse_truth(one_hot_cross_estimate(cell_tr, y_tr)[cell_te]):.3f}")
print(f"one-hot cross, shrunk by 1 pseudo-row    error vs the true cell effects {mse_truth(one_hot_cross_estimate(cell_tr, y_tr, ridge=1.0)[cell_te]):.3f}")
for d in (1, 2, 4):
    net_c = fit_cross_embedding(cell_tr, y_tr, d)
    with torch.no_grad():
        print(f"Embedding(168, {d}) + shared readout       error vs the true cell effects {mse_truth(net_c(torch.tensor(cell_te)).numpy()):.3f}")
```

Expected output:

```text
3.6 training rows per cell; cells with no training row: 6
one-hot cross (per-cell mean)            error vs the true cell effects 0.401
one-hot cross, shrunk by 1 pseudo-row    error vs the true cell effects 0.282
Embedding(168, 1) + shared readout       error vs the true cell effects 0.243
Embedding(168, 2) + shared readout       error vs the true cell effects 0.190
Embedding(168, 4) + shared readout       error vs the true cell effects 0.330
```

With 3.6 rows per cell and 6 empty cells, the per-cell mean has an error of 0.401 against the true cell effects; shrinking each cell toward 0 with one pseudo-row cuts it to 0.282. The shared-readout embedding of size 2, which matches the rank of the truth, does better still (0.190). Size 1 underfits (0.243) and size 4 is a little worse than 2 (0.330) because 4 numbers per cell are more than 600 noisy rows can fix.

The embedding of the cross beats the one-hot cross (0.190 against 0.401) because it shares strength *across outputs* through the low-rank readout, and it needs the right size: d = 1 cannot represent two factors and d = 4 has more freedom than 600 rows can pin down. Note what is *not* the reason. For a single scalar output and a linear readout, an embedding of a cross is equivalent to the one-hot cross (each cell can be given any value), so there is no gain; the gain comes from the structure shared across several outputs, or from a nonlinear readout that also sees other features.

**A fine grid memorises.** Cross latitude with longitude on a 40 × 40 grid: 1,600 cells with about 10 training rows each. The synthetic truth: 8 hotspot cells raise the event rate to 0.8, the other cells have 0.05. We fit the one-hot cross with three penalties and look at held-out log-loss and the number of non-zero cell weights.

```python
rng_g = np.random.default_rng(0)
cell_rate = np.full(1600, 0.05); hot = rng_g.choice(1600, 8, replace=False); cell_rate[hot] = 0.8
c_tr, c_te = rng_g.integers(0, 1600, 16000), rng_g.integers(0, 1600, 20000)
yg_tr, yg_te = (rng_g.random(16000) < cell_rate[c_tr]).astype(int), (rng_g.random(20000) < cell_rate[c_te]).astype(int)
Xg_tr = np.zeros((16000, 1600)); Xg_tr[np.arange(16000), c_tr] = 1
Xg_te = np.zeros((20000, 1600)); Xg_te[np.arange(20000), c_te] = 1
print(f"{16000 / 1600:.1f} rows per cell; log-loss of the constant base rate {log_loss(yg_te, np.full(20000, yg_tr.mean())):.4f}")
print("penalty        held-out log-loss  non-zero cell weights  hotspots with a non-zero weight")
for name, kw in [("none", dict(penalty=None)), ("L2, C = 0.3", dict(C=0.3)), ("L1, C = 0.3", dict(C=0.3, penalty="l1", solver="liblinear"))]:
    m_g = LogisticRegression(max_iter=2000, **kw).fit(Xg_tr, yg_tr)
    p_g = m_g.predict_proba(Xg_te)[:, 1]
    nz = np.abs(m_g.coef_[0]) > 1e-6
    print(f"{name:<13}  {log_loss(yg_te, p_g):17.4f}  {int(nz.sum()):>21}  {int(nz[hot].sum()):>31}")
```

Expected output:

```text
10.0 rows per cell; log-loss of the constant base rate 0.2068
penalty        held-out log-loss  non-zero cell weights  hotspots with a non-zero weight
none                      0.3341                   1600                                8
L2, C = 0.3               0.2003                   1600                                8
L1, C = 0.3               0.1972                      9                                8
```

With no penalty, the model memorises the cells and its held-out log-loss (0.334) is far worse than the constant base rate (0.2068). L2 repairs most of it (0.2003). L1 gives the best loss (0.1972) and keeps only 9 of the 1,600 cell weights non-zero, including all 8 true hotspots: it is a feature selector as well as a penalty. The count of non-zero weights is the quick way to see how sparse the useful part of the cross is.

**Correlated features leave empty cells.** Crossing two features that move together fills only a thin band of the grid.

```python
rng_c = np.random.default_rng(0)
height = rng_c.normal(size=5000)
weight = 0.9 * height + np.sqrt(1 - 0.81) * rng_c.normal(size=5000)
edges = np.linspace(-3, 3, 21)[1:-1]
cells = np.digitize(height, edges) * 20 + np.digitize(weight, edges)
print(f"correlation {np.corrcoef(height, weight)[0, 1]:.2f}: {len(set(cells.tolist()))} of 400 cells are non-empty with 5000 rows")
```

Expected output:

```text
correlation 0.90: 162 of 400 cells are non-empty with 5000 rows
```

With a correlation of 0.9, only 162 of the 400 cells are ever occupied by 5,000 rows, and the occupied cells lie along the diagonal.

The empty cells cost columns and, in a one-hot cross, weights that never train; the cells that *are* filled sit along the diagonal, where the cross tells the model little that either feature did not. Cross features that vary independently, or use a hashed cross ([`hashed_cross`](../../15-system-design/15-ml-design-patterns/src/mlpat_representation.py)) to fix the size.

### Step 5: coding factor variables

Step 2 used one-hot columns, which is the idea behind every coding. A regression with a factor (a categorical column) and an intercept cannot use all k indicator columns, since they add up to the intercept column; it uses k − 1 columns, and *which* k − 1, with which values, is the **coding**. The fitted values never depend on the coding, but the coefficients, and what they mean, do.

- **Reference (treatment) coding** keeps an indicator for every level except a chosen *baseline*. The intercept is the baseline's mean and each coefficient is the difference between that level and the baseline. Changing the baseline changes the coefficients and their p-values, not the predictions.
- **Deviation (sum) coding** compares each level with the *average of the level means*. A level's column is +1 for that level, −1 for the last level and 0 otherwise; the intercept is the average of the level means, each coefficient is a level's deviation from it, and the last level's deviation is minus the sum of the others.
- **Polynomial contrasts** are for *ordered* levels: columns for a linear, quadratic, cubic ... trend across the levels, orthonormal to each other. They answer "is there a trend, and how curved?" and again give the same fitted values as dummies.

In formulas, statsmodels (through patsy) spells them `C(x, Treatment("b"))`, `C(x, Sum)` and `C(x, Poly)`; a pandas categorical column is treatment-coded with its first category as the baseline.

```python
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from factor_coding import consolidate_levels, poly_coding, poly_contrasts, sum_coding, treatment_coding

rng_f = np.random.default_rng(0)
plan = rng_f.choice(["basic", "plus", "pro", "team"], 400, p=[0.4, 0.3, 0.2, 0.1])
usage = np.array([{"basic": 10.0, "plus": 12.0, "pro": 15.0, "team": 9.0}[p_] for p_ in plan]) + rng_f.normal(0, 1, 400)
level_means = pd.Series(usage).groupby(plan).mean()
fmt = lambda keys, vals: {k: round(float(v), 3) for k, v in zip(keys, vals)}
print("group means:", level_means.round(3).to_dict())

Xt, others = treatment_coding(plan, baseline="basic")
bt = np.linalg.lstsq(Xt, usage, rcond=None)[0]
print("treatment (baseline basic): intercept", round(bt[0], 3), fmt(others, bt[1:]))
print("   level mean minus basic mean:", (level_means[others] - level_means["basic"]).round(3).to_dict())
Xt2, others2 = treatment_coding(plan, baseline="pro")
bt2 = np.linalg.lstsq(Xt2, usage, rcond=None)[0]
print("treatment (baseline pro)  : intercept", round(bt2[0], 3), fmt(others2, bt2[1:]))
Xs, lev_s = sum_coding(plan)
bs = np.linalg.lstsq(Xs, usage, rcond=None)[0]
print("sum coding: intercept", round(bs[0], 3), "(mean of the level means:", round(level_means.mean(), 3), ")", fmt(lev_s, bs[1:]))
same = np.allclose(Xt @ bt, Xt2 @ bt2) and np.allclose(Xt @ bt, Xs @ bs)
print("fitted values identical under all three codings:", same)

plan_cat = pd.Categorical(plan, categories=["basic", "plus", "pro", "team"])    # the first category is the baseline
ref = smf.ols("usage ~ plan", pd.DataFrame({"usage": usage, "plan": plan_cat})).fit()
print("statsmodels treatment coefficients:", ref.params.round(3).values.tolist())

print("polynomial contrasts for 4 ordered levels (columns: linear, quadratic, cubic):")
print(np.round(poly_contrasts(4), 3))
```

Expected output:

```text
group means: {'basic': 10.018, 'plus': 11.973, 'pro': 14.965, 'team': 9.049}
treatment (baseline basic): intercept 10.018 {'plus': 1.955, 'pro': 4.947, 'team': -0.969}
   level mean minus basic mean: {'plus': 1.955, 'pro': 4.947, 'team': -0.969}
treatment (baseline pro)  : intercept 14.965 {'basic': -4.947, 'plus': -2.992, 'team': -5.916}
sum coding: intercept 11.501 (mean of the level means: 11.501 ) {'basic': -1.483, 'plus': 0.472, 'pro': 3.464}
fitted values identical under all three codings: True
statsmodels treatment coefficients: [10.018, 1.955, 4.947, -0.969]
polynomial contrasts for 4 ordered levels (columns: linear, quadratic, cubic):
[[-0.671  0.5   -0.224]
 [-0.224 -0.5    0.671]
 [ 0.224 -0.5   -0.671]
 [ 0.671  0.5    0.224]]
```

The sum-coding intercept is the average of the four level means (11.501 here), not the overall mean of the 400 rows, because the rows are unevenly spread over the plans.

**Ordered factors.** For levels with a natural order (low < medium < high) you have two simple choices. *Ordinal encoding* replaces the level by its rank (`OrdinalEncoder(categories=[order])`, so the codes follow the order you give rather than the alphabet), which assumes equal steps and costs one column. *Dummies* cost k − 1 columns and allow any shape. When the effect is roughly monotone and you have few rows, the single numeric column estimates its slope with much less noise than k − 1 separate level effects. When the pattern is not monotone, dummies or polynomial contrasts win.

```python
levels5 = ["very low", "low", "medium", "high", "very high"]
rank5 = rng_f.integers(0, 5, 40)                              # only 40 rows
y_ord = 3.0 + 0.8 * rank5 + rng_f.normal(0, 1.5, 40)          # a monotone, roughly linear effect
codes = OrdinalEncoder(categories=[levels5]).fit_transform(np.array(levels5)[rank5].reshape(-1, 1)).ravel()
print("ordinal codes of the first rows:", codes[:6].astype(int).tolist(), "<-", np.array(levels5)[rank5][:6].tolist())

X_num = np.column_stack([np.ones(40), codes])
X_dum = treatment_coding(codes.astype(int))[0]
folds = KFold(10, shuffle=True, random_state=0)
def loo_rmse(X):
    pred = np.empty(40)
    for tr, te in folds.split(X):
        pred[te] = X[te] @ np.linalg.lstsq(X[tr], y_ord[tr], rcond=None)[0]
    return float(np.sqrt(np.mean((y_ord - pred) ** 2)))
print(f"10-fold CV RMSE with one numeric column: {loo_rmse(X_num):.3f};  with 4 dummy columns: {loo_rmse(X_dum):.3f}")
```

Expected output:

```text
ordinal codes of the first rows: [4, 4, 0, 0, 4, 1] <- ['very high', 'very high', 'very low', 'very low', 'very high', 'low']
10-fold CV RMSE with one numeric column: 1.201;  with 4 dummy columns: 1.314
```

**Factors with many levels.** A column such as a postcode may have hundreds of levels with few rows each; dummies overfit, and dropping it loses real signal. One practical consolidation: fit a model *without* the factor, take its residuals, compute the median residual of each level, rank the levels by it and cut the ranking into a handful of groups (here five). Use the group as the factor. It must be done *inside each cross-validation training fold*, because the residuals use the outcome ([5.5 Step 3](#step-3-target-encoding-and-why-cross-fitting-matters) explains the same leakage for target encoding).

```python
rng_z = np.random.default_rng(0)
n_z, n_levels = 1500, 60
zipc = rng_z.integers(0, n_levels, n_z)
effect = rng_z.normal(0, 1.0, n_levels)                          # a real effect per postcode
zx1, zx2 = rng_z.normal(size=n_z), rng_z.normal(size=n_z)
zy = 2 + 1.0 * zx1 - 0.5 * zx2 + effect[zipc] + rng_z.normal(0, 1, n_z)
zdf = pd.DataFrame({"x1": zx1, "x2": zx2, "zip": zipc, "y": zy})

def cv_rmse(kind):
    sq = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(zdf):
        a, b = zdf.iloc[tr], zdf.iloc[te]
        base = LinearRegression().fit(a[["x1", "x2"]], a["y"])
        if kind == "drop the factor":
            pred = base.predict(b[["x1", "x2"]])
        else:
            if kind == "5 groups by median residual":
                grp = consolidate_levels(a["zip"], a["y"] - base.predict(a[["x1", "x2"]]), 5)
                map_ = lambda d: d["zip"].map(grp).fillna(2).astype(int).to_frame()
            else:
                map_ = lambda d: d[["zip"]]
            enc = OneHotEncoder(handle_unknown="ignore").fit(map_(a))
            M = lambda d: np.hstack([d[["x1", "x2"]].to_numpy(), enc.transform(map_(d)).toarray()])
            pred = LinearRegression().fit(M(a), a["y"]).predict(M(b))
        sq.append(np.mean((b["y"] - pred) ** 2))
    return float(np.sqrt(np.mean(sq)))

for kind in ["drop the factor", "5 groups by median residual", "all 60 levels as dummies"]:
    print(f"{kind:<30} CV RMSE {cv_rmse(kind):.3f}")
grp_all = consolidate_levels(zdf["zip"], zdf["y"] - LinearRegression().fit(zdf[["x1", "x2"]], zdf["y"]).predict(zdf[["x1", "x2"]]), 5)
print("levels per group:", np.bincount(list(grp_all.values())).tolist())
```

Expected output:

```text
drop the factor                CV RMSE 1.448
5 groups by median residual    CV RMSE 1.088
all 60 levels as dummies       CV RMSE 1.029
levels per group: [12, 12, 12, 12, 12]
```

Five groups recover most of the gain of the 60 dummies at a twelfth of the columns. Compare with target encoding (Step 3), which also compresses a factor into one number: grouping keeps a categorical output a linear model can use as separate effects, while target encoding keeps a single numeric column and needs cross-fitting.

### Step 6: ratios, bins, similarity, and a transformed target

Four more numeric moves, each on a small synthetic table where we know why it helps.

**Ratios.** Sometimes the quantity that matters is a per-unit value, which a linear model cannot form from two raw columns (it can add and scale them, not divide them). In the city-blocks table the price depends on rooms per household. Neither count alone has the information; their ratio does:

```python
from features_scratch import make_blocks
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

blocks = make_blocks()
blocks["rooms_per_household"] = blocks["total_rooms"] / blocks["households"]
print(blocks.corr()["price"].drop("price").round(3).to_dict())

cv5 = KFold(5, shuffle=True, random_state=0)
for cols in (["households", "total_rooms"], ["households", "total_rooms", "rooms_per_household"]):
    r2 = cross_val_score(LinearRegression(), blocks[cols], blocks["price"], cv=cv5).mean()
    print(f"{len(cols)} features R2 = {r2:.3f}")
```

Expected output:

```text
{'households': 0.018, 'total_rooms': 0.45, 'rooms_per_household': 0.902}
2 features R2 = 0.638
3 features R2 = 0.811
```

Check the correlation before you trust a ratio: in the rental data, area per room has a correlation of only about -0.05 with log rent, so there it would be wasted effort.

**Bucketizing.** When the effect of a feature is not monotone, a single slope cannot follow it. Quantile bins (each bin holds the same number of rows) plus one-hot give every bin its own level, so a linear model draws a staircase. Our building-age table has two peaks of rent, for new and for historic buildings:

```python
from features_scratch import make_building_ages, rbf_similarity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer

bld = make_building_ages()
age, idx = bld[["age"]], bld["rent_index"]
r2 = lambda model, X: cross_val_score(model, X, idx, cv=cv5).mean()
print(f"raw age, one slope      R2 = {r2(LinearRegression(), age):.3f}")
for nb in (4, 8, 12):
    binned = make_pipeline(KBinsDiscretizer(nb, encode="onehot", strategy="quantile"), LinearRegression())
    print(f"{nb:2d} quantile bins, one-hot R2 = {r2(binned, age):.3f}")
```

Expected output:

```text
raw age, one slope      R2 = 0.008
 4 quantile bins, one-hot R2 = 0.002
 8 quantile bins, one-hot R2 = 0.442
12 quantile bins, one-hot R2 = 0.646
```

Few bins smooth away both peaks (4 bins cannot separate them). More bins follow the curve, at the cost of more columns and noisier levels.

**RBF similarity.** Instead of cutting the axis, measure how close a value is to a chosen centre m with a Gaussian bump, exp(-γ (x - m)²). With m at the two modes of the age feature, two columns capture "near new" and "near historic". The scratch function matches scikit-learn's kernel:

```python
from sklearn.metrics.pairwise import rbf_kernel

gamma = 1 / (2 * 10**2)                      # bump width about 10 years
F = rbf_similarity(bld["age"], [8, 70], gamma)
print("scratch equals rbf_kernel:", np.allclose(F, rbf_kernel(age, [[8], [70]], gamma=gamma), atol=1e-12))
print(f"two RBF columns          R2 = {r2(LinearRegression(), F):.3f}")
```

Expected output:

```text
scratch equals rbf_kernel: True
two RBF columns          R2 = 0.651
```

Two well-placed columns match what twelve bins gave. The price is that you must choose the centres and the width (γ); a clustering step can choose centres for you, as Step 7 does.

**A transformed target, with its inverse.** Rent is skewed and errors are multiplicative, so we fit on log(rent) and map predictions back with exp. `TransformedTargetRegressor` does exactly this bookkeeping:

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge

rent = df["rent"].to_numpy(float)
Xd = df[["area", "rooms", "balcony"]].to_numpy(float)
ttr = TransformedTargetRegressor(Ridge(alpha=1.0), func=np.log, inverse_func=np.exp)
ttr.fit(Xd[is_train], rent[is_train])
manual = np.exp(Ridge(alpha=1.0).fit(Xd[is_train], np.log(rent[is_train])).predict(Xd[~is_train]))
print("wrapper equals manual log/exp:", np.allclose(ttr.predict(Xd[~is_train]), manual, atol=1e-12))
print(f"mean test rent {rent[~is_train].mean():.1f}, mean of exp(predictions) {manual.mean():.1f}")
```

Expected output:

```text
wrapper equals manual log/exp: True
mean test rent 601.1, mean of exp(predictions) 589.0
```

The two routes agree. Notice the second line: exp of the predicted log is below the average rent. A model of log(y) estimates the mean of log(y), and exp(mean of log y) is the geometric mean, which for a skewed positive variable is closer to the median than the mean (Jensen's inequality: exp is convex, so exp(E[z]) <= E[exp(z)]). If you need the mean of rent, multiply by a smearing factor, the average of exp(residual) on the training rows (Duan 1983), or fit a model that predicts the mean directly.

### Step 7: write your own scikit-learn transformer

Real feature steps belong in a pipeline, and a pipeline accepts any object that follows the estimator contract. The rules are few, and every one has a reason:

- `__init__` only stores its arguments, unchanged and under the same names. Nothing is computed there, so `clone` and `set_params` (which `GridSearchCV` uses to try values) can rebuild the object from its parameters alone.
- `fit` learns from the training data, stores what it learned in attributes that end in an underscore (`mean_`, `kmeans_`), and returns `self`. The trailing underscore marks "exists only after fit".
- `transform` first calls `check_is_fitted`, so an unfitted object fails with a clear error, then applies the stored attributes to any rows.
- `get_feature_names_out` names the output columns, so a `ColumnTransformer` can report them.
- Inheriting `BaseEstimator` supplies `get_params` and `set_params` (read from the `__init__` signature); inheriting `TransformerMixin` supplies `fit_transform`.

The smallest transformer that obeys all of this centers columns. It passes scikit-learn's own conformance checker:

```python
import warnings
from sklearn.base import clone
from sklearn.utils.estimator_checks import check_estimator
from cluster_similarity import CenterShift, ClusterSimilarity, make_geo_rents

with warnings.catch_warnings():
    warnings.simplefilter("ignore")               # the checker skips array-API tests unless enabled
    check_estimator(CenterShift())
    check_estimator(ClusterSimilarity(n_clusters=3, random_state=0))
print("check_estimator passed for CenterShift and ClusterSimilarity")

cs = ClusterSimilarity(n_clusters=4, gamma=0.5, random_state=0)
print(clone(cs).get_params())
print(cs.fit(np.random.default_rng(0).uniform(0, 10, (50, 2))).get_feature_names_out())
```

Expected output:

```text
check_estimator passed for CenterShift and ClusterSimilarity
{'gamma': 0.5, 'n_clusters': 4, 'random_state': 0}
['cluster_0_similarity' 'cluster_1_similarity' 'cluster_2_similarity'
 'cluster_3_similarity']
```

`ClusterSimilarity` is a transformer that is useful: it runs k-means on location columns and replaces each point by its RBF similarity to every cluster centre. The listings now have coordinates, with three hot spots where rent is high. We want to know whether the number of clusters and the width matter, so we tune them with `GridSearchCV` through the pipeline's parameter names (step name, double underscore, parameter name). `make_column_selector` picks the location columns by name pattern instead of a fixed list:

```python
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import FunctionTransformer, StandardScaler

geo = make_geo_rents()
y_geo = np.log(geo["rent"])
features = ColumnTransformer([
    ("where", ClusterSimilarity(n_clusters=8, gamma=0.5, random_state=0), make_column_selector(pattern="^(?:lat|lon)$")),
    ("size", make_pipeline(FunctionTransformer(np.log), StandardScaler()), ["area"]),
])
model = make_pipeline(features, Ridge(alpha=1.0))

raw = make_pipeline(ColumnTransformer([("all", StandardScaler(), ["lat", "lon", "area"])]), Ridge(alpha=1.0))
print(f"raw lat, lon, area       R2 = {cross_val_score(raw, geo, y_geo, cv=cv5).mean():.3f}")

grid = GridSearchCV(model, {"columntransformer__where__n_clusters": [2, 4, 8, 12, 16],
                            "columntransformer__where__gamma": [0.1, 0.5, 1.0]}, cv=cv5)
grid.fit(geo, y_geo)
print("best:", grid.best_params_)
print(f"cluster similarity (tuned) R2 = {grid.best_score_:.3f}")
```

Expected output:

```text
raw lat, lon, area       R2 = 0.720
best: {'columntransformer__where__gamma': 0.5, 'columntransformer__where__n_clusters': 8}
cluster similarity (tuned) R2 = 0.905
```

A linear model on raw coordinates cannot draw three bumps, because a plane has one slope. Cluster similarities turn the map into a handful of "near hot spot k" columns, and the grid search finds that about as many clusters as there are real structures (here more than three, because a bump is wide and k-means splits it) work best. Because the transformer is part of the pipeline, each cross-validation fold refits the clustering on its own training rows, so the leak rule of Step 1 still holds.

### Step 8: scaling choices, power transforms and list-valued columns

Step 1 standardized columns. This step asks *why*, *which scaling* suits which column, how to straighten a skewed column, and what to do with cells that hold a list. The code is in [`src/features_scaling_extra.py`](src/features_scaling_extra.py).

#### Why scaling speeds up training

Gradient descent on a least-squares loss can use a step of at most `1 / L`, where L is the largest eigenvalue of XᵀX/n. How fast it then converges depends on the **condition number** of XᵀX/n, the ratio of its largest to its smallest eigenvalue ([2.15 Gradient descent](../../02-math-foundations/15-gradient-descent/README.md) and [2.7 Eigenvalues](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)): a long, thin valley makes the iterates zigzag. Two features on very different scales make exactly such a valley. Below, one feature has a spread of 1 and the other of 1,000, and the target is built from both.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from features_scaling_extra import condition_number, gd_iterations, make_two_scale, ridge_shrinkage

X_sc, y_sc = make_two_scale()
X_std = StandardScaler().fit_transform(X_sc)
for name, X_ in [("raw", X_sc), ("standardized", X_std)]:
    steps_ = gd_iterations(X_, y_sc, max_iter=100_000)
    steps_txt = "not reached in 100,000" if steps_ >= 100_000 else f"{steps_:,}"
    print(f"{name:<13} condition number {condition_number(X_):>12,.1f}   steps to get within 0.1% of the best loss: {steps_txt}")
print("ridge (alpha = 500) coefficient as a share of the least-squares one, raw:         ", np.round(ridge_shrinkage(X_sc, y_sc, 500.0), 3))
print("ridge (alpha = 500) coefficient as a share of the least-squares one, standardized:", np.round(ridge_shrinkage(X_std, y_sc, 500.0), 3))
```

Expected output:

```text
raw           condition number    902,552.2   steps to get within 0.1% of the best loss: not reached in 100,000
standardized  condition number          1.0   steps to get within 0.1% of the best loss: 2
ridge (alpha = 500) coefficient as a share of the least-squares one, raw:          [0.507 1.002]
ridge (alpha = 500) coefficient as a share of the least-squares one, standardized: [0.502 0.501]
```

The raw columns give a condition number of about 900,000, and gradient descent at the largest stable step has not reached the best loss after 100,000 steps; after standardizing, the condition number is 1.0 (the two features are unrelated, so the loss surface is a round bowl) and 2 steps are enough, more than 50,000 times fewer. The ridge lines show a second reason to scale. The penalty acts on the *size* of a coefficient, which depends on the units: the 1,000-scale feature has a tiny coefficient (0.003), so the penalty barely touches it (it keeps 100.2% of its least-squares value) while the unit-scale feature is cut to 50.7%. After standardizing, both shrink alike (50.2% and 50.1%).

#### Clipping, winsorizing and the choice of scaling

Four common maps send a column to a range around [-1, 1]. **Min-max** uses the training minimum and maximum. **Clip-scale** takes the range from *domain knowledge* (an order cannot be negative or above a sensible cap), maps it linearly to [-1, 1], and clips what falls outside. **Winsorizing** clips to training quantiles (here the 1st and 99th percentile, learned on the training rows only and applied unchanged to anything else) and then rescales. The **z-score** subtracts the mean and divides by the standard deviation. The column below is right-skewed, with five extreme but *valid* values (large orders): they should be kept and capped, not deleted (deleting valid rows is a decision for [5.2](../02-data-cleaning/README.md)).

```python
from features_scaling_extra import Winsorizer, clip_scale, make_skewed_column

col = make_skewed_column()
w = Winsorizer(0.01, 0.99).fit(col[:, None])
lo_q, hi_q = w.lo_[0], w.hi_[0]
maps = {"min-max": 2 * (col - col.min()) / (col.max() - col.min()) - 1,
        "clip-scale (domain 0 to 200)": clip_scale(col, 0.0, 200.0),
        "winsorize 1% / 99%, then rescale": 2 * (w.transform(col[:, None])[:, 0] - lo_q) / (hi_q - lo_q) - 1,
        "z-score": (col - col.mean()) / col.std()}
print(f"{'map':<34}{'largest |value|':>16}{'central 90% spread':>20}")
for name, z_ in maps.items():
    lo90, hi90 = np.quantile(z_, [0.05, 0.95])
    print(f"{name:<34}{np.abs(z_).max():>16.2f}{hi90 - lo90:>20.3f}")
print("winsorized values equal np.clip at the training quantiles:", bool(np.array_equal(w.transform(col[:, None])[:, 0], np.clip(col, lo_q, hi_q))))
```

Expected output:

```text
map                                largest |value|  central 90% spread
min-max                                       1.00               0.016
clip-scale (domain 0 to 200)                  1.00               0.467
winsorize 1% / 99%, then rescale              1.00               1.228
z-score                                      53.75               0.420
winsorized values equal np.clip at the training quantiles: True
```

Min-max lets the five largest values set the range, so the central 90% of the rows occupy 0.016 of a total width of 2: the column is effectively constant. The z-score does a little better (0.42) but sends the largest order to 53.8 standard deviations, which will dominate any squared-error fit. Clip-scale with a domain of 0 to 200 keeps every value in [-1, 1] and spends 0.47 of the width on the central 90%. Winsorizing at the 1st and 99th percentiles spends 1.23, because the range now follows the bulk of the data; it is also the only one of the four that needs no domain knowledge. The extreme values are capped, not deleted.

Which to use: **min-max** suits a column that is close to uniform on a known range and has no outliers (pixels, percentages); **z-score** suits a bell-shaped column; **clip-scale** is right when you *know* the valid range, and keeps a stable meaning in production; **winsorizing** is the general-purpose cure when the range is unknown and a few extreme values are real. Whatever you choose, every constant is learned on the training rows.

#### Power transforms and histogram equalization

When a column is skewed, a line cannot fit its relationship to the target. **Box-Cox** raises a positive value to a power λ, `(x^λ − 1) / λ` (the log when λ = 0), choosing λ so that the result looks as normal as possible: maximize over λ the log-likelihood of a normal model for the transformed data, `−(n/2) · log(variance) + (λ − 1) · Σ log x`. The second term is the Jacobian of the transform, and without it the variance alone would always prefer shrinking the data. **Yeo-Johnson** extends the idea to zero and negative values. **Histogram equalization** replaces each value by its **empirical CDF**: the share of training values at or below it, which is uniform on [0, 1] by construction. The usual sequence of tries is: raw, then log, then a power transform, then equalization; stop at the first that is good enough, because each step discards more of the original distances.

```python
from scipy import stats
from sklearn.preprocessing import PowerTransformer, QuantileTransformer
from features_scaling_extra import boxcox_lambda, ecdf_transform, ks_to_uniform

lam = boxcox_lambda(col)
print(f"Box-Cox lambda by grid search {lam:.2f}; scipy.stats.boxcox {stats.boxcox(col)[1]:.2f}; PowerTransformer {PowerTransformer('box-cox', standardize=False).fit(col[:, None]).lambdas_[0]:.2f}")

skew = lambda a: float(((a - a.mean()) ** 3).mean() / a.std() ** 3)
rng_pt = np.random.default_rng(0)
zeros_neg = np.r_[np.zeros(1500), rng_pt.exponential(2.0, 2500)] - 0.5 * (rng_pt.random(4000) < 0.2)
print(f"data with zeros and negatives: skewness {skew(zeros_neg):.2f} -> {skew(PowerTransformer('yeo-johnson').fit_transform(zeros_neg[:, None])[:, 0]):.2f} after Yeo-Johnson")

u = ecdf_transform(col, col)
q = QuantileTransformer(n_quantiles=1000).fit_transform(col[:, None])[:, 0]
print(f"empirical CDF: KS distance to uniform {ks_to_uniform(u):.4f}; largest difference from QuantileTransformer {np.abs(u - q).max():.4f}")
tied = np.r_[np.zeros(2000), np.exp(np.random.default_rng(0).normal(size=3000))]
print(f"with 40% of the values tied at zero: KS distance to uniform {ks_to_uniform(ecdf_transform(tied, tied)):.2f}")
```

Expected output:

```text
Box-Cox lambda by grid search -0.14; scipy.stats.boxcox -0.14; PowerTransformer -0.14
data with zeros and negatives: skewness 2.40 -> 0.08 after Yeo-Johnson
empirical CDF: KS distance to uniform 0.0002; largest difference from QuantileTransformer 0.0007
with 40% of the values tied at zero: KS distance to uniform 0.40
```

Three routes give the same λ = −0.14, a power close to the log (λ = 0), as expected for lognormal data, and the from-scratch grid search agrees with scipy within the grid step. Yeo-Johnson takes a column with zeros and negative values from skewness 2.40 to 0.08, where Box-Cox would refuse the input. The empirical CDF is uniform to 0.0002 in KS distance and matches scikit-learn's `QuantileTransformer` to 0.0007, which interpolates between 1,000 stored quantiles. Heavy ties break uniformity: with 40% of the values equal to zero, all of them land at the same output (0.4), so the KS distance is 0.40, the size of the tie.

The effect on a model: income is lognormal and a small share of its rows hold a unit glitch (recorded 1,000 times too large; the glitch rate is 1%, which gave 15 of the 3,000 rows here). Spend depends on `log(income)`.

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from features_scaling_extra import make_skewed_task

sk = make_skewed_task()
X_sk, y_sk = sk[["income"]].to_numpy(), sk["y"].to_numpy()
cv_sk = KFold(5, shuffle=True, random_state=0)
variants = {
    "standardize": make_pipeline(StandardScaler(), Ridge(1.0)),
    "clip, then standardize": make_pipeline(Winsorizer(0.01, 0.99), StandardScaler(), Ridge(1.0)),
    "log, then standardize": make_pipeline(FunctionTransformer(np.log), StandardScaler(), Ridge(1.0)),
    "clip, log, standardize": make_pipeline(Winsorizer(0.01, 0.99), FunctionTransformer(np.log), StandardScaler(), Ridge(1.0)),
    "Box-Cox": make_pipeline(PowerTransformer("box-cox"), Ridge(1.0)),
    "Yeo-Johnson": make_pipeline(PowerTransformer("yeo-johnson"), Ridge(1.0)),
    "quantile to normal": make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal"), Ridge(1.0)),
}
print(f"income skewness {skew(X_sk[:, 0]):.1f}")
for name, model in variants.items():
    print(f"{name:<26} CV R2 = {cross_val_score(model, X_sk, y_sk, cv=cv_sk).mean():+.3f}")
```

Expected output:

```text
income skewness 32.7
standardize                CV R2 = -0.001
clip, then standardize     CV R2 = +0.576
log, then standardize      CV R2 = +0.590
clip, log, standardize     CV R2 = +0.806
Box-Cox                    CV R2 = +0.736
Yeo-Johnson                CV R2 = +0.736
quantile to normal         CV R2 = +0.801
```

Standardizing the raw column learns nothing (R² 0), because 15 glitch rows set the SD and every ordinary income lands within a hair of the mean. Clipping fixes the scale but leaves the relationship curved (0.58). A plain log fixes the curve but not the glitches, which are still far out on the log scale (0.59). Clipping *and then* taking the log does both and reaches 0.81, close to the best any model could do here, because the noise in the target caps R² at about 0.85. The power transforms find their own exponent and do well without being told the true form (0.74; Box-Cox and Yeo-Johnson agree because income is positive). The quantile transform ignores the distances entirely, so it is immune to the glitches (0.80). When you know the mechanism (a log relationship plus a unit glitch), model it; when you do not, a rank-based transform is the safe default, at the cost of throwing away how far apart two values are.

#### List-valued columns

A cell that holds a *list* (readings from a sensor, tags on a post, items in a basket) has to be reduced to numbers of fixed length. For a list of **numbers** the options are **bulk statistics** (count, mean, median, min, max), **percentiles**, and the **last n values** (padded when the list is shorter, with the most recent value last). For a list of **categories** they are a **count** per vocabulary item, a **multi-hot** 0/1 vector (which items are present), and the **relative frequency** (the count divided by the list length). A list with a single item gives exactly a one-hot vector. Fix the vocabulary on the training rows; items never seen in training are ignored rather than crashing the pipeline.

```python
from sklearn.preprocessing import MultiLabelBinarizer
from features_scaling_extra import bulk_stats, count_encode, last_n, multi_hot, percentile_features, relative_frequency

readings = [[1.0, 2.0, 6.0], [], [5.0]]
print("count, mean, median, min, max:\n", np.round(bulk_stats(readings), 2))
print("10th, 50th, 90th percentile:\n", np.round(percentile_features(readings), 2))
print("last 4 readings, padded:", last_n([3.0, 1.0, 4.0], 4).tolist(), "and", last_n([1, 2, 3, 4, 5, 6], 4).tolist())

vocab_l = ["a", "b", "c"]
lists_l = [["a", "b", "a"], ["c"], [], ["b", "z"]]
print("counts:\n", count_encode(lists_l, vocab_l))
print("relative frequency:\n", np.round(relative_frequency(lists_l, vocab_l), 2))
print("multi-hot equals MultiLabelBinarizer (unknown 'z' dropped):", bool(np.array_equal(multi_hot(lists_l, vocab_l), MultiLabelBinarizer(classes=vocab_l).fit(lists_l).transform([[t for t in r if t in vocab_l] for r in lists_l]))))
print("one item is exactly one-hot:", multi_hot([["b"]], vocab_l).tolist())
```

Expected output:

```text
count, mean, median, min, max:
 [[ 3.  3.  2.  1.  6.]
 [ 0. nan nan nan nan]
 [ 1.  5.  5.  5.  5.]]
10th, 50th, 90th percentile:
 [[1.2 2.  5.2]
 [nan nan nan]
 [5.  5.  5. ]]
last 4 readings, padded: [nan, 3.0, 1.0, 4.0] and [3.0, 4.0, 5.0, 6.0]
counts:
 [[2. 1. 0.]
 [0. 0. 1.]
 [0. 0. 0.]
 [0. 1. 0.]]
relative frequency:
 [[0.67 0.33 0.  ]
 [0.   0.   1.  ]
 [0.   0.   0.  ]
 [0.   1.   0.  ]]
multi-hot equals MultiLabelBinarizer (unknown 'z' dropped): True
one item is exactly one-hot: [[0.0, 1.0, 0.0]]
```

An empty list has a count of 0 and no mean, median or percentiles, so those cells are NaN and need imputation ([5.2](../02-data-cleaning/README.md)); the count itself is informative (an empty list is a fact). Percentiles interpolate (the 10th percentile of 1, 2, 6 is 1.2). `last_n` pads on the left, so the most recent reading is always in the last column. Counts, relative frequencies and multi-hot differ exactly where a list repeats an item (row 0: two a's) or is empty (row 2, all zeros, where the relative frequency divides by 1 rather than 0). Multi-hot matches scikit-learn's `MultiLabelBinarizer`, and a one-item list is a one-hot row.

All of these assume a list is a *bag*: a set of items or a set of readings whose order does not matter, or only the last few of which do. If order is the point (a reading's change over time, the sequence of clicks), model it as a time series instead ([6.19](../../06-classical-ml/19-time-series-forecasting/README.md)) or with a sequence model. Which reduction to use depends on what the target responds to, which the next experiment shows: it is a sum of per-tag effects over 12 tags, with 0 to 6 tags per row.

```python
from features_scaling_extra import list_length, make_tag_task

tags, y_tag, vocab = make_tag_task()
cv_tag = KFold(5, shuffle=True, random_state=0)
print("multi-hot (which tags):", round(cross_val_score(Ridge(1.0), multi_hot(tags, vocab), y_tag, cv=cv_tag).mean(), 3))
print("length (how many):     ", round(cross_val_score(Ridge(1.0), list_length(tags), y_tag, cv=cv_tag).mean(), 3))
```

Expected output:

```text
multi-hot (which tags): 0.926
length (how many):      -0.003
```

The multi-hot vector explains 93% of the variance because the target is a sum of per-tag effects, and the vector says exactly which tags are there. The length scores zero: how many tags a row has says nothing about their sum here, since the effects are positive and negative and cancel. The choice depends on what the target responds to: counts suit "the more items, the more of X"; multi-hot suits "which items"; a pooled embedding (the `EmbeddingBag` of [9.6](../../09-architectures/06-embeddings-and-representation-learning/README.md)) suits "which items" when the vocabulary is too big for a column each.

#### One feature, two representations

A numeric feature can be given to a model twice, as a number and as a band, and the model uses whichever it needs. Two cases. A star rating from 1 to 5: the target rises slowly with the rating but jumps by 3 from 4 stars up. A distance: the target has its own jump for trips under 1 km, then falls slowly and stops falling beyond 10 km (so the distance is clipped at 10 km, which is `np.minimum`).

```python
from sklearn.linear_model import LinearRegression
from features_scaling_extra import make_rating_task

rating, dist, y_rating, y_dist = make_rating_task()
cv_two = KFold(5, shuffle=True, random_state=0)
r2 = lambda X_, y_: round(cross_val_score(LinearRegression(), X_, y_, cv=cv_two).mean(), 3)
raw_r, good_r = rating[:, None].astype(float), (rating >= 4)[:, None].astype(float)
print("rating:   raw", r2(raw_r, y_rating), "  good flag (4 or 5 stars)", r2(good_r, y_rating), "  both", r2(np.c_[raw_r, good_r], y_rating))
d_raw, d_clip, d_band = dist[:, None], np.minimum(dist, 10.0)[:, None], (dist < 1.0)[:, None].astype(float)
print("distance: raw", r2(d_raw, y_dist), "  clipped at 10 km", r2(d_clip, y_dist), "  band under 1 km", r2(d_band, y_dist), "  clipped + band", r2(np.c_[d_clip, d_band], y_dist))
```

Expected output:

```text
rating:   raw 0.811   good flag (4 or 5 stars) 0.922   both 0.94
distance: raw 0.26   clipped at 10 km 0.476   band under 1 km 0.617   clipped + band 0.782
```

For the rating, the number alone reaches 0.81: the slow rise is real, but a line cannot draw the jump. The good flag alone reaches 0.92 (the jump), and both together 0.94, because the number then supplies the slope that the flag lacks. For the distance, the raw column is poor (0.26) since a few very long trips pull the line away from the bulk; clipping at 10 km repairs that (0.48); the under-1-km band captures the jump (0.62); and using both reaches 0.78. Giving a model two views of one feature costs a column, and with a regularized linear model the redundancy is harmless.

### Step 9: how many features? Selection and what each one costs

More columns is not free. Each feature you keep must be computed for every prediction (possibly from a table that has to be joined, or from a service that has to be called), watched for drift ([14.8](../../14-ml-production/08-monitoring-and-drift/README.md)), documented, kept alive when its source changes, and, if it describes people, justified in terms of privacy. Treveil and co-authors ([Treveil et al. 2020](#references), chapter 4) make this an engineering decision: keep a feature when what it adds to the metric is worth this running cost, and a feature that adds nothing is pure cost. Two families of methods rank the columns. A **filter** scores each column by itself against the target (here the absolute correlation; [3.14](../../03-probability-and-statistics/14-information-theory/README.md) has mutual information, which also sees curved links). A **model-based** method fits a quick model and keeps what it uses (the importances of a random forest; [6.20](../../06-classical-ml/20-interpretability/README.md) discusses their traps). The code is in [`src/feature_selection_cost.py`](src/feature_selection_cost.py).

The data: 2,000 rows and 40 columns made by `make_classification`, of which 5 are informative, 3 are linear mixtures of those (redundant) and 32 are pure noise. Columns 0 to 7 carry the signal and the rest are noise, so we can check whether a method found them. We rank the columns on the training fold only, keep the best k, fit a logistic regression and measure 5-fold accuracy. The last column is the **prediction churn** from [14.9](../../14-ml-production/09-mlops-pipelines-and-ci-cd/README.md): the share of test predictions that flip between two models trained on two bootstrap resamples of the training rows.

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from feature_selection_cost import abs_correlation, churn, cv_accuracy, forest_importance, knee, top_k

Xs, ys = make_classification(2000, n_features=40, n_informative=5, n_redundant=3, class_sep=0.8, flip_y=0.03,
                             shuffle=False, random_state=0)
perm = np.random.default_rng(0).permutation(len(ys))          # shuffle rows only; columns 0-7 stay the signal
Xs, ys = Xs[perm], ys[perm]
Xs_tr, ys_tr, Xs_te = Xs[:1400], ys[:1400], Xs[1400:]
lr = LogisticRegression(max_iter=1000)
print("signal columns found in the top 8:  correlation",
      sorted(set(top_k(abs_correlation(Xs_tr, ys_tr), 8)) & set(range(8))), " forest", sorted(set(top_k(forest_importance(Xs_tr, ys_tr), 8)) & set(range(8))))

ks = [1, 2, 3, 5, 8, 12, 20, 40]
acc_filter, acc_model = [], []
print("  k   filter    forest   churn (forest-selected)")
for k in ks:
    acc_filter.append(cv_accuracy(lr, Xs_tr, ys_tr, k, scorer=abs_correlation))
    acc_model.append(cv_accuracy(lr, Xs_tr, ys_tr, k, scorer=forest_importance))
    cols = top_k(forest_importance(Xs_tr, ys_tr), k)
    print(f"{k:>3}   {acc_filter[-1]:.3f}    {acc_model[-1]:.3f}    {churn(lr, Xs_tr, ys_tr, Xs_te, cols):.3f}")
print("smallest k within 0.005 of the best accuracy:", knee(ks, acc_model, 0.005))
```

Expected output:

```text
signal columns found in the top 8:  correlation [0, 1, 2, 4, 6, 7]  forest [0, 1, 2, 3, 4, 5, 6, 7]
  k   filter    forest   churn (forest-selected)
  1   0.707    0.707    0.031
  2   0.760    0.769    0.028
  3   0.765    0.765    0.032
  5   0.786    0.786    0.043
  8   0.784    0.786    0.044
 12   0.774    0.778    0.052
 20   0.771    0.772    0.064
 40   0.764    0.764    0.093
smallest k within 0.005 of the best accuracy: 5
```

The first line shows the filter finds six of the eight signal columns (it misses columns 3 and 5) while the forest finds all eight; a filter that looks at one column at a time cannot see a feature whose value shows only together with others. The curve is the usual one. Accuracy climbs steeply for the first few features, flattens around 5 to 8, then **falls slowly** as noise columns are added, because each one gives the model another chance to fit chance. The churn column rises steadily with k: 40 columns give about twice the churn of 8 for no gain in accuracy, so the same retrain moves more of the decisions people already saw. The knee, the smallest k within 0.005 of the best, is 5 here. Both rankings give nearly the same curve on this easy problem; do not expect that on real data, where the choice of method is part of what you test. Whatever k you choose, the rule is not "more is better" but "each feature must pay for its running cost".

**Selection belongs inside the cross-validation loop.** The ranking uses the labels, so it is a learned step like scaling in Step 1. Ranking on all rows and then cross-validating lets the held-out rows vote on which columns are kept. The extreme case is easy to see with data in which nothing is related to the target: 100 rows, 2,000 noise columns, random labels. Keep the 10 best columns.

```python
rng_n = np.random.default_rng(0)
Xn, yn = rng_n.normal(size=(100, 2000)), rng_n.integers(0, 2, 100)
print("ranked on all rows, then cross-validated:", round(cv_accuracy(lr, Xn, yn, 10, inside=False), 2))
print("ranked inside each training fold:        ", round(cv_accuracy(lr, Xn, yn, 10, inside=True), 2))
```

Expected output:

```text
ranked on all rows, then cross-validated: 0.81
ranked inside each training fold:         0.59
```

The honest answer for random labels is 0.5, and the inside-the-fold number sits near it (a little above, because with 100 rows and 2,000 candidates even a fold-wise ranking finds some chance structure); selecting on all rows reports 0.81 for a model that knows nothing. The same mistake with real data is smaller but just as invisible, and it is the reason a `Pipeline` that contains the selector is the safe form (see Use it below, and the leakage discussion in [6.7](../../06-classical-ml/07-cross-validation-and-tuning/README.md)).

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

### Selection inside a pipeline

`SelectKBest` and `SelectFromModel` are the library versions. Put them in a `Pipeline` and cross-validation refits the selection on every training fold, which is the `inside=True` case above. `f_classif` ranks columns by an F statistic, which for two classes orders them exactly as the absolute correlation does.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
by_filter = make_pipeline(SelectKBest(f_classif, k=5), LogisticRegression(max_iter=1000))
by_forest = make_pipeline(
    SelectFromModel(RandomForestClassifier(100, min_samples_leaf=5, random_state=0), max_features=5, threshold=-np.inf),
    LogisticRegression(max_iter=1000))
print("SelectKBest(f_classif, k=5):       ", round(cross_val_score(by_filter, Xs_tr, ys_tr, cv=cv5).mean(), 3))
print("SelectFromModel(forest, 5 columns):", round(cross_val_score(by_forest, Xs_tr, ys_tr, cv=cv5).mean(), 3))
```

Expected output:

```text
SelectKBest(f_classif, k=5):        0.786
SelectFromModel(forest, 5 columns): 0.786
```

These are the k = 5 rows of the table above. `threshold=-np.inf` with `max_features` keeps the five largest importances whatever their size; with the default threshold (the mean importance) the number kept is decided by the data. After fitting, `get_support()` says which columns survived, and that list is what the serving code must compute.

## Common mistakes

- **Fitting transformers on all the data.** Scaling, imputing, or target-encoding before the split leaks test information. Put every learned step in a `Pipeline`.
- **Target encoding without cross-fitting.** Rare levels encode their own targets; the model memorizes them. Use `TargetEncoder.fit_transform` on training data (it cross-fits) and smoothing.
- **Category codes as numbers.** `LabelEncoder` output fed to a linear model invents an order. Use one-hot, target, or hashing encodings (tree models tolerate arbitrary codes better, but still prefer meaningful ones).
- **Unstable hashing.** `hash("abc") % B` changes between Python processes. Use a fixed hash such as MurmurHash3 or one from `hashlib`, and keep B well above the number of important levels.
- **Computing in `__init__`.** A custom transformer that fits or transforms its arguments in the constructor, or renames them, breaks `clone` and `GridSearchCV`. Store the arguments untouched; learn in `fit`.
- **Hash bits as features, and `abs()` of a hash.** The bits of a hash are not a meaning: two values that share half their bits look "similar" to a model by chance. And `abs()` of a signed 64-bit hash fails for the most negative value; take the remainder with a non-negative modulus on the unsigned value instead (Step 4b).
- **Averaging over a skewed column before the transform.** A winsorized or log-transformed column learned on all rows leaks like any scaler; and clipping on the *test* quantiles hides the very outliers production will send.
- **Selecting on all the rows, then cross-validating.** The labels chose the columns, so the held-out rows are no longer held out. Rank inside each training fold, or put the selector in the pipeline.
- **Counting only accuracy.** A column that adds 0.1 points but needs a join, a monitor and a privacy review is usually not worth keeping; compare the gain with the cost, and with the churn it adds.
- **Features from the future.** A feature computed with information not available at prediction time ("total purchases this month" for a prediction made on the 3rd) looks great offline and fails live. For each feature, ask when its value becomes known.

## Summary

- Learn every feature statistic on training rows only (`fit`) and apply it unchanged everywhere (`transform`); pipelines enforce this inside cross-validation.
- Logs straighten multiplicative relationships; standardization puts features on a common scale for penalties, distances and gradients.
- One-hot for low-cardinality categories, target encoding (m-estimate, cross-fitted) for high cardinality, hashing when the vocabulary is unbounded.
- Cyclical values go on the unit circle as (sin, cos); crosses let linear models represent interactions.
- Measure each feature step with cross-validation instead of assuming it helps.
- Some collision is certain (birthday problem); what hurts is a rare value sharing a bucket with a frequent one, so give the model a per-value aggregate or enough buckets for the values that matter. Embedding size is a tuned hyperparameter, and an embedding of a cross helps only when it shares a low-rank readout.
- A skewed or glitchy column wants clipping, a power transform (Box-Cox, Yeo-Johnson) or a rank transform, chosen by cross-validation; list-valued columns become multi-hot (which items), a count (how many) or a pooled embedding; a numeric feature may be given as both a number and buckets.
- Ratios, quantile bins and RBF similarity let a linear model see per-unit values and non-monotone effects; a target transform needs its inverse, and exp of a mean log estimates a median-like value, not the mean.
- A custom transformer stores arguments in `__init__`, learns trailing-underscore attributes in `fit`, checks fitted state in `transform`, and names its outputs; then `clone`, pipelines and grid search work.
- A factor in a regression needs k − 1 columns; the coding changes the meaning of the coefficients, not the predictions: treatment coding gives differences from a baseline, sum coding differences from the average of the level means, polynomial contrasts the linear, quadratic, ... trend of ordered levels.
- Use ordinal encoding (with the order stated) when the effect is monotone and rows are few; consolidate factors with many levels by grouping median residuals into a handful of groups, inside each training fold.
- Every kept feature costs compute, monitoring, maintenance and possibly privacy. Rank columns with a filter (one at a time) or a model, plot accuracy against the number kept, and pick the knee; the ranking is learned from labels, so do it inside each training fold.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations Newsletter*, 3(1), 27–32. https://doi.org/10.1145/507533.507538
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A., Attenberg, J. (2009). Feature hashing for large scale multitask learning. *Proceedings of the 26th International Conference on Machine Learning*, 1113–1120. https://doi.org/10.1145/1553374.1553516
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 2, "Data Representation Design Patterns" (Hashed Feature, Feature Cross), and chapter 6, "Transform".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2, "End-to-End Machine Learning Project" (feature scaling, custom transformers, pipelines).
- scikit-learn developers. Preprocessing data; Target Encoder. https://scikit-learn.org/stable/modules/preprocessing.html
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 4, sections "Factor Variables in Regression" (dummy variables representation, factor variables with many levels, ordered factor variables).
- Duan, N. (1983). Smearing estimate: a nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605–610. https://doi.org/10.1080/01621459.1983.10478017
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. Chapter 4 (how feature selection affects the MLOps strategy and the cost of each feature).
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. Section 7.10.2 (the wrong and the right way to do cross-validation with feature selection).
- Buitinck, L., et al. (2013). API design for machine learning software: experiences from the scikit-learn project. https://arxiv.org/abs/1309.0238
- Box, G. E. P., Cox, D. R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society B*, 26(2), 211–252.
- Yeo, I.-K., Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry. *Biometrika*, 87(4), 954–959.
