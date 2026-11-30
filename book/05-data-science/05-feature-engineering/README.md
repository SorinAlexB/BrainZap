# 5.5 Feature engineering

> Track: **Core** · Time: ~80 min · Prerequisites: [5.2 Data cleaning](../02-data-cleaning/README.md), [5.3 Exploratory data analysis](../03-exploratory-data-analysis/README.md). Helpful: [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md) (we use a linear model as a black box here)
>
> You will be able to: scale and transform numeric features (ratios, bins, RBF similarity, a transformed target), write your own scikit-learn transformer, encode categories with one-hot, target and hashing encoders, encode cyclical time, build features inside a scikit-learn pipeline so nothing leaks, and measure what each feature step is worth with cross-validation.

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
- **Computing in `__init__`.** A custom transformer that fits or transforms its arguments in the constructor, or renames them, breaks `clone` and `GridSearchCV`. Store the arguments untouched; learn in `fit`.
- **Features from the future.** A feature computed with information not available at prediction time ("total purchases this month" for a prediction made on the 3rd) looks great offline and fails live. For each feature, ask when its value becomes known.

## Summary

- Learn every feature statistic on training rows only (`fit`) and apply it unchanged everywhere (`transform`); pipelines enforce this inside cross-validation.
- Logs straighten multiplicative relationships; standardization puts features on a common scale for penalties, distances and gradients.
- One-hot for low-cardinality categories, target encoding (m-estimate, cross-fitted) for high cardinality, hashing when the vocabulary is unbounded.
- Cyclical values go on the unit circle as (sin, cos); crosses let linear models represent interactions.
- Measure each feature step with cross-validation instead of assuming it helps.
- Ratios, quantile bins and RBF similarity let a linear model see per-unit values and non-monotone effects; a target transform needs its inverse, and exp of a mean log estimates a median-like value, not the mean.
- A custom transformer stores arguments in `__init__`, learns trailing-underscore attributes in `fit`, checks fitted state in `transform`, and names its outputs; then `clone`, pipelines and grid search work.
- A factor in a regression needs k − 1 columns; the coding changes the meaning of the coefficients, not the predictions: treatment coding gives differences from a baseline, sum coding differences from the average of the level means, polynomial contrasts the linear, quadratic, ... trend of ordered levels.
- Use ordinal encoding (with the order stated) when the effect is monotone and rows are few; consolidate factors with many levels by grouping median residuals into a handful of groups, inside each training fold.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations Newsletter*, 3(1), 27–32. https://doi.org/10.1145/507533.507538
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A., Attenberg, J. (2009). Feature hashing for large scale multitask learning. *Proceedings of the 26th International Conference on Machine Learning*, 1113–1120. https://doi.org/10.1145/1553374.1553516
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 2, "Data Representation Design Patterns" (Hashed Feature, Feature Cross), and chapter 6, "Transform".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2, "End-to-End Machine Learning Project" (feature scaling, custom transformers, pipelines).
- scikit-learn developers. Preprocessing data; Target Encoder. https://scikit-learn.org/stable/modules/preprocessing.html
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 4, sections "Factor Variables in Regression" (dummy variables representation, factor variables with many levels, ordered factor variables).
- Duan, N. (1983). Smearing estimate: a nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605–610. https://doi.org/10.1080/01621459.1983.10478017
- Buitinck, L., et al. (2013). API design for machine learning software: experiences from the scikit-learn project. https://arxiv.org/abs/1309.0238
