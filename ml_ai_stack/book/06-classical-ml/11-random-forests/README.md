# 6.11 Bagging and random forests

> Track: **Core** · Time: ~80 min · Prerequisites: [6.10 Decision trees](../10-decision-trees/README.md), [6.3 Bias, variance, and overfitting](../03-bias-variance-and-overfitting/README.md), [3.8 Sampling distributions and the bootstrap](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md)
>
> You will be able to: explain why averaging many trees lowers variance and why decorrelating them matters, implement bagging and a random forest from scratch with out-of-bag error, decompose an ensemble's error into tree error and correlation, and tune scikit-learn's forests with OOB scores.

**Origin.** Leo Breiman introduced bagging ("bootstrap aggregating") in 1996: fit the same model on many bootstrap resamples and average. Ho (1995) and Amit and Geman (1997) grew trees on random subsets of features. Breiman's 2001 paper *Random Forests* combined bootstrap samples with a fresh random feature subset at every split, used out-of-bag estimates (which Breiman had proposed for bagging in 1996) and permutation importance, and gave the theory linking forest error to the strength and correlation of its trees ([references](#references)).

## Why this matters

A single deep tree is unstable: change a few training rows and the root split, and most of the tree, can change ([6.10](../10-decision-trees/README.md)). That instability is variance, and it is the main reason a tree's test error is so much worse than its training error. A random forest keeps the tree's strengths (no scaling, nonlinear, handles interactions, few assumptions) and removes most of the variance by averaging hundreds of trees. With default settings it is one of the most reliable first models for tabular data, hard to break, and it comes with a free validation estimate (the out-of-bag error) that saves you a cross-validation loop.

## Intuition

Ask one person to guess the number of beans in a jar and the guess may be far off. Average a hundred independent guesses and the errors cancel. But if the hundred people talked to each other first, their errors are shared and averaging cancels much less.

Trees are the same. Fit 100 trees on 100 bootstrap resamples of the training set and average their predictions: each tree is still a high-variance, low-bias model, but their individual quirks average out. The catch is that bootstrap samples overlap a lot (each holds about 63% of the distinct rows), so the trees are similar. In particular, if one feature is a strong predictor, almost every tree splits on it at the root, and the trees make correlated mistakes.

A random forest breaks this similarity on purpose: at every split, each tree may only look at a random handful of the features. Some trees are then forced to build their top splits from the second- or third-best features. Each tree gets a little worse, but they become less alike, and the average gets better.

```mermaid
flowchart LR
    D["training set<br/>n rows, p features"] --> B1["bootstrap sample 1"]
    D --> B2["bootstrap sample 2"]
    D --> B3["... sample B"]
    B1 --> T1["tree 1<br/>m random features per split"]
    B2 --> T2["tree 2"]
    B3 --> T3["tree B"]
    T1 --> A["average probabilities<br/>or predictions"]
    T2 --> A
    T3 --> A
```

## The idea, precisely

### Bootstrap samples and out-of-bag rows

A **bootstrap sample** draws n rows uniformly *with replacement* from the n training rows ([3.8](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md)). A given row is missed by one draw with probability 1 − 1/n, so by all n draws with probability

```text
P(row i not in the sample) = (1 − 1/n)ⁿ  →  e⁻¹ ≈ 0.368   as n → ∞
```

So each tree sees about 63.2% of the distinct rows, some of them several times, and about 36.8% of the rows are **out of bag** (OOB) for that tree.

### Bagging

**Bagging** fits B models f̂₁, ..., f̂_B, model b on bootstrap sample b, and averages:

```text
regression:      f̂_bag(x) = (1/B) Σ_b f̂_b(x)
classification:  p̂_bag(c | x) = (1/B) Σ_b p̂_b(c | x),   predict argmax_c
```

Averaging the trees' class probabilities ("soft voting") is what scikit-learn does; Breiman's original rule counted the trees' votes. The trees are grown deep and not pruned: averaging handles the variance, so each tree can have low bias.

### Why averaging helps, and where it stops

Suppose each tree's prediction at a point x is a random variable (random because the bootstrap sample is) with variance σ², and any two trees have correlation ρ. Then the variance of the average of B trees is

```text
Var( (1/B) Σ_b f̂_b(x) ) = ρ σ² + (1 − ρ) σ² / B
```

Derivation: the variance of a sum is the sum of all B² covariances: B variances σ² plus B(B − 1) covariances ρσ². Divide by B²: σ²/B + ρσ²(B − 1)/B, which rearranges to the line above. As B grows, the second term vanishes but the first, ρσ², stays. **More trees cannot remove the variance the trees share; only lower correlation can.** Averaging does not change the bias: the average of B trees has the same expected prediction as one tree.

The same algebra gives an exact decomposition of an ensemble's squared error on any test set. Let e_b(x) = f̂_b(x) − y be tree b's error. Writing the average tree MSE as M and the average product of two different trees' errors as ρM (this defines ρ),

```text
MSE(ensemble) = mean over x of ( (1/B) Σ_b e_b(x) )²  =  M (ρ + (1 − ρ)/B)
```

Step 2 measures M and ρ for real forests.

### Random forests

A **random forest** is bagging of trees with one change: at every node, the tree draws m of the p features at random (`max_features` in scikit-learn) and searches for the best split among those m only. A fresh subset is drawn at every node. Smaller m means less correlated trees (ρ falls) but weaker individual trees (M rises); the best m balances the two. Breiman's suggested defaults are m = ⌊√p⌋ for classification and m = p/3 for regression, with m = p being plain bagging. They are starting points to tune, not laws. scikit-learn's defaults (as of version 1.9) are `max_features="sqrt"` for `RandomForestClassifier` and `max_features=1.0`, that is, plain bagging, for `RandomForestRegressor`.

Breiman (2001) also proved that the forest's error converges as B → ∞, so adding trees does not cause overfitting: past a few hundred trees you only pay in time. The forest can still overfit through its trees (very deep trees on noisy data), which `min_samples_leaf` or `max_depth` controls. Breiman's theory bounds the error by ρ̄(1 − s²)/s², where s is the "strength" (average margin) of the trees: the same message, accurate and uncorrelated trees.

### Out-of-bag error

Each training row is OOB for about 37% of the trees. Predict row i with **only those trees** and compare with y_i: that is an honest prediction from a forest of about 0.37·B trees that never saw row i. The **OOB error** (or OOB accuracy, or OOB R²) over all rows is a free estimate of the test error, close to what cross-validation would give, without fitting anything again. It is slightly pessimistic for small B (each OOB prediction uses only a third of the trees), and it is not valid for data with groups or time order, for the same reasons random K-fold is not ([6.7](../07-cross-validation-and-tuning/README.md)).

### Feature importance

The **mean decrease in impurity** (MDI) of a forest averages each tree's MDI ([6.10](../10-decision-trees/README.md)). It is free but is measured on the training data and favours features with many distinct values ([Strobl et al. 2007](#references)). Breiman's alternative, **permutation importance**, shuffles one feature in the OOB (or held-out) rows and measures how much the error grows; chapter [6.20](../20-interpretability/README.md) builds it.

## Build it

The code is in [`src/forest_scratch.py`](src/forest_scratch.py). `RandomizedTree` is a compact CART tree (Gini or squared error, as in [6.10](../10-decision-trees/README.md)) that draws `max_features` features at each node; `RandomForestScratch` grows B of them on bootstrap samples; `oob_average` and `error_decomposition` implement the two formulas above.

### Step 1: what a bootstrap sample contains

```python
import numpy as np
from forest_scratch import bootstrap_indices, expected_oob_fraction

rng = np.random.default_rng(0)
for n in [5, 50, 500, 5000]:
    oob = [1 - len(np.unique(bootstrap_indices(n, rng))) / n for _ in range(2000)]
    print(f"n={n:>5}: OOB fraction simulated {np.mean(oob):.4f}, (1 - 1/n)^n = {expected_oob_fraction(n):.4f}")
print(f"limit e^-1 = {np.exp(-1):.4f}")
idx = bootstrap_indices(10, np.random.default_rng(3))
print("one bootstrap sample of 10 rows:", sorted(idx.tolist()), "-> OOB rows:", sorted(set(range(10)) - set(idx.tolist())))
```

Expected output:

```text
n=    5: OOB fraction simulated 0.3251, (1 - 1/n)^n = 0.3277
n=   50: OOB fraction simulated 0.3624, (1 - 1/n)^n = 0.3642
n=  500: OOB fraction simulated 0.3678, (1 - 1/n)^n = 0.3675
n= 5000: OOB fraction simulated 0.3677, (1 - 1/n)^n = 0.3678
limit e^-1 = 0.3679
one bootstrap sample of 10 rows: [0, 0, 0, 1, 1, 2, 5, 8, 8, 8] -> OOB rows: [3, 4, 6, 7, 9]
```

### Step 2: averaging, measured

Friedman's benchmark function, f(x) = 10 sin(πx₁x₂) + 20(x₃ − 0.5)² + 10x₄ + 5x₅ ([Friedman 1991](#references)), has 10 uniform features of which only the first five matter. We train on 300 noisy rows and measure each forest's error against the true f on 1,000 test points, so the numbers below are pure estimation error with no irreducible noise. `max_features=None` is bagging; smaller values make it a random forest.

```python
from forest_scratch import RandomForestScratch, error_decomposition

def friedman1(X):
    return 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]

rng = np.random.default_rng(0)
Xf_tr = rng.uniform(size=(300, 10))
yf_tr = friedman1(Xf_tr) + rng.normal(0, 1, 300)
Xf_te = rng.uniform(size=(1000, 10))
f_te = friedman1(Xf_te)

print("max_features   tree MSE M   correlation rho   M(rho + (1-rho)/B)   forest MSE")
for m in [None, 6, 3, 1]:
    forest = RandomForestScratch(n_estimators=50, task="regression", max_features=m, seed=0).fit(Xf_tr, yf_tr)
    dec = error_decomposition(forest.tree_predictions(Xf_te) - f_te)
    formula = dec["tree_mse"] * (dec["rho"] + (1 - dec["rho"]) / dec["B"])
    print(f"{str(m):>12}   {dec['tree_mse']:>10.2f}   {dec['rho']:>15.3f}   {formula:>18.2f}   "
          f"{np.mean((forest.predict(Xf_te) - f_te) ** 2):>10.2f}")
```

Expected output:

```text
max_features   tree MSE M   correlation rho   M(rho + (1-rho)/B)   forest MSE
        None        12.61             0.387                 5.04         5.04
           6        13.83             0.328                 4.72         4.72
           3        18.21             0.283                 5.42         5.42
           1        28.85             0.298                 9.00         9.00
```

Read the bagging row first. Each tree has MSE 12.6, the forest of 50 has 5.0: averaging removed 60% of the error. It could not remove more because the trees' errors have correlation 0.39, so the floor is ρM ≈ 4.9 however many trees you add. With 6 of 10 features per split the trees get slightly worse (13.8) but less correlated (0.33), and the forest improves to 4.7. With 3 features the trees get much worse and the gain in correlation no longer pays. With 1 feature, each split is on a random feature, the trees are poor, and correlation even rises again: their errors are now dominated by the same bias (all of them underfit the same structure). The best `max_features` is a balance, and here it is above Breiman's p/3 default.

### Step 3: a forest on the tumour data

The breast cancer split from [6.10](../10-decision-trees/README.md), where a single tree scored 0.918. `staged_predict` gives the forest's predictions with the first 1, 2, ..., B trees, so one fit shows the whole curve.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.3,
                                          random_state=0, stratify=data.target)
bag = RandomForestScratch(n_estimators=100, max_features=None, seed=0).fit(X_tr, y_tr)
rf = RandomForestScratch(n_estimators=100, max_features="sqrt", seed=0).fit(X_tr, y_tr)
curves = {name: [np.mean(p == y_te) for p in model.staged_predict(X_te)]
          for name, model in [("bagging", bag), ("random forest", rf)]}
print("trees            1      5     10     25     50    100")
for name, acc in curves.items():
    print(f"{name:<13}" + "".join(f"{acc[b - 1]:>7.3f}" for b in [1, 5, 10, 25, 50, 100]))
```

Expected output:

```text
trees            1      5     10     25     50    100
bagging        0.912  0.918  0.912  0.918  0.924  0.930
random forest  0.906  0.912  0.936  0.930  0.942  0.936
```

One tree (the first column) is a single bootstrap-trained CART tree, a bit worse than the 0.918 of the tree trained on all rows. Averaging gets bagging to about 0.93 and the random forest (√30 → 5 features per split) to about 0.94, with most of the gain in the first 10 to 25 trees. With 171 test tumours, one tumour is 0.6 points, so the gap between bagging and the forest here is one to three tumours, too small to rank them. Steps 4 and 5 use the out-of-bag rows as a second judge.

### Step 4: out-of-bag error

```python
from forest_scratch import oob_average

for name, model in [("bagging", bag), ("random forest", rf)]:
    print(f"{name:<13}: OOB accuracy {model.oob_score(X_tr):.3f}, test accuracy {np.mean(model.predict(X_te) == y_te):.3f}")

n_oob = sum(np.isin(np.arange(len(X_tr)), s, invert=True) for s in rf.samples_)
print(f"trees per OOB prediction: min {n_oob.min()}, mean {n_oob.mean():.1f}, max {n_oob.max()} (of 100)")
```

Expected output:

```text
bagging      : OOB accuracy 0.952, test accuracy 0.930
random forest: OOB accuracy 0.960, test accuracy 0.936
trees per OOB prediction: min 23, mean 36.6, max 49 (of 100)
```

The OOB accuracies, computed from the 398 training rows alone, are within two or three points of the test accuracies, and each OOB prediction averaged about 37 trees, as the bootstrap arithmetic says. OOB accuracy is an estimate with its own noise (here it is a little optimistic), comparable to a cross-validation estimate, at no extra fitting cost.

### Step 5: choosing max_features with OOB

Use the OOB score to pick `max_features` without touching the test set.

```python
print("max_features   OOB acc   test acc")
for m in [1, 2, 5, 10, 30]:
    model = RandomForestScratch(n_estimators=100, max_features=m, seed=0).fit(X_tr, y_tr)
    print(f"{m:>12}   {model.oob_score(X_tr):.3f}     {np.mean(model.predict(X_te) == y_te):.3f}")
```

Expected output:

```text
max_features   OOB acc   test acc
           1   0.965     0.953
           2   0.967     0.947
           5   0.960     0.936
          10   0.957     0.942
          30   0.952     0.930
```

`max_features=30` is bagging. The curve is flat over a wide range: small values work well on this dataset because many of its 30 features are strongly correlated measurements of the same cells (radius, perimeter and area, each as mean, standard error and "worst" value), so a random subset almost always contains a good one. That flatness is typical, which is why forests rarely need much tuning.

### Step 6: feature importances

```python
mdi = rf.feature_importances()
top = np.argsort(mdi)[::-1][:5]
for j in top:
    print(f"{data.feature_names[j]:<22} {mdi[j]:.3f}")
print("sum of importances:", round(mdi.sum(), 6))
```

Expected output:

```text
worst radius           0.146
worst perimeter        0.134
worst area             0.118
worst concave points   0.087
mean concave points    0.086
sum of importances: 1.0
```

The top features are size (radius, perimeter, area) and concave-points measurements, mostly of the "worst" cells; the pruned tree of [6.10](../10-decision-trees/README.md) also split on worst perimeter and worst concave points. Remember that these numbers rank features by how much training impurity their splits removed, not by how much the test error would suffer without them.

### Step 7: voting over different kinds of models

A random forest averages many copies of one learner. A **voting classifier** combines different learners. Hard voting takes the majority of their predicted labels; soft voting averages their predicted probabilities and picks the class with the highest average, which usually works better because a confident model counts for more than a hesitant one. We combine logistic regression, an RBF support vector machine (wrapped in `CalibratedClassifierCV` to give probabilities) and a random forest on two noisy half-moons, and check our few-line versions against `VotingClassifier` using its own fitted members:

```python
from scipy.stats import binom
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from ensemble_variants import hard_vote, majority_accuracy, simulate_majority, soft_vote

Xm, ym = make_moons(1000, noise=0.35, random_state=0)
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.4, random_state=0)
members = [("logreg", LogisticRegression()),
           ("svm", CalibratedClassifierCV(SVC(), ensemble=False)),
           ("forest", RandomForestClassifier(100, random_state=0))]
for voting, scratch in (("hard", hard_vote), ("soft", soft_vote)):
    vc = VotingClassifier(members, voting=voting).fit(Xm_tr, ym_tr)
    ours = scratch(vc.estimators_, Xm_te, vc.classes_)
    print(f"{voting} voting accuracy {vc.score(Xm_te, ym_te):.3f}, scratch equals sklearn: {bool((ours == vc.predict(Xm_te)).all())}")
for name, m in vc.named_estimators_.items():
    print(f"  member {name:7s} accuracy {m.score(Xm_te, ym_te):.3f}")
```

Expected output:

```text
hard voting accuracy 0.865, scratch equals sklearn: True
soft voting accuracy 0.877, scratch equals sklearn: True
  member logreg  accuracy 0.818
  member svm     accuracy 0.877
  member forest  accuracy 0.880
```

The combination is about as good as the best member here and clearly above the weakest (logistic regression cannot draw a curved boundary). Voting helps most when the members make *different* mistakes. Why does the majority beat its members at all? Take n voters that are each right with probability p = 0.51, barely better than a coin, and independent. The majority is right when more than n/2 of them are, a binomial tail. We use odd n so that no ties occur:

```python
for n in (1, 11, 1001):
    print(f"n = {n:4d} independent voters, each 51% right: majority is right {majority_accuracy(n, 0.51):.3f}")
print("simulation check, n = 1001:", round(simulate_majority(1001, 0.51, copy_prob=0.0, trials=20000), 3))
for c in (0.5, 0.9):
    print(f"voters copy a shared coin with probability {c}: majority is right {simulate_majority(1001, 0.51, c, 20000):.3f}")
```

Expected output:

```text
n =    1 independent voters, each 51% right: majority is right 0.510
n =   11 independent voters, each 51% right: majority is right 0.527
n = 1001 independent voters, each 51% right: majority is right 0.737
simulation check, n = 1001: 0.736
voters copy a shared coin with probability 0.5: majority is right 0.506
voters copy a shared coin with probability 0.9: majority is right 0.506
```

A thousand independent weak voters reach about 74%, and the simulation agrees (the standard error of a simulated accuracy near 0.74 with 20,000 trials is about 0.003). That is the law of large numbers working on a vote. The last two lines show its limit: when each voter partly copies one shared judgement (the same mistake made for the same reason), the majority is no better than a single voter. This is the correlation term of the variance formula above, seen through classification. Ensembles pay off in proportion to the diversity of their members, which is why we mix algorithms or randomize the data each one sees.

### Step 8: pasting, random subspaces and random patches

`BaggingClassifier` is the general recipe: draw rows and features for each member, fit the base learner on that slice, then vote. Two switches give four variants:

| Variant | Rows for each member | Features for each member |
| --- | --- | --- |
| Bagging | bootstrap (with replacement), n rows | all |
| Pasting | sample without replacement, a fraction | all |
| Random subspaces | all | a random subset |
| Random patches | a fraction, without replacement | a random subset |

A random forest differs: its trees all see every feature, but each *split* considers a fresh random subset (Step 3). Subspace and patch methods choose the subset once per member instead, which is cheaper and useful when there are very many features. We reproduce `BaggingClassifier`'s random draws from its seed and compare the variants on the 64-pixel digits, measuring how correlated the members' mistakes are (the ρ of the variance formula):

```python
from sklearn.datasets import load_digits
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from ensemble_variants import bagging_draws, mean_pairwise_correlation

Xd, yd = load_digits(return_X_y=True)
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.3, random_state=0)
variants = {
    "bagging": dict(bootstrap=True),
    "pasting (50% rows)": dict(bootstrap=False, max_samples=0.5),
    "random subspaces (50% features)": dict(bootstrap=False, max_features=0.5),
    "random patches (50% / 50%)": dict(bootstrap=False, max_samples=0.5, max_features=0.5),
}
print(f"{'variant':34s} accuracy  error correlation  same draws as sklearn")
for name, kw in variants.items():
    bag = BaggingClassifier(DecisionTreeClassifier(random_state=0), n_estimators=50, random_state=0, **kw).fit(Xd_tr, yd_tr)
    draws = bagging_draws(50, len(Xd_tr), 64, len(bag.estimators_samples_[0]), len(bag.estimators_features_[0]),
                          bag.bootstrap, bag.bootstrap_features, random_state=0)
    same = all(np.array_equal(f, bf) and np.array_equal(r, np.asarray(bs))
               for (f, r), bf, bs in zip(draws, bag.estimators_features_, bag.estimators_samples_))
    errors = np.array([t.predict(Xd_te[:, f]) != yd_te for t, f in zip(bag.estimators_, bag.estimators_features_)], dtype=float)
    print(f"{name:34s} {bag.score(Xd_te, yd_te):8.3f}  {mean_pairwise_correlation(errors):16.3f}  {same}")
rf50 = RandomForestClassifier(50, random_state=0).fit(Xd_tr, yd_tr)
errors = np.array([t.predict(Xd_te) != yd_te for t in rf50.estimators_], dtype=float)
print(f"{'random forest (per-split sampling)':34s} {rf50.score(Xd_te, yd_te):8.3f}  {mean_pairwise_correlation(errors):16.3f}")
```

Expected output:

```text
variant                            accuracy  error correlation  same draws as sklearn
bagging                               0.954             0.313  True
pasting (50% rows)                    0.933             0.307  True
random subspaces (50% features)       0.972             0.228  True
random patches (50% / 50%)            0.961             0.219  True
random forest (per-split sampling)    0.972             0.193
```

Pasting changes little: using half the rows weakens each tree (average error 0.21 against 0.19) and leaves the error correlation where bootstrapping had it, at about 0.31. Sampling features is what decorrelates: subspaces and patches cut the error correlation from about 0.31 to about 0.22, and the ensemble gets better even though each tree is individually worse (the average member error rises from 0.19 to 0.21 and 0.26). The random forest decorrelates further, to about 0.19, by drawing a fresh subset at every split, which gives each tree many chances to use different features. When a few strong features would otherwise dominate every tree, any of these tricks pays.

## Use it

scikit-learn's `RandomForestClassifier` and `RandomForestRegressor` are optimized versions of the same algorithm, with `oob_score=True` for the OOB estimate and `n_jobs` to grow trees in parallel. Their random numbers differ from ours, so individual trees differ; we compare two things that must agree: the OOB computation on *their* trees, and the accuracy distribution over many seeds.

```python
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

sk_rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0).fit(X_tr, y_tr)
tree_proba = np.array([t.predict_proba(X_tr) for t in sk_rf.estimators_])
ours_on_their_trees = oob_average(tree_proba, sk_rf.estimators_samples_, len(X_tr))
print("OOB probabilities, our formula vs sklearn, max gap:",
      np.abs(ours_on_their_trees - sk_rf.oob_decision_function_).max())
print(f"sklearn: OOB {sk_rf.oob_score_:.3f}, test {sk_rf.score(X_te, y_te):.3f}")

seeds = range(10)
ours = [np.mean(RandomForestScratch(100, seed=s).fit(X_tr, y_tr).predict(X_te) == y_te) for s in seeds]
theirs = [RandomForestClassifier(100, random_state=s).fit(X_tr, y_tr).score(X_te, y_te) for s in seeds]
extra = [ExtraTreesClassifier(100, random_state=s).fit(X_tr, y_tr).score(X_te, y_te) for s in seeds]
print(f"test accuracy over 10 seeds: ours {np.mean(ours):.3f} ± {np.std(ours):.3f}, "
      f"sklearn RF {np.mean(theirs):.3f} ± {np.std(theirs):.3f}, extra trees {np.mean(extra):.3f} ± {np.std(extra):.3f}")
```

Expected output:

```text
OOB probabilities, our formula vs sklearn, max gap: 0.0
sklearn: OOB 0.970, test 0.953
test accuracy over 10 seeds: ours 0.942 ± 0.006, sklearn RF 0.944 ± 0.005, extra trees 0.939 ± 0.006
```

Our OOB formula reproduces scikit-learn's OOB probabilities exactly when given its trees and bootstrap samples (`estimators_samples_`). The two forests reach the same accuracy up to seed-to-seed noise. **Extremely randomized trees** ([Geurts et al. 2006](#references)) go one step further: they draw the threshold of each candidate feature at random instead of searching for the best one, and by default use no bootstrap. That lowers correlation further and makes fitting faster.

Practical settings:

- `n_estimators`: a few hundred. More never hurts accuracy, only time; check that the OOB score has flattened.
- `max_features`: the most important knob. Try `"sqrt"`, 0.33, 0.5 and 1.0, compare by OOB or cross-validation.
- `min_samples_leaf`: 1 for classification and 5 for regression are Breiman's choices; raise it on noisy data or to shrink the model.
- `n_jobs=-1` uses every core; trees are independent, so forests parallelize almost perfectly. For large data, gradient boosting with histograms ([6.12](../12-gradient-boosting/README.md)) is usually both faster and more accurate.

## Common mistakes

- **Voting with models that fail together.** Five near-identical models vote like one. Check the correlation of their errors, not only their accuracies.
- **Tuning the number of trees as if it could overfit.** It cannot, in Breiman's sense: error converges as B grows. Pick it large enough for a stable OOB score and stop.
- **Using OOB error on grouped or time-ordered data.** Bootstrap rows of the same patient or the same week land in-bag and OOB together, so OOB error is as optimistic as random K-fold. Use group or time-based validation ([6.7](../07-cross-validation-and-tuning/README.md)).
- **Reading MDI importances as causal or as test-set relevance.** They are training-set impurity sums, biased toward high-cardinality features and split among correlated features. Use permutation importance on held-out data ([6.20](../20-interpretability/README.md)).
- **Expecting a forest to extrapolate.** Every tree predicts a constant outside its training range, so their average does too.
- **Forgetting the memory cost.** Fully grown trees on n rows have up to n leaves each; 500 such trees on a million rows is a model of gigabytes. Limit depth or leaf size for deployment.

## Summary

- Bagging fits each tree on a bootstrap sample (about 63.2% distinct rows) and averages them; it reduces variance and leaves bias unchanged.
- The variance of an average of B trees with correlation ρ is ρσ² + (1 − ρ)σ²/B: more trees remove the second term, only decorrelation shrinks the first.
- A random forest decorrelates trees by drawing `max_features` candidate features at every split (defaults √p for classification, p/3 or all for regression).
- Each row is out of bag for about 36.8% of the trees; predicting it with those trees gives a free, nearly unbiased estimate of test error.
- Forests need little tuning, do not overfit as trees are added, cannot extrapolate, and come with MDI importances that should be checked by permutation.
- Voting combines different models: hard voting takes the majority label, soft voting averages probabilities. The majority of n independent voters, each right with probability p > 1/2, tends to 1 as n grows; correlated voters give no such gain.
- Pasting (rows without replacement), random subspaces (feature subset per member) and random patches (both) are other ways to make ensemble members differ; sampling features decorrelates members most.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24(2), 123–140. https://doi.org/10.1007/BF00058655
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Ho, T. K. (1995). Random decision forests. *Proceedings of the 3rd International Conference on Document Analysis and Recognition*, 278–282. https://doi.org/10.1109/ICDAR.1995.598994
- Amit, Y., Geman, D. (1997). Shape quantization and recognition with randomized trees. *Neural Computation*, 9(7), 1545–1588. https://doi.org/10.1162/neco.1997.9.7.1545
- Geurts, P., Ernst, D., Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42. https://doi.org/10.1007/s10994-006-6226-1
- Strobl, C., Boulesteix, A.-L., Zeileis, A., Hothorn, T. (2007). Bias in random forest variable importance measures: illustrations, sources and a solution. *BMC Bioinformatics*, 8, 25. https://doi.org/10.1186/1471-2105-8-25
- Friedman, J. H. (1991). Multivariate adaptive regression splines. *The Annals of Statistics*, 19(1), 1–67. https://doi.org/10.1214/aos/1176347963
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Chapter 15, "Random Forests". https://hastie.su.domains/ElemStatLearn/
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 8.2.1–8.2.2 (bagging, out-of-bag error, random forests).
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 6, "Ensemble Learning and Random Forests".
- scikit-learn developers. Ensembles: forests of randomized trees, user guide. https://scikit-learn.org/stable/modules/ensemble.html#forest
- Ho, T. K. (1998). The random subspace method for constructing decision forests. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 20(8), 832–844. https://doi.org/10.1109/34.709601
- Breiman, L. (1999). Pasting small votes for classification in large databases and on-line. *Machine Learning*, 36, 85–103.
- Louppe, G., Geurts, P. (2012). Ensembles on random patches. *ECML PKDD 2012*, LNCS 7523, 346–361. https://doi.org/10.1007/978-3-642-33460-3_28
