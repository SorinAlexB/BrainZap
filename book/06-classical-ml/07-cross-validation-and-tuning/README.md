# 6.7 Cross-validation and hyperparameter tuning

> Track: **Core** · Time: ~100 min · Prerequisites: [6.1 What learning from data means](../01-what-is-learning/README.md), [6.3 Bias, variance, and overfitting](../03-bias-variance-and-overfitting/README.md), [6.4 Regularization](../04-regularization/README.md), [6.6 Evaluation metrics](../06-evaluation-metrics/README.md)
>
> You will be able to: build k-fold and stratified k-fold splits that match scikit-learn's, estimate a model's error and its standard error by cross-validation, compute leave-one-out error for least squares from a single fit, spot and remove leakage between folds, tune hyperparameters by grid and random search, pick a simpler model with the one-standard-error rule, report an honest final score with nested cross-validation, and build a small cost-aware AutoML that searches model families and hyperparameters together.

**Origin.** Mervyn Stone ([Stone 1974](#references)) and Seymour Geisser ([Geisser 1975](#references)) formalized cross-validation for choosing and assessing predictive models in the mid-1970s. The danger of selecting features on all the data before cross-validating was shown on gene-expression data by Ambroise and McLachlan ([2002](#references)), and the optimism of reporting the best of many cross-validated scores by Varma and Simon ([2006](#references)) and Cawley and Talbot ([2010](#references)). Bergstra and Bengio ([2012](#references)) showed why random search usually beats grid search.

## Why this matters

Every model in this part has knobs that training does not set: the penalty α of ridge regression, the polynomial degree, the k of k-nearest neighbours, the depth of a tree. You choose them by comparing scores on data the model did not train on. With one train/validation split, that score depends heavily on which rows happened to land in validation, so you may pick the wrong knob. And if any step, even a harmless-looking feature filter, sees the validation rows, the score is a lie: later in this chapter a model scores 100% by cross-validation on labels that are pure coin flips. Cross-validation done right gives you a less noisy estimate, an error bar, and a final number you can defend.

## Intuition

Hold-out validation ([6.1](../01-what-is-learning/README.md)) spends part of the data on scoring and never trains on it. **k-fold cross-validation** lets every row take a turn at both jobs. With k = 5:

```mermaid
flowchart TB
    subgraph R1[Round 1]
        a1[test] --- b1[train] --- c1[train] --- d1[train] --- e1[train]
    end
    subgraph R2[Round 2]
        a2[train] --- b2[test] --- c2[train] --- d2[train] --- e2[train]
    end
    subgraph R5[Round 5]
        a5[train] --- b5[train] --- c5[train] --- d5[train] --- e5[test]
    end
    R1 --> R2 -->|"... rounds 3, 4"| R5
```

Cut the rows into 5 folds. Train on 4 folds, score on the fifth, and repeat so each fold is the test fold once. Average the 5 scores. Every row is scored exactly once, by a model that never saw it, and every model trained on 80% of the data.

Tuning adds a loop around this: for each candidate setting of the knobs, run the 5 rounds and average; keep the setting with the best average. Two traps come with it. First, anything learned from data (a scaler's mean, a selected feature, an imputed value) must be learned inside each round, from the training folds only. Second, the winning average is the maximum of many noisy numbers, so it is optimistic; an honest estimate needs data that played no part in the choice.

## The idea, precisely

**k-fold CV.** Split the n row indices into k disjoint folds F₁, ..., F_k of nearly equal size (n mod k of them get one extra row). For fold j, fit the model on all rows not in F_j, giving f̂⁽⁻ʲ⁾, and compute the loss on F_j. The CV estimate is

```text
CV_k = Σⱼ (|F_j| / n) · Lⱼ,     Lⱼ = (1/|F_j|) Σ_{i in F_j} loss(yᵢ, f̂⁽⁻ʲ⁾(xᵢ))
```

which, for a per-row loss, is just the average loss over all n rows of their out-of-fold predictions. scikit-learn's `cross_val_score` returns the k numbers Lⱼ and you usually report their plain mean, which is the same when the folds are equal in size.

**What it estimates.** CV_k estimates the expected test error of the *procedure* "fit this model class on about n(k − 1)/k rows", not the error of the one model you will finally train on all n rows. Because each fit sees less data than the final model, CV is slightly pessimistic; the gap shrinks as k grows. k = n is **leave-one-out CV (LOOCV)**: almost unbiased, but n fits. k = 5 or 10 is the usual compromise ([James et al. 2023](#references), section 5.1.4).

**Its standard error.** A common error bar treats the k fold scores as independent:

```text
SE = s / √k,      s = sample standard deviation of L₁, ..., L_k
```

They are not independent (any two training sets share most of their rows), and Bengio and Grandvalet ([2004](#references)) proved that no unbiased estimator of the variance of CV_k exists. Treat SE as a rough yardstick for "is this difference bigger than the noise", not as an exact confidence interval.

**Stratified folds.** For classification, make each fold's class proportions match the whole data set. With 5% positives and random folds, some folds would get few positives and their precision or recall would be noise. Stratification removes this source of variance.

**LOOCV for least squares in one fit.** Let H = X(XᵀX)⁻¹Xᵀ be the hat matrix of least squares with design matrix X (a column of ones plus the features), so ŷ = Hy, and let hᵢ = Hᵢᵢ be the leverage of row i. Removing row i and refitting changes its prediction in a closed form (the Sherman-Morrison formula applied to XᵀX), and the leave-one-out residual is

```text
yᵢ − ŷ⁽⁻ⁱ⁾ᵢ = (yᵢ − ŷᵢ) / (1 − hᵢ)        so     LOOCV = (1/n) Σᵢ ((yᵢ − ŷᵢ) / (1 − hᵢ))²
```

([James et al. 2023](#references), equation 5.2). High-leverage rows, whose fit pulls ŷᵢ toward yᵢ, get their residuals inflated the most. The same derivation works for ridge regression, with H = X(XᵀX + αD)⁻¹Xᵀ where D is the identity matrix except for a 0 in the intercept's position (the intercept is not penalized); that is how `RidgeCV` gets leave-one-out error for many values of α from one matrix decomposition.

**Leakage.** Cross-validation is valid only if each fold's test rows had no influence on its model. Any data-dependent step (scaling, imputation, feature selection, target encoding from [5.5](../../05-data-science/05-feature-engineering/README.md), oversampling) is part of the model and must be refit inside every fold. The classic failure: choose the features most correlated with y using all rows, then cross-validate. The test rows helped choose the features, so the features fit their noise ([Hastie et al. 2009](#references), section 7.10.2). Rows that are not independent leak too: several rows from one patient, one user, or one photo burst should share a fold (group k-fold), and in time-ordered data the test fold must come after the training data (forward-chaining splits).

**Hyperparameter search.** A **grid search** cross-validates every combination of listed values; a 3 × 6 grid with 5 folds costs 90 fits plus one final refit. A **random search** draws each setting from a distribution, such as α log-uniform on [10⁻³, 10³]. If only a few knobs matter (usually true), a 3 × 3 grid tries 3 distinct values of the important knob in 9 trials, while 9 random trials try 9. And if a fraction q of the search space is "good", the chance that at least one of t independent random trials lands in it is

```text
P(hit) = 1 − (1 − q)ᵗ      e.g. q = 0.05, t = 60:  1 − 0.95⁶⁰ ≈ 0.954
```

whatever the number of knobs ([Bergstra and Bengio 2012](#references)).

**The one-standard-error rule.** Scores of nearby settings often differ by less than their SE. Pick the simplest model (largest penalty, lowest degree) whose CV score is within one SE of the best ([James et al. 2023](#references), section 6.1.3). You give up a difference you cannot distinguish from noise and gain a model that is more stable and cheaper.

**Selection bias and nested CV.** If you try m settings, the best CV score is the maximum of m noisy estimates. Even when all m settings are equally good, the maximum is above their common true value: the more you try, the more optimistic it gets. The fix is **nested cross-validation**: an outer loop of k folds, and inside each outer training set a complete tuning run (an inner CV). Each outer test fold scores a model whose settings were chosen without it, so the average of the outer scores estimates the error of the whole procedure "tune, then refit" ([Varma and Simon 2006](#references); [Cawley and Talbot 2010](#references)). The settings may differ between outer folds; that is fine, because it is the procedure being assessed. In practice: tune with CV on the training set, report once on a held-out test set, or run nested CV when data are too few for a test set.

```mermaid
flowchart LR
    D[all data] --> O["outer fold j: train part"]
    D --> T["outer fold j: test part"]
    O --> I["inner k-fold CV over all candidates"]
    I --> B[best setting]
    B --> F[refit on outer train part]
    F --> S["score on outer test part"]
    T --> S
```

## Build it

The code is in [`src/cv_scratch.py`](src/cv_scratch.py). Every function takes folds as a list of `(train_indices, test_indices)` pairs, the same thing scikit-learn's splitters produce, so the two can be swapped and compared.

### Step 1: folds by hand

```python
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import KFold, StratifiedKFold
from cv_scratch import fold_sizes, kfold_indices, stratified_kfold_indices

print("fold sizes, n=10, k=3:", fold_sizes(10, 3))
for train, test in kfold_indices(10, 3):
    print("train", train, "test", test)

same = all(np.array_equal(a[1], b[1]) for a, b in zip(kfold_indices(10, 3), KFold(3).split(np.zeros(10))))
print("matches KFold(3):", same)
```

Expected output:

```text
fold sizes, n=10, k=3: [4, 3, 3]
train [4 5 6 7 8 9] test [0 1 2 3]
train [0 1 2 3 7 8 9] test [4 5 6]
train [0 1 2 3 4 5 6] test [7 8 9]
matches KFold(3): True
```

Unshuffled folds are contiguous blocks, so if the file is sorted (by date, by class, by hospital) each fold is a different population. Shuffle unless the order is the point, as in time series. Now stratification, on the breast cancer data (212 malignant, 357 benign):

```python
Xb, yb = load_breast_cancer(return_X_y=True)
plain = kfold_indices(len(yb), 5)
strat = stratified_kfold_indices(yb, 5)
print("malignant per test fold, plain:     ", np.array([(yb[te] == 0).sum() for _, te in plain]))
print("malignant per test fold, stratified:", np.array([(yb[te] == 0).sum() for _, te in strat]))
sk = StratifiedKFold(5).split(Xb, yb)
print("matches StratifiedKFold(5):", all(np.array_equal(a[1], b[1]) for a, b in zip(strat, sk)))
```

Expected output:

```text
malignant per test fold, plain:      [68 49 40 29 26]
malignant per test fold, stratified: [43 43 42 42 42]
matches StratifiedKFold(5): True
```

The unshuffled plain folds swing from 68 malignant tumours to 26 because the file happens to have more malignant cases near the top. The stratified folds hold 42 or 43 each, 37% of every fold, like the whole data set. Our splitter decides how many of each class every fold gets by dealing the sorted labels round-robin, which is the same rule scikit-learn uses, so the folds are identical.

### Step 2: one split is noisy, k folds less so

We estimate the test MSE of linear regression on the diabetes data (442 patients, 10 features, [6.2](../02-linear-regression/README.md)) twenty times with different random seeds: once with a single 80/20 split, once with 5-fold CV, once with 10-fold CV.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from cv_scratch import cross_val_scores, summarize

X, y = load_diabetes(return_X_y=True)
lin = LinearRegression()
estimates = {"single 80/20 split": [], "5-fold CV": [], "10-fold CV": []}
for seed in range(20):
    test = kfold_indices(len(y), 5, shuffle=True, seed=seed)[0]      # one fold as a 20% hold-out
    estimates["single 80/20 split"].append(cross_val_scores(lin, X, y, [test], mean_squared_error)[0])
    estimates["5-fold CV"].append(cross_val_scores(lin, X, y, kfold_indices(len(y), 5, True, seed), mean_squared_error).mean())
    estimates["10-fold CV"].append(cross_val_scores(lin, X, y, kfold_indices(len(y), 10, True, seed), mean_squared_error).mean())
for name, v in estimates.items():
    print(f"{name:>18}: mean {np.mean(v):6.0f}, spread over seeds (sd) {np.std(v):5.0f}, range {min(v):.0f} to {max(v):.0f}")

scores = cross_val_scores(lin, X, y, kfold_indices(len(y), 5, True, 0), mean_squared_error)
mean, se = summarize(scores)
print("one 5-fold run, fold MSEs:", scores.round(0), f"-> {mean:.0f} +- {se:.0f} (1 SE)")
```

Expected output:

```text
single 80/20 split: mean   3101, spread over seeds (sd)   357, range 2456 to 3880
         5-fold CV: mean   3009, spread over seeds (sd)    28, range 2970 to 3083
        10-fold CV: mean   3000, spread over seeds (sd)    18, range 2959 to 3028
one 5-fold run, fold MSEs: [2933. 3027. 2943. 2768. 3248.] -> 2984 +- 78 (1 SE)
```

With one hold-out split, the estimate moves with the seed by a standard deviation of 357 (from 2,456 to 3,880); two analysts with different seeds could rank two models differently. Averaging over folds cuts the seed-to-seed spread to 28. Be careful what this spread measures: it is the variation due to *how this one data set was cut*. The uncertainty about the error on new patients is larger, and the SE of ±78 from the fold scores is the better rough guide to it.

### Step 3: leave-one-out from a single fit

```python
import time

from sklearn.model_selection import LeaveOneOut, cross_val_score
from cv_scratch import loocv_mse_linear

t0 = time.perf_counter()
fast = loocv_mse_linear(X, y)
t_fast = time.perf_counter() - t0
t0 = time.perf_counter()
slow = -cross_val_score(lin, X, y, cv=LeaveOneOut(), scoring="neg_mean_squared_error").mean()
t_slow = time.perf_counter() - t0
print(f"LOOCV MSE from one fit: {fast:.6f}")
print(f"LOOCV MSE from 442 fits: {slow:.6f}")
print(f"agree: {np.isclose(fast, slow)}, one fit is about {t_slow / t_fast:.0f}x faster (varies)")
```

Expected output (the speed-up in the last line varies by machine and run):

```text
LOOCV MSE from one fit: 3001.752847
LOOCV MSE from 442 fits: 3001.752847
agree: True, one fit is about 1342x faster (varies)
```

The two agree to every printed digit, which is the identity of the previous section at work. The speed-up, typically hundreds to a few thousand times, comes from the algebra, not from clever code: one QR decomposition replaces 442 fits.

### Step 4: leakage, or how to score 100% on coin flips

Fifty patients, 5,000 features of pure noise, and labels assigned by a coin flip, so no model can beat 50% on new patients. Recipe: keep the 100 features most correlated with the label, then fit logistic regression ([6.5](../05-logistic-regression/README.md)). We cross-validate the recipe twice: once selecting features on all 50 rows before splitting, once repeating the selection inside each training fold.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from cv_scratch import cv_with_selection

rng = np.random.default_rng(0)
X_noise = rng.normal(size=(50, 5000))
y_coin = rng.permutation(np.repeat([0, 1], 25))
folds_noise = stratified_kfold_indices(y_coin, 5, shuffle=True, seed=0)
for inside in (False, True):
    acc = cv_with_selection(LogisticRegression(), X_noise, y_coin, folds_noise, 100, accuracy_score, inside)
    label = "selection inside each fold" if inside else "selection on all rows first"
    print(f"{label:>28}: fold accuracies {acc}, mean {acc.mean():.2f}")
```

Expected output:

```text
 selection on all rows first: fold accuracies [1. 1. 1. 1. 1.], mean 1.00
  selection inside each fold: fold accuracies [0.6 0.4 0.7 0.5 0.6], mean 0.56
```

Among 5,000 noise features, some correlate with the coin flips of all 50 patients by chance, including the 10 in each test fold. Selected on all rows, those features carry the test labels into training, and the "validated" accuracy is perfect. Selected inside each fold, they carry no information about the test rows, and the accuracy is what it should be: a coin flip, 0.56 ± noise from just 10 test patients per fold. Nothing in the leaky number looked suspicious except that it was too good.

### Step 5: grid search, the one-SE rule, and a final test score

We tune a pipeline of scaling, polynomial features ([6.3](../03-bias-variance-and-overfitting/README.md)) and ridge regression ([6.4](../04-regularization/README.md)) on the diabetes data. A quarter of the patients go into a test set that the search never sees. The scorer returns negative MSE so that higher is better, as in scikit-learn.

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from cv_scratch import one_standard_error_choice, param_grid, search

perm = np.random.default_rng(0).permutation(len(y))
tr, te = perm[:331], perm[331:]
X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]

pipe = make_pipeline(StandardScaler(), PolynomialFeatures(include_bias=False), Ridge())
grid = {"polynomialfeatures__degree": [1, 2, 3], "ridge__alpha": [0.01, 0.1, 1, 10, 100, 1000]}
candidates = param_grid(grid)
cv5 = kfold_indices(len(y_tr), 5, shuffle=True, seed=0)


def neg_mse(y_true, y_pred):
    return -mean_squared_error(y_true, y_pred)


results = search(pipe, candidates, X_tr, y_tr, cv5, neg_mse)
print(f"{len(candidates)} candidates x 5 folds = {5 * len(candidates)} fits")
print(f"{'degree':>6} {'alpha':>7} {'CV RMSE':>8} {'CV MSE':>7} {'SE':>5}")
for r in results[:6]:
    p = r["params"]
    print(f"{p['polynomialfeatures__degree']:>6} {p['ridge__alpha']:>7} {np.sqrt(-r['mean']):>8.2f} {-r['mean']:>7.0f} {r['se']:>5.0f}")
```

Expected output:

```text
18 candidates x 5 folds = 90 fits
degree   alpha  CV RMSE  CV MSE    SE
     1      10    54.39    2958   173
     1       1    54.53    2974   182
     1     0.1    54.60    2981   188
     1    0.01    54.61    2983   189
     1     100    55.14    3040   183
     2     100    56.66    3211   209
```

Degree 1 wins, and the top five rows are within one SE (about 175 MSE units) of the best; they are statistically tied. The quadratic and cubic models, with 65 and 285 features for 331 patients, do worse even with a strong penalty. The one-SE rule picks the simplest of the near-ties: here "simplest" means lowest degree first, then largest α.

```python
choice = one_standard_error_choice(results, lambda p: (-p["polynomialfeatures__degree"], p["ridge__alpha"]))
print("best by CV:", results[0]["params"])
print("one-SE choice:", choice["params"])
for name, params in [("best", results[0]["params"]), ("one-SE", choice["params"])]:
    final = make_pipeline(StandardScaler(), PolynomialFeatures(include_bias=False), Ridge())
    final.set_params(**params).fit(X_tr, y_tr)
    print(f"{name:>6}: test RMSE {np.sqrt(mean_squared_error(y_te, final.predict(X_te))):.2f}")
```

Expected output:

```text
best by CV: {'polynomialfeatures__degree': 1, 'ridge__alpha': 10}
one-SE choice: {'polynomialfeatures__degree': 1, 'ridge__alpha': 100}
  best: test RMSE 56.78
one-SE: test RMSE 56.14
```

The test set is used once, at the end, for the setting already chosen. Its RMSE comes from 111 patients and carries its own noise; it is the number you report, not a reason to go back and change the choice. Here the one-SE model also happens to do slightly better on the test set; with 111 patients a difference of 0.6 in RMSE is well inside the noise, so it proves nothing either way.

### Step 6: the winner's curse and nested CV

On the diabetes data the best CV score is only slightly optimistic, because the 18 candidates are few and most of them are similar. The bias grows with the number of candidates and shrinks with the amount of data. A small, deliberately extreme case: 80 rows, 30 noise features, coin-flip labels, and 50 candidates, each a different random set of 3 features for logistic regression. Treating the feature set as a hyperparameter is exactly what feature-selection searches do.

```python
from cv_scratch import ColumnSubsetClassifier, nested_cv

rng = np.random.default_rng(1)
X_n, y_n = rng.normal(size=(80, 30)), rng.integers(0, 2, 80)
subsets = [{"columns": tuple(sorted(rng.choice(30, 3, replace=False).tolist()))} for _ in range(50)]
flat = search(ColumnSubsetClassifier(), subsets, X_n, y_n, stratified_kfold_indices(y_n, 5, True, 0), accuracy_score)
print(f"best of 50 CV accuracies: {flat[0]['mean']:.3f}  (columns {flat[0]['params']['columns']})")
print(f"median of 50 CV accuracies: {np.median([r['mean'] for r in flat]):.3f}")

outer = stratified_kfold_indices(y_n, 5, True, 1)
outer_scores, chosen = nested_cv(ColumnSubsetClassifier(), subsets, X_n, y_n, outer, 5, accuracy_score)
print(f"nested CV accuracy: {outer_scores.mean():.3f}, outer folds {outer_scores}")
print("columns chosen in the outer folds:", [c["columns"] for c in chosen])
```

Expected output:

```text
best of 50 CV accuracies: 0.625  (columns (3, 4, 18))
median of 50 CV accuracies: 0.531
nested CV accuracy: 0.475, outer folds [0.5    0.375  0.5    0.4375 0.5625]
columns chosen in the outer folds: [(3, 4, 18), (3, 4, 18), (3, 8, 17), (1, 22, 27), (1, 17, 25)]
```

The labels are independent of the features, so every candidate's true accuracy is exactly 50%, yet the best of 50 CV scores claims 62.5%. Nested CV, whose outer folds never took part in the choice, reports 47.5%, chance within the noise of 80 rows, and the five outer folds pick four different "best" feature sets, a sign that the choice was noise. On real data the gap is usually smaller, but it is never zero, and it is largest exactly when you have tried many things on little data.

### Step 7: random search

The same ridge pipeline, but α is drawn log-uniformly from [10⁻³, 10³] and the degree uniformly from {1, 2, 3}, for 18 trials, the same budget as the grid:

```python
from cv_scratch import prob_random_search_hits, sample_params

space = {
    "polynomialfeatures__degree": lambda g: int(g.integers(1, 4)),
    "ridge__alpha": lambda g: float(10 ** g.uniform(-3, 3)),
}
random_results = search(pipe, sample_params(space, 18, seed=0), X_tr, y_tr, cv5, neg_mse)
best_r = random_results[0]
print("random search best:", {k: round(v, 3) for k, v in best_r["params"].items()}, f"CV RMSE {np.sqrt(-best_r['mean']):.2f}")
print("grid search best:  ", results[0]["params"], f"CV RMSE {np.sqrt(-results[0]['mean']):.2f}")
alphas_tried = sorted({round(r["params"]["ridge__alpha"], 3) for r in random_results if r["params"]["polynomialfeatures__degree"] == 1})
print("distinct alphas tried at degree 1:", len(alphas_tried), "(the grid tried 6)")
for t in (10, 30, 60, 100):
    print(f"P(at least one of {t:>3} trials in the best 5%) = {prob_random_search_hits(0.05, t):.3f}")
```

Expected output:

```text
random search best: {'polynomialfeatures__degree': 1, 'ridge__alpha': 10.562} CV RMSE 54.39
grid search best:   {'polynomialfeatures__degree': 1, 'ridge__alpha': 10} CV RMSE 54.39
distinct alphas tried at degree 1: 8 (the grid tried 6)
P(at least one of  10 trials in the best 5%) = 0.401
P(at least one of  30 trials in the best 5%) = 0.785
P(at least one of  60 trials in the best 5%) = 0.954
P(at least one of 100 trials in the best 5%) = 0.994
```

Random search does not need you to guess where on the α axis the good region is, and adding trials refines every axis at once. Grids are fine for one or two knobs you understand; for more, sample.



### Step 8: the vast search effect and target shuffling

Step 6 showed the winner's curse for 50 candidates. The general name is the **vast search effect** (also called data snooping or selection bias): whenever you try many models, features, subgroups or hyperparameters on one data set and report the best, the best score is biased upward, and the bias grows with the number of things tried. Nothing is wrong with any single score; the fault is in the selection. The remedy has two parts: keep a **sealed holdout** that is touched once, after all choices are made, and use **target shuffling** to learn what a search of this size produces by luck alone.

Target shuffling is a permutation test ([3.11](../../03-probability-and-statistics/11-hypothesis-testing/README.md)) for the whole pipeline. Permute y so that any relation to X is destroyed, rerun the *entire* search (every candidate, every fold, the pick of the best), and record the best score. Repeat. The result is the distribution of "best of this search on pure noise". Your real best score is believable only if it sits far in the upper tail of that distribution. The p-value is (1 + number of shuffled scores at least as large) / (1 + number of shuffles). Shuffling only the final model would miss the search and understate the null.

```python
from sklearn.model_selection import permutation_test_score
from target_shuffle import best_of, cv_accuracy, empirical_p, fold_ids, random_subsets, shuffle_null

rng_s = np.random.default_rng(0)
X_s, y_s = rng_s.normal(size=(100, 40)), rng_s.integers(0, 2, 100)      # pure noise
folds_s = fold_ids(100, 5, 0)
subs_s = random_subsets(40, 3, 200, seed=0)

best_s, cols_s, scores_s = best_of(X_s, y_s, subs_s, folds_s)
print(f"one pre-chosen model: CV accuracy {cv_accuracy(X_s, y_s, (0, 1, 2), folds_s):.3f}")
print(f"typical (mean) of 200 models: {scores_s.mean():.3f}   best of 200: {best_s:.3f} (columns {cols_s})")

null_s = shuffle_null(X_s, y_s, subs_s, folds_s, n_shuffles=100, seed=1)
print(f"best-of-200 on shuffled labels: mean {null_s.mean():.3f}, 95th percentile {np.quantile(null_s, 0.95):.3f}")
print(f"target-shuffling p-value for the best model: {empirical_p(best_s, null_s):.3f}")

# the same idea for one fixed model with scikit-learn
rng_r = np.random.default_rng(1)
X_r = rng_r.normal(size=(150, 5))
for label, y_r in [("noise labels ", rng_r.integers(0, 2, 150)), ("real signal  ", (X_r[:, 0] > 0).astype(int))]:
    sc, _, pv = permutation_test_score(LogisticRegression(), X_r, y_r, cv=5, n_permutations=100, random_state=0)
    print(f"permutation_test_score, {label}: accuracy {sc:.3f}, p = {pv:.3f}")
```

Expected output:

```text
one pre-chosen model: CV accuracy 0.570
typical (mean) of 200 models: 0.494   best of 200: 0.620 (columns (2, 3, 33))
best-of-200 on shuffled labels: mean 0.639, 95th percentile 0.670
target-shuffling p-value for the best model: 0.861
permutation_test_score, noise labels : accuracy 0.533, p = 0.337
permutation_test_score, real signal  : accuracy 0.967, p = 0.010
```

The single model chosen in advance scores around chance, as an honest score should. The best of 200 looks like a finding, yet it is within the range that shuffled labels produce, so its p-value is not small; the reported number would have convinced nobody who knew how many models were tried. For one fixed model, `permutation_test_score` does the same job: it refits on shuffled labels and tells you whether the real accuracy is out of reach of luck. Report how many things you tried, hold out data you never used for any choice, and prefer nested CV (Step 6) when the search is part of the pipeline.

### Step 9: how good are the estimators themselves?

Every estimate of test error is itself a random number with a bias and a spread. We can measure both in a simulation, where the truth is known: draw 200 training sets of n = 100 points from the same source, fit a cubic polynomial to each, and compute (a) the **true test error** of that fit from 100,000 fresh points, and four estimates of it that use only the 100 training points: a **validation set** (a random half to fit, the other half to score), **5-fold CV**, **10-fold CV** and **LOOCV** (from the hat-matrix shortcut of Step 3). The code is in [`cv_bias_variance.py`](src/cv_bias_variance.py). The same experiment is then repeated at n = 30, where each fit sees much less data.

```python
from cv_bias_variance import study

for n_rows in (100, 30):
    res = study(n=n_rows, n_sets=200, n_fresh=100_000, degree=3, seed=0)
    true_err = res["true"]
    print(f"n = {n_rows}: mean true test error of the full-data fit = {true_err.mean():.4f}")
    print(f"  {'estimator':>10} {'mean':>8} {'bias':>8} {'sd':>8}")
    for name in ("validation", "5-fold", "10-fold", "loocv"):
        est = res[name]
        print(f"  {name:>10} {est.mean():8.4f} {est.mean() - true_err.mean():+8.4f} {est.std(ddof=1):8.4f}")
```

Expected output:

```text
n = 100: mean true test error of the full-data fit = 0.2676
   estimator     mean     bias       sd
  validation   0.2757  +0.0081   0.0602
      5-fold   0.2691  +0.0015   0.0373
     10-fold   0.2677  +0.0000   0.0358
       loocv   0.2665  -0.0011   0.0353
n = 30: mean true test error of the full-data fit = 0.3004
   estimator     mean     bias       sd
  validation   0.3832  +0.0828   0.2413
      5-fold   0.3194  +0.0189   0.1044
     10-fold   0.3164  +0.0160   0.0981
       loocv   0.3079  +0.0075   0.0929
```

Three things to read from the table. First, the **bias**. A CV estimate scores a model trained on only part of the data, and a model trained on less data is usually a little worse, so the estimates sit at or slightly above the true error of the model trained on everything (LOOCV's tiny negative bias at n = 100 is simulation noise). The validation set, which trains on only half, is the most biased (at n = 30 the cubic has a hard time with 15 points). 5-fold trains on 80%, 10-fold on 90%, and LOOCV on all but one, so their bias is smaller in that order, give or take simulation noise.

Second, the **spread**. The validation estimate is far more variable, with a standard deviation about 1.7 times that of the CV estimates at n = 100 and about 2.5 times at n = 30: it uses one random half for fitting and the other half for scoring, so a lucky or unlucky split moves it a lot. Averaging over folds is what shrinks the spread.

Third, **LOOCV is not the winner on variance**, whatever its low bias suggests. The n models it fits differ by one training point each, so their prediction errors are almost the same number viewed n times: averaging n highly correlated values does not reduce the variance the way averaging independent ones would. In this experiment LOOCV and 10-fold have nearly the same standard deviation (LOOCV is no better, even though it does n times the work of a single fit and, for models without a shortcut, up to n/10 times the work of 10-fold). The correlation argument says LOOCV's variance can be larger than k-fold's for unstable learners; with the smooth cubic here it is not, so treat the claim "LOOCV has much higher variance" as learner-dependent rather than a law. The practical rule survives: k = 5 or 10 gives bias and variance close to LOOCV's at a fraction of the cost, and a single validation split is the worst of the four on both counts.

### Step 10: when training data does not look like production (train-dev set)

A model trained on plentiful web data may be used on app data, where inputs look different and labelled rows are scarce. Two things can make the test error high, and they need different cures: **overfitting** (the model fits its training rows too closely) and **data mismatch** (the model is fine on data like its training data but production data are different). A random validation split cannot tell them apart. Add a fourth set:

- **train**: most of the web rows, used to fit;
- **train-dev**: web rows held out from fitting, same distribution as train;
- **dev** and **test**: app rows only, because that is what you will be judged on.

Compare three error rates. If train-dev error is far above train error, the model overfits. If dev error is far above train-dev error, the data differ. Our synthetic task has the same labelling rule on both sides (a wavy boundary, with 5% of labels flipped, so no model can beat 5%), but the app inputs are shifted into a region where the web data is thin:

```python
from cv_scratch import diagnose_errors, make_web_app
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def make_sets(shift):
    (X_web, y_web), (X_app, y_app) = make_web_app(shift=shift)
    X_fit, X_td, y_fit, y_td = train_test_split(X_web, y_web, test_size=0.2, random_state=0)       # train, train-dev
    X_extra, X_rest, y_extra, y_rest = train_test_split(X_app, y_app, test_size=0.5, random_state=0)  # app rows for training
    X_dev, X_test, y_dev, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0)    # dev, test
    return X_fit, y_fit, X_td, y_td, X_extra, y_extra, X_dev, y_dev

def error(model, X, y):
    return 1 - model.score(X, y)

for shift in (0.0, 2.5):
    X_fit, y_fit, X_td, y_td, X_extra, y_extra, X_dev, y_dev = make_sets(shift)
    for name, n_rows, leaf in (("overfit-prone (300 rows, leaf 1)", 300, 1), ("regularized (all rows, leaf 5)", len(y_fit), 5)):
        rf = RandomForestClassifier(100, min_samples_leaf=leaf, random_state=0).fit(X_fit[:n_rows], y_fit[:n_rows])
        e = [error(rf, X_fit[:n_rows], y_fit[:n_rows]), error(rf, X_td, y_td), error(rf, X_dev, y_dev)]
        print(f"shift {shift}  {name:34s} train {e[0]:.3f}  train-dev {e[1]:.3f}  dev {e[2]:.3f}  -> {diagnose_errors(*e, floor=0.05)}")
```

Expected output:

```text
shift 0.0  overfit-prone (300 rows, leaf 1)   train 0.000  train-dev 0.126  dev 0.100  -> ['variance']
shift 0.0  regularized (all rows, leaf 5)     train 0.054  train-dev 0.103  dev 0.060  -> ['none above tolerance']
shift 2.5  overfit-prone (300 rows, leaf 1)   train 0.000  train-dev 0.126  dev 0.267  -> ['variance', 'data mismatch']
shift 2.5  regularized (all rows, leaf 5)     train 0.054  train-dev 0.103  dev 0.233  -> ['data mismatch']
```

With no shift, the regularized model is fine and the small-data one shows pure variance (its dev error tracks its train-dev error). With the shift, the regularized model's dev error jumps although train-dev stays at the 10% it had: data mismatch, not overfitting. More regularization would not help, because the problem is not the model's fit to its training distribution. Two remedies, tried on the shifted data:

```python
from sklearn.linear_model import LogisticRegression

X_fit, y_fit, X_td, y_td, X_extra, y_extra, X_dev, y_dev = make_sets(2.5)
rf = lambda: RandomForestClassifier(100, min_samples_leaf=5, random_state=0)
print(f"web only                    dev error {error(rf().fit(X_fit, y_fit), X_dev, y_dev):.3f}")

# importance weighting: weight each web row by how app-like it is, w = p(app | x) / p(web | x)
domain = LogisticRegression().fit(np.vstack([X_fit, X_extra]), np.r_[np.zeros(len(X_fit)), np.ones(len(X_extra))])
p_app = domain.predict_proba(X_fit)[:, 1]
w = p_app / (1 - p_app) * len(X_fit) / len(X_extra)
print(f"effective sample size of the weights: {w.sum() ** 2 / (w ** 2).sum():.0f} of {len(w)} web rows")
print(f"importance-weighted web     dev error {error(rf().fit(X_fit, y_fit, sample_weight=w), X_dev, y_dev):.3f}")

# add the few labelled app rows to the training set
both = rf().fit(np.vstack([X_fit, X_extra]), np.r_[y_fit, y_extra])
print(f"web + {len(y_extra)} app rows          dev error {error(both, X_dev, y_dev):.3f}")
```

Expected output:

```text
web only                    dev error 0.233
effective sample size of the weights: 118 of 3200 web rows
importance-weighted web     dev error 0.247
web + 300 app rows          dev error 0.093
```

Importance weighting cannot help here: there are almost no web rows in the app region to up-weight, so the effective sample size collapses to about 3% of the rows. It works when the two distributions overlap (a mild shift) and fails when the production data live where the training data are absent. Adding 300 real app rows fixes most of the gap, because it supplies the missing region. The practical lesson is to put production-like data in dev and test from day one, and to collect or synthesize more of it for training.

### Step 11: successive halving

A grid or random search trains every candidate on the full data, though most are visibly bad after a fraction of the work. **Successive halving** (Jamieson and Talwalkar 2016) spends the budget unevenly. Start *n* configurations on a small budget *b* (rows, epochs, trees). Keep the best 1/η of them (η = 3 is typical), give the survivors η times more budget, and repeat until one remains. Each round costs about the same, n·b, because the number of survivors shrinks by the factor by which the budget grows:

```text
round r (0, 1, 2, ...):   n_r = n / η^r configurations,   budget b_r = b · η^r,   cost n_r · b_r = n · b
```

With n = 27, η = 3, b = 39 rows: rounds of (27 × 39), (9 × 117), (3 × 351) and (1 × 1053). The total is four full-data fits' worth of work. We compare halving with random search that spends the same total on fully trained candidates (so only four), tuning an RBF SVM on digits over C and γ, each on a log scale:

```python
from sklearn.datasets import load_digits
from sklearn.svm import SVC
from cv_scratch import halving_schedule, successive_halving

Xd, yd = load_digits(return_X_y=True)
Xd = Xd / 16
X_fit, X_rest, y_fit, y_rest = train_test_split(Xd, yd, test_size=0.4, random_state=0)
X_sel, X_fin, y_sel, y_fin = train_test_split(X_rest, y_rest, test_size=0.5, random_state=0)   # select / final report

def evaluate(cfg, budget):
    """Train on the first `budget` rows, score on the selection set."""
    return SVC(C=cfg["C"], gamma=cfg["gamma"]).fit(X_fit[: int(budget)], y_fit[: int(budget)]).score(X_sel, y_sel)

full = len(X_fit)
b0 = full // 27
print("schedule (configs, rows):", halving_schedule(27, 3, b0))

halving_final, random_final = [], []
for seed in range(20):
    rng = np.random.default_rng(seed)
    cfgs = [{"C": 10 ** rng.uniform(-2, 3), "gamma": 10 ** rng.uniform(-6, 1)} for _ in range(27)]
    out = successive_halving(evaluate, cfgs, eta=3, min_budget=b0)
    n_full_fits = int(out["cost"] // (b0 * 27))                          # same total cost, spent on full-data fits
    best_random = max(cfgs[:n_full_fits], key=lambda c: evaluate(c, b0 * 27))
    final = lambda c: SVC(C=c["C"], gamma=c["gamma"]).fit(X_fit[: b0 * 27], y_fit[: b0 * 27]).score(X_fin, y_fin)
    halving_final.append(final(out["best"]))
    random_final.append(final(best_random))
print(f"total cost: {out['cost']:.0f} row-fits = {n_full_fits} fits on {b0 * 27} rows")
print(f"final accuracy, mean of 20 searches: halving {np.mean(halving_final):.3f}, random {np.mean(random_final):.3f}")
print("halving better / worse in", int(np.sum(np.array(halving_final) > random_final)), "/", int(np.sum(np.array(halving_final) < random_final)), "of 20")
```

Expected output:

```text
schedule (configs, rows): [(27, 39), (9, 117), (3, 351), (1, 1053)]
total cost: 4212 row-fits = 4 fits on 1053 rows
final accuracy, mean of 20 searches: halving 0.991, random 0.893
halving better / worse in 13 / 0 of 20
```

Halving examines 27 configurations for the price of four, so it is far likelier to include a good (C, γ) pair; the cost is that an early, small-budget ranking can mislead (a configuration that needs more data to shine may be dropped), which is why η is not set too high. **Hyperband** (Li et al. 2017) hedges against that risk by running several halving brackets, from many configurations with tiny budgets to few configurations with large ones, and keeping the best result.

### Step 12: a tiny AutoML

**AutoML** automates the choices a practitioner makes by hand: which model family to use, and with which hyperparameters. Thornton et al. (2013) named this the **combined algorithm selection and hyperparameter optimisation** problem (CASH): find the family A and settings λ that minimise the cross-validated error of A with settings λ. It is the hyperparameter search of Steps 5 to 11 with one more discrete choice on top, and it inherits every warning from this chapter: more candidates means a more optimistic winner (Step 6), and every trial must be scored by cross-validation with the preprocessing inside the fold.

`automl` in [`src/tiny_automl.py`](src/tiny_automl.py) searches four families: logistic regression, k-nearest neighbours, a random forest and gradient boosting. Each family's hyperparameters are a point in a unit cube that decodes to real settings (a log scale for `C` and the learning rate, an integer range for the number of trees), and a trial is scored by 3-fold cross-validation. A real system budgets wall-clock seconds. To keep the results reproducible here, each trial has a deterministic **cost in units** that grows like fit time does (a forest of 200 trees of depth 20 costs 40 units, a logistic regression 1), and the budget is in those units. The measured seconds are recorded but never used to decide anything.

Two strategies get the same budget. **Random** picks a family uniformly and a configuration uniformly. **Frugal** follows the idea of FLAML (Wang et al. 2021, a fast and lightweight AutoML library): start every family at its *cheapest* configuration, then spend trials where the recent improvement per unit cost is largest, moving each family's best configuration by random steps, so costly configurations are only tried for families that have shown they are worth it. A family that stays well behind the leader (after at least three trials, since its cheapest setting is a poor judge) is ignored. The data are synthetic: 25 features, with a linear rule plus noise deciding the class, so the right answer is a linear model and the nearest-neighbour, forest and boosting families have to work against the grain. We hold out 40% of the rows for an honest final score.

```python
from sklearn.model_selection import train_test_split
from tiny_automl import automl, build

rng = np.random.default_rng(0)
w_true = rng.normal(size=25)
Xa = rng.normal(size=(900, 25))
ya = (Xa @ w_true + 0.8 * rng.normal(size=900) > 0).astype(int)
Xs, Xh, ys, yh = train_test_split(Xa, ya, test_size=0.4, random_state=0)       # search data / held out

budget = 30
print(f"{'strategy':8s} {'seed':>4s} {'winner':>7s} {'CV error':>9s} {'held-out':>9s} {'trials':>7s}  trials per family")
summary = {}
for strategy in ("random", "frugal"):
    cv_errs, held_errs = [], []
    for seed in range(5):
        res = automl(Xs, ys, budget, strategy, seed)
        best = res.best
        held = 1 - build(best.family, best.params, seed).fit(Xs, ys).score(Xh, yh)
        cv_errs.append(best.error)
        held_errs.append(held)
        print(f"{strategy:8s} {seed:4d} {best.family:>7s} {best.error:9.3f} {held:9.3f} {len(res.trials):7d}  {dict(sorted(res.counts().items()))}")
    summary[strategy] = (np.mean(cv_errs), np.mean(held_errs))
for strategy, (cv_e, held_e) in summary.items():
    print(f"{strategy:8s} mean over 5 seeds: CV error {cv_e:.3f}, held-out error {held_e:.3f}")
```

```text
strategy seed  winner  CV error  held-out  trials  trials per family
random      0  logreg     0.074     0.072       9  {'gb': 2, 'knn': 2, 'logreg': 3, 'rf': 2}
random      1      gb     0.176     0.222       7  {'gb': 2, 'knn': 4, 'rf': 1}
random      2  logreg     0.063     0.072      17  {'gb': 2, 'knn': 6, 'logreg': 7, 'rf': 2}
random      3  logreg     0.054     0.069      16  {'gb': 5, 'knn': 8, 'logreg': 3}
random      4  logreg     0.061     0.075       6  {'gb': 2, 'knn': 1, 'logreg': 2, 'rf': 1}
frugal      0  logreg     0.074     0.092      33  {'gb': 3, 'knn': 3, 'logreg': 24, 'rf': 3}
frugal      1  logreg     0.076     0.072      32  {'gb': 3, 'knn': 3, 'logreg': 23, 'rf': 3}
frugal      2  logreg     0.061     0.072      32  {'gb': 3, 'knn': 3, 'logreg': 23, 'rf': 3}
frugal      3  logreg     0.046     0.072      31  {'gb': 3, 'knn': 3, 'logreg': 22, 'rf': 3}
frugal      4  logreg     0.059     0.075      30  {'gb': 3, 'knn': 3, 'logreg': 21, 'rf': 3}
random   mean over 5 seeds: CV error 0.086, held-out error 0.102
frugal   mean over 5 seeds: CV error 0.063, held-out error 0.077
```

At the same budget of 30 cost units the random search runs between 6 and 17 trials, because a draw of a large forest or boosted ensemble eats the budget. It still finds the logistic regression in most seeds, but in one seed it never tries it at all in its 7 trials and settles for a boosted model with a 22% held-out error. The frugal search runs about 30 trials: it tries each family's cheapest configuration, finds that logistic regression is far ahead after a few trials, and spends most of the remaining budget refining its single hyperparameter, with just enough trials elsewhere to rule the other families out. Its held-out error is lower on average, but the gap in the means comes entirely from that one random-search seed (in the other four, both strategies end near 0.07, and frugal seed 0, at 0.092, is worse than random seed 0, at 0.072). Five seeds on one dataset is weak evidence: the aim is to show the mechanism, not to rank the strategies. The last two columns show the winner's curse of Step 6: the cross-validated error of the winner (0.06 for the frugal search) is lower than its error on the held-out rows (0.08), so the score reported by the search is optimistic and the held-out figure is the one to quote. The leaderboard of a single run shows the winner in context:

```python
res = automl(Xs, ys, budget, "frugal", seed=0)
print(f"{len(res.trials)} trials, {res.spent:.1f} of {budget} cost units spent")
print("best CV error per family:", {k: round(v, 3) for k, v in sorted(res.best_by_family().items())})
for t in res.leaderboard(3):
    params = {k: round(v, 3) if isinstance(v, float) else v for k, v in t.params.items()}
    print(f"  {t.family:7s} error {t.error:.3f} cost {t.cost:5.1f}  {params}")
```

```text
33 trials, 29.4 of 30 cost units spent
best CV error per family: {'gb': 0.246, 'knn': 0.217, 'logreg': 0.074, 'rf': 0.239}
  logreg  error 0.074 cost   1.0  {'C': 0.088}
  logreg  error 0.074 cost   1.0  {'C': 0.157}
  logreg  error 0.076 cost   1.0  {'C': 0.1}
```

The same job with a real AutoML library is a few lines. FLAML and auto-sklearn (Feurer et al. 2015, which adds meta-learning and ensembling of the best models) are not installed in this book's environment, so the code is shown only:

```python
# no-run: needs `pip install flaml`
from flaml import AutoML

automl_run = AutoML()
automl_run.fit(Xs, ys, task="classification", time_budget=60, metric="accuracy")   # budget in seconds
print(automl_run.best_estimator, automl_run.best_config)
```

Whatever the tool, treat its output as a strong baseline and a source of ideas, not as a final answer: look at which family won and why, check the winner on data it never saw, and remember that automated search over data that leaks will find the leak faster than a person would.

## Use it

scikit-learn's splitters and search classes do all of the above. Because our folds are plain index arrays, we can hand them to scikit-learn and get the same numbers.

```python
from scipy.stats import loguniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score

sk_scores = cross_val_score(lin, X, y, cv=kfold_indices(len(y), 5, True, 0), scoring="neg_mean_squared_error")
print("cross_val_score equals ours:", np.allclose(-sk_scores, scores))

gs = GridSearchCV(pipe, grid, cv=cv5, scoring="neg_mean_squared_error").fit(X_tr, y_tr)
ours = {tuple(sorted(r["params"].items())): r["mean"] for r in results}
diff = max(abs(ours[tuple(sorted(p.items()))] - s)
           for p, s in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"]))
print("GridSearchCV best:", gs.best_params_, "| same table as ours:", diff < 1e-9)
print(f"refit on the full training set, test RMSE {np.sqrt(mean_squared_error(y_te, gs.predict(X_te))):.2f}")

rs = RandomizedSearchCV(pipe, {"polynomialfeatures__degree": [1, 2, 3], "ridge__alpha": loguniform(1e-3, 1e3)},
                        n_iter=18, cv=cv5, scoring="neg_mean_squared_error", random_state=0).fit(X_tr, y_tr)
print("RandomizedSearchCV best:", {**rs.best_params_, "ridge__alpha": round(float(rs.best_params_["ridge__alpha"]), 3)}, f"CV RMSE {np.sqrt(-rs.best_score_):.2f}")
```

Expected output:

```text
cross_val_score equals ours: True
GridSearchCV best: {'polynomialfeatures__degree': 1, 'ridge__alpha': 10} | same table as ours: True
refit on the full training set, test RMSE 56.78
RandomizedSearchCV best: {'polynomialfeatures__degree': 1, 'ridge__alpha': 4.136} CV RMSE 54.45
```

`GridSearchCV` refits the best setting on the whole training set (`refit=True`), so `gs.predict` uses the model trained on all 331 rows. `RandomizedSearchCV` draws from SciPy distributions with its own random generator, so its trials differ from ours; the conclusion does not. Nested CV is one line: pass the search object itself to `cross_val_score`, and every outer fold runs a full inner search.

```python
inner = KFold(5, shuffle=True, random_state=0)
outer_cv = KFold(5, shuffle=True, random_state=1)
nested = cross_val_score(GridSearchCV(pipe, grid, cv=inner, scoring="neg_mean_squared_error"),
                         X, y, cv=outer_cv, scoring="neg_mean_squared_error")
print(f"nested CV RMSE on all 442 patients: {np.sqrt(-nested.mean()):.2f}")
```

Expected output:

```text
nested CV RMSE on all 442 patients: 55.08
```

When rows are not independent or not exchangeable, use the splitter that respects the structure:

```python
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

groups = np.repeat(np.arange(6), 2)                  # 6 patients, 2 rows each
for train, test in GroupKFold(3).split(np.zeros(12), groups=groups):
    print("test patients", np.unique(groups[test]), "| shared with train:", set(groups[test]) & set(groups[train]))
for train, test in TimeSeriesSplit(3).split(np.zeros(12)):
    print("train", train, "test", test)
```

Expected output:

```text
test patients [2 5] | shared with train: set()
test patients [1 4] | shared with train: set()
test patients [0 3] | shared with train: set()
train [0 1 2] test [3 4 5]
train [0 1 2 3 4 5] test [6 7 8]
train [0 1 2 3 4 5 6 7 8] test [ 9 10 11]
```

`GroupKFold` keeps all rows of a patient in one fold, so the model is always scored on people it has never seen. `TimeSeriesSplit` trains on the past and tests on the next block, never the reverse. Other tools worth knowing: `RepeatedStratifiedKFold` for repeated CV, `cross_validate` for several metrics and the training scores at once, and `RidgeCV` (leave-one-out from one decomposition, as in Step 3) and `LogisticRegressionCV` (a warm-started path of C values per fold).

`HalvingRandomSearchCV` is the library version of Step 11. It cross-validates each configuration on a growing subsample, with the same schedule. Check ours against it (the resource is the number of training rows, capped by the size of a CV training fold, here 1,077 of the 1,347 rows):

```python
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (unlocks the class)
from sklearn.model_selection import HalvingRandomSearchCV

hs = HalvingRandomSearchCV(SVC(), {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-6, 1e1)},
                           n_candidates=27, factor=3, min_resources=b0, max_resources=1077, cv=5, random_state=0)
hs.fit(np.vstack([X_fit, X_sel]), np.r_[y_fit, y_sel])
print("sklearn candidates per round:", hs.n_candidates_)
print("sklearn rows per round:      ", hs.n_resources_)
print("same schedule as ours:", list(zip(hs.n_candidates_, hs.n_resources_)) == halving_schedule(27, 3, b0))
```

Expected output:

```text
sklearn candidates per round: [27, 9, 3, 1]
sklearn rows per round:       [39, 117, 351, 1053]
same schedule as ours: True
```

## Common mistakes

- **Validating on the wrong distribution.** If dev and test rows come from the web data but production is the app, the score is a promise about the wrong population. Draw dev and test from production, and keep a train-dev slice to separate overfitting from mismatch.
- **Preprocessing before splitting.** Scaling, imputing, selecting features, target-encoding or oversampling on all rows leaks the test folds into training. Put every data-dependent step in a `Pipeline` and cross-validate the pipeline.
- **Reporting the best CV score as the model's performance.** It is the winner of a contest among noisy scores and is biased upward. Report a held-out test score or a nested CV score.
- **Tuning on the test set.** Looking at test scores to change a setting turns the test set into a validation set; its score is then optimistic too. Decide everything with CV on the training data, then evaluate once.
- **Random folds on grouped or time-ordered data.** Rows of the same user in train and test, or tomorrow's data in the training set, inflate the score. Use `GroupKFold` or `TimeSeriesSplit`.
- **Over-reading small differences.** Two settings 0.3 SE apart are a tie. Use the one-SE rule or a paired comparison over the same folds before calling a winner.

## Summary

- k-fold CV trains on k − 1 folds and scores on the held-out one, k times; every row is scored once by a model that never saw it. k = 5 or 10 is standard; stratify for classification.
- The fold scores give a rough standard error s/√k; no unbiased variance estimate for CV exists, so treat it as a yardstick.
- For least squares, LOOCV = mean(((yᵢ − ŷᵢ)/(1 − hᵢ))²) from a single fit.
- Every data-dependent step belongs inside the CV loop; leakage can turn coin flips into a perfect score.
- Tune by grid search for one or two knobs and random search for more; prefer the simplest setting within one SE of the best; report a held-out test or nested CV score, never the best CV score.
- The vast search effect: the best of many tried models is optimistically biased even though each model's score is honest. Use a sealed holdout and target shuffling (rerun the whole search on permuted labels, compare the real best score with that null) or `permutation_test_score` for one fixed model.
- Bias and variance of CV estimators can be measured against a known truth: a validation split is the most biased (it trains on half) and by far the most variable; 5-fold and 10-fold are close to LOOCV in bias, and LOOCV, which averages n highly correlated fits, has about the same variance as 10-fold rather than a smaller one. Use k = 5 or 10.
- When training data differ from production, carve a train-dev set from the training distribution: dev error far above train-dev error means data mismatch, train-dev far above train means overfitting. Take dev and test from production data.
- AutoML is combined algorithm selection and hyperparameter optimisation (CASH): a search over families and their settings, scored by cross-validation. A cost-frugal search (the FLAML idea) starts each family cheap and spends trials where the gain per unit cost is highest; the winner's score is still optimistic, so report a held-out figure.
- Successive halving keeps the best 1/η of the configurations and multiplies the budget by η each round, so n configurations cost about as much as log_η n full fits; Hyperband runs several such brackets.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. *Journal of the Royal Statistical Society, Series B*, 36(2), 111–147. https://doi.org/10.1111/j.2517-6161.1974.tb00994.x
- Geisser, S. (1975). The predictive sample reuse method with applications. *Journal of the American Statistical Association*, 70(350), 320–328. https://doi.org/10.1080/01621459.1975.10479865
- Ambroise, C., McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *Proceedings of the National Academy of Sciences*, 99(10), 6562–6566. https://doi.org/10.1073/pnas.102102699
- Bengio, Y., Grandvalet, Y. (2004). No unbiased estimator of the variance of K-fold cross-validation. *Journal of Machine Learning Research*, 5, 1089–1105.
- Varma, S., Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91. https://doi.org/10.1186/1471-2105-7-91
- Cawley, G. C., Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
- Bergstra, J., Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281–305.
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Section 7.10, "Cross-Validation" (7.10.2, "The Wrong and Right Way to Do Cross-validation").
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 5.1, "Cross-Validation"; section 6.1.3, "Choosing the Optimal Model".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2, "End-to-End Machine Learning Project" (cross-validation, grid and randomized search, train-dev sets and data mismatch, halving search).
- scikit-learn user guide: Cross-validation: evaluating estimator performance; Tuning the hyper-parameters of an estimator. https://scikit-learn.org/stable/modules/cross_validation.html
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 2, section "Selection Bias" (vast search effect, data snooping, and target shuffling).
- Ojala, M., Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research*, 11, 1833–1863.
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 5.1.4 (bias-variance trade-off for k-fold cross-validation), Section 5.1.2 (the validation set approach).
- Thornton, C., Hutter, F., Hoos, H. H., Leyton-Brown, K. (2013). Auto-WEKA: combined selection and hyperparameter optimization of classification algorithms. *Proceedings of KDD 2013*, 847–855. https://doi.org/10.1145/2487575.2487629
- Wang, C., Wu, Q., Weimer, M., Zhu, E. (2021). FLAML: a fast and lightweight AutoML library. *Proceedings of MLSys 2021*. https://arxiv.org/abs/1911.04706
- Feurer, M., Klein, A., Eggensperger, K., Springenberg, J., Blum, M., Hutter, F. (2015). Efficient and robust automated machine learning. *Advances in Neural Information Processing Systems 28*.
- Gift, N., Deza, A. (2021). *Practical MLOps*. O'Reilly. Chapter 5, "AutoML and KaizenML" (AutoML, FLAML).
- Jamieson, K., Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. *Proceedings of AISTATS*, PMLR 51, 240–248.
- Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., Talwalkar, A. (2017). Hyperband: a novel bandit-based approach to hyperparameter optimization. *Journal of Machine Learning Research*, 18(185), 1–52.
- Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., Lawrence, N. D. (eds.) (2009). *Dataset Shift in Machine Learning*. MIT Press.
