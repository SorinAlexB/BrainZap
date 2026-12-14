# 6.21 Capstone: an end-to-end tabular ML project

> Track: **Core** · Time: ~120 min · Prerequisites: [6.6 Evaluation metrics](../06-evaluation-metrics/README.md), [6.7 Cross-validation and tuning](../07-cross-validation-and-tuning/README.md), [6.5 Logistic regression](../05-logistic-regression/README.md), [6.11 Bagging and random forests](../11-random-forests/README.md), [6.12 Gradient boosting](../12-gradient-boosting/README.md), [6.20 Interpretability](../20-interpretability/README.md)
>
> You will be able to: take a tabular prediction problem from a business question to a final number you can defend: frame it with a metric and a cost, split once, beat honest baselines with a leakage-free pipeline, compare and tune models by cross-validation, find weaknesses by error analysis, choose a decision threshold from costs, and touch the test set exactly once.

**Origin.** There is no single inventor of this workflow. It condenses the practice described in Chapter 2 of Géron (2025) and in the model-assessment chapters of James et al. (2023) and Hastie et al. (2009), and the warning that fixes a protocol before looking at data comes from the cross-validation literature ([6.7](../07-cross-validation-and-tuning/README.md)): the test set is a single-use instrument ([references](#references)).

## Why this matters

Most real ML work is not a new algorithm. It is a sequence of small decisions, each of which can quietly inflate the final number: a scaler fitted on all rows, a threshold picked on the test set, a model chosen because it won the one split you looked at. Individually each is a mistake you now know from earlier chapters. This chapter puts them in one order and shows what the whole thing looks like when done carefully, including the unglamorous result that a plain logistic regression often beats the fancy model.

You will not learn a new method here. You will practise judgment.

## Intuition

Think of the test set as a sealed exam paper. Everything you do before opening it (choosing features, models, hyperparameters, the decision threshold) must be settled using only the training data and cross-validation. You open the envelope once, report the score whatever it is, and stop.

```mermaid
flowchart TD
    A["1 Frame: target, metric, cost, baseline to beat"] --> B["2 Look at the data: types, missing values, leakage"]
    B --> C["3 Split once: train and sealed test"]
    C --> D["4 Baselines: dummy and one simple model"]
    D --> E["5 Pipeline: impute, encode, scale, model"]
    E --> F["6 Compare and tune by cross-validation on train only"]
    F --> G["7 Error analysis on out-of-fold predictions"]
    G -->|"new hypothesis: a feature"| E
    G --> H["8 Choose the threshold from the costs"]
    H --> I["9 Fit on all of train, score test once"]
    I --> J["10 Report with uncertainty, limits, next steps"]
```

The loop from step 7 back to step 5 is how projects improve: errors suggest a feature, cross-validation tells you whether it helped. Every pass through the loop uses only training data.

## The idea, precisely

**Framing.** Write down, before any modelling: what is predicted (the target) and for which rows; what decision the prediction feeds; what each kind of mistake costs; which metric ranks models (a threshold-free one such as ROC-AUC or average precision for comparing models, an expected cost for the final decision); and which simple rule the model must beat. A model that cannot beat "flag nobody" or "flag everybody" has no business value however high its AUC.

**The protocol** has three data roles. *Training data* is the only data you may look at when making any choice. *Cross-validation folds*, cut from the training data, play the part of validation sets ([6.7](../07-cross-validation-and-tuning/README.md)). *Test data* is used once, at the end. Any operation that learns from data (imputing with a median, scaling, one-hot categories, feature selection, a threshold) must be fitted on training folds only. Wrapping them in a scikit-learn `Pipeline` guarantees that.

**Expected cost.** With costs c_FN for a missed positive and c_FP for a false alarm, the average cost of a rule is

```text
cost = (c_FN · FN + c_FP · FP) / n
```

If the model's probabilities are calibrated, flagging a row whenever its probability p satisfies p · c_FN ≥ (1 − p) · c_FP, that is p ≥ c_FP / (c_FN + c_FP), minimizes expected cost. Probabilities from a regularized model are only roughly calibrated, so we pick the threshold by minimizing the measured cost on out-of-fold predictions instead.

## Build it

The helpers are in [`src/churn_project.py`](src/churn_project.py): a synthetic data generator, the preprocessing pipeline, the cost function and threshold search, a per-slice report and a bootstrap interval. The data are synthetic on purpose: no download, and because we wrote the generator we know the true effects and can check whether error analysis finds them. Everything else is ordinary scikit-learn.

### Step 1: frame the problem

A subscription service wants to predict which customers will cancel (`churned = 1`) so that support can call them with a retention offer. An offer costs 1 unit (call time and discount). A churner we fail to contact costs 3 units of lost margin, so c_FN = 3 and c_FP = 1. With calibrated probabilities the cost-optimal rule flags customers with p ≥ 1/(3 + 1) = 0.25. The metrics are ROC-AUC and average precision to compare models, and the expected cost per customer for the final decision. The rules to beat are "flag nobody" (cost c_FN × churn rate) and "flag everybody" (cost c_FP × (1 − churn rate)).

### Step 2: look at the data

```python
import numpy as np
import pandas as pd
from churn_project import (CATEGORICAL, ENGINEERED, NUMERIC, TARGET, add_features, best_threshold,
                           bootstrap_ci, expected_cost, make_churn_data, make_preprocessor, slice_report)

df = make_churn_data(n=4000, seed=0)
print(df.shape, "churn rate", round(df[TARGET].mean(), 3))
print(df.dtypes.astype(str).to_dict())
print("missing share per column:", {c: round(v, 3) for c, v in df.isna().mean().items() if v > 0})
print(df.head(3).to_string())
print("duplicate rows:", int(df.duplicated().sum()))
print(df.groupby("contract")[TARGET].agg(["mean", "size"]).round(3).to_string())
```

Expected output:

```text
(4000, 9) churn rate 0.348
{'tenure_months': 'float64', 'monthly_charge': 'float64', 'support_calls': 'float64', 'usage_hours': 'float64', 'age': 'float64', 'contract': 'str', 'payment': 'str', 'region': 'str', 'churned': 'int64'}
missing share per column: {'usage_hours': 0.077}
   tenure_months  monthly_charge  support_calls  usage_hours   age contract   payment region  churned
0           42.0           30.20            0.0        110.9  38.0   yearly  transfer   east        0
1           72.0           46.53            0.0        161.0  44.0  monthly  transfer   east        0
2           14.0           42.80            1.0        143.2  31.0  monthly      card   east        0
duplicate rows: 0
           mean  size
contract             
monthly   0.490  2216
two_year  0.119   797
yearly    0.216   987
```

Checks to make on any new table: the target rate (here 35%, mildly imbalanced, so accuracy is a poor metric), which columns have missing values and whether missingness is related to the target or to other columns (here `usage_hours` is missing more often for new customers, which we keep as a signal with a missing-value indicator), duplicate rows, and whether any column could not exist at prediction time. This table has no such leak: it contains nothing recorded after the customer's decision. A column such as "cancellation reason" would be a leak and must be dropped.

### Step 3: split once, and seal the test set

```python
from sklearn.model_selection import train_test_split

train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=0)
X, y = train.drop(columns=TARGET), train[TARGET]
print("train", X.shape, "churn", round(y.mean(), 3), "| test", len(test), "rows, churn", round(test[TARGET].mean(), 3), "(not used again until step 9)")
```

Expected output:

```text
train (3200, 8) churn 0.348 | test 800 rows, churn 0.349 (not used again until step 9)
```

The split is stratified so both parts have the same churn rate. If rows were grouped by customer or ordered in time, a random split would be wrong ([6.7](../07-cross-validation-and-tuning/README.md), [6.19](../19-time-series-forecasting/README.md)). Here each row is one customer.

### Step 4: baselines

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

rate = y.mean()
print(f"cost if we flag nobody:    {3 * rate:.3f}")
print(f"cost if we flag everybody: {1 * (1 - rate):.3f}")

def make_pipe(model, numeric=None, scale=True):
    return Pipeline([("prep", make_preprocessor(scale, numeric)), ("model", model)])

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)   # 15 fits per model
scoring = ["roc_auc", "average_precision", "neg_log_loss"]

def cv_report(name, model, data=X):
    r = cross_validate(model, data, y, cv=cv, scoring=scoring)
    print(f"{name:<22} AUC {r['test_roc_auc'].mean():.3f} ± {r['test_roc_auc'].std(ddof=1):.3f}   "
          f"AP {r['test_average_precision'].mean():.3f}   log-loss {-r['test_neg_log_loss'].mean():.3f}")
    return r

cv_report("dummy (prior)", make_pipe(DummyClassifier()))
base = cv_report("logistic regression", make_pipe(LogisticRegression(max_iter=1000)))
```

Expected output:

```text
cost if we flag nobody:    1.045
cost if we flag everybody: 0.652
dummy (prior)          AUC 0.500 ± 0.000   AP 0.348   log-loss 0.646
logistic regression    AUC 0.783 ± 0.013   AP 0.652   log-loss 0.524
```

The dummy model ranks everyone equally (AUC 0.5) and its average precision equals the churn rate: those are the floors. The logistic regression is the baseline the rest of the project must beat. The ± is the standard deviation of the score over the 15 folds, which is a rough scale for differences that are worth noticing: a gain of 0.001 AUC is noise. All imputing, scaling and one-hot encoding happens inside the pipeline, so each fold fits them on its own training part only.

### Step 5: compare models

```python
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

def hgb(**kw):
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3, random_state=0, **kw)

cv_report("random forest", make_pipe(RandomForestClassifier(100, min_samples_leaf=5, random_state=0), scale=False))
cv_report("gradient boosting", make_pipe(hgb(), scale=False))
```

Expected output:

```text
random forest          AUC 0.770 ± 0.013   AP 0.629   log-loss 0.539
gradient boosting      AUC 0.778 ± 0.013   AP 0.649   log-loss 0.530
```

The linear model is at least as good as the tree ensembles on this table. That happens whenever the signal is mostly additive on the log-odds scale, as it is here, and trees need more data to approximate a straight line. Reaching for the most powerful model first is a habit, not a strategy.

### Step 6: tune the flexible model, honestly

Give the boosted model its best chance with a randomized search ([6.7](../07-cross-validation-and-tuning/README.md)), still using only training data.

```python
from sklearn.model_selection import RandomizedSearchCV

space = {"model__learning_rate": [0.02, 0.05, 0.1], "model__max_depth": [2, 3, 4, None],
         "model__max_leaf_nodes": [4, 8, 15, 31], "model__min_samples_leaf": [10, 20, 50, 100],
         "model__l2_regularization": [0.0, 1.0, 10.0]}
search = RandomizedSearchCV(make_pipe(hgb(), scale=False), space, n_iter=15, scoring="roc_auc",
                            cv=StratifiedKFold(5, shuffle=True, random_state=1), random_state=0).fit(X, y)
print("best CV AUC", round(search.best_score_, 3), search.best_params_)
```

Expected output:

```text
best CV AUC 0.781 {'model__min_samples_leaf': 10, 'model__max_leaf_nodes': 4, 'model__max_depth': 4, 'model__learning_rate': 0.05, 'model__l2_regularization': 0.0}
```

The best of 15 settings scores about 0.78, the level of the untuned model and of the logistic regression, no more. That best score is itself slightly optimistic (the best of many noisy scores, as in [6.7](../07-cross-validation-and-tuning/README.md)), so it is not a number to report. Tuning cannot create signal that is not there; its best setting uses small trees (four leaves), which suggests the structure is simple. We keep the logistic regression as the working model and look at its mistakes.

### Step 7: error analysis

Predictions on rows a model has not seen are what matter, so take out-of-fold predictions on the training data: each row is predicted by a model fitted on the other four folds.

```python
oof_pipe = make_pipe(LogisticRegression(max_iter=1000))
oof = cross_val_predict(oof_pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                        method="predict_proba")[:, 1]
thr, cost = best_threshold(y.to_numpy(), oof)
print(f"cost-optimal threshold on out-of-fold scores: {thr:.3f} (theory for calibrated probabilities: 0.250), cost {cost:.3f}")

Xg = X.assign(region_calls=X["region"] + " / calls " + np.where(X["support_calls"] >= 2, "2+", "<2"))
print(slice_report(Xg, y, oof, "region_calls", thr).round(3).to_string())
```

Expected output:

```text
cost-optimal threshold on out-of-fold scores: 0.262 (theory for calibrated probabilities: 0.250), cost 0.438
                    n  churn_rate  mean_score  recall  precision
group                                                           
east / calls 2+   217       0.502       0.496   0.954      0.598
east / calls <2   612       0.281       0.284   0.756      0.481
north / calls 2+  241       0.452       0.466   0.945      0.585
north / calls <2  710       0.286       0.282   0.739      0.463
south / calls 2+  246       0.492       0.545   0.975      0.565
south / calls <2  710       0.313       0.294   0.739      0.484
west / calls 2+   120       0.708       0.536   0.894      0.826
west / calls <2   344       0.273       0.331   0.894      0.442
```

Each row compares a slice's actual churn rate with the model's mean predicted score. For a well-calibrated model they match slice by slice. Most slices are within a few points of each other (small slices are noisy). One is far off: customers in the west region with two or more support calls churn at 71% but are scored 54% on average. The model has no way to express "support calls hurt more in the west" because it has no interaction between those columns. This slice has only 120 customers, so on its own the gap is suggestive, not proof: it is a **hypothesis**, and the way to test it is to add the feature and see whether cross-validation improves. (We generated the data, so we know the effect exists; with real data the same procedure applies, with more caution.) A second hypothesis comes from the contract table in step 2: for month-to-month customers, higher charges might push churn up faster. Add both as row-wise features:

```python
Xf = add_features(X)
feat_numeric = NUMERIC + ENGINEERED
with_feat = cv_report("logreg + 2 features", make_pipe(LogisticRegression(max_iter=1000), feat_numeric), Xf)
diff = with_feat["test_roc_auc"] - base["test_roc_auc"]
print(f"paired AUC gain per fold: mean {diff.mean():.4f}, std {diff.std(ddof=1):.4f}, folds where it helped: {(diff > 0).sum()} of {len(diff)}")
cv_report("boosting + 2 features", make_pipe(hgb(), feat_numeric, scale=False), Xf)
```

Expected output:

```text
logreg + 2 features    AUC 0.787 ± 0.012   AP 0.662   log-loss 0.520
paired AUC gain per fold: mean 0.0041, std 0.0044, folds where it helped: 12 of 15
boosting + 2 features  AUC 0.780 ± 0.013   AP 0.654   log-loss 0.528
```

The engineered features help the linear model in most folds (the differences are paired because both runs use identical folds), by a modest amount. Boosting gains little because trees can already build such interactions themselves, and it still does not catch the logistic regression. The folds are not independent (they share training rows), so the standard deviation of the paired gain understates the real uncertainty: treat this as evidence, not a significance test. The feature stays, because it has a mechanism and a consistent gain.

### Step 8: choose the threshold from the costs

Compute out-of-fold predictions again for the chosen pipeline, then minimize the measured cost.

```python
final_pipe = make_pipe(LogisticRegression(max_iter=1000), feat_numeric)
oof = cross_val_predict(final_pipe, Xf, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                        method="predict_proba")[:, 1]
thr, cv_cost = best_threshold(y.to_numpy(), oof)
print(f"threshold {thr:.3f}, out-of-fold cost {cv_cost:.3f} (flag nobody {3 * rate:.3f}, flag everybody {1 - rate:.3f})")
flagged = oof >= thr
print(f"flags {flagged.mean():.1%} of customers; catches {(flagged & (y == 1)).sum() / (y == 1).sum():.1%} of churners; "
      f"precision {(flagged & (y == 1)).sum() / flagged.sum():.1%}")
```

Expected output:

```text
threshold 0.258, out-of-fold cost 0.438 (flag nobody 1.045, flag everybody 0.652)
flags 55.7% of customers; catches 83.5% of churners; precision 52.3%
```

The cost at the best threshold is the in-sample optimum over the threshold, hence slightly optimistic. It is still far below both baseline rules. In practice report the threshold together with the costs it was derived from, so that it can be recomputed when the costs change.

### Step 9: score the test set, once

Fit on all training rows, apply the preprocessing and threshold fixed above, and compute the final numbers. Nothing is changed after this.

```python
from sklearn.metrics import average_precision_score, roc_auc_score

final_pipe.fit(Xf, y)
Xt, yt = add_features(test.drop(columns=TARGET)), test[TARGET].to_numpy()
p_test = final_pipe.predict_proba(Xt)[:, 1]
cost_fn = lambda yy, pp: expected_cost(yy, (pp >= thr).astype(int))
lo, hi = bootstrap_ci(cost_fn, yt, p_test, n_boot=500, seed=0)
print(f"test ROC-AUC {roc_auc_score(yt, p_test):.3f}, average precision {average_precision_score(yt, p_test):.3f}")
print(f"test cost with our rule {cost_fn(yt, p_test):.3f}  (95% bootstrap interval {lo:.3f} to {hi:.3f})")
print(f"test cost flag nobody {expected_cost(yt, np.zeros(len(yt))):.3f}, flag everybody {expected_cost(yt, np.ones(len(yt))):.3f}")
```

Expected output:

```text
test ROC-AUC 0.778, average precision 0.661
test cost with our rule 0.471  (95% bootstrap interval 0.411 to 0.524)
test cost flag nobody 1.046, flag everybody 0.651
```

Compare the test numbers with the cross-validation ones from steps 7 and 8: they agree within the noise of an 800-row test set, which is what an honest pipeline should give. If the test score were much worse, the likely causes are leakage in the cross-validation, an unlucky test set, or a split that differs from production. The bootstrap interval is wide because 800 customers are few: report it with the point estimate. And do not go back to "improve" the model now; once you adapt to the test set it is a validation set and you have no sealed one left.

### Step 10: what the model uses

A quick check that the model relies on sensible features, using permutation importance ([6.20](../20-interpretability/README.md)) on a held-out part of the training data. It touches no test rows.

```python
from sklearn.inspection import permutation_importance

Xa, Xb, ya, yb = train_test_split(Xf, y, test_size=0.25, stratify=y, random_state=1)
m = make_pipe(LogisticRegression(max_iter=1000), feat_numeric).fit(Xa, ya)
pi = permutation_importance(m, Xb, yb, scoring="roc_auc", n_repeats=20, random_state=0)
for j in np.argsort(-pi.importances_mean):
    print(f"{Xb.columns[j]:<22} {pi.importances_mean[j]:7.4f} ± {pi.importances_std[j]:.4f}")
```

Expected output:

```text
contract                0.1540 ± 0.0193
tenure_months           0.0970 ± 0.0135
support_calls           0.0169 ± 0.0066
west_many_calls         0.0147 ± 0.0026
payment                 0.0092 ± 0.0034
monthly_excess_charge   0.0039 ± 0.0039
region                  0.0016 ± 0.0014
monthly_charge          0.0002 ± 0.0023
age                    -0.0001 ± 0.0004
usage_hours            -0.0003 ± 0.0007
```

Contract type, tenure and support calls lead, as the generator says they should; `age`, which is pure noise in this data, is at zero within its spread. The excess-charge feature is within its own spread, so its inclusion is only weakly supported; the west-region feature is clearly used. This is a check on the model, not a causal claim: it says what the model leans on, not what would change churn ([6.20](../20-interpretability/README.md)).

## Use it

Scikit-learn can also tune the decision threshold by cross-validation. `TunedThresholdClassifierCV` refits the model on folds, finds the threshold that maximizes a scorer on the held-out parts and refits on all data. We give it our cost as a scorer and compare with the threshold we chose by hand:

```python
from sklearn.metrics import make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV

cost_scorer = make_scorer(expected_cost, greater_is_better=False, response_method="predict")
tuned = TunedThresholdClassifierCV(make_pipe(LogisticRegression(max_iter=1000), feat_numeric), scoring=cost_scorer,
                                   cv=StratifiedKFold(5, shuffle=True, random_state=0), refit=True,
                                   thresholds=np.linspace(0.05, 0.95, 91), response_method="predict_proba").fit(Xf, y)
print(f"sklearn threshold {tuned.best_threshold_:.3f}, CV cost {-tuned.best_score_:.3f}; ours {thr:.3f}, {cv_cost:.3f}")
p_sk = tuned.predict_proba(Xt)[:, 1]
print(f"test cost with sklearn's rule {expected_cost(yt, tuned.predict(Xt)):.3f}")
```

Expected output:

```text
sklearn threshold 0.260, CV cost 0.440; ours 0.258, 0.438
test cost with sklearn's rule 0.469
```

Both procedures minimize the same measured cost on cross-validated predictions, so the thresholds land in the same neighbourhood and the costs differ only by how the threshold grid and the folds are cut. This comparison happens after step 9, so we show it but did not use the test number to choose anything.

## Project template and rubric

To run your own project, copy this skeleton into a notebook and fill in each heading, in order.

```text
1. Question: who acts on the prediction, and what do they do differently?
2. Target and rows: definition, time of prediction, population.
3. Costs and metric: cost of each error type; ranking metric; decision metric; the trivial rules to beat.
4. Data audit: types, missing values, duplicates, leakage check, groups or time order.
5. Split: stratified / grouped / time-ordered; test set sealed (write down the date you sealed it).
6. Baselines: dummy and one simple model, with cross-validated scores and their spread.
7. Pipeline: every learned step inside the Pipeline.
8. Comparison and tuning: only on training folds; report the spread, not just the mean.
9. Error analysis: out-of-fold errors by slice; each hypothesis tested by cross-validation.
10. Threshold: chosen from costs on out-of-fold predictions.
11. Test: one run, with an uncertainty interval, next to the baselines.
12. Limits: what the data cannot tell, distribution shift, what to monitor.
```

A rubric to grade it (each item 0, 1 or 2):

| Criterion | 2 points means |
|---|---|
| Framing | Target, cost of each error and the rule to beat are stated before modelling |
| Leakage | Every learned step is inside the pipeline; the data audit checked for post-outcome columns |
| Split | Matches how the model will be used (random, grouped or time-ordered); test set unused until the end |
| Baselines | A dummy and a simple model are scored with the same folds as the others |
| Model comparison | Several models compared with repeated cross-validation, spread reported |
| Tuning | Done inside training data only; the best-of-many optimism is acknowledged |
| Error analysis | Slices examined, each hypothesis tested rather than assumed |
| Threshold | Chosen from costs on held-out predictions, not on the test set |
| Final test | Scored once; reported with an interval and compared with the baselines |
| Communication | Limits and next steps are stated; no causal claims from importances |

## Common mistakes

- **Tuning on the test set in small steps.** Looking at the test score after each change turns it into a validation set. Decide everything first; open it once.
- **Fitting preprocessing on all the data.** Imputation medians, scalers and encoders learn from data. Fit them inside the pipeline so they see only training folds.
- **Choosing the threshold on the test set.** The threshold is a hyperparameter. Choose it from costs on out-of-fold predictions.
- **Reporting only the mean CV score.** Without the spread across folds you cannot tell a real gain from noise. Use repeated folds and, for model comparisons, paired differences.
- **Skipping the baselines.** A 0.78 AUC means nothing until you know that a dummy gets 0.5 and a plain logistic regression gets 0.78. Compare the cost with the trivial rules too.
- **Treating one small slice as a finding.** A gap in 120 rows is a hypothesis. Turn it into a feature or a question and test it with cross-validation.

## Summary

- Start with the decision, the cost of each error and the trivial rules to beat; choose a ranking metric for models and an expected cost for the decision.
- Split once. Everything that learns from data lives inside a `Pipeline`, fitted on training folds only.
- Compare models with repeated cross-validation and report the spread; a simple model often matches or beats a tuned complex one.
- Error analysis on out-of-fold predictions produces hypotheses (features to add); cross-validation decides whether they help.
- Choose the threshold by minimizing cost on out-of-fold predictions, not by default 0.5 and not on the test set.
- Score the test set once, report an interval, and compare with the baselines. Importances describe the model, not the world.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2, "End-to-End Machine Learning Project".
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Chapter 5, "Resampling Methods".
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Section 7.10, "Cross-Validation" (including the correct and incorrect ways to do it). https://hastie.su.domains/ElemStatLearn/
- Ambroise, C., McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *Proceedings of the National Academy of Sciences*, 99(10), 6562–6566. https://doi.org/10.1073/pnas.102102699
- Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, 973–978.
- scikit-learn developers. Pipelines and composite estimators; Tuning the decision threshold for class prediction, user guides. https://scikit-learn.org/stable/modules/compose.html
