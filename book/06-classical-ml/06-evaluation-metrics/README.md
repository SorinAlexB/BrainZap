# 6.6 Evaluation metrics

> Track: **Core** · Time: ~115 min · Prerequisites: [6.5 Logistic regression](../05-logistic-regression/README.md), [3.2 Conditional probability and Bayes' rule](../../03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)
>
> You will be able to: choose and use heuristic benchmarks (including per stratum), compute a confusion matrix, precision, recall, F1, ROC and precision-recall curves, ROC-AUC, average precision, log-loss, the Brier score, and a calibration table from scratch, match scikit-learn on every one, choose a decision threshold from error costs, and say which metric fits which question.

**Origin.** ROC curves come from signal detection theory, developed for radar and psychophysics in the 1950s; Green and Swets's 1966 book made them standard ([Green and Swets 1966](#references)). Hanley and McNeil showed in 1982 that the area under the ROC curve equals the probability that a random positive is ranked above a random negative, the Wilcoxon–Mann–Whitney statistic ([Hanley and McNeil 1982](#references)). Precision and recall come from information retrieval; the F-measure is derived from van Rijsbergen's effectiveness measure ([van Rijsbergen 1979](#references)). Glenn Brier proposed his score for weather forecasts in 1950 ([Brier 1950](#references)).

## Why this matters

A fraud model with 95% accuracy sounds good until you learn that 95% of transactions are legitimate, so predicting "not fraud" every time also scores 95%. Picking the wrong metric is one of the most common ways to ship a useless model, or to throw away a good one. The metric is the definition of "better" that every comparison, hyperparameter search, and A/B test in this part will optimize, so it must match the decision the model supports: who to investigate, what probability to quote, which ten results to show first.

## Intuition

A classifier that outputs a score can make two kinds of mistakes, and every metric is a way of counting or weighing them:

| | predicted positive | predicted negative |
| --- | --- | --- |
| **actually positive** | true positive (TP) | false negative (FN), a miss |
| **actually negative** | false positive (FP), a false alarm | true negative (TN) |

For fraud: a miss lets a fraud through, a false alarm annoys a customer. Raise the threshold and you get fewer false alarms and more misses; lower it and the reverse. There is no threshold-free count of mistakes, which is why some metrics fix a threshold (precision, recall, F1), some sweep all of them (ROC-AUC, average precision), and some skip thresholds and judge the probabilities themselves (log-loss, Brier score, calibration).

## The idea, precisely

### Counts at one threshold

With n = TP + FP + FN + TN examples:

```text
accuracy    = (TP + TN) / n
precision   = TP / (TP + FP)      of the flagged cases, the fraction that are real
recall      = TP / (TP + FN)      of the real cases, the fraction flagged  (also: sensitivity, true-positive rate)
specificity = TN / (TN + FP)      of the negatives, the fraction left alone
FPR         = FP / (FP + TN) = 1 − specificity      (false-positive rate)
F_β         = (1 + β²) · P · R / (β² · P + R)
F1          = 2PR / (P + R)       the harmonic mean of precision and recall
```

The harmonic mean is dominated by the smaller of the two, so F1 is high only when both are. F₂ weights recall more (missing a case is worse), F₀.₅ weights precision more. When a ratio is 0/0 (for example, precision when nothing is flagged), scikit-learn reports 0 and warns.

**Base rates matter.** Precision depends on how common positives are. By Bayes' rule ([3.2](../../03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)), precision = recall·π / (recall·π + FPR·(1 − π)) for prevalence π. A test with 90% recall and 5% FPR has precision 0.9·0.01 / (0.9·0.01 + 0.05·0.99) ≈ 15% when π = 1%. Recall and FPR do not depend on π; precision and accuracy do.

**Several classes.** Compute per-class precision, recall, and F1 by treating each class in turn as "positive" against the rest, then average: **macro** (plain mean, every class counts equally, so rare classes matter), **weighted** (mean weighted by class frequency), or **micro** (pool all TP, FP, FN first; for single-label problems micro precision = micro recall = accuracy).

### Choosing a threshold from costs

If the probabilities are calibrated (next section) and a false positive costs c_FP while a false negative costs c_FN, flagging a case with probability p has expected cost (1 − p)·c_FP, and not flagging it costs p·c_FN. Flag when p·c_FN > (1 − p)·c_FP, that is when

```text
p > c_FP / (c_FP + c_FN)
```

With a miss ten times as costly as a false alarm, the threshold is 1/11 ≈ 0.09, not 0.5. The default 0.5 is only right when both errors cost the same.

### Curves over all thresholds

Sort examples by score, highest first, and lower the threshold one distinct score at a time. Each step moves some examples into "predicted positive" and gives a new (FPR, TPR) and (recall, precision) point.

- **ROC curve**: TPR against FPR, from (0, 0) (flag nothing) to (1, 1) (flag everything). A random score gives the diagonal; a perfect one goes straight up to (0, 1).
- **ROC-AUC**: the area under it. Its meaning, proved by Hanley and McNeil: AUC = P(s⁺ > s⁻) + ½P(s⁺ = s⁻) for a randomly chosen positive score s⁺ and negative score s⁻. So it measures *ranking* quality, ignores the threshold, does not change if you apply any increasing function to the scores, and is not affected by the base rate. It can be computed from ranks: if R⁺ is the sum of the positives' ranks (1 = lowest score, ties get the average rank), then AUC = (R⁺ − n⁺(n⁺ + 1)/2) / (n⁺n⁻).
- **Precision-recall curve**: precision against recall. Unlike ROC it changes with the base rate, and that is its point: on rare-positive problems it shows how many false alarms come with each catch. **Average precision (AP)** summarizes it as AP = Σₖ (Rₖ − Rₖ₋₁)·Pₖ over thresholds k, a step-function area. (scikit-learn deliberately does not use the trapezoid rule here, which would be optimistic.) A random score has AP about equal to the prevalence π, not 0.5.

### Judging probabilities

A model can rank well and still quote bad probabilities. Three tools:

- **Log-loss** (cross-entropy), −(1/n)Σ[yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)], the loss logistic regression minimizes. It punishes confident mistakes without bound.
- **Brier score**, (1/n)Σ(pᵢ − yᵢ)², the mean squared error of the probabilities; bounded between 0 and 1.

Both are **proper scoring rules**: in expectation they are minimized by reporting the true probability, so a model cannot game them by hedging or by overstating confidence.

- **Calibration**: among all cases given p ≈ 0.3, about 30% should be positive. A **reliability table** bins predictions (say into [0, 0.1), [0.1, 0.2), ...) and compares each bin's mean prediction with its fraction of positives. The **expected calibration error (ECE)** is the size-weighted average gap. ECE depends on the binning and is a diagnostic, not a proper score.

### Regression metrics, briefly

MAE = mean |y − ŷ| (robust to outliers, in the units of y; minimized by the median), RMSE = √(mean (y − ŷ)²) (punishes big errors; minimized by the mean), and R² = 1 − SS_res/SS_tot from [6.2](../02-linear-regression/README.md). Report the one that matches the cost of errors in your application, and always next to a baseline such as predicting the training mean.

## Build it

The code is in [`src/metrics_scratch.py`](src/metrics_scratch.py). The data: 6,000 synthetic transactions, about 5% positive, from `make_classification`, split in half. We fit a logistic regression and use its probabilities as scores.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=6000, n_features=10, n_informative=4, weights=[0.95],
                           flip_y=0.01, class_sep=2.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
model = LogisticRegression().fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
print("test class counts:", np.bincount(y_te), f"prevalence {y_te.mean():.3f}")
```

```text
test class counts: [2836  164] prevalence 0.055
```

### Step 1: the accuracy paradox and the confusion matrix

```python
from metrics_scratch import confusion_matrix_scratch

y_hat = (p >= 0.5).astype(int)
print("accuracy, always predict 0:", round(np.mean(y_te == 0), 3))
print("accuracy, model at 0.5:    ", round(np.mean(y_te == y_hat), 3))
print(confusion_matrix_scratch(y_te, y_hat))
```

```text
accuracy, always predict 0: 0.945
accuracy, model at 0.5:     0.955
[[2821   15]
 [ 119   45]]
```

The model beats the trivial baseline by one percentage point of accuracy, which sounds like nothing. The confusion matrix (rows: truth, columns: prediction) tells the real story: of 164 positives it catches 45 and misses 119, with 15 false alarms.

### Step 2: precision, recall, and the threshold

```python
from metrics_scratch import binary_counts, precision_recall_fbeta

print(f"{'thr':>5} {'TP':>4} {'FP':>4} {'FN':>4} {'precision':>9} {'recall':>6} {'F1':>5}")
for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]:
    pred = (p >= t).astype(int)
    tp, fp, fn, _ = binary_counts(y_te, pred)
    prec, rec, f1 = precision_recall_fbeta(y_te, pred)
    print(f"{t:>5} {tp:>4} {fp:>4} {fn:>4} {prec:>9.3f} {rec:>6.3f} {f1:>5.3f}")
```

```text
  thr   TP   FP   FN precision recall    F1
 0.05  121  554   43     0.179  0.738 0.288
  0.1   99  268   65     0.270  0.604 0.373
  0.2   74   90   90     0.451  0.451 0.451
  0.3   58   49  106     0.542  0.354 0.428
  0.5   45   15  119     0.750  0.274 0.402
  0.7   30    3  134     0.909  0.183 0.305
```

Lowering the threshold trades precision for recall, one row at a time. F1 peaks near 0.2 here. Which row is "best" is a business question. With misses costing ten times as much as false alarms, the cost rule says flag when p > 1/11:

```python
def total_cost(t, c_fp=1.0, c_fn=10.0):
    tp, fp, fn, _ = binary_counts(y_te, (p >= t).astype(int))
    return c_fp * fp + c_fn * fn

for t in [1 / 11, 0.2, 0.5]:
    print(f"threshold {t:.3f}: total cost {total_cost(t):.0f}")
```

```text
threshold 0.091: total cost 927
threshold 0.200: total cost 990
threshold 0.500: total cost 1205
```

The threshold derived from the costs beats both the F1-optimal threshold and the default.

### Step 3: the ROC curve and three ways to get its area

```python
from metrics_scratch import auc_trapezoid, roc_auc_pairs, roc_auc_rank, roc_curve_scratch

fpr, tpr, thresholds = roc_curve_scratch(y_te, p)
print(f"{len(thresholds)} points; first (fpr, tpr) = ({fpr[0]}, {tpr[0]}), last = ({fpr[-1]}, {tpr[-1]})")
print(f"AUC, trapezoid under the curve: {auc_trapezoid(fpr, tpr):.6f}")
print(f"AUC, from ranks (Mann-Whitney): {roc_auc_rank(y_te, p):.6f}")
print(f"AUC, all {164 * 2836:,} pos-neg pairs: {roc_auc_pairs(y_te, p):.6f}")
```

```text
3001 points; first (fpr, tpr) = (0.0, 0.0), last = (1.0, 1.0)
AUC, trapezoid under the curve: 0.848688
AUC, from ranks (Mann-Whitney): 0.848688
AUC, all 465,104 pos-neg pairs: 0.848688
```

Three different computations, one number: a random fraud case gets a higher score than a random legitimate one 84.9% of the time. The rank formula is the efficient one, O(n log n); the pair count is the definition, O(n⁺n⁻).

### Step 3b: Gini and KS, the credit-risk summaries

Banks that score loans report two numbers for a scorecard, both functions of the ranking alone ([Treveil et al. 2020](#references), chapter 9, name them for credit risk). The **Gini coefficient** (also called the accuracy ratio) is a rescaled AUC: `Gini = 2 * AUC - 1`, so 0 means a random ranking, 1 a perfect one, and a negative value a reversed one. The **KS statistic** (Kolmogorov-Smirnov) is the largest gap between the cumulative distribution of scores of the positives ("bads") and that of the negatives ("goods"); it is the best single cut-off's separation, and the score at which the gap is largest is a natural threshold to look at first. Credit teams like both because they do not depend on a threshold or on the default rate and can be tracked per vintage and per segment. Neither says anything about whether the probabilities are calibrated (Step 5), so they never replace that check. The code is in [`src/credit_separation.py`](src/credit_separation.py), and we compare it with scikit-learn and SciPy on the model of the previous steps.

```python
from scipy.stats import ks_2samp
from sklearn import metrics as M
from credit_separation import gini, ks_statistic

ks, at = ks_statistic(y_te, p)
print(f"AUC {M.roc_auc_score(y_te, p):.4f}  ->  Gini {gini(y_te, p):.4f}  (2 * AUC - 1 = {2 * M.roc_auc_score(y_te, p) - 1:.4f})")
print(f"KS {ks:.4f} at score {at:.4f}; scipy ks_2samp on the two score groups: {ks_2samp(p[y_te == 1], p[y_te == 0]).statistic:.4f}")
```

Expected output:

```text
AUC 0.8487  ->  Gini 0.6974  (2 * AUC - 1 = 0.6974)
KS 0.5684 at score 0.0599; scipy ks_2samp on the two score groups: 0.5684
```

The two agree to every printed digit. A Gini of 0.70 is the same statement as an AUC of 0.85, so a team that quotes only one can always be translated. A KS of 0.57 says that at the best cut-off the share of positives at or below the score and the share of negatives at or below it differ by 57 percentage points. Like the AUC it is blind to the base rate, so a model can have a fine KS and still need Step 5b's correction before its probabilities mean anything.

### Step 4: precision-recall and a metric disagreement

A second model, Gaussian naive Bayes ([6.9](../09-naive-bayes/README.md)), assumes the features are independent within each class and fits a Gaussian to each; you do not need its details here. It gives a second set of scores on the same split:

```python
from sklearn.naive_bayes import GaussianNB
from metrics_scratch import average_precision_scratch

q = GaussianNB().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
for name, s in [("logistic", p), ("naive Bayes", q)]:
    top = np.argsort(-s)[:50]      # the 50 highest-scored cases
    print(f"{name:>11}: ROC-AUC {roc_auc_rank(y_te, s):.3f}, average precision {average_precision_scratch(y_te, s):.3f}, "
          f"precision@50 {y_te[top].mean():.2f}")
print(f"random scores would give AP about {y_te.mean():.3f}")
```

```text
   logistic: ROC-AUC 0.849, average precision 0.475, precision@50 0.82
naive Bayes: ROC-AUC 0.744, average precision 0.527, precision@50 1.00
random scores would give AP about 0.055
```

The metrics disagree. Logistic regression ranks better overall (ROC-AUC), but naive Bayes is better at the very top of the ranking: all of its 50 highest-scored cases are real fraud (precision@50 1.00 against 0.82). Average precision weights the top of the ranking heavily, so it wins on AP. If your team can only review the 50 highest-scored cases a day, the top of the ranking is what matters and AP is the better guide; if you need a good ranking everywhere, ROC-AUC is. Decide which question you are asking before you compare.

### Step 5: are the probabilities honest?

A common trick for imbalanced data is `class_weight="balanced"`, which upweights the rare class in the loss. It barely changes the ranking. Watch what it does to the probabilities.

```python
from metrics_scratch import brier_score_scratch, calibration_bins, expected_calibration_error, log_loss_scratch

r = LogisticRegression(class_weight="balanced").fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print(f"{'model':>11} {'AUC':>6} {'log-loss':>8} {'Brier':>6} {'ECE':>6} {'mean p':>6}")
for name, s in [("logistic", p), ("naive Bayes", q), ("balanced", r)]:
    print(f"{name:>11} {roc_auc_rank(y_te, s):>6.3f} {log_loss_scratch(y_te, s):>8.3f} "
          f"{brier_score_scratch(y_te, s):>6.3f} {expected_calibration_error(y_te, s):>6.3f} {s.mean():>6.3f}")

frac, mean_p, count = calibration_bins(y_te, r, n_bins=10)
print("balanced model, mean predicted p per bin:", mean_p.round(2))
print("balanced model, actual fraction positive:", frac.round(2))
```

```text
      model    AUC log-loss  Brier    ECE mean p
   logistic  0.849    0.153  0.038  0.010  0.051
naive Bayes  0.744    0.189  0.040  0.034  0.061
   balanced  0.851    0.404  0.129  0.233  0.288
balanced model, mean predicted p per bin: [0.04 0.15 0.25 0.35 0.45 0.55 0.65 0.75 0.84 0.95]
balanced model, actual fraction positive: [0.01 0.01 0.02 0.04 0.04 0.07 0.1  0.2  0.27 0.6 ]
```

The balanced model has the best AUC and by far the worst probabilities: it says 0.45 for cases that are positive 4% of the time, and its average prediction is 0.288 for a 5.5% base rate. Log-loss, Brier, and ECE all flag it; AUC cannot, because it only looks at the order. The plain logistic regression is well calibrated (ECE 0.010, mean p 0.051 against 0.055), as maximum likelihood with an intercept tends to be. If you quote probabilities or use the cost rule from Step 2, you need calibration, and class weighting breaks it.

### Step 5b: undersampling, and fixing the probabilities afterwards

The other common remedy for imbalance is **random undersampling**: keep every rare example and a random subset of the common class of the same size, so the training set is 50/50. It is cheap and makes plain accuracy readable on the training data, but it throws data away, and it teaches the model the wrong base rate. A model trained on 50/50 data believes positives are as common as negatives, so it reports probabilities that are far too high for the real population, exactly as `class_weight="balanced"` did.

The distortion has a clean form. Training at a base rate b (here 0.5) instead of the true rate π multiplies the odds p/(1−p) by the same constant for every case, so you can undo it:

```text
odds_true = odds_model * [π / (1 − π)] / [b / (1 − b)]
```

(Elkan 2001; Saerens et al. 2002 use the same identity to adapt a classifier to a new class prior.) Because the correction is a monotone function of p, the ranking and therefore AUC do not change; only the probabilities do. The two helpers are `undersample_majority` and `prior_shift_correct` in `src/`.

```python
from metrics_scratch import prior_shift_correct, undersample_majority

X_bal, y_bal = undersample_majority(X_tr, y_tr, seed=0)
print("training rows before:", len(y_tr), np.bincount(y_tr), " after undersampling:", len(y_bal), np.bincount(y_bal))
under = LogisticRegression().fit(X_bal, y_bal).predict_proba(X_te)[:, 1]
pi = y_tr.mean()                                    # the true base rate, known from the full training set
fixed = prior_shift_correct(under, sampled_rate=0.5, true_rate=pi)
fixed_w = prior_shift_correct(r, sampled_rate=0.5, true_rate=pi)    # same fix for class_weight="balanced"
print(f"{'model':>16} {'AUC':>6} {'log-loss':>8} {'Brier':>6} {'ECE':>6} {'mean p':>6}")
for name, s in [("logistic", p), ("undersampled", under), ("undersamp.+fix", fixed),
                ("balanced+fix", fixed_w)]:
    print(f"{name:>16} {roc_auc_rank(y_te, s):>6.3f} {log_loss_scratch(y_te, s):>8.3f} "
          f"{brier_score_scratch(y_te, s):>6.3f} {expected_calibration_error(y_te, s):>6.3f} {s.mean():>6.3f}")
print(f"true base rate in the test set: {y_te.mean():.3f}")
```

Expected output:

```text
training rows before: 3000 [2835  165]  after undersampling: 330 [165 165]
           model    AUC log-loss  Brier    ECE mean p
        logistic  0.849    0.153  0.038  0.010  0.051
    undersampled  0.851    0.440  0.144  0.249  0.304
  undersamp.+fix  0.851    0.157  0.040  0.006  0.054
    balanced+fix  0.851    0.156  0.040  0.008  0.048
true base rate in the test set: 0.055
```

Undersampling alone gives the same symptom as class weighting: fine ranking, mean prediction 0.304 for a 5.5% base rate, ruinous log-loss and ECE. One line of odds arithmetic repairs it (mean p 0.054, ECE 0.006) and leaves the AUC untouched. Both balanced variants end close to the plain model, which never needed fixing. The differences in AUC (0.849 against 0.851) are within noise for 164 positives; the real cost of undersampling is the 2,670 discarded negatives, which lowers the information available, and shows up as a slightly worse log-loss (0.157 against 0.153) even after the fix. So the order of preference is: keep all the data and train unweighted if the model can handle it; use weights or undersampling when training cost or the learning algorithm demands it (some trees and neural networks struggle with a 5% positive rate), and always correct the probabilities if you will use them as probabilities. If you only need a decision, you can instead keep the plain model and move the threshold, as in Step 2.

### Step 6: several classes

```python
y_true3 = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2])
y_pred3 = np.array([0, 0, 1, 2, 1, 0, 2, 2, 2, 1])
print(confusion_matrix_scratch(y_true3, y_pred3))
for avg in ["macro", "weighted", "micro"]:
    prec, rec, f1 = precision_recall_fbeta(y_true3, y_pred3, average=avg)
    print(f"{avg:>8}: precision {prec:.3f}, recall {rec:.3f}, F1 {f1:.3f}")
print("accuracy:", np.mean(y_true3 == y_pred3))
```

```text
[[2 1 1]
 [1 1 0]
 [0 1 3]]
   macro: precision 0.583, recall 0.583, F1 0.574
weighted: precision 0.633, recall 0.600, F1 0.609
   micro: precision 0.600, recall 0.600, F1 0.600
accuracy: 0.6
```

Micro averages equal accuracy, as promised. Macro is lower than weighted because the small class 1 (two examples, one right) is the weakest and macro gives it a full third of the vote.



### Step 7: gains, lift and a contact budget

Marketing and risk teams rarely ask for a threshold; they ask "if we can only contact (or review) the top 10%, how much do we catch?" The **cumulative gains curve** answers that. Sort the examples by score, best first; at each cut-off plot the fraction of the population contacted (x) against the fraction of all positives captured (y). A random ranking is the diagonal; a perfect one rises steeply and then flattens. The curve always starts at (0, 0) and ends at (1, 1).

**Lift** is the same information as a ratio: the positive rate in a slice divided by the overall positive rate. A top-decile lift of 4 means the best 10% of scores holds four times as many positives as a random 10%. There is a ceiling: the top decile cannot hold more than all the positives nor more than 100% positives, so a perfect ranking has top-decile lift min(10, 1/base rate). When the base rate is 5%, even a perfect model has lift 10 there, not infinity; when it is 30%, the cap is 3.3.

A **budget cut-off** turns a score into an action: pick the threshold that contacts exactly the number of people you can afford. Unlike a fixed 0.5 threshold, it adapts when the score distribution shifts.

```python
from lift_gains import cutoff_for_budget, gains_curve, lift_table, uplift_by_bin

lt = lift_table(y_te, p, n_bins=10)
print("decile  n  positives  rate   lift  cum.gain")
for i in range(10):
    print(f"{lt['bin'][i]:>5} {lt['n'][i]:>4} {lt['positives'][i]:>6.0f} {lt['rate'][i]:>8.3f} {lt['lift'][i]:>6.2f} {lt['cum_gain'][i]:>8.3f}")

gx, gy = gains_curve(y_te, p)
at20 = gy[np.searchsorted(gx, 0.20)]
print(f"contact the top 20%: capture {at20:.1%} of all positives")
print(f"ceiling on top-decile lift here: {min(10, 1 / y_te.mean()):.2f}")

budget = 150
cut = cutoff_for_budget(p, budget)
sel = p >= cut
print(f"budget {budget}: threshold {cut:.3f}, contacted {sel.sum()}, precision {y_te[sel].mean():.3f}, recall {y_te[sel].sum() / y_te.sum():.3f}")

rng_u = np.random.default_rng(0)
random_lift = lift_table(y_te, rng_u.uniform(size=len(y_te)))["lift"]
print(f"random scores: top-decile lift {random_lift[0]:.2f} (about 1)")
```

Expected output:

```text
decile  n  positives  rate   lift  cum.gain
    1  300     94    0.313   5.73    0.573
    2  300     26    0.087   1.59    0.732
    3  300     12    0.040   0.73    0.805
    4  300      9    0.030   0.55    0.860
    5  300      9    0.030   0.55    0.915
    6  300      2    0.007   0.12    0.927
    7  300      1    0.003   0.06    0.933
    8  300      7    0.023   0.43    0.976
    9  300      1    0.003   0.06    0.982
   10  300      3    0.010   0.18    1.000
contact the top 20%: capture 73.2% of all positives
ceiling on top-decile lift here: 10.00
budget 150: threshold 0.217, contacted 150, precision 0.460, recall 0.421
random scores: top-decile lift 0.85 (about 1)
```

**Sidebar: uplift.** Lift ranks people by who is likely to *buy*, but a campaign wants those whose purchase *changes because of* the contact. That is the treatment effect from [3.15](../../03-probability-and-statistics/15-causal-inference/README.md). With a randomised treatment you can estimate it per score bin as the treated outcome rate minus the control rate. The high-scoring customers may buy anyway (nothing to gain), and some may even react badly. A plain response model cannot see that, since it never observes the outcome without the contact.

```python
n_u = 40_000
x_u = rng_u.normal(size=n_u)                       # a propensity-like score
treated = rng_u.uniform(size=n_u) < 0.5            # randomised contact
effect = np.where(x_u > 0, 0.15, -0.05)            # helps the top half, mildly hurts the rest
bought = (rng_u.uniform(size=n_u) < 0.3 + treated * effect).astype(int)
up = uplift_by_bin(x_u, treated, bought, n_bins=4)
print("bin  uplift (treated rate - control rate)")
for b, u in zip(up["bin"], up["uplift"]):
    print(f"{b:>3}  {u:+.3f}")
```

Expected output:

```text
bin  uplift (treated rate - control rate)
  1  +0.160
  2  +0.156
  3  -0.042
  4  -0.049
```

The two top bins show the planted +0.15 gain and the bottom two the planted −0.05 harm, with sampling noise. Contacting everyone would waste money on the bottom half and cost sales there. This needs randomised treatment data; applying lift to observational data answers a different question.

### Step 8: several labels at once (multilabel)

Sometimes one row has several yes/no answers: a photo tagged "beach", "dog", "night". The target is an **indicator matrix** with one 0/1 column per label, and any subset of labels can be true at once. This differs from the multiclass case of Step 6, where exactly one class is true. We build three labels from the digit images: "digit is at least 5", "digit is odd" and "digit is prime".

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from metrics_scratch import hamming_loss_scratch, subset_accuracy

digits = load_digits()
Xd, yd = digits.data, digits.target
Y = np.column_stack([yd >= 5, yd % 2 == 1, np.isin(yd, [2, 3, 5, 7])]).astype(int)
Xd_tr, Xd_te, Y_tr, Y_te = train_test_split(Xd, Y, test_size=0.3, random_state=0)

knn = KNeighborsClassifier(n_neighbors=5).fit(Xd_tr, Y_tr)     # kNN accepts an indicator matrix directly
Y_hat = knn.predict(Xd_te)
print("target matrix", Y_te.shape, "label rates", Y.mean(axis=0).round(2))
for avg in ("macro", "weighted"):
    print(f"{avg:>8} F1 over labels: {f1_score(Y_te, Y_hat, average=avg):.3f}")
print(f"Hamming loss {hamming_loss_scratch(Y_te, Y_hat):.4f}   subset accuracy {subset_accuracy(Y_te, Y_hat):.4f}")
```

Expected output:

```text
target matrix (540, 3) label rates [0.5 0.5 0.4]
   macro F1 over labels: 0.989
weighted F1 over labels: 0.989
Hamming loss 0.0105   subset accuracy 0.9833
```

Three metrics, three questions. **Macro F1** averages the per-label F1 scores with equal weight, so a rare label counts as much as a common one; **weighted F1** weights each label by how often it is true. The **Hamming loss** is the fraction of wrong cells in the matrix, the multilabel analogue of error rate. **Subset accuracy** is strictest: a row counts only if every label is right, so it is never above the accuracy of any single label, and with more labels it falls fast.

Two ways to turn any single-label classifier into a multilabel one differ in what they assume. `MultiOutputClassifier` trains one independent classifier per label. `ClassifierChain` trains them in a fixed order, and each classifier also receives the earlier labels as extra features (the true labels in training, the predictions at test time). The chain can exploit dependence between labels, and its answer depends on the order. We plant a dependence: label A is a half-plane, and label B is "A or x₂ > 0", which no single line separates but which is linear once A is a feature.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from metrics_scratch import make_chain_labels

Xc, Yc = make_chain_labels()
tr, te = slice(0, 1000), slice(1000, 2000)
base = LogisticRegression(C=100)
models = {
    "independent": MultiOutputClassifier(base),
    "chain A then B": ClassifierChain(base, order=[0, 1]),
    "chain B then A": ClassifierChain(base, order=[1, 0]),
}
for name, model in models.items():
    P = model.fit(Xc[tr], Yc[tr]).predict(Xc[te])
    wrong = (P != Yc[te]).mean(axis=0)
    print(f"{name:15s} Hamming {hamming_loss_scratch(Yc[te], P):.3f}  subset acc {subset_accuracy(Yc[te], P):.3f}"
          f"  error A {wrong[0]:.3f}  error B {wrong[1]:.3f}")
```

Expected output:

```text
independent     Hamming 0.042  subset acc 0.916  error A 0.002  error B 0.082
chain A then B  Hamming 0.002  subset acc 0.996  error A 0.002  error B 0.002
chain B then A  Hamming 0.051  subset acc 0.915  error A 0.020  error B 0.082
```

Predicting A first lets B use it, and B's error falls from 8% to 0.2%. With the reverse order B has no label to lean on and behaves like the independent model, while A is slightly worse (2% instead of 0.2%) because it now leans on a noisy prediction of B. Chains pay off when labels depend on each other in a way the inputs alone do not reveal; the order is a hyperparameter, often tried at random and averaged.

### Step 9: several outputs per row (multioutput)

**Multioutput** is the general case in which one row has several targets, each of which may itself be multiclass. Multilabel is the special case where every target is yes/no. A classic example is image denoising: the input is a noisy image, and the target is the clean image, one value per pixel. Each of the 64 pixels of a digit takes an integer intensity from 0 to 16, so this is 64 targets with 17 classes each (multiclass-multioutput). `KNeighborsClassifier` handles it directly: the neighbours of a noisy image vote, pixel by pixel.

```python
rng = np.random.default_rng(0)
clean = digits.data.astype(int)
noisy = np.clip(clean + rng.normal(0, 6, clean.shape), 0, 16).round().astype(int)
n_tr, n_te, c_tr, c_te = train_test_split(noisy, clean, test_size=0.3, random_state=0)

denoiser = KNeighborsClassifier(n_neighbors=5).fit(n_tr, c_tr)      # noisy image in, clean image out
restored = denoiser.predict(n_te)
print("target shape:", c_te.shape)
print(f"mean absolute pixel error: noisy input {np.abs(n_te - c_te).mean():.2f}, restored {np.abs(restored - c_te).mean():.2f}")
print("per-pixel error of the restored images (8 x 8 grid):")
print(np.abs(restored - c_te).mean(axis=0).reshape(8, 8).round(1))
```

Expected output:

```text
target shape: (540, 64)
mean absolute pixel error: noisy input 2.93, restored 2.15
per-pixel error of the restored images (8 x 8 grid):
[[0.  0.2 2.8 2.8 3.4 3.3 1.2 0.1]
 [0.  1.6 3.4 3.1 4.2 3.4 1.7 0.1]
 [0.  2.4 4.  3.7 3.5 3.6 1.7 0.1]
 [0.  2.  3.9 4.1 3.4 3.8 1.6 0. ]
 [0.  1.7 3.3 3.6 3.3 3.9 1.9 0. ]
 [0.  1.2 3.1 3.3 3.5 4.  2.4 0. ]
 [0.  0.6 4.2 3.9 3.7 3.7 2.8 0.3]
 [0.  0.2 3.  2.7 2.7 3.5 1.7 0.5]]
```

The restored images are closer to the clean ones than the noisy inputs are. The grid shows where the error lives: the outer columns of a digit image are almost always 0 and are restored nearly perfectly, while the centre, where strokes vary from digit to digit, carries most of the error. Report per-output errors like this rather than one average, so you can see which outputs the model fails on.

### Heuristic benchmarks

A metric means nothing alone: an MAE of 1.35 is good or bad only next to what something simple would score. A **heuristic benchmark** is that simple something: a rule a person could state in one sentence, computed from training data only. Three rules for choosing one:

1. **If a method already runs in production, that is the benchmark.** A new model that is not better than what is deployed is not an improvement, whatever its score.
2. **Otherwise use the simplest rule that uses what the business already knows.** One you can explain in a sentence is also one stakeholders will believe.
3. **Do not use a fitted model as the benchmark.** A linear model fitted to the same features is not simple to explain, depends on the same data and choices the new model does, and can fail in the same ways, so beating it says little. The benchmark's job is to be *independent* of the model's machinery.

| Task | Benchmark | In one line |
| --- | --- | --- |
| regression | the training median (or mean) | ignores every feature |
| regression | rate per unit on one known feature | fare per km, price per square metre |
| regression | lookup-table mean over two key features | mean fare for each (zone, time of day) |
| probability of an event | the base rate | the same probability for everyone |
| several classes | the training label distribution | guess each label with its training frequency |
| forecasting | persistence, same period last year | tomorrow equals today; this March equals last March |
| maintenance | fixed interval | service every N days |
| anomaly detection | a high percentile of the training values | flag anything above the 99th percentile |
| recommendation | most popular item in the last category viewed | no personalization beyond one click |

The code is in [`src/heuristic_benchmarks.py`](src/heuristic_benchmarks.py). Taxi fares are 2.5 per km, 1.0 more in zone B, with noise, and distances are heavy-tailed. The model is a gradient-boosted tree regressor on distance, zone and hour.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from heuristic_benchmarks import (constant_benchmark, length_band, lookup_mean_benchmark, mae, make_trips,
                                  per_stratum_mae, rate_per_unit_benchmark)

trips = make_trips()
trips_tr, trips_te = trips.iloc[:4500].reset_index(drop=True), trips.iloc[4500:].reset_index(drop=True)
bench_median = constant_benchmark(trips_tr["fare"], "median")
bench_rate = rate_per_unit_benchmark(trips_tr["km"], trips_tr["fare"])
for df_ in (trips_tr, trips_te):
    df_["hour_band"] = df_["hour"] // 6                                  # four six-hour bands
bench_lookup = lookup_mean_benchmark(trips_tr[["zone", "hour_band"]], trips_tr["fare"])
feats = lambda df: np.c_[df["km"], df["zone"] == "B", df["hour"]]
gbr = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0).fit(feats(trips_tr), trips_tr["fare"])

pred_model = pd.Series(gbr.predict(feats(trips_te)))
pred_rate = pd.Series(bench_rate(trips_te["km"]))
print(f"median benchmark             MAE {mae(trips_te['fare'], bench_median(len(trips_te))):6.2f}")
print(f"lookup mean by zone and hour    MAE {mae(trips_te['fare'], bench_lookup(trips_te[['zone', 'hour_band']])):6.2f}")
print(f"rate per km (fare per km {bench_rate(np.array([1.0]))[0]:.2f})  MAE {mae(trips_te['fare'], pred_rate):6.2f}")
print(f"gradient-boosted model       MAE {mae(trips_te['fare'], pred_model):6.2f}")
```

Expected output:

```text
median benchmark             MAE  14.53
lookup mean by zone and hour    MAE  16.01
rate per km (fare per km 2.55)  MAE   1.27
gradient-boosted model       MAE   1.35
```

The two constant-style rules are about 11 times worse than the one-line rate, which tells you the problem is almost entirely "fare is proportional to distance". The lookup by zone and time band does worse than the median because it predicts a *mean*, and for a skewed target the mean is a poorer guess than the median when the error is absolute; the keys carry no information about the fare here. Then the surprise: the gradient-boosted model (1.35) loses to the rate per km (1.27). The relationship really is a straight line through the origin, and a tree model must approximate a line with steps. A benchmark that beats your model is not an embarrassment but information: either find what the model lacks or ship the rule.

An overall number can also hide where the model is weak. The development check is to compute the model and the benchmark **per stratum** (a slice of the data that matters: a region, a product line, a length band) and look for any stratum where the ratio of model error to benchmark error is above 1.

```python
trips_te["band"] = length_band(trips_tr["km"], trips_te["km"])
table = per_stratum_mae(trips_te, "band", "fare", pred_model, pred_rate)
print(table.round({"model": 2, "benchmark": 2, "ratio": 2}).to_string(index=False))
```

Expected output:

```text
  stratum   n  model  benchmark  ratio
    short 761   1.17       1.24   0.95
  typical 710   1.24       1.22   1.02
very long  29   8.71       3.16   2.75
```

The model is a little better on short trips, a little worse on typical ones, and 2.75 times worse on the 29 very long trips, where it cannot predict beyond fares it has seen. Only the per-stratum table shows this; the overall MAE averages 29 bad trips into 1,500 and hides them. Check that every stratum you care about has enough rows (29 is few) before drawing a strong conclusion, and report the strata with their counts.

**Judgement tasks: a human panel.** When there is no rule, the benchmark can be people. Have several raters label the same cases, take the majority vote as the reference, score each rater against it, and report where the model falls among them. The simulation below uses five raters with known error rates (4%, 8%, 12%, 16%, 20%) and a model that is wrong on 10% of cases.

```python
from heuristic_benchmarks import panel_percentile, simulate_panel

truth = np.random.default_rng(0).integers(0, 2, 4000)
panel = simulate_panel(truth, [0.04, 0.08, 0.12, 0.16, 0.20], seed=1)
model_pred = simulate_panel(truth, [0.10], seed=2)[0]
res = panel_percentile(model_pred, panel)
print("agreement of each rater with the majority:", np.round(res["raters"], 3).tolist())
print(f"agreement of the model with the majority:  {res['model']:.3f}  -> better than {res['percentile']:.0f}% of the raters")
```

Expected output:

```text
agreement of each rater with the majority: [0.956, 0.92, 0.882, 0.838, 0.804]
agreement of the model with the majority:  0.894  -> better than 60% of the raters
```

The raters agree with the majority from 96% down to 80%, and the model at 89% sits in the middle, better than 3 of the 5 raters. Reporting "better than 60% of the panel" is a statement a non-specialist can weigh, which an accuracy figure is not. Note that scoring against the majority vote flatters every rater a little, since each one helped make it; with more raters the effect shrinks.

**The other benchmarks in the table, on small cases you can check by hand.** Each is a few lines and uses training data only.

```python
from heuristic_benchmarks import (base_rate_probability, expected_accuracy_of_sampling_labels, fixed_interval_maintenance,
                                  label_distribution, most_popular_in_last_category, percentile_anomaly_threshold,
                                  persistence_forecast, same_period_last_year)

sales = [10, 12, 11, 15, 14, 13, 17, 16]
print("persistence forecast of steps 2 to 5:", persistence_forecast(sales[:5]).tolist(), "-> MAE", mae(sales[1:5], persistence_forecast(sales[:5])))
print("same period last year, season 4, MAE over steps 5 to 8:", mae(sales[4:], same_period_last_year(sales, 4)))
print("base rate of 3 events in 12 rows:", base_rate_probability([1, 1, 1] + [0] * 9))
dist = label_distribution(["cat", "cat", "dog", "bird"])
print("label distribution:", dist, "-> guessing by it scores", round(expected_accuracy_of_sampling_labels(["cat", "dog", "dog", "bird"], dist), 4))
print("service when 30 or more days have passed:", fixed_interval_maintenance([12, 30, 45], 30).tolist())
print("anomaly threshold (99th percentile of 0..100):", percentile_anomaly_threshold(np.arange(101), 0.99))
cat_of = {"tent": "camp", "stove": "camp", "lamp": "camp", "boots": "shoes"}
recommend = most_popular_in_last_category([["tent", "stove"], ["stove", "lamp"], ["stove", "boots"]], cat_of, k=2)
print("after viewing a tent, recommend:", recommend("tent"))
```

Expected output:

```text
persistence forecast of steps 2 to 5: [10.0, 12.0, 11.0, 15.0] -> MAE 2.0
same period last year, season 4, MAE over steps 5 to 8: 3.0
base rate of 3 events in 12 rows: 0.25
label distribution: {'bird': 0.25, 'cat': 0.5, 'dog': 0.25} -> guessing by it scores 0.3125
service when 30 or more days have passed: [False, True, True]
anomaly threshold (99th percentile of 0..100): 99.0
after viewing a tent, recommend: ['stove', 'lamp']
```

Each line agrees with a hand calculation: the persistence rule is off by 2 on average because the series climbs (4 and 1 in the two worst steps), and the same-period rule is off by 3 here because this short series has no real season to repeat. The base rate is 3 of 12, and guessing labels by their training frequencies scores 0.31 on this tiny test set, which is the floor any classifier must beat. A 99th-percentile rule flags the top 1% of values by construction, so its alarm rate is fixed and what it tests is whether a model finds the *right* 1%. The recommender needs no learning at all: the most popular items of the category of the last click, with ties broken alphabetically.

## Use it

Every metric above is one call in `sklearn.metrics`. We check them all against our versions on the same predictions.

```python
from sklearn import metrics as M
from sklearn.calibration import calibration_curve

checks = {
    "confusion matrix": np.array_equal(confusion_matrix_scratch(y_te, y_hat), M.confusion_matrix(y_te, y_hat)),
    "precision/recall/F1": np.allclose(precision_recall_fbeta(y_te, y_hat),
                                       M.precision_recall_fscore_support(y_te, y_hat, average="binary")[:3]),
    "F2": np.isclose(precision_recall_fbeta(y_te, y_hat, beta=2)[2], M.fbeta_score(y_te, y_hat, beta=2)),
    "macro F1 (3 classes)": np.isclose(precision_recall_fbeta(y_true3, y_pred3, average="macro")[2],
                                       M.f1_score(y_true3, y_pred3, average="macro")),
    "ROC-AUC": np.isclose(roc_auc_rank(y_te, p), M.roc_auc_score(y_te, p)),
    "ROC curve points": np.allclose(fpr, M.roc_curve(y_te, p, drop_intermediate=False)[0]),
    "average precision": np.isclose(average_precision_scratch(y_te, p), M.average_precision_score(y_te, p)),
    "log-loss": np.isclose(log_loss_scratch(y_te, p), M.log_loss(y_te, p)),
    "Brier score": np.isclose(brier_score_scratch(y_te, p), M.brier_score_loss(y_te, p)),
    "calibration bins": np.allclose(calibration_bins(y_te, r, 10)[0], calibration_curve(y_te, r, n_bins=10)[0]),
}
for name, ok in checks.items():
    print(f"{name:>20}: {'match' if ok else 'MISMATCH'}")
```

```text
    confusion matrix: match
 precision/recall/F1: match
                  F2: match
macro F1 (3 classes): match
             ROC-AUC: match
    ROC curve points: match
   average precision: match
            log-loss: match
         Brier score: match
    calibration bins: match
```

Two practical notes. `roc_curve` drops points on straight segments by default (`drop_intermediate=True`), which does not change the area; we turned it off to compare point by point. And `M.classification_report(y_te, y_hat)` prints per-class precision, recall, F1, and the three averages in one table, which is the usual first look at a classifier.

For regression, `mean_absolute_error`, `root_mean_squared_error`, and `r2_score` match `regression_report`:

```python
from metrics_scratch import regression_report

rng = np.random.default_rng(0)
yt, yp = rng.normal(size=200), rng.normal(size=200)
ours = regression_report(yt, yp)
print(np.allclose([ours["MAE"], ours["RMSE"], ours["R2"]],
                  [M.mean_absolute_error(yt, yp), M.root_mean_squared_error(yt, yp), M.r2_score(yt, yp)]))
```

```text
True
```

## Common mistakes

- **Using accuracy for several labels.** Subset accuracy counts a row wrong if any one label is wrong, and plain per-cell accuracy hides rare labels. Report Hamming loss together with macro-averaged F1 so a rare label cannot disappear.
- **Accuracy on imbalanced data.** Always compare with the majority-class baseline, and prefer precision/recall, AP, or a cost-based metric when positives are rare.
- **Using 0.5 by default.** The threshold should come from costs or a target precision or recall, chosen on validation data, never on the test set.
- **Treating ROC-AUC as a measure of probability quality.** It only sees the ranking. A model can have a great AUC and badly miscalibrated probabilities, as the balanced model shows.
- **Comparing AP or precision across data sets with different base rates.** A random model's AP equals the prevalence; an AP of 0.3 is excellent at 1% prevalence and poor at 40%.
- **Averaging per-fold metrics carelessly.** F1, precision, and AUC are not averages of per-example quantities, so the metric on pooled predictions differs from the mean of per-fold metrics. Be consistent and say which you report.

## Summary

- The confusion matrix counts TP, FP, FN, TN at one threshold; precision = TP/(TP+FP), recall = TP/(TP+FN), F1 is their harmonic mean.
- With calibrated probabilities, the cost-optimal rule flags a case when p > c_FP/(c_FP + c_FN).
- ROC-AUC = probability a random positive outscores a random negative; it measures ranking, ignores the base rate, and equals the Mann–Whitney statistic.
- Average precision summarizes the precision-recall curve, depends on the base rate (random ≈ prevalence), and focuses on the top of the ranking.
- Log-loss and the Brier score are proper scoring rules for probabilities; a reliability table and ECE show miscalibration, which ranking metrics cannot see.
- The cumulative gains curve plots the share of positives captured against the share of the population contacted; lift is a slice's positive rate over the overall rate, capped at min(10, 1/base rate) in the top decile. A budget turns a score into a cut-off. Uplift (treated minus control rate by score bin, from randomised data) asks who is changed by the contact, which lift cannot.
- A heuristic benchmark is a one-sentence rule built from training data only (median, rate per unit, base rate, persistence, a high percentile); do not use a fitted model as the benchmark, and compare model and benchmark per stratum, because an overall score can hide a slice where the model is worse.
- Gini = 2 * AUC - 1 and KS (the largest gap between the score distributions of bads and goods) are the credit-risk summaries of a ranking; they ignore the base rate and say nothing about calibration.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Green, D. M., Swets, J. A. (1966). *Signal Detection Theory and Psychophysics*. Wiley.
- Hanley, J. A., McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36. https://doi.org/10.1148/radiology.143.1.7063747
- van Rijsbergen, C. J. (1979). *Information Retrieval*, 2nd ed. Butterworths. Chapter 7, "Evaluation".
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2
- Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010
- Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. https://doi.org/10.1198/016214506000001437
- Niculescu-Mizil, A., Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625–632. https://doi.org/10.1145/1102351.1102430
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 3, "Classification" (performance measures, multilabel and multioutput classification).
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 5, section "Evaluating Classification Models" (lift and uplift).
- Read, J., Pfahringer, B., Holmes, G., Frank, E. (2011). Classifier chains for multi-label classification. *Machine Learning*, 85, 333–359. https://doi.org/10.1007/s10994-011-5256-5
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Section 6.2 (balancing a classification dataset by undersampling).
- Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)*, 973–978.
- Saerens, M., Latinne, P., Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. *Neural Computation*, 14(1), 21–41. https://doi.org/10.1162/089976602753284446
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 7, "Responsible AI" (Heuristic Benchmark).
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (Gini and KS as credit-risk metrics.)
