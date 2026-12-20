# 14.17 Training data: sampling, programmatic labels, active learning and class imbalance

> Track: **Deep** · Time: ~80 min · Prerequisites: [5.9 Data quality and labeling](../../05-data-science/09-data-quality-and-labeling/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md), [3.8 Sampling distributions and the bootstrap](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md)
>
> You will be able to: draw a uniform sample from a stream with reservoir sampling and a stratified sample that keeps rare groups, explain how convenience samples bias a model, label data programmatically with labelling functions, measure their coverage, conflicts and accuracy, combine them with majority vote and with a label model that estimates each function's accuracy without gold labels, cut labelling cost with uncertainty-based active learning, and handle rare classes without fooling yourself: the accuracy trap, precision-recall metrics, class weights, undersampling with prior correction, and picking a threshold for a target precision.

**Origin.** Reservoir sampling is [Vitter 1985](#references) (Algorithm R is older, credited to Waterman). Combining noisy annotators with EM is [Dawid and Skene 1979](#references); data programming and Snorkel ([Ratner et al. 2016](#references), [Ratner et al. 2017](#references)) turned it into labelling functions written by engineers. Active learning by uncertainty sampling is [Lewis and Gale 1994](#references), surveyed by [Settles 2009](#references). Class imbalance remedies include SMOTE ([Chawla et al. 2002](#references)) and cost-sensitive learning; the probability correction after undersampling is [Dal Pozzolo et al. 2015](#references), and the case for precision-recall over ROC under imbalance is [Saito and Rehmsmeier 2015](#references). Chip Huyen's *Designing Machine Learning Systems* ([Huyen 2022](#references), chapter 4) frames these as the core training-data problems of production ML; this chapter builds each technique and measures it.

## Why this matters

In production, the model is rarely the bottleneck; the data is. Labels are expensive (a radiologist, a lawyer, a fraud analyst), slow, and often unavailable for the newest data. Sampling decides whose data the model learns from, and a convenience sample silently drops whole groups. The events a business cares most about (fraud, churn, failures, rare diseases) are the rare ones, where a model that predicts "never" scores 99% accuracy and is worthless. These techniques decide whether a model is trainable at all, and whether its offline metrics mean anything.

## Intuition

Every training set is a sample of the world, labelled by someone with some error. Three levers change it: *which* examples you take (sampling, and active learning, which asks for labels where the model is unsure), *how* they are labelled (by hand, or by rules whose votes are combined), and *how the classes are weighted* (when one class is rare, the model, the loss and the metric all need adjusting).

```mermaid
flowchart TD
  world([Raw data: stream, logs, documents]):::client --> sample{"How to sample?"}
  sample -->|"convenience: first or easiest rows"| biased[Missing groups, shifted<br/>distribution]:::risk
  sample -->|"reservoir, stratified"| pool[(Unlabelled pool)]:::data
  pool --> label{"How to label?"}
  label -->|"hand labels"| gold[(Small gold set)]:::data
  label -->|"labelling functions"| lfs[Rules vote or abstain]:::service
  lfs --> lm[Label model: weigh rules<br/>by estimated accuracy]:::service
  lm --> soft[(Many probabilistic labels)]:::data
  label -->|"active learning"| ask[Ask humans about the examples<br/>the model is least sure of]:::service
  ask --> gold
  gold --> train[Train]:::service
  soft --> train
  train -->|"1% positives,<br/>scored by accuracy"| trap[99% accurate, catches nothing]:::risk
  train -->|"PR metrics, weights,<br/>threshold for target precision"| model[Useful model]:::data
  gold -->|"evaluate only on gold"| model
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Sampling decides who is in the data, labelling decides how much of it carries a label and how noisy those labels are, and under class imbalance the metric and the threshold decide whether the model is useful.

## The idea, precisely

**Reservoir sampling.** Keep the first $k$ items; item $i > k$ (1-based) replaces a uniformly chosen slot with probability $k/i$. By induction every item seen so far is in the reservoir with probability $k/i$, so the sample is uniform without knowing the stream's length.

**Labelling functions and the label model.** A labelling function (LF) maps an example to a class or *abstain*. Their outputs form a matrix $L \in \{\text{abstain}, 0, 1\}^{n \times m}$. *Coverage* is the share of examples where an LF votes, *conflict* the share where it disagrees with another LF. Majority vote ignores that LFs differ in quality. The Dawid-Skene label model treats the true label $y$ as hidden and each LF's output as drawn from $\theta_{j}(\text{output} \mid y)$, independently given $y$:
$P(y \mid L_i) \propto \pi_y \prod_j \theta_j(L_{ij} \mid y)$. EM alternates between this posterior and re-estimating $\pi$ and $\theta$ from it, with no gold labels. The model is identifiable when LFs are roughly conditionally independent; correlated LFs (two rules triggered by the same word) are double counted.

**Training on probabilistic labels.** With $p_i = P(y_i = 1 \mid L_i)$, minimise the expected loss $\sum_i p_i \ell(f(x_i), 1) + (1 - p_i)\ell(f(x_i), 0)$. The end model learns from all features of the example, not just the LF triggers, so it can generalise beyond the rules.

**Uncertainty sampling.** Label next the pool examples with the smallest margin between the model's top two class probabilities.

**Class imbalance.** With positive rate $\pi \ll 1$, accuracy is dominated by negatives. Report precision $\frac{TP}{TP+FP}$, recall $\frac{TP}{TP+FN}$ and average precision (area under the precision-recall curve), whose baseline is $\pi$, not 0.5. Class weights $w_c \propto 1/n_c$ or resampling change the decision boundary *and* inflate predicted probabilities. If negatives were kept with probability $\beta$, the trained model's $p_s$ maps back to the true probability as $p = \frac{\beta p_s}{\beta p_s - p_s + 1}$.

## Build it

The code is in [`src/training_data.py`](src/training_data.py). The data are synthetic: a stream for sampling, product reviews with hidden sentiment for labelling, scikit-learn's bundled 8×8 digits for active learning, and transactions with 1% fraud for imbalance.

### Step 1: sampling a stream

A stream of 100,000 events arrives sorted by time, and the share of mobile users grows over the day. Compare a convenience sample (the first 1,000 events) with a reservoir sample, and a stratified sample for a rare region.

```python
import numpy as np
from training_data import *

rng = np.random.default_rng(0)
n = 100_000
t = np.arange(n) / n
mobile = rng.random(n) < 0.2 + 0.6 * t                 # mobile share rises from 20% to 80%
region = rng.choice(["eu", "us", "apac", "latam"], size=n, p=[0.45, 0.4, 0.13, 0.02])
print(f"true mobile share {mobile.mean():.3f}")
print(f"first 1,000 events: {mobile[:1000].mean():.3f}")
res = reservoir_sample(range(n), 1000)
print(f"reservoir of 1,000: {mobile[res].mean():.3f}")
kept = Counter(i for s in range(3000) for i in reservoir_sample(range(10), 3, seed=s))
print("times each of 10 items was kept in 3,000 reservoirs of 3 (expect about 900):", sorted(kept.values()))
missing = sum((region[rng.choice(n, size=50, replace=False)] == "latam").sum() == 0 for _ in range(1000))
print(f"simple random samples of 50 with no latam row: {missing} of 1,000; "
      f"stratified samples of 50 always have {(region[stratified_sample(region, 50)] == 'latam').sum()}")
```

Expected output:

```text
true mobile share 0.500
first 1,000 events: 0.194
reservoir of 1,000: 0.488
times each of 10 items was kept in 3,000 reservoirs of 3 (expect about 900): [854, 861, 867, 895, 903, 906, 922, 923, 933, 936]
simple random samples of 50 with no latam row: 385 of 1,000; stratified samples of 50 always have 1
```

The first thousand events say 20% of users are on mobile; the truth is 50%. Any model or estimate built on the easiest-to-reach slice inherits that bias. The reservoir sample is unbiased, and every item has the same chance of being kept. A small simple random sample misses a 2% region entirely about a third of the time; stratifying guarantees each group its share.

### Step 2: labelling functions

We have 4,000 unlabelled reviews. Instead of labelling them, write six rules that vote positive, negative or abstain, and measure them on a small gold set (here, the hidden labels).

```python
texts, y = make_reviews(4000, seed=0)
test_texts, y_test = make_reviews(2000, seed=1)
print(texts[0], "->", y[0])
L = apply_lfs(texts)
print(f"{'labelling function':20} coverage  conflict  accuracy")
for lf, s in zip(LFS, lf_summary(L, y)):
    print(f"{lf.__name__:20} {s['coverage']:8.3f}  {s['conflict']:8.3f}  {s['accuracy']:8.3f}")
print(f"examples with at least one vote: {(L != ABSTAIN).any(1).mean():.3f}")
```

Expected output:

```text
it days awful size price a and price my battery box size product -> 0
labelling function   coverage  conflict  accuracy
lf_positive_words       0.427     0.070     0.910
lf_negative_words       0.437     0.072     0.908
lf_stars                0.304     0.035     0.952
lf_exclamation          0.105     0.011     1.000
lf_refund               0.152     0.024     0.941
lf_negation             0.152     0.002     1.000
examples with at least one vote: 0.894
```

No single rule is good enough: the word lists cover over 40% each at about 91% accuracy, the star rating is accurate but present in only 30% of reviews, and the exclamation mark is perfect but rare. Together they cover most of the data. The negation rule exists because "not terrible" would otherwise vote negative; writing LFs is an iterative loop of looking at their errors and conflicts.

### Step 3: combining votes, and training the end model

```python
mv = majority_vote(L)
p_lm, est_acc = label_model(L)
print(f"majority vote: accuracy {((mv > 0.5) == y).mean():.3f}, ties or no votes on {(mv == 0.5).mean():.3f}")
print(f"label model:   accuracy {((p_lm > 0.5) == y).mean():.3f}")
print("estimated LF accuracies (no gold used):", np.round(est_acc, 3))
print("true LF accuracies:                    ", np.round([s["accuracy"] for s in lf_summary(L, y)], 3))
vec, X = bow(texts)
_, X_test = bow(test_texts, vec.vocabulary_)
from sklearn.linear_model import LogisticRegression
for name, p in [("majority vote", mv), ("label model", p_lm)]:
    clf = train_on_soft_labels(X, p)
    print(f"end model trained on {name} labels: test accuracy {clf.score(X_test, y_test):.3f}")
for n_gold in [100, 500, 1000, 4000]:
    clf = LogisticRegression(max_iter=2000).fit(X[:n_gold], y[:n_gold])
    print(f"end model trained on {n_gold:4d} hand labels: test accuracy {clf.score(X_test, y_test):.3f}")
```

Expected output:

```text
majority vote: accuracy 0.911, ties or no votes on 0.146
label model:   accuracy 0.904
estimated LF accuracies (no gold used): [0.889 0.946 0.925 0.963 0.995 0.996]
true LF accuracies:                     [0.91  0.908 0.952 1.    0.941 1.   ]
end model trained on majority vote labels: test accuracy 0.907
end model trained on label model labels: test accuracy 0.907
end model trained on  100 hand labels: test accuracy 0.778
end model trained on  500 hand labels: test accuracy 0.881
end model trained on 1000 hand labels: test accuracy 0.884
end model trained on 4000 hand labels: test accuracy 0.913
```

The label model recovers each rule's accuracy from agreement patterns alone, within about five points of the truth, without seeing a gold label; that is how you find out which rules to fix when no gold set is large enough. On this data both ways of combining votes give labels about 90% accurate, and the end model trained on 4,000 programmatic labels beats one trained on 1,000 hand labels and nearly matches 4,000. The end model also generalises past the rules: it classifies reviews where every LF abstained, using the other words. Six rules took minutes to write; 4,000 hand labels take days.

### Step 4: active learning

With a labelling budget, which examples should humans label? Start from 20 random digits, then add 10 at a time, either at random or where the current model is least sure.

```python
from sklearn.datasets import load_digits
d = load_digits()
perm = np.random.default_rng(0).permutation(len(d.data))
Xd, yd = d.data[perm] / 16, d.target[perm]
curves = {s: active_learning(Xd[:1200], yd[:1200], Xd[1200:], yd[1200:], strategy=s, rounds=18)
          for s in ["random", "uncertainty"]}
print("labels  random  uncertainty")
for (n_lab, a_r), (_, a_u) in zip(curves["random"][::3], curves["uncertainty"][::3]):
    print(f"{n_lab:6d}  {a_r:6.3f}  {a_u:11.3f}")
```

Expected output:

```text
labels  random  uncertainty
    20   0.544        0.544
    50   0.772        0.856
    80   0.812        0.911
   110   0.839        0.933
   140   0.916        0.945
   170   0.933        0.946
   200   0.936        0.958
```

Uncertainty sampling reaches 91% accuracy with 80 labels, a level random labelling needs about 140 for. The gain is largest early, when random labels are mostly redundant easy examples. Two cautions: the labelled set is no longer a random sample, so evaluate on a separate random test set, and with a poor initial model uncertainty sampling can fixate on outliers.

### Step 5: class imbalance

One transaction in a hundred is fraud. Train logistic regression three ways and look past accuracy.

```python
from sklearn.metrics import average_precision_score, roc_auc_score
X, y = make_fraud(40_000, seed=0)
X_val, y_val = make_fraud(20_000, seed=1)
X_test, y_test = make_fraud(20_000, seed=2)
print(f"fraud rate {y.mean():.4f}; predicting 'never fraud' scores accuracy {1 - y_test.mean():.4f}")
beta = 0.05
keep = (y == 1) | (np.random.default_rng(0).random(len(y)) < beta)
models = {"plain": LogisticRegression(max_iter=2000).fit(X, y),
          "class weights": LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y),
          "undersampled 5%": LogisticRegression(max_iter=2000).fit(X[keep], y[keep])}
print(f"{'model':16} accuracy  prec@0.5  rec@0.5  avg prec  ROC AUC  mean predicted p")
for name, m in models.items():
    s = m.predict_proba(X_test)[:, 1]
    p, r = precision_recall_at(y_test, s, 0.5)
    print(f"{name:16} {((s >= 0.5) == y_test).mean():8.4f}  {p:8.3f}  {r:7.3f}  {average_precision_score(y_test, s):8.3f}"
          f"  {roc_auc_score(y_test, s):7.3f}  {s.mean():.4f}")
s_u = prior_correction(models["undersampled 5%"].predict_proba(X_test)[:, 1], beta)
print(f"undersampled, prior-corrected mean p: {s_u.mean():.4f} (true rate {y_test.mean():.4f})")
```

Expected output:

```text
fraud rate 0.0099; predicting 'never fraud' scores accuracy 0.9899
model            accuracy  prec@0.5  rec@0.5  avg prec  ROC AUC  mean predicted p
plain              0.9905     0.929    0.064     0.279    0.907  0.0096
class weights      0.8193     0.045    0.828     0.249    0.909  0.2679
undersampled 5%    0.9522     0.116    0.562     0.258    0.909  0.1204
undersampled, prior-corrected mean p: 0.0116 (true rate 0.0101)
```

The plain model beats the trivial baseline's accuracy by a hair while catching about one fraud in sixteen at the default threshold. With class weights the model catches 83% of frauds at 0.5, at a precision under 5%; undersampling sits in between. Yet all three rank transactions almost identically: average precision and ROC AUC barely differ. Reweighting moved the threshold, not the model's skill, and it inflated the probabilities (a mean of 0.27 for a 1% event). The prior correction brings the undersampled model's probabilities back to the real rate, which matters whenever scores are used as probabilities (expected loss, pricing, ranking against other models).

### Step 6: choose the threshold for the business target

The fraud team can review flagged transactions if at least half of them are fraud. Pick the threshold on validation data, then check it on test.

```python
m = models["plain"]
s_val, s_test = m.predict_proba(X_val)[:, 1], m.predict_proba(X_test)[:, 1]
th = threshold_for_precision(y_val, s_val, 0.5)
p, r = precision_recall_at(y_test, s_test, th)
print(f"threshold {th:.3f}: test precision {p:.3f}, recall {r:.3f}, flags {(s_test >= th).sum()} of {len(s_test)}")
```

Expected output:

```text
threshold 0.236: test precision 0.476, recall 0.197, flags 84 of 20000
```

Choosing the operating point from a business constraint on held-out data is usually the best "imbalance technique" of all: the plain model, thresholded for 50% precision, catches three times more fraud than at 0.5 with the precision the team asked for. Average precision told us which model ranks best; the threshold turns the ranking into a decision.

## Use it

Snorkel (`snorkel.labeling`) implements labelling functions, `LFAnalysis` and a matrix-completion label model; `modAL` and `small-text` implement active learning loops; `imbalanced-learn` provides SMOTE and resampling pipelines that resample only inside cross-validation folds. scikit-learn already covers the essentials used here, and its `TunedThresholdClassifierCV` picks a threshold by cross-validation:

```python
from sklearn.model_selection import TunedThresholdClassifierCV
tuned = TunedThresholdClassifierCV(LogisticRegression(max_iter=2000), scoring="f1", cv=3).fit(X, y)
p, r = precision_recall_at(y_test, tuned.predict_proba(X_test)[:, 1], tuned.best_threshold_)
print(f"F1-tuned threshold {tuned.best_threshold_:.3f}: precision {p:.3f}, recall {r:.3f}")
```

Expected output:

```text
F1-tuned threshold 0.149: precision 0.338, recall 0.266
```

LLMs are now often used as labelling functions or as annotators ([13.17](../../13-llm-and-agent-engineering/17-evaluation-criteria-and-model-selection/README.md) discusses judging with models); everything above still applies: measure their accuracy on a gold set, watch for correlated errors, and combine them with other sources.

## Common mistakes

- **Training on whatever was easiest to collect.** The first rows, one region, one hour: the model learns that slice. Sample from the whole population, stratify for rare groups.
- **Evaluating on programmatic labels.** They contain the rules' errors; evaluate only on hand-checked labels.
- **Correlated labelling functions.** Two rules triggered by the same word count the same evidence twice. Check conflicts and overlaps, and merge or drop duplicates.
- **Reporting accuracy on rare classes.** Report precision, recall and average precision, whose baseline is the positive rate.
- **Resampling before splitting.** Oversampled duplicates leak into the test fold; resample only the training data, inside each fold.
- **Using reweighted scores as probabilities.** Class weights and undersampling inflate them; correct for the prior or recalibrate ([6.6](../../06-classical-ml/06-evaluation-metrics/README.md)).
- **Keeping the default 0.5 threshold.** Choose it on validation data for the precision, recall or cost the business needs.

## Summary

- Convenience samples bias models; reservoir sampling gives a uniform sample of a stream in one pass, stratified sampling keeps rare groups.
- Labelling functions label thousands of examples in minutes; measure their coverage, conflicts and accuracy.
- A Dawid-Skene label model estimates each function's accuracy without gold labels and combines their votes; an end model trained on the result generalises beyond the rules.
- Uncertainty sampling reaches a given accuracy with fewer labels than random labelling, especially early.
- Under class imbalance, accuracy is meaningless; reweighting and resampling move the threshold and inflate probabilities without improving ranking; pick the threshold for the business target.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Dawid, A. P., Skene, A. M. (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. *Journal of the Royal Statistical Society C*, 28(1), 20-28.
- Vitter, J. S. (1985). Random sampling with a reservoir. *ACM Transactions on Mathematical Software*, 11(1), 37-57.
- Lewis, D. D., Gale, W. A. (1994). A sequential algorithm for training text classifiers. *SIGIR 1994*. https://arxiv.org/abs/cmp-lg/9407020
- Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. *JAIR*, 16, 321-357. https://arxiv.org/abs/1106.1813
- Settles, B. (2009). *Active Learning Literature Survey*. University of Wisconsin-Madison, Computer Sciences Technical Report 1648.
- Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE SSCI 2015*.
- Saito, T., Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3).
- Ratner, A., De Sa, C., Wu, S., Selsam, D., Ré, C. (2016). Data programming: creating large training sets, quickly. *NeurIPS 2016*. https://arxiv.org/abs/1605.07723
- Ratner, A. et al. (2017). Snorkel: rapid training data creation with weak supervision. *VLDB 2017*. https://arxiv.org/abs/1711.10160
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 4 (training data: sampling, labeling, class imbalance, data augmentation).
