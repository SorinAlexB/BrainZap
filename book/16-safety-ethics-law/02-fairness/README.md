# 16.2 Fairness

> Track: **Core** · Time: ~75 min · Prerequisites: [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [3.2 Conditional probability and Bayes' rule](../../03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)
>
> You will be able to: compute demographic parity, equalized odds, predictive parity and group calibration for a classifier, prove why they cannot all hold at once when base rates differ, and apply and evaluate reweighing and group-specific thresholds.

**Origin.** The legal idea that a neutral-looking rule can discriminate through its effects ("disparate impact") comes from the US Supreme Court case *Griggs v. Duke Power Co.* (1971). Dwork et al. (2012) gave one of the first formal definitions (individual fairness), after earlier work on discrimination-aware data mining; Hardt, Price and Srebro (2016) defined equalized odds and equal opportunity; Kleinberg, Mullainathan and Raghavan (2017) and Chouldechova (2017) proved that common fairness criteria are mutually incompatible ([references](#references)).

## Why this matters

Models decide who gets a loan, an interview, extra medical care or bail. When their errors fall unevenly on groups of people, the harm is concrete and often illegal. Three documented cases:

- A commercial algorithm used across US hospitals predicted health *costs* as a stand-in for health *needs*. Because less money had been spent on Black patients with the same illnesses, the model judged them healthier than equally sick white patients (Obermeyer et al. 2019). The bias came from the choice of label, not from the learning algorithm.
- Commercial face-analysis systems classified gender with error rates up to 34.7% for darker-skinned women and at most 0.8% for lighter-skinned men (Buolamwini and Gebru 2018).
- ProPublica reported that the COMPAS recidivism score wrongly flagged Black defendants who did not reoffend as high risk at about twice the rate of white defendants; the vendor answered that the score was equally *predictive* (equal PPV, and calibrated) for both groups (Angwin et al. 2016). Both statements can be true at once, and this chapter shows why.

You cannot fix what you do not measure, and you cannot measure "fairness" until you say which of several incompatible definitions you mean.

## Intuition

A bank approves loans with a score. Look at the approved and rejected applicants of two groups, A and B, and ask four different questions:

| Question | Name | Compares, across groups |
| --- | --- | --- |
| Are both groups approved at the same rate? | demographic parity | P(Ŷ = 1 \| group) |
| Among people who would repay, are both groups approved equally often? And among those who would default? | equalized odds | TPR and FPR |
| Among approved people, does the same fraction repay in both groups? | predictive parity | PPV |
| Does a score of 0.7 mean a 70% repayment chance in both groups? | calibration within groups | P(Y = 1 \| S = s, group) |

Each sounds like a reasonable meaning of "fair". If the groups repay at different rates in the data (different *base rates*), no classifier short of a perfect one satisfies all of them. Choosing between them is a value judgment about which errors matter most to whom, and it belongs to the people affected and accountable, not to the optimiser.

## The idea, precisely

Notation: Y ∈ {0, 1} is the true outcome (1 = repays), Ŷ ∈ {0, 1} the decision (1 = approve), S ∈ [0, 1] a score with Ŷ = 1 when S ≥ t, and A the protected attribute (here a group g ∈ {0, 1}). For each group, from its confusion matrix (TP, FP, TN, FN), with n the number of people in group g:

```text
base rate        p   = P(Y = 1 | A = g)          = (TP + FN) / n
selection rate        P(Ŷ = 1 | A = g)          = (TP + FP) / n
TPR (recall)          P(Ŷ = 1 | Y = 1, A = g)   = TP / (TP + FN)
FPR                   P(Ŷ = 1 | Y = 0, A = g)   = FP / (FP + TN)
PPV (precision)       P(Y = 1 | Ŷ = 1, A = g)   = TP / (TP + FP)
```

The criteria, as conditional independence statements (Barocas, Hardt and Narayanan 2023):

- **Demographic parity (independence):** Ŷ ⊥ A. Equal selection rates. The US EEOC's *four-fifths rule* treats a selection-rate ratio below 0.8 between groups as evidence of adverse impact in hiring (29 CFR 1607.4(D)).
- **Equalized odds (separation):** Ŷ ⊥ A | Y. Equal TPR and equal FPR. **Equal opportunity** asks only for equal TPR.
- **Predictive parity:** equal PPV. **Sufficiency:** Y ⊥ A | S. **Calibration within groups**, P(Y = 1 | S = s, A = g) = s for every s and g, is a stronger condition that implies it.

**The impossibility, in three lines.** From the definitions, TP = TPR·p·n and FP = FPR·(1 − p)·n. Substitute into PPV = TP / (TP + FP) and solve for FPR:

```text
FPR = p / (1 − p) · (1 − PPV) / PPV · TPR          (Chouldechova 2017)
```

This holds for every group. Suppose two groups have the same PPV and the same TPR. Then their FPRs are in the ratio of their odds p/(1 − p). If the base rates differ, the FPRs differ, so predictive parity and equalized odds cannot hold together, unless PPV = 1 (no false positives, for example a perfect classifier) or the classifier approves no one (TPR = FPR = 0).

Worked example: base rates 0.6 and 0.4, PPV = 0.75 and TPR = 0.75 in both groups.

```text
group 0: FPR = (0.6 / 0.4) · (0.25 / 0.75) · 0.75 = 1.5   · 0.25 = 0.375
group 1: FPR = (0.4 / 0.6) · (0.25 / 0.75) · 0.75 = 0.667 · 0.25 = 0.167
```

People in group 0 who would default are wrongly approved more than twice as often. That is the shape of the COMPAS dispute: the vendor checked one side of this identity, ProPublica the other.

Kleinberg et al. (2017) proved the score version: a risk score cannot be calibrated within groups and also give equal average scores to the positives of each group and to the negatives of each group, except when prediction is perfect or base rates are equal.

## Build it

The metrics and mitigations are in [`src/fairness.py`](src/fairness.py). The data are synthetic, so we know exactly how they were made: latent creditworthiness u has mean +0.3 in group 0 and −0.3 in group 1 (a stand-in for unequal histories), repayment depends only on u, the bank sees two noisy measurements of u (x1, x2) and a "postcode" x3 that reveals the group but says nothing else about repayment. 40% of applicants are in group 1.

### Step 1: train a model without the protected attribute

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from fairness import (make_lending_data, group_rates, demographic_parity_difference,
                      disparate_impact_ratio, equalized_odds_difference, calibration_by_group,
                      chouldechova_fpr, equal_opportunity_thresholds, apply_thresholds,
                      reweighing_weights)

D = make_lending_data(n=20000, seed=0)
X_tr, X_te, y_tr, y_te, a_tr, a_te = train_test_split(D["X"], D["y"], D["a"], test_size=0.5, random_state=0)

clf = LogisticRegression().fit(X_tr, y_tr)          # a is not a feature
s_te = clf.predict_proba(X_te)[:, 1]
yhat = (s_te >= 0.5).astype(int)

def show(y, yhat, a):
    print("group  base   select  TPR    FPR    PPV    acc")
    for g, r in group_rates(y, yhat, a).items():
        print(f"{g:>5}  {r['base_rate']:.3f}  {r['selection_rate']:.3f}   {r['tpr']:.3f}  "
              f"{r['fpr']:.3f}  {r['ppv']:.3f}  {r['accuracy']:.3f}")
    print(f"DP difference {demographic_parity_difference(yhat, a):.3f}, "
          f"impact ratio {disparate_impact_ratio(yhat, a):.3f}, "
          f"EO difference {equalized_odds_difference(y, yhat, a):.3f}")

print("coefficients x1, x2, postcode:", np.round(clf.coef_[0], 2))
show(y_te, yhat, a_te)
```

```text
coefficients x1, x2, postcode: [ 0.65  0.6  -0.19]
group  base   select  TPR    FPR    PPV    acc
    0  0.598  0.628   0.800  0.374  0.761  0.730
    1  0.409  0.370   0.656  0.172  0.725  0.758
DP difference 0.259, impact ratio 0.589, EO difference 0.202
```

The model never saw the group, yet it gives the postcode a negative weight: given two noisy skill readings, belonging to group 1 makes a lower u more likely, and the postcode reveals the group. Group 1 is approved at 59% of group 0's rate, far below the four-fifths line. Its repayers are approved less often (TPR 0.656 versus 0.800) and its defaulters are wrongly approved less often (FPR 0.172 versus 0.374).

### Step 2: is the score calibrated per group?

```python
for g, rows in calibration_by_group(y_te, s_te, a_te, bins=5).items():
    print(f"group {g}: " + "  ".join(f"{m:.2f}->{f:.2f}" for m, f, _ in rows))
```

```text
group 0: 0.13->0.12  0.30->0.33  0.50->0.53  0.71->0.71  0.89->0.90
group 1: 0.11->0.06  0.30->0.27  0.49->0.52  0.70->0.70  0.88->0.89
```

Each pair is "mean score in the bin -> observed repayment rate". In both groups a score near 0.7 means about 70% repay: the score is close to calibrated within groups. So the TPR and FPR gaps of Step 1 are not a bug in the score. They are what calibration plus different base rates forces.

### Step 3: check the impossibility identity on real counts

```python
for g, r in group_rates(y_te, yhat, a_te).items():
    implied = chouldechova_fpr(r["base_rate"], r["ppv"], r["tpr"])
    print(f"group {g}: measured FPR {r['fpr']:.4f}, implied by p, PPV, TPR {implied:.4f}")
```

```text
group 0: measured FPR 0.3738, implied by p, PPV, TPR 0.3738
group 1: measured FPR 0.1720, implied by p, PPV, TPR 0.1720
```

The identity is exact because it is just algebra on the confusion matrix.

### Step 4: drop the proxy

```python
clf_np = LogisticRegression().fit(X_tr[:, :2], y_tr)
yhat_np = (clf_np.predict_proba(X_te[:, :2])[:, 1] >= 0.5).astype(int)
print(f"accuracy with postcode {np.mean(yhat == y_te):.4f}, without {np.mean(yhat_np == y_te):.4f}")
show(y_te, yhat_np, a_te)
```

```text
accuracy with postcode 0.7408, without 0.7392
group  base   select  TPR    FPR    PPV    acc
    0  0.598  0.608   0.782  0.350  0.768  0.729
    1  0.409  0.406   0.697  0.204  0.703  0.756
DP difference 0.203, impact ratio 0.667, EO difference 0.147
```

Removing the proxy costs 0.16 points of accuracy and shrinks the gaps, but does not close them: the skill features themselves differ by group, because u does. With many weak proxies (postcode, first name, shopping history), removing them one by one is hopeless, which is why "we do not use the protected attribute" is not a fairness argument. You need the attribute to *measure* fairness, even when you do not use it to decide.

### Step 5: post-processing with group-specific thresholds

Equal opportunity asks for equal TPR. Pick one threshold per group so that each group's repayers are approved at the same rate, here 0.75. We choose the thresholds on the *training* scores and evaluate on the test set.

```python
s_tr = clf.predict_proba(X_tr)[:, 1]
th = equal_opportunity_thresholds(y_tr, s_tr, a_tr, target_tpr=0.75)
print("thresholds:", {int(g): round(t, 3) for g, t in th.items()})
yhat_eo = apply_thresholds(s_te, a_te, th)
print(f"accuracy {np.mean(yhat_eo == y_te):.4f}")
show(y_te, yhat_eo, a_te)
```

```text
thresholds: {0: 0.559, 1: 0.403}
accuracy 0.7358
group  base   select  TPR    FPR    PPV    acc
    0  0.598  0.567   0.746  0.300  0.787  0.728
    1  0.409  0.486   0.786  0.278  0.662  0.748
DP difference 0.081, impact ratio 0.858, EO difference 0.040
```

By construction the training TPRs are both 0.75. On the test set they are 0.746 and 0.786: the thresholds are estimated from finite samples, so equality holds only up to sampling noise of a few points. The EO difference falls from 0.202 to 0.040 and the selection-rate gap from 0.259 to 0.081, for a 0.5-point accuracy cost. As the identity predicts, PPV has split (0.787 versus 0.662): an approved applicant from group 1 is now less likely to repay than one from group 0. Group-specific thresholds use the protected attribute at decision time, which some laws forbid in some domains (for example, the US Civil Rights Act of 1991, 42 U.S.C. § 2000e-2(l), bans adjusting scores or using different cutoffs on employment tests by race, colour, religion, sex or national origin); always check what applies.

### Step 6: pre-processing by reweighing

Kamiran and Calders (2012) weight each (group, label) cell by P(a)·P(y) / P(a, y), so that in the weighted training set the label is independent of the group. Then train as usual.

```python
w = reweighing_weights(y_tr, a_tr)
clf_rw = LogisticRegression().fit(X_tr, y_tr, sample_weight=w)
yhat_rw = (clf_rw.predict_proba(X_te)[:, 1] >= 0.5).astype(int)
print("coefficients x1, x2, postcode:", np.round(clf_rw.coef_[0], 2))
print(f"accuracy {np.mean(yhat_rw == y_te):.4f}")
show(y_te, yhat_rw, a_te)
```

```text
coefficients x1, x2, postcode: [0.64 0.59 0.32]
accuracy 0.7365
group  base   select  TPR    FPR    PPV    acc
    0  0.598  0.578   0.756  0.314  0.782  0.728
    1  0.409  0.465   0.763  0.259  0.671  0.750
DP difference 0.113, impact ratio 0.805, EO difference 0.054
```

The postcode weight flips sign: the model now uses the proxy to counteract the skill gap, which shows that a mitigation can make a model *more* dependent on the protected attribute, not less. Results are close to the threshold method. Neither method is "the fair one"; each moves along a trade-off between accuracy, selection-rate parity, error-rate parity and calibration.

## Use it

scikit-learn computes the per-group confusion matrices and calibration curves; check that ours agree.

```python
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.calibration import calibration_curve

for g in (0, 1):
    m = a_te == g
    tn, fp, fn, tp = confusion_matrix(y_te[m], yhat[m]).ravel()
    r = group_rates(y_te, yhat, a_te)[g]
    assert np.isclose(r["fpr"], fp / (fp + tn)) and np.isclose(r["tpr"], recall_score(y_te[m], yhat[m]))
    frac_pos, mean_pred = calibration_curve(y_te[m], s_te[m], n_bins=5, strategy="uniform")
    ours = calibration_by_group(y_te, s_te, a_te, bins=5)[g]
    assert np.allclose(frac_pos, [f for _, f, _ in ours]) and np.allclose(mean_pred, [s for s, _, _ in ours])
print("scikit-learn agrees")
```

```text
scikit-learn agrees
```

The `fairlearn` library (not installed for this book) packages the same metrics as a `MetricFrame` and implements the post-processing above as `ThresholdOptimizer` and in-processing methods such as the reductions approach of Agarwal et al. (2018), which trains under an explicit fairness constraint. It would look like this:

```python
# no-run
from fairlearn.metrics import MetricFrame, demographic_parity_difference, equalized_odds_difference
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import accuracy_score

frame = MetricFrame(metrics=accuracy_score, y_true=y_te, y_pred=yhat, sensitive_features=a_te)
print(frame.by_group)
print(demographic_parity_difference(y_te, yhat, sensitive_features=a_te))
opt = ThresholdOptimizer(estimator=clf, constraints="equalized_odds", prefit=True, predict_method="predict_proba")
opt.fit(X_tr, y_tr, sensitive_features=a_tr)
```

Metrics are the easy part. In practice most of the work is upstream: choosing a label that measures what you care about (the hospital case), checking whether the groups are represented in the training data (the face-analysis case), deciding with the affected people which criterion fits the decision, and documenting it (model cards, [14.10](../../14-ml-production/10-governance-and-model-lifecycle/README.md)). For legal requirements see [16.6](../06-ai-regulation/README.md).

## Common mistakes

- **Fairness through unawareness.** Dropping the protected attribute does not remove its influence when other features encode it, as Step 1 shows. It also makes the disparity impossible to measure.
- **Reporting one metric as "the" fairness score.** Equal selection rates, equal error rates and calibration conflict whenever base rates differ. State which criterion you chose and why, and report the others too.
- **Tuning thresholds on the test set.** Group thresholds are fitted parameters. Fit them on training or validation data, as in Step 5, or your test numbers are optimistic.
- **Ignoring small groups.** A TPR estimated from 40 people has a standard error of several points. Report group sizes and confidence intervals (a bootstrap, [3.8](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md), works) before declaring a gap.
- **Trusting the label.** If the outcome you train on was itself produced by biased decisions (arrests rather than crimes, costs rather than needs), every metric above inherits the bias, and a "fair" model of a biased label is still biased.

## Summary

- Demographic parity compares selection rates; equalized odds compares TPR and FPR; predictive parity compares PPV; calibration within groups asks that a score mean the same probability in every group.
- FPR = p/(1 − p) · (1 − PPV)/PPV · TPR in every group, so with different base rates p, equal PPV and equal TPR force unequal FPR (Chouldechova 2017); Kleinberg et al. (2017) prove the analogous result for scores.
- Leaving out the protected attribute does not make a model group-blind; proxies carry the information.
- Mitigations act before training (reweighing), during training (constrained optimisation) or after (group thresholds). Each buys one criterion at a cost in others and usually in accuracy.
- Which criterion applies is a value and legal decision; the engineer's job is to measure all of them honestly and make the trade-off visible.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- *Griggs v. Duke Power Co.*, 401 U.S. 424 (1971).
- Dwork, C., Hardt, M., Pitassi, T., Reingold, O., Zemel, R. (2012). Fairness through awareness. *Proceedings of ITCS 2012*, 214–226. https://doi.org/10.1145/2090236.2090255
- Kamiran, F., Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *Knowledge and Information Systems*, 33(1), 1–33. https://doi.org/10.1007/s10115-011-0463-8
- Hardt, M., Price, E., Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS 2016*. https://arxiv.org/abs/1610.02413
- Angwin, J., Larson, J., Mattu, S., Kirchner, L. (2016). Machine bias. *ProPublica*, 23 May 2016. https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing
- Kleinberg, J., Mullainathan, S., Raghavan, M. (2017). Inherent trade-offs in the fair determination of risk scores. *ITCS 2017*. https://arxiv.org/abs/1609.05807
- Chouldechova, A. (2017). Fair prediction with disparate impact: a study of bias in recidivism prediction instruments. *Big Data*, 5(2), 153–163. https://doi.org/10.1089/big.2016.0047
- Buolamwini, J., Gebru, T. (2018). Gender shades: intersectional accuracy disparities in commercial gender classification. *Proceedings of FAT\* 2018*, PMLR 81, 77–91. https://proceedings.mlr.press/v81/buolamwini18a.html
- Agarwal, A., Beygelzimer, A., Dudík, M., Langford, J., Wallach, H. (2018). A reductions approach to fair classification. *ICML 2018*. https://arxiv.org/abs/1803.02453
- Obermeyer, Z., Powers, B., Vogeli, C., Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science*, 366(6464), 447–453. https://doi.org/10.1126/science.aax2342
- Barocas, S., Hardt, M., Narayanan, A. (2023). *Fairness and Machine Learning: Limitations and Opportunities*. MIT Press. https://fairmlbook.org
- Civil Rights Act of 1991, Pub. L. 102-166, § 106, codified at 42 U.S.C. § 2000e-2(l). https://www.law.cornell.edu/uscode/text/42/2000e-2
- US Equal Employment Opportunity Commission. Uniform Guidelines on Employee Selection Procedures, 29 CFR 1607.4(D) (the four-fifths rule). https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1607
