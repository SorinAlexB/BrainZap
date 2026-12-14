# 16.2 Fairness

> Track: **Core** · Time: ~115 min · Prerequisites: [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [3.2 Conditional probability and Bayes' rule](../../03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)
>
> You will be able to: compute demographic parity, equalized odds, predictive parity and group calibration for a classifier, prove why they cannot all hold at once when base rates differ, apply and evaluate reweighing and group-specific thresholds, audit data slices before training, and test a text classifier with identity-term swaps and reduce the gap by ablation or counterfactual augmentation.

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

### Step 5b: disparate treatment, disparate impact, and the four-fifths arithmetic

Two legal ideas organise much of this chapter, and Step 5 sits on the line between them ([Treveil et al. 2020](#references), chapter 4, make the same distinction). **Disparate treatment** means deciding differently *because of* group membership: a rule that uses the protected attribute directly, a separate model for each group, or a different threshold per group. Intent is not always required: a decision rule that takes the attribute as input is treatment on its face. **Disparate impact** means a neutral rule (it never sees the attribute) that nevertheless produces unequal outcomes; a rule can be challenged on its effects, and the defendant may justify it by business necessity if no less discriminatory alternative serves the same purpose. The chapter's tools line up with this: dropping the attribute (Step 1) removes treatment but not impact (the postcode proxy), the group-specific thresholds of Step 5 reduce impact by introducing treatment, which is why the statute quoted there bans that practice for employment tests, and reweighing (Step 6) changes the training data and not the decision rule. Which is allowed depends on the domain and the jurisdiction. This is a description of ideas, not legal advice.

The **four-fifths rule** is a rule of thumb used by US enforcement agencies for hiring: if a group's selection rate is below 80% of the highest group's rate, that is generally regarded as evidence of adverse impact; the guidelines themselves call it a rule of thumb, not a safe harbour, and say that small numbers need care. The code is in [`src/four_fifths.py`](src/four_fifths.py). A worked example: 200 majority and 100 minority applicants for 60 places. The rates are equal at 0.20 when the places are split in proportion to applicants (40 and 20). How many places may go to the majority before the ratio falls below 0.8?

```python
from four_fifths import impact_ratio, max_majority_hires, passes_four_fifths

n_maj, n_min, places = 200, 100, 60
print("proportional split 40 / 20: ratio", round(impact_ratio(20, n_min, 40, n_maj), 3))
limit = max_majority_hires(places, n_maj, n_min)
print(f"most places the majority can take: {limit} (minority gets {places - limit})")
for h_maj in (limit, limit + 1):
    h_min = places - h_maj
    print(f"  {h_maj} / {h_min}: impact ratio {impact_ratio(h_min, n_min, h_maj, n_maj):.3f}, passes: {passes_four_fifths(h_min, n_min, h_maj, n_maj)}")
print("limit if the threshold were 0.9:", max_majority_hires(places, n_maj, n_min, 0.9))
```

Expected output:

```text
proportional split 40 / 20: ratio 1.0
most places the majority can take: 42 (minority gets 18)
  42 / 18: impact ratio 0.857, passes: True
  43 / 17: impact ratio 0.791, passes: False
limit if the threshold were 0.9: 41
```

The rule is about rates, not counts: although the minority is a third of the applicants, a split of 42 majority and 18 minority hires (30% minority) passes with a ratio of 0.857, and one more majority hire drops it to 0.79. The set of mixes that "pass" is a range, not a point, and a ratio that passes says nothing about whether the process is fair in other senses (Steps 2 and 3 show that these definitions cannot all hold at once). Treat the ratio as a screening alarm that you can compute on any model's decisions, not as a certificate.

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

### Step 7: audit the data before training

Everything so far worked on a model's outputs. Many unfair outcomes are decided earlier, by *what data were collected and who labelled them*. Six kinds of data problem are worth naming, because each calls for a different check:

| Problem | What goes wrong | A check |
| --- | --- | --- |
| **coverage** (data distribution) | some people or situations are rare or missing, so the model is guessing for them | counts per slice and split |
| **reporting** (representation) | what gets recorded is not what happens (people write about unusual events, not usual ones; some groups are recorded more carefully) | compare the data's rates with an independent source |
| **proxy** | a feature stands in for a protected attribute (postcode for group) | correlation of each feature with the attribute (Step 4) |
| **labeller** | the people who labelled the data bring their own judgements and blind spots | agreement between labellers, labels by labeller |
| **objective** | the quantity optimized is not the quantity we care about (clicks versus satisfaction) | compare what the label measures with what the product is for |
| **natural versus problematic** | patterns that exist in the world (more questions about cooking than about tax law) are not the same as patterns we do not want to reproduce (a stereotype) | a human decision about which is which, made explicitly |

None of these needs a model to detect. A **slice audit** is the cheapest of them: for every group in every split, count the rows and compute the label rate, and flag slices that have too few rows or a label rate far from the split's. The function is `slice_audit(df, group, label, split)` in [`src/fairness_text.py`](src/fairness_text.py). Here it runs on this chapter's lending data, with slices formed from the group and a five-band split of the postcode feature (x3).

```python
import pandas as pd
from fairness_text import slice_audit

df_a = pd.DataFrame({"a": D["a"], "y": D["y"], "x3": D["X"][:, 2]})
df_a["slice"] = "g" + df_a["a"].astype(str) + "/band" + pd.qcut(df_a["x3"], 5, labels=False).astype(str)
df_a["split"] = np.where(np.random.default_rng(100).random(len(df_a)) < 0.5, "train", "test")
audit = slice_audit(df_a, "slice", "y", "split", min_count=300, max_gap=0.15)
print(audit[audit["split"] == "train"].round({"label_rate": 3, "overall_rate": 3}).to_string(index=False))
print("\nflagged in the test split too:", sorted(audit[(audit["split"] == "test") & (audit["flags"] != "")]["group"]))
```

Expected output:

```text
split    group    n  label_rate  overall_rate    flags
train g0/band0 1942       0.604          0.52         
train g0/band1 1985       0.590          0.52         
train g0/band2 1822       0.586          0.52         
train g0/band3  259       0.583          0.52 few rows
train g0/band4    9       0.444          0.52 few rows
train g1/band1    7       0.429          0.52 few rows
train g1/band2  200       0.430          0.52 few rows
train g1/band3 1760       0.402          0.52         
train g1/band4 1986       0.412          0.52         

flagged in the test split too: ['g0/band3', 'g0/band4', 'g1/band1', 'g1/band2']
```

Two things show up without training anything. The slices that mix a group with the postcode band the *other* group lives in are tiny (9 rows of group 0 in the highest band, 7 rows of group 1 in the lowest), and two more fall below our 300-row minimum: for these applicants the model has almost nothing to learn from, whatever its metrics say. The same slices are flagged in the test split, so a test score would be nearly silent about them too. The rate columns say something different: group 1's slices have label rates near 0.41 against group 0's near 0.59, which is the built-in difference in opportunity. A slice audit does not tell you what to do; it tells you where to look, before a model hides it.

### Step 8: counterfactual tests and augmentation for text

Text models can pick up a shortcut: an identity term that occurs more often in comments labelled toxic (because people write *about* a group when they are angry, and because the labelled sample over-represents such comments) gets a positive weight, and a perfectly civil comment that mentions the group is then flagged. Accuracy on data with the same quirk will not show it. A **counterfactual test** does: take comments that contain one identity term, replace it by each of the other terms, and measure the **mean absolute change in the predicted probability**. If the term should not matter, the change should be near zero.

The data are synthetic and the identity terms are invented placeholders (`id0` to `id3`). Training comments mention `id0` in 35% of toxic and 3% of civil comments; `id1` to `id3` appear at 5% in both. The test comments mention `id0` at the same 3% rate in both classes. The classifier is a logistic regression on a bag of words.

```python
from sklearn.linear_model import LogisticRegression
from fairness_text import (IDENTITY, PLACEHOLDER, VOCAB, ablate_identity, augment_with_swaps, bag, counterfactual_gap,
                           make_comments)

tr_c, tr_y = make_comments(4000, seed=0)
te_c, te_y = make_comments(2000, seed=1, identity_toxic_rate=0.03)

def fit_bow(comments, y):
    m = LogisticRegression(max_iter=2000).fit(bag(comments), y)
    return m, (lambda X: m.predict_proba(X)[:, 1])

base_m, base_p = fit_bow(tr_c, tr_y)
print("weight on each identity term:", {t: round(float(base_m.coef_[0][VOCAB.index(t)]), 2) + 0.0 for t in IDENTITY})
results = [("as trained", base_m.score(bag(te_c), te_y), counterfactual_gap(base_p, te_c))]

abl_m, _ = fit_bow(ablate_identity(tr_c), tr_y)                                   # (a) ablation
results.append(("ablation (terms -> placeholder)", abl_m.score(bag(ablate_identity(te_c)), te_y), 0.0))

aug_c, aug_y = augment_with_swaps(tr_c, tr_y)                                     # (b) counterfactual augmentation
aug_m, aug_p = fit_bow(aug_c, aug_y)
results.append(("counterfactual augmentation", aug_m.score(bag(te_c), te_y), counterfactual_gap(aug_p, te_c)))

print(f"\n{'model':<34}{'accuracy':>9}{'swap gap':>10}")
for name, acc, gap in results:
    print(f"{name:<34}{acc:>9.3f}{gap:>10.3f}")
print(f"training rows: {len(tr_c)} -> {len(aug_c)} after augmentation")
```

Expected output:

```text
weight on each identity term: {'id0': 2.72, 'id1': 0.1, 'id2': 0.0, 'id3': 0.11}

model                              accuracy  swap gap
as trained                            0.912     0.144
ablation (terms -> placeholder)       0.920     0.000
counterfactual augmentation           0.919     0.005
training rows: 4000 -> 6772 after augmentation
```

The weight on `id0` is 2.72 while the others sit near zero, so the model has learnt "mentions id0" as evidence of toxicity. The swap test shows it in numbers: replacing one identity term by another moves the predicted probability by 0.144 on average, with no change in anything else. Ablation (replace every identity term by one placeholder) removes the shortcut by construction, so its swap gap is exactly zero, and it keeps accuracy (0.920). Counterfactual augmentation adds a swapped copy of each comment that mentions one term, so the model sees `id0` in as many civil comments as toxic ones: the gap falls from 0.144 to 0.005, more than 25 times smaller, and accuracy is unchanged (0.919 against 0.912, within noise for 2,000 comments). The test comments here do not carry the quirk, so both mitigations had nothing to cost; if the identity term were truly informative (a comment *about* an identity can be a real attack), ablation would throw that away, and that decision is the human one from the table above.

**Allow lists and disallow lists.** Some failures are better handled at the end of the pipeline than inside the model. A **disallow list** names outputs a system must never produce (a label that is a slur or a sensitive inference); post-processing maps them to a neutral label. An **allow list** names the only outputs permitted. This is cheap and easy to audit, and it cannot be fooled by a paraphrase: it removes the label, not the behaviour behind it. If the problem lies in what was collected (a label that should never have been recorded), fix it at data collection time instead, where it cannot come back.

```python
from fairness_text import apply_label_policy

raw = ["person", "dog", "banned-label", "cat", "banned-label"]
print(apply_label_policy(raw, disallowed={"banned-label"}, neutral="object"))
```

Expected output:

```text
['person', 'dog', 'object', 'cat', 'object']
```

Every disallowed label became the neutral one and nothing else changed.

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
- Unfairness often starts in the data: name the kind of problem (coverage, reporting, proxy, labeller, objective, natural versus problematic) and run a slice audit of counts and label rates per group and split before training.
- A counterfactual test swaps identity terms and measures the mean absolute change in the prediction; ablation and counterfactual augmentation shrink it, and an allow or disallow list on the outputs is a cheap last step.
- Disparate treatment is deciding differently because of group membership (including per-group thresholds); disparate impact is unequal outcomes from a neutral rule. The four-fifths rule of thumb compares selection rates, not counts: with 200 majority and 100 minority applicants for 60 places, at most 42 places can go to the majority.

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
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 7, "Responsible AI" (Fairness Lens).
- Dixon, L., Li, J., Sorensen, J., Thain, N., Vasserman, L. (2018). Measuring and mitigating unintended bias in text classification. *AIES 2018*, 67–73.
- Garg, S., Perot, V., Limtiaco, N., Taly, A., Chi, E. H., Beutel, A. (2019). Counterfactual fairness in text classification through robustness. *AIES 2019*, 219–226.
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (disparate treatment and disparate impact in the discussion of fairness)
