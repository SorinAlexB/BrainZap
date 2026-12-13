# 5.9 Data quality and labeling

> Track: **Deep** · Time: ~90 min · Prerequisites: [5.2 Data cleaning](../02-data-cleaning/README.md), [5.7 File formats and data pipelines](../07-file-formats-and-pipelines/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)
>
> You will be able to: write validation checks that catch bad rows and bad batches before they reach a model, measure how label noise degrades a classifier, flag likely mislabeled examples with out-of-fold predictions, and quantify annotator agreement with Cohen's and Fleiss' kappa.

**Origin.** Jacob Cohen proposed his kappa coefficient in 1960 to measure agreement between two raters after removing the agreement expected by chance ([Cohen 1960](#references)); Joseph Fleiss extended it to many raters in 1971 ([Fleiss 1971](#references)). A. P. Dawid and A. M. Skene introduced an expectation-maximisation method for combining noisy labels while estimating each annotator's error rates in 1979 ([Dawid & Skene 1979](#references)). Data validation for production ML pipelines was described at Google in 2019 ([Breck et al. 2019](#references)), and Curtis Northcutt and colleagues formalised "confident learning" for finding label errors in 2021 ([Northcutt, Jiang & Chuang 2021](#references)).

## Why this matters

A model learns what its data says. If a column silently changes units, a join drops a quarter of the rows, or 8% of the labels are wrong, the model trains happily and fails later in ways that look like modelling problems. Practitioners who study how ML projects fail report that data problems compounding upstream, "data cascades", are common and often noticed late ([Sambasivan et al. 2021](#references)). Benchmark test sets are not immune: label errors have been found in the test sets of ten widely used datasets ([Northcutt, Athalye & Mueller 2021](#references)), which can change which model looks best. The remedy is unglamorous: automatic checks at each pipeline boundary, an estimate of how noisy the labels are, and a measured agreement between human annotators so that you know the ceiling of what a model can be expected to learn.

## Intuition

Think of a factory that receives parts. Incoming inspection checks each delivery against a specification: dimensions within tolerance, no missing parts, no part from an unknown supplier. That is **data validation**: the specification is written down as rules, run on every batch, and a failing batch stops the line rather than being discovered in the finished product.

Now suppose the specification itself is a human judgement, such as "is this review toxic?". Two inspectors will disagree sometimes. If they agree 92% of the time, is that good? If 90% of reviews are not toxic, two inspectors who say "not toxic" to everything agree 90% of the time without looking. **Cohen's kappa** subtracts that chance agreement before reporting how much better than chance the raters do.

Finally, even a careful process leaves some wrong labels in the data. A model trained on the data learns the mistakes only partly: it tends to give a wrong-labelled example a low probability for its given label, because similar, correctly labelled examples outvote it. **Confident learning** uses this: an example whose given label gets a low out-of-sample probability, and another label gets a high one, is a suspect.

## The idea, precisely

### Validation checks

A **check** is a predicate on rows (or on a whole table) that must hold. Useful families:

| Family | Example | Typical catch |
| --- | --- | --- |
| Completeness | `email` not null | broken join, lost field |
| Uniqueness | `customer_id` unique | duplicated load |
| Range | `0 <= age <= 120` | unit change, sentinel values |
| Domain | `country` in the ISO list | typos, new categories |
| Referential integrity | every `orders.customer_id` exists in `customers` | dropped or late rows |
| Cross-field rule | `total = price × quantity` | logic bugs |
| Distribution | a feature's distribution is close to the reference | silent drift |

Rules can be written by hand, or **inferred from a trusted reference table** (observed min and max, observed categories, null rate) and then applied to every new batch; this is the approach of TensorFlow Data Validation ([Breck et al. 2019](#references)). Inferred rules catch gross changes, not subtle ones: a column whose values stay within the old range but whose distribution has moved passes every range check. Distribution checks, such as a two-sample test or the population stability index ([14.8](../../14-ml-production/08-monitoring-and-drift/README.md)), cover that gap.

Each check has a **tolerance**, the largest failing fraction that still counts as a pass; a rule such as "email is present" may allow 2% missing, whereas "id is unique" allows none. Decide what happens on failure: stop the pipeline, quarantine the failing rows, or alert.

### Label noise

Label noise means some training labels are not the true classes. The simplest model is **symmetric noise**: each label is replaced, with probability ε, by a uniformly chosen other class. **Class-conditional** noise lets the flip probabilities depend on the true class (cats mislabelled as dogs more often than as cars), and **instance-dependent** noise lets them depend on the example (blurry images are mislabelled more). Real noise is mostly the latter two ([Frénay & Verleysen 2014](#references)). Symmetric noise at a modest rate is tolerated by many models, since the correct label stays the plurality for every region of feature space, but accuracy still declines, and high-capacity models can memorise wrong labels.

**Confident learning** ([Northcutt, Jiang & Chuang 2021](#references)) finds suspects from **out-of-sample predicted probabilities** p̂(j | x), obtained by cross-validation so that a model never scores an example it trained on. For each class j, set a threshold t_j equal to the average p̂(j | x) over the examples labelled j: how confident the model is, on average, about its own class. An example with given label i is counted in the **confident joint** C[i][j] if p̂(j | x) ≥ t_j for some j, with j the class of highest probability among those; the off-diagonal entries C[i][j], i ≠ j, estimate how many examples labelled i truly belong to j. An example is flagged as a label issue when its confident class differs from its given label.

### Inter-annotator agreement

Two raters label the same N items. Let p_o be the fraction on which they agree, and p_e the agreement expected if each rater labelled independently with their own label frequencies: p_e = Σ_c a_c b_c, where a_c and b_c are the fractions of items rater A and rater B gave class c. **Cohen's kappa** is

```text
κ = (p_o - p_e) / (1 - p_e)
```

κ = 1 for perfect agreement, 0 for chance-level agreement, and it can be negative. Common rule-of-thumb bands (0.61 to 0.80 "substantial", above 0.80 "almost perfect"; [Landis & Koch 1977](#references)) are conventions, not laws; what is acceptable depends on the task. For ordered labels (ratings 1 to 5), **weighted kappa** counts a disagreement of one step as less serious than four steps, with linear or quadratic weights on the distance. For more than two raters, **Fleiss' kappa** with n raters per item and category counts n_ij for item i and category j uses

```text
P_i = (Σ_j n_ij² - n) / (n (n - 1))      agreement on item i
p_j = Σ_i n_ij / (N n)                   share of category j overall
κ = (mean(P_i) - Σ_j p_j²) / (1 - Σ_j p_j²)
```

**Aggregating** labels from several annotators by majority vote improves accuracy when their errors are independent: with m annotators (m odd), each right with probability p on a binary task, the majority is right with probability Σ_{k > m/2} C(m, k) pᵏ (1 − p)^(m−k). The assumption of independence is the weak point: ambiguous items fool everyone in the same way. Dawid and Skene's method goes further, estimating each annotator's confusion matrix and weighting votes accordingly (exercise 5).

## Build it

The code is in [`src/data_quality.py`](src/data_quality.py).

### Step 1: validation checks on a table with known faults

`make_tables` builds customers and orders with faults injected in known numbers, so we can check the checks.

```python
import numpy as np
import pandas as pd
from data_quality import (COUNTRY_CODES, in_range, in_set, make_tables, matches, not_null,
                          references, rule, unique, validate)

customers, orders, truth = make_tables(n_customers=1000, n_orders=3000, seed=0)
print("injected:", truth)

checks = [
    unique("customer_id"),
    not_null("email"),
    in_range("age", 18, 100),
    in_set("country", set(COUNTRY_CODES)),
    matches("email", r"[^@\s]+@[^@\s]+\.[a-z]+"),
]
print(validate(customers, checks).to_string(index=False))
print()
order_checks = [unique("order_id"),
                references("customer_id", customers["customer_id"]),
                rule("amount is positive", lambda d: d["amount"] > 0)]
print(validate(orders, order_checks).to_string(index=False))
```

Expected output:

```text
injected: {'duplicate_rows': 10, 'bad_age': 12, 'missing_email': 40, 'bad_country': 9, 'orphan_orders': 25, 'negative_amount': 7}
                                check  failed_rows  fail_rate  passed
                   customer_id unique           10     0.0100   False
                       email not null           40     0.0398   False
                     age in [18, 100]           12     0.0119   False
               country in allowed set            9     0.0090   False
email matches [^@\s]+@[^@\s]+\.[a-z]+            0     0.0000    True

                                check  failed_rows  fail_rate  passed
                      order_id unique            0     0.0000    True
customer_id refers to an existing key           25     0.0083   False
                   amount is positive            7     0.0023   False
```

Every injected fault is found, with the count we planted: 10 rows in 5 duplicated ids, 12 impossible ages, 40 missing emails, 9 bad country codes, 25 orders pointing at nobody, 7 negative amounts. Note that the email format check passes with zero failures: it deliberately ignores missing values (those are the job of the `not_null` check), so each rule reports one kind of problem. The `failing_rows` helper returns the offending rows for inspection.

### Step 2: learn the rules from a good table, check the next batch

Rules inferred from a trusted reference table can then guard every later batch. We build the schema from a clean table and apply it to two new batches: one with faults, and one that has drifted without breaking any rule.

```python
from scipy import stats
from data_quality import infer_schema

reference, _, _ = make_tables(faulty=False, seed=0)
schema = infer_schema(reference)
print("inferred rules:", len(schema))
for c in schema[:4]:
    print("  ", c.name)

batch_a, _, _ = make_tables(faulty=False, seed=1)
batch_a.loc[:99, "country"] = "GB"                    # a new category appears
batch_a.loc[100:149, "age"] = batch_a.loc[100:149, "age"] * 12   # months instead of years
report = validate(batch_a, schema)
print("\nbatch A (new category, wrong unit):")
print(report[~report["passed"]].to_string(index=False))

batch_b, _, _ = make_tables(faulty=False, seed=2)
batch_b["age"] = np.clip(batch_b["age"] + 25, 18, 89)  # everyone is 25 years older, within range
report_b = validate(batch_b, schema)
print("\nbatch B (shifted ages): failing rules:", int((~report_b["passed"]).sum()))
ks = stats.ks_2samp(reference["age"], batch_b["age"])
print(f"two-sample KS test on age: statistic {ks.statistic:.2f}, p-value {ks.pvalue:.1e}")
```

Expected output:

```text
inferred rules: 9
   customer_id not null
   customer_id in [1.0, 1000.0]
   customer_id unique
   age not null

batch A (new category, wrong unit):
                 check  failed_rows  fail_rate  passed
   age in [18.0, 89.0]           50       0.05   False
country in allowed set          100       0.10   False

batch B (shifted ages): failing rules: 0
two-sample KS test on age: statistic 0.35, p-value 4.1e-54
```

Batch A fails exactly the rules it should: the unseen category and the out-of-range ages. Batch B passes every inferred rule (all ages are still between 18 and 89) yet its ages are clearly different, and only the distribution test sees it. Range and set checks guard against breakage; drift needs statistics ([14.8](../../14-ml-production/08-monitoring-and-drift/README.md)).

### Step 3: what label noise does to accuracy

We train a logistic regression classifier ([6.5](../../06-classical-ml/05-logistic-regression/README.md); here it is a black box that outputs class probabilities) on the 8×8 digits data (about 1,080 training images) after flipping a fraction of the training labels, and test on clean labels.

```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_quality import find_label_issues, flip_labels, confident_joint

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)

def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))

print("noise rate  flipped labels  test accuracy")
noisy = {}
for rate in (0.0, 0.1, 0.2, 0.4):
    y_noisy, flipped = flip_labels(y_tr, rate, 10, np.random.default_rng(0))
    noisy[rate] = (y_noisy, flipped)
    acc = make_model().fit(X_tr, y_noisy).score(X_te, y_te)
    print(f"{rate:10.0%} {flipped.sum():15} {acc:14.3f}")
```

Expected output:

```text
noise rate  flipped labels  test accuracy
        0%               0          0.968
       10%              99          0.951
       20%             212          0.928
       40%             407          0.893
```

Accuracy falls smoothly from 0.968 with clean labels to 0.893 when 40% of the labels are wrong. Symmetric noise is the mildest kind: each wrong label points at a random class, so no single wrong class competes with the true one in any region of the data. Structured noise, where the same confusion repeats, does more damage.

### Step 4: find the wrong labels

Out-of-fold probabilities come from 5-fold cross-validation: each training example is scored by a model that never saw it. Then `find_label_issues` applies the per-class thresholds.

```python
print("noise  flagged  precision  recall  accuracy after dropping flagged")
for rate in (0.0, 0.1, 0.2, 0.4):
    y_noisy, flipped = noisy[rate]
    probs = cross_val_predict(make_model(), X_tr, y_noisy,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
    issues = find_label_issues(probs, y_noisy)
    hits = (issues & flipped).sum()
    keep = ~issues
    acc = make_model().fit(X_tr[keep], y_noisy[keep]).score(X_te, y_te)
    print(f"{rate:4.0%} {issues.sum():8} {hits / max(issues.sum(), 1):10.2f} {hits / max(flipped.sum(), 1):7.2f} {acc:15.3f}")

# the confident joint at 20% noise: rows = given label, columns = confident true label
y_noisy, flipped = noisy[0.2]
probs = cross_val_predict(make_model(), X_tr, y_noisy,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
C = confident_joint(probs, y_noisy)
print("\nconfident joint at 20% noise (diagonal = agree; off-diagonal total =",
      int(C.sum() - np.trace(C)), "of", int(C.sum()), "counted)")
print(C)
```

Expected output:

```text
noise  flagged  precision  recall  accuracy after dropping flagged
  0%        2       0.00    0.00           0.968
 10%       68       0.97    0.67           0.957
 20%      171       0.93    0.75           0.943
 40%      396       0.88    0.86           0.918

confident joint at 20% noise (diagonal = agree; off-diagonal total = 171 of 821 counted)
[[72  1  2  1  2  4  3  1  0  2]
 [ 1 62  1  1  2  1  1  2  0  3]
 [ 1  2 59  2  3  2  2  3  1  2]
 [ 1  3  0 65  3  4  1  2  3  1]
 [ 2  3  1  2 71  6  0  3  0  1]
 [ 3  3  2  2  2 65  3  3  1  4]
 [ 1  2  2  2  3  2 74  2  4  1]
 [ 3  1  4  2  1  1  1 66  2  1]
 [ 3  0  2  1  0  5  2  0 51  2]
 [ 0  2  3  3  2  0  5  0  1 65]]
```

Most flagged examples are really mislabeled (precision 0.88 to 0.97), and the method finds from two thirds to six sevenths of the planted errors (recall). Dropping the flagged examples improves test accuracy at every noisy level, by 0.6, 1.5 and 2.5 points at 10%, 20% and 40% noise, using nothing but the noisy labels. With clean labels it flags only two images (none of them a planted error, hence precision and recall print as 0) and leaves the accuracy unchanged, which is the behaviour you want. The confident joint is a small table you can read: the diagonal holds the examples where the model and the labeller agree, and the off-diagonal entries show which classes get confused. Examples whose probabilities clear no class threshold are left out of the count (257 of 1,078 here).

(In this example we know which labels we flipped, so we can score the detector. In real data you would send the flagged examples to a human reviewer, and the precision is whatever the reviewer finds.)

### Step 5: Cohen's kappa by hand and against scikit-learn

Two annotators label 1,000 reviews as toxic (1) or not (0); 10% are toxic.

```python
from sklearn.metrics import cohen_kappa_score
from data_quality import cohen_kappa, fleiss_kappa, majority_vote, ratings_to_counts

rng = np.random.default_rng(0)
a = rng.choice([0, 1], 1000, p=[0.9, 0.1])
b = np.where(rng.random(1000) < 0.92, a, 1 - a)          # B copies A's label 92% of the time

table = pd.crosstab(a, b, rownames=["rater A"], colnames=["rater B"])
print(table)
p_o = (a == b).mean()
p_e = sum((a == c).mean() * (b == c).mean() for c in (0, 1))
print(f"\nobserved agreement p_o = {p_o:.3f}, chance agreement p_e = {p_e:.3f}")
print(f"kappa by hand = {(p_o - p_e) / (1 - p_e):.4f}, ours = {cohen_kappa(a, b):.4f}, "
      f"scikit-learn = {cohen_kappa_score(a, b):.4f}")
```

Expected output:

```text
rater B    0   1
rater A         
0        830  74
1          5  91

observed agreement p_o = 0.921, chance agreement p_e = 0.771
kappa by hand = 0.6555, ours = 0.6555, scikit-learn = 0.6555
```

92% raw agreement sounds excellent, but because 90% of the items are negative, two raters who rarely say "toxic" agree on about 77% of the items by chance alone, so kappa is 0.66, "substantial" by the usual bands but far from the 0.92 that raw agreement suggests. The lower the prevalence of the class you care about, the larger the gap. Now ordinal ratings and many raters:

```python
from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss_kappa

x = rng.integers(0, 5, 300)
z = np.clip(x + rng.integers(-1, 2, 300), 0, 4)               # rater Z is off by at most one step
for w in (None, "linear", "quadratic"):
    print(f"weights={w!s:10} ours {cohen_kappa(x, z, w):.4f}   scikit-learn {cohen_kappa_score(x, z, weights=w):.4f}")

truth_labels = rng.integers(0, 3, 200)
ratings = np.stack([np.where(rng.random(200) < 0.75, truth_labels, rng.integers(0, 3, 200))
                    for _ in range(5)], axis=1)              # five raters, each right ~83% of the time
counts = ratings_to_counts(ratings, 3)
print(f"\nFleiss kappa, five raters: ours {fleiss_kappa(counts):.4f}   statsmodels {sm_fleiss_kappa(counts):.4f}")
single = np.mean([(ratings[:, r] == truth_labels).mean() for r in range(5)])
voted = (majority_vote(ratings, 3) == truth_labels).mean()
print(f"accuracy of one annotator: {single:.3f}; majority vote of five: {voted:.3f}")
```

Expected output:

```text
weights=None       ours 0.3945   scikit-learn 0.3945
weights=linear     ours 0.7082   scikit-learn 0.7082
weights=quadratic  ours 0.8875   scikit-learn 0.8875

Fleiss kappa, five raters: ours 0.5985   statsmodels 0.5985
accuracy of one annotator: 0.847; majority vote of five: 0.970
```

All three variants of kappa match scikit-learn exactly, and Fleiss' kappa matches statsmodels. Each simulated annotator is right with probability 0.75 plus the chance of a lucky guess among three classes (0.75 + 0.25/3 ≈ 0.83); the measured accuracy of one annotator is 0.847 and the majority vote of five reaches 0.970, because independent errors rarely coincide.

### Step 6: when do more annotators help?

```python
from math import comb

def majority_accuracy(m, p):
    """P(majority of m independent annotators, each right with probability p, is right); m odd."""
    return sum(comb(m, k) * p ** k * (1 - p) ** (m - k) for k in range(m // 2 + 1, m + 1))

rng = np.random.default_rng(1)
p = 0.8
print("annotators  formula  simulated")
for m in (1, 3, 5, 7, 9):
    votes = rng.random((100_000, m)) < p                     # True = this annotator is right
    print(f"{m:10} {majority_accuracy(m, p):8.4f} {np.mean(votes.sum(axis=1) > m / 2):10.4f}")
```

Expected output:

```text
annotators  formula  simulated
         1   0.8000     0.7991
         3   0.8960     0.8959
         5   0.9421     0.9418
         7   0.9667     0.9661
         9   0.9804     0.9806
```

Going from one to three annotators lifts accuracy from 0.80 to 0.896; five give 0.942 ([Sheng et al. 2008](#references) study when extra labels pay off). Returns diminish quickly, and they exist only if errors are independent. If annotators share a misconception about an ambiguous class, adding more of them repeats the same mistake. Better guidelines and a small expert-reviewed gold set, used to check each annotator, are worth more than extra votes.

## Use it

Libraries package these ideas. Pandera and Great Expectations validate tables with declared schemas; scikit-learn and statsmodels provide agreement statistics (both used above to verify our versions); Cleanlab implements confident learning with more options than our sketch. None of the first three is installed with this book, so the code is shown without running:

```python
# no-run
# pip install pandera cleanlab        (optional)
import pandera.pandas as pa
from cleanlab.filter import find_label_issues

schema = pa.DataFrameSchema({
    "customer_id": pa.Column(int, unique=True),
    "age": pa.Column(float, pa.Check.in_range(18, 100), nullable=False),
    "country": pa.Column(str, pa.Check.isin(["DE", "ES", "FR", "IT", "PT"])),
})
schema.validate(customers, lazy=True)       # lazy: collect all failures instead of stopping at the first

issues = find_label_issues(labels=y_noisy, pred_probs=probs)    # indices of likely label errors
```

Our checks follow the same pattern: a declared rule, a count of failures, and a pass or fail against a tolerance. The one design question the libraries cannot answer is the policy: which rules block a pipeline, which only warn, and who owns the fix.

## Common mistakes

- **Validating only at the end.** A check on the model's inputs says a feature is broken, not which upstream job broke it. Validate at each boundary where a table is written or read ([5.7](../07-file-formats-and-pipelines/README.md)).
- **Writing rules from the same bad data they should guard.** An inferred schema from a table that already contains faults blesses them. Infer from a table someone has reviewed, and keep the rules in version control.
- **Treating raw agreement as quality.** With a rare class, 90% agreement can be chance. Report kappa, the class balance and the raw confusion table.
- **Using in-sample predictions to find label errors.** A model that trained on an example has partly memorised its label and will rarely contradict it. Use out-of-fold probabilities.
- **Deleting flagged examples automatically.** Hard but correct examples (rare classes, unusual cases) get flagged too. Review a sample, especially for classes with few examples, before removing or relabelling.

## Summary

- Data validation = named rules (completeness, uniqueness, range, domain, referential integrity, cross-field rules) run at every pipeline boundary, with tolerances and a policy for failure. Inferred rules catch breakage; distribution tests catch drift.
- Label noise reduces accuracy gradually under symmetric flips, and more under structured noise. Noisy labels can be found from out-of-fold probabilities by comparing each example's given label with the model's confident prediction (confident learning).
- Cohen's kappa = (p_o − p_e)/(1 − p_e) corrects raw agreement for chance, which matters most for rare classes; weighted kappa handles ordered labels; Fleiss' kappa handles many raters.
- Majority voting over m independent annotators with accuracy p has accuracy Σ_{k>m/2} C(m,k) pᵏ(1−p)^(m−k); the gain depends on independent errors.
- Verify the checks themselves: inject known faults and confirm that they are found.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next, classical machine learning begins: [6.1 What learning from data means](../../06-classical-ml/01-what-is-learning/README.md).

## References

- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37-46. https://doi.org/10.1177/001316446002000104
- Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. *Psychological Bulletin*, 76(5), 378-382. https://doi.org/10.1037/h0031619
- Landis, J. R., Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics*, 33(1), 159-174. https://doi.org/10.2307/2529310
- Dawid, A. P., Skene, A. M. (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. *Journal of the Royal Statistical Society, Series C*, 28(1), 20-28. https://doi.org/10.2307/2346806
- Frénay, B., Verleysen, M. (2014). Classification in the presence of label noise: a survey. *IEEE Transactions on Neural Networks and Learning Systems*, 25(5), 845-869. https://doi.org/10.1109/TNNLS.2013.2292894
- Breck, E., Polyzotis, N., Roy, S., Whang, S. E., Zinkevich, M. (2019). Data validation for machine learning. *Proceedings of MLSys 2019*. https://mlsys.org/Conferences/2019/doc/2019/167.pdf
- Northcutt, C. G., Jiang, L., Chuang, I. L. (2021). Confident learning: estimating uncertainty in dataset labels. *Journal of Artificial Intelligence Research*, 70, 1373-1411. https://doi.org/10.1613/jair.1.12125
- Northcutt, C. G., Athalye, A., Mueller, J. (2021). Pervasive label errors in test sets destabilize machine learning benchmarks. *NeurIPS 2021 Datasets and Benchmarks Track*. https://arxiv.org/abs/2103.14749
- Sambasivan, N., et al. (2021). "Everyone wants to do the model work, not the data work": data cascades in high-stakes AI. *CHI 2021*. https://doi.org/10.1145/3411764.3445518
- Sheng, V. S., Provost, F., Ipeirotis, P. G. (2008). Get another label? Improving data quality and data mining using multiple, noisy labelers. *KDD 2008*, 614-622. https://doi.org/10.1145/1401890.1401965
