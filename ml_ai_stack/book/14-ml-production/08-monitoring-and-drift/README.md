# 14.8 Monitoring and drift

> Track: **Core** · Time: ~150 min · Prerequisites: [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md), [3.11 Hypothesis testing](../../03-probability-and-statistics/11-hypothesis-testing/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [14.6 Model serving](../06-model-serving/README.md)
>
> You will be able to: tell label shift, covariate shift and concept drift apart, compute the Population Stability Index, the two-sample Kolmogorov-Smirnov test and KL and Jensen-Shannon divergence from scratch, check them against SciPy, explain why a drift alarm is not the same thing as a model failure, and build counters, gauges, histograms and alert rules (threshold for N windows, rate of change) for the operational signals that drift statistics do not cover, compare a challenger with the champion in shadow mode with a paired test, correct label-based metrics when labels exist only where the model looked, and choose between importance weights and dropping a feature after drift is found.

**Origin.** The Population Stability Index comes from credit scoring, where banks compare the score distribution of today's applicants with the one the scorecard was built on; it is described in scorecard textbooks such as Siddiqi's *Credit Risk Scorecards* ([Siddiqi 2006](#references)). The Kolmogorov-Smirnov test combines Kolmogorov's 1933 result on the distribution of the largest gap between an empirical and a true CDF with Smirnov's extension to two samples ([Kolmogorov 1933](#references), [Smirnov 1939](#references)). KL divergence is from Kullback and Leibler (1951) and the symmetric Jensen-Shannon variant from Lin (1991). The vocabulary for "what changed" (covariate shift, label shift, concept drift) is surveyed by Gama et al. (2014).

## Why this matters

A fraud model is trained on last year's transactions and works for months. Then a new payment method launches, the share of mobile purchases doubles, and the model's scores creep upward. Nobody notices for six weeks because the service is up, latency is fine and no error is logged: a model that is wrong still returns a perfectly well-formed answer. Ordinary software monitoring (is it running, how fast) says nothing about whether the predictions are still any good. ML monitoring has to watch the data, and where possible the outcomes, over time. This chapter builds the tools for the data side and is honest about what they cannot tell you.

## Intuition

A model learns from a sample drawn from the world at one time. In production the world keeps moving. Three different things can move, and they need different responses. Write x for the model inputs and y for the target.

| Name | What changes | What stays | Example |
| --- | --- | --- | --- |
| **Covariate shift** | P(x), the distribution of inputs | P(y given x), the rule linking inputs to outcomes | a marketing campaign brings younger customers; for a given age and income, default risk is the same |
| **Label shift** (prior shift) | P(y), how common each class is | P(x given y), what each class looks like | a disease outbreak makes the disease more common; its symptoms look as before |
| **Concept drift** | P(y given x) | (inputs may or may not change) | fraudsters change tactics, so the same transaction pattern now means something different |

The practical difference is what you can see without labels. Covariate shift shows in the inputs. Label shift shows in the inputs only through the classes' shifted mix, and in the predictions. **Concept drift can leave every input distribution untouched**, so it is invisible to any test that looks only at x: you need labels, which in many products arrive late (a loan defaults months later, a chargeback takes weeks).

```mermaid
flowchart TD
  A[Alert or suspicion] --> B{Do inputs P of x look different from training?}
  B -- no --> C{Do labels, or a proxy, show lower quality?}
  C -- yes --> D[Concept drift: P of y given x moved. Retrain on recent data]
  C -- no --> E[Probably fine. Keep monitoring]
  B -- yes --> F{Is quality still fine?}
  F -- yes --> G[Harmless shift, or a data pipeline change. Investigate, do not retrain blindly]
  F -- no --> H[Covariate or label shift hurt the model. Fix the pipeline, reweight or retrain]
```

Two warnings run through the whole chapter. First, **drift is not damage**: inputs can move without hurting the model (you will see accuracy go up under a covariate shift below). Second, **a statistical test answers "did the distribution change?", not "does it matter?"**. With enough data, every difference is statistically significant.

## The idea, precisely

Let `reference` be a sample from the data the model was trained or validated on, and `new` a recent window of production data. Each statistic compares the two.

### Population Stability Index (PSI)

Cut the range of one numeric feature into B bins. A common choice, and the one used here, is B = 10 bins with edges at the **reference** sample's quantiles, so each bin holds about 10 percent of the reference; the first and last bins are open-ended so that a value outside the old range is still counted. Let e_i be the share of the reference in bin i and a_i the share of the new data. Then

```text
PSI = Σ_i (a_i − e_i) · ln(a_i / e_i)
```

Each term is zero when a_i = e_i and positive otherwise (the factors a_i − e_i and ln(a_i/e_i) always have the same sign), so PSI ≥ 0, and PSI = 0 only if the two histograms are identical. An empty bin makes the logarithm blow up, so shares are clipped to a small floor (10⁻⁴ here).

Two facts make PSI easier to reason about.

1. **PSI is a symmetric KL divergence.** Splitting the product gives (a − e) ln(a/e) = a ln(a/e) + e ln(e/a), so PSI = KL(a ‖ e) + KL(e ‖ a), with KL defined below. That is why swapping the two samples gives the same value.
2. **For small differences PSI is a chi-square-like sum.** With ln(a/e) ≈ (a − e)/e when a is close to e, PSI ≈ Σ (a_i − e_i)² / e_i. If the two samples come from the *same* distribution, the shares still differ by sampling noise, and the expected PSI is about

```text
E[PSI | no drift] ≈ (B − 1) · (1/n + 1/m)
```

for samples of size n and m. (Each term (a_i − e_i)² has expectation about e_i(1 − e_i)(1/n + 1/m); divide by e_i and sum over B bins. With edges at the reference's own quantiles, e_i is fixed at 1/B by construction; the edges themselves are random, which contributes the 1/n part.) So PSI has a **noise floor that shrinks with sample size**: 0.09 for two samples of 200, 0.0036 for two of 5,000. The usual rule of thumb, PSI below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 large, was set for credit scorecards with large samples. It is a convention, not a theorem, and it is not a calibrated hypothesis test.

### The two-sample Kolmogorov-Smirnov (KS) test

The **empirical CDF** F(t) of a sample is the fraction of its values at or below t. The KS statistic is the largest vertical gap between the two empirical CDFs:

```text
D = max over t of |F_ref(t) − F_new(t)|
```

D lies between 0 (same CDF) and 1 (the samples do not overlap). Because it looks at the whole CDF, it needs no binning. It is only valid for continuous features (ties are handled, but the p-value is then conservative) and it is a test for one feature at a time.

Under the null hypothesis that both samples come from the same continuous distribution, √(nm/(n+m)) · D follows, for large samples, the **Kolmogorov distribution**, whose survival function is

```text
P(K > t) = 2 · Σ_{k≥1} (−1)^(k−1) · exp(−2 k² t²)
```

That gives a p-value. A tiny example by hand: reference {1, 2, 3} and new {2.5, 3.5, 4.5, 5.5}. At t = 3 the reference CDF is 1 and the new CDF is 1/4, a gap of 0.75, and no other point has a larger gap, so D = 0.75.

### KL and Jensen-Shannon divergence

For two discrete distributions p and q over the same bins, the **Kullback-Leibler divergence** is

```text
KL(p ‖ q) = Σ_i p_i · ln(p_i / q_i)       (in nats; 0 · ln 0 is taken as 0)
```

It is zero only when p = q and never negative. It is **not symmetric**, and it is **infinite** if q_i = 0 where p_i > 0: a single empty bin in the reference makes the divergence useless for drift. The **Jensen-Shannon divergence** fixes both problems by comparing each distribution with their average m = (p + q)/2:

```text
JS(p, q) = ½ · KL(p ‖ m) + ½ · KL(q ‖ m)
```

It is symmetric, always finite and at most ln 2 ≈ 0.693 nats.

### Operational metrics and alert rules

Drift statistics need a reference sample and a window of live data. A great deal of monitoring is simpler and cheaper: counting things inside a running system. Three kinds of metric cover nearly all of it. A **counter** only goes up (rows read, requests served, nulls seen); you report its increase per window, because the running total says nothing about now. A **gauge** is a level that goes up and down (queue length, the size of an output table, memory in use). A **histogram** (or timer) puts durations into buckets, so a service reports a latency distribution without storing every request; a percentile is then estimated from the buckets, with an error of at most one bucket width ([14.6](../06-model-serving/README.md) computes exact percentiles from raw values; [15.1](../../15-system-design/01-reliability-scalability-maintainability/README.md) discusses why monitoring systems use buckets). An **alert rule** turns a series of window values into an event: *threshold held for N consecutive windows* ignores a single noisy window, and *rate of change* (the value moved by more than a fraction since the last window) catches a level shift without anyone having to know in advance what the right level is.

## Build it

The code is in [`src/drift_monitor.py`](src/drift_monitor.py).

### Step 1: PSI by hand, then on data

Reference shares (0.5, 0.3, 0.2), new shares (0.4, 0.3, 0.3):

```python
import numpy as np

from drift_monitor import (bin_proportions, first_alert, js_divergence, kl_divergence, ks_pvalue,
                           ks_statistic, make_concept_world, make_covariate_world, make_world,
                           psi, psi_categorical, psi_label, windows_with_changepoint)

e = np.array([0.5, 0.3, 0.2])
a = np.array([0.4, 0.3, 0.3])
terms = (a - e) * np.log(a / e)
print("per-bin terms:", np.round(terms, 5), " PSI =", round(terms.sum(), 5), psi_label(terms.sum()))
```

Expected output:

```text
per-bin terms: [0.02231 0.      0.04055]  PSI = 0.06286 stable
```

Now a feature drawn from N(0, 1) as the reference, and new windows whose mean moves by `shift` standard deviations:

```python
rng = np.random.default_rng(0)
ref = rng.normal(size=5000)
print(f"{'shift':>5} {'PSI':>7} {'verdict':>9}")
for shift in [0.0, 0.1, 0.25, 0.5, 1.0]:
    new = rng.normal(shift, 1, 5000)
    v = psi(ref, new)
    print(f"{shift:>5} {v:>7.3f} {psi_label(v):>9}")
```

Expected output:

```text
shift     PSI   verdict
  0.0   0.005    stable
  0.1   0.015    stable
 0.25   0.064    stable
  0.5   0.250  moderate
  1.0   0.929     large
```

Under the common thresholds, "moderate" starts at a shift of about half a standard deviation. A shift of 0.25 standard deviations, enough to matter for some models, is still labelled "stable".

### Step 2: the noise floor

Two samples from the same distribution still give a positive PSI. Compare its average over 300 repeats with the formula (B − 1)(1/n + 1/m) = 9 · 2/n:

```python
for n in [200, 1000, 5000]:
    vals = [psi(rng.normal(size=n), rng.normal(size=n)) for _ in range(300)]
    print(f"n={n:>5}: mean PSI with no drift {np.mean(vals):.4f}   (bins-1)*(2/n) = {9 * 2 / n:.4f}")
```

Expected output:

```text
n=  200: mean PSI with no drift 0.0909   (bins-1)*(2/n) = 0.0900
n= 1000: mean PSI with no drift 0.0182   (bins-1)*(2/n) = 0.0180
n= 5000: mean PSI with no drift 0.0036   (bins-1)*(2/n) = 0.0036
```

The formula tracks the simulation closely. With 200 rows per window, a PSI of 0.09 is pure noise; a fixed threshold of 0.1 would be nearly useless there. Choose window sizes first, then thresholds.

### Step 3: the KS statistic and its p-value

`ks_statistic` merges both samples, evaluates both empirical CDFs at every observed value and takes the largest gap; `ks_pvalue` feeds √(nm/(n+m)) · D into the Kolmogorov series.

```python
print(f"{'shift':>5} {'D':>7} {'p-value':>10}")
for shift in [0.0, 0.05, 0.1, 0.25]:
    new = rng.normal(shift, 1, 5000)
    d = ks_statistic(ref, new)
    print(f"{shift:>5} {d:>7.4f} {ks_pvalue(d, 5000, 5000):>10.3g}")
```

Expected output:

```text
shift       D    p-value
  0.0  0.0176      0.421
 0.05  0.0356    0.00354
  0.1  0.0416   0.000349
 0.25  0.1226   4.59e-33
```

A shift of 0.05 standard deviations, which changes almost nothing for a model, already gives p < 0.01 with 5,000 rows each. This is the "significant is not important" trap: the p-value says how surprising this D would be if nothing had changed, and D (or PSI) says how much changed. Alert on an effect size, not on p alone.

### Step 4: KL and Jensen-Shannon divergence

```python
p = np.array([0.1, 0.4, 0.5])
q = np.array([0.3, 0.3, 0.4])
print("KL(p||q) =", round(kl_divergence(p, q), 5))
print("KL(q||p) =", round(kl_divergence(q, p), 5))
print("JS(p, q) =", round(js_divergence(p, q), 5))
print("KL with an empty bin:", kl_divergence(np.array([0.5, 0.5]), np.array([1.0, 0.0])),
      " JS:", round(js_divergence(np.array([0.5, 0.5]), np.array([1.0, 0.0])), 4))
```

Expected output:

```text
KL(p||q) = 0.11678
KL(q||p) = 0.15402
JS(p, q) = 0.03253
KL with an empty bin: inf  JS: 0.2158
```

KL differs by direction, and it is infinite when the second distribution has an empty bin where the first does not. JS stays finite (below ln 2 ≈ 0.6931) in the same situation. For drift monitoring the practical choice is therefore PSI or JS on binned data, not raw KL.

### Step 5: three kinds of drift, one model

We train a logistic regression on a reference sample and then score a new sample drawn under each kind of change. Two toy worlds are used. In the first, y depends on x through a fixed rule P(y = 1 given x) = sigmoid(2 · x₀); covariate shift moves x₀ and leaves the rule alone, and concept drift reverses the sign of the rule. In the second, x is generated from the class (feature 0 centred at +1 for class 1 and −1 for class 0), so changing the class mix is label shift. Feature 1 is pure noise in both. The table reports PSI per feature, the share of positives, and accuracy on reference and new data.

```python
from sklearn.linear_model import LogisticRegression


def report(name, ref_xy, new_xy, clf):
    (Xr, yr), (Xn, yn) = ref_xy, new_xy
    print(f"{name:<22} {psi(Xr[:, 0], Xn[:, 0]):>8.3f} {psi(Xr[:, 1], Xn[:, 1]):>8.3f} "
          f"{yr.mean():>6.2f}->{yn.mean():.2f} {clf.score(Xr, yr):>6.3f}->{clf.score(Xn, yn):.3f}")


rng = np.random.default_rng(0)
print(f"{'scenario':<22} {'PSI x0':>8} {'PSI x1':>8} {'P(y=1)':>12} {'accuracy':>13}")
ref_xy = make_covariate_world(5000, rng)
clf = LogisticRegression().fit(*ref_xy)
report("no drift", ref_xy, make_covariate_world(5000, rng), clf)
report("covariate shift", ref_xy, make_covariate_world(5000, rng, shift=1.0), clf)
report("concept drift", ref_xy, make_concept_world(5000, rng, drift=True), clf)
ref_xy = make_world(5000, rng)
clf = LogisticRegression().fit(*ref_xy)
report("no drift (class-gen)", ref_xy, make_world(5000, rng), clf)
report("label shift", ref_xy, make_world(5000, rng, prior=0.2), clf)
report("concept drift (class)", ref_xy, make_world(5000, rng, flip=True), clf)
```

Expected output:

```text
scenario                 PSI x0   PSI x1       P(y=1)      accuracy
no drift                  0.004    0.005   0.49->0.51  0.783->0.774
covariate shift           0.940    0.008   0.49->0.78  0.783->0.846
concept drift             0.002    0.006   0.49->0.50  0.783->0.223
no drift (class-gen)      0.005    0.001   0.51->0.52  0.841->0.848
label shift               0.202    0.003   0.51->0.21  0.841->0.836
concept drift (class)     0.004    0.002   0.51->0.51  0.841->0.158
```

Read the table row by row.

- **Covariate shift.** PSI on x₀ is huge (0.94) and x₁ is quiet, so the alarm points at the right feature. Accuracy went **up**, because moved-out inputs sit farther from the decision boundary and are easier. Drift detected, no damage. The share of positives moved as well, because in this world y depends on x: a moving label rate does not by itself mean label shift.
- **Label shift.** PSI on x₀ is large (0.20) even though P(x given y) did not change: the inputs move because the class mix moved. Accuracy barely changes in this symmetric toy, but the model's predicted probabilities are now miscalibrated for the new prior (it still assumes 50 percent positives). Lipton et al. (2018) show how to estimate and correct for label shift using a classifier's predictions.
- **Concept drift.** Both PSIs are at the no-drift level and the label rate is unchanged, yet accuracy collapsed far below chance: the rule reversed. No test on x can see this. Only labels (or a proxy for them, such as clicks, returns or user corrections) reveal it.

That is the main lesson of the chapter: input monitoring is cheap and early but can fire without damage and stay silent through the worst failures; outcome monitoring is the only direct measure of quality but arrives late. A real setup uses both.

### Step 6: many features, many false alarms

Monitoring 20 features with a KS test at the 5 percent level each means that even with no drift at all, the chance that at least one feature fires is 1 − 0.95²⁰ ≈ 0.64 if the features are independent. Simulate it:

```python
rng = np.random.default_rng(0)
trials, d = 500, 20
hits = 0
for _ in range(trials):
    A, B = rng.normal(size=(1000, d)), rng.normal(size=(1000, d))
    hits += any(ks_pvalue(ks_statistic(A[:, j], B[:, j]), 1000, 1000) < 0.05 for j in range(d))
print(f"P(at least one of {d} features flagged, no drift) simulated {hits / trials:.3f}, theory {1 - 0.95 ** d:.3f}")
```

Expected output:

```text
P(at least one of 20 features flagged, no drift) simulated 0.600, theory 0.642
```

The simulation is about two standard errors (0.04) below the theory (500 trials give a standard error of about 0.02); the gap comes from the asymptotic KS p-value being conservative at n = 1,000, so slightly fewer tests fire than at an exact 5 percent level. Fixes: divide the level by the number of features (Bonferroni, exercise 4), or alert on the effect size, or on the fraction of features that moved.

### Step 7: windows, thresholds and detection delay

A stream of 30 windows of 500 rows: the first 15 come from the reference distribution, then the mean moves. We raise an alert at the first window whose statistic exceeds 0.1, and repeat 200 times.

```python
rng = np.random.default_rng(0)
ref = rng.normal(size=5000)
for shift in [0.2, 0.5]:
    for name, stat in [("PSI", psi), ("KS D", ks_statistic)]:
        delays = []
        for _ in range(200):
            w = windows_with_changepoint(30, 15, 500, rng, shift)
            i = first_alert(w, ref, stat, 0.1)
            delays.append(np.nan if i is None else i - 15)
        d = np.array(delays)
        print(f"shift {shift}  {name:<5} threshold 0.1: caught {np.mean(~np.isnan(d)):.0%}, "
              f"mean delay {np.nanmean(d):.1f} windows, alarms before change {np.mean(d < 0):.0%}")
```

Expected output:

```text
shift 0.2  PSI   threshold 0.1: caught 52%, mean delay 5.9 windows, alarms before change 0%
shift 0.2  KS D  threshold 0.1: caught 100%, mean delay 0.6 windows, alarms before change 0%
shift 0.5  PSI   threshold 0.1: caught 100%, mean delay 0.0 windows, alarms before change 0%
shift 0.5  KS D  threshold 0.1: caught 100%, mean delay 0.0 windows, alarms before change 0%
```

The two thresholds are not comparable: D = 0.1 sits above the noise level for 500-row windows (the 5 percent critical value is about 1.36 · √(2/500) ≈ 0.086), while PSI = 0.1 corresponds to a shift of roughly 0.3 standard deviations. For the 0.2 shift PSI misses about half the runs inside the 15 windows after the change; for the 0.5 shift both fire immediately. The point is not that KS beats PSI but that a threshold is a decision about the smallest shift you care about, and it must be checked against no-drift windows (here, zero alarms before the change) before it goes live.

### Step 8: operational metrics and alerts

`MetricsRegistry` in `src/ops_metrics.py` keeps named counters, gauges and histograms, closes a **window** (a snapshot of every metric, with counters reported as increases) and stores the history. First the three metric types, with the same 20,000 request durations sent to a histogram and measured exactly:

```python
import numpy as np
from ops_metrics import Counter, Histogram, MetricsRegistry, ThresholdRule, ChangeRule, evaluate_rules

c = Counter()
c.inc(3)
c.inc(2)
try:
    c.inc(-1)
except ValueError as e:
    print("counter total", c.value, "| decrement refused:", e)

rng = np.random.default_rng(0)
durations = rng.lognormal(mean=-3.5, sigma=0.7, size=20_000)           # seconds; median about 30 ms
edges = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0]
h = Histogram(edges)
for d in durations:
    h.observe(d)
print("percentile  exact (ms)  from buckets (ms)")
for pct in (50, 95, 99):
    print(f"p{pct:<9d} {1000 * np.percentile(durations, pct):10.1f}  {1000 * h.percentile(pct):17.1f}")
```

```text
counter total 5.0 | decrement refused: a counter cannot decrease
percentile  exact (ms)  from buckets (ms)
p50              30.1               30.1
p95              94.7               96.6
p99             152.2              156.3
```

The bucket estimate lands inside the right bucket, so it is within one bucket width of the exact value, and the finer the buckets near the percentile you care about, the better. Now two worked cases. The first is a batch job that processes 1,000 rows a window and counts the nulls in two columns. From window 7 a broken upstream join leaves about 20% of `age` empty. A derived metric turns the two counters into a null rate, and the rule fires when the rate is above 5% for two windows in a row (a single bad window does not page anyone):

```python
rng = np.random.default_rng(0)
reg = MetricsRegistry()
reg.derive("null_rate.age", lambda w: w["nulls.age"] / w["rows"])
reg.derive("null_rate.city", lambda w: w["nulls.city"] / w["rows"])
for window in range(12):
    rows = 1000
    reg.counter("rows").inc(rows)
    reg.counter("nulls.age").inc(rng.binomial(rows, 0.01 if window < 7 else 0.20))
    reg.counter("nulls.city").inc(rng.binomial(rows, 0.02))
    reg.close_window()

print("window  age null rate  city null rate")
for i, w in enumerate(reg.history):
    print(f"{i:6d}  {w['null_rate.age']:13.3f}  {w['null_rate.city']:14.3f}")
rules = [ThresholdRule("age nulls above 5% for 2 windows", "null_rate.age", 0.05, "above", 2),
         ThresholdRule("city nulls above 5% for 2 windows", "null_rate.city", 0.05, "above", 2)]
print(evaluate_rules(reg.history, rules))
```

```text
window  age null rate  city null rate
     0          0.011           0.017
     1          0.005           0.011
     2          0.013           0.026
     3          0.011           0.023
     4          0.010           0.027
     5          0.013           0.009
     6          0.013           0.012
     7          0.192           0.025
     8          0.214           0.019
     9          0.198           0.022
    10          0.190           0.030
    11          0.185           0.015
[(8, 'age nulls above 5% for 2 windows', 'firing')]
```

The rule fires in window 8, one window after the fault began, because it waits for two bad windows; a threshold of one window would fire in window 7 and also page on every random blip. The `city` rule never fires. The second case: a nightly job writes an output table of about 2.8 GB. After a code change in run 9 it silently writes only about 100 MB (a filter now drops almost every row). The job does not crash, and CPU and memory look normal, so resource alerts stay quiet. A rule on the table size, written as a rate of change, needs no knowledge of the "right" size:

```python
rng = np.random.default_rng(1)
reg = MetricsRegistry()
for run in range(14):
    reg.gauge("cpu_percent").set(rng.normal(55, 4))
    reg.gauge("memory_gb").set(rng.normal(11.5, 0.4))
    reg.gauge("output_gb").set(rng.normal(2.8, 0.1) if run < 9 else rng.normal(0.10, 0.01))
    reg.close_window()
rules = [ThresholdRule("cpu above 90%", "cpu_percent", 90),
         ThresholdRule("memory above 24 GB", "memory_gb", 24),
         ChangeRule("output size fell by more than 50%", "output_gb", 0.5, "drop")]
print([round(w["output_gb"], 2) for w in reg.history])
print(evaluate_rules(reg.history, rules))
```

```text
[2.83, 2.84, 2.84, 2.85, 2.75, 2.77, 2.8, 2.9, 2.78, 0.1, 0.1, 0.11, 0.1, 0.09]
[(9, 'output size fell by more than 50%', 'firing'), (10, 'output size fell by more than 50%', 'resolved')]
```

Only the change rule fires, in run 9, and it resolves in the next window because the new level is the new normal: a rate-of-change alert reports the moment of the shift, so it should open a ticket that someone has to close, not stay red. A static floor ("below 1 GB for one window") would also have caught it and stays firing, but only because someone chose 1 GB; the change rule needs no such choice and works for a table that is expected to grow. Combining both is common.

### Step 9: champion and challenger in production

An offline comparison says a new model is better on old data. Before it replaces the **champion** (the model in production) you want evidence on live traffic. In **shadow mode** the **challenger** scores the same live requests as the champion, its answers are logged and never used, and the two sets of losses are compared when the true outcomes arrive. The code is in [`src/champion_challenger.py`](src/champion_challenger.py); [Treveil et al. (2020)](#references), chapter 7, describe the pattern.

**Why pairing wins.** Every request has a difficulty that both models share: a hard request is a large loss for the champion and for the challenger. Pairing the two losses per request cancels that shared part, so the test looks only at the difference. An A/B split sends different requests to each model, so the difference between requests stays in the noise. With paired differences dᵢ = lossᵢ(champion) − lossᵢ(challenger), the test statistic is t = d̄ / (s_d / √n), compared with a t distribution with n − 1 degrees of freedom. The unpaired Welch statistic divides the difference of the arm means by the square root of the sum of the two squared standard errors.

```python
from scipy import stats
from champion_challenger import paired_t_test, simulate_losses, simulate_power, welch_t_test

cc_rng = np.random.default_rng(0)
champ, chall = simulate_losses(300, effect=0.1, rng=cc_rng)        # the challenger is better by 0.1 on average
mine, theirs = paired_t_test(champ, chall), stats.ttest_rel(champ, chall)
print("paired : mean diff %.4f  t %.3f  p %.2e   scipy t %.3f p %.2e" % (*mine, theirs.statistic, theirs.pvalue))
mine, theirs = welch_t_test(champ[:150], chall[150:]), stats.ttest_ind(champ[:150], chall[150:], equal_var=False)
print("welch  : mean diff %.4f  t %.3f  p %.2e   scipy t %.3f p %.2e" % (*mine, theirs.statistic, theirs.pvalue))

print("\nrequests  power shadow (paired)  power A/B split (Welch)   [true gain 0.1, 400 simulated experiments]")
for n in (50, 100, 200, 400, 1600, 6400):
    p_paired, p_ab = simulate_power(n, 0.1, reps=400)
    print(f"{n:>8}  {p_paired:>20.2f}  {p_ab:>23.2f}")
print("rejection rate with no true gain, n = 1000 (paired, A/B):", simulate_power(1000, 0.0, reps=1000))
```

Expected output:

```text
paired : mean diff 0.1065  t 7.017  p 1.52e-11   scipy t 7.017 p 1.52e-11
welch  : mean diff -0.1383  t -0.897  p 3.70e-01   scipy t -0.897 p 3.70e-01

requests  power shadow (paired)  power A/B split (Welch)   [true gain 0.1, 400 simulated experiments]
      50                  0.68                     0.05
     100                  0.95                     0.05
     200                  1.00                     0.07
     400                  1.00                     0.11
    1600                  1.00                     0.25
    6400                  1.00                     0.79
rejection rate with no true gain, n = 1000 (paired, A/B): (0.055, 0.07)
```

The same traffic that gives the shadow design about 95% power at 100 requests gives the A/B split about 5%, and the split needs more than six thousand requests to reach 80%. With no real difference both designs reject only about 5 to 7% of the time, as a test at the 5% level should (the paired test is exact, the Welch test is approximate). The effect size here (0.1 against a typical loss near 2) is small: the shadow comparison can see it because it looks at differences, not levels.

**When shadow mode is not enough.** In shadow mode the challenger's answer is never shown, so you learn how it would have scored on the requests the champion handled. If the outcome depends on what the user was shown (which item was recommended, which price was offered, whether a transaction was blocked), the challenger's counterfactual outcome is not observed and only a live split can measure it. Run a shadow comparison first, as a cheap safety check and to compare predictions with each other; use an A/B test ([5.6](../../05-data-science/06-experiments-and-ab-testing/README.md)) for the final decision when the outcome depends on the action.

**The runner.** A shadow system has rules that are easy to break: the challenger's failure or slowness must never touch the response, its side effects must not happen (no second charge, no second email), and both outputs are logged under the same request id. `ShadowRunner` shows them.

```python
from champion_challenger import ShadowRunner

charges = []
def champion(x): return x * 2
def challenger(x):
    if x == 3:
        raise RuntimeError("model crashed on this input")
    return x * 2 + 1

runner = ShadowRunner(champion, challenger, sample_rate=1.0, side_effect=lambda rid, out: charges.append((rid, out)),
                      champion_id="v7", challenger_id="v8")
responses = [runner.handle(f"req-{i}", i) for i in range(6)]
log = runner.drain()
print("responses       :", responses)
print("side effects    :", len(charges), "(one per request, champion only)")
print("shadowed        :", len(log), "of 6 requests (sample_rate 1.0)")
for rec in sorted(log, key=lambda r: r["request_id"]):
    print(" ", rec["request_id"], rec["champion"], rec["champion_output"], "|", rec["challenger"], rec["challenger_output"], rec["challenger_error"])
half = ShadowRunner(champion, challenger, sample_rate=0.5)
print("sampled share with sample_rate 0.5 over 20,000 ids:", round(float(np.mean([half.sampled(f"id-{i}") for i in range(20000)])), 3))
```

Expected output:

```text
responses       : [0, 2, 4, 6, 8, 10]
side effects    : 6 (one per request, champion only)
shadowed        : 6 of 6 requests (sample_rate 1.0)
  req-0 v7 0 | v8 1 None
  req-1 v7 2 | v8 3 None
  req-2 v7 4 | v8 5 None
  req-3 v7 6 | v8 None RuntimeError: model crashed on this input
  req-4 v7 8 | v8 9 None
  req-5 v7 10 | v8 11 None
sampled share with sample_rate 0.5 over 20,000 ids: 0.505
```

Three operational points. First, shadowing costs: the challenger doubles the load on the model servers, and if either model calls an external API (an enrichment service, a paid endpoint) it doubles those calls too, so shadow a random fraction of requests when that matters, which the runner does by hashing the request id. Second, latency numbers from a shadow run are biased: caches warmed by the champion's call make the challenger look faster, or the reverse if it runs on busier hardware, so compare latency in a controlled load test ([14.6](../06-model-serving/README.md)). Third, log enough to join later: the request id, both model ids, both outputs, and the true outcome when it arrives.

### Step 10: labels only where the model looked

Monitoring that compares predictions with outcomes assumes outcomes exist for the requests you care about. Often they do not: a fraud team investigates only the transactions the model flags, and a lender sees repayment only for the applicants it approved. This is **selective labels**, and it makes the label-based numbers wrong in a predictable way. The code is in [`src/selective_labels.py`](src/selective_labels.py).

**Fraud.** A model was trained before a new fraud pattern appeared: fraud on new devices when both the amount and the transaction velocity are low. The model scores that region as safe, so those transactions are never flagged and never investigated. Only the top 8% of scores are flagged and investigated, so every flagged transaction has a label. We compare the metrics computed from the labelled rows with the truth, which a simulation lets us see.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from selective_labels import audit_sample, ht_recall_precision, make_transactions, naive_recall_precision

def booster():
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=8, random_state=0)

sl_rng = np.random.default_rng(0)
X_old, y_old = make_transactions(20000, sl_rng, pattern_b=False)
old_model = booster().fit(X_old, y_old)
X_live, y_live = make_transactions(50000, sl_rng, pattern_b=True)
score = old_model.predict_proba(X_live)[:, 1]
flagged = score >= np.quantile(score, 0.92)
true_recall = (flagged & (y_live == 1)).sum() / y_live.sum()
true_precision = (flagged & (y_live == 1)).sum() / flagged.sum()

labelled, pi = audit_sample(flagged, audit_rate=0.02, rng=sl_rng)
print(f"live fraud rate {y_live.mean():.3f}; flagged {flagged.sum()}; labelled with a 2% audit {labelled.sum()}")
print(f"truth                     recall {true_recall:.3f}  precision {true_precision:.3f}")
only_flagged = naive_recall_precision(y_live, flagged, flagged)
print(f"labels of flagged only    recall {only_flagged[0]:.3f}  precision {only_flagged[1]:.3f}")
naive = naive_recall_precision(y_live, flagged, labelled)
print(f"audit, no weights         recall {naive[0]:.3f}  precision {naive[1]:.3f}")
ht = ht_recall_precision(y_live, flagged, labelled, pi)
print(f"audit, inverse weights    recall {ht[0]:.3f}  precision {ht[1]:.3f}")

estimates = []
for seed in range(40):
    lab, pi_s = audit_sample(flagged, 0.02, np.random.default_rng(100 + seed))
    estimates.append(ht_recall_precision(y_live, flagged, lab, pi_s)[0])
print(f"inverse-weighted recall over 40 audit draws: mean {np.mean(estimates):.3f}, sd {np.std(estimates):.3f}")
```

Expected output:

```text
live fraud rate 0.059; flagged 4001; labelled with a 2% audit 4894
truth                     recall 0.456  precision 0.338
labels of flagged only    recall 1.000  precision 0.338
audit, no weights         recall 0.977  precision 0.338
audit, inverse weights    recall 0.458  precision 0.338
inverse-weighted recall over 40 audit draws: mean 0.457, sd 0.041
```

If only the flagged rows are labelled, recall is 1 by construction, because every fraud in the labelled data was flagged; the frauds the model misses never entered the data. Precision is fine, since every flagged row is labelled. The remedy is to also label a **uniform random sample** of the unflagged rows, whose inclusion probability r is known by design. Every labelled row then stands for 1/π rows (π = 1 for flagged, r for the rest), and the weighted counts are unbiased estimates of the full-population counts: this is the **Horvitz–Thompson** estimator ([Horvitz and Thompson 1952](#references)). Counting each audited row once, with no weights, still overstates recall (0.977 in the run above) because the audit rows are far fewer than the unflagged rows they stand for. The weighted estimate sits near the truth and varies with the audit draw, so report its spread. A larger audit sample lowers the spread, at the price of investigator time, so choose it from the precision you need on recall, not from the budget alone.

**The retrained model.** Labels are also the training data of the next model. We retrain on what the fraud team could label, and compare recall at the same alert budget on a fresh sample.

```python
X_fresh, y_fresh = make_transactions(50000, np.random.default_rng(9), pattern_b=True)

def recall_at_budget(model):
    s = model.predict_proba(X_fresh)[:, 1]
    return float(((s >= np.quantile(s, 0.92)) & (y_fresh == 1)).sum() / y_fresh.sum())

weights = (1.0 / pi)[labelled]
print(f"{'old model':<40} recall at 8% alerts {recall_at_budget(old_model):.3f}")
for name, rows, w in [("retrain on flagged rows only", flagged, None),
                      ("retrain on flagged + audit, unweighted", labelled, None),
                      ("retrain on flagged + audit, weighted", labelled, weights),
                      ("oracle: every label known", np.ones(len(y_live), bool), None)]:
    m = booster().fit(X_live[rows], y_live[rows], sample_weight=w)
    print(f"{name:<40} recall at 8% alerts {recall_at_budget(m):.3f}")
```

Expected output:

```text
old model                                recall at 8% alerts 0.466
retrain on flagged rows only             recall at 8% alerts 0.459
retrain on flagged + audit, unweighted   recall at 8% alerts 0.656
retrain on flagged + audit, weighted     recall at 8% alerts 0.612
oracle: every label known                recall at 8% alerts 0.681
```

A model retrained on the flagged rows alone is the old model again: it has never seen a fraud in the region it scores low, so it cannot learn that the region matters. Adding the audit sample gives it those examples. In this run the unweighted fit does better than the weighted one: weights of 50 on a few audited rows make the fit noisy. Weights matter most for estimating metrics and for models that are too simple for the data; for a flexible model, the audit rows themselves are what count. The general lesson holds either way: a feedback loop in which the model decides what gets labelled will not discover what it misses ([15.14](../../15-system-design/14-ml-system-design/README.md) and [15.22](../../15-system-design/22-ml-design-patterns-resilient-serving/README.md) discuss feedback loops and continued evaluation).

**Credit and reject inference.** A lender sees whether a customer repays only if it approved the loan. Outcomes exist for approved applicants; for the rejected ones we never learn. A model retrained on approved applicants is accurate where the old scorecard approved and is extrapolating where it did not. The problem of estimating how rejected applicants would have behaved is called **reject inference** ([Hand and Henley 1997](#references)). We simulate applicants whose default risk is convex in the debt ratio, approve the safest 60% by an old linear scorecard, and fit a logistic regression (linear in both features, so it is wrong in the tails, as real models are) on different data.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from selective_labels import approve, make_applicants, old_score

ap_rng = np.random.default_rng(0)
X_ap, y_ap, p_ap = make_applicants(40000, ap_rng)
X_te_ap, y_te_ap, p_te_ap = make_applicants(40000, np.random.default_rng(5))
rejected_te = old_score(X_te_ap) >= np.quantile(old_score(X_ap), 0.6)
print(f"default rate: approved {y_ap[old_score(X_ap) < np.quantile(old_score(X_ap), 0.6)].mean():.3f}, "
      f"rejected {y_ap[old_score(X_ap) >= np.quantile(old_score(X_ap), 0.6)].mean():.3f}")

def evaluate(name, model):
    q = model.predict_proba(X_te_ap)[:, 1]
    print(f"{name:<34} AUC {roc_auc_score(y_te_ap, q):.3f}  AUC on rejected {roc_auc_score(y_te_ap[rejected_te], q[rejected_te]):.3f}  "
          f"predicted default rate of rejected {q[rejected_te].mean():.3f} (truth {p_te_ap[rejected_te].mean():.3f})")

approved, _ = approve(X_ap, 0.6, 0.0, ap_rng)
evaluate("fit on approved only", LogisticRegression(C=100).fit(X_ap[approved], y_ap[approved]))
approved_x, prob = approve(X_ap, 0.6, 0.05, ap_rng)
w_ap = (1.0 / prob)[approved_x]
evaluate("5% random approvals, unweighted", LogisticRegression(C=100).fit(X_ap[approved_x], y_ap[approved_x]))
evaluate("5% random approvals, weighted", LogisticRegression(C=100).fit(X_ap[approved_x], y_ap[approved_x], sample_weight=w_ap))
evaluate("oracle: every outcome known", LogisticRegression(C=100).fit(X_ap, y_ap))
```

Expected output:

```text
default rate: approved 0.226, rejected 0.588
fit on approved only               AUC 0.667  AUC on rejected 0.484  predicted default rate of rejected 0.349 (truth 0.590)
5% random approvals, unweighted    AUC 0.700  AUC on rejected 0.525  predicted default rate of rejected 0.408 (truth 0.590)
5% random approvals, weighted      AUC 0.746  AUC on rejected 0.698  predicted default rate of rejected 0.553 (truth 0.590)
oracle: every outcome known        AUC 0.746  AUC on rejected 0.693  predicted default rate of rejected 0.572 (truth 0.590)
```

Fitted on approved applicants only, the model predicts a default rate of about a third for the rejected region where the real rate is near 59%, and it ranks the rejected applicants no better than a coin (AUC about 0.48). Approving a small random share of applicants below the cut-off, a deliberate and priced experiment, lets weights of 1/probability rebuild the applicant population: the weighted fit is close to the oracle. A deterministic cut-off with no randomness cannot be corrected by reweighting at all, since a group with approval probability zero has no rows to weight. Methods that infer the rejected outcomes from the approved ones rest on untestable assumptions, which is why a controlled exploration share is worth its cost when the regulator and the business accept it.

### Step 11: after drift is found, reweight or drop

An alarm from Steps 1 to 8 is a question, and the answers differ. [Treveil et al. (2020)](#references), chapter 7, name two root causes of data drift: **sample selection bias** (the training sample over-represents some part of the population) and **non-stationarity** (the world moved, for example with the season). The mitigation depends on which one it is, and whether P(y given x) stayed fixed. The code is in [`src/covariate_reweight.py`](src/covariate_reweight.py).

**A known shift: importance weights.** If P(y given x) is unchanged and only the input distribution moved from p_train(x) to p_new(x), the risk on the new data is E over p_new of the loss = E over p_train of [ (p_new(x) / p_train(x)) · loss ]. So give each training row the weight w(x) = p_new(x) / p_train(x) and a model fitted with those weights targets the new distribution ([Shimodaira 2000](#references)). Suppose spend depends on a group (older customers have a different slope), the training sample was 30% older customers, and today's customers are 60% older. The weight of the older group is 0.60 / 0.30 = 2 and of the other group 0.40 / 0.70 ≈ 0.57. The model below is a single line in x that ignores the group, so it cannot be right for both and chooses by weight.

```python
from sklearn.linear_model import LinearRegression
from covariate_reweight import density_ratio_weights, effective_sample_size, group_weights, weighted_mse


def spend_world(n, older_share, rng):
    older = (rng.random(n) < older_share).astype(int)
    x = rng.normal(size=n)
    y = np.where(older == 1, 3 + 0.5 * x, 1 + 2.0 * x) + rng.normal(0, 0.5, n)
    return x[:, None], y, older


rw_rng = np.random.default_rng(0)
X_trn, y_trn, g_trn = spend_world(2000, 0.3, rw_rng)
X_new, y_new, g_new = spend_world(5000, 0.6, rw_rng)
gw = group_weights({"older": 0.3, "other": 0.7}, {"older": 0.6, "other": 0.4})
print("group weights:", {k: round(v, 3) for k, v in gw.items()})
sample_w = np.where(g_trn == 1, gw["older"], gw["other"])
print("sum of weights / n:", round(float(sample_w.sum() / len(sample_w)), 3))
for name, w in [("plain fit", None), ("importance-weighted fit", sample_w)]:
    m = LinearRegression().fit(X_trn, y_trn, sample_weight=w)
    print(f"{name:<26} MSE on the new customers {weighted_mse(y_new, m.predict(X_new)):.3f}")
print(f"{'fitted on new data (oracle)':<26} MSE on the new customers "
      f"{weighted_mse(y_new, LinearRegression().fit(X_new, y_new).predict(X_new)):.3f}")
```

Expected output:

```text
group weights: {'older': 2.0, 'other': 0.571}
sum of weights / n: 1.003
plain fit                  MSE on the new customers 2.310
importance-weighted fit    MSE on the new customers 1.694
fitted on new data (oracle) MSE on the new customers 1.692
```

The weighted fit matches the oracle that was fitted on the new population. The weights sum to about n, so the fit uses the same amount of data, rearranged.

**When the shift is not a few groups: estimate the density ratio with a classifier.** The domain classifier described in the [Use it](#use-it) section below separates reference rows from new rows. Bayes' rule turns its output c(x) = P(new given x) into the ratio: p_new(x) / p_ref(x) = (c / (1 − c)) · (n_ref / n_new) ([Sugiyama et al. 2007](#references) develop density-ratio estimation). Here x moves from N(0, 1) to N(1, 1), for which the true ratio is exp(x − 0.5), and a straight line is fitted to a curved relationship.

```python
def curved_world(n, mean, rng):
    x = rng.normal(mean, 1.0, (n, 1))
    return x, np.sin(1.5 * x[:, 0]) + 0.1 * rng.normal(size=n)

X_ref, y_ref = curved_world(3000, 0.0, rw_rng)
X_shift, y_shift = curved_world(3000, 1.0, rw_rng)
w_hat = density_ratio_weights(X_ref, X_shift)
w_true = np.exp(X_ref[:, 0] - 0.5)
print(f"correlation of estimated and true weights: {np.corrcoef(w_hat, w_true)[0, 1]:.4f}; mean weight {w_hat.mean():.3f}")
print(f"effective sample size: {effective_sample_size(w_hat):.0f} of {len(w_hat)}")
for name, w in [("plain fit", None), ("weighted by the classifier", w_hat), ("weighted by the true ratio", w_true)]:
    m = LinearRegression().fit(X_ref, y_ref, sample_weight=w)
    print(f"{name:<28} MSE on the shifted data {weighted_mse(y_shift, m.predict(X_shift)):.3f}")
```

Expected output:

```text
correlation of estimated and true weights: 0.9999; mean weight 1.013
effective sample size: 934 of 3000
plain fit                    MSE on the shifted data 0.634
weighted by the classifier   MSE on the shifted data 0.409
weighted by the true ratio   MSE on the shifted data 0.407
```

The estimated weights are almost the true ones. The **effective sample size** (Σw)² / Σw² says how many equally weighted rows the weighted sample is worth: it fell from 3,000 to about 930, because a few reference rows near the new mean carry large weights. A shift that leaves little overlap between the two samples produces a few huge weights and an unstable fit, so check the effective sample size, clip extreme weights, and prefer fixing the data (collect more from the new region) when overlap is thin.

**When reweighting cannot help.** Importance weights fix a change in P(x) with P(y given x) fixed. If the relationship itself changed (concept drift, Step 5) the weights cannot repair it.

```python
def line_world(n, slope, rng):
    x = rng.normal(size=(n, 1))
    return x, slope * x[:, 0] + 0.3 * rng.normal(size=n)

X_a, y_a = line_world(2000, 2.0, rw_rng)
X_b, y_b = line_world(2000, -2.0, rw_rng)                 # same inputs, the rule reversed
w_same = density_ratio_weights(X_a, X_b)
print(f"weights when only the rule changed: mean {w_same.mean():.2f}, effective size {effective_sample_size(w_same):.0f} of {len(w_same)}")
m = LinearRegression().fit(X_a, y_a, sample_weight=w_same)
print(f"MSE on the new data after reweighting: {weighted_mse(y_b, m.predict(X_b)):.2f}  (a constant guess scores {y_b.var():.2f})")
```

Expected output:

```text
weights when only the rule changed: mean 1.00, effective size 2000 of 2000
MSE on the new data after reweighting: 17.04  (a constant guess scores 4.35)
```

The classifier cannot tell the two samples apart (the weights are all near 1), so reweighting changes nothing, and the model is badly wrong: only new labels and retraining on them help.

**The other mitigation: drop the feature.** A drifted feature that is not a cause of the target, such as a log field or a source-system quirk that happened to correlate with the label in the training data, is better removed than reweighted. Below, feature 2 tracks the label in the training period (a collection artefact) and has no relation to it afterwards, while feature 1 is a stable, weaker signal.

```python
from sklearn.linear_model import LogisticRegression


def artefact_world(n, rng, artefact):
    y = (rng.random(n) < 0.5).astype(int)
    x1 = y + rng.normal(0, 1.2, n)
    x2 = (1.5 * y if artefact else 0.0) + rng.normal(0, 0.5, n)
    return np.c_[x1, x2], y

Xa, ya = artefact_world(3000, rw_rng, True)
Xb, yb = artefact_world(3000, rw_rng, False)
both = LogisticRegression().fit(Xa, ya)
only1 = LogisticRegression().fit(Xa[:, :1], ya)
print(f"both features : accuracy before {both.score(Xa, ya):.3f}, after the artefact vanished {both.score(Xb, yb):.3f}")
print(f"feature 1 only: accuracy before {only1.score(Xa[:, :1], ya):.3f}, after {only1.score(Xb[:, :1], yb):.3f}")
```

Expected output:

```text
both features : accuracy before 0.934, after the artefact vanished 0.516
feature 1 only: accuracy before 0.671, after 0.662
```

Dropping the feature costs accuracy on the old data and keeps the model honest on the new. The decision needs knowledge about causes, not a statistic: a feature that drifts and is part of the real mechanism must stay.

### Step 12: stability tables, magnitude and segments

Credit scoring, where the PSI comes from, monitors **every input characteristic** with the PSI, called the **characteristic stability index (CSI)**, next to the PSI of the score itself, and does it by customer segment. The code is in [`src/credit_monitoring.py`](src/credit_monitoring.py).

First, magnitude. The KS statistic is a gap between CDFs and cannot exceed 1, so it saturates; the Wasserstein distance (the average distance by which mass must move to turn one sample into the other, [Villani 2009](#references)) stays in the feature's own units. For a pure shift of size s it is exactly |s|.

```python
from drift_monitor import ks_statistic
from scipy.stats import wasserstein_distance

ws_rng = np.random.default_rng(0)
base = ws_rng.normal(size=20000)
print("shift (in sd)    PSI     KS   Wasserstein")
for s in (0.1, 0.5, 1.0, 3.0, 10.0):
    moved = base + s
    print(f"{s:>10.1f}  {psi(base[:10000], moved[10000:]):6.3f} {ks_statistic(base[:10000], moved[10000:]):6.3f} "
          f"{wasserstein_distance(base[:10000], moved[10000:]):10.3f}")
```

Expected output:

```text
shift (in sd)    PSI     KS   Wasserstein
       0.1   0.010  0.044      0.097
       0.5   0.239  0.194      0.497
       1.0   0.932  0.376      0.997
       3.0   6.026  0.873      2.997
      10.0   8.283  1.000      9.997
```

PSI flattens once all the new values fall beyond the reference's outermost bin edge (8.3 at 10 standard deviations against 6.0 at 3), KS saturates at 1, and Wasserstein keeps telling you how far. Use the first two to alarm, and the last to size the change in business units (years, dollars, grams).

Second, segments. A shift in a small segment can disappear in the total. We build a customer table in which everyone's utilisation moves a little, new customers' income jumps by half, and ages are all eight years higher, and compare the table for all customers with PSI computed inside each segment.

```python
import pandas as pd
from credit_monitoring import segment_psi, stability_table


def customers(n, rng):
    return pd.DataFrame({"income": rng.lognormal(10.5, 0.5, n), "utilisation": np.clip(rng.beta(2, 5, n), 0, 1),
                         "age": rng.normal(45, 12, n), "delinquencies": rng.poisson(0.3, n),
                         "segment": rng.choice(["new customer", "existing"], n, p=[0.2, 0.8])})

cu_rng = np.random.default_rng(0)
ref_df, new_df = customers(20000, cu_rng), customers(5000, cu_rng)
new_df["utilisation"] = np.clip(new_df["utilisation"] + 0.05, 0, 1)
new_df["income"] = new_df["income"] * np.where(new_df["segment"] == "new customer", 1.5, 1.0)
new_df["age"] = new_df["age"] + 8
cols = ["income", "utilisation", "age", "delinquencies"]
print(stability_table(ref_df[cols], new_df[cols]).round(3).to_string())
print("PSI of income by segment:", {k: round(v, 3) for k, v in segment_psi(ref_df, new_df, "income", "segment").items()})
```

Expected output:

```text
                  psi     ks  wasserstein    ref_std
characteristic                                      
income          0.028  0.061     3904.460  21694.138
utilisation     0.151  0.122        0.048      0.160
age             0.443  0.266        8.095     12.072
delinquencies   0.000  0.006        0.013      0.544
PSI of income by segment: {'existing': 0.006, 'new customer': 0.625}
```

Income looks stable overall (PSI 0.03) while the new-customer segment has moved by far more than the 0.25 convention. Age has the largest PSI because eight years is two thirds of one standard deviation; the Wasserstein distance of about 8 years states the size of the move directly. Run the table every window, per segment that the business treats differently, and give each row an owner.

## Use it

SciPy has all of these. Compare ours against `scipy.stats.ks_2samp`, `scipy.stats.entropy` (KL) and `scipy.spatial.distance.jensenshannon` (which returns the square root of the divergence, hence the square below).

```python
import math

import scipy.stats as st
from scipy.spatial.distance import jensenshannon

rng = np.random.default_rng(0)
ref = rng.normal(size=5000)
print(f"{'shift':>5} {'D ours':>8} {'D scipy':>8} {'p ours':>10} {'p kstwobign':>12} {'p scipy default':>16}")
for shift in [0.0, 0.05, 0.1, 0.25]:
    new = rng.normal(shift, 1, 5000)
    d = ks_statistic(ref, new)
    r = st.ks_2samp(ref, new)
    print(f"{shift:>5} {d:>8.4f} {r.statistic:>8.4f} {ks_pvalue(d, 5000, 5000):>10.3g} "
          f"{st.kstwobign.sf(math.sqrt(2500) * d):>12.3g} {r.pvalue:>16.3g}")
print("KL(p||q)  scipy:", round(st.entropy(p, q), 5), " KL(q||p) scipy:", round(st.entropy(q, p), 5))
print("JS scipy (jensenshannon returns the square root):", round(jensenshannon(p, q) ** 2, 5))
```

Expected output:

```text
shift   D ours  D scipy     p ours  p kstwobign  p scipy default
  0.0   0.0256   0.0256     0.0755       0.0755           0.0755
 0.05   0.0332   0.0332    0.00808      0.00808          0.00808
  0.1   0.0548   0.0548   6.03e-07     6.03e-07         5.99e-07
 0.25   0.1196   0.1196   1.74e-31     1.74e-31         1.47e-31
KL(p||q)  scipy: 0.11678  KL(q||p) scipy: 0.15402
JS scipy (jensenshannon returns the square root): 0.03253
```

The statistic D matches to every digit, and our p-value matches `scipy.stats.kstwobign`, the limiting Kolmogorov distribution. SciPy's default `ks_2samp` uses a finer finite-sample p-value, so it differs slightly from the asymptotic formula once p is very small (1.47e-31 against 1.74e-31); both say the same thing. KL and JS agree to five decimals.

For a categorical feature, bins are just the categories. Compare PSI with the chi-square test of homogeneity, the standard test for "do these two samples have the same category mix":

```python
ref_c = ["a"] * 500 + ["b"] * 300 + ["c"] * 200
new_c = ["a"] * 300 + ["b"] * 300 + ["c"] * 400
print("PSI categorical", round(psi_categorical(ref_c, new_c), 4))
chi2, pval, dof, _ = st.chi2_contingency(np.array([[500, 300, 200], [300, 300, 400]]))
print("chi2", round(chi2, 1), "dof", dof, "p", f"{pval:.3g}")
```

Expected output:

```text
PSI categorical 0.2408
chi2 116.7 dof 2 p 4.64e-26
```

Dedicated libraries (for example Evidently or NannyML) package these tests with reports and dashboards; they are not installed here, but they compute the same quantities you just wrote. Also worth knowing: **model-based drift detection** trains a classifier to tell reference rows from new rows. If it cannot beat chance (AUC near 0.5) the samples look alike in all features jointly; if it can, its feature importances show where they differ. It catches multivariate changes that feature-by-feature tests miss (exercise 5), but only if the classifier can represent them. Take two features that are standard normal in both windows but correlated at +0.8 in the reference and at −0.8 in the new window. Every single-column test sees nothing. A linear classifier sees nothing either, because both classes are centred at the origin and no straight line separates them; the signal lives in the product x₁·x₂, which a boosted-tree model can learn:

```python
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

gen = np.random.default_rng(0)
win_ref = gen.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 3000)
win_new = gen.multivariate_normal([0, 0], [[1, -0.8], [-0.8, 1]], 3000)
print("KS p-values per column:", *[f"{ks_2samp(win_ref[:, j], win_new[:, j]).pvalue:.3f}" for j in range(2)])

Xd = np.vstack([win_ref, win_new])
yd = np.r_[np.zeros(3000), np.ones(3000)]
order = gen.permutation(len(yd))
for name, clf in [("linear classifier", LogisticRegression()),
                  ("boosted trees", HistGradientBoostingClassifier(random_state=0))]:
    prob = cross_val_predict(clf, Xd[order], yd[order], cv=5, method="predict_proba")[:, 1]
    print(f"AUC {name}: {roc_auc_score(yd[order], prob):.3f}")
```

Expected output:

```text
KS p-values per column: 0.565 0.523
AUC linear classifier: 0.507
AUC boosted trees: 0.889
```

The single-column tests and the linear detector are blind to the flip (AUC about 0.5); the nonlinear detector finds it (AUC 0.89). Rabanser, Günnemann and Lipton (2019) compare such detectors.

**Dashboards and alerts in practice.** A common open stack is Prometheus for metrics, Grafana for dashboards and alert rules, and Loki or OpenTelemetry for logs and traces. Export the operational metrics of Step 8 (latency percentiles, error rate, request rate) and the drift scores of Steps 1 to 7 (PSI per feature per window) as Prometheus gauges, put them on one Grafana dashboard per model, and write the alert rules from Step 8 as Grafana or Alertmanager rules. Evidently, WhyLabs and Arize compute the drift reports for you; their numbers should still match the definitions in this chapter.

## Common mistakes

- **Treating a drift alarm as a model failure.** Step 5 shows inputs drifting while accuracy improves. Alarm, investigate, check outcome metrics, then decide.
- **Trusting only input drift.** Concept drift leaves P(x) alone. Log predictions with an ID so labels can be joined later, and track the label-based metric as soon as labels arrive.
- **Using a fixed PSI threshold at any sample size.** The noise floor is about (B − 1)(1/n + 1/m). Calibrate on no-drift windows of your real window size.
- **Reporting p-values from huge samples as importance.** With 5,000 rows a 0.05 standard-deviation shift is "significant". Alert on an effect size (D, PSI) with a threshold you chose on purpose.
- **Testing many features at 5 percent each.** Twenty features give about a 64 percent chance of a false alarm per window. Correct the level or alert on the fraction of features drifting.
- **Alerting on a running total.** A counter that only grows is always above any threshold eventually; alert on its increase per window (or a rate), and on a ratio such as nulls per row.
- **Watching only CPU and memory.** A job can write an empty table, return a constant or skip a column and use exactly the usual resources. Add counters for rows and nulls and a gauge for output size, with a rate-of-change rule.
- **One window per alert.** A rule that fires on a single noisy window pages people for nothing; require the condition for a few consecutive windows, and check the rule on no-fault history first.
- **Computing recall from the cases the model flagged.** If only flagged cases are investigated, recall is 1 by construction. Audit a random sample of the rest and weight it.
- **Comparing champion and challenger on different traffic.** Pair the models on the same requests when you can; an A/B split with the same number of requests detects only much larger gains.
- **Reweighting after concept drift.** Importance weights fix a change in the inputs, not a change in the rule. If the domain classifier cannot separate old from new inputs, reweighting does nothing.
- **Re-fitting the bin edges on the new data.** PSI bins must come from the reference, or the new data always looks like a uniform histogram.

## Summary

- Covariate shift changes P(x), label shift changes P(y), concept drift changes P(y given x). Only the first two are visible in inputs; concept drift needs labels.
- PSI = Σ (a − e) ln(a/e) = KL(a‖e) + KL(e‖a), computed on bins from the reference's quantiles. Its noise floor is about (B − 1)(1/n + 1/m), and 0.1 and 0.25 are conventions.
- The KS statistic is the largest gap between two empirical CDFs; its p-value comes from the Kolmogorov distribution. It is significant for tiny shifts when n is large.
- KL is asymmetric and infinite on empty bins; Jensen-Shannon is symmetric, finite and at most ln 2.
- Drift is not damage: check outcome metrics before acting, and correct for testing many features.
- Operational monitoring uses counters (report increases per window), gauges (levels) and histograms (percentiles estimated from buckets, error up to one bucket width); alert on a condition held for N windows, or on a rate of change that needs no preset level. Resource metrics miss silent data faults.
- Choose thresholds from no-drift windows of the real window size, and measure detection delay.
- Shadow a challenger on live traffic and pair the per-request losses: the paired test reaches significance with a small fraction of the requests an A/B split needs. Shadow mode cannot judge outcomes that depend on what was shown; the challenger must never alter the response, run side effects or raise errors.
- Labels that exist only for flagged cases make recall look perfect. Label a uniform random audit sample with known inclusion probability and weight by 1/π (Horvitz-Thompson); in credit, a deterministic cut-off cannot be corrected by weights, a small random approval share can.
- After drift: for a known covariate shift, weight rows by p_new(x)/p_train(x) (estimated by a domain classifier: (c/(1-c))·(n_ref/n_new)) and watch the effective sample size; reweighting cannot fix concept drift; drop a drifted feature that is not causal.
- Monitor each input characteristic (CSI), use Wasserstein distance for the size of a change in the feature's units, and compute PSI inside segments, because a total can hide a moved segment.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley. (population stability index in scorecard monitoring)
- Kolmogorov, A. N. (1933). Sulla determinazione empirica di una legge di distribuzione. *Giornale dell'Istituto Italiano degli Attuari*, 4, 83-91.
- Smirnov, N. V. (1939). On the estimation of the discrepancy between empirical curves of distribution for two independent samples. *Bulletin Mathématique de l'Université de Moscou*, 2(2), 3-14.
- Smirnov, N. (1948). Table for estimating the goodness of fit of empirical distributions. *Annals of Mathematical Statistics*, 19(2), 279-281. (tables of the limiting distribution used for the p-values)
- Kullback, S. and Leibler, R. A. (1951). On information and sufficiency. *Annals of Mathematical Statistics*, 22(1), 79-86.
- Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE Transactions on Information Theory*, 37(1), 145-151.
- Gama, J., Zliobaite, I., Bifet, A., Pechenizkiy, M. and Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), article 44.
- Lipton, Z. C., Wang, Y.-X. and Smola, A. (2018). Detecting and correcting for label shift with black box predictors. *ICML 2018*. arXiv:1802.03916.
- Rabanser, S., Günnemann, S. and Lipton, Z. C. (2019). Failing loudly: an empirical study of methods for detecting dataset shift. *NeurIPS 2019*. arXiv:1810.11953.
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. Chapter 7, "Monitoring and Feedback Loop" (retraining, ground truth, drift causes and mitigations, champion/challenger and A/B testing) and chapters 9 and 10 (credit-risk reject inference and characteristic stability).
- Horvitz, D. G., Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, 47(260), 663-685.
- Hand, D. J., Henley, W. E. (1997). Statistical classification methods in consumer credit scoring: a review. *Journal of the Royal Statistical Society, Series A*, 160(3), 523-541.
- Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function. *Journal of Statistical Planning and Inference*, 90(2), 227-244.
- Sugiyama, M., Krauledat, M., Müller, K.-R. (2007). Covariate shift adaptation by importance weighted cross validation. *Journal of Machine Learning Research*, 8, 985-1005.
- Villani, C. (2009). *Optimal Transport: Old and New*. Springer. (the Wasserstein distance)
- Gift, N. and Deza, A. (2021). *Practical MLOps*. O'Reilly. Chapter 6, "Monitoring and Logging" (counter, timer and value metrics; alerts on null counts and on the size of an output table).
- Prometheus documentation. Metric types: counter, gauge, histogram, summary. https://prometheus.io/docs/concepts/metric_types/
- Huyen, C. (2025). *AI Engineering*. O'Reilly. (monitoring and observability)
