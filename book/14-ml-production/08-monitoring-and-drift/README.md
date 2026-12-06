# 14.8 Monitoring and drift

> Track: **Core** · Time: ~90 min · Prerequisites: [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md), [3.11 Hypothesis testing](../../03-probability-and-statistics/11-hypothesis-testing/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [14.6 Model serving](../06-model-serving/README.md)
>
> You will be able to: tell label shift, covariate shift and concept drift apart, compute the Population Stability Index, the two-sample Kolmogorov-Smirnov test and KL and Jensen-Shannon divergence from scratch, check them against SciPy, explain why a drift alarm is not the same thing as a model failure, and build counters, gauges, histograms and alert rules (threshold for N windows, rate of change) for the operational signals that drift statistics do not cover.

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

## Common mistakes

- **Treating a drift alarm as a model failure.** Step 5 shows inputs drifting while accuracy improves. Alarm, investigate, check outcome metrics, then decide.
- **Trusting only input drift.** Concept drift leaves P(x) alone. Log predictions with an ID so labels can be joined later, and track the label-based metric as soon as labels arrive.
- **Using a fixed PSI threshold at any sample size.** The noise floor is about (B − 1)(1/n + 1/m). Calibrate on no-drift windows of your real window size.
- **Reporting p-values from huge samples as importance.** With 5,000 rows a 0.05 standard-deviation shift is "significant". Alert on an effect size (D, PSI) with a threshold you chose on purpose.
- **Testing many features at 5 percent each.** Twenty features give about a 64 percent chance of a false alarm per window. Correct the level or alert on the fraction of features drifting.
- **Alerting on a running total.** A counter that only grows is always above any threshold eventually; alert on its increase per window (or a rate), and on a ratio such as nulls per row.
- **Watching only CPU and memory.** A job can write an empty table, return a constant or skip a column and use exactly the usual resources. Add counters for rows and nulls and a gauge for output size, with a rate-of-change rule.
- **One window per alert.** A rule that fires on a single noisy window pages people for nothing; require the condition for a few consecutive windows, and check the rule on no-fault history first.
- **Re-fitting the bin edges on the new data.** PSI bins must come from the reference, or the new data always looks like a uniform histogram.

## Summary

- Covariate shift changes P(x), label shift changes P(y), concept drift changes P(y given x). Only the first two are visible in inputs; concept drift needs labels.
- PSI = Σ (a − e) ln(a/e) = KL(a‖e) + KL(e‖a), computed on bins from the reference's quantiles. Its noise floor is about (B − 1)(1/n + 1/m), and 0.1 and 0.25 are conventions.
- The KS statistic is the largest gap between two empirical CDFs; its p-value comes from the Kolmogorov distribution. It is significant for tiny shifts when n is large.
- KL is asymmetric and infinite on empty bins; Jensen-Shannon is symmetric, finite and at most ln 2.
- Drift is not damage: check outcome metrics before acting, and correct for testing many features.
- Operational monitoring uses counters (report increases per window), gauges (levels) and histograms (percentiles estimated from buckets, error up to one bucket width); alert on a condition held for N windows, or on a rate of change that needs no preset level. Resource metrics miss silent data faults.
- Choose thresholds from no-drift windows of the real window size, and measure detection delay.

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
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (monitoring and drift chapter)
- Gift, N. and Deza, A. (2021). *Practical MLOps*. O'Reilly. Chapter 6, "Monitoring and Logging" (counter, timer and value metrics; alerts on null counts and on the size of an output table).
- Prometheus documentation. Metric types: counter, gauge, histogram, summary. https://prometheus.io/docs/concepts/metric_types/
- Huyen, C. (2025). *AI Engineering*. O'Reilly. (monitoring and observability)
