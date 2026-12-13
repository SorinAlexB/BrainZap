# 6.24 Survival analysis and censored data

> Track: **Deep** · Time: ~100 min · Prerequisites: [3.5 Common distributions](../../03-probability-and-statistics/05-common-distributions/README.md), [3.9 Maximum likelihood and MAP](../../03-probability-and-statistics/09-mle-and-map/README.md), [3.11 Hypothesis testing](../../03-probability-and-statistics/11-hypothesis-testing/README.md), [6.4 Regularization](../04-regularization/README.md), [6.5 Logistic regression](../05-logistic-regression/README.md), [6.6 Evaluation metrics](../06-evaluation-metrics/README.md)
>
> You will be able to: define censoring and the hazard, write the likelihood of censored data and say why dropping censored rows is biased, build Kaplan-Meier curves and the log-rank test, fit a Cox proportional hazards model by Newton's method on the partial likelihood and read its hazard ratios, add a lasso penalty and score a risk model with Harrell's C-index, check the proportional hazards assumption, and simulate and fit a call-centre wait-time study.

**Origin.** Edward Kaplan and Paul Meier published the product-limit estimator of the survival curve for incomplete observations in 1958. Nathan Mantel proposed the rank-based comparison of two survival curves, now called the log-rank test, in 1966. David Cox introduced the proportional hazards regression model in 1972 and explained in 1975 why its partial likelihood can be used for inference. Frank Harrell and colleagues proposed the concordance index in 1982 ([Kaplan and Meier 1958](#references), [Mantel 1966](#references), [Cox 1972](#references), [Cox 1975](#references), [Harrell et al. 1982](#references)).

## Why this matters

Many outcomes are times: how long until a customer cancels, a machine fails, a loan defaults, a patient relapses, a user returns. At the day you analyze the data, some of those events have not happened yet. A customer who joined last month and is still subscribed has told you only that the time to cancel is more than one month. Throwing that customer away loses the information that she stayed, and recording "cancelled today" is simply false. Both mistakes bias the answer, and Step 1 measures how much (the estimated cancel rate comes out 70% too high). Survival analysis is the toolbox that uses partial information correctly. You will meet the same ideas under other names: churn modelling, reliability engineering, predictive maintenance, and the time-to-event heads of clinical risk models.

## Intuition

Five patients enter a study at the same moment. We follow them for 12 months.

| patient | what happens | observed time y | event seen (δ) |
| --- | --- | --- | --- |
| A | relapses at month 3 | 3 | 1 |
| B | moves away at month 5, still well | 5 | 0 |
| C | relapses at month 7 | 7 | 1 |
| D | still well at month 12, study ends | 12 | 0 |
| E | relapses at month 12 | 12 | 1 |

B and D are **censored**: we know they were relapse-free until the time listed, and nothing after. A naive average of the five times (7.8 months) mixes real relapse times with the times at which we stopped looking. The fix is to count at each moment who is still **at risk** (under observation and not yet relapsed) and to estimate the chance of relapsing among them. At month 3 all five are at risk and one relapses: the chance of getting past month 3 is 4/5. At month 7 three are at risk (C, D, E; B left at 5), and one relapses: survive it with 2/3. The survival estimate after month 7 is 4/5 × 2/3 = 0.53. Patient B contributed to the first factor and then left the denominator without being counted as a relapse. That is the whole idea of the Kaplan-Meier estimator.

Which tool answers which question?

```mermaid
flowchart TD
    A["Time to an event, some observations censored"] --> B["What does the survival curve look like?"]
    A --> C["Do two groups differ?"]
    A --> D["Which covariates matter, and by how much?"]
    A --> E["Many covariates, or prediction?"]
    B --> B1["Kaplan-Meier, with Greenwood standard errors"]
    C --> C1["Log-rank test"]
    D --> D1["Cox proportional hazards: hazard ratios"]
    E --> E1["Lasso or ridge Cox; risk groups; C-index"]
```

## The idea, precisely

### Times, censoring and the independence assumption

Each subject has an event time T and a censoring time C, the time at which we stop observing them (the study ends, they drop out). We see only

```text
y = min(T, C)          δ = 1 if T ≤ C (event observed), 0 if C < T (censored)
```

This is **right censoring**: all we learn about a censored subject is that T exceeds y. Two other kinds exist. In **left censoring** the event happened before we looked (we find the machine already broken at the first inspection), and in **interval censoring** it happened between two inspections. This chapter handles right censoring, the most common kind.

The methods below need **independent censoring**: given the covariates in the model, the reason a subject leaves must not be related to how soon they would have had the event. Administrative censoring (the study ends on a fixed date) satisfies it. Dropout of the sickest patients does not, and nothing in the data can reveal the violation; Step 1 simulates it.

### Survival function, hazard, and the likelihood

Three functions describe the distribution of T and each determines the others:

```text
S(t) = P(T > t)                                  survival function
h(t) = lim P(t < T ≤ t + Δ | T > t) / Δ          hazard: the instantaneous event rate among those still at risk
f(t) = h(t) S(t)                                 density
S(t) = exp(-H(t)),   H(t) = ∫₀ᵗ h(u) du          cumulative hazard
```

The hazard is a rate for people who have survived so far, which is why it is natural for censored data. The exponential distribution has a constant hazard λ, so S(t) = e^(−λt). The Weibull has h(t) = (k/s)(t/s)^(k−1), rising for k > 1 (wear-out) and falling for k < 1 ([3.5](../../03-probability-and-statistics/05-common-distributions/README.md), Step 6).

The likelihood of the data takes each subject's contribution as the density of the observed time if the event was seen, and the probability of surviving that long if not:

```text
L = Π_i f(y_i)^δ_i S(y_i)^(1 - δ_i)        log L = Σ_i δ_i log h(y_i) - Σ_i H(y_i)
```

For the exponential, log L = d log λ − λ Σ y_i, where d = Σδ_i is the number of events. Setting the derivative to zero gives **λ̂ = d / Σ y_i**: events divided by total time at risk. Every subject adds time to the denominator, but only events add to the numerator. The standard error is λ̂/√d, so precision is set by the number of events, not by the number of people.

### The Kaplan-Meier curve

List the distinct event times t₁ < t₂ < ... Let r_k be the number at risk just before t_k (those with y ≥ t_k) and q_k the number of events at t_k. The chance of getting through t_k given you are at risk is estimated by 1 − q_k/r_k, so

```text
Ŝ(t) = Π over t_k ≤ t of (1 - q_k / r_k)          Var Ŝ(t) ≈ Ŝ(t)² Σ over t_k ≤ t of q_k / (r_k (r_k - q_k))
```

The second formula is Greenwood's. Ŝ is a step function that drops at event times only; a censoring time lowers later r_k and so makes later drops larger, but causes no drop. The **median survival time** is the first time where Ŝ ≤ 0.5. If there are no censored subjects, Ŝ is one minus the empirical CDF.

### The log-rank test

To compare two groups, look at every event time t_k as a 2 × 2 table: r_k subjects at risk, r₁ₖ of them in group 1, and q_k events of which q₁ₖ fall in group 1. If the groups have the same hazard, the events are spread over the at-risk subjects at random, so q₁ₖ is hypergeometric with

```text
mean μ_k = q_k r₁ₖ / r_k          variance V_k = q_k (r₁ₖ / r_k)(1 - r₁ₖ / r_k)(r_k - q_k) / (r_k - 1)
```

Adding over event times gives a statistic that is large when one group keeps having more events than expected:

```text
z = Σ_k (q₁ₖ - μ_k) / √(Σ_k V_k)         z² is compared with χ² on 1 degree of freedom
```

The test is most powerful when the hazards are proportional, the same assumption the Cox model makes.

### The Cox proportional hazards model

Let x be a covariate vector. The Cox model says

```text
h(t | x) = h₀(t) exp(xᵀβ)
```

The **baseline hazard** h₀(t) is any non-negative function of time, left unspecified. A one-unit increase in x_j multiplies the hazard by exp(β_j) at every time: a **hazard ratio**, constant over time (that is the proportional hazards assumption). How can we estimate β without knowing h₀? Look at an event time t_i and the **risk set** R_i of subjects still under observation. Given that someone in R_i has the event, the chance that it is subject i is

```text
h₀(t_i) exp(x_iᵀβ) / Σ_{j in R_i} h₀(t_i) exp(x_jᵀβ) = exp(x_iᵀβ) / Σ_{j in R_i} exp(x_jᵀβ)
```

and h₀ cancels. Multiplying over the events gives the **partial likelihood**, and its logarithm is

```text
ℓ(β) = Σ over events i of [ x_iᵀβ - log Σ_{j in R_i} exp(x_jᵀβ) ]
```

Define x̄_i(β) as the average of x over R_i with weights exp(x_jᵀβ). The derivatives are

```text
∇ℓ = Σ over events i of (x_i - x̄_i(β))         ∇²ℓ = -Σ over events i of Cov_i(x)
```

where Cov_i is the weighted covariance of x in R_i. The Hessian is negative semi-definite, so ℓ is concave and Newton's method converges quickly; the inverse of −∇²ℓ at the optimum gives the standard errors. When several subjects fail at the same time, **Breslow's rule** lets every one of them use the full risk set at that time. Statistical software also offers Efron's rule, a closer approximation when ties are heavy.

Three tests of H₀: β = 0 are available: the **Wald** test (β̂ over its standard error), the **likelihood-ratio** test (2(ℓ(β̂) − ℓ(0)) against χ²), and the **score** test (the squared gradient at β = 0 divided by the information there). For one binary covariate and no tied times, the score test is exactly the log-rank test. In that sense log-rank is the Cox model's test of a single group indicator.

**Baseline hazard and predicted curves.** After fitting β̂, Breslow's estimator of the cumulative baseline hazard adds, at each event time t_k, the number of events divided by Σ_{j in R_k} exp(x_jᵀβ̂). Then Ŝ(t | x) = exp(−Ĥ₀(t) exp(xᵀβ̂)).

A caution on reading hazard ratios: a hazard ratio of 2 doubles the instantaneous rate, it does not halve the average time. With a Weibull baseline of shape k the median time is divided by 2^(1/k), which depends on the shape.

### Shrinkage and the C-index

With many covariates, penalize the negative partial log-likelihood as in [6.4](../04-regularization/README.md):

```text
minimize  -ℓ(β)/n + λ (α ‖β‖₁ + (1 - α) ‖β‖₂² / 2)       α = 1: lasso, α = 0: ridge
```

Standardize the covariates first. We solve it by proximal gradient descent (a gradient step on the smooth part, then soft-thresholding for the L1 part). Choose λ by cross-validation. Because the partial likelihood does not split into a sum over subjects (each term involves a risk set), a fold's score is taken as ℓ(β̂₋ₖ on all data) − ℓ(β̂₋ₖ on the training folds), which keeps the risk sets intact ([Verweij and van Houwelingen 1993](#references)).

To judge predictions, use **Harrell's concordance index**. Call a pair of subjects *comparable* if the one with the shorter observed time had an event (otherwise we do not know who would have failed first). The index is the fraction of comparable pairs in which the subject who failed first had the higher risk score, counting ties in the score as one half. It is the survival analogue of the AUC of [6.6](../06-evaluation-metrics/README.md): 0.5 is a coin flip and 1 is a perfect ranking.

### Further topics

**Choice of time scale.** The clock need not start at enrolment. For studies of ageing it is common to use age as the time scale: a subject enters the risk set at their age at enrolment (this is called left truncation or delayed entry) and leaves at the age of the event or censoring. The counting-process layout below handles this naturally.

**Time-dependent covariates.** If a covariate changes during follow-up (a patient starts a drug at month 4), the Cox model needs the value each subject has *at each event time*. Store each subject as several rows, one per period of constant covariates, with a start and a stop time: rows (start, stop] with the event flag on the row where the event happens. A row belongs to the risk set at time t when start < t ≤ stop. The same layout encodes delayed entry (the first start is above 0).

**Checking proportional hazards.** If S₁(t) = S₀(t)^HR, then log(−log S₁(t)) − log(−log S₀(t)) = log HR for all t: the log-log survival curves of two groups are parallel. A numerical check adds an interaction with time: a model where the log hazard ratio is b + c log t. A coefficient c clearly different from 0 means the hazard ratio drifts with time. (Scaled Schoenfeld residuals are the standard diagnostic in software; [Grambsch and Therneau 1994](#references).)

**Survival trees and forests.** A survival tree picks its splits to maximize the log-rank statistic between the two child nodes, and a random survival forest averages the cumulative hazard curves of many such trees ([LeBlanc and Crowley 1993](#references), [Ishwaran et al. 2008](#references)). Step 7 codes the split search for one feature.

## Build it

All the code is in `src/survival_scratch.py`. The synthetic study used in several steps is a treatment trial in months: stage (0, 1 or 2), age, treatment, and sex. Women tend to have a lower stage, and the hazard depends on stage, age and treatment but **not on sex**, so sex is a confounder with no effect of its own.

### Step 1: censored data, the likelihood and the bias of naive fixes

Simulate 200 subjects with exponential event times of rate 0.10 per month (mean 10) and exponential censoring times of rate 0.07, then compare three ways to estimate the rate: the censored maximum likelihood estimate d / Σy, dropping the censored subjects, and treating every censoring time as an event.

```python
import numpy as np
from scipy import stats
from survival_scratch import (exponential_mle, fit_weibull, kaplan_meier, simulate_censored_exponential)

rng = np.random.default_rng(0)
y1, d1 = simulate_censored_exponential(200, 0.10, 0.07, rng)
print(f"one sample: {d1.sum()} events and {200 - d1.sum()} censored; total time {y1.sum():.0f} months")
print(f"MLE = events / total time = {d1.sum()} / {y1.sum():.0f} = {exponential_mle(y1, d1):.4f}")

est = []
for _ in range(1000):
    y_, d_ = simulate_censored_exponential(200, 0.10, 0.07, rng)
    est.append([exponential_mle(y_, d_), 1 / y_[d_ == 1].mean(), 1 / y_.mean()])
est = np.array(est)
print("true rate 0.10; mean estimate over 1000 samples of 200 (and its Monte Carlo SE):")
for name, col in zip(["censored MLE", "drop censored rows", "censoring counted as events"], est.T):
    print(f"  {name:<28} {col.mean():.4f} ({col.std() / np.sqrt(1000):.4f})")
```

Expected output:

```text
one sample: 116 events and 84 censored; total time 1411 months
MLE = events / total time = 116 / 1411 = 0.0822
true rate 0.10; mean estimate over 1000 samples of 200 (and its Monte Carlo SE):
  censored MLE                 0.1008 (0.0003)
  drop censored rows           0.1716 (0.0005)
  censoring counted as events  0.1714 (0.0004)
```

The censored MLE is unbiased: its average is within a few Monte Carlo standard errors of 0.10. Dropping the censored subjects keeps only the short event times (anyone with a long time is more likely to be censored first), so it overestimates the rate by about 70%. Counting censoring as events puts too little time at risk in the denominator and gives the same bias. The bias does not shrink with more data.

The Weibull has two parameters and no closed-form MLE, so we maximize the censored log-likelihood numerically. On Weibull data with shape 1.5 and scale 10, with uniform censoring on (0, 25):

```python
rw = np.random.default_rng(1)
T_w = 10.0 * rw.weibull(1.5, 1500)
C_w = rw.uniform(0, 25, 1500)
y_w, d_w = np.minimum(T_w, C_w), (T_w <= C_w).astype(int)
k_hat, s_hat, ll_w = fit_weibull(y_w, d_w)
print(f"{d_w.mean():.0%} of times observed; Weibull MLE: shape {k_hat:.3f} (true 1.5), scale {s_hat:.2f} (true 10)")
print(f"exponential model on the same data: rate {exponential_mle(y_w, d_w):.4f}, "
      f"log-likelihood {np.sum(d_w * np.log(exponential_mle(y_w, d_w))) - exponential_mle(y_w, d_w) * y_w.sum():.1f} versus Weibull {ll_w:.1f}")
```

Expected output:

```text
63% of times observed; Weibull MLE: shape 1.499 (true 1.5), scale 9.95 (true 10)
exponential model on the same data: rate 0.0967, log-likelihood -3165.7 versus Weibull -3058.8
```

The Weibull log-likelihood is far higher, and the fitted shape is near the truth, so the data have a rising hazard that the exponential model cannot express.

Finally the independence assumption. Let subjects who are about to fail drop out early: each leaves at V·T, where T is the true event time and V is uniform on (0.5, 1.5). Half of them are censored just before their event. The mechanism is informative, and the data contain no sign of it.

```python
ri = np.random.default_rng(3)
T_i = ri.exponential(10.0, 4000)
C_i = T_i * ri.uniform(0.5, 1.5, 4000)
y_i, d_i = np.minimum(T_i, C_i), (T_i <= C_i).astype(int)
print(f"fraction censored {1 - d_i.mean():.2f}; true median {np.median(T_i):.1f} months (10 ln 2 = {10 * np.log(2):.1f}); "
      f"Kaplan-Meier median {kaplan_meier(y_i, d_i).median():.1f}")
```

Expected output:

```text
fraction censored 0.51; true median 6.8 months (10 ln 2 = 6.9); Kaplan-Meier median 12.7
```

The Kaplan-Meier median is almost twice the truth. The people who stayed under observation are healthier than the people who left, and the method, which treats those who left as typical of those who stayed, overestimates survival. No analysis can repair this; the only protection is to find out why people leave.

### Step 2: the Kaplan-Meier curve and its standard error

First the five-patient table of the Intuition section, then the clinical data. `kaplan_meier` returns the event times, the numbers at risk and the events, the curve and Greenwood standard errors.

```python
km5 = kaplan_meier(np.array([3.0, 5.0, 7.0, 12.0, 12.0]), np.array([1, 0, 1, 0, 1]))
print("five patients: times", km5.times, "at risk", km5.n_risk, "events", km5.n_event, "S", np.round(km5.surv, 3))

from survival_scratch import simulate_clinic

clin = simulate_clinic(400, np.random.default_rng(0))
y_c, d_c = clin["y"], clin["delta"]
km = kaplan_meier(y_c, d_c)
print(f"clinical data: {len(y_c)} patients, {d_c.sum()} events, {len(y_c) - d_c.sum()} censored, {len(km.times)} event times")
print(f"median survival {km.median():.1f} months")
for t in (12, 24, 36):
    s_t, se_t = km.at(t)[0], km.se[np.searchsorted(km.times, t, side='right') - 1]
    print(f"S({t}) = {s_t:.3f}, Greenwood SE {se_t:.3f}, 95% interval ({s_t - 1.96 * se_t:.3f}, {s_t + 1.96 * se_t:.3f})")
```

Expected output:

```text
five patients: times [ 3.  7. 12.] at risk [5. 3. 2.] events [1. 1. 1.] S [0.8   0.533 0.267]
clinical data: 400 patients, 321 events, 79 censored, 321 event times
median survival 17.9 months
S(12) = 0.652, Greenwood SE 0.024, 95% interval (0.604, 0.699)
S(24) = 0.370, Greenwood SE 0.026, 95% interval (0.320, 0.420)
S(36) = 0.208, Greenwood SE 0.022, 95% interval (0.165, 0.252)
```

Reading the first line: at month 3 all five are at risk and one fails (factor 0.8). At month 7 three are at risk (C, D and E) and one fails, so the factor is 2/3 and S = 0.533. At month 12, D and E are both at risk, because the convention is that a subject censored at the same time as an event is still counted as at risk for it. E fails, so the factor is 1/2 and S falls to 0.267. D's censoring leaves the curve above 0 for good: no one in the data failed after month 12, so Ŝ never reaches 0.

Check against SciPy and statsmodels. SciPy's `stats.ecdf` accepts censored data, and its survival function is the Kaplan-Meier estimate. statsmodels' `SurvfuncRight` gives the estimate and its Greenwood standard error.

```python
from statsmodels.duration.survfunc import SurvfuncRight

ref = stats.ecdf(stats.CensoredData(uncensored=y_c[d_c == 1], right=y_c[d_c == 0])).sf.evaluate(km.times)
sf = SurvfuncRight(y_c, d_c)
keep = np.isin(sf.surv_times, km.times)
print("max |ours - scipy.stats.ecdf|     :", float(np.abs(ref - km.surv).max()) < 1e-12)
print("max |ours - statsmodels survival| :", float(np.abs(sf.surv_prob[keep] - km.surv).max()) < 1e-12)
print("max |ours - statsmodels Greenwood SE| (excluding the last point):",
      float(np.abs(sf.surv_prob_se[keep][:-1] - km.se[:-1]).max()) < 1e-12)
no_cens = rng.exponential(5, 50)
print("with no censoring, KM equals 1 - ECDF:", np.allclose(kaplan_meier(no_cens, np.ones(50, int)).surv, 1 - np.arange(1, 51) / 50))
```

Expected output:

```text
max |ours - scipy.stats.ecdf|     : True
max |ours - statsmodels survival| : True
max |ours - statsmodels Greenwood SE| (excluding the last point): True
with no censoring, KM equals 1 - ECDF: True
```

### Step 3: the log-rank test

We compare the treated and untreated patients of the clinical data. First the 2 × 2 tables behind the statistic, for the first three event times:

```python
from survival_scratch import logrank, logrank_permutation_p

g = clin["treat"]
print(f"{'time':>6} {'at risk':>8} {'in group 1':>11} {'events':>7} {'in group 1':>11} {'expected':>9} {'variance':>9}")
for t in np.unique(y_c[d_c == 1])[:3]:
    r, r1 = (y_c >= t).sum(), ((y_c >= t) & (g == 1)).sum()
    q, q1 = ((y_c == t) & (d_c == 1)).sum(), ((y_c == t) & (d_c == 1) & (g == 1)).sum()
    print(f"{t:6.2f} {r:8d} {r1:11d} {q:7d} {q1:11d} {q * r1 / r:9.3f} {q * (r1 / r) * (1 - r1 / r) * (r - q) / (r - 1):9.4f}")

z, chi2, p = logrank(y_c, d_c, g)
res = stats.logrank(stats.CensoredData(uncensored=y_c[(d_c == 1) & (g == 1)], right=y_c[(d_c == 0) & (g == 1)]),
                    stats.CensoredData(uncensored=y_c[(d_c == 1) & (g == 0)], right=y_c[(d_c == 0) & (g == 0)]))
p_perm = logrank_permutation_p(y_c, d_c, g, 499, np.random.default_rng(1))
print(f"ours:   z = {z:.3f}, chi-square = {chi2:.3f}, p = {p:.2e}")
print(f"scipy:  z = {res.statistic:.3f}, p = {res.pvalue:.2e}")
print(f"permutation p-value (499 shuffles of the treatment labels): {p_perm:.3f}")
for gg, name in [(0, "untreated"), (1, "treated")]:
    kg = kaplan_meier(y_c[g == gg], d_c[g == gg])
    print(f"{name:<10} n = {(g == gg).sum():3d}, median {kg.median():5.1f} months, S(24) = {kg.at(24)[0]:.3f}")
```

Expected output:

```text
  time  at risk  in group 1  events  in group 1  expected  variance
  0.34      399         203       1           0     0.509    0.2499
  0.51      396         201       1           1     0.508    0.2499
  0.52      395         200       1           0     0.506    0.2500
ours:   z = -1.974, chi-square = 3.897, p = 4.84e-02
scipy:  z = -1.974, p = 4.84e-02
permutation p-value (499 shuffles of the treatment labels): 0.032
untreated  n = 196, median  15.7 months, S(24) = 0.314
treated    n = 204, median  19.8 months, S(24) = 0.426
```

Our statistic equals SciPy's, sign included (a negative z means group 1 had fewer events than expected). The permutation p-value (0.032) is close to the χ² one (0.048); the gap is about what 499 shuffles can resolve, since the Monte Carlo standard error of a p-value near 0.04 is about 0.009. The treated group lives longer: its median is higher and its curve is above the untreated one. The evidence is only borderline here. Step 4 shows that the Cox model, which also uses stage and age, finds the treatment effect much clearer, because those covariates account for part of the variation in survival times.

### Step 4: the Cox model, by Newton's method

`cox_loglik` computes ℓ(β) and, on request, its gradient and Hessian, using cumulative sums over the subjects sorted by time (so the risk-set sums cost O(n) per evaluation, not O(n²)). Before fitting, check the derivative formulas against finite differences.

```python
from survival_scratch import cox_loglik, fit_cox
from statsmodels.duration.hazard_regression import PHReg

X_c = np.column_stack([clin["stage"], (clin["age"] - 60) / 10, clin["treat"]]).astype(float)
b0 = np.array([0.3, 0.1, -0.2])
ll0, grad, hess = cox_loglik(b0, X_c, y_c, d_c, grad=True, hess=True)
h = 1e-6
num_grad = np.array([(cox_loglik(b0 + h * e, X_c, y_c, d_c) - cox_loglik(b0 - h * e, X_c, y_c, d_c)) / (2 * h) for e in np.eye(3)])
num_hess = np.array([(cox_loglik(b0 + h * e, X_c, y_c, d_c, grad=True)[1] - cox_loglik(b0 - h * e, X_c, y_c, d_c, grad=True)[1]) / (2 * h) for e in np.eye(3)])
print("analytic gradient matches finite differences:", np.allclose(grad, num_grad, atol=1e-5))
print("analytic Hessian matches finite differences: ", np.allclose(hess, num_hess, atol=1e-4))

fit = fit_cox(X_c, y_c, d_c)
print(f"Newton converged in {fit.n_iter} iterations; log partial likelihood {fit.loglik:.2f} (at beta = 0: {fit.loglik_null:.2f})")
print(f"{'covariate':<12} {'coef':>7} {'HR':>6} {'SE':>6} {'z':>6} {'p':>9}  95% CI for HR")
for name, b, se, zz, pp in zip(["stage", "age/10", "treatment"], fit.beta, fit.se, fit.z, fit.p):
    print(f"{name:<12} {b:7.3f} {np.exp(b):6.2f} {se:6.3f} {zz:6.2f} {pp:9.2e}  ({np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f})")
ref_cox = PHReg(y_c, X_c, status=d_c, ties="breslow").fit()
print("max |coef - statsmodels PHReg|:", float(np.abs(fit.beta - ref_cox.params).max()) < 1e-7,
      "; max |SE - statsmodels|:", float(np.abs(fit.se - ref_cox.bse).max()) < 1e-7)
wald = float(fit.beta @ np.linalg.solve(fit.cov, fit.beta))
print(f"tests of beta = 0 for all three: likelihood ratio {fit.lr_stat:.1f}, Wald {wald:.1f} (both chi-square, 3 df)")
```

Expected output:

```text
analytic gradient matches finite differences: True
analytic Hessian matches finite differences:  True
Newton converged in 4 iterations; log partial likelihood -1588.50 (at beta = 0: -1646.40)
covariate       coef     HR     SE      z         p  95% CI for HR
stage          0.791   2.21  0.078  10.17  2.64e-24  (1.89, 2.57)
age/10         0.183   1.20  0.054   3.41  6.44e-04  (1.08, 1.33)
treatment     -0.297   0.74  0.113  -2.64  8.30e-03  (0.60, 0.93)
max |coef - statsmodels PHReg|: True ; max |SE - statsmodels|: True
tests of beta = 0 for all three: likelihood ratio 115.8, Wald 114.3 (both chi-square, 3 df)
```

The truth in the simulation is a log hazard of 0.7 per stage, 0.03 per year of age (so 0.3 per decade) and −0.5 for treatment; the estimates are within about two standard errors of those values (age is just beyond, at 2.2). Each hazard ratio is read as: moving up one stage multiplies the hazard of the event by about 2.2 at every time, a decade of age raises it by about 20%, and treatment cuts it by about 26%. The likelihood-ratio and Wald statistics agree closely, as they do in large samples. The fit matches statsmodels to 1e-7.

### Step 5: the score test, confounding, ties and predicted curves

Here are four checks that use the fitted model.

**The score test is the log-rank test.** For the single binary covariate "treated", compare the score statistic at β = 0 with the log-rank χ² of Step 3.

**Confounding.** The data were built so that women have lower stage, and sex has no effect given stage. Compare the Kaplan-Meier log-rank test for sex, the Cox model with sex alone, and the Cox model with sex and stage.

**Ties.** Real data record times in whole days or months. Rounding the clinical times up to whole months creates many ties; Breslow's rule gives exactly what statsmodels reports for `ties="breslow"`, and Efron's rule differs slightly.

**Predicted curves.** From the Breslow baseline we get Ŝ(t | x) for any covariate profile.

```python
from survival_scratch import breslow_baseline, cox_score_test, predict_survival

print(f"score test for treatment: {cox_score_test(g.astype(float), y_c, d_c):.4f};  log-rank chi-square: {chi2:.4f}")

sex = clin["sex"]
print(f"log-rank test of sex: p = {logrank(y_c, d_c, sex)[2]:.4f}")
crude = fit_cox(sex.astype(float), y_c, d_c)
adjusted = fit_cox(np.column_stack([sex, clin["stage"]]).astype(float), y_c, d_c)
print(f"Cox, sex alone:        HR for female {np.exp(crude.beta[0]):.2f}, p = {crude.p[0]:.4f}")
print(f"Cox, sex and stage:    HR for female {np.exp(adjusted.beta[0]):.2f}, p = {adjusted.p[0]:.2f}; HR per stage {np.exp(adjusted.beta[1]):.2f}")

y_tie = np.ceil(y_c)
tied = fit_cox(X_c, y_tie, d_c)
sm_b = PHReg(y_tie, X_c, status=d_c, ties="breslow").fit()
sm_e = PHReg(y_tie, X_c, status=d_c, ties="efron").fit()
n_distinct = len(np.unique(y_tie[d_c == 1]))
print(f"after rounding to months: {d_c.sum()} events share {n_distinct} distinct times")
print("ours (Breslow):", np.round(tied.beta, 4), " statsmodels Breslow:", np.round(sm_b.params, 4), " statsmodels Efron:", np.round(sm_e.params, 4))

times_b, H0 = breslow_baseline(fit.beta, X_c, y_c, d_c)
grid = np.array([12.0, 24.0, 36.0, 48.0])
for label, x in [("stage 0, age 60, treated    ", [0, 0, 1]), ("stage 2, age 60, not treated", [2, 0, 0])]:
    print(label, "S(12, 24, 36, 48) =", np.round(predict_survival(fit.beta, times_b, H0, np.array(x, float), grid), 3))
S_curve = predict_survival(fit.beta, times_b, H0, X_c[0], np.linspace(0, 60, 121))
print("predicted curve is monotone and within [0, 1]:", bool(np.all(np.diff(S_curve) <= 1e-12) and S_curve.min() >= 0 and S_curve.max() <= 1))
```

Expected output:

```text
score test for treatment: 3.8970;  log-rank chi-square: 3.8970
log-rank test of sex: p = 0.0048
Cox, sex alone:        HR for female 0.73, p = 0.0049
Cox, sex and stage:    HR for female 1.16, p = 0.24; HR per stage 2.21
after rounding to months: 321 events share 52 distinct times
ours (Breslow): [ 0.771   0.1765 -0.2899]  statsmodels Breslow: [ 0.771   0.1765 -0.2899]  statsmodels Efron: [ 0.7894  0.1822 -0.2985]
stage 0, age 60, treated     S(12, 24, 36, 48) = [0.857 0.667 0.492 0.342]
stage 2, age 60, not treated S(12, 24, 36, 48) = [0.364 0.07  0.01  0.001]
predicted curve is monotone and within [0, 1]: True
```

The score statistic and the log-rank statistic are the same number. Sex looks strongly related to survival on its own: the log-rank test is significant and the Cox hazard ratio for women is below 1. Once stage is in the model, the hazard ratio for women is 1.16 and cannot be told from 1 (p = 0.24), while stage keeps a hazard ratio of 2.2. The crude association came entirely from women having lower stages, the same marginal-versus-conditional effect as in the confounding example of [6.5](../05-logistic-regression/README.md). With heavy ties the Breslow fit equals statsmodels' Breslow and differs from the Efron fit in the second decimal. The predicted curves are what a clinician would quote: the low-risk profile keeps about two thirds of patients alive at 24 months, the high-risk one about 7%.

### Step 6: lasso Cox, risk groups and the C-index

We add 17 pure-noise covariates to the three real ones (stage, age per decade, treatment) and use 400 training patients, so that unpenalized Cox has 20 coefficients to estimate from about 320 events. A test set of 2,000 new patients scores the models.

```python
from survival_scratch import cv_penalized_cox, fit_cox_penalized, harrell_c, risk_groups

rs = np.random.default_rng(11)


def covariates(data, n_noise=17):
    base = np.column_stack([data["stage"], (data["age"] - 60) / 10, data["treat"]]).astype(float)
    return np.column_stack([base, rs.standard_normal((len(data["y"]), n_noise))])


train = simulate_clinic(400, rs)
X_tr = covariates(train)
test = simulate_clinic(2000, rs)
X_te = covariates(test)
print(f"{'lambda':>7} {'nonzero':>8} {'noise nonzero':>14}  first three coefficients (truth 0.7, 0.3, -0.5)")
for lam in [0.2, 0.1, 0.05, 0.02, 0.005]:
    b = fit_cox_penalized(X_tr, train["y"], train["delta"], lam)
    print(f"{lam:7.3f} {np.count_nonzero(b):8d} {np.count_nonzero(b[3:]):14d}  {np.round(b[:3], 2)}")

lams = np.geomspace(0.3, 0.002, 20)
cv = cv_penalized_cox(X_tr, train["y"], train["delta"], lams, 5, np.random.default_rng(0))
lam_cv = lams[cv.argmax()]
b_lasso = fit_cox_penalized(X_tr, train["y"], train["delta"], lam_cv)
b_full = fit_cox(X_tr, train["y"], train["delta"]).beta
b_ridge = fit_cox_penalized(X_tr, train["y"], train["delta"], 0.03, alpha=0.0, max_iter=3000)
b_true = np.zeros(20)
b_true[:3] = [0.7, 0.3, -0.5]
print(f"cross-validation picks lambda = {lam_cv:.3f}, which keeps {np.count_nonzero(b_lasso)} of 20 coefficients")
print("C-index on 2000 new patients:")
scores = {"random scores": np.random.default_rng(5).standard_normal(len(X_te)), "unpenalized Cox": X_te @ b_full,
          "ridge (lambda 0.03)": X_te @ b_ridge, "lasso (CV lambda)": X_te @ b_lasso, "true coefficients": X_te @ b_true}
for name, score in scores.items():
    print(f"  {name:<22} {harrell_c(test['y'], test['delta'], score):.3f}")

groups = risk_groups(X_te @ b_lasso, 3)
print("risk groups from the lasso score (tertiles of the test set):")
for k_g, name in enumerate(["low", "middle", "high"]):
    kg = kaplan_meier(test["y"][groups == k_g], test["delta"][groups == k_g])
    print(f"  {name:<7} n = {(groups == k_g).sum()}, median {kg.median():5.1f} months, S(24) = {kg.at(24)[0]:.3f}")
```

Expected output:

```text
 lambda  nonzero  noise nonzero  first three coefficients (truth 0.7, 0.3, -0.5)
  0.200        2              0  [ 0.23  0.03 -0.  ]
  0.100        3              0  [ 0.46  0.15 -0.06]
  0.050        8              5  [ 0.58  0.22 -0.34]
  0.020       13             10  [ 0.68  0.27 -0.5 ]
  0.005       20             17  [ 0.74  0.3  -0.58]
cross-validation picks lambda = 0.047, which keeps 9 of 20 coefficients
C-index on 2000 new patients:
  random scores          0.502
  unpenalized Cox        0.661
  ridge (lambda 0.03)    0.660
  lasso (CV lambda)      0.670
  true coefficients      0.674
risk groups from the lasso score (tertiles of the test set):
  low     n = 667, median  30.7 months, S(24) = 0.595
  middle  n = 666, median  16.2 months, S(24) = 0.315
  high    n = 667, median  10.0 months, S(24) = 0.111
```

At moderate penalties (λ = 0.1) the lasso keeps exactly the three real covariates and zeroes every noise covariate; as λ falls, noise creeps in. Cross-validation prefers a smaller λ that keeps some noise variables, which is typical: the CV criterion rewards prediction, not exact selection. The C-index differences are small: with 20 coefficients and about 320 events the unpenalized model is only mildly overfitted, and even the true coefficients reach just 0.674, because the outcome has a lot of unexplained noise in it. The lasso (0.670) is a little better than the unpenalized fit (0.661) and close to what the true coefficients give. The risk groups spread the test patients usefully: the median survival goes from about 10 months in the high-risk group to about 31 in the low-risk group.

C-index properties, checked: random scores give about 0.5, perfectly ordered scores with no censoring give 1, and with no censoring and the outcome "event by time τ" it equals the AUC of [6.6](../06-evaluation-metrics/README.md).

```python
from sklearn.metrics import roc_auc_score

rc = np.random.default_rng(7)
t_c = rc.exponential(1.0, 1000)
e_c = rc.integers(0, 2, 1000)
print(f"random scores: C = {harrell_c(t_c, e_c, rc.standard_normal(1000)):.3f}")
print(f"perfect ordering (no censoring): C = {harrell_c(t_c, np.ones(1000, int), -t_c):.3f}")
tau = np.median(t_c)
label = (t_c <= tau).astype(int)
risk = -t_c + 0.5 * rc.standard_normal(1000)
auc = roc_auc_score(label, risk)
c_tau = harrell_c(np.where(label == 1, 0.0, 1.0), label, risk)
print(f"event by tau, no censoring: AUC {auc:.4f}, C-index on the comparable pairs {c_tau:.4f}")
```

Expected output:

```text
random scores: C = 0.504
perfect ordering (no censoring): C = 1.000
event by tau, no censoring: AUC 0.9018, C-index on the comparable pairs 0.9018
```

### Step 7: time-dependent covariates, the proportional hazards check, and a survival-tree split

**The counting-process layout.** Two subjects: subject 1 starts a drug at month 4 and has the event at month 10; subject 2 takes the drug from the start and is censored at month 7. Each becomes one row per period with constant covariates.

```python
from survival_scratch import (best_logrank_split, counting_process_rows, expand_at_event_times, fit_cox_counting,
                              ph_time_interaction_test)

subjects = [dict(id=1, time=10.0, event=1, x0=0.0, changes=[(4.0, 1.0)]),
            dict(id=2, time=7.0, event=0, x0=1.0, changes=[])]
ids, start, stop, event, drug = counting_process_rows(subjects)
print(f"{'id':>3} {'start':>6} {'stop':>5} {'event':>6} {'on drug':>8}")
for row in zip(ids, start, stop, event, drug):
    print(f"{row[0]:>3} {row[1]:6.1f} {row[2]:5.1f} {row[3]:6d} {row[4]:8.1f}")
in_risk_set = [(int(i), float(v)) for i, s_, e, v in zip(ids, start, stop, drug) if s_ < 5 <= e]
print("(subject, on drug) in the risk set at month 5, where start < 5 <= stop:", in_risk_set)
```

Expected output:

```text
 id  start  stop  event  on drug
  1    0.0   4.0      0      0.0
  1    4.0  10.0      1      1.0
  2    0.0   7.0      0      1.0
(subject, on drug) in the risk set at month 5, where start < 5 <= stop: [(1, 1.0), (2, 1.0)]
```

At month 5, subject 1 appears with the row that began at month 4, so the drug covariate is 1, and not with the row of month 0. That is the whole point: each subject enters each risk set with the covariate value they have at that moment. With constant covariates (start = 0 for everyone) `fit_cox_counting` reproduces `fit_cox` exactly, which the tests check.

**Checking proportional hazards.** We make two data sets with a binary group. In the first, hazards are proportional (Weibull with the same shape). In the second, group 1 has a falling hazard (shape 0.7) and group 0 a rising one (shape 1.8), so the hazard ratio changes with time and the curves cross.

```python
rp = np.random.default_rng(3)
n_p = 600
grp = rp.integers(0, 2, n_p)
C_p = rp.uniform(5, 30, n_p)
T_fail = 10 * rp.weibull(np.where(grp == 1, 0.7, 1.8))
T_ok = 10 * (-np.log(rp.uniform(size=n_p)) * np.exp(-0.7 * grp)) ** (1 / 1.5)
for name, T_p in [("proportional hazards hold", T_ok), ("hazards cross", T_fail)]:
    y_p, d_p = np.minimum(T_p, C_p), (T_p <= C_p).astype(int)
    loglog = []
    for gg in (0, 1):
        kgp = kaplan_meier(y_p[grp == gg], d_p[grp == gg])
        loglog.append(np.log(-np.log(kgp.at([2.0, 5.0, 10.0]))))
    b_, c_, sb, sc, p_c = ph_time_interaction_test(grp.astype(float), y_p, d_p)
    print(f"{name}:")
    print("  log(-log S) at t = 2, 5, 10, group 0:", np.round(loglog[0], 2), " group 1:", np.round(loglog[1], 2),
          " gap:", np.round(loglog[1] - loglog[0], 2))
    print(f"  log HR(t) = {b_:.2f} + {c_:.2f} log t  (SE of the slope {sc:.2f}), p for slope = 0: {p_c:.1e}")
    print(f"  single Cox coefficient: {fit_cox(grp.astype(float), y_p, d_p).beta[0]:.2f}")
```

Expected output:

```text
proportional hazards hold:
  log(-log S) at t = 2, 5, 10, group 0: [-2.39 -1.15 -0.08]  group 1: [-1.78 -0.44  0.61]  gap: [0.62 0.7  0.69]
  log HR(t) = 0.59 + 0.06 log t  (SE of the slope 0.11), p for slope = 0: 5.9e-01
  single Cox coefficient: 0.68
hazards cross:
  log(-log S) at t = 2, 5, 10, group 0: [-2.96 -1.32 -0.1 ]  group 1: [-0.96 -0.47 -0.04]  gap: [2.   0.84 0.06]
  log HR(t) = 1.78 + -1.21 log t  (SE of the slope 0.12), p for slope = 0: 7.7e-23
  single Cox coefficient: -0.02
```

When hazards are proportional, the gap between the two log-log curves is about constant (the log hazard ratio, 0.7) and the time-slope is near 0. When they cross, the gap shrinks from 2.0 to almost 0 and the slope on log t is many standard errors from 0: group 1 is at higher risk early and at lower risk later. The single Cox coefficient (−0.02) would suggest no effect at all, an average of effects of opposite signs, and is not a meaningful summary. The same interaction can be fitted with the counting-process rows from `expand_at_event_times` (every subject split at every event time, with the covariate x·log t on each row); the two routes give the same coefficients, but the direct version avoids building the roughly n × (number of events) rows.

```python
Xr, st_r, sp_r, ev_r = expand_at_event_times(grp[:40].astype(float), np.minimum(T_fail, C_p)[:40], (T_fail <= C_p).astype(int)[:40])
b_rows, _, _ = fit_cox_counting(Xr, st_r, sp_r, ev_r)
b_dir = ph_time_interaction_test(grp[:40].astype(float), np.minimum(T_fail, C_p)[:40], (T_fail <= C_p).astype(int)[:40])[:2]
print(f"40 subjects expand to {len(st_r)} rows; coefficients from the rows {np.round(b_rows, 4)}, direct {np.round(b_dir, 4)}")
```

Expected output:

```text
40 subjects expand to 662 rows; coefficients from the rows [ 1.2594 -0.8718], direct [ 1.2594 -0.8718]
```

**A survival-tree split.** For one numeric feature, try each cut, split the subjects into x ≤ cut and x > cut, and score the split by the log-rank χ². Plant a cut at 6.2: below it the mean time is 8 months, above it 3 months.

```python
rt = np.random.default_rng(10)
x_t = rt.uniform(0, 10, 500)
T_t = np.where(x_t <= 6.2, rt.exponential(8, 500), rt.exponential(3, 500))
C_t = rt.exponential(20, 500)
cut, chi2_cut = best_logrank_split(x_t, np.minimum(T_t, C_t), (T_t <= C_t).astype(int))
print(f"best cut {cut:.2f} (planted 6.2), log-rank chi-square {chi2_cut:.1f}")
print(f"chi-square if we cut at 3.0: {logrank(np.minimum(T_t, C_t), (T_t <= C_t).astype(int), (x_t > 3.0).astype(int))[1]:.1f}")
```

Expected output:

```text
best cut 6.00 (planted 6.2), log-rank chi-square 84.1
chi-square if we cut at 3.0: 29.7
```

A tree applies this search to every feature, takes the best split, and recurses; a forest averages many such trees. Real implementations (scikit-survival, for example) add pruning, and random survival forests add bootstrap samples and random feature subsets.

## Use it

### A simulated call-centre study

We simulate wait times, in seconds, from a Cox model with a Weibull baseline. For a Weibull baseline H₀(t) = (t/s)^k, so given covariates x the survival function is exp(−(t/s)^k e^(xβ)), and inverting it gives T = s (−log U · e^(−xβ))^(1/k) with U uniform on (0, 1) ([3.3](../../03-probability-and-statistics/03-random-variables/README.md), inverse-transform sampling). The covariates are the number of operators on duty (1 to 5), the centre (three centres), and whether it is the busy hour. An event is a call being answered. Every call still waiting after 1,000 seconds is censored (administrative censoring). More operators and a quiet hour raise the answering hazard, so wait times fall.

```python
from survival_scratch import simulate_call_centre

calls, X_call, beta_call, (k_true, s_true) = simulate_call_centre(1500, np.random.default_rng(2))
y_k, d_k = calls["y"], calls["delta"]
print(f"{len(y_k)} calls, {d_k.mean():.0%} answered before 1000 s, {1 - d_k.mean():.0%} censored at 1000 s")
fit_k = fit_cox(X_call, y_k, d_k)
print(f"{'covariate':<22} {'true':>6} {'estimate':>9} {'SE':>6} {'|error|/SE':>11}")
for name, tb, b, se in zip(["operators (centred)", "centre 1 vs 0", "centre 2 vs 0", "busy hour"], beta_call, fit_k.beta, fit_k.se):
    print(f"{name:<22} {tb:6.2f} {b:9.3f} {se:6.3f} {abs(b - tb) / se:11.2f}")
```

Expected output:

```text
1500 calls, 69% answered before 1000 s, 31% censored at 1000 s
covariate                true  estimate     SE  |error|/SE
operators (centred)      0.35     0.370  0.023        0.85
centre 1 vs 0           -0.40    -0.423  0.080        0.28
centre 2 vs 0            0.25     0.197  0.073        0.72
busy hour               -0.55    -0.541  0.063        0.13
```

All four coefficients land within one standard error of the truth. Now compare the model with the data. Kaplan-Meier by factor gives a table (the ASCII version of the curves), and for each group we average the model's predicted survival over the group's own covariate rows and compare it with the empirical curve:

```python
times_k, H0_k = breslow_baseline(fit_k.beta, X_call, y_k, d_k)
grid_k = np.array([200.0, 400.0, 600.0, 800.0])
print(f"{'group':<14} {'n':>5} {'KM median':>10}   S(200), S(400), S(600), S(800): Kaplan-Meier | model")
for name, mask in [("busy hour", calls["busy"] == 1), ("quiet hour", calls["busy"] == 0),
                   ("centre 0", calls["centre"] == 0), ("centre 1", calls["centre"] == 1), ("centre 2", calls["centre"] == 2),
                   ("1 operator", calls["operators"] == 1), ("5 operators", calls["operators"] == 5)]:
    kmg = kaplan_meier(y_k[mask], d_k[mask])
    model = np.mean([predict_survival(fit_k.beta, times_k, H0_k, x, grid_k) for x in X_call[mask]], axis=0)
    med = f"{kmg.median():.0f}" if np.isfinite(kmg.median()) else ">1000"
    print(f"{name:<14} {mask.sum():5d} {med:>10}   {np.round(kmg.at(grid_k), 2)} | {np.round(model, 2)}")
km_all = kaplan_meier(y_k, d_k)
S_at_median = np.mean([predict_survival(fit_k.beta, times_k, H0_k, x, [km_all.median()])[0] for x in X_call])
print(f"all calls: KM median {km_all.median():.0f} s; the model's average S at that time {S_at_median:.3f} (should be near 0.5)")
```

Expected output:

```text
group              n  KM median   S(200), S(400), S(600), S(800): Kaplan-Meier | model
busy hour        731        768   [0.89 0.74 0.59 0.49] | [0.89 0.74 0.61 0.49]
quiet hour       769        537   [0.82 0.62 0.46 0.32] | [0.82 0.61 0.45 0.33]
centre 0         485        577   [0.84 0.66 0.48 0.36] | [0.85 0.66 0.5  0.38]
centre 1         507        844   [0.88 0.74 0.64 0.52] | [0.9  0.77 0.64 0.52]
centre 2         508        517   [0.84 0.62 0.45 0.32] | [0.81 0.6  0.43 0.31]
1 operator       300      >1000   [0.95 0.83 0.74 0.63] | [0.93 0.84 0.74 0.64]
5 operators      313        387   [0.74 0.49 0.29 0.18] | [0.74 0.48 0.29 0.17]
all calls: KM median 636 s; the model's average S at that time 0.503 (should be near 0.5)
```

The model's curves track the empirical ones in every group, and the busy hour is the strongest factor: waits are much longer. The check at the median confirms that the model is calibrated where it matters most. If the empirical and model curves of a factor diverged, the proportional hazards assumption or the covariate form would be the first suspects (Step 7).

A no-run sketch of the plot (not executed here, since the book's tests do not draw figures):

```python
# no-run
import matplotlib.pyplot as plt

for name, mask in [("busy hour", calls["busy"] == 1), ("quiet hour", calls["busy"] == 0)]:
    km_g = kaplan_meier(y_k[mask], d_k[mask])
    plt.step(np.r_[0, km_g.times], np.r_[1, km_g.surv], where="post", label=name)
plt.xlabel("wait (s)"); plt.ylabel("probability still waiting"); plt.legend(); plt.show()
```

### The same things in libraries

SciPy and statsmodels have the building blocks, and we used them above as references. Here they are on the call-centre data in one place.

```python
ref_km = stats.ecdf(stats.CensoredData(uncensored=y_k[d_k == 1], right=y_k[d_k == 0])).sf.evaluate(km_all.times)
print("Kaplan-Meier equals scipy.stats.ecdf on censored data:", bool(np.abs(ref_km - km_all.surv).max() < 1e-12))
busy = calls["busy"]
lr_ours = logrank(y_k, d_k, busy)
lr_ref = stats.logrank(stats.CensoredData(uncensored=y_k[(d_k == 1) & (busy == 1)], right=y_k[(d_k == 0) & (busy == 1)]),
                       stats.CensoredData(uncensored=y_k[(d_k == 1) & (busy == 0)], right=y_k[(d_k == 0) & (busy == 0)]))
print(f"log-rank, busy vs quiet: ours z = {lr_ours[0]:.3f}, scipy z = {lr_ref.statistic:.3f}")
ref_ph = PHReg(y_k, X_call, status=d_k, ties="breslow").fit()
print("Cox coefficients equal statsmodels PHReg:", bool(np.abs(fit_k.beta - ref_ph.params).max() < 1e-7))
```

Expected output:

```text
Kaplan-Meier equals scipy.stats.ecdf on censored data: True
log-rank, busy vs quiet: ours z = -7.007, scipy z = -7.007
Cox coefficients equal statsmodels PHReg: True
```

For regularized Cox models and survival forests on real projects, `scikit-survival` (`CoxnetSurvivalAnalysis`, `RandomSurvivalForest`) and `lifelines` (`CoxPHFitter`, `KaplanMeierFitter`) are the usual packages. They are not in this book's requirements, so the snippet is optional and not run:

```python
# no-run
from lifelines import CoxPHFitter          # pip install lifelines
import pandas as pd

df = pd.DataFrame(X_call, columns=["operators", "centre1", "centre2", "busy"]).assign(wait=y_k, answered=d_k)
CoxPHFitter().fit(df, duration_col="wait", event_col="answered").print_summary()
```

## Common mistakes

- **Dropping the censored rows.** It keeps only the short times and makes survival look worse than it is (Step 1: a rate 70% too high). Keep every row and pass the event flag.
- **Treating censoring times as event times.** "Still subscribed today" is not "cancelled today". The numerator of the rate counts events only, and censored subjects add only to the time at risk.
- **Ignoring informative censoring.** If sicker patients, or customers about to leave, drop out first, Kaplan-Meier overstates survival (Step 1: a median of 12.7 months instead of 6.8). The data cannot detect this. Ask why subjects are censored, and compare the censoring pattern between groups.
- **Reading a hazard ratio as a ratio of average times.** A hazard ratio of 2 doubles the instantaneous event rate. It does not halve the mean or median survival time unless the baseline is exponential, and with a Weibull baseline of shape k the median is divided by 2^(1/k).
- **Ignoring non-proportional hazards.** One Cox coefficient for a covariate whose effect changes with time (Step 7) describes nobody. Plot log-log curves, add a time interaction, or stratify, before trusting a single hazard ratio.
- **Calling a confounded difference an effect.** In Step 5 the crude log-rank test for sex is significant and the adjusted Cox coefficient is near 0. A Kaplan-Meier split compares groups that also differ in other ways.

## Summary

- A survival observation is a pair (y, δ) with y = min(T, C) and δ = 1 for an observed event. The censored likelihood is Π f(y)^δ S(y)^(1−δ), which for the exponential gives the rate estimate events / total time. Dropping censored rows or counting them as events is biased, and the bias does not shrink with n.
- Kaplan-Meier: Ŝ(t) = Π(1 − q_k/r_k) over event times, with Greenwood's standard error; the median survival is the first time Ŝ ≤ 0.5.
- The log-rank test sums (observed − hypergeometric expected) events in one group over the event times and divides by the square root of the summed variances.
- Cox model: h(t | x) = h₀(t) exp(xᵀβ). The partial likelihood has no h₀ in it, is concave, and is fit by Newton's method; exp(β_j) is a hazard ratio; Breslow's baseline gives predicted survival curves. For one binary covariate the score test equals the log-rank test.
- With many covariates, add a lasso or ridge penalty to the negative partial likelihood and choose λ by the cross-validated partial likelihood; judge a risk score by Harrell's C-index, the survival version of AUC.
- Check the assumptions: independent censoring (cannot be tested from the data), and proportional hazards (parallel log-log curves, a time interaction). Time-dependent covariates use (start, stop] rows; survival trees split by the log-rank statistic.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kaplan, E. L., Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452
- Mantel, N. (1966). Evaluation of survival data and two new rank order statistics arising in its consideration. *Cancer Chemotherapy Reports*, 50(3), 163–170.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society, Series B*, 34(2), 187–220. https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
- Cox, D. R. (1975). Partial likelihood. *Biometrika*, 62(2), 269–276. https://doi.org/10.1093/biomet/62.2.269
- Breslow, N. E. (1974). Covariance analysis of censored survival data. *Biometrics*, 30(1), 89–99. https://doi.org/10.2307/2529620
- Greenwood, M. (1926). *The Natural Duration of Cancer*. Reports on Public Health and Medical Subjects, No. 33. His Majesty's Stationery Office.
- Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., Rosati, R. A. (1982). Evaluating the yield of medical tests. *JAMA*, 247(18), 2543–2546. https://doi.org/10.1001/jama.1982.03320430047030
- Verweij, P. J. M., van Houwelingen, H. C. (1993). Cross-validation in survival analysis. *Statistics in Medicine*, 12(24), 2305–2314. https://doi.org/10.1002/sim.4780122407
- Tibshirani, R. (1997). The lasso method for variable selection in the Cox model. *Statistics in Medicine*, 16(4), 385–395.
- Simon, N., Friedman, J., Hastie, T., Tibshirani, R. (2011). Regularization paths for Cox's proportional hazards model via coordinate descent. *Journal of Statistical Software*, 39(5), 1–13. https://doi.org/10.18637/jss.v039.i05
- Grambsch, P. M., Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515–526. https://doi.org/10.1093/biomet/81.3.515
- LeBlanc, M., Crowley, J. (1993). Survival trees by goodness of split. *Journal of the American Statistical Association*, 88(422), 457–467. https://doi.org/10.1080/01621459.1993.10476296
- Ishwaran, H., Kogalur, U. B., Blackstone, E. H., Lauer, M. S. (2008). Random survival forests. *The Annals of Applied Statistics*, 2(3), 841–860. https://doi.org/10.1214/08-AOAS169
- Klein, J. P., Moeschberger, M. L. (2003). *Survival Analysis: Techniques for Censored and Truncated Data*, 2nd ed. Springer.
- Therneau, T. M., Grambsch, P. M. (2000). *Modeling Survival Data: Extending the Cox Model*. Springer.
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Chapter 11, "Survival Analysis and Censored Data".
