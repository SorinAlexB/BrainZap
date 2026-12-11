# 5.6 Experiment design and A/B testing

> Track: **Core** · Time: ~90 min · Prerequisites: [3.10 Confidence intervals](../../03-probability-and-statistics/10-confidence-intervals/README.md), [3.11 Hypothesis testing and p-values](../../03-probability-and-statistics/11-hypothesis-testing/README.md)
>
> You will be able to: compute the sample size an A/B test needs, analyze its result with a z-test, a t-test and a confidence interval, check for sample ratio mismatch, show by simulation why peeking at running tests inflates false positives and how to look safely, and shrink variance with CUPED.

**Origin.** Ronald Fisher made randomization the foundation of experimental design in *The Design of Experiments* ([Fisher 1935](#references)); Jerzy Neyman and Egon Pearson introduced the framework of two error types and power ([Neyman and Pearson 1933](#references)). Online controlled experiments at scale, and their pitfalls, are surveyed by [Kohavi, Tang and Xu (2020)](#references).

## Why this matters

Offline metrics tell you a model is better on yesterday's data. Only an experiment tells you whether shipping it changes what users do. Product and ML teams run thousands of A/B tests a year, and the same three mistakes recur: a test too small to detect the effect it was meant to find, a test stopped the first day the dashboard showed "significant", and a broken randomization that nobody checked. Each produces confident, wrong launch decisions. All three can be prevented with the arithmetic in this chapter.

## Intuition

You change the recommendation model for half of your users, chosen by coin flip, and keep the old one for the other half. After two weeks, 10.0% of the old group (A, the **control**) and 10.6% of the new group (B, the **treatment**) bought something. Is the new model better?

Because a coin decided who got which model, the two groups are alike in everything (age, device, mood, the weather where they live) except the model, up to chance. So the difference between them is the effect of the model **plus noise** from which users happened to land in which group. Statistics answers one question: is 0.6 points larger than the noise usually is?

That depends on how many users you have. With 1,000 per group, the standard error of the difference is √(2 × 0.1 × 0.9 / 1000) ≈ 1.3 points, and 0.6 means nothing. With 100,000 per group it is about 0.13 points, and 0.6 is clear. The **sample size** calculation turns this around before the test starts: how many users do I need so that an effect of the size I care about is very likely to stand out from the noise?

## The idea, precisely

**Setup.** Users are randomized to A or B. For a conversion metric, user i in group g converts with probability p_g. After the test, group g has n_g users and x_g conversions, and p̂_g = x_g / n_g.

**Hypotheses.** H₀: p_A = p_B (no effect) against H₁: p_A ≠ p_B. The **significance level** α (usually 0.05) is the false positive rate we accept: the probability of declaring an effect when there is none. The **power** 1 − β (usually 0.8) is the probability of declaring an effect when there is one of a given size δ = p_B − p_A, the **minimum detectable effect** (MDE). Choose δ as the smallest effect worth shipping, not the effect you hope for.

**The test.** Under H₀ the two groups share a rate, estimated by the pooled p̄ = (x_A + x_B)/(n_A + n_B). By the central limit theorem ([3.7](../../03-probability-and-statistics/07-lln-and-clt/README.md)),

```text
z = (p̂_B − p̂_A) / √( p̄(1 − p̄)(1/n_A + 1/n_B) )
```

is approximately standard normal, and the two-sided p-value is 2·P(Z > |z|). Reject H₀ if p < α, i.e. if |z| > z_{1−α/2} = 1.96 for α = 0.05.

**The interval.** Report the effect, not just the p-value. A 95% Wald interval for δ uses the unpooled standard error:

```text
(p̂_B − p̂_A) ± 1.96 · √( p̂_A(1 − p̂_A)/n_A + p̂_B(1 − p̂_B)/n_B )
```

**Sample size, derived.** Take n users per group and write σ² = p_A(1 − p_A) + p_B(1 − p_B), so the difference p̂_B − p̂_A has standard error SE = σ/√n. If the true difference is δ > 0, the estimate is approximately Normal(δ, SE²). We reject when it exceeds z_{1−α/2}·SE (ignoring the negligible chance of rejecting in the wrong direction). Power is

```text
P(estimate > z_{1−α/2}·SE) = P(Z > z_{1−α/2} − δ/SE)
```

Setting this equal to 1 − β means z_{1−α/2} − δ/SE = −z_{1−β}, i.e. δ/SE = z_{1−α/2} + z_{1−β}. Substitute SE = σ/√n and solve:

```text
n per group = (z_{1−α/2} + z_{1−β})² · (p_A(1 − p_A) + p_B(1 − p_B)) / δ²
```

For α = 0.05 and power 0.8, (1.96 + 0.84)² ≈ 7.85. Three consequences:

- n grows with **1/δ²**: halving the effect you want to detect quadruples the users you need.
- n grows with the variance of the metric: a noisier metric needs more users, which is why variance reduction (CUPED, below) is valuable.
- With both variances about equal to s², n ≈ 7.85 · 2s²/δ² ≈ 16 s²/δ², a rule of thumb sometimes called Lehr's rule.

The same formula with σ² = s_A² + s_B² serves a continuous metric such as revenue per user, analyzed with Welch's t-test ([3.11](../../03-probability-and-statistics/11-hypothesis-testing/README.md)).

**Peeking.** A p-value is only valid for a sample size fixed in advance. If you compute it every day and stop the first time p < 0.05, you get many chances to catch noise at a lucky moment: the probability of *ever* crossing the threshold is far larger than 5%, even with no effect at all. Remedies:

- **Fixed horizon**: compute n in advance, look once at the end. Dashboards may show the data, but nobody decides before the end.
- **Group sequential designs**: plan K looks and test each at a stricter nominal level chosen so that the overall false positive rate is α. Pocock's boundary uses the same level at every look (0.0158 for K = 5 at overall α = 0.05) ([Pocock 1977](#references)); O'Brien and Fleming's is very strict early and close to α at the end ([O'Brien and Fleming 1979](#references)). A crude but safe version is Bonferroni: α/K at each look.
- **Always-valid inference**: sequential tests designed to be monitored continuously ([Johari et al. 2022](#references)).

**Sample ratio mismatch (SRM).** If you assigned 50/50 and got 50,000 versus 49,000 users, a chi-square test asks whether such an imbalance is plausible by chance. A tiny p-value means the assignment or the logging is broken (a redirect that loses users, a bot filter that applies to one arm), and the experiment's results cannot be trusted at all, whatever they say ([Kohavi et al. 2020](#references), chapter 21).

**CUPED.** Much of the variance in a metric comes from differences between users that existed before the experiment: heavy buyers stay heavy buyers. If x is a covariate measured *before* randomization (last month's spend) and y the metric, then

```text
y_adj = y − θ (x − x̄),   θ = cov(x, y) / var(x)
```

has the same expected difference between groups (randomization makes E[x] equal in both arms, so the adjustment cancels out of the difference in expectation) and variance var(y)·(1 − ρ²), where ρ is the correlation of x and y ([Deng et al. 2013](#references)). With ρ = 0.7 the variance halves, so the same test needs half the users. θ is the least-squares slope of y on x, and minimizing var(y − θx) over θ gives exactly that slope.

**Practical traps.** Randomize the unit you analyze (users, not page views, if the metric is per user). Pick one primary metric in advance; testing 20 metrics at α = 0.05 yields about one false positive by chance alone ([3.11](../../03-probability-and-statistics/11-hypothesis-testing/README.md) covers multiple-testing corrections). Run full weeks to average over weekday effects, and watch for novelty effects that fade.

## Build it

The functions live in [`src/ab_testing.py`](src/ab_testing.py).

### Step 1: how many users?

Baseline conversion is 10%. The smallest lift worth shipping is one percentage point, to 11%.

```python
from ab_testing import power_two_proportions, sample_size_two_proportions

n = sample_size_two_proportions(0.10, 0.11, alpha=0.05, power=0.8)
print(f"users per group: {n:,}")
print(f"power at that n: {power_two_proportions(0.10, 0.11, n):.3f}")
for lift in [0.02, 0.005]:
    print(f"to detect 10% -> {0.10 + lift:.1%}: {sample_size_two_proportions(0.10, 0.10 + lift):,} per group")
```

Expected output:

```text
users per group: 14,749
power at that n: 0.800
to detect 10% -> 12.0%: 3,839 per group
to detect 10% -> 10.5%: 57,760 per group
```

Check the first number by hand: σ² = 0.1 × 0.9 + 0.11 × 0.89 = 0.1879, and 7.849 × 0.1879 / 0.01² ≈ 14,749. Doubling the lift to 2 points cuts n by about 4; halving it to 0.5 points multiplies n by about 4.

### Step 2: is power really 80%? Simulate it

A formula built on approximations deserves a check. Run 4,000 imaginary experiments in which the true rates really are 10% and 11%, and count how often the test rejects.

```python
import numpy as np
from ab_testing import two_proportion_ztest

rng = np.random.default_rng(0)
sims = 4000
xa = rng.binomial(n, 0.10, sims)
xb = rng.binomial(n, 0.11, sims)
p_values = np.array([two_proportion_ztest(a, n, b, n)[1] for a, b in zip(xa, xb)])
print(f"simulated power: {np.mean(p_values < 0.05):.3f}")

xb0 = rng.binomial(n, 0.10, sims)                      # no true effect
p0 = np.array([two_proportion_ztest(a, n, b, n)[1] for a, b in zip(xa, xb0)])
print(f"simulated false positive rate: {np.mean(p0 < 0.05):.3f}")
```

Expected output:

```text
simulated power: 0.795
simulated false positive rate: 0.046
```

Both match the design within simulation noise (with 4,000 runs, about ±0.013 for power and ±0.007 for the false positive rate at two standard errors).

### Step 3: analyze one experiment

```python
from ab_testing import diff_ci, srm_pvalue

rng = np.random.default_rng(45)
n_a, n_b = 14_802, 14_696                                # what the assignment actually produced
x_a, x_b = rng.binomial(n_a, 0.10), rng.binomial(n_b, 0.11)
print(f"SRM p-value: {srm_pvalue(n_a, n_b):.3f}")
print(f"conversion A {x_a / n_a:.4f}, B {x_b / n_b:.4f}")
z, p = two_proportion_ztest(x_a, n_a, x_b, n_b)
lo, hi = diff_ci(x_a, n_a, x_b, n_b)
print(f"z = {z:.2f}, p = {p:.4f}, 95% CI for the lift: [{lo:+.4f}, {hi:+.4f}]")
print(f"relative lift: {(x_b / n_b) / (x_a / n_a) - 1:+.1%}")
```

Expected output:

```text
SRM p-value: 0.537
conversion A 0.1013, B 0.1095
z = 2.30, p = 0.0216, 95% CI for the lift: [+0.0012, +0.0152]
relative lift: +8.1%
```

First the SRM check: 14,802 against 14,696 is a plausible coin-flip imbalance, so the assignment is trusted. Then the result: p = 0.02, and the interval excludes 0 but is consistent with lifts from about 0.1 to 1.5 points. Report it that way, not just as "significant": the data rule out no effect but do not pin the lift down well. And remember what 80% power means: even with this real 1-point lift, one experiment in five like this one would have come out non-significant.

### Step 4: peeking, by simulation

Now the main trap. We simulate 2,000 **A/A tests**, in which both arms are identical, each running 20 days with 200 users per arm per day. A strict analyst tests once on day 20. An impatient one tests every day and stops at the first p < 0.05.

```python
from ab_testing import simulate_peeking

print(simulate_peeking(p=0.10, users_per_day=200, days=20, n_sims=2000, alpha=0.05, seed=0))
```

Expected output:

```text
{'fixed_horizon': 0.05, 'peek_every_day': 0.234}
```

The fixed-horizon analyst is wrong 5% of the time, as promised. The daily peeker declares a winner in about 23% of experiments in which nothing differs. More looks make it worse: a test monitored continuously and allowed to run forever crosses any fixed threshold eventually with probability 1 (a consequence of the law of the iterated logarithm).

Group sequential boundaries fix this. With 5 planned looks, Pocock's constant nominal level 0.0158 should bring the overall rate back to 5%, and Bonferroni's 0.05/5 = 0.01 should land below it:

```python
for label, a in [("naive 0.05", 0.05), ("Pocock 0.0158", 0.0158), ("Bonferroni 0.01", 0.01)]:
    r = simulate_peeking(p=0.10, users_per_day=1000, days=5, n_sims=20_000, alpha=a, seed=1)
    print(f"5 looks at {label:16s}: overall false positive rate {r['peek_every_day']:.3f}")
```

Expected output:

```text
5 looks at naive 0.05      : overall false positive rate 0.143
5 looks at Pocock 0.0158   : overall false positive rate 0.051
5 looks at Bonferroni 0.01 : overall false positive rate 0.033
```

The price of looking early is a stricter threshold at every look, which costs a little power at the final look. Many teams accept that price because it lets them stop early when an effect is large, or when a change is clearly harmful.

### Step 5: CUPED

A continuous metric this time: spend per user during the test, with last month's spend as the pre-experiment covariate.

```python
from ab_testing import cuped, welch_t

rng = np.random.default_rng(7)
users = 4000
pre = rng.gamma(shape=2.0, scale=10.0, size=users)                   # last month's spend
group = rng.permutation(np.repeat([0, 1], users // 2))                # 0 = control, 1 = treatment
spend = 5 + 0.8 * pre + rng.normal(0, 10, users) + 1.0 * group        # true effect: +1.0

adjusted, theta = cuped(spend, pre)
rho = np.corrcoef(pre, spend)[0, 1]
print(f"theta = {theta:.3f}, rho = {rho:.3f}, predicted variance ratio 1 - rho^2 = {1 - rho**2:.3f}")
print(f"actual variance ratio: {adjusted.var() / spend.var():.3f}")
for label, metric in [("raw", spend), ("CUPED", adjusted)]:
    a, b = metric[group == 0], metric[group == 1]
    t, df, pv = welch_t(a, b)
    se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    print(f"{label:5s} effect {b.mean() - a.mean():+.3f}  SE {se:.3f}  t {t:.2f}  p {pv:.4f}")
```

Expected output:

```text
theta = 0.804, rho = 0.752, predicted variance ratio 1 - rho^2 = 0.435
actual variance ratio: 0.435
raw   effect +0.613  SE 0.476  t 1.29  p 0.1980
CUPED effect +1.022  SE 0.314  t 3.26  p 0.0011
```

The adjusted metric keeps an effect estimate near the true +1.0, with a standard error a third smaller (√0.435 ≈ 0.66). The same experiment that was inconclusive on the raw metric becomes clear, without a single extra user. The covariate must be measured before randomization: adjusting by something the treatment can change (spend during the test, clicks after the change) biases the effect.



### Step 6: why a concurrent control, blinding, proxies and ethics

**Why have a control group at all?** A tempting shortcut is to ship the change to everyone and compare with last month. That compares two different times, and many things change with time besides your feature: seasons, marketing, holidays, the weather, competitors. A **concurrent randomized control**, a group that runs at the same time and was chosen by chance, faces every one of those conditions along with the treatment group, so the difference between the two isolates the feature. Two more effects bite the before/after design: *regression to the mean* ([3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md)), because features are often launched when a metric looks bad and it recovers by itself, and *novelty*, where users react to anything new and the lift fades.

**Blinding.** If participants know which arm they are in, their behaviour can change (a placebo effect), and if the people who assign, treat or evaluate know, their judgement can change too. In a *single-blind* study the participants do not know their arm; in a *double-blind* study neither the participants nor the people running or evaluating the study do. Users of a website rarely know they are in a test, but blinding is impossible when the treatment is visible to the people who deliver it (a surgeon cannot be blind to the operation), and there you protect the result by letting an outcome measured by machine, or a rater who does not know the arm, decide.

**Why just A/B?** A test can have more than two arms, and a B/C/D test is valid. Each added arm splits the traffic (less power per comparison) and adds comparisons (more multiple-testing risk, [3.11](../../03-probability-and-statistics/11-hypothesis-testing/README.md)). Two arms answer one clean question; use more when you really need to compare several alternatives, and correct for the extra comparisons.

**Proxy metrics.** The outcome you care about (revenue, retention in a year) may be slow or rare, so teams measure a stand-in: time on page, click-through, a satisfaction survey. A proxy is only useful if it moves with the true outcome. Validate it on a subset where you can observe both: if the correlation and slope are strong there, the proxy is a reasonable early read; if not, the test may be optimizing the wrong thing.

```python
from control_group_demo import before_after_estimate, concurrent_ab_estimate, proxy_validation, simulate_launch

sim = simulate_launch(seed=0)          # baseline rate climbs 0.2 points a day; the feature adds a true +1.0 point at day 14
print(f"true effect of the feature: +0.0100")
ba = [before_after_estimate(simulate_launch(seed=s)) for s in range(200)]
ab = [concurrent_ab_estimate(simulate_launch(seed=s)) for s in range(200)]
print(f"before/after (everyone launched at day 14): average estimate {np.mean(ba):+.4f}   <- includes the seasonal climb")
print(f"concurrent A/B over the same days:          average estimate {np.mean([d for d, _ in ab]):+.4f}")
diff0, se0 = concurrent_ab_estimate(sim)
print(f"one A/B run: {diff0:+.4f} +/- {se0:.4f} (SE); true effect inside the 2-SE band: {abs(diff0 - 0.01) < 2 * se0}")
print(f"one before/after run: {before_after_estimate(sim):+.4f}")

rng_p = np.random.default_rng(1)
time_on_page = rng_p.gamma(2.0, 30.0, 20_000)                         # the cheap proxy, measured for everyone
revenue = 0.4 * time_on_page + rng_p.normal(0, 10, 20_000)              # the true outcome
audited = np.zeros(20_000, bool); audited[rng_p.choice(20_000, 500, replace=False)] = True
print("proxy check on a 500-user audited subset:", {k: round(v, 3) if isinstance(v, float) else v for k, v in proxy_validation(time_on_page, revenue, audited).items()})
```

Expected output:

```text
true effect of the feature: +0.0100
before/after (everyone launched at day 14): average estimate +0.0377   <- includes the seasonal climb
concurrent A/B over the same days:          average estimate +0.0099
one A/B run: +0.0087 +/- 0.0042 (SE); true effect inside the 2-SE band: True
one before/after run: +0.0366
proxy check on a 500-user audited subset: {'n_audited': 500, 'corr': 0.88, 'slope': 0.429}
```

The before/after number is nearly four times the true effect and would look like a triumph: the daily rate was already climbing, and the comparison credits the feature with the climb. The concurrent comparison, over the same days, estimates the true +0.01. The proxy shows a strong link to revenue on the audited subset (correlation 0.88, slope 0.43 against the true 0.4), so it is a reasonable early read for this feature.

**Ethics of experiments on people.** Research on human subjects normally goes through an ethical review (an institutional review board, IRB) and informed consent: people are told what is being done and may decline. Routine business tests, such as two button colours, are generally treated as normal operation of a service rather than research, but the line is not sharp, and it moves with the stakes: changing prices, health information or what emotional content a person sees is different from a button colour. A well-known case is the 2014 study in which Facebook altered the emotional tone of the posts shown to hundreds of thousands of users' news feeds and measured changes in what they posted ([Kramer, Guillory and Hancock 2014](#references)); it was criticized for lacking informed consent, and the journal added an editorial expression of concern ([Verma 2014](#references)). Practical rules: do not test something you would be unwilling to explain to the affected users, have a way to stop early if harm appears, and minimise the data you collect.

## Use it

statsmodels and SciPy have every test and power calculation above:

```python
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest

z_sm, p_sm = proportions_ztest([x_b, x_a], [n_b, n_a])
print(f"z-test: ours z = {z:.4f} p = {p:.5f};  statsmodels z = {z_sm:.4f} p = {p_sm:.5f}")

ci = confint_proportions_2indep(x_b, n_b, x_a, n_a, method="wald")
print(f"Wald CI: ours [{lo:.5f}, {hi:.5f}]; statsmodels [{ci[0]:.5f}, {ci[1]:.5f}]")

h = proportion_effectsize(0.11, 0.10)
n_sm = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.8)
print(f"sample size: ours {n:,}; statsmodels (Cohen's h = {h:.4f}) {n_sm:,.0f}")

t_ours = welch_t(spend[group == 0], spend[group == 1])
t_sp = stats.ttest_ind(spend[group == 1], spend[group == 0], equal_var=False)
print(f"Welch: ours t = {t_ours[0]:.4f} p = {t_ours[2]:.5f};  scipy t = {t_sp.statistic:.4f} p = {t_sp.pvalue:.5f}")

print(f"SRM: ours {srm_pvalue(n_a, n_b):.5f}; scipy {stats.chisquare([n_a, n_b]).pvalue:.5f}")
```

Expected output:

```text
z-test: ours z = 2.2979 p = 0.02157;  statsmodels z = 2.2979 p = 0.02157
Wald CI: ours [0.00121, 0.01522]; statsmodels [0.00121, 0.01522]
sample size: ours 14,749; statsmodels (Cohen's h = 0.0326) 14,744
Welch: ours t = 1.2875 p = 0.19798;  scipy t = 1.2875 p = 0.19798
SRM: ours 0.53712; scipy 0.53712
```

The tests agree to every printed digit. The sample sizes differ by a handful of users because statsmodels works with Cohen's h = 2·arcsin√p_B − 2·arcsin√p_A, a variance-stabilizing transform of the proportions, instead of the variances directly; both are normal approximations of the same quantity.

## Common mistakes

- **Stopping when the p-value first dips below 0.05.** It turns a 5% false positive rate into 20% or more. Fix the sample size in advance or use a sequential design.
- **Choosing the MDE as the effect you hope for.** Then the test is underpowered for the effects you would still want to ship. Choose the smallest effect worth acting on, and accept the n it implies or do not run the test.
- **Ignoring sample ratio mismatch.** An SRM p-value below about 0.001 means the experiment is broken; find the bug, do not analyze the result.
- **Mismatched units.** Randomizing by user and computing a z-test over page views treats correlated views from the same user as independent, which shrinks the standard error and inflates significance.
- **Adjusting with post-treatment variables.** CUPED and regression adjustment are valid only for covariates fixed before randomization.

## Summary

- Randomization makes the groups comparable, so the difference in outcomes is the treatment effect plus measurable noise.
- n per group = (z_{1−α/2} + z_{1−β})² (σ_A² + σ_B²)/δ²: the cost of detecting an effect grows with its inverse square and with the metric's variance.
- Analyze with a pooled two-proportion z-test or Welch's t-test, and report a confidence interval for the effect; check sample ratio mismatch first.
- Peeking and stopping at the first p < 0.05 inflates false positives several-fold; fixed horizons or planned sequential boundaries (Pocock, O'Brien–Fleming) keep α.
- CUPED subtracts the part of the metric predicted by a pre-experiment covariate, reducing variance by the factor 1 − ρ².
- A concurrent randomized control removes seasonality, novelty and regression to the mean that fool a before/after comparison. Blind participants (and evaluators) where you can. Validate a proxy metric against the true outcome on a subset. Experiments on people raise consent and harm questions beyond routine product tests.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Fisher, R. A. (1935). *The Design of Experiments*. Oliver and Boyd.
- Neyman, J., Pearson, E. S. (1933). On the problem of the most efficient tests of statistical hypotheses. *Philosophical Transactions of the Royal Society A*, 231, 289–337. https://doi.org/10.1098/rsta.1933.0009
- Kohavi, R., Tang, D., Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press. https://doi.org/10.1017/9781108653985
- Pocock, S. J. (1977). Group sequential methods in the design and analysis of clinical trials. *Biometrika*, 64(2), 191–199. https://doi.org/10.1093/biomet/64.2.191
- O'Brien, P. C., Fleming, T. R. (1979). A multiple testing procedure for clinical trials. *Biometrics*, 35(3), 549–556. https://doi.org/10.2307/2530245
- Johari, R., Koomen, P., Pekelis, L., Walsh, D. (2022). Always valid inference: continuous monitoring of A/B tests. *Operations Research*, 70(3), 1806–1821. https://doi.org/10.1287/opre.2021.2135
- Deng, A., Xu, Y., Kohavi, R., Walker, T. (2013). Improving the sensitivity of online controlled experiments by utilizing pre-experiment data. *Proceedings of the 6th ACM International Conference on Web Search and Data Mining (WSDM)*, 123–132. https://doi.org/10.1145/2433396.2433413
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*. O'Reilly. Chapter 3, "Statistical Experiments and Significance Testing" (A/B testing, power and sample size).
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 3, sections "Why Have a Control Group?", "Why Just A/B? Why Not C, D, ...?" and "Example: Web Stickiness".
- Kramer, A. D. I., Guillory, J. E., Hancock, J. T. (2014). Experimental evidence of massive-scale emotional contagion through social networks. *Proceedings of the National Academy of Sciences*, 111(24), 8788–8790. https://doi.org/10.1073/pnas.1320040111
- Verma, I. M. (2014). Editorial expression of concern: Experimental evidence of massive-scale emotional contagion through social networks. *Proceedings of the National Academy of Sciences*, 111(29), 10779. https://doi.org/10.1073/pnas.1412469111
