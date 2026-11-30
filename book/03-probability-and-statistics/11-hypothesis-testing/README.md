# 3.11 Hypothesis testing and p-values

> Track: **Core** · Time: ~90 min · Prerequisites: [3.8 Sampling distributions and the bootstrap](../08-sampling-and-bootstrap/README.md), [3.10 Confidence intervals](../10-confidence-intervals/README.md)
>
> You will be able to: run t, chi-square and permutation tests from scratch and with SciPy, say exactly what a p-value is and is not, correct for many tests with Bonferroni and Benjamini–Hochberg, and size an experiment for a target power.

**Origin.** Karl Pearson introduced the chi-square goodness-of-fit test in 1900 ([Pearson 1900](#references)). Ronald Fisher popularized p-values and significance testing in *Statistical Methods for Research Workers* (1925) and described the randomization (permutation) test in *The Design of Experiments* (1935). Jerzy Neyman and Egon Pearson added the alternative hypothesis, the two error types and power in 1933 ([Neyman & Pearson 1933](#references)). The test procedure taught today is a blend of the two schools.

## Why this matters

Every A/B test, every "the new model is better", every "this feature matters" is a claim that an observed difference is not just luck. Hypothesis tests are the standard tool for that claim, and they are also among the most misused tools in science. Test twenty useless features and one will look significant. Run an underpowered experiment and you will miss a real effect, or worse, overestimate the one you happen to catch. In 2016 the American Statistical Association, for the first time, took an official position on a specific matter of statistical practice, and the matter was exactly this ([Wasserstein & Lazar 2016](#references)).

## Intuition

A new page layout is shown to 12 users and the old one to 12 others. Mean time-on-page is about 5.7 minutes higher for the new layout. Is the layout better, or did the new group just happen to contain more patient readers?

Play devil's advocate: assume the layout makes **no difference**. Then the labels "old" and "new" are arbitrary, and any shuffle of the 24 numbers into two groups of 12 was equally likely to be the one we saw. So shuffle the labels thousands of times and see how often a shuffle produces a difference at least as large as 5.7. If that happens 40% of the time, 5.7 is unremarkable. If it happens 0.3% of the time, "no difference" is a poor explanation of the data.

That frequency is the **p-value**, and shuffling labels is a **permutation test**. Every other test in this chapter does the same thing with a formula instead of shuffles.

## The idea, precisely

**The pieces of a test.**

- **Null hypothesis H₀**: the "nothing is going on" model, precise enough to simulate. Example: both groups come from the same distribution, or μ = 0.
- **Alternative H₁**: what we would believe instead (μ ≠ 0 for a two-sided test, μ > 0 for one-sided).
- **Test statistic T**: a number computed from the data that is large when the data disagree with H₀ (a difference in means, a t statistic, a chi-square sum).
- **Null distribution**: the distribution of T if H₀ were true, from a formula or from simulation.
- **p-value**: the probability, assuming H₀ is true, of a test statistic at least as extreme as the one observed:

```text
p = P( |T| ≥ |t_obs|  given H₀ )        (two-sided)
```

- **Decision rule**: fix a **significance level** α (often 0.05) before looking. Reject H₀ if p ≤ α.

**Two ways to be wrong.**

| | H₀ true | H₀ false |
| --- | --- | --- |
| reject H₀ | Type I error (false positive), probability α | correct, probability = **power** = 1 − β |
| do not reject | correct | Type II error (false negative), probability β |

If H₀ is true and the test is valid, p is uniformly distributed on [0, 1], so P(p ≤ α) = α. That is the only promise a p-value makes: the false-positive rate among true nulls is α.

**What a p-value is not.** The ASA statement lists six principles ([Wasserstein & Lazar 2016](#references)). In paraphrase:

1. A p-value measures how incompatible the data are with a specified statistical model (the null plus its assumptions).
2. It is **not** the probability that H₀ is true, and not the probability that the data were "produced by chance alone".
3. Scientific conclusions and business decisions should not rest only on whether p crosses a threshold such as 0.05.
4. Proper inference requires full reporting: how many tests were run, which analyses were tried, and all resulting p-values, not just the small ones.
5. A p-value does not measure the size of an effect or its importance. A tiny, useless effect gets a tiny p-value with enough data.
6. By itself a p-value is not a good measure of evidence for or against a hypothesis.

The confusion in point 2 is P(data this extreme | H₀) versus P(H₀ | data). They differ just as P(spots | measles) differs from P(measles | spots); converting one into the other needs Bayes' rule and a prior ([3.2](../02-conditional-probability-and-bayes/README.md)).

### The t-tests

All three compare a difference to its standard error and use Student's t distribution (from [3.10](../10-confidence-intervals/README.md)).

```text
one-sample:   t = (x̄ − μ₀) / (s/√n)                         df = n − 1
paired:       one-sample test on the differences dᵢ = afterᵢ − beforeᵢ
Welch:        t = (x̄ − ȳ) / √(s_x²/n_x + s_y²/n_y)          df from the Welch–Satterthwaite formula
```

Welch's two-sample test does not assume equal variances. The older "Student" two-sample test pools the variances and assumes they are equal; Welch's version loses almost nothing when they are equal and is much safer when they are not, so use it by default. Use the paired test when each unit is measured twice (the same queries under two settings, the same patients before and after): pairing removes the between-unit variation and gives far more power.

Tests and intervals are two views of the same statistic: a two-sided test at level α rejects H₀: θ = θ₀ exactly when θ₀ lies outside the 1 − α confidence interval built from the same statistic. So the Welch interval for μ_x − μ_y excludes 0 exactly when the Welch test rejects at level α.

### The chi-square test of independence

For a table of counts with r rows and c columns (for example, email variant × clicked or not), H₀ says row and column are independent. Under H₀ the expected count in cell (i, j) is

```text
Eᵢⱼ = (row total i) × (column total j) / (grand total)
χ² = Σ (Oᵢⱼ − Eᵢⱼ)² / Eᵢⱼ        df = (r − 1)(c − 1)
```

For large counts this statistic approximately follows a chi-square distribution with (r − 1)(c − 1) degrees of freedom. The usual rule of thumb is that every expected count should be at least 5; otherwise use a permutation version or Fisher's exact test.

### The permutation test

Assumes only that, under H₀, the group labels are exchangeable. It needs no normality and works for any statistic (a difference in medians, in AUCs). With B random shuffles, of which b are at least as extreme as the observed statistic, the p-value is (b + 1)/(B + 1); counting the observed labelling as one permutation keeps the test valid and avoids reporting p = 0.

### Many tests at once

Run m independent tests on pure noise at α = 0.05. The chance of at least one false positive is 1 − 0.95^m: 0.40 for m = 10, 0.64 for m = 20, more than 0.99 for m = 100.

- **Family-wise error rate (FWER)**: P(at least one false positive). **Bonferroni** controls it at α by rejecting only when pᵢ ≤ α/m. Simple, valid under any dependence, and conservative.
- **False discovery rate (FDR)**: the expected fraction of rejections that are false. **Benjamini–Hochberg (BH)** ([Benjamini & Hochberg 1995](#references)) controls it at α for independent tests (and under certain kinds of positive dependence): sort the p-values p₍₁₎ ≤ … ≤ p₍ₘ₎, find the largest k with p₍ₖ₎ ≤ k·α/m, and reject the k smallest. Much more powerful than Bonferroni when many effects are real; standard in genomics and feature screening.

- **Holm's step-down** procedure sorts the p-values and rejects p₍ⱼ₎ while p₍ⱼ₎ ≤ α/(m − j + 1), stopping at the first failure. The smallest p-value faces Bonferroni's threshold α/m, the next faces the slightly looser α/(m − 1), and so on. It controls the FWER under any dependence, like Bonferroni, and rejects everything Bonferroni rejects and often more, so there is no reason to prefer Bonferroni.
- **Scheffé's method** is the post-hoc tool for comparing group means in an ANOVA with k groups and n observations. A contrast is a weighted combination of group means whose weights sum to zero (for example "the best group against the average of the others"). A contrast chosen after looking at the data is a hidden multiple test over every possible contrast, and Scheffé's rule pays for all of them at once: reject when t² > (k − 1)·F_{k−1, n−k, α}. It is valid for any number of contrasts chosen in any way, and therefore more conservative than [Tukey's method](../17-anova-and-count-tests/README.md), which is tuned for the pairwise differences only.

### Power and sample size

Power is the probability of rejecting H₀ when a specific alternative is true. For a two-sample comparison it depends on four things: the **effect size** d = (μ₁ − μ₂)/σ (Cohen's d), n per group, α, and the test. With the normal approximation, the z statistic is centred at d/√(2/n) under the alternative, so

```text
power ≈ Φ( |d| / √(2/n) − z₁₋α/₂ )
n per group ≈ 2 (z₁₋α/₂ + z_power)² / d²
```

For d = 0.5, α = 0.05 and 80% power: 2(1.960 + 0.842)²/0.25 ≈ 62.8, so about 63 per group (the exact t-test answer is 64). Halving the effect size quadruples the required n.

## Build it

The functions live in [`src/hypothesis_tests.py`](src/hypothesis_tests.py).

### Step 1: a permutation test by hand

```python
import numpy as np
from hypothesis_tests import permutation_test

rng = np.random.default_rng(2)
old = rng.normal(30, 8, size=12).round(1)     # minutes on page
new = rng.normal(36, 8, size=12).round(1)
diff, p = permutation_test(new, old, n_perm=10_000)
print(f"observed difference = {diff:.2f} min, permutation p = {p:.4f}")
```

Expected output:

```text
observed difference = 5.72 min, permutation p = 0.0483
```

About 5% of label shuffles give a gap this large. That is some evidence against "no difference", but it is borderline: a slightly different sample would land on either side of 0.05, and 12 users per group cannot pin down the size of the effect.

### Step 2: the same question with Welch's t-test

```python
from hypothesis_tests import welch_t_test

t, p_t = welch_t_test(new, old)
print(f"Welch t = {t:.3f}, p = {p_t:.4f}")
```

Expected output:

```text
Welch t = 2.020, p = 0.0600
```

The formula and the shuffles give similar answers (0.060 and 0.048) to the same question; the t-test assumes approximately normal sample means and the permutation test assumes only exchangeability.

### Step 3: pairing

Fifteen database queries, each timed with the old index and the new one. Query cost varies a lot between queries, and the new index saves about 2 ms on each.

```python
from hypothesis_tests import paired_t_test

base = rng.uniform(20, 80, size=15)                   # queries differ a lot
before = base + rng.normal(0, 1, size=15)
after = base - 2 + rng.normal(0, 1, size=15)
print("unpaired Welch: t = %.2f, p = %.3f" % welch_t_test(after, before))
print("paired:         t = %.2f, p = %.6f" % paired_t_test(before, after))
```

Expected output:

```text
unpaired Welch: t = -0.34, p = 0.733
paired:         t = -6.96, p = 0.000007
```

The unpaired test drowns the 2 ms effect in the 20 to 80 ms spread between queries. The paired test looks at each query's own difference and sees it clearly.

### Step 4: a chi-square test

Three email subject lines, 2,000 recipients each:

```python
from hypothesis_tests import chi2_independence

#                  clicked, not clicked
table = np.array([[120, 1880],     # subject A
                  [145, 1855],     # subject B
                  [ 98, 1902]])    # subject C
stat, df, p, expected = chi2_independence(table)
print(f"chi2 = {stat:.3f}, df = {df}, p = {p:.4f}")
print("expected clicks per subject under H0:", expected[:, 0])
```

Expected output:

```text
chi2 = 9.729, df = 2, p = 0.0077
expected clicks per subject under H0: [121. 121. 121.]
```

Under independence each subject would get 363/3 = 121 clicks. B's 145 and C's 98 are too far from that to be comfortable with "subject line does not matter". The test says the rates differ somewhere; it does not say which pair, and asking that is three more tests (see Step 6).

### Step 5: p-values under the null are uniform

Simulate 10,000 experiments in which H₀ is true, and look at the p-values.

```python
null_p = np.array([welch_t_test(rng.normal(0, 1, 20), rng.normal(0, 1, 20))[1] for _ in range(10_000)])
print("share with p <= 0.05:", (null_p <= 0.05).mean())
print("share in each tenth:", np.histogram(null_p, bins=10, range=(0, 1))[0] / 10_000)
```

Expected output:

```text
share with p <= 0.05: 0.048
share in each tenth: [0.0982 0.1013 0.1043 0.0969 0.1011 0.0988 0.0966 0.1044 0.0996 0.0988]
```

About 5% of null experiments come out "significant", exactly as designed. A p-value of 0.03 from a true null is as likely as 0.53.

### Step 6: many tests, Bonferroni and BH

1,000 features. 900 have no effect, 100 have a real one. We test each.

```python
from hypothesis_tests import benjamini_hochberg, bonferroni

m, m_real = 1_000, 100
is_real = np.arange(m) < m_real
rng6 = np.random.default_rng(2)                       # a fresh generator for this experiment
pvals = np.array([welch_t_test(rng6.normal(0.8 if real else 0.0, 1, 30), rng6.normal(0, 1, 30))[1]
                  for real in is_real])

def report(name, reject):
    tp, fp = (reject & is_real).sum(), (reject & ~is_real).sum()
    print(f"{name:<12} rejections={reject.sum():>4}  true={tp:>3}  false={fp:>3}  "
          f"false share={fp / max(reject.sum(), 1):.3f}")

report("raw p<=.05", pvals <= 0.05)
report("Bonferroni", bonferroni(pvals))
report("BH (FDR .05)", benjamini_hochberg(pvals)[0])
```

Expected output:

```text
raw p<=.05   rejections= 137  true= 91  false= 46  false share=0.336
Bonferroni   rejections=  20  true= 20  false=  0  false share=0.000
BH (FDR .05) rejections=  58  true= 55  false=  3  false share=0.052
```

Unadjusted testing finds 91 of the 100 real effects, but a third of its "discoveries" are false: 5% of 900 nulls is about 45 false positives. Bonferroni makes no false claims and finds only 20 real effects. BH finds 55 while keeping the false share near its 5% target. (The FDR is an expected share, so one run can land a little above or below 0.05.)

Holm in code (module [`multiple_testing.py`](src/multiple_testing.py)): a five-p-value example where it beats Bonferroni, then the same 1,000 features as above.

```python
from scipy import stats
from multiple_testing import holm

small_p = np.array([0.001, 0.011, 0.012, 0.04, 0.2])
print("Bonferroni:", bonferroni(small_p), " Holm:", holm(small_p))
report("Holm", holm(pvals))
rng_h = np.random.default_rng(0)
never_fewer = all(holm(pv).sum() >= bonferroni(pv).sum() for pv in rng_h.uniform(0, 0.1, size=(50, 40)))
print("Holm rejects at least what Bonferroni rejects on 50 random p-vectors:", never_fewer)
```

Expected output:

```text
Bonferroni: [ True False False False False]  Holm: [ True  True  True False False]
Holm         rejections=  20  true= 20  false=  0  false share=0.000
Holm rejects at least what Bonferroni rejects on 50 random p-vectors: True
```

With five p-values the Bonferroni cut-off is 0.01, so only 0.001 passes. Holm's cut-offs are 0.01, 0.0125, 0.0167, 0.025, 0.05: three p-values pass and the fourth (0.04) stops the procedure. On the 1,000 features Holm finds the same 20 as Bonferroni; its gain is largest when several effects are strong.

Now Scheffé. Four groups of 12, three with true mean 0 and one that is truly 1.2 higher. The contrast "group 4 against the average of the others" is the one we would pick after looking at the means, so its plain t-test is not valid.

```python
from multiple_testing import scheffe_contrast_test, scheffe_critical, tukey_critical

print(f"critical |t|, 4 groups, 48 observations: plain t {stats.t.ppf(0.975, 44):.3f}, "
      f"Tukey (pairs) {tukey_critical(4, 48):.3f}, Scheffe (all contrasts) {scheffe_critical(4, 48):.3f}")

rng_s = np.random.default_rng(5)
groups_s = [rng_s.normal(mu, 1, 12) for mu in (0, 0, 0, 1.2)]
t_s, p_scheffe = scheffe_contrast_test(groups_s, [-1 / 3, -1 / 3, -1 / 3, 1])
print(f"contrast best-vs-rest: t = {t_s:.2f}, plain p = {2 * stats.t.sf(abs(t_s), 44):.4f}, Scheffe p = {p_scheffe:.4f}")

# all four means equal; pick the contrast "winner vs the rest" after seeing the data
fa_plain = fa_scheffe = 0
for _ in range(2000):
    g = [rng_s.normal(0, 1, 12) for _ in range(4)]
    win = int(np.argmax([x.mean() for x in g]))
    w = [-1 / 3] * 4
    w[win] = 1.0
    t0, p0 = scheffe_contrast_test(g, w)
    fa_plain += 2 * stats.t.sf(abs(t0), 44) < 0.05
    fa_scheffe += p0 < 0.05
print(f"false-alarm rate with no real difference: plain {fa_plain / 2000:.3f}, Scheffe {fa_scheffe / 2000:.3f}")
```

Expected output:

```text
critical |t|, 4 groups, 48 observations: plain t 2.015, Tukey (pairs) 2.670, Scheffe (all contrasts) 2.907
contrast best-vs-rest: t = 3.16, plain p = 0.0029, Scheffe p = 0.0281
false-alarm rate with no real difference: plain 0.099, Scheffe 0.011
```

Choosing the contrast after the fact makes the plain test reject far too often; Scheffé stays at or below 5%. Its critical value is larger than Tukey's because it guards against every contrast, not only the six pairwise differences. Use Tukey when pairwise differences are all you will report, and Scheffé when you cannot say in advance which comparisons you will make.

### Step 7: power and sample size

```python
from hypothesis_tests import power_two_sample, sample_size_two_sample, simulated_power

print("n per group for d=0.5, 80% power:", sample_size_two_sample(0.5))
print("n per group for d=0.25, 80% power:", sample_size_two_sample(0.25))
for n in [20, 64, 150]:
    print(f"d=0.5, n={n:>3}: formula power {power_two_sample(0.5, n):.3f}, "
          f"simulated {simulated_power(0.5, n):.3f}")
```

Expected output:

```text
n per group for d=0.5, 80% power: 63
n per group for d=0.25, 80% power: 252
d=0.5, n= 20: formula power 0.353, simulated 0.324
d=0.5, n= 64: formula power 0.807, simulated 0.800
d=0.5, n=150: formula power 0.991, simulated 0.990
```

The normal formula slightly overstates power at small n because it ignores the t distribution's heavier tails. With 20 users per group, a medium effect is detected only about one time in three.



### Step 8: exhaustive and bootstrap permutation tests

Random shuffling estimates a p-value by Monte Carlo. When the groups are small, you can skip the randomness and list every relabeling. Split 10 pooled values into a group of 5 and a group of 5: there are C(10, 5) = 252 ways. Compute the difference in means for each; the **exact permutation p-value** is the share of those 252 differences at least as extreme as the observed one. It has no Monte Carlo error, and it keeps the false-positive rate at or below α for any data, because under H₀ every relabeling is equally likely. (Since the p-value takes only the discrete values k/252, the achievable level is a little under α, never over.) The number of relabelings explodes (C(40, 20) is about 1.4 × 10¹¹), which is why larger groups use random shuffles, a random sample of that same list; as B grows they converge to the exact answer.

The **bootstrap variant** differs in what it imagines. Shuffling re-deals the same 10 values and so models only the *random assignment* of subjects to groups. The pooled bootstrap draws both groups *with replacement* from the pooled values, which also models sampling subjects from a population in which the groups do not differ. It is not restricted to the 10 observed splits and can repeat a value, so its p-value is close to the shuffle p-value but not equal to it.

```python
from scipy import stats

from exact_permutation import (bootstrap_permutation_test, exact_permutation_null,
                               exact_permutation_test, n_relabelings)
from hypothesis_tests import permutation_test as shuffle_test

tiny_a = np.array([8.1, 9.4, 7.7, 10.2, 9.9])
tiny_b = np.array([6.9, 7.5, 8.0, 6.1, 7.2])
diff_obs, p_exact = exact_permutation_test(tiny_a, tiny_b)
null_diffs = exact_permutation_null(tiny_a, tiny_b)
print(f"relabelings: {n_relabelings(5, 5)} (enumerated {null_diffs.size}); observed difference {diff_obs:.2f}")
print(f"relabelings at least as extreme: {int(np.sum(np.abs(null_diffs) >= abs(diff_obs) - 1e-12))};  exact p = {p_exact:.4f}")
for n_shuf in (100, 1000, 20_000):
    print(f"random shuffles B = {n_shuf:>6}: p = {shuffle_test(tiny_a, tiny_b, n_perm=n_shuf)[1]:.4f}")
print(f"pooled bootstrap, B = 20000: p = {bootstrap_permutation_test(tiny_a, tiny_b, 20_000, seed=1)[1]:.4f}")

ref = stats.permutation_test((tiny_a, tiny_b), lambda u, v: u.mean() - v.mean(), permutation_type="independent",
                             n_resamples=np.inf, alternative="two-sided")
print(f"scipy permutation_test(n_resamples=inf): p = {ref.pvalue:.4f}")

rng_x = np.random.default_rng(0)
null_p = np.array([exact_permutation_test(rng_x.normal(size=5), rng_x.normal(size=5))[1] for _ in range(1000)])
attained = np.sum(np.arange(1, 253) / 252 <= 0.05) / 252
print(f"largest attainable level <= 0.05: {int(np.floor(0.05 * 252))}/252 = {attained:.4f}")
print(f"under H0, simulated share of exact p <= 0.05: {np.mean(null_p <= 0.05):.3f} (SE about 0.007)")
```

Expected output:

```text
relabelings: 252 (enumerated 252); observed difference 1.92
relabelings at least as extreme: 4;  exact p = 0.0159
random shuffles B =    100: p = 0.0297
random shuffles B =   1000: p = 0.0150
random shuffles B =  20000: p = 0.0154
pooled bootstrap, B = 20000: p = 0.0164
scipy permutation_test(n_resamples=inf): p = 0.0159
largest attainable level <= 0.05: 12/252 = 0.0476
under H0, simulated share of exact p <= 0.05: 0.054 (SE about 0.007)
```

The exact p of 0.0159 is 4 of 252 splits. The shuffle p wobbles at B = 100 and settles near it by B = 20,000, and `scipy.stats.permutation_test` with `n_resamples=np.inf` reproduces the exact value. The last two lines show the level control: at most 12 of the 252 relabelings can be called significant at α = 0.05, an attained level of 4.76%, and the simulated rejection rate agrees within its simulation error.

### Step 9: estimating the FDR by resampling

BH assumes the p-values behave as the theory says: normal data, enough observations, independent tests. With 10 observations per group and heavy tails that is doubtful, and there is a way not to rely on it. Permute the group labels, which makes every null hypothesis true while keeping the data's real distribution and its correlations between features, and recompute all m test statistics. Doing this B times gives m·B statistics from the null world.

For a threshold c, the expected number of false rejections is about V̂(c) = #{|T*| ≥ c}/B, counted over the pooled null statistics, and the number of actual rejections is R(c) = #{|T| ≥ c}. The estimated FDR is

```text
FDR̂(c) = V̂(c) / R(c)
```

and the procedure picks the smallest c whose FDR̂ is at most the target q, which rejects as many hypotheses as that budget allows. It slightly overstates the FDR because it treats all m hypotheses as null in the permutation world, so it is on the conservative side. The function is `resampling_fdr` in the same module. 100 features, 10 observations per group, 20 features with a real shift of 1.5, B = 200 permutations, target q = 0.1.

```python
from multiple_testing import permutation_null_stats, resampling_fdr, two_sample_t_stats


def one_experiment(seed, df=None, shift=1.5, m=100, n=10, m_real=20, q=0.1, B=200):
    rng_e = np.random.default_rng(seed)
    Xe = rng_e.normal(size=(2 * n, m)) if df is None else rng_e.standard_t(df, size=(2 * n, m))
    lab = np.arange(2 * n) < n
    real = np.arange(m) < m_real
    Xe[:n][:, real] += shift
    T = two_sample_t_stats(Xe, lab)
    c, rej, grid, fdr_hat = resampling_fdr(T, permutation_null_stats(Xe, lab, B, seed), q)
    bh = benjamini_hochberg(2 * stats.t.sf(np.abs(T), 2 * n - 2), q)[0]
    return rej, bh, real, c, grid, fdr_hat


rej0, bh0, real0, c0, grid0, fdr0 = one_experiment(0)
print(f"threshold c = {c0:.2f}: resampling rejects {rej0.sum()} ({(rej0 & ~real0).sum()} false), "
      f"BH rejects {bh0.sum()} ({(bh0 & ~real0).sum()} false)")
print("FDR-hat at |T| >= 1.5, 2.5, 3.5, 4.5:", [round(float(fdr0[np.searchsorted(grid0, c)]), 3) for c in (1.5, 2.5, 3.5, 4.5)])

for label, df_t in [("normal data", None), ("t(5) data", 5)]:
    runs = [one_experiment(s, df=df_t, shift=1.5 if df_t is None else 2.0) for s in range(50)]
    fdp = lambda k: np.mean([(r[k] & ~r[2]).sum() / max(r[k].sum(), 1) for r in runs])
    print(f"{label}: mean rejections resampling {np.mean([r[0].sum() for r in runs]):.1f}, "
          f"BH {np.mean([r[1].sum() for r in runs]):.1f}; realized false share resampling {fdp(0):.3f}, BH {fdp(1):.3f}")
```

Expected output:

```text
threshold c = 2.79: resampling rejects 16 (1 false), BH rejects 16 (1 false)
FDR-hat at |T| >= 1.5, 2.5, 3.5, 4.5: [0.453, 0.122, 0.029, 0.011]
normal data: mean rejections resampling 16.9, BH 17.0; realized false share resampling 0.069, BH 0.070
t(5) data: mean rejections resampling 17.8, BH 17.3; realized false share resampling 0.077, BH 0.066
```

The two procedures reject nearly the same number of features and both keep the realized false share (averaged over 50 simulated studies) at or below the target 0.1; with 80% of the features null, a procedure that spends the whole FDR budget would sit near 0.08. The t(5) rows use heavier tails and a shift of 2.0 for the real features. The estimated FDR falls as the threshold rises, so asking for a smaller q simply moves c up. The practical value of the resampling estimate is that it does not need the t distribution to be right: it uses the data's own null world. Prefer it when n is small, the data are far from normal or the features are correlated (a gene-expression study is the usual example), and keep BH when you trust the theory and want the shortcut.

## Use it

SciPy and statsmodels implement all of this. Our numbers should match.

```python
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower

print("ttest_ind Welch:", np.round(stats.ttest_ind(new, old, equal_var=False), 4))
rel = stats.ttest_rel(after, before)
print(f"ttest_rel:       t={rel.statistic:.2f}, p={rel.pvalue:.6f}")
chi = stats.chi2_contingency(table, correction=False)
print(f"chi2_contingency: chi2={chi.statistic:.3f}, df={chi.dof}, p={chi.pvalue:.4f}")

perm = stats.permutation_test((new, old), lambda a, b: a.mean() - b.mean(), permutation_type="independent",
                              n_resamples=10_000, alternative="two-sided", rng=np.random.default_rng(0))
print(f"scipy permutation_test p = {perm.pvalue:.4f}")

for method, ours in [("bonferroni", bonferroni(pvals)), ("fdr_bh", benjamini_hochberg(pvals)[0])]:
    sm_reject = multipletests(pvals, alpha=0.05, method=method)[0]
    print(f"{method}: statsmodels agrees with ours:", bool((sm_reject == ours).all()))
print("adjusted p-values agree:",
      np.allclose(multipletests(pvals, method="fdr_bh")[1], benjamini_hochberg(pvals)[1]))

print("statsmodels n per group (exact t):", round(TTestIndPower().solve_power(effect_size=0.5, power=0.8, alpha=0.05), 2))
```

Expected output:

```text
ttest_ind Welch: [2.0201 0.06  ]
ttest_rel:       t=-6.96, p=0.000007
chi2_contingency: chi2=9.729, df=2, p=0.0077
scipy permutation_test p = 0.0502
bonferroni: statsmodels agrees with ours: True
fdr_bh: statsmodels agrees with ours: True
adjusted p-values agree: True
statsmodels n per group (exact t): 63.77
```

SciPy's permutation p (0.050) is a little higher than ours (0.048) for two reasons: its shuffles are different random draws, and its two-sided p-value is defined as twice the smaller one-sided tail, while ours counts |difference| ≥ |observed|. Both are valid; they agree when the null distribution is symmetric and B is large. `chi2_contingency` applies Yates' continuity correction by default for 2 × 2 tables; we passed `correction=False` to match the plain formula (for a 3 × 2 table it has no effect anyway). statsmodels' exact t-based answer, 63.77, rounds up to 64 per group.

## Common mistakes

- **Reading p as P(H₀ is true).** p = 0.03 does not mean a 3% chance the null is true or a 97% chance the effect is real. It is the probability of data this extreme if H₀ were true.
- **"Not significant" read as "no effect".** A large p-value from a small experiment usually means the experiment could not tell, not that the effect is zero. Report a confidence interval for the effect. The Welch 95% interval for Step 1's difference is about −0.3 to 11.7 minutes: it includes zero and also gains of nearly 12 minutes.
- **Significance read as importance.** With a million users, a 0.01% change in conversion can give p < 0.001. Report the effect size and its interval, and decide whether that size matters.
- **p-hacking.** Trying many analyses (subgroups, metrics, outlier rules, stopping times) and reporting the one that worked inflates false positives exactly like Step 6. Fix the analysis in advance, or correct for everything you tried. Checking an A/B test every day and stopping at the first p < 0.05 is the same mistake; it needs sequential methods ([5.6](../../05-data-science/06-experiments-and-ab-testing/README.md)).
- **Unpaired tests on paired data, or ignoring dependence.** Step 3 showed the power loss from ignoring pairing. The opposite error, treating repeated measurements of one user as independent, makes p-values far too small.

## Summary

- A p-value is P(statistic at least as extreme as observed | H₀). Under a true null it is uniform on [0, 1], so rejecting at p ≤ α gives false-positive rate α.
- It is not P(H₀ | data), not the effect size and not, alone, a measure of evidence (ASA statement, 2016).
- t-tests: one-sample, paired (one-sample on differences), Welch (default for two groups). Chi-square: Σ(O − E)²/E with df (r − 1)(c − 1). Permutation: shuffle labels, p = (b + 1)/(B + 1).
- Many tests: Bonferroni (p ≤ α/m) controls the chance of any false positive; Benjamini–Hochberg controls the expected share of false discoveries and keeps far more power.
- Power depends on effect size, n, α; n per group ≈ 2(z₁₋α/₂ + z_power)²/d², about 64 for d = 0.5 at 80% power.
- For small groups enumerate all C(n, k) relabelings for an exact p-value (never above α, no Monte Carlo error); random shuffles approximate it. The pooled-bootstrap variant resamples both groups with replacement, so it also models the sampling of subjects.
- Holm's step-down (p₍ⱼ₎ ≤ α/(m − j + 1)) controls the FWER under any dependence and rejects at least what Bonferroni rejects; Scheffé's rule (t² > (k − 1)F_{k−1,n−k,α}) protects contrasts chosen after seeing the data and is more conservative than Tukey for pairwise ones.
- A permutation estimate of the FDR, FDR̂(c) = [#{|T*| ≥ c}/B]/#{|T| ≥ c}, needs no distributional theory and is preferable when n is small, the data are heavy-tailed or the tests are dependent; it is conservative because it treats every hypothesis as null.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Wasserstein, R. L., Lazar, N. A. (2016). The ASA statement on p-values: context, process, and purpose. *The American Statistician*, 70(2), 129–133. https://doi.org/10.1080/00031305.2016.1154108
- Pearson, K. (1900). On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling. *Philosophical Magazine*, Series 5, 50(302), 157–175. https://doi.org/10.1080/14786440009463897
- Neyman, J., Pearson, E. S. (1933). On the problem of the most efficient tests of statistical hypotheses. *Philosophical Transactions of the Royal Society A*, 231, 289–337. https://doi.org/10.1098/rsta.1933.0009
- Fisher, R. A. (1935). *The Design of Experiments*. Oliver & Boyd, Edinburgh.
- Benjamini, Y., Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Welch, B. L. (1947). The generalization of "Student's" problem when several different population variances are involved. *Biometrika*, 34(1–2), 28–35. https://doi.org/10.1093/biomet/34.1-2.28
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*, 1st ed. O'Reilly. Chapter 3, "Statistical Experiments and Significance Testing" (permutation tests, t-tests, multiple testing, chi-square test, power and sample size).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Chapter 13, "Multiple Testing". https://www.statlearning.com
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 3, section "Exhaustive and Bootstrap Permutation Test".
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 13.3 (Holm and Tukey), 13.4 (the false discovery rate), 13.5 (resampling approaches to the p-value and the FDR) and 13.6 (the Scheffé idea of paying for every contrast). https://www.statlearning.com
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Scheffé, H. (1953). A method for judging all contrasts in the analysis of variance. *Biometrika*, 40(1–2), 87–110. https://doi.org/10.1093/biomet/40.1-2.87
