# 3.13 Bayesian inference

> Track: **Core** · Time: ~75 min · Prerequisites: [3.2 Conditional probability and Bayes' rule](../02-conditional-probability-and-bayes/README.md), [3.9 Estimation: MLE and MAP](../09-mle-and-map/README.md), [3.10 Confidence intervals](../10-confidence-intervals/README.md)
>
> You will be able to: update a Beta prior with binomial data by hand, approximate any one- or two-parameter posterior on a grid, report credible intervals and the probability that one variant beats another, and explain how a credible interval differs from a confidence interval.

**Origin.** Thomas Bayes' essay, published after his death by Richard Price in 1763, solved exactly the problem of this chapter: given k successes in n trials and a uniform prior on the success probability, find the probability that it lies in a given range ([Bayes 1763](#references)). Pierre-Simon Laplace independently developed the same reasoning, more generally, from 1774 onward.

## Why this matters

A product manager does not want "we reject H₀ at the 5% level". She wants "there is a 92% chance the new checkout is better, and if it is, the gain is probably between 0.5 and 3 points". Bayesian inference answers questions in that form, because it treats the unknown parameter as uncertain and gives a full probability distribution for it. It also handles small samples gracefully by combining data with prior knowledge, which is why it appears in A/B testing platforms, in Bayesian optimization of hyperparameters, in probabilistic models such as VAEs, and in the uncertainty estimates of [3.9](../09-mle-and-map/README.md)'s MAP, which kept only the peak of the posterior.

## Intuition

A new onboarding flow converts 7 of its first 20 users. Across past flows, conversion has been around 20%, rarely above 40%.

Before the data you hold a belief about the conversion rate p: a curve over [0, 1] with most of its weight near 0.2. Each user is evidence. Values of p under which "7 of 20" is likely gain weight; values under which it is unlikely lose weight. Formally, multiply the prior curve by the likelihood curve at every p and rescale so the area is 1. The result, the **posterior**, sits between the prior's 0.2 and the data's 0.35, closer to whichever is more informative.

With 2,000 users instead of 20, the likelihood becomes a narrow spike that overwhelms any reasonable prior. With 2 users, the prior dominates. That is the right behaviour, and it falls straight out of Bayes' rule.

## The idea, precisely

**Bayes' rule for parameters.** For parameter θ and data D,

```text
p(θ | D) = p(D | θ) · p(θ) / p(D)        posterior = likelihood × prior / evidence
p(D)     = ∫ p(D | θ) p(θ) dθ            makes the posterior integrate to 1
```

Since p(D) does not depend on θ, we often write p(θ | D) ∝ p(D | θ) p(θ) and normalize at the end.

**Beta-Binomial conjugacy.** Take a Beta(a, b) prior, density ∝ pᵃ⁻¹(1 − p)ᵇ⁻¹, and k successes in n independent trials, likelihood ∝ pᵏ(1 − p)ⁿ⁻ᵏ. Multiply:

```text
posterior ∝ pᵏ(1 − p)ⁿ⁻ᵏ · pᵃ⁻¹(1 − p)ᵇ⁻¹ = p^(a+k−1) (1 − p)^(b+n−k−1)
         ⇒  p | D ~ Beta(a + k, b + n − k)
```

The posterior has the same family as the prior; that is what **conjugate** means. Updating is just adding counts: a counts successes, b counts failures, and the prior acts as a + b imaginary earlier trials. The posterior summaries:

```text
mean = (a + k) / (a + b + n)
     = w · (a/(a + b)) + (1 − w) · (k/n),    w = (a + b)/(a + b + n)
mode = (a + k − 1) / (a + b + n − 2)          (the MAP estimate of 3.9)
```

The posterior mean is a weighted average of the prior mean and the MLE, with the weight on the prior shrinking as n grows.

Two more properties are worth checking in code. **Order does not matter**: updating one user at a time gives the same posterior as updating on all 20 at once. And the **posterior predictive** probability that the next user converts is ∫ p · p(p | D) dp, which is the posterior mean (a + k)/(a + b + n). With a = b = 1 this is Laplace's rule of succession, (k + 1)/(n + 2).

**Credible intervals.** A 95% **credible interval** is any interval holding 95% of posterior probability. The **equal-tailed** interval cuts 2.5% from each side; the **highest posterior density (HPD)** interval is the narrowest one. For any credible interval, equal-tailed or HPD (and only for credible intervals, not confidence intervals), the sentence "given the model, the prior and the data, there is a 95% probability that p lies in this interval" is correct. Compare the confidence interval of [3.10](../10-confidence-intervals/README.md), whose 95% is a property of the procedure over repeated samples. The two often give similar numbers; they answer different questions.

**Grid approximation.** Conjugate pairs are rare. For one or two parameters there is a method that always works: evaluate log-prior + log-likelihood on a fine grid of θ values, exponentiate (after subtracting the maximum, to avoid underflow), and divide by the sum. The normalized weights approximate the posterior, and any summary (mean, quantiles, probabilities) is a weighted sum. The cost grows as (points per axis)^(number of parameters), so beyond two or three parameters one uses sampling methods such as Markov chain Monte Carlo (MCMC); the idea is the same.

**A classic agreement.** For normal data with unknown μ and σ and the prior p(μ, σ) ∝ 1/σ, the marginal posterior of μ is exactly a t distribution with n − 1 degrees of freedom centred at x̄ with scale s/√n ([Gelman et al. 2013](#references), Section 3.2). Its equal-tailed credible interval is numerically the same as the t confidence interval. We will reproduce this on a grid.

### Comparing models: evidence, Bayes factors and Occam's razor

So far one model was fixed and we inferred its parameter. Bayes' rule also compares **models**. Give each model Mₖ a prior probability p(Mₖ); then

```text
p(Mₖ | D) ∝ p(D | Mₖ) p(Mₖ),        p(D | Mₖ) = ∫ p(D | θ, Mₖ) p(θ | Mₖ) dθ.
```

The integral is the **evidence** (or marginal likelihood) of the model: the probability the model, averaged over its own prior, assigned to the data actually seen. The ratio of two evidences is the **Bayes factor** BF₁₀ = p(D | M₁)/p(D | M₀), and it converts prior odds into posterior odds: posterior odds = BF₁₀ × prior odds. Conventional verbal scales ("3 to 10 is substantial, above 100 is decisive") exist, but they are conventions, not laws; always report the number.

The evidence builds in an **automatic Occam's razor**. A flexible model spreads its prior probability over many possible datasets, so it gives each one a small probability; a rigid model concentrates probability on few datasets. When the data fall where the rigid model put its bet, the rigid model wins even though the flexible model can fit the data at least as well at its best parameter. Nothing penalizes complexity by hand: probabilities must sum to one, and that is enough.

**The Jeffreys–Lindley paradox.** Compare a point null (p = 1/2) with an alternative that puts a prior on p. As the alternative's prior widens it spends more mass on values the data rule out, so its evidence falls and the Bayes factor swings toward the null, even with a fixed p-value just under 0.05. A frequentist test rejects; the Bayesian comparison, with a vague enough prior, favors the null. The lesson is that Bayes factors are sensitive to priors in a way posteriors are not: a prior that is harmless for estimating p can decide a model comparison.

**Approximating the evidence.** The integral is rarely closed form. The **Laplace approximation** replaces the log of the integrand by its second-order Taylor expansion at the posterior mode θ̂ (the idea of [2.13](../../02-math-foundations/13-taylor-series-and-approximation/README.md)), which turns the integrand into a Gaussian that integrates in closed form:

```text
log p(D) ≈ log p(D | θ̂) + log p(θ̂) + (d/2) log(2π) − ½ log |H|,      H = −∇² log [p(D | θ) p(θ)] at θ̂.
```

For N observations, H grows like N, so the last term grows like (d/2) log N. Keeping only the terms that grow with N gives the **Bayesian information criterion**: −2 log p(D) ≈ BIC = −2 log L̂ + d log N. Its sibling, the Akaike criterion AIC = −2 log L̂ + 2d, estimates out-of-sample predictive loss instead of the evidence and penalizes complexity by 2 per parameter regardless of N; BIC penalizes more as N grows.

## Build it

The functions live in [`src/bayesian_inference.py`](src/bayesian_inference.py).

### Step 1: update by adding counts

Prior Beta(2, 8): mean 0.2, worth 10 imaginary users. Data: 7 conversions in 20.

```python
import numpy as np
from bayesian_inference import beta_binomial_update, beta_summary

a0, b0 = 2, 8
a1, b1 = beta_binomial_update(a0, b0, k=7, n=20)
print(f"posterior Beta({a1}, {b1})")
for name, (a, b) in [("prior", (a0, b0)), ("posterior", (a1, b1))]:
    s = beta_summary(a, b)
    print(f"{name:>9}: mean {s['mean']:.3f}, mode {s['mode']:.3f}, sd {s['sd']:.3f}, "
          f"95% interval [{s['interval'][0]:.3f}, {s['interval'][1]:.3f}]")
print(f"MLE 7/20 = {7 / 20}")
```

Expected output:

```text
posterior Beta(9, 21)
    prior: mean 0.200, mode 0.125, sd 0.121, 95% interval [0.028, 0.482]
posterior: mean 0.300, mode 0.286, sd 0.082, 95% interval [0.153, 0.472]
MLE 7/20 = 0.35
```

The posterior mean 0.300 equals (10/30)·0.2 + (20/30)·0.35: the prior is worth 10 users and the data 20.

### Step 2: one user at a time gives the same answer

```python
users = np.array([0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0])   # 7 ones
a, b = a0, b0
for converted in users:
    a, b = beta_binomial_update(a, b, int(converted), 1)
print("sequential:", (a, b), " batch:", (a1, b1))
```

Expected output:

```text
sequential: (9, 21)  batch: (9, 21)
```

Yesterday's posterior is today's prior. That makes Bayesian updating natural for streaming data.

### Step 3: how much does the prior matter?

```python
for label, (a, b) in [("flat Beta(1,1)", (1, 1)), ("Beta(2,8)", (2, 8)), ("strong Beta(20,80)", (20, 80))]:
    for k, n in [(7, 20), (700, 2000)]:
        s = beta_summary(*beta_binomial_update(a, b, k, n))
        lo, hi = s["interval"]
        print(f"{label:>19}, {k:>3}/{n:<4}: mean {s['mean']:.3f}, 95% [{lo:.3f}, {hi:.3f}]")
```

Expected output:

```text
     flat Beta(1,1),   7/20  : mean 0.364, 95% [0.181, 0.570]
     flat Beta(1,1), 700/2000: mean 0.350, 95% [0.329, 0.371]
          Beta(2,8),   7/20  : mean 0.300, 95% [0.153, 0.472]
          Beta(2,8), 700/2000: mean 0.349, 95% [0.329, 0.370]
 strong Beta(20,80),   7/20  : mean 0.225, 95% [0.155, 0.304]
 strong Beta(20,80), 700/2000: mean 0.343, 95% [0.323, 0.363]
```

With 20 users the prior shapes the answer; with 2,000 the three priors nearly agree. When the prior matters, say so and show the sensitivity, as here.

### Step 4: grid approximation, checked against the exact answer

```python
from scipy import stats
from bayesian_inference import equal_tailed_interval, grid_mean, grid_posterior

grid = np.linspace(0.0005, 0.9995, 1000)
post = grid_posterior(grid,
                      log_prior=lambda p: stats.beta.logpdf(p, a0, b0),
                      log_likelihood=lambda p: stats.binom.logpmf(7, 20, p))
lo, hi = equal_tailed_interval(grid, post)
print(f"grid:  mean {grid_mean(grid, post):.3f}, 95% [{lo:.3f}, {hi:.3f}]")
print(f"exact: mean {a1 / (a1 + b1):.3f}, 95% {np.round(stats.beta.interval(0.95, a1, b1), 3)}")
```

Expected output:

```text
grid:  mean 0.300, 95% [0.152, 0.473]
exact: mean 0.300, 95% [0.153 0.472]
```

Now a prior with no conjugate shortcut. A skeptical analyst says: "half my belief is that this flow is no different from the old ones (Beta(20, 80), tightly around 0.2); the other half is that I know nothing (uniform)." That mixture prior takes one line on a grid.

```python
mixture = lambda p: np.log(0.5 * stats.beta.pdf(p, 20, 80) + 0.5 * stats.beta.pdf(p, 1, 1))
post_mix = grid_posterior(grid, mixture, lambda p: stats.binom.logpmf(7, 20, p))
lo, hi = equal_tailed_interval(grid, post_mix)
print(f"mixture prior: mean {grid_mean(grid, post_mix):.3f}, 95% [{lo:.3f}, {hi:.3f}]")
print(f"P(p > 0.25 | data) = {post_mix[grid > 0.25].sum():.3f}")
```

Expected output:

```text
mixture prior: mean 0.286, 95% [0.160, 0.529]
P(p > 0.25 | data) = 0.524
```

### Step 5: two parameters on a grid, and the t-interval reappears

Twelve measurements, unknown mean μ and standard deviation σ, prior p(μ, σ) ∝ 1/σ.

```python
rng = np.random.default_rng(3)
x = rng.normal(10.0, 2.0, size=12)
mus = np.linspace(5, 15, 801)
sigmas = np.linspace(0.3, 8, 800)
M, S = np.meshgrid(mus, sigmas, indexing="ij")
log_post = -np.log(S) + stats.norm.logpdf(x[:, None, None], M, S).sum(axis=0)
post2 = np.exp(log_post - log_post.max())
post2 /= post2.sum()
post_mu = post2.sum(axis=1)                       # marginalize over sigma
lo, hi = equal_tailed_interval(mus, post_mu)
print(f"grid credible interval for mu: [{lo:.2f}, {hi:.2f}]")
t_ci = stats.t.interval(0.95, df=x.size - 1, loc=x.mean(), scale=stats.sem(x))
print("t confidence interval:        ", np.round(t_ci, 2))
```

Expected output:

```text
grid credible interval for mu: [7.79, 11.79]
t confidence interval:         [ 7.78 11.8 ]
```

Marginalizing (summing the 2-D grid over σ) is how a Bayesian handles a nuisance parameter. With this particular prior the result coincides with the frequentist t-interval, up to grid resolution.

### Step 6: an A/B test, the Bayesian way

Variant A: 120 conversions out of 1,000. Variant B: 145 out of 1,000. Flat priors.

```python
from bayesian_inference import hpd_interval, prob_b_beats_a

post_a = beta_binomial_update(1, 1, 120, 1000)
post_b = beta_binomial_update(1, 1, 145, 1000)
print(f"P(B > A) = {prob_b_beats_a(post_a, post_b):.3f}")

r = np.random.default_rng(0)
lift = r.beta(*post_b, 200_000) - r.beta(*post_a, 200_000)
print(f"lift B - A: mean {lift.mean():.4f}, 95% HPD {np.round(hpd_interval(lift), 4)}")
print(f"P(lift > 1 point) = {(lift > 0.01).mean():.3f}")
```

Expected output:

```text
P(B > A) = 0.951
lift B - A: mean 0.0250, 95% HPD [-0.0053  0.0542]
P(lift > 1 point) = 0.840
```

These are the statements a decision maker can use directly. They still depend on the model (independent users, a stable conversion rate) and on the priors, and peeking at them daily has its own pitfalls.

### Step 7: model evidence for a coin

Is a coin fair (M₀: p = 1/2), or does it have an unknown bias with a flat Beta(1, 1) prior (M₁)? For a fixed sequence with k heads in n flips the evidences are n log(1/2) and log B(1 + k, 1 + n − k) − log B(1, 1), where B is the Beta function.

```python
from bayesian_inference import bayes_factor, log_evidence_beta, log_evidence_fair, posterior_model_probs

for k, n in [(10, 20), (13, 20), (17, 20)]:
    l1, l0 = log_evidence_beta(1, 1, k, n), log_evidence_fair(k, n)
    probs = posterior_model_probs([l0, l1])
    print(f"k = {k:2d}, n = {n}: BF(biased vs fair) = {bayes_factor(l1, l0):7.3f}   P(fair | D) = {probs[0]:.3f}   P(biased | D) = {probs[1]:.3f}")
```

Expected output:

```text
k = 10, n = 20: BF(biased vs fair) =   0.270   P(fair | D) = 0.787   P(biased | D) = 0.213
k = 13, n = 20: BF(biased vs fair) =   0.644   P(fair | D) = 0.608   P(biased | D) = 0.392
k = 17, n = 20: BF(biased vs fair) =  43.800   P(fair | D) = 0.022   P(biased | D) = 0.978
```

Ten heads in twenty flips is the fair coin's best case, and the flexible model loses: it would have been equally happy with any count, so it gave this one little probability. Seventeen heads flips the verdict. The posterior model probabilities sum to 1 by construction.

### Step 8: the Jeffreys–Lindley effect

5,100 heads in 10,000 flips has a two-sided p-value near 0.047 against a fair coin. Let the alternative be p ~ Uniform(0.5 − w, 0.5 + w) and widen the window w.

```python
from scipy import stats
from bayesian_inference import log_evidence_window

n, k = 10000, 5100
print("two-sided p-value of the exact binomial test:", round(float(2 * stats.binom.sf(k - 1, n, 0.5)), 4))
for w in [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.49]:
    bf = bayes_factor(log_evidence_window(k, n, w), log_evidence_fair(k, n))
    print(f"half-width w = {w:5.3f}: BF(alternative vs fair) = {bf:6.3f}")
```

Expected output:

```text
two-sided p-value of the exact binomial test: 0.0466
half-width w = 0.005: BF(alternative vs fair) =  1.457
half-width w = 0.010: BF(alternative vs fair) =  2.315
half-width w = 0.020: BF(alternative vs fair) =  2.262
half-width w = 0.050: BF(alternative vs fair) =  0.926
half-width w = 0.100: BF(alternative vs fair) =  0.463
half-width w = 0.250: BF(alternative vs fair) =  0.185
half-width w = 0.490: BF(alternative vs fair) =  0.094
```

The Bayes factor is largest when the half-width is near 0.01 to 0.02, the scale of the observed deviation of 0.01 from one half, and then collapses: from w = 0.05 on the fair coin is favored, even though the p-value, which does not depend on the alternative's prior, stays under 0.05 throughout. A window of 0.49 is nearly the flat prior of Step 7, for which the Bayes factor is 0.093, about 11 to 1 for the fair coin.

### Step 9: exact evidence versus Laplace and BIC

Take 60% heads at growing N with the flat prior, and compare the exact log-evidence with the Laplace approximation and with −BIC/2.

```python
from bayesian_inference import bic_log_evidence, laplace_log_evidence_bernoulli

print(f"{'N':>7} {'exact':>12} {'Laplace':>12} {'-BIC/2':>12} {'exact - BIC/2':>14}")
for n in [10, 100, 1000, 10000, 100000]:
    k = int(0.6 * n)
    ex, la, bi = log_evidence_beta(1, 1, k, n), laplace_log_evidence_bernoulli(k, n), bic_log_evidence(k, n)
    print(f"{n:7d} {ex:12.3f} {la:12.3f} {bi:12.3f} {ex - bi:14.3f}")
```

Expected output:

```text
      N        exact      Laplace       -BIC/2  exact - BIC/2
     10       -7.745       -7.676       -7.881          0.136
    100      -69.406      -69.398      -69.604          0.198
   1000     -676.261     -676.260     -676.466          0.205
  10000    -6734.517    -6734.516    -6734.722          0.205
 100000   -67306.718   -67306.718   -67306.923          0.205
```

The Laplace error shrinks to zero; the BIC error stops at a constant (the terms BIC drops do not grow with N), so BIC divided by N converges but BIC itself is only a consistent *comparison* tool when those constants are the same across models.

## Use it

SciPy has the Beta distribution and the Beta-Binomial predictive distribution built in.

```python
print("beta.interval:", np.round(stats.beta.interval(0.95, a1, b1), 3), " ours:", np.round(beta_summary(a1, b1)["interval"], 3))
print("beta.mean:", round(stats.beta.mean(a1, b1), 4), " std:", round(stats.beta.std(a1, b1), 4))

# Posterior predictive for the next 10 users: Beta-Binomial(10, a1, b1).
pred = stats.betabinom(10, a1, b1)
print("P(k conversions among next 10):", np.round(pred.pmf(np.arange(11)), 3))
print("expected conversions among next 10:", round(pred.mean(), 3), "= 10 *", round(a1 / (a1 + b1), 3))
```

Expected output:

```text
beta.interval: [0.153 0.472]  ours: [0.153 0.472]
beta.mean: 0.3  std: 0.0823
P(k conversions among next 10): [0.047 0.142 0.22  0.23  0.179 0.108 0.05  0.018 0.005 0.001 0.   ]
expected conversions among next 10: 3.0 = 10 * 0.3
```

The predictive distribution is wider than Binomial(10, 0.3) because it carries the remaining uncertainty about p. For models with many parameters, probabilistic programming libraries such as PyMC, Stan and NumPyro run MCMC on a model you write down; they are not in this book's requirements, so we stop at grids.

## Common mistakes

- **Calling a flat prior "no information".** Uniform on p is not uniform on log-odds or on p². A flat prior is a choice with consequences, and with little data those consequences show. Report sensitivity to the prior (Step 3).
- **Building the prior from the same data.** Looking at the data, then choosing a prior centred on it, counts the data twice and gives overconfident posteriors.
- **Reading a confidence interval as a credible interval, or the reverse.** "95% probability that p is in the interval" belongs to the credible interval, under the stated prior and model.
- **A grid that is too coarse or too narrow.** If posterior mass sits at the edge of the grid, the grid cut it off. Check that the posterior is near zero at both ends and that results do not change when you double the resolution.
- **Treating the posterior as the truth.** It is only as good as the likelihood. Independent-trials assumptions, unmodelled time trends and bots all break it just as they break a frequentist test.

## Summary

- Posterior ∝ likelihood × prior; normalize at the end.
- Beta(a, b) prior + k of n successes → Beta(a + k, b + n − k). Posterior mean is a weighted average of prior mean and k/n; the mode is the MAP.
- Updating sequentially or in one batch gives the same posterior; the posterior predictive for the next trial is the posterior mean.
- A credible interval holds a stated share of posterior probability and supports direct probability statements; a confidence interval is a statement about the procedure.
- Grid approximation works for any prior with one or two parameters; normalize after subtracting the max log-posterior. Marginalize nuisance parameters by summing.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kass, R. E., Raftery, A. E. (1995). Bayes factors. *Journal of the American Statistical Association*, 90(430), 773–795. https://doi.org/10.1080/01621459.1995.10476572
- Schwarz, G. (1978). Estimating the dimension of a model. *Annals of Statistics*, 6(2), 461–464. https://doi.org/10.1214/aos/1176344136
- MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning Algorithms*. Cambridge University Press. Chapter 28 (model comparison and Occam's razor). http://www.inference.org.uk/itila/
- Bayes, T. (1763). An essay towards solving a problem in the doctrine of chances. *Philosophical Transactions of the Royal Society of London*, 53, 370–418. https://doi.org/10.1098/rstl.1763.0053
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd ed. Chapman & Hall/CRC. Chapter 2 (single-parameter models, the binomial example) and Section 3.2 (normal data with a noninformative prior). http://www.stat.columbia.edu/~gelman/book/
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Sections 6.6.1 (conjugacy, Beta-Binomial example), 8.4.2 (Laplace approximation) and 8.6 (Bayesian model selection and Bayes factors). https://mml-book.github.io
- McElreath, R. (2020). *Statistical Rethinking*, 2nd ed. Chapman & Hall/CRC. Chapter 2 (grid approximation).
