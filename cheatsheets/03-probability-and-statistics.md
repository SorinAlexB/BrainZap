# Cheatsheet: Part 3, Probability and statistics

## Formulas (all symbols defined)
- **Probability rules**: P(Aᶜ) = 1 − P(A); P(A ∪ B) = P(A) + P(B) − P(A ∩ B); P(∪ Aᵢ) ≤ Σ P(Aᵢ). Monte Carlo standard error for a probability: √(p(1−p)/n).
- **Conditional and Bayes**: P(A | B) = P(A ∩ B)/P(B); total probability P(E) = Σ P(E | Hᵢ) P(Hᵢ); posterior = likelihood × prior / evidence; posterior odds = prior odds × likelihood ratio. Independence: P(A ∩ B) = P(A) P(B).
- **CDF** F(x) = P(X ≤ x); F′ = f (continuous X); P(a < X ≤ b) = F(b) − F(a). Inverse transform: F⁻¹(U) has CDF F for U ~ Uniform(0, 1).
- **Moments**: E[X] = Σ x p(x); Var[X] = E[X²] − μ²; Var[aX + b] = a² Var[X]; Cov[X, Y] = E[(X − μₓ)(Y − μ_y)]; Corr = Cov/(sd·sd) ∈ [−1, 1]; Σ = E[(x − μ)(x − μ)ᵀ], Cov[Ax + b] = AΣAᵀ. Sample variance divides by n − 1 (unbiased); the MLE divides by n.
- **Distributions**: binomial mean np, variance np(1 − p); Poisson mean = variance = λ; exponential mean 1/λ, memoryless; normal z = (x − μ)/σ, 68.3/95.4/99.7% within 1/2/3 σ, 95% within ±1.96σ.
- **Multivariate Gaussian**: N(x | μ, Σ) = (2π)^(−d/2) det(Σ)^(−1/2) exp(−½ Δ²), Δ² = (x − μ)ᵀΣ⁻¹(x − μ); sample with μ + Lz where Σ = LLᵀ and z ~ N(0, I); conditional mean μ_a + Σ_ab Σ_bb⁻¹(x_b − μ_b), covariance Σ_aa − Σ_ab Σ_bb⁻¹ Σ_ba.
- **LLN and CLT**: sd[X̄ₙ] = σ/√n; Markov P(X ≥ a) ≤ E[X]/a; Chebyshev P(|X − μ| ≥ kσ) ≤ 1/k²; CLT √n(X̄ₙ − μ)/σ → N(0, 1). Approximate 95% interval X̄ₙ ± 1.96·s/√n.
- **Intervals**: σ unknown, x̄ ± t₁₋α/₂, n−1 · s/√n; width ∝ 1/√n. Bootstrap: B resamples with replacement, each holds about 63.2% of distinct points.
- **MLE/MAP**: L(θ) = Π p(xᵢ | θ); Bernoulli p̂ = k/n; Beta(2, 2) prior gives (k + 1)/(n + 2); ridge is MAP with w ~ N(0, τ²I) and λ = σ²/τ² (sklearn `Ridge(alpha=λ)`, objective ‖y − Xw‖² + λ‖w‖²); Laplace prior gives the lasso.
- **Testing**: chi-square Σ(O − E)²/E, df (r − 1)(c − 1); permutation p = (b + 1)/(B + 1); n per group ≈ 2(z₁₋α/₂ + z_power)²/d² (about 64 for d = 0.5 at 80% power); Bonferroni p ≤ α/m.
- **Regression inference**: β̂ = (XᵀX)⁻¹Xᵀy, Cov(β̂) = σ²(XᵀX)⁻¹, σ̂² = RSS/(n − p); R² = 1 − RSS/TSS; VIF = 1/(1 − Rⱼ²).
- **Bayes with Beta**: Beta(a, b) prior + k of n successes → Beta(a + k, b + n − k).
- **Information**: H(p) = −Σ p log p; H(p, q) = −Σ p log q (p = data/target, q = model); KL(p‖q) = H(p, q) − H(p) ≥ 0; perplexity = exp(cross-entropy); I(X; Y) = H(X) − H(X | Y).
- **Causal**: ATE = E[Y(1) − Y(0)]; backdoor: P(y | do(t)) = Σ_z P(y | t, z) P(z); propensity e(x) = P(T = 1 | x).

## Use X when
- Two groups: Welch t-test (default); paired data: one-sample test on differences; counts: chi-square; unsure of the null distribution: permutation test.
- Many tests: Bonferroni controls any false positive; Benjamini–Hochberg controls the expected share of false discoveries and keeps far more power.
- Proportions: Wilson over Wald. Any statistic's SE: bootstrap (not for extremes such as the maximum; resample independent units).
- Randomization impossible: backdoor adjustment, IPW (needs no unmeasured confounding and positivity), or difference-in-differences (needs parallel trends).
- Heteroscedasticity: sandwich (HC) standard errors.

## Pitfalls
- A p-value is not P(H₀ | data), not the effect size. A density can exceed 1. Independent implies uncorrelated, not conversely.
- Base rates dominate: a 90%-sensitive, 91%-specific test at 1% prevalence gives P(sick | +) ≈ 9%.
- Never compute variance as E[X²] − E[X]² on raw floats; centre or use Welford.
- No finite variance (Cauchy, Pareto with α ≤ 2): the CLT or even the LLN fails. Sampling bias is fixed by neither more data nor the bootstrap.
- A confidence interval is a statement about the procedure; a credible interval is a posterior probability statement.
- Conditioning on a collider opens a path; Simpson's paradox: causal structure, not the data, says which comparison to use.
- Check SciPy's loc/scale conventions; PyTorch's cross-entropy takes logits; `kl_div` takes log q first.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [3.1](../book/03-probability-and-statistics/01-probability-basics/README.md) | Probability basics | Core |
| [3.2](../book/03-probability-and-statistics/02-conditional-probability-and-bayes/README.md) | Conditional probability and Bayes' rule | Core |
| [3.3](../book/03-probability-and-statistics/03-random-variables/README.md) | Random variables and distributions | Core |
| [3.4](../book/03-probability-and-statistics/04-expectation-variance-covariance/README.md) | Expectation, variance, covariance | Core |
| [3.5](../book/03-probability-and-statistics/05-common-distributions/README.md) | Common distributions | Core |
| [3.6](../book/03-probability-and-statistics/06-multivariate-gaussian/README.md) | The multivariate Gaussian | Core |
| [3.7](../book/03-probability-and-statistics/07-lln-and-clt/README.md) | Law of large numbers and the central limit theorem | Core |
| [3.8](../book/03-probability-and-statistics/08-sampling-and-bootstrap/README.md) | Sampling distributions and the bootstrap | Core |
| [3.9](../book/03-probability-and-statistics/09-mle-and-map/README.md) | Estimation: MLE and MAP | Core |
| [3.10](../book/03-probability-and-statistics/10-confidence-intervals/README.md) | Confidence intervals | Core |
| [3.11](../book/03-probability-and-statistics/11-hypothesis-testing/README.md) | Hypothesis testing and p-values | Core |
| [3.12](../book/03-probability-and-statistics/12-regression-inference/README.md) | Statistical inference for regression | Deep |
| [3.13](../book/03-probability-and-statistics/13-bayesian-inference/README.md) | Bayesian inference | Core |
| [3.14](../book/03-probability-and-statistics/14-information-theory/README.md) | Information theory: entropy, cross-entropy, KL | Core |
| [3.15](../book/03-probability-and-statistics/15-causal-inference/README.md) | Causal inference | Deep |

[Part README](../book/03-probability-and-statistics/README.md). Core = Fast track; Deep = Full track only.

