# Exercises: 3.5 Common distributions

Solutions are in [`solutions/distributions_scratch_solutions.py`](solutions/distributions_scratch_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: typos.** A page has 2,000 characters and each is a typo with probability 0.001, independently. Compute P(no typos) and P(at least 3 typos) with the binomial and with its Poisson approximation. How far apart are they?
2. **Easy: heights.** Adult heights in a population are roughly Normal(170, 10²) in centimetres. Using only `normal_cdf`, find P(height > 190) and the fraction between 160 and 180. Then use `scipy.stats.norm.ppf` to find the interval, symmetric about the mean, that holds 95% of people.
3. **Medium: waiting for the k-th event.** Show by simulation that the sum of k = 3 independent Exponential(λ = 2) waiting times follows Gamma(3, rate 2): compare the sample with `scipy.stats.gamma(a=3, scale=1/2)` using a KS test, and compare the sample mean and variance with k/λ and k/λ².
4. **Medium: the geometric forgets too.** Prove that the geometric distribution (trials until first success) satisfies P(K > m + n | K > m) = P(K > n), and check it numerically for p = 0.2, m = 5, n = 3 with `geometric_pmf`.
5. **Hard: overdispersed counts.** Real count data often has variance far above its mean. Model it as a Poisson whose rate is itself random: λ ~ Gamma(shape r, rate β), then X | λ ~ Poisson(λ). Use the law of total variance, Var[X] = E[Var(X | λ)] + Var[E(X | λ)], to show Var[X] = E[X] + Var[λ] > E[X]. Simulate with r = 2, β = 0.5 and show the counts match `scipy.stats.nbinom(r, β/(1 + β))`, the negative binomial.
6. **Hard: Beta from gammas.** If X ~ Gamma(a, 1) and Y ~ Gamma(b, 1) are independent, then X/(X + Y) ~ Beta(a, b). Use it to write a Beta sampler, check it against `beta_pdf` with a KS test for (a, b) = (2, 5) and (0.5, 0.5), and explain what the Beta(0.5, 0.5) shape looks like.
