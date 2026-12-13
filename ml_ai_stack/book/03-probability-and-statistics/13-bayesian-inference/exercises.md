# Exercises: 3.13 Bayesian inference

Solutions are in [`solutions/bayesian_inference_solutions.py`](solutions/bayesian_inference_solutions.py) and are checked by the tests. Derivations are in the module docstring. Try each one before you look.

1. **Easy: three in a row.** With a uniform Beta(1, 1) prior you see 3 successes in 3 trials. Write the posterior, its mean and its mode. What is the probability the next trial succeeds? Write `rule_of_succession(k, n)` for the general case.
2. **Easy: Gamma-Poisson.** A Gamma(α, β) prior on a Poisson rate λ has density ∝ λ^(α−1)e^(−βλ). Show that after observing counts x₁, …, xₙ the posterior is Gamma(α + Σxᵢ, β + n). Write `gamma_poisson_update(alpha, beta, counts)` and check its posterior mean against a grid approximation.
3. **Medium: the normal mean.** With known data variance σ² and prior μ ~ N(μ₀, τ²), show that the posterior is normal with precision 1/τ² + n/σ². Write `normal_known_var_update(x, sigma2, mu0, tau2)` returning the posterior mean and variance. Which chapter 3.9 estimate is the posterior mean equal to, and why?
4. **Medium: HPD for a skewed posterior.** For Beta(2, 20), find the narrowest interval holding 95% of the probability by searching over the lower tail probability. Write `beta_hpd(a, b)`. Compare its width with the equal-tailed interval. Why are they the same for Beta(5, 5)?
5. **Hard: P(B > A) without sampling.** For independent Beta posteriors, P(p_B > p_A) = ∫ f_B(p)·F_A(p) dp, with f the density of B and F the CDF of A. Write `prob_b_beats_a_grid(a_post, b_post)` using a midpoint rule on a fine grid and check it against the Monte Carlo estimate from the chapter. How many grid points do you need for three correct decimals?
