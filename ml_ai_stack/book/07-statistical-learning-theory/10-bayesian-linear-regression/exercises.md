# Exercises: 7.10 Bayesian linear regression

Solutions are in [`solutions/bayes_linreg_solutions.py`](solutions/bayes_linreg_solutions.py) and are checked by the tests. Helpers are in [`src/bayes_linreg.py`](src/bayes_linreg.py).

1. **Easy: a prior from a ridge penalty.** Which prior N(0, τ²I) and noise variance σ² make the posterior mean equal ridge regression with penalty λ = 3? Implement `prior_variance_for_ridge(lam, sigma2)` returning τ², and verify with `posterior` and `map_ridge`.
2. **Easy: one observation by hand.** For a single feature (p = 1), prior N(0, 1), noise σ² = 0.5 and one data point (φ = 2, y = 3), compute the posterior mean and variance with the precision formula. Implement `scalar_posterior(phi, y, tau2, sigma2)`.
3. **Medium: the posterior against a grid.** For a 2-parameter model, evaluate prior times likelihood on a grid over w, normalize, and compute the mean and covariance of the grid posterior. Implement `grid_posterior_moments(Phi, y, sigma2, tau2, half_width, num)` and compare with the closed form.
4. **Medium: noise grows the predictive variance.** Prove that the predictive variance at any input is at least σ², and that it decreases (never increases) when an extra data point is added. Implement `variance_after_extra_point(Phi, phi_new, phis, tau2, sigma2)` returning the parameter variance at phis before and after.
5. **Hard: choose the prior precision by evidence.** For fixed σ² = 0.04 and S₀ = I/λ, scan λ on a log grid and implement `best_prior_precision(Phi, y, sigma2, lams)` returning the λ with the largest log-evidence. Compare with the converged value of `evidence_maximization`'s λ when σ² is fixed at the same value (derive the one-parameter update from the main text's formulas).
