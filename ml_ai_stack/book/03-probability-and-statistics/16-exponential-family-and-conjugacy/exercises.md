# Exercises: 3.16 The exponential family, sufficient statistics, and conjugate priors

Solutions are in [`solutions/expfamily_solutions.py`](solutions/expfamily_solutions.py) and are checked by the tests. Helpers are in [`src/expfamily.py`](src/expfamily.py).

1. **Easy: canonical form of the Exponential distribution.** Write the Exponential(rate λ) density λe^(−λx) in canonical form. Give θ, φ(x), h(x) and A(θ), and implement `exponential_log_pdf(x, theta)` using only these pieces. Check it against `scipy.stats.expon`.
2. **Easy: sufficiency in action.** For N Poisson observations, the likelihood ratio of two datasets with the same sum and the same N does not depend on the rate. Implement `poisson_loglik_ratio(x, y, lam)` returning log p(x | λ) − log p(y | λ) and show it is constant in λ when Σx = Σy (it equals the difference of the log factorial terms).
3. **Medium: derivatives of A.** For the Poisson, implement `poisson_A_derivatives(theta)` returning (A′, A″) analytically and compare with the numerical `grad_log_partition` and `hess_log_partition`. Explain why both equal the rate.
4. **Medium: the Gamma–Poisson predictive.** After a Gamma(α, β) prior and data with N observations and total S, the predictive probability of the next count k is a negative binomial. Implement `predictive_pmf(alpha, beta, data, k)` and verify against `scipy.stats.nbinom(n=α + S, p=(β + N) / (β + N + 1))`.
5. **Hard: Poisson regression from scratch.** Implement `poisson_regression_newton(X, y, iters)` using the canonical-link gradient Σ(E[y | x] − y)x and the Hessian XᵀWX with W = diag(E[y | x]). Compare with `sklearn.linear_model.PoissonRegressor(alpha=0)`.
