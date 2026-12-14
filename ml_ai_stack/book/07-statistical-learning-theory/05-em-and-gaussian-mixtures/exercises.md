# Exercises: 7.5 EM and Gaussian mixture models

Solutions are in [`solutions/gmm_solutions.py`](solutions/gmm_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: responsibilities by hand.** A 1-D mixture has π = (0.5, 0.5), μ = (0, 2), σ = (1, 1). Compute by hand the responsibility of component 1 for x = 0.5 and for x = 1. Then write `responsibility_1d(x, pis, mus, sigmas)` returning the vector of responsibilities, and check your hand values.
2. **Easy: the M-step for the weights.** Maximize Σ_n Σ_k r_nk log πₖ subject to Σₖ πₖ = 1 with a Lagrange multiplier and show πₖ = Nₖ/N.
3. **Medium: k-means is a limit of EM.** Give every component the covariance σ²I and equal weights. Write `shared_sigma_responsibilities(X, means, sigma)` and show that as σ → 0 the responsibilities become one-hot vectors that pick the nearest mean, so the M-step for the means becomes the k-means update. Check it numerically with σ = 0.01.
4. **Medium: sample, then recover.** Write `sample_gmm(weights, means, covs, n, seed)` that draws from a GMM by first drawing z and then x | z. Draw 3,000 points from a 2-D, 3-component mixture, fit it with the chapter's `fit_gmm` (several starts), and check that the recovered weights and means are close to the truth after matching each true component to the nearest fitted one (component labels are arbitrary).
5. **Hard: EM for a mixture of Bernoullis.** Binary vectors x ∈ {0, 1}^D are modelled as p(x) = Σₖ πₖ Πᵢ θₖᵢ^{xᵢ} (1 − θₖᵢ)^{1 − xᵢ}. Derive the E- and M-steps, implement `fit_bernoulli_mixture(X, K, n_iter, seed)` returning (weights, theta, history), and test that the log-likelihood never decreases. Clip θ to [10⁻⁶, 1 − 10⁻⁶]; why is that needed?
