# Exercises: 7.11 Probabilistic PCA and factor analysis

Solutions are in [`solutions/ppca_solutions.py`](solutions/ppca_solutions.py) and are checked by the tests. Helpers are in [`src/ppca.py`](src/ppca.py).

1. **Easy: the marginal covariance.** For B = [[1], [2]] (one latent dimension, D = 2) and σ² = 0.5, write out BBᵀ + σ²I by hand. Implement `marginal_covariance_1d(b, sigma2)` and check its eigenvalues: which direction gets the extra variance?
2. **Easy: the noise estimate.** If a 4-dimensional data covariance has eigenvalues 5, 2, 0.4 and 0.2 and M = 2, what are σ²_ML and the loadings' column norms? Implement `ml_noise_and_loading_norms(eigvals, M)`.
3. **Medium: rotational freedom.** Show that B and BR give the same likelihood for orthogonal R, and explain why the PPCA solution is a subspace rather than a set of axes. Implement `rotation_invariance_gap(X, M, seed)` returning the absolute difference of the two log-likelihoods.
4. **Medium: parameter count.** Count the free parameters of the covariance in PPCA and in factor analysis with M latent dimensions in D features, subtracting the M(M − 1)/2 rotational freedoms. Implement `n_parameters(D, M, model)` for model in {"ppca", "fa", "full"}, and find the smallest D at which FA with M = 3 has fewer parameters than a full covariance.
5. **Hard: missing data by EM.** Implement `ppca_em_missing(X, M, iters)` where missing entries are `np.nan`: in the E-step use only the observed coordinates of each row to compute the posterior of z, and in the M-step update with expected sufficient statistics (or, simply, impute each missing entry with its conditional mean B E[z] + μ and repeat). Hide 10% of the entries in the chapter data and compare the recovered subspace with the full-data answer.
