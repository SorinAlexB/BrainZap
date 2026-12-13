# Exercises: 6.15 Principal component analysis

Solutions are in [`solutions/pca_solutions.py`](solutions/pca_solutions.py) and are checked by [`tests/test_pca.py`](tests/test_pca.py).

1. **Easy: eigenvalues by hand.** A centered 2D dataset has covariance [[3, 1], [1, 3]]. Find both principal components and the fraction of variance the first one explains. Why does the sign convention of the chapter not settle the sign of the second component?
2. **Easy: scores are uncorrelated.** Write `score_covariance(X, k)` that returns the sample covariance matrix of the first k PCA scores. Show on the standardized wine data that it is diagonal with the explained variances on the diagonal, and prove it in two lines from X = USVᵀ.
3. **Medium: power iteration.** Write `power_iteration_top_component(X, n_iter, seed)` that finds the first principal direction and its variance by repeating v ← Xcᵀ(Xc v) and normalizing, without forming the covariance matrix. Compare with `PCAScratch(1)`. What decides how fast it converges?
4. **Medium: whitening.** Write `whiten(X, k)` that returns PCA scores scaled to unit variance, and check it against `PCA(whiten=True)`. Why might whitening help a downstream k-means or k-NN model, and why might it hurt (think about low-variance noise directions)?
5. **Hard: denoising.** Add Gaussian noise with standard deviation 4 to the digits pixels. Write `denoise(X_noisy, k)` that projects onto the top-k components of the noisy data and reconstructs. Measure the mean squared error to the clean images before and after, for several k. Explain why there is a best k.
