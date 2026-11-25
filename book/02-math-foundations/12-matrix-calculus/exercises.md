# Exercises: 2.12 Matrix calculus

Solutions are in [`solutions/matrix_calculus_solutions.py`](solutions/matrix_calculus_solutions.py) and are checked by the tests. Derive each gradient with differentials first, then check it with `numerical_grad` from [`src/matrix_calculus.py`](src/matrix_calculus.py).

1. **Easy: minimize a quadratic.** For f(x) = xᵀAx + bᵀx + c with A symmetric positive definite, find ∇f and the minimizer x*. Implement `quadratic_grad(x, A, b)` and `quadratic_minimizer(A, b)`.
2. **Easy: one more trace.** Find ∇_X tr(XᵀXA) for a square A. Implement `trace_xtxa_grad(X, A)`.
3. **Medium: ridge regression.** For f(w) = ‖Xw − y‖² + λ‖w‖², derive ∇f and the closed-form minimizer, and implement `ridge_grad(w, X, y, lam)`. Check that the gradient is zero at scikit-learn's `Ridge(alpha=lam, fit_intercept=False)` solution.
4. **Medium: softmax cross-entropy for a batch.** For logits Z (n × k) and one-hot labels Y (n × k), the mean loss is L = −(1/n) Σᵣ Σᵢ Yᵣᵢ log softmax(Zᵣ)ᵢ. Show ∇_Z L = (softmax(Z) − Y)/n, with softmax applied to each row, and implement `batch_cross_entropy_grad(Z, labels)`. Compare with `torch.nn.functional.cross_entropy`.
5. **Hard: the Gaussian covariance MLE.** For data x₁, ..., xₙ in R^d and a known mean μ, the log-likelihood as a function of an invertible symmetric Σ is, up to a constant, ℓ(Σ) = −(n/2) log det Σ − ½ Σₖ (xₖ − μ)ᵀ Σ⁻¹ (xₖ − μ). Treating all d² entries of Σ as free, show ∇ℓ = −(n/2)Σ⁻¹ + ½ Σ⁻¹ S Σ⁻¹, where S = Σₖ (xₖ − μ)(xₖ − μ)ᵀ, and conclude that the maximizer is Σ̂ = S/n. Implement `gaussian_loglik(Sigma, X, mu)`, `gaussian_loglik_grad(Sigma, X, mu)` and `covariance_mle(X, mu)`.
