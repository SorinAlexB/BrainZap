# Exercises: 7.3 Kernels and RKHS

Solutions are in [`solutions/kernel_solutions.py`](solutions/kernel_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: a three-feature map.** Write `quad_features_2d(X)` returning φ(x) = (x₁², √2 x₁x₂, x₂²) for points in the plane, and check that φ(x)·φ(z) = (x·z)² on random points. Is the map unique? Give a second feature map with the same kernel.
2. **Medium: is it a kernel?** For each function decide, with a proof or a counterexample Gram matrix, whether it is a kernel on the stated domain: (a) k(x, z) = min(x, z) on [0, ∞); (b) k(x, z) = ‖x − z‖ on ℝ; (c) k(x, z) = (x·z)² + exp(−‖x − z‖²) on ℝ^d; (d) k(x, z) = x·z − 1 on ℝ^d. Write `min_kernel(x, z)` and use the chapter's `is_psd` to support (a).
3. **Medium: leave-one-out for free.** For kernel ridge regression the fitted values are ŷ = Hy with H = K(K + λI)⁻¹. Show that the leave-one-out residual for point i is (yᵢ − ŷᵢ)/(1 − Hᵢᵢ). Implement `krr_loo_residuals(K, y, lam)` and check it against refitting n times.
4. **Hard: random Fourier features.** By Bochner's theorem the RBF kernel exp(−γ‖x − z‖²) equals E[2 cos(wᵀx + b) cos(wᵀz + b)] with w ~ N(0, 2γI) and b ~ Uniform[0, 2π]. Implement `random_fourier_features(X, n_features, gamma, seed)` returning sqrt(2/D)·cos(XWᵀ + b), so that Z Zᵀ ≈ K. Show the maximum entrywise error shrinks roughly like 1/sqrt(D), and check that ridge regression on these features approaches the exact kernel ridge predictions as D grows ([Rahimi and Recht 2007](README.md#references)).
