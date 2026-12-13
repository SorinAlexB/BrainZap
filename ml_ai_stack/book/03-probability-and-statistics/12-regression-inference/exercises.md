# Exercises: 3.12 Statistical inference for regression

Solutions are in [`solutions/regression_inference_solutions.py`](solutions/regression_inference_solutions.py) and are checked by the tests. Written answers are in the module docstring. Try each one before you look.

1. **Easy: the seesaw formula.** For y = a + b·x + ε, show from Cov(β̂) = σ²(XᵀX)⁻¹ that var(b̂) = σ²/Σ(xᵢ − x̄)². Write `slope_se_simple(x, y)` using only sums (no matrices) and check it against `ols`.
2. **Easy: read the table.** Using the diabetes table in Step 4: (a) interpret the BMI coefficient and its 95% interval in one sentence; (b) age has p = 0.87. Does that show age is unrelated to disease progression? (c) Why are the standard errors of s1 and s2 so large?
3. **Medium: HC3.** HC3 standard errors divide each squared residual by (1 − hᵢᵢ)², where hᵢᵢ = xᵢᵀ(XᵀX)⁻¹xᵢ is the leverage of row i. Write `hc3_se(X, y)` and check it against `statsmodels` with `cov_type="HC3"`. Why does it give more weight to high-leverage points?
4. **Medium: a joint test.** Write `nested_f_test(X_full, X_reduced, y)` for the F statistic ((RSS_reduced − RSS_full)/q) / (RSS_full/(n − p_full)), with q the number of dropped columns. Use it on the diabetes data to test s1 = s2 = s3 = s4 = 0 together. Compare with `results.compare_f_test` in statsmodels. What does the answer say about the "insignificant" cholesterol variables?
5. **Hard: bootstrap the regression.** Write `pairs_bootstrap_se(X, y)` that resamples whole rows with replacement, refits, and returns the standard deviation of each coefficient. On heteroscedastic simulated data, compare it with the classical and HC1 standard errors. Which one does it agree with, and why does resampling rows (rather than residuals) respect heteroscedasticity?
