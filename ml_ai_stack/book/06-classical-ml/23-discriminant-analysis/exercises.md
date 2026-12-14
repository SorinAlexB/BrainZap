# Exercises: 6.23 Linear and quadratic discriminant analysis

Solutions are in [`solutions/discriminant_solutions.py`](solutions/discriminant_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: count the parameters.** For K classes and p features, how many numbers do LDA and QDA estimate (priors, means and covariances)? Compute both for p = 20, K = 3 and say which needs more data per class. (Written answer, in the solutions file's docstring.)
2. **Easy: the boundary of two classes.** Show that for two classes the LDA scores are equal on a hyperplane with normal vector Σ⁻¹(μ₁ − μ₀). Write `lda_boundary_normal(model)` and check that δ₁(x) − δ₀(x) − xᵀw is the same constant for every x.
3. **Medium: Gaussian naive Bayes is QDA with diagonal covariances.** Write `gaussian_naive_bayes_scores(X_train, y_train, X)` (log prior plus a sum of per-feature Gaussian log densities) and verify that its predictions equal `GaussianNB(var_smoothing=0.0)`. Then build a data set where the features are strongly correlated and show that QDA beats naive Bayes on it.
4. **Medium: shrinkage.** Write `shrunk_covariance_lda(X, y, shrinkage)` that replaces the pooled covariance S by (1 − a)S + a·(tr S / p)·I. Create data with p = 30 features and n = 50 rows and compare 5-fold accuracy for a = 0, 0.2, 0.5, 1. Explain the result with the bias-variance trade-off.
5. **Hard: priors move the boundary.** For two Gaussian classes with a shared covariance, derive how the decision boundary shifts when the prior of class 1 goes from 0.5 to 0.1, in terms of log(π₁/π₀) and the normal vector, and confirm numerically. When does ignoring the prior hurt?
6. **Hard: LDA versus logistic regression with outliers.** Generate Gaussian classes with a shared covariance, then replace 5% of the points by large outliers. Compare the two models' accuracy and the change in their boundaries before and after. Which one is more robust, and why?
