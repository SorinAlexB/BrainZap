# Exercises: 3.18 Regression diagnostics

Solutions are in [`solutions/regression_diagnostics_solutions.py`](solutions/regression_diagnostics_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: properties of the hat matrix.** Prove that every leverage satisfies h_ii ≤ 1 (use H² = H and symmetry), that the leverages of a model with an intercept are at least 1/n, and that they sum to p. (Written answer, in the solutions file's docstring.)
2. **Easy: spot the case.** Take the data of the chapter's Step 1 (influential scenario). Without refitting, use `diagnostics` to list the cases that break each of the three rules of thumb, and say which kind of unusual case each flag points to.
3. **Medium: DFFITS.** Write `dffits(d)` for the result of `diagnostics`: the studentized residual times √(h_ii/(1 − h_ii)). It is the change in case i's own fitted value, in standard errors, when case i is dropped. Check one case by deleting it and refitting.
4. **Medium: leave-one-out residuals.** Write `loo_residuals(X, y)` returning e_i/(1 − h_ii) for every case without refitting, and verify it against an explicit loop that refits without case i and predicts it. The sum of squares of these residuals is the PRESS statistic, a cross-validation score for free.
5. **Hard: one report.** Write `flag_cases(d)` returning the indices that break the outlier (|t| > 2.5), leverage (h > 2p/n) and influence (D > 4/(n − p − 1)) rules. Then apply it to the diabetes data from `sklearn.datasets.load_diabetes` with three features and discuss whether you would delete any flagged case.
6. **Hard: masking.** Create two nearby influential points that pull the line the same way. Show that deleting either one alone leaves the other one's Cook's distance small, so each hides the other, and explain why you should delete both together or fit a robust regression such as `sklearn.linear_model.HuberRegressor`.
