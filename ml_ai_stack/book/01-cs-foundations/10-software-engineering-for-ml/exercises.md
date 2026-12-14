# Exercises: 1.10 Software engineering for ML

Solutions are in [`solutions/sweng_ml_solutions.py`](solutions/sweng_ml_solutions.py) and are checked by the tests in [`tests/`](tests/). Try each one before you look.

1. **Easy: an assert with a useful message.** Write `assert_close(actual, desired, rtol=1e-7, atol=0.0)` for arrays. It raises `AssertionError` if the shapes differ, or if any element breaks |actual − desired| ≤ atol + rtol·|desired|; the message must say how many elements mismatch and the largest absolute difference. Then answer in a sentence: why is `assert_close(x, 0.0)` with the default tolerances almost useless?

2. **Easy: boundaries and hints.** Write `standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning `(Z, mean, std)` where each column of Z has mean 0 and standard deviation 1. It must raise `ValueError` if X is not 2-D or has no rows, and must map a constant column to zeros instead of producing NaN. Check your Z against `sklearn.preprocessing.StandardScaler`.

3. **Medium: property tests for a split.** Write `split_indices(n, test_frac, seed)` returning `(train_idx, test_idx)` as NumPy arrays, with `round(n * test_frac)` test indices chosen at random. Then write `split_violations(split_fn, n, test_frac, seed)` that returns a list of the names of the properties a split function breaks, out of: `"disjoint"` (no index in both), `"complete"` (together they are exactly 0..n−1), `"size"` (test size is `round(n * test_frac)`), `"deterministic"` (the same seed gives the same split). Your `split_indices` must have no violations on many random (n, test_frac, seed); a split that samples test indices *with* replacement must be caught.

4. **Medium: find and fix with shrinking.** This function is meant to return the indices of the k largest scores:

   ```python
   # no-run
   def top_k_buggy(scores, k):
       return sorted(range(len(scores)), key=lambda i: scores[i])[-k:]
   ```

   Write `find_top_k_bug(seed)` that random-tests it against NumPy (distinct scores, random k from 0 to len(scores)), compares the *sets* of indices, and returns `(scores, k)` for a failing case after shrinking `scores` with `shrink` from the chapter. Explain the bug, and write a correct `top_k(scores, k)`.

5. **Hard: profile, then vectorize.** `knn_predict_loops(X_train, y_train, X_test, k)` in the solutions file predicts by majority vote among the k nearest training points (ties in the vote go to the smallest label; ties in distance to the smaller index), calling a Python function `sq_dist` once per pair. (a) Use `profile_calls` to show that `sq_dist` is called `len(X_test) * len(X_train)` times. (b) Write `knn_predict_fast` with no Python loop over pairs that returns exactly the same predictions, and test it on random data and on `load_iris`. (c) Check it against `sklearn.neighbors.KNeighborsClassifier` on iris and explain in a docstring why the two might disagree on a few points.

6. **Medium: one more lint rule.** Write `unused_variables(source)` that parses Python source with `ast` and returns `(line, "F841", message)` for every name a function assigns with a plain `=` and never reads (a read anywhere inside the function, including nested functions, counts). Skip names that start with an underscore. Test it on a function that computes `scale` but returns `x`, on a clean function, and on a nested function that uses its parent's variable. Then explain in a sentence why the rule can be wrong about a variable that is only read through `locals()` or `eval`.
