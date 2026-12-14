# Exercises: 0.5 Functions, classes, and modules

Solutions are in [`solutions/funcs_and_classes_solutions.py`](solutions/funcs_and_classes_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: keyword-only options.** Write `summarize(*values, precision=2, unit="")` that returns a string such as `"min=1.00 max=4.00 mean=2.33 kg"` (with a space before the unit only when a unit is given). Raise `ValueError` if no values are passed. Why must `precision` be passed by keyword?
2. **Easy: find the bug.** This function is meant to count how often each word appears in one call. Explain why the second call returns wrong counts, then fix it.
   ```text
   def count_words(words, counts={}):
       for w in words:
           counts[w] = counts.get(w, 0) + 1
       return counts
   ```
3. **Medium: sliding windows.** Write a generator `windows(seq, size)` that yields every run of `size` consecutive items as a tuple: `list(windows([1, 2, 3, 4], 2))` is `[(1, 2), (2, 3), (3, 4)]`. A sequence shorter than `size` yields nothing. It should also work on an iterator it cannot rewind, such as `iter(range(5))` or an endless `itertools.count()`. (Language models train on exactly such windows of tokens, [12.1](../../12-llms/01-language-modeling/README.md).)
4. **Medium: a min-max scaler class.** Write a class `MinMaxScaler` with `fit(values)` that stores the minimum and maximum as `min_` and `max_` and returns `self`, and `transform(values)` that maps each value to `(v - min_) / (max_ - min_)`. If all training values are equal, map everything to 0.0. Compare with scikit-learn's `MinMaxScaler` on a column of numbers (on a constant column scikit-learn instead uses a span of 1 and returns `x - min`; either choice is fine, just be deliberate). Why must you `fit` on the training data only and then `transform` the test data with the *same* min and max?
5. **Hard: merging statistics.** Two machines each computed a `RunningStats` on half of the data. Write `merge(a, b)` that returns a new `RunningStats` equal (up to rounding) to one that saw all the values, without seeing the values again. Use Chan, Golub and LeVeque's formula: with n = n_a + n_b and δ = mean_b − mean_a,
   ```text
   mean = mean_a + δ · n_b / n
   m2   = m2_a + m2_b + δ² · n_a · n_b / n
   ```
   Then make `a + b` work by writing a subclass `MergeableStats(RunningStats)` with an `__add__` method.
