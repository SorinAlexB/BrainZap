# Exercises: 5.12 Feature pipelines and feature stores

Solutions are in [`solutions/feature_pipelines_solutions.py`](solutions/feature_pipelines_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: a lookback limit.** Write `asof_join_tolerance(left, right, key, time, tolerance)` and `leakage_check(train, feature_time_col, label_time_col)`. Run the leakage check on the "latest-value" training set of step 2.
2. **Medium: a decayed feature.** Write `ewm_spend(events, at, half_life)`, an exponentially decayed spend. Add it to the model of step 2: does it help? How would you maintain it in a streaming job with constant memory per user?
3. **Medium: distribution skew.** Write `psi(expected, actual)`, the population stability index. Compute it per feature between training rows and the lagging stream of step 4. Which features does lag move most?
4. **Easy: train on what you served.** Write `training_from_logs(served_log, labels)`. Explain why this removes skew but makes adding a new feature slower.
5. **Discussion: backfilling a new feature.** The team adds "number of support tickets in the last 30 days". Describe how to backfill it for two years of training labels without leakage, and what must exist in the online path before the model that uses it can launch.
