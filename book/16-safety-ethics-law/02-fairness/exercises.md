# Exercises: 16.2 Fairness

Solutions are in [`solutions/fairness_solutions.py`](solutions/fairness_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: equal opportunity.** Write `equal_opportunity_difference(y, y_hat, a)` returning the largest gap in true positive rate between groups. Check it by hand on a table of eight people.
2. **Easy: use the identity.** Two groups have base rates 0.5 and 0.2. A classifier has PPV 0.8 and TPR 0.6 in both. Use FPR = p/(1 − p) · (1 − PPV)/PPV · TPR to compute each group's FPR and the gap. Which group's non-repayers are wrongly approved more often, and by what factor?
3. **Medium: how sure is the gap?** Write `bootstrap_gap_ci(y_hat, a)` returning a 95% percentile bootstrap interval for the demographic parity difference between two groups. Apply it to the Step 1 decisions of the chapter and to a random subsample of 200 people, and compare the interval widths (expect the 200-person interval to be roughly √(10000/200) ≈ 7 times wider).
4. **Medium: the exception.** Show that a classifier with `y_hat = y` has zero gap in TPR, FPR and PPV for any base rates. Which term of the identity explains why this does not contradict the impossibility result?
5. **Hard: balance.** Write `class_balance(y, scores, a)` returning, per group, the mean score of the actual positives and of the actual negatives. Build scores that are calibrated within two groups with different base rates (draw y from the score) and show that the two balance conditions of Kleinberg et al. fail.
6. **Medium: a stricter audit.** Extend `slice_audit` into `slice_audit_pairs(df, group, label, split)` that also flags a slice whose label rate in the test split differs from its rate in the training split by more than 0.1. Check it on a frame where you flip the labels of one slice in the test split.
