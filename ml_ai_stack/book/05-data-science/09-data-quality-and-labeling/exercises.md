# Exercises: 5.9 Data quality and labeling

Solutions are in [`solutions/quality_solutions.py`](solutions/quality_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: check the checker.** Using the building blocks in `src/data_quality.py`, write `customer_checks()` for the customers table from `make_tables`, so that every injected fault is detected and the failing-row counts equal the counts in `truth`. Why does the email-format check report zero failures even though 40 emails are missing?
2. **Easy: kappa by hand.** Two raters produce the table `[[40, 10], [5, 45]]` (rows: rater A's labels, columns: rater B's). Compute p_o, p_e and kappa on paper, then write `kappa_from_table(table)` and check it.
3. **Medium: the prevalence paradox.** Construct two 2×2 tables with the same raw agreement of 90%, one with kappa 0.8 and one with kappa below zero. Explain in two sentences what the second one means for a project that cares about the rare class.
4. **Medium: noise that is not symmetric.** On the digits data, flip half of the training labels of digit 4 to 9. Compare the recall on digit 4 with the recall after the same number of flips spread uniformly over all classes. Which noise does more damage to what you care about, and what does overall accuracy hide?
5. **Hard: Dawid-Skene.** Write `dawid_skene_binary(ratings)`, an EM algorithm for binary labels from several annotators: alternate between the posterior probability that each item is positive (from the annotators' current sensitivities and specificities) and re-estimating those error rates from the posteriors. Simulate five annotators of unequal quality and show that it matches or beats majority voting and recovers the error rates.
