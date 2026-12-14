# Exercises: 5.3 Exploratory data analysis

Solutions are in [`solutions/eda_solutions.py`](solutions/eda_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: by hand.** For the data 2, 4, 4, 5, 7, 9, 30 compute the mean, the median, Q1 and Q3 with the linear-interpolation rule of this chapter, the IQR, and the MAD. Which of them would change if 30 became 3,000?
2. **Easy: invariance.** Write `log_changes_pearson_not_spearman(x, y)` that returns the four numbers (Pearson r of x and y, Pearson r of x and log y, Spearman ρ of x and y, Spearman ρ of x and log y) for positive y. Explain why the two Spearman values are always equal.
3. **Medium: Kendall's tau.** Write `kendall_tau(x, y)` for data without ties: over all pairs i < j, count concordant pairs (x and y move in the same direction) minus discordant pairs, divided by the number of pairs n(n − 1)/2. Compare with `scipy.stats.kendalltau`.
4. **Medium: detect Simpson's paradox.** Write `simpson_reversal(df)` for a DataFrame with columns `treatment` (exactly two values), `stratum`, `success`, `patients`. Return True if one treatment has the higher success rate in every stratum while the other has the higher pooled rate. Check it on the kidney stone table and on a table without a reversal.
5. **Hard: breakdown point.** The breakdown point of an estimator is the smallest fraction of the data that, replaced by arbitrarily bad values, can move the estimate arbitrarily far. Write `empirical_breakdown(stat, n=100, bad=1e9, threshold=1e6)` that replaces the largest k of n standard-normal values (seed 0) by `bad` for k = 0, 1, 2, ... and returns the first k/n for which `stat` exceeds `threshold`. Find it for the mean, the median, and the 10% trimmed mean, and explain the three answers.
