# Exercises: 3.4 Expectation, variance, covariance

Solutions are in [`solutions/expectation_moments_solutions.py`](solutions/expectation_moments_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: expected matches.** Among k people, let N be the number of *pairs* that share a birthday. Write N as a sum of indicator variables (1 if a given pair matches, 0 otherwise) and use linearity to show E[N] = C(k, 2)/365. Evaluate it for k = 23 and check by simulation. Why is linearity allowed even though the pairs are not independent?
2. **Easy: sums and means of dice.** Using Var[X] = 35/12 for one die, give Var of the total of n independent dice and Var of their average. Confirm both for n = 3 exactly, by building the PMF of the total.
3. **Medium: fixed points.** Shuffle n cards labelled 1..n uniformly at random. Let F be the number of cards that end up in their own position. Show E[F] = 1 for every n using indicators. Harder: show Var[F] = 1 for n ≥ 2 (compute E[F²] by splitting the double sum into i = j and i ≠ j). Check both by simulation for n = 10.
4. **Medium: units do not change correlation.** Prove Corr[aX + b, cY + d] = sign(ac) · Corr[X, Y] for a, c ≠ 0. Check it on iris by converting two columns from centimetres to inches and by negating one of them.
5. **Hard: merging summaries.** You have two shards of data and, for each, only (n, mean, M2), where M2 is the sum of squared deviations from that shard's mean. Derive and implement `merge(a, b)` that returns the summary of the union, without the raw data. Check it against `np.var` on the concatenated data. This is how distributed systems compute a variance.
6. **Hard: too few points.** Show that the sample covariance matrix of n points in d dimensions has rank at most n − 1, so it is singular whenever n ≤ d. Check numerically with 3 random points in 5 dimensions. What does that mean for formulas that need Σ⁻¹?
