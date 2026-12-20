# Exercises: 3.21 Tail bounds and concentration inequalities

Solutions are in [`solutions/tail_bounds_solutions.py`](solutions/tail_bounds_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: one-sided Chebyshev.** Write `cantelli_bound(var, c)` for P(X − μ ≥ c) ≤ σ²/(σ² + c²) and show it is always tighter than two-sided Chebyshev.
2. **Medium: Chernoff for the Poisson.** Minimise e^{−ta} M(t) by hand for a Poisson(λ) and write `chernoff_poisson(lam, a)`. Check it against SciPy's exact tail.
3. **Medium: the whole CDF at once.** Write `dkw_radius(n, delta)` and `sup_cdf_deviation(n, trials)` and verify by simulation that the empirical CDF of uniforms stays within the DKW band with probability at least 1 − δ.
4. **Medium: median of means.** Write `median_of_means(x, groups)`. Contaminate a normal sample with 1% huge outliers and compare it with the plain mean. Why does Hoeffding not apply to the plain mean here?
5. **Easy: where UCB comes from.** Write `ucb_bonus(n_pulls, t)` and show it is the one-sided Hoeffding radius at δ = t⁻⁴.
6. **Discussion.** You compare 50 prompts on a 300-example test set and the best wins by 4 points. Using step 4 and the union bound, is that convincing? What would you do?
