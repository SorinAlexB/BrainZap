# Exercises: 3.3 Random variables and distributions

Solutions are in [`solutions/random_variables_solutions.py`](solutions/random_variables_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the larger die.** Roll two dice and let M be the larger of the two values. Show by counting that P(M = m) = (2m − 1)/36 for m = 1, ..., 6, and check it with `pmf_of`. Then write down the CDF: why is P(M ≤ m) = (m/6)² the quicker route?
2. **Easy: quantiles.** For the exponential distribution with rate λ = 2, compute the median and the 90th percentile from F⁻¹(u) = −ln(1 − u)/λ, and confirm them with `scipy.stats.expon(scale=1/2).ppf`.
3. **Medium: a heavy tail by inversion.** The Pareto distribution with minimum 1 and shape α has CDF F(x) = 1 − x^(−α) for x ≥ 1. Derive F⁻¹, write `sample_pareto(alpha, n, seed)`, and check 100,000 samples with α = 3 against `scipy.stats.pareto(b=3)` using the KS distance and the DKW band.
4. **Medium: a discrete inversion in closed form.** The number of tries K until the first success, with success probability p per try, has F(k) = 1 − (1 − p)^k for k = 1, 2, .... Show that K = ⌈ln(1 − U) / ln(1 − p)⌉ has this distribution, implement it, and compare observed frequencies for p = 0.3 with `scipy.stats.geom.pmf`.
5. **Hard: the square of a normal.** Let Z be standard normal with CDF Φ and Y = Z². Derive F_Y(y) = 2Φ(√y) − 1 for y ≥ 0 and the density f_Y(y) = φ(√y)/√y, where φ is the normal density. Check by simulation (KS distance) and against `scipy.stats.chi2(df=1)`, the chi-squared distribution with one degree of freedom.
6. **Hard: does the DKW band really cover?** Draw 2,000 independent samples of size n = 200 from Uniform(0, 1). For each, compute D_n against the true CDF and record whether D_n ≤ ε with ε = sqrt(ln(2/0.05)/(2n)). What fraction of samples is covered? Why is it above 0.95 rather than equal to it?
