# Exercises: 3.20 Moment generating functions, transformations and order statistics

Solutions are in [`solutions/mgf_transforms_solutions.py`](solutions/mgf_transforms_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the binomial MGF.** Write `binomial_mgf(t, n, p)` as a product of Bernoulli MGFs and read off the mean and variance with `moments_from_mgf`.
2. **Medium: best of n.** Write `max_uniform_mean(n)` and `expected_best_of_n_normal(n)`. How many samples does best-of-n need to gain one standard deviation, two, three?
3. **Medium: the Gumbel-max trick.** Write `gumbel_max_sample(logits, n)`: argmax of logits plus Gumbel noise. Show it samples from the softmax, and connect it to the exponential race of step 5.
4. **Easy: chi-square.** Write `chi_square_from_normals(k, sims)` and check its mean and variance against Gamma(k/2, rate 1/2) via MGFs.
5. **Discussion.** Why does the lognormal have all moments but no MGF? What does that imply for using MGFs to bound its tails?
