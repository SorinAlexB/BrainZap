# Exercises: 5.10 Densities and plots for many points and many variables

Solutions are in [`solutions/density_plots_solutions.py`](solutions/density_plots_solutions.py) (and `src/density_plots.py` for the first helpers) and are checked by the tests. Try each one before you look.

1. **Easy: why a KDE integrates to 1.** Show that with a symmetric kernel K that integrates to 1, the estimate (1/(nh)) Σ K((x − xᵢ)/h) integrates to 1 for every h. (Written answer, in the solutions docstring.)
2. **Easy: mass below zero.** Use `mass_below_zero` on 2,000 exponential draws for h = 0.1, 0.3 and 1.0. How does the leaked mass change with h, and why?
3. **Medium: the error curve.** Use `ise_against_normal` to find, by a grid search over h, the bandwidth with the lowest error for n = 100 and n = 1,600. By what factor does the best h shrink, and how does it compare with n^(−1/5)?
4. **Medium: choose h from the data.** Write `loo_cv_bandwidth(data, candidates)`, which picks the h that maximises the leave-one-out log-likelihood Σ log f₋ᵢ(xᵢ). Compare its choice with Silverman's rule on normal and on two-humped data.
5. **Hard: the critical bandwidth.** Write `critical_bandwidth(data)`, the smallest h at which the Gaussian KDE has a single mode, by bisection. Explain why bisection is valid, and use the result to compare how strongly two samples are bimodal.
