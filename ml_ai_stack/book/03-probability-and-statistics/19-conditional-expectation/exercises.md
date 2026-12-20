# Exercises: 3.19 Conditional expectation and first-step analysis

Solutions are in [`solutions/conditional_expectation_solutions.py`](solutions/conditional_expectation_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: matches.** n letters are put in n envelopes at random. Use indicators to find the expected number in the right envelope (`expected_matches(n)`), and check by simulation. Why does the answer not depend on n?
2. **Medium: Penney's game.** Write `penney_win_probability(a, b)` by simulation and `conway_odds(a, b)` with Conway's leading numbers. Show that THH beats HHT three times out of four although HHT and THH take the same time on average... or do they? Compute both waits.
3. **Easy: fair ruin duration.** Show from the first-step equations that a fair game from i to 0 or N lasts i(N − i) bets on average (`expected_duration_fair`), and check against `first_step_solve`.
4. **Medium: coupon variance.** Write `coupon_collector_var(n)` by summing the variances of the geometric stages. What is the standard deviation for n = 50, relative to the mean?
5. **Medium: a biased coin.** With `wait_with_bias(pattern, p)`, find the p that makes HT and TH equally slow, and the p that minimises the expected wait for HH.
