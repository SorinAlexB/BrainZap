# Exercises: 16.5 Alignment

Written answers and code solutions are in [`solutions/alignment_solutions.py`](solutions/alignment_solutions.py); the code is checked by the tests. Try each one first.

1. **Easy: shift invariance.** Show that adding the same constant to every reward leaves all Bradley-Terry probabilities unchanged. Why does that mean a reward model's raw values cannot be compared across prompts or runs without care?
2. **Easy: how many tests?** You ran 300 independent safety tests and saw no failures. What is the 95% upper bound on the failure rate? Write `failure_free_tests_needed(max_failure_rate)` that returns the smallest number of failure-free tests that would support "the failure rate is below this value at 95% confidence", and use it to find the number needed for 1%.
3. **Medium: choose beta from a KL budget.** For the four-answer example in the chapter, write `beta_for_kl_budget(pi_ref, rewards, kl_budget)` that finds the β whose optimal policy has exactly the given KL from the reference. Hint: KL falls as β grows, so bisect.
4. **Medium: shift the tail.** Re-run the best-of-n experiment with `heavy_tail_error(rng, size, df=5)` instead of df = 1.5 (use a lambda). Does the true reward still fall at large n? Explain the difference in terms of how often a huge spurious score appears.
5. **Hard (written): propose a defence.** The heavy-tailed experiment shows a proxy winner that is mostly a lucky error. Give two changes to a real RLHF pipeline that reduce this risk, and say what each costs.
6. **Hard: ties.** Real labellers sometimes say "equally good". Write `reward_model_with_ties(winners, losers, tie_a, tie_b)` that fits a reward model using both clear winners and tied pairs, so that tied answers are pulled toward equal reward. Explain in a sentence what the duplication of each tied pair in both orders does to the gradient.
