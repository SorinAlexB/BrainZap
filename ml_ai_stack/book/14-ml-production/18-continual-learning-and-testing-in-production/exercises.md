# Exercises: 14.18 Continual learning and testing in production

Solutions are in [`solutions/continual_solutions.py`](solutions/continual_solutions.py) and are checked by the tests. Try each one before you look.

1. **Medium: choose the schedule.** Write `best_interval(staleness, value_per_point, cost_per_retrain)` that turns the staleness curve of step 3 into a retraining interval. How does the answer change when a retrain costs ten times more?
2. **Medium: the cost of peeking.** Write `peeking_false_positive_rate(n_per_arm, looks)` that runs A/A tests (no real difference) and stops at the first p < 0.05 over `looks` interim checks. How high does the false positive rate go with 10 and with 50 looks?
3. **Medium: balanced interleaving.** Write `balanced_interleave_credit(a, b, clicks)`, the credit rule of Joachims' original balanced interleaving. Construct a pair of rankings where it is biased (one ranker wins on random clicks), which is why team-draft replaced it.
4. **Easy: epsilon-greedy.** Write `epsilon_greedy(rates, n, eps)` and compare its conversions with the even split and Thompson sampling of step 7 for ε = 0.01, 0.1 and 0.3.
5. **Discussion: shadow deployment.** Design a shadow test for a fraud model whose labels arrive 30 days after each transaction. What can you check on day one, and what only after a month?
