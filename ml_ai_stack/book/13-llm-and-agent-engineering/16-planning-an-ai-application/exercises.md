# Exercises: 13.16 Planning an AI application

Solutions are in [`solutions/app_planning_solutions.py`](solutions/app_planning_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: promote or wait?** Reviewers accepted 45 of 50 AI suggestions. With thresholds of 0.6 for walk and 0.9 for run, which stage does the point estimate give and which does the lower end of the 95 percent Wilson interval give? How many suggestions would you need at the same acceptance rate before the lower bound reaches 0.80?
2. **Easy: the last mile by hand.** Each round fixes a quarter of the remaining errors. From 70 percent accuracy, how many rounds to reach 90 percent, and how many more to reach 99 percent? Use the closed form and round up.
3. **Medium: a plan table.** Write `rounds_table(start, targets, f)` that returns the rounds needed for each successive target and the extra rounds over the previous one. For `start = 0.7`, targets 0.8, 0.9, 0.95, 0.99, `f = 0.25`, what does the table say about the cost of each extra point?
4. **Medium: sort the failures.** Write `count_failures(outputs, golds)` that runs `diagnose_failure` on every pair and returns counts of `None` (correct), `"behaviour"` and `"information"`. For the base assistant on the eight format questions of the chapter, what do you get, and which tool would you try first?
5. **Hard: when the fix rate shrinks.** Suppose the share of errors fixed in round k falls as f_k = f₀ ρ^k with ρ < 1, because what remains is harder. Show that the error then converges to a positive limit e∞ = e₀ Π_{k≥0} (1 − f₀ ρ^k) and write `plateau_accuracy(start, f0, rho)` that computes it. For start 0.8, f₀ = 0.3, ρ = 0.8, what accuracy does the programme stall at, and what does that mean for a promise of 99 percent?
