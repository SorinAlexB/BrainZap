# Exercises: 15.19 Dataflow systems and end-to-end correctness

Solutions are in [`solutions/dataflow_solutions.py`](solutions/dataflow_solutions.py) and are checked by the tests. Try each one before you look. They use the code in [`src/`](src/).

1. **Easy: a ramp that never flips users.** Write `ramp_is_monotone(percents)` that checks, for a list of ramp percentages, that every user on the new view at a lower percentage is still on it at a higher one. Why does hashing the user id, rather than choosing at random per request, give this?
2. **Easy: a view that fell behind.** Write `lag_when_stale_view_replayed()` that lets a `FeatureView` consume only part of the log, then catch up, and returns how many events it was behind and whether it equals a view that was never behind. What does that say about why derived views are safe to lose?
3. **Medium: an idempotent credit.** Write `idempotent_credit(db, request_id, account, amount)` that applies a credit once per request id with the id inserted into a primary-key table in the same transaction, and returns whether it applied. Then write `crash_safe_fraction()` that runs `run_schedule` at a crash rate of 30% and reports the share of schedules ending exactly right. Which two design decisions make that share 1?
4. **Medium: how many comparisons?** Write `merkle_comparisons_by_size(sizes)` that builds trees for tables of those sizes, corrupts the last row, and reports the tree height and the number of hash comparisons needed to find it. Plot or print them against the size and explain the growth.
