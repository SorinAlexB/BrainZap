# Exercises: 14.16 ML platforms and cloud ML

Solutions are in [`solutions/ml_platform_solutions.py`](solutions/ml_platform_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: when to move.** Write `months_to_breakeven(start_hours, monthly_growth, breakeven_hours)`. Starting at 2,000 GPU hours a month, how long until the chapter's 21,333-hour break-even at 8% and at 15% monthly growth? What would make you start building the self-run stack *before* that month?
2. **Medium: guarantees first, then fairness.** Write `guaranteed_then_fair(capacity, demands, guarantees)`: each team first gets its demand up to its guarantee, and the rest is shared by `fair_share`. With 64 GPUs, demands search 40, ads 30, research 8 and guarantees 32, 16, 16, how does the result differ from plain max-min fairness in Step 2, and who gains?
3. **Medium: how often to checkpoint.** Writing a checkpoint takes time too. Write `spot_wall_hours(...)` with a `checkpoint_cost_h` per checkpoint, then `best_checkpoint_interval(...)` by grid search. For 0.3 interruptions an hour, 0.2 h restart and 3 minutes (0.05 h) per checkpoint, compare the best interval with Young's approximation √(2δ/λ).
4. **Hard: show teams what they cost.** Write `showback(gpu_hours, idle_hours, price, quotas)`, which charges each team for its GPU hours plus a share of idle hours in proportion to its quota. Use search 9,000, ads 4,000, research 500 hours, 2,000 idle hours at $2.60. Why charge idle capacity by quota and not by usage, and what behaviour does that encourage?
