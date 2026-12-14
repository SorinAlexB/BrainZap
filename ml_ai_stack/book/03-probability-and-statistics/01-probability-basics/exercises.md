# Exercises: 3.1 Probability basics

Solutions are in [`solutions/probability_basics_solutions.py`](solutions/probability_basics_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: three overlapping events.** Draw one card from a standard 52-card deck. Use inclusion-exclusion by hand to find P(the card is a heart, a face card (J, Q, K), or an ace). Then confirm it in code by enumerating the deck with `prob_event` and by calling `union_prob`.
2. **Easy: how many rolls?** Write `rolls_needed(p_target, p=1/6)` that returns the smallest number of rolls n with P(at least one 6 in n rolls) ≥ `p_target`. What is it for 0.5 and for 0.9? Derive the closed form from 1 − (1 − p)ⁿ ≥ t before you write a loop.
3. **Medium: a match with you.** How many *other* people must be in a room before the probability that at least one of them shares *your* birthday reaches 50%? Compute it exactly and check it with a simulation of 100,000 rooms. Explain in one sentence why the answer is so much larger than 23.
4. **Medium: π by darts.** Throw n uniform random points into the unit square. The fraction that lands inside the quarter circle x² + y² ≤ 1 estimates π/4. Write `estimate_pi(n, seed)` returning the estimate of π and its standard error. How many points do you need for a standard error of 0.001 on π?
5. **Hard: triple birthdays.** Compute exactly the probability that at least *three* of k people share a birthday, and find the smallest k for which it exceeds 50%. Hint: add people one at a time and track two numbers, the count of days with exactly one person and the count of days with exactly two. Confirm your exact value at that k with a simulation.
6. **Medium, written: a lower bound for "and".** Prove that P(A ∩ B) ≥ P(A) + P(B) − 1 for any events A and B. If two checks each pass 95% of the time, how low can the probability that both pass be, whatever the dependence between them?
