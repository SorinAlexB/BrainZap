# Exercises: 3.2 Conditional probability and Bayes' rule

Solutions are in [`solutions/bayes_rule_solutions.py`](solutions/bayes_rule_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: two children.** A family has two children, each independently a girl or a boy with probability 1/2. (a) Given that at least one is a girl, what is P(both are girls)? (b) Given that the older one is a girl? Answer by enumerating the four ordered outcomes with `conditional_prob`, and explain in one sentence why the answers differ.
2. **Easy: a negative result.** For the chapter's test (prevalence 1%, sensitivity 0.90, specificity 0.91), compute P(healthy | negative). Read it off the natural-frequency table first, then with Bayes' rule.
3. **Medium: when is a positive believable?** For the same test, at what prevalence does P(sick | +) reach 50%? Use the odds form, not trial and error, and check your answer with `positive_predictive_value`.
4. **Medium: Monty Fall.** Change one rule of Monty Hall: the host does *not* know where the car is and opens one of your two unpicked doors at random. In the games where he happens to reveal a goat, what is P(win by switching)? Compute it exactly by enumeration and confirm by simulation. Why does it differ from 2/3?
5. **Hard: which coin?** A bag holds three coins: a fair one, a two-headed one, and one that lands heads with probability 0.25. You draw one at random and flip it. Write `coin_posterior(flips)` that updates the posterior over the three coins one flip at a time, and `coin_posterior_batch(heads, n)` that uses the binomial likelihood of the head count in one step. Show they agree on the sequence H, H, T, H. What does a single tail do to the two-headed coin's posterior, and why?
6. **Medium, written: complements of independent events.** Prove that if A and B are independent, then A and Bᶜ are also independent.
