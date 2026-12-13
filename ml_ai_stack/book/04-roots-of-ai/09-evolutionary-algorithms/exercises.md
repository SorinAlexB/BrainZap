# Exercises: 4.9 Evolutionary algorithms

Solutions are in [`solutions/evolution_solutions.py`](solutions/evolution_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: schema survival.** For the schema `1*0**1` over six bits, give its order and defining length, and the factor `1 − p_c δ/(n−1) − o p_m` of the schema theorem for `p_c = 0.7` and `p_m = 0.01`. Write `schema_survival_factor(schema, p_c, p_m)` and check it.
2. **Easy: tournament odds.** In a population of 5 distinct fitness values, what is the probability that the best individual wins a tournament of size 2? Of size 3? Write `tournament_win_prob(n, k, rank)` and check that the probabilities over all ranks sum to 1.
3. **Medium: travelling salesman.** Write a genetic algorithm for the shortest closed tour through 8 random cities. Represent a tour as a permutation, use order crossover (copy a slice from one parent, fill the rest in the order the cities appear in the other) and swap mutation. Compare with brute force over all 5,040 tours that start at city 0.
4. **Medium: how long does OneMax take?** Run a (1+1) evolutionary algorithm (flip each bit with probability 1/n, keep the child if it is at least as good) on OneMax for n = 25, 50, 100, 200 with 20 runs each. Does the number of evaluations grow like n ln n? Report the ratio.
5. **Hard: rank-based shaping.** Modify the ES gradient estimator so that it uses the centered ranks of the f-values instead of the values themselves. Show that, for a fixed random seed, the result is unchanged when f is replaced by any increasing function of f (for example f³ + 5), and explain why that makes ES robust to outliers in the objective.
