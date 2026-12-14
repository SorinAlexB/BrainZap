# Exercises: 11.4 Monte Carlo and temporal-difference learning

Solutions are in [`solutions/mc_td_solutions.py`](solutions/mc_td_solutions.py) and are checked by [`tests/test_mc_td.py`](tests/test_mc_td.py). Try each one before you look.

1. **Easy: TD errors by hand.** On the random walk all values start at 0.5 (exits at 0). The first episode goes C → D → E → right exit. With α = 0.1, compute the TD error of each step and the values after the episode. Which values changed, and what does that say about how information travels in TD(0)? Write `td_errors(states, rewards, V, gamma)` to check.
2. **Medium: the MC error is a sum of TD errors.** Prove G_t − V(S_t) = Σ_k γ^k δ_{t+k} when V is held fixed during the episode, then check it numerically for a random V and random rewards with `mc_error_from_td_errors`.
3. **Medium: first-visit Monte Carlo.** Implement `first_visit_mc(env, episodes)`, which averages only the return after the first visit to each state in each episode. Show it converges to the true random-walk values.
4. **Hard: batch updating.** Collect 30 random-walk episodes once and keep reusing them. Batch MC repeatedly moves each V(s) toward the returns in the batch until nothing changes; batch TD does the same with TD targets. Show that batch TD converges to the values of the maximum-likelihood Markov model fitted to the batch (`certainty_equivalence`), and batch MC to the average observed returns. Why is the TD answer usually the better prediction for new episodes?
5. **Hard: Expected SARSA.** Replace Q(S′, A′) in the SARSA target with its expectation under the ε-greedy policy, Σ_a π(a|S′) Q(S′, a). Implement `expected_sarsa` on the cliff and show that it reaches the goal without touching the cliff. Explain why its updates have lower variance than SARSA's.
