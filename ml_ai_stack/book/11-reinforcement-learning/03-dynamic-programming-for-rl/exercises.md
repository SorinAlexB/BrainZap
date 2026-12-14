# Exercises: 11.3 Dynamic programming: value and policy iteration

Solutions are in [`solutions/dp_rl_solutions.py`](solutions/dp_rl_solutions.py) and are checked by [`tests/test_dp_rl.py`](tests/test_dp_rl.py). Try each one before you look.

1. **Easy: in-place updates.** Write `gauss_seidel_evaluation(mdp, pi)`, which updates `v[s]` one state at a time so later states in the same sweep already see the new values. Check that it reaches the same values as the synchronous version on the 4 × 4 grid, and compare the number of sweeps.
2. **Easy: choosing the threshold.** You need value iteration's values within 10⁻³ of v* with γ = 0.99. Using ‖v_{k+1} − v*‖_∞ ≤ γ / (1 − γ) · ‖v_{k+1} − v_k‖_∞, what change threshold θ guarantees it? Write `theta_for_error(eps, gamma)` and verify on FrozenLake.
3. **Medium: modified policy iteration.** Between two greedy improvements, run only m sweeps of evaluation instead of evaluating to convergence. Implement `modified_policy_iteration(mdp, m)`, show it reaches v* for m = 1, 3 and 20, and explain why m = 1 is value iteration.
4. **Medium: the best you can do on ice.** With γ = 1 and reward 1 only at the goal, v*(start) is the highest achievable probability of reaching the goal. Write `max_success_probability(desc)` using value iteration and show that for the 4 × 4 map it is 14/17, the same as the γ = 0.99 policy achieves.
5. **Hard: value iteration on q.** Write `q_value_iteration(mdp)` that iterates q ← R + γ P max_a q directly on the (S × A) table. Prove that this operator is also a γ-contraction in the max norm, and check that max_a q equals the v* from value iteration. (This is the update that Q-learning in [11.5](../05-q-learning-and-dqn/README.md) performs from samples.)
