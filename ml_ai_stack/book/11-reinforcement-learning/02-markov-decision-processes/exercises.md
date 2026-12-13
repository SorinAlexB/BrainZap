# Exercises: 11.2 Markov decision processes

Solutions are in [`solutions/mdp_core_solutions.py`](solutions/mdp_core_solutions.py) and are checked by [`tests/test_mdp_core.py`](tests/test_mdp_core.py). Try each one before you look.

1. **Easy: returns at every step.** An episode gives rewards 1, 0, 2, −1 and γ = 0.5. Compute G_0, G_1, G_2, G_3 by hand using G_t = R_{t+1} + γ G_{t+1}, working backwards. Then write `all_returns(rewards, gamma)` that returns all of them in one backward pass.
2. **Easy: the two-state example for any γ.** Redo Step 1 by hand with a general γ and show v0 = 2 / (1 − 0.5γ − 0.5γ²). Write `two_state_values(gamma)` and check it against `np.linalg.solve` for several γ. What happens as γ → 1, and why?
3. **Medium: a policy that never ends.** Evaluate the deterministic policy "always move up" on the 4 × 4 grid. Show that with γ = 1 the linear system is singular, and explain why in terms of the return. With γ = 0.9, predict the value of cell 1 and of cell 12 before computing them with `always_up_values`.
4. **Medium: the successor matrix.** M = (I − γ P_π)⁻¹ has an interpretation: M[s, s′] is the expected discounted number of visits to s′ starting from s. Show that each row of M sums to 1 / (1 − γ) and that v_π = M r_π. Check the interpretation with a simulation (`mc_discounted_visits`).
5. **Hard: why iteration works.** Let T v = r_π + γ P_π v. Prove that ‖T u − T w‖_∞ ≤ γ ‖u − w‖_∞ for any two vectors u and w (T is a γ-contraction in the max norm). Check the inequality numerically on a random MDP with `bellman_contraction_ratio`. This is the reason the iterative methods of [11.3](../03-dynamic-programming-for-rl/README.md) converge.
