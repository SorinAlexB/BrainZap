# Exercises: 2.19 LP, QP and convex duality

Solutions are in [`solutions/convex_duality_solutions.py`](solutions/convex_duality_solutions.py) and are checked by the tests. Helpers are in [`src/convex_duality.py`](src/convex_duality.py).

1. **Easy: the minimax inequality.** For the payoff table [[3, 1, 4], [2, 5, 0]] (rows are x, columns are y) compute max_y min_x and min_x max_y by hand, then with `minimax_gap`. Is there a saddle point? Write `has_saddle_point(Phi)` returning True exactly when the two numbers are equal.
2. **Easy: dual of a small LP.** Minimize x₁ + 2x₂ subject to x₁ + x₂ ≥ 2, x₁ ≥ 0, x₂ ≥ 0. Rewrite it as min cᵀx s.t. Ax ≤ b, write the dual, solve both with `lp_primal` and `lp_dual`, and check complementary slackness. Implement `small_lp_duality()` returning (x, lam, p_star, d_star).
3. **Medium: a conjugate by hand.** Show that the conjugate of f(x) = |x| (one variable) is 0 on [−1, 1] and +∞ outside, and that the conjugate of f(x) = x⁴/4 is f\*(s) = ¾|s|^(4/3). Implement `quartic_conjugate(s)` and compare it with `conjugate_grid` on a fine grid.
4. **Medium: projection onto a half-space by duality.** Minimize ½‖x − v‖² subject to aᵀx ≤ c. Write the dual function (it has one variable λ ≥ 0), solve it in closed form, and recover x = v − λa. Implement `project_halfspace(v, a, c)`, and verify against `qp_primal` with Q = I.
5. **Hard: the convex envelope.** Use `biconjugate_grid` to compute the convex envelope of f(x) = min((x − 1)², (x + 1)²) on [−2, 2]. Where does it differ from f, and what is its value at 0? Implement `convex_envelope(f, grid)` and explain why the envelope is the best convex under-estimator (a statement about f\*\*).
