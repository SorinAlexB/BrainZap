# Exercises: 2.13 Taylor series and approximation

Solutions are in [`solutions/taylor_approx_solutions.py`](solutions/taylor_approx_solutions.py) and are checked by the tests. Helpers are in [`src/taylor_approx.py`](src/taylor_approx.py).

1. **Easy: cosine.** Write the degree-4 Taylor polynomial of cos x around 0 and evaluate it at x = 0.5. Use Lagrange's remainder to bound the error. (Hint: the x⁵ coefficient is 0, so T₄ = T₅ and you may use the n = 5 remainder.) Implement `cos_taylor(x, n)` and `cos_error_bound(x)`.
2. **Easy: a square root by hand.** Use the linear approximation of √(1 + x) at 0 to estimate √1.1. Bound the error with the n = 1 remainder and compare with the true error. Implement `sqrt_linear(x)` and `sqrt_linear_bound(x)` for x ≥ 0.
3. **Medium: a two-variable expansion.** Derive the second-order Taylor polynomial of f(x, y) = e^(x + 2y) around (0, 0). Implement `exp_x2y_quadratic(h)` and show numerically that the error shrinks like ‖h‖³.
4. **Medium: the safe step on a quadratic.** For f(x) = ½xᵀAx with A symmetric positive definite, show that f(x − η∇f(x)) < f(x) for every x ≠ 0 if and only if 0 < η < 2/λ_max(A). Implement `max_safe_step(A)` and `step_decreases(A, x, eta)`.
5. **Hard: when Newton fails.** Minimize f(x) = log(eˣ + e⁻ˣ), whose minimum is at x = 0. Show that f'(x) = tanh x, f''(x) = 1 − tanh² x, and that Newton's update is x ← x − sinh(2x)/2. Run it from x₀ = 0.5 and from x₀ = 1.5 and explain what you see in terms of the quadratic model. Implement `newton_logcosh(x0, steps)`.
