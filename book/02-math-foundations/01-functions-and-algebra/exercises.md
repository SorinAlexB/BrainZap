# Exercises: 2.1 Functions, algebra, and notation

Solutions are in [`solutions/algebra_notation_solutions.py`](solutions/algebra_notation_solutions.py) and are checked by the tests. Work each one on paper first, then check it in Python.

1. **Easy: rules by hand.** Simplify without a calculator: (a) ln(e³ · e⁻¹), (b) log₂(8 · 32), (c) ln(√e), (d) Σᵢ₌₁⁴ (2i + 1), (e) Πᵢ₌₁³ 2ⁱ. Then write `hand_answers()` returning the five numbers and check them against `math`.
2. **Easy: a sigmoid identity.** Prove σ(−z) = 1 − σ(z) with algebra (start from the definition and multiply top and bottom by eᶻ). Use it to explain why logit(1 − p) = −logit(p).
3. **Medium: invert softplus.** The softplus function s(x) = ln(1 + eˣ) is a smooth version of max(0, x). Find its domain and range, then derive its inverse by solving y = s(x) for x. Implement `softplus(x)` and `softplus_inverse(y)` and check the round trip on several values. Which inputs y does the inverse reject, and why?
4. **Medium: a shortcut for squared deviations.** Using the Σ rules, prove Σᵢ (xᵢ − x̄)² = Σᵢ xᵢ² − n·x̄². Implement `sum_sq_dev_direct(xs)` and `sum_sq_dev_shortcut(xs)` and check that they agree on random data.
5. **Hard: a learning-rate schedule.** Exponential decay sets the learning rate at step t to η_t = η₀·γᵗ with 0 < γ < 1. (a) Use logarithms to find the smallest integer t with η_t ≤ η_min. Watch the direction of the inequality when you divide by ln γ. (b) Derive the closed form Σₜ₌₀^(T−1) γᵗ = (1 − γᵀ)/(1 − γ) by multiplying the sum by γ and subtracting. Implement `steps_to_reach(eta0, gamma, eta_min)` and `geometric_sum(gamma, T)` and test both against brute-force loops.
