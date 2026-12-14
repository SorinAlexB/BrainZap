# Exercises: 9.13 State-space models and Mamba

Solutions are in [`solutions/ssm_solutions.py`](solutions/ssm_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: scalar ZOH.** For x' = −a x + u with a > 0, derive the zero-order-hold Ā and B̄ by hand and implement `scalar_zoh(a, delta)`. Then implement `half_life_steps(a, delta)`, the number of steps after which Āᵏ = 1/2. What happens to it when you halve Δ?
2. **Easy: DC gain.** The kernel of the scalar system is K_j = c Āʲ B̄. Sum it (a geometric series) and implement `dc_gain(a, delta, c)`. Show it equals c / a for every Δ, and say why that is sensible.
3. **Medium: Euler versus ZOH.** Implement `spectral_radius_euler_vs_zoh(a, delta)` returning |Ā| for forward Euler and for ZOH. For a = 5 find the largest Δ for which Euler is stable, and explain why ZOH never needs such a limit.
4. **Medium: Δ as a resolution knob.** Write `output_at_rate(a, b, c, delta, t_end, freq)` that samples sin(2π·freq·t) with step Δ and runs the ZOH recurrence. Show that Δ = 0.02 and Δ = 0.01 give nearly the same outputs at the shared times, and explain why they are not exactly equal.
5. **Hard: a selective SSM that is secretly an LTI system.** If Δ, B and C do not depend on t, a one-channel selective SSM is a convolution. Write `selective_kernel(delta, a, b, c, length)` for the kernel K_j = Σₙ cₙ exp(Δ aₙ)ʲ Δ bₙ and verify it against the impulse response of `selective_ssm`. Then explain which of the three ingredients (Δ, B, C) you would make input-dependent to let the model ignore a token, and why.
