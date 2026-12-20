# Exercises: 11.10 n-step methods, eligibility traces and function approximation

Solutions are in [`solutions/rl_traces_solutions.py`](solutions/rl_traces_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the weights of the λ-return.** Write `lambda_weights(lam, T)` and check that they sum to 1. For λ = 0.9, how much weight goes to returns longer than 10 steps?
2. **Hard: true online TD(λ).** Write `dutch_td_lambda(lam, alpha)` with dutch traces (van Seijen and Sutton 2014). Rerun the table of step 2: does it diverge where accumulating traces did?
3. **Medium: other linear features.** Write `polynomial_features(s)` and `fourier_features(s)`, and learn the 1,000-state walk with gradient Monte Carlo. Which basis converges faster, and why do polynomials need small steps?
4. **Medium: least-squares TD.** Write `lstd(feature_fn, episodes)`, which solves for the TD fixed point directly. Compare its error and its cost with semi-gradient TD for state aggregation and for Fourier features.
5. **Discussion: why DQN needs a target network.** Map the three ingredients of the deadly triad onto DQN. Which one does the target network weaken, and which one does experience replay make worse?
