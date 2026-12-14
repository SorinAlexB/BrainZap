# Exercises: 3.14 Information theory: entropy, cross-entropy, KL

Solutions are in [`solutions/information_theory_solutions.py`](solutions/information_theory_solutions.py) and are checked by the tests. Derivations are in the module docstring. Try each one before you look.

1. **Easy: binary entropy.** Write `binary_entropy(theta, base=2)`. Show by differentiating that it is maximized at θ = 1/2, and evaluate it at θ = 0.9 and θ = 0.99.
2. **Easy: perplexity.** A language model assigns log-probabilities (natural log) to each token of a test text. Write `perplexity(token_log_probs)` = exp(−mean log-probability). What is the perplexity of a model that spreads probability uniformly over a vocabulary of V tokens?
3. **Medium: KL between Gaussians.** Derive KL(N(μ₁, σ₁²)‖N(μ₂, σ₂²)) = log(σ₂/σ₁) + (σ₁² + (μ₁ − μ₂)²)/(2σ₂²) − ½. Write `gaussian_kl(m1, s1, m2, s2)` and check it with numerical integration (`scipy.integrate.quad`) and with `torch.distributions.kl_divergence`. This formula is the KL term of every variational autoencoder.
4. **Medium: information gain.** Write `information_gain(labels, mask)`: the entropy of the labels minus the size-weighted entropy of the labels on each side of a boolean split. Show numerically that it equals the mutual information between the split and the label (`sklearn.metrics.mutual_info_score`).
5. **Hard: forward versus reverse KL.** Let p be an equal mixture of N(−3, 0.7²) and N(3, 0.7²), discretized on a grid. Write `fit_gaussian_kl(p, x, direction, mus, sigmas)` that grid-searches the single Gaussian q minimizing KL(p‖q) (`"forward"`) or KL(q‖p) (`"reverse"`). Which one sits between the peaks, and which one picks a peak? Explain using which distribution each KL averages over.
