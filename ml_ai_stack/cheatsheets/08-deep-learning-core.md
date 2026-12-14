# Cheatsheet: Part 8, Deep learning core

## Formulas (all symbols defined)
- **Perceptron**: step(w · x + b); rule w ← w + η (y − ŷ) x; at most (R/γ)² mistakes for margin γ inside radius R (Novikoff).
- **Dense layer**: φ(X W + b), X (N, n_in), W (n_in, n_out). Output activation: identity (regression), sigmoid (binary), softmax (K classes). `nn.Linear(in, out)` stores weight (out, in).
- **Backprop**: sigmoid + cross-entropy gives dL/dz = ŷ − y; softmax + cross-entropy gives (P − Y)/N. Dense layer Z = A W + b: dW = Aᵀ dZ, dA = dZ Wᵀ, db = Σₙ dZ; elementwise dZ = dH ⊙ φ′(Z).
- **Losses**: MSE, MAE, BCE, CE are negative log-likelihoods of Gaussian, Laplace, Bernoulli, categorical. From logits: BCE = max(z, 0) − yz + ln(1 + e^(−|z|)); CE = −z_y + logsumexp(z). Initial loss about ln K. Label smoothing: smoothed target t = (1 − ε)·onehot(y) + ε/K; CE gradient p − t.
- **Initialization**: LeCun s² = 1/n_in; Glorot s² = 2/(n_in + n_out); He (ReLU) s² = 2/n_in; uniform versions use a = √3 · s. GELU = z Φ(z), SiLU = z σ(z).
- **Optimizers**: SGD θ ← θ − η g; momentum (PyTorch form) b ← β b + g, θ ← θ − η b (effective step × 1/(1 − β)). Adam: bias-corrected m̂, v̂ (by 1/(1 − β₁ᵗ), 1/(1 − β₂ᵗ)), step η m̂/(√v̂ + ε); defaults 10⁻³, 0.9, 0.999, 10⁻⁸. AdamW decays θ ← (1 − ηλ) θ outside the adaptive step.
- **Normalization backward**: dx = (1/σ̃)(dx̂ − mean(dx̂) − x̂ · mean(dx̂ · x̂)) (RMSNorm without the second term).
- **Dropout (inverted)**: kept activations × 1/(1 − p), so E[out] = x; noise variance x² p/(1 − p).
- **Schedules**: warmup η_base (t + 1)/W for t < W; cosine η_min + (η_base − η_min)(1 + cos πp)/2; clipping rescales g by min(1, c/(‖g‖ + ε)).

## Use X when
- Always gradient-check new backward code with central differences in float64 (relative error about 10⁻⁸ or smaller passes).
- Many parameters, one scalar loss: reverse-mode autodiff (forward mode computes J u per input).
- Regression: MSE (conditional mean) or MAE (conditional median); Huber for robustness. Classification: CE from logits.
- ReLU stacks: He init; sigmoid/tanh saturate (slope of sigmoid ≤ 1/4); leaky ReLU, ELU, GELU, SiLU keep a gradient for z < 0.
- AdamW as the default for Transformers and new architectures (exempt biases and normalization parameters from decay); SGD with momentum 0.9 (often Nesterov) for CNNs; retune η when switching.
- Batch norm for CNNs with large batches; layer norm or RMSNorm for Transformers.
- Debug order: look at the data, check initial loss (about ln K), overfit one batch, LR range test (take the rate at the lowest loss divided by about 10), warmup and decay, read curves and gradient norms.

## Pitfalls
- A single unit cannot compute XOR; without nonlinearity a stack of linear layers collapses to one.
- Gradients accumulate: forgetting `zero_grad` gives a growing gradient norm. Missing `eval()` gives noisy validation. Softmax before `cross_entropy` leaves a loss floor.
- PyTorch's `nn.Linear` default init variance is 1/(3 n_in): too small for deep plain ReLU stacks.
- For SGD, L2 and weight decay are the same; for Adam they are not. Mini-batch gradient variance is σ²/B (times (n − B)/(n − 1) without replacement).
- Batch norm has two modes (batch statistics in training, running averages in evaluation) and needs large enough batches. A bias before batch norm is redundant.
- A network with enough capacity that cannot overfit one batch has a wiring bug, not a hyperparameter problem.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [8.1](../book/08-deep-learning-core/01-perceptron/README.md) | The perceptron and artificial neurons | Core |
| [8.2](../book/08-deep-learning-core/02-multilayer-perceptron/README.md) | Multilayer perceptrons | Core |
| [8.3](../book/08-deep-learning-core/03-backpropagation-by-hand/README.md) | Backpropagation by hand | Core |
| [8.4](../book/08-deep-learning-core/04-autograd-from-scratch/README.md) | An autograd engine from scratch | Core |
| [8.5](../book/08-deep-learning-core/05-pytorch-essentials/README.md) | PyTorch essentials | Core |
| [8.6](../book/08-deep-learning-core/06-loss-functions/README.md) | Loss functions | Core |
| [8.7](../book/08-deep-learning-core/07-activations-and-initialization/README.md) | Activations and initialization | Core |
| [8.8](../book/08-deep-learning-core/08-optimizers/README.md) | Optimizers: SGD, momentum, Adam | Core |
| [8.9](../book/08-deep-learning-core/09-normalization/README.md) | Batch norm and layer norm | Core |
| [8.10](../book/08-deep-learning-core/10-regularization-for-deep-nets/README.md) | Regularization: dropout, weight decay, augmentation | Core |
| [8.11](../book/08-deep-learning-core/11-training-recipes-and-debugging/README.md) | Training recipes and debugging | Core |

[Part README](../book/08-deep-learning-core/README.md). Core = Fast track; Deep = Full track only.

