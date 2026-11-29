# Cheatsheet: Part 7, Statistical learning theory and probabilistic models

Only 7.5 (EM and Gaussian mixtures) is Core; the rest are Deep.

## Formulas (all symbols defined)
- **PAC** (H hypothesis class, ε error, δ failure probability, m samples): finite H, realizable: m ≥ (ln|H| + ln(1/δ))/ε. Agnostic: m ≥ 2 ln(2|H|/δ)/ε².
- **VC dimension**: H shatters C if it realizes all 2^|C| labellings. Thresholds 1, intervals 2, half-planes in ℝ² 3 (half-spaces in ℝ^d: d + 1). Sauer-Shelah: τ_H(m) ≤ Σ_{i≤d} C(m, i) ≤ (em/d)^d. With probability 1 − δ, L_D(h) ≤ L_S(h) + sqrt(2d ln(em/d)/m) + sqrt(ln(1/δ)/(2m)).
- **Kernels**: every Gram matrix is symmetric PSD; ⟨f, k(·, x)⟩ = f(x). Kernel ridge: α = (K + λI)⁻¹y, f(x) = Σαᵢk(x, xᵢ).
- **Bayesian network**: p(x) = Πᵢ p(xᵢ | pa(xᵢ)).
- **GMM**: p(x) = Σₖ πₖ N(x | μₖ, Σₖ); responsibilities r_nk = p(z_n = k | x_n); M-step πₖ = Nₖ/N. log p(x | θ) = ELBO(q, θ) + KL(q ‖ p(z | x, θ)).
- **HMM**: p(z, x) = π_{z₁} B_{z₁}(x₁) Π_t A_{z_{t−1}z_t} B_{z_t}(x_t); forward α_t(j) = B_j(x_t) Σᵢ α_{t−1}(i) Aᵢⱼ, O(TK²).
- **GP**: posterior mean K*ᵀ(K + sn2·I)⁻¹y, cov K** − K*ᵀ(K + sn2·I)⁻¹K*; log marginal likelihood −½yᵀK_y⁻¹y − ½ log det K_y − (n/2) log 2π.
- **MCMC**: MH acceptance min(1, p̃(x')q(x | x')/(p̃(x)q(x' | x))); ESS = N/τ with τ = 1 + 2Σρ_t.
- **VI**: log p(x) = L(q) + KL(q ‖ p(z | x)); ELBO L(q) = E_q[log p(x, z)] − E_q[log q]; reparameterization z = m + s ε.

## Use X when
- Bounding sample size for a finite class: the PAC bounds; infinite classes: VC dimension. Bounds are worst-case and usually loose.
- Non-linear model from a linear method with a PSD similarity: the kernel trick and kernel ridge regression (O(n³); tune λ and the bandwidth).
- Many variables with sparse dependencies: a Bayesian network; variable elimination for exact queries when the largest intermediate table is small, MCMC or variational inference otherwise.
- Latent-class clustering with soft assignments: EM/GMM (restart, regularize covariances, choose K with BIC).
- Posterior over a variable with intractable normalizer: MCMC for accuracy, variational inference for speed.
- Sequence with hidden state: HMM (Viterbi for best path, posterior decoding for per-position accuracy).
- Small data regression with uncertainty: GP (O(n³) once; sparse approximations beyond a few thousand points).
- Discrete latent in VI: score-function estimator; continuous: reparameterization.

## Pitfalls
- EM converges to a stationary point, often local; the GMM likelihood is unbounded.
- Gibbs struggles with strongly correlated coordinates. Run several dispersed chains, discard warm-up, require split R̂ below 1.01. Acceptance about 0.44 in 1-D, 0.234 in high dimension.
- Mean-field VI recovers means but under-states variance; KL(q ‖ p) is mode-seeking, KL(p ‖ q) mass-covering.
- Exact inference in graphical models is NP-hard in general; d-separation implies independence in every distribution over the graph.
- HMM forward pass: scale each step and add log c_t.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [7.1](../book/07-statistical-learning-theory/01-pac-learning/README.md) | PAC learning | Deep |
| [7.2](../book/07-statistical-learning-theory/02-vc-dimension-and-generalization/README.md) | VC dimension and generalization bounds | Deep |
| [7.3](../book/07-statistical-learning-theory/03-kernels-and-rkhs/README.md) | Kernels and RKHS | Deep |
| [7.4](../book/07-statistical-learning-theory/04-probabilistic-graphical-models/README.md) | Probabilistic graphical models | Deep |
| [7.5](../book/07-statistical-learning-theory/05-em-and-gaussian-mixtures/README.md) | EM and Gaussian mixture models | Core |
| [7.6](../book/07-statistical-learning-theory/06-hidden-markov-models/README.md) | Hidden Markov models | Deep |
| [7.7](../book/07-statistical-learning-theory/07-gaussian-processes/README.md) | Gaussian processes | Deep |
| [7.8](../book/07-statistical-learning-theory/08-mcmc/README.md) | Markov chain Monte Carlo | Deep |
| [7.9](../book/07-statistical-learning-theory/09-variational-inference/README.md) | Variational inference | Deep |

[Part README](../book/07-statistical-learning-theory/README.md). Core = Fast track; Deep = Full track only.

