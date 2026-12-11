# Cheatsheet: Part 2, Math foundations

Linear algebra, calculus and optimization for machine learning.

## Formulas
- **Dot product** x · y = Σ xᵢyᵢ = ‖x‖‖y‖ cos θ; ‖x‖ = √(Σ xᵢ²) is the length. For unit vectors, ‖x − y‖² = 2 − 2 cos θ. Cauchy–Schwarz: |⟨x, y⟩| ≤ ‖x‖‖y‖.
- **Matrix product** (AB)ᵢⱼ = Σₖ aᵢₖbₖⱼ, shapes (m×k)(k×n) → m×n, cost m·k·n; (AB)ᵀ = BᵀAᵀ. A dense layer is y = Wx + b, W of shape (out, in); a batch is X Wᵀ + b. det [a b; c d] = ad − bc.
- **Elimination**: PA = LU (P a row-permutation matrix, L unit lower triangular, U upper triangular) in about (2/3)n³ operations, each extra right-hand side about 2n². Rank + nullity = number of columns; rank(XᵀX) = rank(X).
- **Projection** onto the column space of A: solve AᵀA x̂ = Aᵀb; onto a line, p = (aᵀx/aᵀa)a. Least squares via QR: R x̂ = Qᵀb.
- **Eigen**: Av = λv; roots of det(A − λI) = 0 (2×2: λ² − tr(A)λ + det(A) = 0). Symmetric: A = QΛQᵀ. Rayleigh quotient xᵀAx/xᵀx lies between λₙ and λ₁. Power iteration error shrinks by |λ₂/λ₁| per step.
- **SVD** A = UΣVᵀ; ‖A‖₂ = σ₁, ‖A‖_F = √Σσᵢ², κ(A) = σ₁/σₙ, κ(AᵀA) = κ(A)². Best rank-k approximation (Eckart–Young) has spectral error σₖ₊₁. PCA variances are σᵢ²/(n − 1) of the centred data.
- **Derivatives**: f′(x) = lim_{h→0} [f(x + h) − f(x)]/h; σ′ = σ(1 − σ); tanh′ = 1 − tanh². Chain rule: J_(g∘f)(x) = J_g(f(x)) J_f(x) (J = Jacobian, one row per output). MSE gradient ∇L(w) = (2/n) Xᵀ(Xw − y).
- **Matrix calculus** (gradient has the shape of X): ∇(xᵀAx) = (A + Aᵀ)x; ∇‖Ax − b‖² = 2Aᵀ(Ax − b); ∇_z cross-entropy(softmax(z), y) = softmax(z) − y. Linear layer Y = XWᵀ + b, with G = ∂L/∂Y the gradient arriving from above: ∂L/∂X = GW, ∂L/∂W = GᵀX, ∂L/∂b = column sums of G.
- **Taylor**: Tₙ(x) = Σₖ f⁽ᵏ⁾(a)(x − a)ᵏ/k!; f(x + h) ≈ f(x) + ∇f(x)ᵀh + ½hᵀH(x)h (H = Hessian, the matrix of second partials). Descent lemma: if f is L-smooth (its Hessian has largest eigenvalue at most L), any 0 < η < 2/L decreases f. Newton step h = −H⁻¹∇f.
- **Integrals**: midpoint and trapezoid errors O(1/n²); Monte Carlo ∫_Ω f ≈ V × mean of f at N uniform points in the region Ω of volume V, standard error V σ_f/√N in any dimension (σ_f = standard deviation of f over Ω).
- **Gradient descent**: x ← x − η∇f(x); for a quadratic with Hessian eigenvalues between μ (smallest) and L (largest), converges iff 0 < η < 2/L; best fixed rate 2/(μ + L), per-step factor (κ − 1)/(κ + 1), κ = L/μ. Heavy-ball with momentum coefficient β: v ← βv − η∇f, x ← x + v (PyTorch's buffer b = −v/η).
- **Stable softmax**: logsumexp(z) = m + log Σ e^(zᵢ − m), m = max z; log_softmax = z − logsumexp(z); BCE from logits = softplus(z) − yz.
- **KKT** for constraints gᵢ ≤ 0 with multipliers μᵢ: stationarity, feasibility, μᵢ ≥ 0, μᵢgᵢ = 0.

## When to use what
- Solving Ax = b: `np.linalg.solve`, never `inv(A) @ b`. Least squares: `lstsq` or QR, not the normal equations (they square κ).
- PCA: a library SVD of the centred data, never through AᵀA. Rank needs a tolerance numerically.
- Grids for low-dimensional integrals, Monte Carlo for high-dimensional ones. Forward differences use h ≈ 10⁻⁸, central h ≈ 10⁻⁵.
- Badly scaled features make κ large: standardize.
- Convex problem with Slater's condition: KKT is necessary and sufficient.

## Pitfalls
- ln(x + y) has no rule. An inverse exists only for one-to-one functions. A kink like |x| at 0 has no derivative.
- Matrix multiplication is associative but not commutative. Use partial pivoting in elimination.
- Check every hand-derived gradient against central differences or `torch.autograd`.
- Neural network losses are not convex (least squares, logistic and hinge losses, norms and logsumexp are).
- Lagrange multiplier sign depends on how the constraint is written.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [2.1](../book/02-math-foundations/01-functions-and-algebra/README.md) | Functions, algebra, and notation | Core |
| [2.2](../book/02-math-foundations/02-vectors/README.md) | Vectors | Core |
| [2.3](../book/02-math-foundations/03-matrices-and-linear-maps/README.md) | Matrices and linear maps | Core |
| [2.4](../book/02-math-foundations/04-linear-systems-and-inverses/README.md) | Linear systems and inverses | Core |
| [2.5](../book/02-math-foundations/05-vector-spaces-basis-rank/README.md) | Vector spaces, basis, and rank | Core |
| [2.6](../book/02-math-foundations/06-norms-inner-products-projections/README.md) | Norms, inner products, and projections | Core |
| [2.7](../book/02-math-foundations/07-eigenvalues-and-eigenvectors/README.md) | Eigenvalues and eigenvectors | Core |
| [2.8](../book/02-math-foundations/08-singular-value-decomposition/README.md) | Singular value decomposition | Core |
| [2.9](../book/02-math-foundations/09-derivatives/README.md) | Derivatives | Core |
| [2.10](../book/02-math-foundations/10-partial-derivatives-and-gradients/README.md) | Partial derivatives and gradients | Core |
| [2.11](../book/02-math-foundations/11-chain-rule-and-jacobians/README.md) | The chain rule and Jacobians | Core |
| [2.12](../book/02-math-foundations/12-matrix-calculus/README.md) | Matrix calculus | Deep |
| [2.13](../book/02-math-foundations/13-taylor-series-and-approximation/README.md) | Taylor series and approximation | Deep |
| [2.14](../book/02-math-foundations/14-integrals/README.md) | Integrals and areas | Core |
| [2.15](../book/02-math-foundations/15-gradient-descent/README.md) | Optimization and gradient descent | Core |
| [2.16](../book/02-math-foundations/16-convexity-and-constrained-optimization/README.md) | Convexity, Lagrange multipliers, KKT | Deep |
| [2.17](../book/02-math-foundations/17-numerical-stability/README.md) | Numerical stability in practice | Core |

[Part README](../book/02-math-foundations/README.md). Core = Fast track; Deep = Full track only.

