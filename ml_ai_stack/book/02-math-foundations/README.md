# Part 2: Math foundations

This part gives you the mathematics that machine learning leans on, in the order you need it. You start with functions and notation, then build linear algebra: vectors, matrices, linear systems, norms and projections, eigenvalues and the SVD. Calculus follows: derivatives, gradients, the chain rule and Jacobians, matrix calculus, Taylor series and integrals. Optimization and gradient descent tie both halves together, and a chapter on numerical stability shows how the formulas break on a real computer. Fourteen chapters are Core; five are Deep (matrix calculus, Taylor series, convexity, linear maps and change of basis, and linear and quadratic programming with duality).

## What you will be able to do

- Read and write the notation used in ML papers: sums, products, functions, vectors and matrices.
- Multiply matrices, solve linear systems and say when an inverse exists.
- Compute norms, projections, eigendecompositions and the SVD, and say what each tells you about a matrix.
- Differentiate by hand and with the chain rule, compute gradients and Jacobians, and check them numerically.
- Run gradient descent, choose a step size, and see why convexity makes optimization easy.
- Spot overflow, underflow and cancellation, and rewrite a formula to avoid them.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 2.1 | [Functions, algebra, and notation](01-functions-and-algebra/README.md) | Core | ~60 min |
| 2.2 | [Vectors](02-vectors/README.md) | Core | ~60 min |
| 2.3 | [Matrices and linear maps](03-matrices-and-linear-maps/README.md) | Core | ~75 min |
| 2.4 | [Linear systems and inverses](04-linear-systems-and-inverses/README.md) | Core | ~75 min |
| 2.5 | [Vector spaces, basis, and rank](05-vector-spaces-basis-rank/README.md) | Core | ~75 min |
| 2.6 | [Norms, inner products, and projections](06-norms-inner-products-projections/README.md) | Core | ~80 min |
| 2.7 | [Eigenvalues and eigenvectors](07-eigenvalues-and-eigenvectors/README.md) | Core | ~80 min |
| 2.8 | [Singular value decomposition](08-singular-value-decomposition/README.md) | Core | ~85 min |
| 2.9 | [Derivatives](09-derivatives/README.md) | Core | ~75 min |
| 2.10 | [Partial derivatives and gradients](10-partial-derivatives-and-gradients/README.md) | Core | ~60 min |
| 2.11 | [The chain rule and Jacobians](11-chain-rule-and-jacobians/README.md) | Core | ~75 min |
| 2.12 | [Matrix calculus](12-matrix-calculus/README.md) | Deep | ~80 min |
| 2.13 | [Taylor series and approximation](13-taylor-series-and-approximation/README.md) | Deep | ~70 min |
| 2.14 | [Integrals and areas](14-integrals/README.md) | Core | ~60 min |
| 2.15 | [Optimization and gradient descent](15-gradient-descent/README.md) | Core | ~75 min |
| 2.16 | [Convexity, Lagrange multipliers, KKT](16-convexity-and-constrained-optimization/README.md) | Deep | ~90 min |
| 2.17 | [Numerical stability in practice](17-numerical-stability/README.md) | Core | ~70 min |
| 2.18 | [Linear maps and change of basis](18-linear-maps-and-change-of-basis/README.md) | Deep | ~80 min |
| 2.19 | [Linear and quadratic programming and convex duality](19-lp-qp-and-convex-duality/README.md) | Deep | ~90 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (2.12, 2.13, 2.16, 2.18, 2.19); nothing in a Core chapter depends on them.

## Placement check

This part assumes high-school algebra and functions, plus Part 0 (Python and NumPy). If you can multiply matrices, find eigenvalues, take gradients with the chain rule and have run gradient descent by hand, take [placement.yaml](placement.yaml) (10 questions, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** skip the Core chapters you already know (the Deep chapters 2.12, 2.13, 2.16, 2.18 and 2.19 are optional; read them if matrix calculus, Taylor series, KKT conditions, change of basis or duality are new), then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (12 questions covering the Core chapters; the Deep chapters 2.18 and 2.19 are appended after 2.17 and carry their own quizzes instead) from memory. With 10 or more right, go on to [Part 3: Probability and statistics](../03-probability-and-statistics/01-probability-basics/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 3: Probability and statistics](../03-probability-and-statistics/01-probability-basics/README.md) uses vectors, matrices, derivatives and integrals directly. [Part 6](../06-classical-ml/01-what-is-learning/README.md) uses least squares, PCA and gradient descent, and [Part 8](../08-deep-learning-core/01-perceptron/README.md) uses the chain rule, Jacobians and numerical stability for backpropagation.
