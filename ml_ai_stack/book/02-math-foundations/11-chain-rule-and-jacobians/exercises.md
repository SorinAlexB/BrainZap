# Exercises: 2.11 The chain rule and Jacobians

Solutions are in [`solutions/chain_jacobians_solutions.py`](solutions/chain_jacobians_solutions.py) and are checked by the tests. Check every hand result with `numerical_jacobian` or `numerical_hessian` from [`src/chain_jacobians.py`](src/chain_jacobians.py).

1. **Easy: a 2 × 2 Jacobian.** For f(x, y) = (x²y, 5x + sin y), write the Jacobian by hand. Implement `exercise1_jacobian(v)`.
2. **Easy: the chain rule along a path.** Let f(x, y) = xy, x = eᵗ, y = t². Compute df/dt with the chain rule, then by substituting first. Implement `exercise2_dfdt(t)`.
3. **Medium: find and classify stationary points.** For f(x, y) = x³ − 3x + y² − 2y, find every point where ∇f = 0 and classify each with the Hessian. Return a list of (point, kind) from `exercise3_stationary_points()`.
4. **Medium: the softmax Jacobian.** softmax(z)ᵢ = e^(zᵢ) / Σₖ e^(zₖ). Show that ∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ), where δᵢⱼ is 1 if i = j and 0 otherwise, so J = diag(p) − ppᵀ. Explain why every column of J sums to 0. Implement `softmax_jacobian(z)`.
5. **Hard: backprop for a batch.** Extend `mlp_backward` to a batch: X has shape (n, d), y has shape (n,), and the loss is the mean squared error over the batch. Implement `mlp_batch_loss_and_grads(params, X, y)` returning (loss, grads) and check it against PyTorch. Hint: the gradient of a mean is the mean of the per-example gradients, and the per-example outer products add up to a matrix product.
6. **Hard: why reverse mode.** A chain of Jacobians J₁ J₂ ... J_k is multiplied either left to right or right to left. Multiplying an (a × b) by a (b × c) matrix costs a·b·c multiplications. Write `chain_cost(shapes, order)` for a list of (rows, cols) shapes and order `"left"` or `"right"`. For a scalar loss of a 1,000-dimensional input through two 1,000 × 1,000 layers, shapes [(1, 1000), (1000, 1000), (1000, 1000)], compare the costs.
