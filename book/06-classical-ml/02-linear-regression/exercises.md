# Exercises: 6.2 Linear regression

Solutions are in [`solutions/linreg_solutions.py`](solutions/linreg_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: residuals sum to zero.** Derive ∂L/∂wⱼ for L(w) = (1/n)Σᵢ(aᵢᵀw − yᵢ)² one coordinate at a time, and check that stacking the results gives (2/n)Aᵀ(Aw − y). Then use the normal equations to prove that when A has a column of ones the least-squares residuals sum to zero. Confirm with `residual_sum(A, y)` on the diabetes data.
2. **Easy: one input.** Write `simple_regression(x, y)` returning (intercept, slope) from the covariance-over-variance formula, and check it against `fit_qr` on random data.
3. **Medium: mini-batch SGD.** Write `fit_minibatch_sgd(A, y, lr, epochs, batch_size, seed)`: each epoch, shuffle the rows, split them into batches, and step along the gradient of each batch's MSE, with a learning rate that decays like lr/(1 + epoch). On the standardized house data from the chapter, get within 1% of the optimal training MSE.
4. **Medium: a duplicated column.** Append a copy of the BMI column to the diabetes features. What happens to `fit_normal_equations`? Write `min_norm_solution(A, y)` with the pseudoinverse, and show that its predictions equal those without the duplicate while the BMI weight is split evenly between the two copies.
5. **Hard: QR from scratch.** Write `householder_qr(A)` that returns the thin Q (n × p, orthonormal columns) and upper-triangular R (p × p) with A = QR, using Householder reflections. Use it with `back_substitution` to solve the badly conditioned polynomial problem of Step 4 and reach a relative error below 10⁻⁷.
