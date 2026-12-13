# Exercises: 6.13 Support vector machines and kernels

Solutions are in [`solutions/svm_solutions.py`](solutions/svm_solutions.py) and are checked by [`tests/test_svm.py`](tests/test_svm.py).

1. **Easy: margins by hand.** For the candidate classifier w = (1, −1), b = 0, compute y·f(x) and the hinge loss for the points (2, 0) and (1, 0) with label +1, (0, 0.5) with label +1, and (0, 1) with label −1. What is the soft-margin objective with C = 1? Which points could have α > 0 if this were the optimal solution, and why?
2. **Easy: primal weights from the dual.** Write `weights_from_dual(dual_coef, support_vectors)` that returns w = Σ αᵢyᵢxᵢ. Check it against `SVC(kernel="linear").coef_` on the standardized breast cancer data.
3. **Medium: the degree-2 feature map in any dimension.** Write `poly2_feature_map(x)` such that `poly2_feature_map(x) @ poly2_feature_map(z) == (x @ z + 1) ** 2` for vectors of any length d. How many features does it produce for d = 30, and how does that compare with the cost of evaluating the kernel?
4. **Medium: stochastic Pegasos.** Write `pegasos(X, y, lam, n_epochs, seed)` that updates w on one random row per step with step size 1/(λt) and returns the average of the second half of the iterates. Show that its objective gets within 5% of the `SVC(kernel="linear")` optimum on the breast cancer data. Why average the iterates instead of returning the last one?
5. **Hard: not every similarity is a kernel.** Write `is_psd(K)` and `sigmoid_kernel(A, B, gamma, coef0)` = tanh(γ·a·b + c). Find a set of points for which the sigmoid kernel matrix has a negative eigenvalue, while the RBF and polynomial kernel matrices on the same points are positive semidefinite. What goes wrong in the SVM dual if K is not PSD?
