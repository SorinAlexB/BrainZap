# Exercises: 6.1 What learning from data means

Solutions are in [`solutions/learning_setup_solutions.py`](solutions/learning_setup_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the noise floor.** For y = sin(2πx) + ε with ε ~ Normal(0, 0.5²), what is the risk (expected squared error) of the perfect predictor h(x) = sin(2πx)? Derive it, then confirm it with a Monte Carlo estimate `risk_of_true_function(noise)`.
2. **Easy: overlap sets the floor.** Write `bayes_error_by_gap(gaps)` returning the Bayes error of two equal-prior classes X | Y=k ~ Normal(μ_k, 1) with μ₀ = 0 and μ₁ = gap, for each gap in a list. What happens at gap 0, and as the gap grows?
3. **Medium: stratified split.** A data set has 950 negatives and 50 positives. A plain random 20% test split can contain noticeably fewer or more than 10 positives. Write `stratified_split(y, test_size, seed)` that returns train and test index arrays in which every class is split in the same proportion.
4. **Medium: how big a test set?** Your model's accuracy is about 0.9. How many test examples do you need for a 95% interval of ±0.01? Write `n_test_for_margin(accuracy, margin)`.
5. **Hard: training error is optimistic, by how much?** (a) When the model class contains the truth, least squares with p parameters satisfies E[train MSE] = σ²(n − p)/n. Check it by simulation with `average_train_mse_linear_truth(n, degree)` for y = 1 + 2x + ε, σ = 1. (b) On the sine problem with n = 30, write `optimism(degree)` that averages R(ĥ) − R̂_train(ĥ) over many training sets. Compare degrees 3, 5 and 8: the gap is always positive and grows with flexibility. (For low degrees it does not grow smoothly, because bias also changes; part (a) isolates the effect of p.)
