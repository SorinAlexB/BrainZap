# Exercises: 8.13 Generalisation in deep learning

Solutions are in [`solutions/dl_generalisation_solutions.py`](solutions/dl_generalisation_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: early stopping.** Write `early_stopping_epoch(history, key)`. Hold out 200 clean training images as validation in step 2: does the epoch it picks match the best test epoch?
2. **Medium: max-margin from logistic loss.** Write `gd_logistic_direction(X, y)` for separable data with ±1 labels. Show that the weight norm keeps growing while the direction converges to the hard-margin SVM direction.
3. **Medium: regularisation removes the peak.** Write `ridge_curve(F, Y, lam)` and redo step 4 with λ = 1. What happens to the peak at 300 features, and to the error with 10,000 features?
4. **Hard: iterative pruning.** Write `iterative_pruning(X, y, Xte, yte, rounds, per_round)` that prunes half the remaining weights each round and rewinds to init. How sparse can you go before accuracy drops below the dense network's by more than one point?
5. **Discussion: memorisation speed.** In step 1, shuffled labels took about 75 epochs to fit and real labels about 15. Explain the difference using the per-example gradient view: what does one gradient step on a real-label batch do to the loss of images not in the batch?
