# 6.3 Bias, variance, and overfitting

> Track: **Core** · Time: ~75 min · Prerequisites: [6.1 What learning from data means](../01-what-is-learning/README.md), [6.2 Linear regression](../02-linear-regression/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)
>
> You will be able to: derive the decomposition of expected squared error into noise, bias², and variance, measure all three by simulation, read training and validation curves to diagnose underfitting and overfitting, and say which fixes (more data, a simpler model, a more flexible model) help in each case.

**Origin.** Stuart Geman, Elie Bienenstock, and René Doursat made the bias-variance decomposition the standard lens on model flexibility in "Neural networks and the bias/variance dilemma" ([Geman et al. 1992](#references)). The decomposition of mean squared error into squared bias plus variance is much older, a basic identity of estimation theory.

## Why this matters

Your model's validation error is too high. Should you collect more data, add features, use a bigger model, or regularize harder? These fixes pull in opposite directions, and trying them at random wastes weeks. The bias-variance view tells you which one can work: more data cures variance and does nothing for bias; a more flexible model cures bias and worsens variance. Comparing training and validation error tells you which problem you have, in minutes.

## Intuition

Imagine you could rerun history: draw a new training set from the same distribution, refit, and do it 500 times. At one fixed input x₀ you would get 500 predictions. Two things can go wrong with them:

- **Bias.** Their average is in the wrong place. A straight line fitted to a sine wave is wrong in the same direction every time, however much data you give it.
- **Variance.** They scatter widely. A degree-9 polynomial through 30 noisy points follows the noise, and different noise gives a very different curve.

On top of both sits the **noise** in the new y₀ itself, which no model can predict. A dartboard picture is the usual one: bias is how far the centre of your cluster of darts is from the bullseye, variance is how spread out the cluster is.

| Model | Bias | Variance | Symptom |
| --- | --- | --- | --- |
| Too rigid (line for a sine) | high | low | training and validation error both high, close together |
| About right (cubic) | low | low | both low, small gap |
| Too flexible (degree 9 on 30 points) | low | high | training error low, validation error much higher |

## The idea, precisely

**Setup.** Data come from y = f(x) + ε with E[ε] = 0 and Var(ε) = σ², noise independent of x. A learning method turns a random training set D into a fitted function f̂_D. Fix a test input x₀ and draw a fresh target y₀ = f(x₀) + ε₀, with ε₀ independent of D. All expectations below are over both D and ε₀. Write f̄(x₀) = E_D[f̂_D(x₀)] for the average prediction over training sets.

**The decomposition, derived.** Abbreviate f = f(x₀) and f̂ = f̂_D(x₀).

```text
E[(y₀ − f̂)²] = E[(f + ε₀ − f̂)²]
             = E[ε₀²] + 2 E[ε₀] E[f − f̂] + E[(f − f̂)²]     ε₀ is independent of D
             = σ²     + 0                + E[(f − f̂)²]
```

Now add and subtract the average prediction f̄ inside the last term:

```text
E[(f − f̂)²] = E[(f − f̄ + f̄ − f̂)²]
            = (f − f̄)² + 2 (f − f̄) E[f̄ − f̂] + E[(f̂ − f̄)²]
            = (f − f̄)² + 0                    + Var(f̂)
```

The middle term vanishes because E[f̂] = f̄ by definition. Together:

```text
E[(y₀ − f̂(x₀))²]  =  σ²            +  (f(x₀) − f̄(x₀))²  +  Var(f̂(x₀))
expected test error   irreducible     squared bias          variance
```

Averaging over test inputs x₀ gives the same decomposition for the expected test MSE. Three remarks:

- It is an identity. No assumption about the model was made; it holds for polynomials, trees, and neural networks alike.
- Bias and variance are properties of a *method* (model class plus fitting procedure plus training-set size), not of one fitted model. You only see them by imagining many training sets.
- The decomposition is specific to squared error. For 0-1 loss there are several competing definitions and none splits as cleanly ([Domingos 2000](#references)); the intuition carries over, the algebra does not.

**The trade-off.** Making a model class more flexible (higher degree, deeper tree, smaller k in k-nearest neighbours, weaker regularization) usually lowers bias and raises variance. Expected test error is their sum plus σ², so it typically falls and then rises: a U shape with the best flexibility in the middle. Training error keeps falling the whole way and tells you nothing about where the bottom is.

**More data.** With more training points, each fit is pinned down more firmly, so variance drops (for least squares with p parameters it falls roughly like σ²p/n). Bias does not change: a straight line through a million points from a sine wave is still a straight line. So more data helps a high-variance model and is wasted on a high-bias one.

**Diagnosing from two numbers.** In practice you have one training set and no access to f̄. Compare training error with validation error (from a held-out set or cross-validation, [6.7](../07-cross-validation-and-tuning/README.md)):

- Both high and close together: high bias. Use a more flexible model, better features, or less regularization.
- Training low, validation much higher: high variance. Get more data, simplify, or regularize ([6.4](../04-regularization/README.md)), or average many models ([6.11](../11-random-forests/README.md)).

A **learning curve** plots both errors against training-set size and makes the diagnosis visual: for a high-bias model the two curves meet quickly at a high plateau; for a high-variance model there is a wide gap that narrows slowly as n grows.

**A caveat from modern deep learning.** Very large models trained past the point where they fit the training data exactly can see test error fall again as they grow, a pattern named **double descent** ([Belkin et al. 2019](#references)). The decomposition still holds, since it is an identity, but variance does not keep rising with the parameter count in that regime, because the fitting procedure (for example, gradient descent from small weights) prefers smooth interpolating solutions. For the classical models in this part, the U shape is the right mental model. Step 6 reproduces double descent with plain least squares.

## Build it

The simulation is in [`src/bias_variance.py`](src/bias_variance.py). The truth is f(x) = sin(2πx) with σ = 0.3, so σ² = 0.09, and each training set has 30 points with x uniform on [0, 1]. We evaluate at 50 points spread over [0.05, 0.95]; at the extreme edges a high-degree polynomial fitted to a sample with no points near the edge can shoot off to huge values, and a handful of such fits would dominate every average.

### Step 1: one method, many training sets

`simulate` draws 500 training sets, fits each, records the 500 predictions at each x₀, and estimates the three terms. It also draws fresh noisy targets y₀ and measures the test MSE directly, so we can check the decomposition against reality.

```python
import numpy as np
from bias_variance import poly_method, simulate

r = simulate(poly_method(3), n_train=30, n_sims=500, noise=0.3, seed=0)
print(f"degree 3: bias^2 = {r.bias2:.4f}, variance = {r.variance:.4f}, noise = {r.noise:.2f}")
print(f"  bias^2 + variance + noise = {r.total:.4f}")
print(f"  simulated test MSE        = {r.test_mse:.4f}")
print("predictions array:", r.predictions.shape)
```

```text
degree 3: bias^2 = 0.0032, variance = 0.0125, noise = 0.09
  bias^2 + variance + noise = 0.1057
  simulated test MSE        = 0.1050
predictions array: (500, 50)
```

The sum of the three terms and the directly simulated error agree to about 0.001, the Monte Carlo error of 500 simulations.

### Step 2: the algebra holds exactly for the sample

The second half of the derivation is pure algebra, so it holds exactly for the 500 simulated predictions too, if we use the sample mean and the sample variance with divisor 500 (NumPy's default):

```python
from bias_variance import target

f0 = target(np.linspace(0.05, 0.95, 50))
r9 = simulate(poly_method(9), seed=0)
lhs = np.mean((r9.predictions - f0) ** 2)
print(f"mean (f - f_hat)^2 = {lhs:.6f}, bias^2 + variance = {r9.bias2 + r9.variance:.6f}")
```

```text
mean (f - f_hat)^2 = 0.593308, bias^2 + variance = 0.593308
```

### Step 3: sweep the flexibility

```python
print(f"{'degree':>6} {'bias^2':>7} {'variance':>8} {'noise':>6} {'sum':>6} {'simulated':>9}")
for d in [0, 1, 3, 5, 7, 9]:
    r = simulate(poly_method(d), n_train=30, n_sims=500, seed=0)
    print(f"{d:>6} {r.bias2:>7.3f} {r.variance:>8.3f} {r.noise:>6.2f} {r.total:>6.3f} {r.test_mse:>9.3f}")
```

```text
degree  bias^2 variance  noise    sum simulated
     0   0.543    0.019   0.09  0.652     0.648
     1   0.154    0.021   0.09  0.265     0.265
     3   0.003    0.013   0.09  0.106     0.105
     5   0.000    0.023   0.09  0.113     0.112
     7   0.000    0.139   0.09  0.229     0.230
     9   0.001    0.592   0.09  0.683     0.685
```

This is the trade-off in numbers. Bias² falls from 0.54 (a flat line through a sine wave) to essentially zero by degree 5: a degree-5 polynomial can follow one period of a sine closely. Variance first stays small, then grows sharply: from degree 5 to degree 9 it rises 25-fold. The best degree, 3, is where their sum is smallest. The variance of degree 3 is even slightly smaller than that of degree 1 here: a line through a sine is not only biased but sensitive to which end of the curve happened to get more points.

### Step 4: what training error shows, and what it hides

The same sweep from the point of view of someone with one data set: average training MSE against average test MSE (training error uses all 30 points; test error uses the interior [0.05, 0.95] as in Step 3).

```python
from bias_variance import train_and_test_error

print(f"{'degree':>6} {'train MSE':>9} {'test MSE':>8}")
for d in [0, 1, 3, 5, 7, 9]:
    tr, te = train_and_test_error(d, n_train=30, n_sims=200, seed=0)
    print(f"{d:>6} {tr:>9.3f} {te:>8.3f}")
```

```text
degree train MSE test MSE
     0     0.556    0.671
     1     0.264    0.270
     3     0.080    0.106
     5     0.071    0.117
     7     0.064    0.265
     9     0.058    1.030
```

Training error falls monotonically, and from degree 3 on it sits *below* σ² = 0.09. For an unbiased least-squares fit with p parameters its expectation is σ²(n − p)/n; at degree 9 that is 0.09 × 20/30 = 0.060, close to the 0.058 measured. The test error has the U shape. The test column repeats Step 3's last column up to Monte Carlo noise. At degree 9 that noise is large (1.03 here, 0.68 there) because the average is driven by a few training sets that produced wild curves; heavy-tailed errors are themselves a sign of high variance.

Reading the rows as a diagnosis: degree 0 and 1 have train ≈ test, both high (bias); degree 9 has a 0.058 vs 1.030 gap (variance).

### Step 5: more data fixes variance, not bias

```python
print(f"{'n':>5} {'deg 1 bias^2':>12} {'deg 1 var':>9} {'deg 9 bias^2':>12} {'deg 9 var':>9}")
for n in [20, 50, 200, 1000]:
    a = simulate(poly_method(1), n_train=n, n_sims=300, seed=1)
    b = simulate(poly_method(9), n_train=n, n_sims=300, seed=1)
    print(f"{n:>5} {a.bias2:>12.3f} {a.variance:>9.3f} {b.bias2:>12.3f} {b.variance:>9.3f}")
```

```text
    n deg 1 bias^2 deg 1 var deg 9 bias^2 deg 9 var
   20        0.153     0.032        0.877   318.365
   50        0.155     0.012        0.000     0.059
  200        0.156     0.003        0.000     0.004
 1000        0.157     0.001        0.000     0.001
```

The straight line's bias is stuck at about 0.156 whatever n is. The degree-9 polynomial is useless at n = 20 (10 parameters, 20 noisy points: a few draws produce enormous wiggles, which is why even its "bias" estimate is off) and excellent from n = 200. With enough data the flexible model wins; with little data the simple one does. "Which model is best" depends on n.

### Step 6: double descent

The U shape is not the whole story once a model can have more parameters than data points. Take n = 20 training inputs on a grid, a smooth target plus noise (σ = 0.3), and the model class "d random cosine features cos(wⱼx + bⱼ)", fitted for every d from 1 to 200. When d ≤ n there is one least-squares solution. When d > n there are infinitely many that fit the 20 points exactly, so we take the one of **smallest norm**, `np.linalg.pinv(Phi) @ y`, which is also what gradient descent started at zero converges to. The random features are drawn once per simulation, and the d-feature model is the first d of them, so the models are nested. Because a single unlucky draw can give an enormous error near d = n, the code reports the **median** over 101 simulated training sets (the mean error at d = n is dominated by rare near-singular draws). The code is in [`double_descent.py`](src/double_descent.py).

```python
from double_descent import double_descent_curve

dd = double_descent_curve(n=20, noise=0.3, d_max=200, n_sims=101, seed=0)
print(f"{'d':>4} {'train MSE':>10} {'test MSE':>10} {'|w|':>10}")
for d in [1, 3, 5, 8, 13, 17, 19, 20, 21, 23, 30, 50, 100, 200]:
    i = d - 1
    train_txt = "0 (<1e-12)" if dd["train"][i] < 1e-12 else f"{dd['train'][i]:.1e}"
    print(f"{d:>4} {train_txt:>10} {dd['test'][i]:>10.3g} {dd['norm'][i]:>10.2g}")
print("d at the worst test error:", int(dd["d"][np.argmax(dd["test"])]),
      "| d at the largest weight norm:", int(dd["d"][np.argmax(dd["norm"])]))
best_under = int(np.argmin(dd["test"][:19]))
print(f"best d below n: d = {best_under + 1}, test MSE {dd['test'][best_under]:.3f}; "
      f"min-norm at d = 200: {dd['test'][199]:.3f}; ridge at d = 200: "
      + ", ".join(f"lambda {lam}: {v:.3f}" for lam, v in dd["ridge"].items()))
```

Expected output:

```text
   d  train MSE   test MSE        |w|
   1    6.6e-01      0.622      0.094
   3    5.0e-01      0.486       0.83
   5    3.8e-01      0.331        1.5
   8    1.7e-01      0.166        3.3
  13    3.8e-02     0.0779         37
  17    1.1e-02      0.276    1.4e+04
  19    3.1e-03       17.4    8.8e+05
  20 0 (<1e-12)        457    1.7e+07
  21 0 (<1e-12)        422    2.5e+06
  23 0 (<1e-12)        138    4.5e+05
  30 0 (<1e-12)       32.6    6.7e+03
  50 0 (<1e-12)      0.883         77
 100 0 (<1e-12)      0.127        4.6
 200 0 (<1e-12)     0.0934        3.5
d at the worst test error: 20 | d at the largest weight norm: 20
best d below n: d = 13, test MSE 0.078; min-norm at d = 200: 0.093; ridge at d = 200: lambda 0.01: 0.087, lambda 0.1: 0.065, lambda 1.0: 0.102
```

Read the table from top to bottom. Test error falls to a minimum near d = 13 (the classical U), then explodes as d approaches n: at d = n the model has just enough freedom to pass through all 20 noisy points, and the unique interpolating solution needs huge weights (the weight norm peaks at d = n) to do it. Past d = n the training error stays at zero, but there are many interpolating solutions, and the minimum-norm one is the smoothest: its norm and its test error both fall as d grows. That is the second descent.

Three points keep this honest. First, nothing here contradicts the identity of this chapter: the test error is still noise + bias² + variance, and the variance term is what peaks at d = n and then falls, because with many features the minimum-norm solution averages out the noise. Second, the second descent depends on an implicit preference (smallest norm, smooth features); an arbitrary interpolating solution would be terrible. Third, the second descent does not beat careful tuning here: at d = 200 the test error (0.093) is slightly worse than the best underparameterized fit (0.078), and ridge regression on the same 200 features, with its penalty tuned, is better than both. Avoid the peak at d ≈ n, either by staying clearly below it or by adding regularization.

## Use it

In practice you have one data set and estimate the curves with cross-validation. scikit-learn's `validation_curve` fits a model for each value of one hyperparameter and returns training and validation scores per fold; `learning_curve` does the same for training-set sizes. Scores follow the "higher is better" convention, so mean squared error comes back negated.

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, learning_curve, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from bias_variance import draw_training_set

x, y = draw_training_set(30, 0.3, np.random.default_rng(42))     # one data set of 30 points
X = x.reshape(-1, 1)
pipe = make_pipeline(PolynomialFeatures(), LinearRegression())
cv = KFold(n_splits=5, shuffle=True, random_state=0)

degrees = list(range(10))
train_s, val_s = validation_curve(pipe, X, y, param_name="polynomialfeatures__degree",
                                  param_range=degrees, cv=cv, scoring="neg_mean_squared_error")
val_mse = -val_s.mean(axis=1)
for d in (0, 1, 3, 5, 9):
    print(f"degree {d}: train MSE {-train_s[d].mean():.3f}, validation MSE {val_mse[d]:.3f}")
print("degree chosen by cross-validation:", degrees[int(np.argmin(val_mse))])
```

```text
degree 0: train MSE 0.544, validation MSE 0.563
degree 1: train MSE 0.196, validation MSE 0.309
degree 3: train MSE 0.062, validation MSE 0.095
degree 5: train MSE 0.045, validation MSE 0.235
degree 9: train MSE 0.042, validation MSE 0.266
degree chosen by cross-validation: 3
```

From one sample of 30 points, cross-validation recovers the degree that the 500-training-set simulation found best. The validation curve is noisier than the simulated one (one data set, five folds), which is why [6.7](../07-cross-validation-and-tuning/README.md) spends time on its error bars.

A learning curve on a larger sample shows the two signatures:

```python
x, y = draw_training_set(500, 0.3, np.random.default_rng(7))
X = x.reshape(-1, 1)
for d in (1, 9):
    sizes, tr, va = learning_curve(make_pipeline(PolynomialFeatures(d), LinearRegression()), X, y,
                                   train_sizes=[20, 50, 100, 200, 400], cv=cv,
                                   scoring="neg_mean_squared_error")
    print(f"degree {d}: n = {sizes.tolist()}")
    print(f"  train MSE      {(-tr.mean(axis=1)).round(3).tolist()}")
    print(f"  validation MSE {(-va.mean(axis=1)).round(3).tolist()}")
```

```text
degree 1: n = [20, 50, 100, 200, 400]
  train MSE      [0.344, 0.284, 0.264, 0.272, 0.251]
  validation MSE [0.289, 0.271, 0.258, 0.255, 0.252]
degree 9: n = [20, 50, 100, 200, 400]
  train MSE      [0.033, 0.044, 0.063, 0.079, 0.079]
  validation MSE [0.815, 0.143, 0.094, 0.085, 0.083]
```

Degree 1: the curves are within 0.02 of each other from n = 50 and settle near 0.25, far above σ² = 0.09. (At n = 20 the training error is even above the validation error: with 20 points both are noisy, and a line can be unlucky on its own small sample.) More data will not help; a better model will. Degree 9: a large gap at small n that closes as n grows, both curves approaching 0.09. This model was data-starved, not wrong.

## Common mistakes

- **Choosing flexibility by training error.** It always prefers the most flexible model. Use validation error.
- **Collecting more data for a high-bias model.** If training error is already as high as validation error, more rows will not move either. Change the model or the features.
- **Thinking bias and variance belong to one fitted model.** They describe the spread of fits over hypothetical training sets. For one fitted model you only see training and validation error, which are symptoms.
- **Assuming "more parameters means more variance" always.** It holds for the classical models here at fixed training procedure. Regularization, averaging (random forests), and the implicit preferences of gradient descent can keep variance low even with many parameters.
- **Forgetting the noise floor.** If validation error is close to the irreducible error you estimated (for example, from repeated measurements of the same input), no model change will help much.

## Summary

- Expected squared test error = σ² (noise) + bias² + variance, an identity derived by adding and subtracting the average prediction.
- Bias: error of the average fit, from a model class too rigid for f. Variance: spread of the fits across training sets, from flexibility the data cannot pin down.
- Increasing flexibility trades bias for variance; test error is U-shaped while training error only falls.
- More data reduces variance, not bias.
- Diagnose with training vs validation error: both high and close means bias; a large gap means variance.
- Double descent: with minimum-norm least squares the test error peaks where the number of parameters equals n (the interpolation threshold, where the weight norm is also largest) and falls again beyond it; it is a variance effect, consistent with the bias-variance identity, and does not beat a well-tuned regularized model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Geman, S., Bienenstock, E., Doursat, R. (1992). Neural networks and the bias/variance dilemma. *Neural Computation*, 4(1), 1–58. https://doi.org/10.1162/neco.1992.4.1.1
- Domingos, P. (2000). A unified bias-variance decomposition and its applications. *Proceedings of the 17th International Conference on Machine Learning (ICML)*, 231–238.
- Belkin, M., Hsu, D., Ma, S., Mandal, S. (2019). Reconciling modern machine-learning practice and the classical bias–variance trade-off. *PNAS*, 116(32), 15849–15854. https://doi.org/10.1073/pnas.1903070116
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 2.2, "Assessing Model Accuracy", and Section 10.8, "Interpolation and Double Descent".
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Section 7.3, "The Bias–Variance Decomposition".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 4, sections on polynomial regression and learning curves.
