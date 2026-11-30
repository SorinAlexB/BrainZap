# 6.1 What learning from data means

> Track: **Core** · Time: ~60 min · Prerequisites: [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md), [3.7 LLN and CLT](../../03-probability-and-statistics/07-lln-and-clt/README.md), [3.8 Sampling distributions and the bootstrap](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: state the supervised learning problem as minimizing expected loss, explain why training error underestimates the error on new data, estimate a model's true error with a test set and its standard error, and compute the best possible error of a simple problem.

**Origin.** Arthur Samuel popularized the phrase "machine learning" with his 1959 paper on a checkers program that improved with experience, partly by playing against itself ([Samuel 1959](#references)). The statistical framing used in this chapter, where a learner picks a function to minimize expected loss under an unknown distribution, goes back to Vapnik and Chervonenkis's work in the 1960s and 1970s, summarized in [Vapnik (1998)](#references).

## Why this matters

A team trains a model on last year's customer data and reports 99% accuracy. In production it is barely better than guessing. Nothing was wrong with the code. The 99% was measured on the same rows the model had memorized, so it said nothing about new customers. Every later chapter in this part (regression, trees, forests, boosting) is a different answer to one question: how do you choose a function from a finite sample so that it works on data you have not seen? If you cannot say precisely what "works on unseen data" means, you cannot tell a good model from a lucky one.

## Intuition

Suppose house prices really follow some rule, price = f(size, location, ...) plus noise you can never predict (the seller's mood, a rainy viewing day). You never see f. You see 500 past sales. Learning means using those 500 examples to pick a function that will predict the 501st sale well.

Two extreme learners make the problem clear:

| Learner | What it does | Error on the 500 sales | Error on next year's sales |
| --- | --- | --- | --- |
| Memorizer | Stores every sale; for a new house, returns the average price | 0 for every stored house | the same as the average-price guess |
| Average | Always predicts the mean price | high | about the same as on the 500 |

The memorizer looks perfect on the data it has seen and has learned nothing. The average learner is honest but useless. A real learner sits between them: flexible enough to capture f, rigid enough not to copy the noise. Its quality is measured on data it did not train on.

```mermaid
flowchart LR
    P["Unknown distribution P(x, y)"] -->|sample| D["Training data (x_i, y_i)"]
    P -->|fresh sample| T["Test data"]
    D --> A["Learning algorithm<br/>(searches a model class H)"]
    A --> h["Chosen model h"]
    h --> E["Test error estimates the true risk of h"]
    T --> E
```

## The idea, precisely

**Data.** Each example is a pair (x, y). x is the **input** (also called features or predictors), usually a vector of numbers. y is the **target** (label, response). We assume the examples are drawn independently from one fixed but unknown probability distribution P(x, y). "Independent and identically distributed", or **i.i.d.**, is the assumption that makes learning possible: the future looks like the past.

**Model and model class.** A model (or hypothesis) is a function h that maps an input x to a prediction h(x). The learning algorithm picks h from a **model class** H, for example "all straight lines" or "all polynomials of degree at most 3".

**Loss.** A loss function ℓ(ŷ, y) says how bad a prediction ŷ is when the truth is y:

- squared loss for numbers: ℓ(ŷ, y) = (ŷ − y)²
- 0-1 loss for classes: ℓ(ŷ, y) = 0 if ŷ = y, else 1

**Risk.** The quantity we actually care about is the **risk** (also called expected loss, generalization error, or true error) of a model:

```text
R(h) = E[ ℓ(h(x), y) ]        expectation over a fresh (x, y) drawn from P
```

We cannot compute R(h) because P is unknown. What we can compute is the **empirical risk** on the n training examples:

```text
R̂_train(h) = (1/n) Σᵢ ℓ(h(xᵢ), yᵢ)
```

**Empirical risk minimization (ERM)** picks the h in H with the smallest R̂_train. Linear regression (chapter 6.2) is ERM with squared loss over linear functions.

**Why training error is optimistic.** For one fixed h chosen before seeing the data, R̂_train(h) is an average of n i.i.d. losses, so its expectation is exactly R(h). The model we actually use, ĥ, was chosen *because* it has small loss on these particular n points, including their noise. The average over the same points is no longer an unbiased estimate; it is biased downward. The difference R(ĥ) − R̂_train(ĥ) is the **generalization gap**, and the more flexible H is, the bigger it tends to be.

**The test set.** Set aside m examples that the learner never touches. For the final ĥ these m examples are fresh, so

```text
R̂_test(ĥ) = (1/m) Σⱼ ℓ(ĥ(xⱼ), yⱼ)
```

is an unbiased estimate of R(ĥ). It is still an average of m random numbers, so it has sampling error. Its standard error is s/√m, where s is the standard deviation of the m per-example losses (the variance of a mean of m i.i.d. terms is σ²/m); by the central limit theorem ([3.7](../../03-probability-and-statistics/07-lln-and-clt/README.md)) the estimate is roughly normal, so ±2 standard errors is about a 95% interval. Quadrupling the test set halves the error bar.

The test set is spent the moment you use it to make a choice. If you try ten models and keep the one with the lowest test error, that error is optimistic again, for the same reason training error is. Choices are made on a separate **validation** set or by cross-validation ([6.7](../07-cross-validation-and-tuning/README.md)); the test set is looked at once, at the end.

**The best possible model.** Even the perfect model has nonzero risk when y contains noise. For squared loss, the function that minimizes R is the conditional mean f*(x) = E[y | x]; for 0-1 loss it is the **Bayes classifier**, which predicts the most probable class given x. Their risk is the **irreducible error** (for classification, the **Bayes error**). If y = f(x) + ε with E[ε] = 0 and Var(ε) = σ², then f* = f and the irreducible squared error is σ². No algorithm can beat it, which is why "zero test error" on noisy data is a red flag, not an achievement.

**The landscape.** This part covers mostly **supervised learning**, where every training x comes with its y. Its two main tasks are **regression** (y is a number) and **classification** (y is one of a few classes). **Unsupervised learning** has only x and looks for structure: clusters ([6.14](../14-clustering/README.md)), low-dimensional directions ([6.15](../15-pca/README.md)). **Self-supervised learning** builds targets from the data itself, such as the next word of a sentence; it powers language models. **Reinforcement learning** learns from rewards of actions instead of labelled examples.

A model class is **parametric** when a fixed number of parameters describes every model in it (a line has two, whatever n is), and **nonparametric** when the model's size grows with the data (k-nearest neighbours stores all n points, a decision tree grows more leaves). Every learner also has an **inductive bias**: the assumptions that make it prefer one function over another when the data alone cannot decide. Wolpert's "no free lunch" theorems make this precise: averaged over all possible target functions, no learner beats any other on unseen inputs ([Wolpert 1996](#references)). A learner only does well when its bias matches the problems it meets.

**Flexibility versus interpretability.** Methods differ in how many shapes of function they can fit (flexibility) and in how easily a person can read what they learned (interpretability). The two tend to trade off:

| Method | Flexibility | Interpretability | Chapter |
| --- | --- | --- | --- |
| Subset selection, lasso | lowest: a sparse linear model | highest: a short list of coefficients | [6.4](../04-regularization/README.md) |
| Least squares, logistic regression | low: linear in the inputs | high: one coefficient per input | [6.2](../02-linear-regression/README.md), [6.5](../05-logistic-regression/README.md) |
| Generalized additive models, splines | medium: smooth curve per input | medium: plot one curve per input | [6.22](../22-splines-and-gams/README.md) |
| Single decision tree | medium: axis-aligned pieces | medium to high while the tree is small | [6.10](../10-decision-trees/README.md) |
| Bagging, random forests, boosting, kernel SVM | high | low: many trees or an implicit feature map | [6.11](../11-random-forests/README.md), [6.12](../12-gradient-boosting/README.md), [6.13](../13-support-vector-machines/README.md) |
| Deep neural networks | highest | lowest without extra tools | [Part 8](../../08-deep-learning-core/README.md) |

The placement is a tendency, not a law: a tree with 500 leaves is not readable, and a regularized linear model with thousands of features is not either. A less flexible model is the right choice in two situations. When the goal is **inference** (which inputs matter, by how much, with what uncertainty), only models whose parts can be read answer the question, and the confidence intervals of [3.12](../../03-probability-and-statistics/12-regression-inference/README.md) exist only for them. When the goal is **prediction**, the simpler model is often still the better one: a flexible method has more variance and can fit noise, so on small or noisy data its test error is higher than a rigid model's, which is the bias–variance trade-off of [6.3](../03-bias-variance-and-overfitting/README.md). Flexible models win when there is a lot of data and the true relation is complicated, and [8.11](../../08-deep-learning-core/11-training-recipes-and-debugging/README.md) shows the cost-benefit check on a small tabular problem.

## Build it

We will make data from a distribution we control, so we can compare training error, test error, and the true risk, which is normally hidden. The code lives in [`src/learning_setup.py`](src/learning_setup.py).

### Step 1: a world where we know the truth

The target is f(x) = sin(2πx), the inputs are uniform on [0, 1], and the noise has standard deviation 0.3, so the irreducible error is 0.3² = 0.09.

```python
import numpy as np
from learning_setup import make_sine_data, train_test_split_scratch

x, y = make_sine_data(40, noise=0.3, seed=0)
x_tr, x_te, y_tr, y_te = train_test_split_scratch(x, y, test_size=0.25, seed=1)
print(len(x_tr), "train,", len(x_te), "test")
```

```text
30 train, 10 test
```

`train_test_split_scratch` shuffles the row indices once with a seeded random generator and cuts them. Shuffling matters: if the file is sorted by date or by label, taking "the last 25%" gives a test set from a different distribution.

### Step 2: fit models of growing flexibility

A polynomial of degree d is fitted by least squares (chapter 6.2 shows how). Degree 0 is the mean baseline. To see the hidden true risk we draw 200,000 fresh points from the same distribution; a 200,000-point average is within about ±0.001 of the true value for the good models.

```python
from learning_setup import MeanRegressor, PolynomialRegressor, mse

x_big, y_big = make_sine_data(200_000, noise=0.3, seed=99)   # stands in for "the future"

print(f"{'model':>10} {'train MSE':>10} {'test MSE':>9} {'true risk':>10}")
models = [("mean", MeanRegressor())] + [(f"degree {d}", PolynomialRegressor(d)) for d in (1, 3, 9, 15)]
for name, m in models:
    m.fit(x_tr, y_tr)
    print(f"{name:>10} {mse(y_tr, m.predict(x_tr)):>10.3f} "
          f"{mse(y_te, m.predict(x_te)):>9.3f} {mse(y_big, m.predict(x_big)):>10.3f}")
```

```text
     model  train MSE  test MSE  true risk
      mean      0.586     0.450      0.589
  degree 1      0.415     0.247      0.318
  degree 3      0.099     0.117      0.107
  degree 9      0.076     0.179      0.113
 degree 15      0.048     0.687      0.633
```

Read the table column by column:

- **Training error only goes down** as the degree rises. Each class contains the previous one, so ERM can never do worse on the training data. Train MSE is useless for choosing the degree.
- **True risk goes down, then up.** Degree 3 is close to the floor of 0.09. Degree 15 has the lowest training error and a true risk seven times the floor: it has fitted the noise in 30 points. That is **overfitting**. The straight line is **underfitting**: too rigid to follow a sine wave.
- **Degree 15's training error (0.048) is below the irreducible error (0.09).** A model that beats the noise floor on its training data has memorized noise.

### Step 3: the test estimate has an error bar

Ten test points is a small sample. The mean model's test MSE was 0.450 while its true risk is 0.589. Attach a standard error, then watch the estimate settle as the test set grows.

```python
from learning_setup import standard_error

m3 = PolynomialRegressor(3).fit(x_tr, y_tr)
losses = (y_te - m3.predict(x_te)) ** 2
print(f"degree 3, 10 test points: {losses.mean():.3f} +/- {standard_error(losses):.3f}")

for m_test in [10, 100, 1_000, 10_000]:
    xt, yt = make_sine_data(m_test, seed=7)
    l = (yt - m3.predict(xt)) ** 2
    print(f"m = {m_test:>6}: test MSE {l.mean():.3f} +/- {standard_error(l):.3f}")
```

```text
degree 3, 10 test points: 0.117 +/- 0.038
m =     10: test MSE 0.079 +/- 0.029
m =    100: test MSE 0.090 +/- 0.012
m =   1000: test MSE 0.108 +/- 0.004
m =  10000: test MSE 0.105 +/- 0.002
```

The estimates converge on the true risk 0.107, and the error bar shrinks like 1/√m: from 100 to 10,000 points (100 times more) it drops from 0.012 to 0.002, roughly 10 times. With 10 test points, two models whose true risks differ by 0.03 are indistinguishable.

### Step 4: the best possible classifier

Classification has a noise floor too. Let the label be a fair coin, and let x given the label be normal with mean 0 (class 0) or 2 (class 1) and standard deviation 1. The two bell curves overlap, so some points are ambiguous no matter what. The Bayes classifier predicts class 1 when x > 1, the midpoint, and each class falls on the wrong side with probability Φ(−1), where Φ is the standard normal CDF.

```python
from learning_setup import (MajorityClassifier, bayes_error_two_gaussians,
                            make_two_gaussians, zero_one_loss)

xc, yc = make_two_gaussians(100_000, mu0=0.0, mu1=2.0, sigma=1.0, seed=3)
print(f"Bayes error (formula):       {bayes_error_two_gaussians(0.0, 2.0, 1.0):.4f}")
print(f"Bayes rule on 100,000 draws: {zero_one_loss(yc, (xc > 1.0).astype(int)):.4f}")
print(f"majority baseline:           {zero_one_loss(yc, MajorityClassifier().fit(xc, yc).predict(xc)):.4f}")
```

```text
Bayes error (formula):       0.1587
Bayes rule on 100,000 draws: 0.1609
majority baseline:           0.4998
```

Any sensible classifier on this problem lies between the Bayes error 0.159 and the majority baseline 0.5. A learning algorithm that reports 5% error here has a bug or a leak.

## Use it

scikit-learn has all of these pieces. `train_test_split` shuffles and splits (its random stream differs from ours, so the rows chosen differ), the `Dummy*` estimators are the baselines every real model must beat, and a pipeline of `PolynomialFeatures` and `LinearRegression` is our polynomial model.

```python
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

X_tr, X_te = x_tr.reshape(-1, 1), x_te.reshape(-1, 1)   # scikit-learn wants a 2-D X

for d in (1, 3):
    sk = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X_tr, y_tr)
    ours = PolynomialRegressor(d).fit(x_tr, y_tr)
    gap = np.abs(sk.predict(X_te) - ours.predict(x_te)).max()
    print(f"degree {d}: sklearn test MSE {mean_squared_error(y_te, sk.predict(X_te)):.3f}, "
          f"ours {mse(y_te, ours.predict(x_te)):.3f}, max difference {gap:.0e}")

dummy = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
print("same baseline:", np.isclose(dummy.predict(X_te[:1])[0], MeanRegressor().fit(x_tr, y_tr).mean_))

X_a, X_b, y_a, y_b = train_test_split(xc.reshape(-1, 1), yc, test_size=0.25, random_state=0)
print("sklearn split sizes:", len(y_a), len(y_b))
print("DummyClassifier error:", round(1 - DummyClassifier().fit(X_a, y_a).score(X_b, y_b), 4))
```

```text
degree 1: sklearn test MSE 0.247, ours 0.247, max difference 3e-16
degree 3: sklearn test MSE 0.117, ours 0.117, max difference 8e-15
same baseline: True
sklearn split sizes: 75000 25000
DummyClassifier error: 0.5036
```

The predictions agree to rounding error. At high degree they can drift apart, because the columns 1, x, x², ..., x⁹ on [0, 1] are almost parallel and different solvers resolve that ill-conditioning differently; chapter 6.2 explains why and how to avoid it.

## Common mistakes

- **Reporting training error.** It rewards memorization. Always report error on data the model never saw, and compare it with a baseline such as `DummyClassifier`.
- **Using the test set to choose.** Each choice made by looking at test error (degree, features, threshold) leaks the test set into training. Use a validation set or cross-validation and touch the test set once.
- **Not shuffling before splitting.** Files are often sorted by time, label, or source. A contiguous split then tests on a different distribution. (For genuine time series the opposite holds: you must split by time, see [6.19](../19-time-series-forecasting/README.md).)
- **Ignoring the error bar.** A 2-point accuracy difference on 200 test examples is within noise. Compute the standard error before declaring a winner.
- **Expecting zero error.** Noisy targets have a floor. A test error below the irreducible error, or a near-perfect score on a hard problem, usually means the target leaked into the features.

## Summary

- Supervised learning picks a function h from a model class H using n i.i.d. examples, aiming to minimize the risk R(h) = E[ℓ(h(x), y)] under the unknown distribution.
- Empirical risk minimization minimizes the training average instead; for the chosen model, training error is biased downward, and more flexible classes make the bias worse.
- A held-out test set gives an unbiased estimate of the chosen model's risk, with standard error about s/√m.
- The best possible model (conditional mean, Bayes classifier) still has the irreducible error; for y = f(x) + ε it is Var(ε).
- Underfitting: too rigid to capture f. Overfitting: flexible enough to fit noise, so training error drops while true risk rises.
- Flexibility and interpretability trade off roughly in this order: lasso and subset selection, least squares, additive models, small trees, ensembles and kernel methods, deep networks. Prefer the less flexible model for inference, and for prediction whenever the data are small or noisy, since extra flexibility mostly adds variance.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Samuel, A. L. (1959). Some studies in machine learning using the game of checkers. *IBM Journal of Research and Development*, 3(3), 210–229. https://doi.org/10.1147/rd.33.0210
- Vapnik, V. N. (1998). *Statistical Learning Theory*. Wiley.
- Wolpert, D. H. (1996). The lack of a priori distinctions between learning algorithms. *Neural Computation*, 8(7), 1341–1390. https://doi.org/10.1162/neco.1996.8.7.1341
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Chapter 2, "Statistical Learning" (Section 2.1.3 on the accuracy-interpretability trade-off). https://www.statlearning.com
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 1, "The Machine Learning Landscape".
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Section 2.4, "Statistical Decision Theory".
