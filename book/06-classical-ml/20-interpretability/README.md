# 6.20 Interpretability: feature importance and SHAP

> Track: **Core** · Time: ~80 min · Prerequisites: [6.11 Bagging and random forests](../11-random-forests/README.md), [6.7 Cross-validation and tuning](../07-cross-validation-and-tuning/README.md), [6.3 Bias, variance, and overfitting](../03-bias-variance-and-overfitting/README.md)
>
> You will be able to: compute permutation importance, partial dependence and ICE curves for any model, compute exact Shapley values of a prediction and check them against a brute-force average over orderings, and say what each of these tools can and cannot tell you.

**Origin.** Breiman (2001) introduced permutation importance for random forests, and Fisher, Rudin and Dominici (2019) generalized it to any model ("model reliance"). Friedman (2001) introduced partial dependence plots; Goldstein et al. (2015) added individual conditional expectation (ICE) curves. The Shapley value comes from cooperative game theory (Shapley, 1953). Štrumbelj and Kononenko (2014) used it to explain predictions, and Lundberg and Lee (2017) unified it with other attribution methods under the name SHAP ([references](#references)).

## Why this matters

A forest or a boosted model predicts well and says nothing about why. Someone will ask: which features does it rely on, how does the prediction move when this feature moves, and why did it score this one customer so high? Answering with the model's built-in importances is a trap: [6.11](../11-random-forests/README.md) showed that impurity importances are computed on training data and favour features with many values. This chapter builds three model-agnostic tools that need only a `predict` function, and shows where each one misleads. It also gives you what you need to read a SHAP plot critically instead of as an oracle.

None of these methods is causal. They describe the **model**, not the world: a feature can be important to the model because it is a proxy for something else.

## Intuition

Three questions, three tools.

- **How much does the model rely on a feature?** Break the feature on purpose and see how much the error grows. Shuffle one column of the test set so that it no longer carries information about the row, and re-score. A big loss means the model needed that column. This is **permutation importance**.
- **What is the shape of the dependence?** Pick a feature, set it to each value on a grid for *every* row, and average the model's predictions. The curve of averages is the **partial dependence**; the curves of single rows are **ICE** curves. If the individual curves disagree, the average hides it.
- **Why this prediction?** Treat the features as players on a team that together produced the gap between this prediction and the average prediction. Share the gap fairly. The **Shapley value** is the one sharing rule that satisfies a short list of fairness conditions, and its cost is that it needs the model's output for every subset of the features.

```mermaid
flowchart LR
    M["fitted model<br/>predict(X)"] --> P["permutation importance<br/>global: how much does the loss grow<br/>when a column is shuffled?"]
    M --> D["partial dependence and ICE<br/>global and per row: how does the output<br/>move with one feature?"]
    M --> S["Shapley values<br/>local: how is this prediction<br/>split among the features?"]
    S -->|"mean of absolute values"| G["global importance"]
```

## The idea, precisely

### Permutation importance

Take a fitted model f̂, a held-out set (X, y) and a loss L (for example mean squared error). Let X^(j,π) be X with column j rearranged by a random permutation π of the rows. Then

```text
importance_j = L(y, f̂(X^(j,π))) − L(y, f̂(X))        averaged over several draws of π
```

The shuffle keeps feature j's distribution but cuts its link to y and to the other features. Use held-out data: on training data a model that overfits can look as if it relies on noise features. Importance is measured in units of the loss, so features can be compared. It can be negative by chance, and the spread over repeats tells you how much to trust small values.

Two cautions that the code below demonstrates. First, if two features carry the same information, shuffling one leaves the other, so each looks less important than the pair is. Shuffle correlated features **together** (a group) to measure what the pair is worth. Second, the shuffled rows may combine values that never occur together (a tall person weighing 40 kg), where the model was never trained and its output means little.

### Partial dependence and ICE

For a feature j and a value z, the **ICE curve** of row i is the prediction with x_ij replaced by z and the rest of the row unchanged:

```text
ICE_i(z) = f̂(x_i1, ..., z, ..., x_ip)
PD_j(z)  = (1/n) Σ_i ICE_i(z)
```

PD_j is the average of the ICE curves: Friedman's integral over the other features, with the data's own distribution as the weight. Like permutation importance it evaluates the model at feature combinations the data may not contain, so it can be unreliable when features are strongly correlated. Its second limit is averaging: if half the rows rise with z and half fall, PD is flat, and only the ICE curves show it.

### Shapley values

A prediction f̂(x) and a **background** sample B of m rows (for example a few dozen training rows) define a game. Players are the d features. The value of a coalition S of features is the average prediction when the features in S take x's values and the others take the values of the background rows:

```text
v(S) = (1/m) Σ_b f̂( x_S , b_{not S} )          v(∅) = average prediction on B,  v(all) = f̂(x)
```

The **Shapley value** of feature j is its average marginal contribution v(S ∪ {j}) − v(S) over all ways it can join a coalition, with the weights that make every *ordering* of the features equally likely:

```text
φ_j = Σ over S ⊆ N∖{j}   |S|! (d − |S| − 1)! / d!  ·  ( v(S ∪ {j}) − v(S) )
    = average over all d! orderings of the features of  v(features before j, and j) − v(features before j)
```

The two lines are equal: in a uniformly random ordering, the set S of features before j has size k with probability 1/d, and is any particular set of that size with probability k!(d − k − 1)!/d!, which is the weight. The values satisfy:

- **Efficiency.** Σ_j φ_j = f̂(x) − v(∅): the contributions add up exactly to the gap between this prediction and the average prediction.
- **Dummy.** A feature that never changes the model's output has φ_j = 0.
- **Symmetry.** Two features that always contribute equally get equal values.
- **Linearity.** The value of a sum of two models is the sum of their values.

Shapley (1953) proved it is the only rule with these properties. For a linear model f̂(x) = w·x + b the sum collapses to φ_j = w_j (x_j − mean_B(x_j)), the weight times the feature's distance from the background mean. The pure interaction part (x_a − c_a)(x_b − c_b) of a product term, with background values c, is split equally between the two features; the rest is credited as main effects.

The price: 2^d coalitions, each costing m model evaluations. For trees there is an exact polynomial-time algorithm (TreeSHAP, Lundberg et al. 2020); for other models, sampling orderings gives unbiased estimates. This chapter implements the exponential version, which is right and small, and the sampling one.

**What SHAP adds.** "SHAP values" are Shapley values of this game, computed efficiently by the `shap` library, and plots built on them. Which game is played matters: v(S) above fills in the missing features from a background sample *independently* of the features in S (an "interventional" value function). Using the conditional distribution instead gives different numbers for correlated features. Both are used; know which one your tool computes.

## Build it

The code is in [`src/interpret_scratch.py`](src/interpret_scratch.py). Every function takes a `predict` callable, so the same code explains any model.

### Step 1: a model with a known answer

scikit-learn's `make_friedman1` data has 10 uniform features and the target 10 sin(π x₁x₂) + 20 (x₃ − 0.5)² + 10 x₄ + 5 x₅ + noise. Only the first five features matter (in 0-based columns: 0 to 4), so we know what a good explanation looks like. We append an eleventh column, a noisy copy of column 3 (the strongest linear term), to see what correlated features do.

```python
import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from interpret_scratch import (ice_curves, partial_dependence, permutation_importance,
                               quantile_grid, shapley_by_orderings, shapley_exact,
                               shapley_sampled, linear_shapley)

X, y = make_friedman1(n_samples=1500, n_features=10, noise=1.0, random_state=0)
rng = np.random.default_rng(1)
X = np.column_stack([X, X[:, 3] + 0.1 * rng.normal(size=len(X))])   # column 10: copy of column 3
names = [f"x{j}" for j in range(10)] + ["x3_copy"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0)

forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.5,
                               random_state=0).fit(X_tr, y_tr)
print(f"R^2 train {forest.score(X_tr, y_tr):.3f}, test {forest.score(X_te, y_te):.3f}")
print(f"correlation of x3 and its copy: {np.corrcoef(X[:, 3], X[:, 10])[0, 1]:.3f}")
```

Expected output:

```text
R^2 train 0.953, test 0.841
correlation of x3 and its copy: 0.946
```

### Step 2: permutation importance

```python
imp, imp_sd = permutation_importance(forest.predict, X_te, y_te, n_repeats=10, seed=0)
mdi = forest.feature_importances_
print("feature    permutation (MSE increase)   MDI")
for j in np.argsort(-imp):
    print(f"{names[j]:<8}   {imp[j]:6.2f} ± {imp_sd[j]:.2f}              {mdi[j]:.3f}")
```

Expected output:

```text
feature    permutation (MSE increase)   MDI
x1           9.24 ± 0.38              0.192
x3           8.94 ± 0.42              0.282
x0           8.80 ± 0.69              0.188
x4           2.74 ± 0.22              0.087
x3_copy      1.68 ± 0.08              0.138
x2           1.40 ± 0.08              0.055
x7           0.01 ± 0.02              0.012
x6          -0.00 ± 0.02              0.012
x8          -0.01 ± 0.02              0.012
x5          -0.02 ± 0.02              0.012
x9          -0.05 ± 0.02              0.012
```

The five real features and the copy are separated from the five noise features (x5 to x9), whose permutation importance is zero to within the spread over repeats. Impurity importance (MDI) gives the noise features small but clearly positive values, because trees use them for a few splits that help on training data and do nothing on new data. The spread (the ± term) says that the order within the group of real features is partly noise.

### Step 3: correlated features

Column 10 is almost the same as column 3. Shuffling one leaves the other to take over, so each looks less important than the pair is. Shuffling both with the same row permutation measures the pair.

```python
test_loss = np.mean((y_te - forest.predict(X_te)) ** 2)
pair, _ = permutation_importance(forest.predict, X_te, y_te, groups=[[3, 10]], n_repeats=10, seed=0)
print(f"test MSE {test_loss:.2f}")
print(f"x3 alone {imp[3]:.2f}, copy alone {imp[10]:.2f}, sum {imp[3] + imp[10]:.2f}, both together {pair[0]:.2f}")
```

Expected output:

```text
test MSE 3.97
x3 alone 8.94, copy alone 1.68, sum 10.62, both together 17.10
```

Individually the two add up to much less than the damage done by shuffling both. If you screened features by single-column permutation importance, a pair of near-duplicates could look unimportant even though removing both would hurt a lot. Group correlated features before you read importances.

### Step 4: partial dependence and ICE

On this data the truth is known: the target contains 10 x₄ in the original numbering, that is column 3 here, so the true partial dependence of column 3 is a line of slope 10.

```python
grid = quantile_grid(X_tr[:, 3], n_points=6)
pd3 = partial_dependence(forest.predict, X_tr, feature=3, grid=grid)
print("x3 grid:       ", np.round(grid, 2))
print("PD (forest):   ", np.round(pd3, 2))
print("PD (truth, up to a constant):", np.round(10 * (grid - grid[0]) + pd3[0], 2))
no_copy = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.5,
                                random_state=0).fit(X_tr[:, :10], y_tr)
pd_no_copy = partial_dependence(no_copy.predict, X_tr[:, :10], feature=3, grid=grid)
print(f"rise over the grid: truth {10 * (grid[-1] - grid[0]):.1f}, forest {pd3[-1] - pd3[0]:.1f}, "
      f"forest refit without the copy {pd_no_copy[-1] - pd_no_copy[0]:.1f}")
```

Expected output:

```text
x3 grid:        [0.04 0.24 0.41 0.61 0.78 0.95]
PD (forest):    [11.41 11.82 13.09 15.32 16.07 17.11]
PD (truth, up to a constant): [11.41 13.45 15.19 17.17 18.84 20.53]
rise over the grid: truth 9.1, forest 5.7, forest refit without the copy 7.7
```

The forest's curve rises about 5.7 where the truth rises 9.1. Part of the effect lives on `x3_copy`, which partial dependence holds fixed while x3 moves (refit without the copy, the same forest gives 7.7); the rest is the staircase and edge flattening of averaged trees. Partial dependence of one of two correlated features understates the effect of the pair. Now the case where averaging hides something. Let y = a·b with a uniform in [−1, 1] and b = ±1: increasing a raises y when b = +1 and lowers it when b = −1.

```python
rng = np.random.default_rng(0)
a = rng.uniform(-1, 1, 2000)
b = rng.choice([-1.0, 1.0], 2000)
Xi = np.column_stack([a, b])
yi = a * b + rng.normal(0, 0.1, 2000)
fi = RandomForestRegressor(100, min_samples_leaf=10, random_state=0).fit(Xi, yi)

g = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
curves = ice_curves(fi.predict, Xi, feature=0, grid=g)
print("grid for a:          ", g)
print("PD (average)         ", np.round(curves.mean(axis=0), 2))
print("ICE mean, rows b=+1  ", np.round(curves[b == 1].mean(axis=0), 2))
print("ICE mean, rows b=-1  ", np.round(curves[b == -1].mean(axis=0), 2))
```

Expected output:

```text
grid for a:           [-0.8 -0.4  0.   0.4  0.8]
PD (average)          [ 0.01 -0.    0.02  0.   -0.03]
ICE mean, rows b=+1   [-0.79 -0.41  0.01  0.41  0.77]
ICE mean, rows b=-1   [ 0.77  0.39  0.03 -0.39 -0.8 ]
```

The partial dependence is nearly flat, so a PD plot alone would say that a does not matter, yet a matters a lot: its effect has opposite signs in the two groups. Permutation importance would show it correctly (shuffling a destroys the product), and Shapley values for individual rows would too. Always plot ICE curves, or colour them by a suspected interacting feature.

### Step 5: Shapley values on a tiny model

First by hand. Let f(a, b) = 3a + 2b + ab, the explained point x = (1, 2), and a background of a single row (0, 0). Then v(∅) = f(0, 0) = 0, v({a}) = f(1, 0) = 3, v({b}) = f(0, 2) = 4 and v({a, b}) = f(1, 2) = 3 + 4 + 2 = 9. Feature a joins first (contribution 3 − 0) or after b (9 − 4 = 5), each half the time: φ_a = (3 + 5)/2 = 4. Likewise φ_b = (4 + 6)/2 = 5. They add to 9 = f(x) − v(∅). The interaction term ab = 2 was split equally: a gets 3 + 1 and b gets 4 + 1.

```python
f2 = lambda Z: 3 * Z[:, 0] + 2 * Z[:, 1] + Z[:, 0] * Z[:, 1]
print("worked example:", shapley_exact(f2, np.array([1.0, 2.0]), np.zeros((1, 2))))
```

Expected output:

```text
worked example: [4. 5.]
```

Now five features and a random background of six rows, with an interaction between features 0 and 1, another between 2 and 3, and feature 4 unused. We compute the Shapley values three ways: the subset formula, the average over all 120 orderings, and 2,000 sampled orderings.

```python
def f5(Z):
    return 3 * Z[:, 0] + 2 * Z[:, 1] + Z[:, 0] * Z[:, 1] + Z[:, 2] * Z[:, 3]

rng = np.random.default_rng(0)
background = rng.normal(size=(6, 5))
x = rng.normal(size=5)
phi_formula = shapley_exact(f5, x, background)
phi_orders = shapley_by_orderings(f5, x, background)
phi_sampled = shapley_sampled(f5, x, background, n_orderings=2000, seed=0)
print("subset formula   ", np.round(phi_formula, 4))
print("all 120 orderings", np.round(phi_orders, 4))
print("2000 sampled     ", np.round(phi_sampled, 4))
print("max |formula - orderings| =", np.abs(phi_formula - phi_orders).max())
print(f"sum of values {phi_formula.sum():.4f}  vs  f(x) - mean f(background) = {f5(x[None])[0] - f5(background).mean():.4f}")
```

Expected output:

```text
subset formula    [-2.6448 -0.6675  0.0855 -0.1661  0.    ]
all 120 orderings [-2.6448 -0.6675  0.0855 -0.1661  0.    ]
2000 sampled      [-2.6438 -0.6685  0.085  -0.1656  0.    ]
max |formula - orderings| = 8.881784197001252e-16
sum of values -3.3930  vs  f(x) - mean f(background) = -3.3930
```

The first two agree to rounding error, because they are the same quantity written two ways. The dummy feature (index 4) gets exactly 0, and the values add up to f(x) minus the average prediction on the background. The sampled estimate is close but not exact.

For a linear model the closed form needs no enumeration:

```python
w = np.array([1.0, -2.0, 0.5])
lin = lambda Z: Z @ w + 1.0
bg3 = rng.normal(size=(7, 3))
x3 = rng.normal(size=3)
print("enumerated:", np.round(shapley_exact(lin, x3, bg3), 6))
print("closed form:", np.round(linear_shapley(w, x3, bg3), 6))
```

Expected output:

```text
enumerated: [-0.411828 -1.05594  -0.774661]
closed form: [-0.411828 -1.05594  -0.774661]
```

### Step 6: Shapley values for the forest

We explain one test row with a background of 20 training rows. Eleven features mean 2,048 coalitions times 20 background rows, evaluated in one call to the forest.

```python
background = X_tr[:20]
x0 = X_te[0]
phi = shapley_exact(forest.predict, x0, background)
print("prediction", round(float(forest.predict(x0[None])[0]), 2), " average on background", round(float(forest.predict(background).mean()), 2))
for j in np.argsort(-np.abs(phi))[:5]:
    print(f"{names[j]:<8} value {x0[j]:6.2f}   phi {phi[j]:6.2f}")
print("sum of phi:", round(float(phi.sum()), 2), " noise features (x5..x9) total |phi|:", round(float(np.abs(phi[5:10]).sum()), 3))
```

Expected output:

```text
prediction 18.44  average on background 14.39
x1       value   0.61   phi   1.97
x3       value   0.56   phi   1.19
x4       value   0.70   phi   0.53
x0       value   0.48   phi   0.32
x3_copy  value   0.47   phi   0.06
sum of phi: 4.05  noise features (x5..x9) total |phi|: 0.077
```

Read a row as: "feature x had value v, which pushed this prediction up or down by φ relative to the average prediction". The five real features carry the explanation and the five noise features sum to almost nothing. A global importance is the mean absolute Shapley value over many rows:

```python
rows = X_te[:20]
all_phi = np.array([shapley_exact(forest.predict, r, background) for r in rows])
mean_abs = np.abs(all_phi).mean(axis=0)
print("feature   mean |phi|   permutation importance")
for j in np.argsort(-mean_abs)[:7]:
    print(f"{names[j]:<8}   {mean_abs[j]:6.2f}      {imp[j]:6.2f}")
```

Expected output:

```text
feature   mean |phi|   permutation importance
x3           2.04        8.94
x1           1.58        9.24
x0           1.32        8.80
x4           1.00        2.74
x3_copy      0.89        1.68
x2           0.29        1.40
x5           0.04       -0.02
```

The two rankings agree on which features matter. They need not agree on the order: mean |φ| measures how far a feature typically moves predictions, permutation importance measures how much *error* it saves. The copy of x3 gets credit under both, but note how Shapley splits it: with an interventional value function the model's partial reliance on the copy shows up as a share of the credit. Finally, the sampling estimator on the 11-feature problem:

```python
errs = {}
for n_ord in [10, 100, 1000]:
    runs = [shapley_sampled(forest.predict, x0, background, n_orderings=n_ord, seed=s) for s in range(5)]
    errs[n_ord] = np.mean([np.abs(r - phi).max() for r in runs])
print("orderings   mean over 5 seeds of max |phi_sampled - phi_exact|")
for n_ord, e in errs.items():
    print(f"{n_ord:>9}   {e:.3f}")
```

Expected output:

```text
orderings   mean over 5 seeds of max |phi_sampled - phi_exact|
       10   0.062
      100   0.021
     1000   0.007
```

The error falls roughly like 1/√n: a hundred times more orderings for ten times less error. Sampling is what makes Shapley values usable at d = 50, where 2^50 coalitions is out of reach.

## Use it

scikit-learn ships `permutation_importance` and `partial_dependence`. They use their own random permutations, so the numbers differ from ours by the sampling spread; partial dependence with `method="brute"` is exactly the average of ICE curves and must match ours.

```python
from sklearn.inspection import partial_dependence as sk_partial_dependence
from sklearn.inspection import permutation_importance as sk_permutation_importance

sk = sk_permutation_importance(forest, X_te, y_te, n_repeats=10, random_state=0,
                               scoring="neg_mean_squared_error")
print("feature   ours    sklearn")
for j in np.argsort(-imp)[:6]:
    print(f"{names[j]:<8} {imp[j]:6.2f}  {sk.importances_mean[j]:6.2f}")

res = sk_partial_dependence(forest, X_tr, features=[3], grid_resolution=6, method="brute", kind="average")
ours_pd = partial_dependence(forest.predict, X_tr, 3, res["grid_values"][0])
print("max |our PD - sklearn PD| =", np.abs(ours_pd - res["average"][0]).max())
```

Expected output:

```text
feature   ours    sklearn
x1         9.24    9.12
x3         8.94    8.99
x0         8.80    9.21
x4         2.74    2.88
x3_copy    1.68    1.77
x2         1.40    1.31
max |our PD - sklearn PD| = 2.1316282072803006e-14
```

The permutation importances agree up to the spread over repeats, and the partial dependence agrees to rounding error. For Shapley values on real models people use the `shap` library, which is not needed for this book. Its tree explainer computes exact values for tree ensembles in polynomial time. A typical call (optional; install the package first) looks like this:

```python
# no-run
import shap
explainer = shap.TreeExplainer(forest, data=X_tr[:20], feature_perturbation="interventional")
values = explainer.shap_values(X_te[:5])           # (5, n_features), one row per explained prediction
# with the same background, these should match shapley_exact up to rounding error
```

Settings that matter, whichever tool you use:

- **Which data.** Permutation importance and PD on training data tell you how the model behaves where it was fitted; on held-out data they tell you what it contributes to performance. Choose deliberately.
- **Which background.** Shapley values are relative to the background. "Average customer" and "average customer in this region" give different explanations.
- **Which output.** For classifiers, explain the probability or the log-odds, not the class label; Shapley values of the log-odds add up exactly on that scale.

## Common mistakes

- **Reading importance as causation.** A model may lean on a feature because it proxies something else. Removing the feature from the world will not change the outcome by that amount.
- **Trusting single-column permutation importance with correlated features.** Each duplicate hides the other (Step 3). Group them.
- **Computing importances on training data.** An overfit model gives noise features positive importance. Use held-out data.
- **Reading a flat PD curve as "no effect".** Opposing effects cancel (Step 4). Plot ICE curves.
- **Forgetting the background in SHAP.** φ is relative to the background average, and which values fill in missing features (independent or conditional on the rest) changes the answer for correlated features.
- **Treating mean |φ| and permutation importance as interchangeable.** One measures the size of the push on predictions, the other the loss of accuracy.

## Summary

- Permutation importance: the increase in held-out loss when a column is shuffled. Model-agnostic, in loss units, noisy (report the spread), blind to what a duplicate feature carries, and it evaluates unrealistic rows.
- Partial dependence averages ICE curves; plot the ICE curves too, because the average hides opposing effects.
- The Shapley value of a feature is its average marginal contribution over all orderings of the features; for a linear model it equals w_j (x_j − mean x_j).
- Shapley values satisfy efficiency (they add up to f(x) minus the average prediction), dummy, symmetry and linearity, and are the only rule that does.
- Exact computation costs 2^d coalitions: use sampling or a tree-specific algorithm for large d, and state which background and which value function you used.
- All of these describe the model, not the world.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Shapley, L. S. (1953). A value for n-person games. In Kuhn, H. W., Tucker, A. W. (eds.), *Contributions to the Theory of Games, Volume II*, Annals of Mathematics Studies 28, 307–317. Princeton University Press.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Fisher, A., Rudin, C., Dominici, F. (2019). All models are wrong, but many are useful: learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research*, 20(177), 1–81. https://jmlr.org/papers/v20/18-760.html
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
- Goldstein, A., Kapelner, A., Bleich, J., Pitkin, E. (2015). Peeking inside the black box: visualizing statistical learning with plots of individual conditional expectation. *Journal of Computational and Graphical Statistics*, 24(1), 44–65. https://doi.org/10.1080/10618600.2014.907095
- Štrumbelj, E., Kononenko, I. (2014). Explaining prediction models and individual predictions with feature contributions. *Knowledge and Information Systems*, 41(3), 647–665. https://doi.org/10.1007/s10115-013-0679-x
- Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*. https://arxiv.org/abs/1705.07874
- Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67. https://doi.org/10.1038/s42256-019-0138-9
- Strobl, C., Boulesteix, A.-L., Zeileis, A., Hothorn, T. (2007). Bias in random forest variable importance measures. *BMC Bioinformatics*, 8, 25. https://doi.org/10.1186/1471-2105-8-25
- Friedman, J. H. (1991). Multivariate adaptive regression splines. *The Annals of Statistics*, 19(1), 1–67. https://doi.org/10.1214/aos/1176347963 (the benchmark function used in Step 1)
- Molnar, C. *Interpretable Machine Learning*, online book. https://christophm.github.io/interpretable-ml-book/
- scikit-learn developers. Inspection: partial dependence and permutation feature importance, user guide. https://scikit-learn.org/stable/inspection.html
