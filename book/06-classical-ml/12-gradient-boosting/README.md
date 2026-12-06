# 6.12 Gradient boosting

> Track: **Core** · Time: ~105 min · Prerequisites: [6.10 Decision trees](../10-decision-trees/README.md), [6.11 Bagging and random forests](../11-random-forests/README.md), [6.5 Logistic regression](../05-logistic-regression/README.md), [2.15 Optimization and gradient descent](../../02-math-foundations/15-gradient-descent/README.md)
>
> You will be able to: derive the pseudo-residuals for squared loss and log-loss, implement gradient boosting for regression and binary classification that matches scikit-learn's output, and tune learning rate, tree count and depth with a validation set.

**Origin.** Boosting began as a question in learning theory (can many weak learners be combined into a strong one?) and its first widely used algorithm was AdaBoost ([Freund and Schapire 1997](#references)). Jerome Friedman recast boosting as gradient descent in function space and introduced the general gradient boosting machine in 2001, then added row subsampling ("stochastic gradient boosting") in 2002 ([Friedman 2001; 2002](#references)).

## Why this matters

On tabular data (rows of customers, transactions, sensor readings, with mixed numeric and categorical columns) gradient-boosted trees are the model to beat. They are the default first serious model in industry and the usual winner in tabular competitions. They also have more knobs than a random forest, and the knobs interact: a learning rate of 0.3 with 1,000 trees overfits, the same 1,000 trees at 0.01 may underfit. If you know only `model.fit`, you will tune blind. If you know that each tree is one gradient step, the knobs make sense.

## Intuition

A random forest grows many deep trees independently and averages them. Boosting grows many *shallow* trees *in sequence*, and each new tree is trained to fix what the ensemble so far still gets wrong.

Take six houses with sizes x = 1..6 and prices y = 1, 2, 3, 10, 11, 12.

1. Start with the dumbest model: predict the mean, 6.5, for every house.
2. Compute the residuals y − 6.5: −5.5, −4.5, −3.5, 3.5, 4.5, 5.5.
3. Fit a one-split tree (a stump) to the *residuals*. The best split is x ≤ 3, with leaf values −4.5 and +4.5.
4. Add the stump to the model, but only a fraction of it, say half (the **learning rate**). The predictions move from 6.5 to 4.25 for the small houses and 8.75 for the big ones.
5. Recompute residuals and repeat.

Each round moves the predictions a step toward the targets. A small learning rate means small steps and more rounds, which tends to generalize better because no single tree can overcommit.

```mermaid
flowchart LR
    F0["F0 = mean of y"] --> R1["residuals y - F0"]
    R1 --> T1["fit tree h1 to residuals"]
    T1 --> F1["F1 = F0 + lr * h1"]
    F1 --> R2["residuals y - F1"]
    R2 --> T2["fit tree h2"]
    T2 --> F2["F2 = F1 + lr * h2"]
    F2 --> More["... M rounds"]
```

"Fit the residuals" is exactly right for squared error. For other losses (log-loss for classification, absolute error, quantile loss) the residual is replaced by the **negative gradient** of the loss, which is why the method is called *gradient* boosting.

## The idea, precisely

**Setup.** We have n training pairs (xᵢ, yᵢ) and a differentiable loss L(y, F) that measures how bad a prediction F is for target y. The model is an additive function

```text
F_M(x) = F_0 + ν·h_1(x) + ν·h_2(x) + ... + ν·h_M(x)
```

where F_0 is a constant, each h_m is a small regression tree, and ν (nu, 0 < ν ≤ 1) is the learning rate, also called shrinkage.

**Boosting as gradient descent over predictions.** Stack the current predictions into a vector F = (F(x₁), ..., F(xₙ)). The training loss Σᵢ L(yᵢ, Fᵢ) is a function of that vector, and gradient descent (chapter 2.15) would update each coordinate by

```text
F_i  <-  F_i - ν · ∂L(y_i, F_i)/∂F_i
```

That update only exists at the n training points. To get a function we can apply to *new* x, we fit a regression tree h_m to the targets rᵢ = −∂L(yᵢ, Fᵢ)/∂Fᵢ, called the **pseudo-residuals**, and step along the tree instead. The tree is a smooth-enough, generalizing approximation of the gradient direction.

**Algorithm** ([Friedman 2001](#references), Algorithm 1, specialized to trees):

```text
1. F_0 = argmin_c  Σ_i L(y_i, c)                      (best constant)
2. for m = 1..M:
     r_i   = -∂L(y_i, F)/∂F  evaluated at F = F_{m-1}(x_i)    (pseudo-residuals)
     fit a regression tree with leaves R_1m..R_Jm to the pairs (x_i, r_i)
     for each leaf j:
        γ_jm = argmin_γ  Σ_{x_i in R_jm} L(y_i, F_{m-1}(x_i) + γ)   (best leaf value)
     F_m(x) = F_{m-1}(x) + ν · γ_jm  for x in leaf R_jm
```

The tree chooses the *regions* by least squares on the pseudo-residuals; the leaf values are then re-optimized for the real loss.

### Squared loss: residuals are residuals

L(y, F) = ½(y − F)². Then ∂L/∂F = −(y − F), so

```text
r_i = y_i - F_{m-1}(x_i)
```

the ordinary residual. The best constant F_0 minimizes Σ ½(yᵢ − c)², so F_0 = ȳ, the mean. The best leaf value γ minimizes Σ ½(rᵢ − γ)² over the leaf, so γ is the mean residual in the leaf, which is what a regression tree already stores. For squared loss, gradient boosting is literally "fit a tree to the residuals, add a shrunken copy, repeat".

### Log-loss: residuals are y − p

For binary labels y ∈ {0, 1}, let F be the **log-odds** of class 1 and p = σ(F) = 1/(1 + e^(−F)) the probability. The log-loss (binary cross-entropy, chapter 6.5) is

```text
L(y, F) = -[ y·log p + (1 - y)·log(1 - p) ]  =  log(1 + e^F) - y·F
```

The second form follows by substituting log p = F − log(1 + e^F) and log(1 − p) = −log(1 + e^F). Differentiate it:

```text
∂L/∂F   = e^F / (1 + e^F) - y  =  p - y
∂²L/∂F² = p·(1 - p)
```

So the pseudo-residual is rᵢ = yᵢ − pᵢ: the gap between the label and the current predicted probability. A positive example predicted at p = 0.9 has residual 0.1; one predicted at 0.2 has residual 0.8 and pulls hard on the next tree.

**Initial value.** Setting the derivative of Σᵢ L(yᵢ, c) to zero gives σ(c) = ȳ, so F_0 = log(ȳ / (1 − ȳ)), the log-odds of the base rate.

**Leaf values.** The leaf problem has no closed form, so Friedman takes one Newton step from γ = 0. For a function of one variable, ℓ(γ) ≈ ℓ(0) + ℓ′(0)γ + ½ℓ″(0)γ², and minimizing this parabola gives γ = −ℓ′(0)/ℓ″(0), one Newton step (chapter 2.13 has more, but you do not need it here). The second-order expansion of the leaf loss is

```text
Σ L(y_i, F_i + γ) ≈ Σ [ L(y_i, F_i) + g_i·γ + ½·h_i·γ² ],   g_i = p_i - y_i,  h_i = p_i(1 - p_i)
```

and setting its derivative in γ to zero gives

```text
γ_j = -Σ g_i / Σ h_i  =  Σ_{i in leaf} (y_i - p_i)  /  Σ_{i in leaf} p_i(1 - p_i)
```

This is the leaf rule in Friedman's paper and in scikit-learn's `GradientBoostingClassifier`. XGBoost and LightGBM go one step further and use the same g and h to *choose the splits*, with an L2 penalty λ added to the denominator ([Chen and Guestrin 2016](#references)).

### The knobs

| Hyperparameter | What it controls | Typical starting range |
| --- | --- | --- |
| `n_estimators` (M) | number of trees, that is, gradient steps | 100 to several thousand, chosen by early stopping |
| `learning_rate` (ν) | step size; smaller needs more trees | 0.01 to 0.3 |
| `max_depth` or `max_leaf_nodes` | tree size; depth d allows interactions of up to d features | depth 2 to 8 |
| `subsample` | fraction of rows each tree sees (stochastic gradient boosting) | 0.5 to 1.0 |
| `min_samples_leaf`, L2 penalty | how small or extreme a leaf may be | data dependent |

Unlike a random forest, more trees is not free: training loss keeps falling, and past some point validation loss rises. Learning rate and tree count trade off almost one for one, so fix ν, then pick M by early stopping on a validation set.

## Build it

The code lives in [`src/gboost_scratch.py`](src/gboost_scratch.py). It uses scikit-learn's `DecisionTreeRegressor` only to find the tree regions (chapter 6.10 builds that from scratch); everything that makes it *boosting* is ours.

### Step 1: boosting by hand on six points

A stump that minimizes squared error can be written in a few lines: try every threshold, keep the one with the smallest sum of squared errors.

```python
import numpy as np

def fit_stump(x, r):
    """Best single split of x for targets r. Returns (threshold, left value, right value)."""
    best = None
    for t in np.unique(x)[:-1]:
        left, right = r[x <= t], r[x > t]
        sse = ((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, t, left.mean(), right.mean())
    return best[1:]

x = np.arange(1, 7, dtype=float)
y = np.array([1, 2, 3, 10, 11, 12], dtype=float)
lr = 0.5
f = np.full_like(y, y.mean())
print(f"round 0: F = {f.round(3)}, SSE = {((y - f) ** 2).sum():.3f}")
for m in range(1, 5):
    r = y - f
    t, vl, vr = fit_stump(x, r)
    f = f + lr * np.where(x <= t, vl, vr)
    print(f"round {m}: split x <= {t:.0f}, F = {f.round(3)}, SSE = {((y - f) ** 2).sum():.3f}")
```

Expected output:

```text
round 0: F = [6.5 6.5 6.5 6.5 6.5 6.5], SSE = 125.500
round 1: split x <= 3, F = [4.25 4.25 4.25 8.75 8.75 8.75], SSE = 34.375
round 2: split x <= 3, F = [3.125 3.125 3.125 9.875 9.875 9.875], SSE = 11.594
round 3: split x <= 2, F = [ 2.312  2.312  3.531 10.281 10.281 10.281], SSE = 5.652
round 4: split x <= 4, F = [ 2.008  2.008  3.227  9.977 10.891 10.891], SSE = 2.310
```

Check round 1 by hand: the residuals are ±5.5, ±4.5, ±3.5, the stump's leaf means are ∓4.5, and half of that moves 6.5 to 4.25 and 8.75. Each x ≤ 3 stump halves the gap between the two groups (4.5, then 2.25, then 1.125). After two rounds that gap is no longer the biggest remaining error, the spread inside each group is, so from round 3 the stumps split inside the groups instead. Boosting attacks whatever error is largest *now*.

### Step 2: regression with squared loss

`GradientBoostingRegressorScratch` is Steps 1 and 2 of the algorithm with a real tree. The core of `fit` is four lines:

```text
residual = y - f
tree.fit(X, residual)
f = f + self.learning_rate * tree.predict(X)
```

We train it on Friedman's synthetic benchmark #1, a nonlinear function of 5 informative inputs plus 5 pure-noise inputs, and hold out validation and test sets.

```python
import warnings
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split
from gboost_scratch import GradientBoostingRegressorScratch

X, y = make_friedman1(n_samples=2000, n_features=10, noise=1.0, random_state=0)
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=0)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=0)

gbr = GradientBoostingRegressorScratch(n_estimators=300, learning_rate=0.1, max_depth=3)
gbr.fit(X_train, y_train)
for m in [1, 10, 100, 300]:
    print(f"after {m:>3} trees: train loss {gbr.train_loss_[m - 1]:.3f}")
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
print(f"validation RMSE: {rmse(y_val, gbr.predict(X_val)):.3f}")
```

Expected output:

```text
after   1 trees: train loss 11.072
after  10 trees: train loss 4.823
after 100 trees: train loss 0.456
after 300 trees: train loss 0.180
validation RMSE: 1.373
```

The training loss (½·mean squared error) falls every round, as gradient descent on a convex loss should. Training loss alone never tells you when to stop.

### Step 3: learning rate versus number of trees

`staged_predict` yields the prediction after each tree, so one fit gives the whole validation curve.

```python
print(f"{'lr':>5} {'best M':>7} {'best val RMSE':>14} {'val RMSE at M=300':>18}")
for lr in [1.0, 0.3, 0.1, 0.03]:
    model = GradientBoostingRegressorScratch(n_estimators=300, learning_rate=lr, max_depth=3).fit(X_train, y_train)
    curve = [rmse(y_val, p) for p in model.staged_predict(X_val)]
    best = int(np.argmin(curve))
    print(f"{lr:>5} {best + 1:>7} {curve[best]:>14.3f} {curve[-1]:>18.3f}")
```

Expected output:

```text
   lr  best M  best val RMSE  val RMSE at M=300
  1.0      24          1.898              2.163
  0.3      71          1.384              1.399
  0.1     295          1.372              1.373
 0.03     300          1.562              1.562
```

Read the table row by row. With ν = 1 the model reaches its best validation error after 24 trees and then overfits: by 300 trees the error has grown from 1.90 to 2.16. With ν = 0.3 the best comes later (71 trees) and is much better. With ν = 0.1 the curve is still improving until tree 295 and gives the lowest error. With ν = 0.03, 300 trees are not enough: it is underfitting, and would need roughly three times as many trees. Smaller steps plus more trees usually win, at the cost of training time.

### Step 4: binary classification with log-loss

The classifier works in log-odds. Each round it fits a tree to y − p and then overwrites every leaf with the Newton value Σ(y − p) / Σ p(1 − p). Let us check the derivation numerically first: the pseudo-residual must equal minus the derivative of the loss.

```python
from gboost_scratch import log_loss_from_logits, sigmoid

yy = np.array([1.0, 0.0, 1.0])
F = np.array([0.3, -1.2, 2.0])
eps = 1e-6
numeric = np.array([(log_loss_from_logits(yy[i:i+1], F[i:i+1] + eps)
                     - log_loss_from_logits(yy[i:i+1], F[i:i+1] - eps)) / (2 * eps) for i in range(3)])
print("-dL/dF numeric :", (-numeric).round(6))
print("y - sigmoid(F) :", (yy - sigmoid(F)).round(6))
```

Expected output:

```text
-dL/dF numeric : [ 0.425557 -0.231475  0.119203]
y - sigmoid(F) : [ 0.425557 -0.231475  0.119203]
```

Now train it on the breast cancer dataset (569 tumours, 30 numeric features, label 1 = benign).

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from gboost_scratch import GradientBoostingClassifierScratch

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.25, random_state=0, stratify=yc)
gbc = GradientBoostingClassifierScratch(n_estimators=100, learning_rate=0.1, max_depth=2).fit(Xc_train, yc_train)
print(f"F_0 = {gbc.init_:.4f} = log-odds of base rate {yc_train.mean():.4f}")
print(f"train log-loss after 1, 10, 100 trees: {gbc.train_loss_[0]:.4f}, {gbc.train_loss_[9]:.4f}, {gbc.train_loss_[99]:.4f}")
print(f"test accuracy {accuracy_score(yc_test, gbc.predict(Xc_test)):.4f}, "
      f"test AUC {roc_auc_score(yc_test, gbc.predict_proba(Xc_test)[:, 1]):.4f}")
```

Expected output:

```text
F_0 = 0.5183 = log-odds of base rate 0.6268
train log-loss after 1, 10, 100 trees: 0.5818, 0.2411, 0.0095
test accuracy 0.9371, test AUC 0.9871
```



### Step 5: AdaBoost, the original boosting algorithm

Before gradient boosting there was **AdaBoost** (adaptive boosting, [Freund and Schapire 1997](#references)). It also adds weak learners one at a time, but it steers each new learner by *re-weighting the rows* instead of by fitting residuals. With labels coded −1 and +1:

1. Start with equal weights, wᵢ = 1/n.
2. Fit a weak learner hₘ (here a stump) that minimises the weighted error, and compute that error ε = Σ wᵢ·[hₘ(xᵢ) ≠ yᵢ].
3. Give the learner the vote αₘ = ½ ln((1 − ε)/ε). A learner no better than a coin flip (ε = ½) gets α = 0; the better it is, the louder its vote.
4. Multiply each weight by exp(−αₘ yᵢ hₘ(xᵢ)): rows the learner got wrong grow, rows it got right shrink. Renormalise to sum 1.
5. After M rounds, predict sign(Σ αₘ hₘ(x)).

After the update the rows the stump got wrong carry exactly half of the total weight, so the next stump cannot reuse the previous one; it is pushed to fix what is left.

Why that particular α? Because AdaBoost is **forward stagewise additive modelling with the exponential loss** L(y, F) = exp(−yF) ([Friedman, Hastie and Tibshirani 2000](#references)). At round m, with F fixed from earlier rounds, the rows' current losses are wᵢ ∝ exp(−yᵢ F(xᵢ)); adding αh changes the total to Σ wᵢ exp(−α yᵢ h(xᵢ)) = (1 − ε)e^{−α} + ε e^{α}, and setting its derivative in α to zero gives exactly α = ½ ln((1 − ε)/ε). The weights are the exponential loss's gradient information, so this is gradient boosting for that loss with an exact line search; Steps 2-4 used squared loss and log-loss with the same loop. Substituting back, the training exponential loss after M rounds equals the product of the per-round factors 2√(ε(1 − ε)), each below 1 whenever ε < ½, and the exponential loss bounds the 0-1 training error from above, so the training error falls geometrically as long as every stump beats a coin flip.

```python
from scipy.optimize import minimize_scalar
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from adaboost_scratch import AdaBoostScratch, exp_loss_of_alpha, fit_stump, stump_predict

Xa, ya = make_classification(n_samples=400, n_features=6, n_informative=3, n_redundant=0,
                             class_sep=0.8, random_state=1)
ada = AdaBoostScratch(n_rounds=50).fit(Xa, ya)
ysign = 2 * ya - 1

print("round  stump error  alpha   weight on its mistakes: before -> after")
for m in range(4):
    wrong = stump_predict(Xa, *ada.stumps_[m]) != ysign
    print(f"{m + 1:>5}  {ada.errors_[m]:>10.3f}  {ada.alphas_[m]:>5.3f}   "
          f"{ada.weights_[m][wrong].sum():.3f} -> {ada.weights_[m + 1][wrong].sum():.3f}")

for r in (1, 5, 20, 50):
    print(f"training error after {r:>2} rounds: {np.mean(ada.predict(Xa, r) != ya):.3f}")

# the exponential loss is the product of the per-round factors 2 sqrt(eps (1 - eps))
margin = ysign * ada.decision_function(Xa)
bound = np.prod([2 * np.sqrt(e * (1 - e)) for e in ada.errors_])
print(f"mean exp loss {np.mean(np.exp(-margin)):.4f} = product of factors {bound:.4f}")

# alpha is the exact minimiser of the exponential loss along the stump direction
w0 = np.full(len(ya), 1 / len(ya))
j, t, s, eps = fit_stump(Xa, ysign, w0)
numeric = minimize_scalar(lambda a: exp_loss_of_alpha(a, ysign, stump_predict(Xa, j, t, s), w0),
                          bounds=(-5, 5), method="bounded").x
print(f"alpha closed form {0.5 * np.log((1 - eps) / eps):.4f}, numerical minimiser {numeric:.4f}")

sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=0).fit(Xa, ya)
print(f"training accuracy: ours {np.mean(ada.predict(Xa) == ya):.3f}, scikit-learn AdaBoostClassifier {sk.score(Xa, ya):.3f}")
```

Expected output:

```text
round  stump error  alpha   weight on its mistakes: before -> after
    1       0.140  0.908   0.140 -> 0.500
    2       0.316  0.386   0.316 -> 0.500
    3       0.318  0.382   0.318 -> 0.500
    4       0.383  0.239   0.383 -> 0.500
training error after  1 rounds: 0.140
training error after  5 rounds: 0.140
training error after 20 rounds: 0.107
training error after 50 rounds: 0.100
mean exp loss 0.3715 = product of factors 0.3715
alpha closed form 0.9076, numerical minimiser 0.9076
training accuracy: ours 0.900, scikit-learn AdaBoostClassifier 0.910
```

The first stump has the largest vote because it faces the original equal weights; later stumps work on a hard residue and earn smaller α. The product of factors matches the measured exponential loss, and the numerical minimiser matches the closed-form α. scikit-learn's `AdaBoostClassifier` uses the same SAMME update (its newer versions no longer offer the older real-valued variant); its stump picks splits by Gini impurity rather than by weighted error, so its model differs slightly from ours. AdaBoost is sensitive to label noise, since mislabelled rows keep gaining weight; the log-loss and shrinkage of gradient boosting treat them more gently, one reason gradient boosting replaced it in practice.

### Step 6: stacking diverse models

Boosting stacks *the same kind* of weak learner. **Stacking** (Wolpert 1992) combines *different* models by learning how to combine them. Base models (a linear model, a nearest-neighbour model, a forest, a boosted ensemble) each predict a probability; a small **blender** model takes those predictions as its input features and learns how much to trust each. The trap is the same as for target encoding ([5.5](../../05-data-science/05-feature-engineering/README.md)): if the blender trains on predictions the base models made for rows they were *fitted on*, it learns to trust whichever model memorizes most. So the blender trains on **out-of-fold** predictions: split the training rows into 5 folds, and for each fold predict it with models fitted on the other four. Then refit every base model on all the training rows for use on new data.

```text
for each fold f:  fit base models on the other folds, predict fold f      -> Z[f]  (a column per model)
blender  = fit on (Z, y)
base models refitted on all training rows;   new rows: Z_new = their predictions -> blender
```

The data below mix a linear part, a product of two features, a sine and a step in the log-odds, so every family is right about one piece. We compare each model, a soft vote ([6.11](../11-random-forests/README.md)), our scratch stack, and scikit-learn's `StackingClassifier` with the same folds:

```python
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from stacking_scratch import StackScratch, make_nonlinear_mix, out_of_fold_proba

Xs, ys = make_nonlinear_mix()
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.4, random_state=0)
base = [("logreg", make_pipeline(StandardScaler(), LogisticRegression())),
        ("kNN", make_pipeline(StandardScaler(), KNeighborsClassifier(25))),
        ("forest", RandomForestClassifier(200, min_samples_leaf=3, random_state=0)),
        ("hist-GB", HistGradientBoostingClassifier(learning_rate=0.05, random_state=0))]
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xs_tr, ys_tr))

for name, m in base:
    print(f"{name:13s} test log-loss {log_loss(ys_te, m.fit(Xs_tr, ys_tr).predict_proba(Xs_te)[:, 1]):.3f}")
vote = VotingClassifier(base, voting="soft").fit(Xs_tr, ys_tr)
print(f"{'soft vote':12s} test log-loss {log_loss(ys_te, vote.predict_proba(Xs_te)[:, 1]):.3f}")

stack = StackScratch([m for _, m in base], folds=folds).fit(Xs_tr, ys_tr)
print(f"{'scratch stack':12s} test log-loss {log_loss(ys_te, stack.predict_proba(Xs_te)[:, 1]):.3f}")
print("blender weights (logreg, kNN, forest, hist-GB):", stack.blender_.coef_.round(2)[0])

sk = StackingClassifier(base, final_estimator=LogisticRegression(), cv=folds).fit(Xs_tr, ys_tr)
print("same blender weights as StackingClassifier:", np.allclose(sk.final_estimator_.coef_, stack.blender_.coef_, atol=1e-6))
print("same test features as sk.transform:", np.allclose(sk.transform(Xs_te), stack.transform(Xs_te)))
print("same test probabilities:", np.allclose(sk.predict_proba(Xs_te), stack.predict_proba(Xs_te)))
```

Expected output:

```text
logreg        test log-loss 0.517
kNN           test log-loss 0.485
forest        test log-loss 0.481
hist-GB       test log-loss 0.437
soft vote    test log-loss 0.459
scratch stack test log-loss 0.416
blender weights (logreg, kNN, forest, hist-GB): [-0.28  4.12 -0.05  2.98]
same blender weights as StackingClassifier: True
same test features as sk.transform: True
same test probabilities: True
```

The stack beats the best single model and the soft vote. A vote gives every member the same weight, so the weak logistic regression and kNN drag it below the boosted model; the blender puts almost all its weight on kNN and the boosted model, which err in different ways (the boosted trees capture the product and the step, the neighbours the smooth sine), and almost none on the linear model and the forest. The blender weights match scikit-learn's exactly, which proves that our out-of-fold features are the same ones it built. Use a simple blender (logistic regression, or ridge for regression): it has few inputs, and a flexible blender can overfit the base models' idiosyncrasies. Stacking more layers brings diminishing returns, as the next block shows, with a second layer of two blenders feeding a third:

```python
two_layer = StackingClassifier(base, cv=folds, final_estimator=StackingClassifier(
    [("blend-lr", LogisticRegression()), ("blend-forest", RandomForestClassifier(100, min_samples_leaf=10, random_state=0))],
    final_estimator=LogisticRegression(), cv=folds)).fit(Xs_tr, ys_tr)
print(f"one-layer stack  test log-loss {log_loss(ys_te, sk.predict_proba(Xs_te)[:, 1]):.3f}")
print(f"two-layer stack  test log-loss {log_loss(ys_te, two_layer.predict_proba(Xs_te)[:, 1]):.3f}")
```

Expected output:

```text
one-layer stack  test log-loss 0.416
two-layer stack  test log-loss 0.421
```

The second layer does not help: all the usable information was already in the four base predictions, and the extra layer adds fitting noise and training time. Stack when the members are diverse and the gain is worth the complexity (many competitions are won this way); one layer and a simple blender are the sensible default.

## Use it

### scikit-learn's GradientBoostingRegressor and GradientBoostingClassifier

These implement the same algorithm, so with the same settings they should give the same model. scikit-learn passes one shared random number generator to all its trees (it only matters for breaking ties between equally good splits); our class does the same, so the regressor should match to the last bit.

```python
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier

sk_reg = GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=3, random_state=0).fit(X_train, y_train)
print("regressor, max |difference| on test:", np.abs(sk_reg.predict(X_test) - gbr.predict(X_test)).max())

sk_clf = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=2, random_state=0).fit(Xc_train, yc_train)
print("classifier, max |difference| in log-odds on train: "
      f"{np.abs(sk_clf.decision_function(Xc_train) - gbc.decision_function(Xc_train)).max():.1e}")
print("classifier, test labels that agree:", (sk_clf.predict(Xc_test) == gbc.predict(Xc_test)).mean())
dp = np.abs(sk_clf.predict_proba(Xc_test)[:, 1] - gbc.predict_proba(Xc_test)[:, 1])
print(f"classifier, test probabilities that differ: {(dp > 1e-9).sum()} of {len(dp)}, by at most {dp.max():.2f}")
```

Expected output:

```text
regressor, max |difference| on test: 0.0
classifier, max |difference| in log-odds on train: 3.6e-15
classifier, test labels that agree: 1.0
classifier, test probabilities that differ: 8 of 143, by at most 0.04
```

On the classifier the training scores agree to rounding error, but a few test *probabilities* differ. The reason is a tie: two features can send exactly the same training rows of a node left and right (for example radius error and perimeter error), so they score the same. Which one wins depends on the random feature order, and the two thresholds disagree only on test points that fall between them. Same model on the training data, slightly different function elsewhere.

### Histogram-based gradient boosting

`HistGradientBoostingRegressor` and `HistGradientBoostingClassifier` first bucket each feature into at most 255 bins, then search splits over bins instead of sorted values. That makes them far faster on large data (the cost of finding a split no longer depends on the number of distinct values), and they handle missing values natively by learning which side of each split NaNs go to. Early stopping is on by default when there are more than 10,000 rows. They grow trees leaf by leaf, limited by `max_leaf_nodes` (default 31), in the style of LightGBM.

```python
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

models = {
    "linear regression": LinearRegression(),
    "random forest (300 trees)": RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1),
    "GradientBoosting (sklearn)": sk_reg,
    "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=0),
}
for name, model in models.items():
    if name != "GradientBoosting (sklearn)":
        model.fit(X_train, y_train)
    print(f"{name:<28} test RMSE {rmse(y_test, model.predict(X_test)):.3f}")

X_missing = X_train.copy()
rng = np.random.default_rng(0)
X_missing[rng.random(X_missing.shape) < 0.1] = np.nan          # knock out 10% of the values
hgb_nan = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X_missing, y_train)
print(f"{'HistGB with 10% NaN in train':<28} test RMSE {rmse(y_test, hgb_nan.predict(X_test)):.3f}")
```

Expected output:

```text
linear regression            test RMSE 2.584
random forest (300 trees)    test RMSE 1.848
GradientBoosting (sklearn)   test RMSE 1.234
HistGradientBoosting         test RMSE 1.338
HistGB with 10% NaN in train test RMSE 1.542
```

The relationship is nonlinear, so the linear model is worst. Boosting beats the random forest clearly here. A plausible reason: Friedman #1 is y = 10·sin(π·x₁·x₂) + 20·(x₃ − 0.5)² + 10·x₄ + 5·x₅ + noise, mostly a sum of one-feature effects, and a sum of shallow trees builds exactly that kind of function, while each deep random-forest tree must approximate the whole surface at once and averaging cannot remove their shared bias. HistGradientBoosting with default leaf-wise trees is not tuned for this small dataset; the point of the last line is that it trains on data with holes without any imputation step. Do not read a ranking of libraries into one dataset.

### Monotonic constraints

In credit scoring and insurance a model must often obey a rule the data may break by chance: **more debt must never lower the predicted risk**, and more income must never raise it. A regulator, a customer and a risk officer can all explain such a rule, while a dip in a sparse region is unexplainable. `HistGradientBoostingClassifier(monotonic_cst=[...])` takes one entry per column (+1 risk must not fall as the column rises, -1 must not rise, 0 free) and refuses splits that would break the rule ([Treveil et al. 2020](#references), chapter 9, give this credit use case). The code is in [`src/monotone_credit.py`](src/monotone_credit.py).

Invented applicants: `debt_ratio`, `income` and `age`. Risk truly rises with debt and falls with income; age does nothing. Applicants with debt above 2 are about 2% of the data, and in this sample those few happen to look safer than their neighbours (a small-sample accident). We fit one free model and one constrained model, test monotonicity over a grid for 200 applicants, and print one applicant's predicted risk as debt rises.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from monotone_credit import make_credit, monotone_violations

Xc, yc = make_credit()
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.4, random_state=0, stratify=yc)
debt_grid, income_grid = np.linspace(0, 3, 61), np.linspace(1, 8, 50)
applicant = lambda d: np.array([[d, 3.3, 45.0]])
print("model          AUC     applicants where risk dips as debt rises   as income rises   risk at debt 1.0 / 1.5 / 2.0 / 2.5")
for name, cst in [("free", None), ("monotone", [1, -1, 0])]:
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0, monotonic_cst=cst).fit(Xc_tr, yc_tr)
    path = [m.predict_proba(applicant(d))[0, 1] for d in (1.0, 1.5, 2.0, 2.5)]
    print(f"{name:<10} {roc_auc_score(yc_te, m.predict_proba(Xc_te)[:, 1]):.4f}   "
          f"{monotone_violations(m.predict_proba, Xc_te, 0, 1, debt_grid):>30.0%}   "
          f"{monotone_violations(m.predict_proba, Xc_te, 1, -1, income_grid):>14.0%}   "
          + " / ".join(f"{p:.3f}" for p in path))
```

Expected output:

```text
model          AUC     applicants where risk dips as debt rises   as income rises   risk at debt 1.0 / 1.5 / 2.0 / 2.5
free       0.6783                             100%             100%   0.204 / 0.814 / 0.858 / 0.684
monotone   0.6898                               0%               0%   0.213 / 0.638 / 0.683 / 0.683
```

The free model puts the risk of one applicant at 0.81 for debt 1.5, 0.86 at 2.0 and **0.68 at 2.5**: more debt, less risk, just because the few high-debt applicants in the training sample were lucky. Every one of the 200 test applicants has some dip over the debt grid, and some over the income grid as well. The constrained model is monotone for all of them in both constrained columns, and here its AUC is even slightly higher (0.690 against 0.678), since the rule encodes something true that the sample did not show. The constraint can cost accuracy where the real relationship is not monotone, so apply it only where you can defend the direction, and check the cost as above. Note that the constrained prediction goes flat between 2.0 and 2.5 instead of falling; it does not invent knowledge about the sparse region.

**A word on claim amounts.** For insurance claims or any non-negative amount with many exact zeros and a long right tail, the classic model is a **Tweedie** generalised linear model, which treats a claim amount as a sum of a random number of random claim sizes. scikit-learn has `TweedieRegressor` (a power parameter between 1 and 2 gives that compound shape, with a log link) and boosting libraries such as LightGBM and XGBoost offer a matching Tweedie loss (check the exact parameter names in their documentation). Insurance teams use such models widely ([Treveil et al. 2020](#references) mention them for claim modelling). Linear models of this kind are easy to audit, which is why they remain the base case that a boosted model must beat.

### XGBoost, LightGBM, CatBoost

Three libraries dominate production gradient boosting (as of 2026). They are not installed in this book's environment, so the code below is optional and not run.

- **XGBoost** ([Chen and Guestrin 2016](#references)) uses the gradient g and Hessian h of the loss to score splits, adds L1/L2 penalties on leaf values, and handles sparse inputs.
- **LightGBM** ([Ke et al. 2017](#references)) popularized histogram bins and leaf-wise tree growth, and samples rows by gradient size (GOSS) to train faster.
- **CatBoost** ([Prokhorenkova et al. 2018](#references)) is built around categorical features: it encodes them with target statistics computed in an "ordered" way that avoids leaking a row's own label into its encoding.

```python
# no-run  (optional: pip install xgboost lightgbm catboost)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4,
                 early_stopping_rounds=50).fit(X_train, y_train, eval_set=[(X_val, y_val)])
lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=31).fit(
    X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50)])
CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=6, verbose=0).fit(
    X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
```

All three expose the same ideas you built: a loss, a learning rate, a number of rounds chosen by early stopping on a validation set, and limits on tree size.

### The four tree ensembles side by side

Bagging, random forests, boosting and Bayesian additive regression trees ([7.8](../../07-statistical-learning-theory/08-mcmc/README.md), Step 7) all average or add many trees, and they differ in how the trees are grown and what keeps them from overfitting.

| | Bagging | Random forest | Boosting | BART |
|---|---|---|---|---|
| How trees are grown | Deep trees on bootstrap samples | Deep trees on bootstrap samples, a random subset of features at each split | Small trees fit to the current residual (or gradient) | Small trees, each re-fit to the partial residual of the others, by MCMC |
| Independent or sequential | Independent | Independent | Sequential, each round depends on the last | Cycled over repeatedly, each update depends on the others |
| Main knobs | Number of trees | Number of trees, features per split, leaf size | Rounds, learning rate, tree depth, subsample | Number of trees, prior on depth and leaf size, sweeps, burn-in |
| What controls overfitting | Averaging reduces variance; more trees never hurt | Same, and decorrelated trees reduce variance further | Shrinkage and early stopping; too many rounds do overfit | Priors keep trees small; more sweeps never hurt |
| Uncertainty | Spread of the trees (not a posterior) | Spread of the trees (not a posterior) | None built in | Posterior draws give intervals |

The practical ordering on tabular data is usually boosting at its best, then BART and random forests close behind, then bagging. Boosting needs the most tuning, and forests and BART work well with defaults. The costs differ: forests train in parallel, boosting is sequential, and BART runs a long chain, so it is the slowest of the four.

These four families combine trees of one kind. A fifth way, **stacking** (Step 6), combines *different* kinds of models, such as a linear model, nearest neighbours, a forest and a boosted ensemble, by training a blender on their out-of-fold predictions. It is the least tied to trees and the most expensive, since every base model is fitted several times, and it pays off when the members are accurate in different regions.

## Common mistakes

- **Training the blender on in-fold predictions.** Base models predict their own training rows too well, so the blender over-trusts the most flexible one. Use out-of-fold predictions, as `StackingClassifier(cv=...)` does.
- **Tuning the number of trees on the test set.** Early stopping *is* tuning. Use a separate validation set (or cross-validation), and look at the test set once.
- **Learning rate 1 by default.** It converges in few trees and overfits quickly, as Step 3 showed. Start at 0.1 or lower and let early stopping pick M.
- **Deep trees by habit.** Random forests want deep trees; boosting wants shallow ones (depth 2 to 8). Depth sets the order of feature interactions each tree can express; depth 1 gives an additive model.
- **Treating the output of a log-loss booster as probabilities without checking.** The raw score is a log-odds. `predict_proba` applies the sigmoid, but heavy boosting can still be overconfident; check calibration (chapter 6.6) before using probabilities as risks.
- **Expecting bit-identical models across libraries.** XGBoost, LightGBM, HistGradientBoosting and GradientBoosting differ in split finding, binning, regularization and defaults. Compare them on validation metrics, not on parameters.
- **A monotone constraint nobody can defend.** Impose a direction only where the domain says it must hold, and compare the constrained and free models on held-out data; where the true effect is not monotone the constraint costs accuracy.

## Summary

- Gradient boosting builds F_M = F_0 + ν·Σ h_m, where each tree h_m is fit to the pseudo-residuals rᵢ = −∂L/∂F at the current predictions: gradient descent in function space.
- Squared loss: F_0 = mean, rᵢ = yᵢ − Fᵢ, leaf value = mean residual.
- Log-loss with F = log-odds: F_0 = log(ȳ/(1 − ȳ)), rᵢ = yᵢ − pᵢ, leaf value = Σ(y − p) / Σ p(1 − p), one Newton step.
- Learning rate and number of trees trade off; use a small ν and choose M by early stopping on validation data. Keep trees shallow.
- Histogram-based boosting (scikit-learn's HistGradientBoosting, LightGBM, XGBoost's `hist`) bins features for speed and handles missing values natively.
- AdaBoost re-weights rows: fit a stump on the weighted data, give it the vote α = ½ ln((1 − ε)/ε), multiply each weight by exp(−α y h), renormalise, and predict the sign of the weighted vote. It is forward stagewise modelling with exponential loss, so it is a special case of the gradient boosting loop with an exact line search.
- Bagging and random forests average independent deep trees (more trees never overfit); boosting adds small trees one after another (rounds, learning rate and depth need tuning); BART samples a sum of small trees by MCMC. The table in "The four tree ensembles side by side" lists how each is grown and what limits its overfitting.
- Stacking trains a simple blender on the out-of-fold predictions of diverse base models, then refits the base models on all rows; it usually beats both the best member and an equal-weight vote, and a second layer rarely adds more.
- `monotonic_cst` makes histogram boosting obey a rule such as "more debt never lowers risk", removing dips caused by sparse regions; check it on a grid. Claim amounts with many zeros suit a Tweedie GLM as the auditable baseline.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Freund, Y., Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 119–139. https://doi.org/10.1006/jcss.1997.1504
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
- Friedman, J. H. (2002). Stochastic gradient boosting. *Computational Statistics & Data Analysis*, 38(4), 367–378. https://doi.org/10.1016/S0167-9473(01)00065-2
- Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of KDD 2016*, 785–794. https://doi.org/10.1145/2939672.2939785
- Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. *Advances in Neural Information Processing Systems 31*.
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 8.2.3, "Boosting".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 6, "Ensemble Learning and Random Forests" (boosting, stacking).
- scikit-learn developers. Gradient-boosted trees, user guide. https://scikit-learn.org/stable/modules/ensemble.html
- Freund, Y., Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 119–139.
- Friedman, J., Hastie, T., Tibshirani, R. (2000). Additive logistic regression: a statistical view of boosting. *Annals of Statistics*, 28(2), 337–407.
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 6, section "Boosting" (the boosting algorithm).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 8.2.4, "Bayesian additive regression trees", and 8.2.5, "Summary of tree ensemble methods".
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259. https://doi.org/10.1016/S0893-6080(05)80023-1
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (monotonic constraints in credit scoring, Tweedie models for claims)
