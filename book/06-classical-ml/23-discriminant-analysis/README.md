# 6.23 Linear and quadratic discriminant analysis

> Track: **Deep** · Time: ~95 min · Prerequisites: [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md), [6.5 Logistic regression](../05-logistic-regression/README.md), [6.9 Naive Bayes](../09-naive-bayes/README.md)
>
> You will be able to: derive the linear discriminant function from Bayes' rule and Gaussian class densities, get the same direction from Fisher's variance-ratio criterion, implement LDA and QDA from scratch and match scikit-learn, explain when quadratic boundaries pay for their extra parameters, and compare the decision regions of LDA, logistic regression, a spline-additive logistic model and a tree.

**Origin.** Ronald Fisher (1936) asked how to combine four flower measurements into one number that best separates iris species, and found the direction that maximizes between-group relative to within-group variance. Fisher's problem did not assume Gaussians; the connection to Bayes' rule with Gaussian classes and a shared covariance was made explicit by C. R. Rao (1948) and by later textbooks. Quadratic discriminant analysis drops the shared-covariance assumption. Jerome Friedman (1989) introduced regularized discriminant analysis, which shrinks between the two ([Fisher 1936](#references), [Rao 1948](#references), [Friedman 1989](#references)).

## Why this matters

Logistic regression models P(y | x) directly. A *generative* classifier does the opposite: it models how each class produces x, P(x | y), and then uses Bayes' rule to get P(y | x). When the class-conditional model is roughly right, the generative route needs less data and gives well-behaved probabilities even with few observations per class and several classes, which is why LDA is a standard baseline for multi-class problems with moderate dimension. It also gives a supervised way to reduce dimension: at most K − 1 directions carry all the class information. And it makes the bias-variance trade of [6.3](../03-bias-variance-and-overfitting/README.md) concrete: LDA (shared covariance) is stable but rigid, QDA (a covariance per class) is flexible but needs many parameters. Seeing LDA, logistic regression and naive Bayes ([6.9](../09-naive-bayes/README.md)) as three points on one map of assumptions makes it clear which to try first.

## Intuition

Picture two clouds of points, one per class. If both are roughly ellipses of the *same* size and tilt, the best dividing line is straight and sits between their centres, tilted to respect the ellipses' shape: it is not the perpendicular bisector of the centres unless the clouds are round. If one cloud is long and thin and the other round and fat, a straight line cannot separate them well and the best boundary curves around the thin one. LDA assumes the first picture and QDA the second.

Fisher's view needs no probabilities. Project all points onto a line. Good directions make the two class means far apart *relative to the spread inside each class*. The best direction has a closed form: the difference between the means, "straightened" by the inverse of the within-class covariance. The two stories give the same line.

## The idea, precisely

**Bayes' rule with Gaussian classes.** Suppose class k has prior π_k and x | y = k ~ N(μ_k, Σ_k). The posterior is P(y = k | x) ∝ π_k N(x; μ_k, Σ_k). Taking logs and dropping what is the same for every class gives the **discriminant score**

```text
QDA:  δ_k(x) = −½ log|Σ_k| − ½ (x − μ_k)ᵀ Σ_k⁻¹ (x − μ_k) + log π_k
```

which is quadratic in x. If all classes share one covariance Σ, the terms xᵀΣ⁻¹x and log|Σ| are identical for every class and cancel, leaving the linear score

```text
LDA:  δ_k(x) = xᵀ Σ⁻¹ μ_k − ½ μ_kᵀ Σ⁻¹ μ_k + log π_k
```

The prediction is the class with the largest δ_k, and the posterior probabilities are the **softmax** of the scores: P(y = k | x) = e^{δ_k} / Σ_j e^{δ_j}. The boundary between two classes is where their scores are equal: a hyperplane for LDA (normal vector Σ⁻¹(μ₁ − μ₀)), a quadric surface for QDA. This is exactly the form of the logistic regression of [6.5](../05-logistic-regression/README.md): with a shared covariance the log-odds of Gaussian classes are linear in x. The two models therefore draw nearly the same boundary; they differ in how they estimate it. Logistic regression fits the weights to maximize the conditional likelihood and makes no assumption about x; LDA estimates means and covariance, and is more efficient if the Gaussian assumption holds and worse if it does not.

**Estimation.** Use the class frequencies for π_k, the class averages for μ_k, and for LDA the pooled within-class covariance Σ = Σ_k Σ_{i in k} (x_i − μ_k)(x_i − μ_k)ᵀ / (n − K) (the textbook divisor; scikit-learn divides by n instead, a factor n/(n − K) that shrinks as n grows). QDA uses each class's own sample covariance.

**Fisher's criterion.** Let S_W = Σ_k Σ_{i in k}(x_i − μ_k)(x_i − μ_k)ᵀ be the within-class scatter and S_B = Σ_k n_k(μ_k − μ)(μ_k − μ)ᵀ the between-class scatter (μ the overall mean). Project onto a direction w. The projected between-class and within-class variance are wᵀS_Bw and wᵀS_Ww, and Fisher chooses w to maximize their ratio J(w) = wᵀS_Bw / wᵀS_Ww. Setting the gradient to zero gives the generalized eigenproblem S_B w = λ S_W w. For two classes S_B has rank one, S_B w = (μ₁ − μ₀)((μ₁ − μ₀)ᵀw) up to a constant, so S_B w always points along μ₁ − μ₀, and the solution is

```text
w ∝ S_W⁻¹ (μ₁ − μ₀)
```

which is the normal of the LDA boundary. With K classes, S_B has rank at most K − 1, so there are at most K − 1 useful directions: **LDA as supervised dimension reduction**. Unlike PCA ([6.15](../15-pca/README.md)), which keeps the directions of largest variance whatever the labels, these directions are chosen to separate the classes.

**Parameters and the trade.** For K classes and p features, LDA estimates K p means and p(p + 1)/2 covariance numbers; QDA estimates K p(p + 1)/2 covariance numbers. Past a few features QDA needs many observations per class. When the true covariances differ, LDA is biased; when they do not, QDA's extra flexibility is pure variance. Regularized discriminant analysis and shrinkage (`shrinkage="auto"` in scikit-learn) interpolate. **Naive Bayes** ([6.9](../09-naive-bayes/README.md)) with Gaussian features is QDA with *diagonal* covariances: even fewer parameters, and a bias when features are correlated.

### Four classifiers, four log-odds

Compare the classifiers of this part through one quantity, the log-odds of class k against a reference class K, log(P(k | x)/P(K | x)). Bayes' rule makes the evidence from each model explicit:

| Method | Log-odds of class k against class K | Shape in x | How the parameters are fitted |
| --- | --- | --- | --- |
| LDA | a + Σⱼ bⱼ xⱼ, with b = Σ⁻¹(μₖ − μ_K) | linear | class means and one pooled covariance (a joint Gaussian model of x and y) |
| QDA | a + Σⱼ bⱼ xⱼ + Σⱼ Σₗ cⱼₗ xⱼ xₗ | quadratic, with cross terms | class means and one covariance per class |
| Naive Bayes | a + Σⱼ gⱼ(xⱼ), with gⱼ(xⱼ) = log(f_kⱼ(xⱼ)/f_Kⱼ(xⱼ)) | additive: one free curve per feature, no cross terms | one-dimensional densities f_kⱼ, fitted by counting |
| Multinomial logistic | a + Σⱼ bⱼ xⱼ | linear | maximize the conditional likelihood of y given x |

Reading the table gives several facts. QDA contains LDA: set the quadratic terms to zero, which is what a shared covariance does. Naive Bayes contains every linear classifier whose boundary is a hyperplane, since gⱼ(xⱼ) = bⱼxⱼ is one of the allowed curves; and a naive Bayes with Gaussian densities, one *shared* variance per feature, is exactly LDA with a diagonal covariance, which Step 5 checks. A naive Bayes with a different density per class has curved gⱼ but still no interaction between features: it is an **additive** model, the same form as the generalized additive models of [6.22](../22-splines-and-gams/README.md), and that is why a wrong independence assumption does not stop it from working. LDA and logistic regression have the same linear form, but LDA's coefficients come from a model of x, which is more efficient if x is Gaussian, while logistic regression's come from fitting y given x and makes no assumption about x. Finally kNN has no such formula at all: it assumes no shape, and it needs n much larger than p to find neighbours that are really near. For two classes, least squares on a 0/1 target gives a direction proportional to the LDA direction ([6.5](../05-logistic-regression/README.md) shows this numerically), which is why a linear probability model ranks well though its numbers are not probabilities.

## Build it

The code is in [`src/discriminant_scratch.py`](src/discriminant_scratch.py).

### Step 1: LDA and QDA from Bayes' rule

We fit both on the iris data (150 flowers, 4 measurements, 3 species), compute the scores δ_k(x) and softmax probabilities, and compare with scikit-learn. scikit-learn divides the covariance by n; we pass `unbiased=False` to use the same estimate.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from discriminant_scratch import (discriminant_scores, fisher_direction_two_class, fisher_directions, fisher_ratio,
                                  lda_fit, make_two_gaussians, predict, predict_proba, qda_fit, scatter_matrices)

X_i, y_i = load_iris(return_X_y=True)
lda = lda_fit(X_i, y_i, unbiased=False)
qda = qda_fit(X_i, y_i, unbiased=False)
sk_lda = LinearDiscriminantAnalysis(solver="lsqr").fit(X_i, y_i)
sk_qda = QuadraticDiscriminantAnalysis().fit(X_i, y_i)

print("priors:", lda.priors.round(3), "| class means of petal length:", lda.means[:, 2].round(2))
print("LDA max |probability difference| from scikit-learn:", f"{np.abs(predict_proba(lda, X_i) - sk_lda.predict_proba(X_i)).max():.1e}")
print("QDA max |probability difference| from scikit-learn:", f"{np.abs(predict_proba(qda, X_i) - sk_qda.predict_proba(X_i)).max():.1e}")
print("training accuracy: LDA", np.mean(predict(lda, X_i) == y_i).round(3), "| QDA", np.mean(predict(qda, X_i) == y_i).round(3))

x_new = np.array([[6.0, 2.9, 4.5, 1.4]])
print("scores delta_k:", discriminant_scores(lda, x_new).round(2), "-> posterior", predict_proba(lda, x_new).round(3))
```

Expected output:

```text
priors: [0.333 0.333 0.333] | class means of petal length: [1.46 4.26 5.55]
LDA max |probability difference| from scikit-learn: 8.9e-15
QDA max |probability difference| from scikit-learn: 1.2e-15
training accuracy: LDA 0.98 | QDA 0.98
scores delta_k: [[25.6  75.85 69.36]] -> posterior [[0.    0.998 0.002]]
```

Our probabilities and scikit-learn's agree to rounding error for both models. The example flower scores far higher for the middle class, and its posterior is nearly all on that class. The scores are only meaningful relative to each other; the softmax turns them into probabilities.

### Step 2: Fisher's direction gives the same line

For two classes we check, numerically, the claim that S_W⁻¹(μ₁ − μ₀) maximizes the Fisher ratio and is the LDA normal. We use the two harder iris species (versicolor and virginica), then simulate two Gaussian clouds with a shared tilted covariance. A random search over directions never beats the closed form.

```python
mask = y_i > 0
X2, y2 = X_i[mask], y_i[mask]
w_f = fisher_direction_two_class(X2, y2)
coef = LinearDiscriminantAnalysis().fit(X2, y2).coef_[0]
print("Fisher direction (unit length):", w_f.round(3))
print("scikit-learn LDA coef_ (unit length):", (coef / np.linalg.norm(coef)).round(3), "| cosine:", round(abs(w_f @ coef) / np.linalg.norm(coef), 6))

rng_d = np.random.default_rng(0)
ratios = [fisher_ratio(rng_d.normal(size=4), X2, y2) for _ in range(20000)]
print(f"Fisher ratio at the closed form: {fisher_ratio(w_f, X2, y2):.3f}; best of 20000 random directions: {max(ratios):.3f}")

# the multi-class version: S_B v = lambda S_W v, at most K - 1 = 2 nonzero eigenvalues
vals, V = fisher_directions(X_i, y_i)
Zs = LinearDiscriminantAnalysis(solver="eigen").fit(X_i, y_i).transform(X_i)
print("eigenvalues:", vals.round(3), "| the other directions carry nothing")
print("correlation with scikit-learn's transform, components 1 and 2:",
      [round(float(abs(np.corrcoef((X_i @ V)[:, i], Zs[:, i])[0, 1])), 4) for i in range(2)])
SW, SB = scatter_matrices(X_i, y_i)
print("share of the class separation on the first direction:", round(vals[0] / vals.sum(), 4))
```

Expected output:

```text
Fisher direction (unit length): [-0.227 -0.356  0.445  0.79 ]
scikit-learn LDA coef_ (unit length): [-0.227 -0.356  0.445  0.79 ] | cosine: 1.0
Fisher ratio at the closed form: 3.627; best of 20000 random directions: 3.620
eigenvalues: [32.192  0.285] | the other directions carry nothing
correlation with scikit-learn's transform, components 1 and 2: [1.0, 1.0]
share of the class separation on the first direction: 0.9912
```

The closed-form direction beats every random one and is parallel to the LDA coefficients. For the three species, the eigenvalue of the first discriminant direction is over a hundred times that of the second: one linear combination of the four measurements separates almost everything, which is why plotting the iris data in the first discriminant coordinate shows three clean groups. The directions we compute are proportional to scikit-learn's up to sign and scale.

### Step 3: when does the quadratic boundary pay?

LDA assumes one covariance, QDA one per class. Two simulated settings with two features: in the first both classes share the same covariance, in the second class 1 has a different tilt and 2.5 times the scale. We average 5-fold cross-validated accuracy over 10 simulated data sets for each of two sample sizes.

```python
from sklearn.model_selection import cross_val_score

print("covariances    n    LDA accuracy   QDA accuracy")
for label, ratio in (("equal", 1.0), ("unequal", 2.5)):
    for n_s in (60, 400):
        acc_l, acc_q = [], []
        for seed in range(10):
            Xs, ys = make_two_gaussians(n_s, sep=2.0, cov_ratio=ratio, seed=seed)
            acc_l.append(cross_val_score(LinearDiscriminantAnalysis(), Xs, ys, cv=5).mean())
            acc_q.append(cross_val_score(QuadraticDiscriminantAnalysis(), Xs, ys, cv=5).mean())
        print(f"{label:>9}  {n_s:>5}   {np.mean(acc_l):>10.3f}   {np.mean(acc_q):>12.3f}")
```

Expected output:

```text
covariances    n    LDA accuracy   QDA accuracy
    equal     60        0.913          0.915
    equal    400        0.885          0.885
  unequal     60        0.787          0.837
  unequal    400        0.772          0.832
```

With equal covariances the two models tie (QDA's extra covariance parameters cost little here, with only two features); with unequal covariances QDA wins by a margin that LDA cannot close with more data, because LDA's error is bias, not variance.

### Step 4: exploring the predictions

On two features we can see the models' decision regions. We compare LDA, logistic regression, an additive spline logistic model (a logistic GAM in scikit-learn dress: spline features per variable plus a ridge-penalized logistic regression; the from-scratch version is in [6.22](../22-splines-and-gams/README.md)) and a depth-3 tree on a fine grid, first for Gaussian classes with a shared covariance, then for a set whose true boundary is curved (unequal covariances).

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.tree import DecisionTreeClassifier
from discriminant_scratch import agreement, ascii_regions, grid_points

def four_models(Xs, ys):
    return {
        "LDA": LinearDiscriminantAnalysis().fit(Xs, ys),
        "logistic": LogisticRegression().fit(Xs, ys),
        "spline-logistic": make_pipeline(SplineTransformer(n_knots=6), LogisticRegression(C=1.0, max_iter=1000)).fit(Xs, ys),
        "tree depth 3": DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xs, ys),
    }

for label, ratio in (("shared covariance", 1.0), ("unequal covariances", 3.0)):
    Xs, ys = make_two_gaussians(800, sep=2.0, cov_ratio=ratio, seed=0)
    pts, xs_g, ys_g = grid_points(Xs, 60, 0.0)
    models = four_models(Xs, ys)
    preds = {k: m.predict(pts) for k, m in models.items()}
    print(f"--- {label}: share of the grid on which each pair of models agrees")
    names = list(preds)
    for a in names:
        print(f"{a:>16}: " + "  ".join(f"{agreement(preds[a], preds[b]):.3f}" for b in names))
    print("accuracy on the training data:", {k: round(float(np.mean(m.predict(Xs) == ys)), 3) for k, m in models.items()})
    if ratio == 1.0:
        print("LDA regions:\n" + ascii_regions(preds["LDA"], 60))
        print("tree regions:\n" + ascii_regions(preds["tree depth 3"], 60))
```

Expected output:

```text
--- shared covariance: share of the grid on which each pair of models agrees
             LDA: 1.000  0.997  0.937  0.923
        logistic: 0.997  1.000  0.941  0.924
 spline-logistic: 0.937  0.941  1.000  0.925
    tree depth 3: 0.923  0.924  0.925  1.000
accuracy on the training data: {'LDA': 0.892, 'logistic': 0.896, 'spline-logistic': 0.891, 'tree depth 3': 0.894}
LDA regions:
...............#####
..............######
.............#######
............########
...........#########
..........##########
.........###########
........############
.......#############
......##############
tree regions:
....................
....................
...........#########
...........#########
...........#########
.........###########
.........###########
........############
........############
........############
--- unequal covariances: share of the grid on which each pair of models agrees
             LDA: 1.000  0.988  0.845  0.833
        logistic: 0.988  1.000  0.851  0.842
 spline-logistic: 0.845  0.851  1.000  0.883
    tree depth 3: 0.833  0.842  0.883  1.000
accuracy on the training data: {'LDA': 0.771, 'logistic': 0.774, 'spline-logistic': 0.812, 'tree depth 3': 0.831}
```

For the shared-covariance data, LDA and logistic regression agree on almost the whole grid (their lines nearly coincide), as the theory predicts, the spline-logistic model is close to both, and the tree differs most: its boundary is a staircase of axis-parallel steps, and it can change class abruptly at a threshold far from where a straight line would. For curved boundaries the picture changes: the linear models agree with each other and disagree with the spline-logistic model and the tree, which can bend. The additive model is the compromise: smooth like the linear models, flexible like the tree.

To see the 2 × 2 grid of regions, draw the four prediction grids with `contourf` (not run here, so the chapter stays free of image files):

```python
# no-run
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True, sharey=True)
for ax, (name, model) in zip(axes.ravel(), models.items()):
    Z = model.predict(pts).reshape(len(ys_g), len(xs_g))
    ax.contourf(xs_g, ys_g, Z, alpha=0.25, levels=[-0.5, 0.5, 1.5])
    ax.scatter(Xs[:, 0], Xs[:, 1], c=ys, s=8)
    ax.set_title(name)
plt.show()
```

### Step 5: the log-odds forms, checked numerically

A linear function has zero **second difference** along every line, f(p + hd) − 2f(p) + f(p − hd) = 0. An additive function g₁(x₁) + g₂(x₂) has zero **mixed difference**, f(x + h, y + h) − f(x + h, y) − f(x, y + h) + f(x, y) = 0. We use these as tests on the log-odds of each model, fitted to two Gaussian classes with different covariances (the data of Step 3 with cov_ratio = 2). The code is in [`discriminant_scenarios.py`](src/discriminant_scenarios.py). The largest absolute value over 20 random lines or points is shown, and values below 1e-9 (rounding error) are printed as zero.

```python
from discriminant_scenarios import fit_gaussian_nb, mixed_difference, nb_log_odds, second_difference_along_line

X4, y4 = make_two_gaussians(600, sep=1.5, cov_ratio=2.0, seed=1)
rng_d = np.random.default_rng(0)
lines = [(rng_d.normal(size=2), rng_d.normal(size=2)) for _ in range(20)]

def sk_log_odds(model):
    def f(Xq):
        lp = model.predict_log_proba(Xq)
        return lp[:, 1] - lp[:, 0]
    return f

models = {
    "LDA": sk_log_odds(LinearDiscriminantAnalysis().fit(X4, y4)),
    "QDA": sk_log_odds(QuadraticDiscriminantAnalysis().fit(X4, y4)),
    "Gaussian NB, shared variance": lambda Xq: nb_log_odds(fit_gaussian_nb(X4, y4, shared_variance=True), Xq),
    "Gaussian NB, class variances": lambda Xq: nb_log_odds(fit_gaussian_nb(X4, y4), Xq),
    "logistic regression": sk_log_odds(LogisticRegression(C=1e6, max_iter=1000).fit(X4, y4)),
}
print(f"{'log-odds of':>30} {'max |2nd difference|':>22} {'max |mixed difference|':>24}")
for name, f in models.items():
    sd = max(abs(second_difference_along_line(f, p, d)) for p, d in lines)
    md = max(abs(mixed_difference(f, p)) for p, _ in lines)
    fmt = lambda v: "0 (< 1e-9)" if v < 1e-9 else f"{v:.2g}"
    print(f"{name:>30} {fmt(sd):>22} {fmt(md):>24}")

m_sh = fit_gaussian_nb(X4, y4, shared_variance=True)
mu0, mu1, var_d = m_sh["mu"][0], m_sh["mu"][1], m_sh["var"][0]
w_d = (mu1 - mu0) / var_d
b_d = m_sh["log_prior_ratio"] - 0.5 * np.sum((mu1 ** 2 - mu0 ** 2) / var_d)
print("NB with shared variances equals LDA with a diagonal covariance:", np.allclose(nb_log_odds(m_sh, X4), X4 @ w_d + b_d))
```

Expected output:

```text
                   log-odds of   max |2nd difference|   max |mixed difference|
                           LDA             0 (< 1e-9)               0 (< 1e-9)
                           QDA                    2.4                     0.33
  Gaussian NB, shared variance             0 (< 1e-9)               0 (< 1e-9)
  Gaussian NB, class variances                   0.62               0 (< 1e-9)
           logistic regression             0 (< 1e-9)               0 (< 1e-9)
NB with shared variances equals LDA with a diagonal covariance: True
```

The pattern matches the table. LDA, logistic regression and the shared-variance NB have second differences of zero up to rounding, so their log-odds are linear. The NB with class-specific variances has curved log-odds (large second difference) but a mixed difference of zero up to rounding: additive, no interactions. QDA is the only one with a nonzero mixed difference, the xⱼxₗ term, which is exactly the capacity that lets it model the different tilts of the two covariances.

### Step 6: six scenarios, six winners

No method wins everywhere, and the way to see it is to run all of them on data whose truth is known. Each scenario has two features and 50 training points per class; the test error is measured on 2,000 fresh points; everything is repeated for 20 training sets and shown as mean ± standard deviation of the test error rate. The scenarios: (1) independent normal features with different means, (2) correlated normal features with a shared covariance, (3) t-distributed features with 3 degrees of freedom and different means, (4) normal features with different covariances (correlation +0.5 in one class, −0.5 in the other), (5) labels drawn from a logistic model that is quadratic in x₁, x₂ and x₁x₂, and (6) labels from a much more nonlinear truth (a product of sines). The k of "kNN-CV" is chosen by 5-fold CV from {1, 3, 5, 9, 15, 25}.

```python
import warnings
from discriminant_scenarios import METHODS, SCENARIOS, run_scenarios

warnings.simplefilter("ignore")
results = run_scenarios(n_per_class=50, n_reps=20, n_test_per_class=1000, seed=0)
print(f"{'':>9}" + "".join(f"{m:>14}" for m in METHODS))
for k, per_method in results.items():
    print(f"scenario {k}" + "".join(f"{per_method[m].mean():>8.3f}±{per_method[m].std():.3f}" for m in METHODS))
for k in SCENARIOS:
    print(f"  {k}: {SCENARIOS[k]}")
```

Expected output:

```text
               logistic           LDA           QDA            NB         kNN-1        kNN-CV
scenario 1   0.274±0.010   0.274±0.009   0.277±0.009   0.276±0.009   0.354±0.019   0.292±0.022
scenario 2   0.204±0.008   0.203±0.009   0.205±0.009   0.225±0.016   0.277±0.018   0.221±0.013
scenario 3   0.325±0.017   0.325±0.019   0.369±0.043   0.366±0.043   0.413±0.022   0.343±0.033
scenario 4   0.400±0.014   0.400±0.014   0.329±0.015   0.405±0.020   0.381±0.018   0.353±0.012
scenario 5   0.493±0.011   0.493±0.011   0.268±0.014   0.314±0.014   0.333±0.019   0.295±0.021
scenario 6   0.495±0.015   0.496±0.016   0.308±0.061   0.496±0.021   0.281±0.013   0.258±0.017
  1: independent normals, different means
  2: correlated normals (rho = -0.5, shared), different means
  3: t(3) features, different means
  4: normals with different covariances (rho = +0.5 and -0.5)
  5: logistic truth quadratic in x1, x2 and x1*x2
  6: highly nonlinear (sine-product) truth
```

Read the winners row by row. Scenarios 1 and 2 are generated exactly as LDA assumes, so LDA and logistic regression are best (QDA and NB are close, kNN-1 is clearly worse, and NB loses a little when features are correlated in scenario 2). Scenario 3 has heavy tails, which break the Gaussian assumption behind QDA and NB; the linear methods still do well. In scenario 4 the covariances differ, so QDA wins (0.33) and the linear models are clearly worse (0.40). Scenario 5 has a quadratic boundary: the linear methods have no signal to use (error near 0.5), QDA's quadratic form fits, and the others are in between. Scenario 6 is too irregular for any parametric form here, so the nonparametric kNN with a tuned k wins, while the 1-NN is hurt by variance. The moral is the one of [6.8](../08-k-nearest-neighbors/README.md) and [6.3](../03-bias-variance-and-overfitting/README.md): a method whose assumptions match the truth beats a flexible one, and a flexible one wins when nothing simple matches.

## Use it

scikit-learn's `LinearDiscriminantAnalysis` offers three solvers: `"svd"` (the default; no covariance matrix is formed, which suits many features), `"lsqr"` and `"eigen"` (both support `shrinkage`, which pulls the covariance toward a scaled identity and is the cure when p is near n). `QuadraticDiscriminantAnalysis` has `reg_param` for the same purpose. `transform` gives the discriminant coordinates.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

Xw, yw = load_wine(return_X_y=True)
for name, model in [("LDA, svd", LinearDiscriminantAnalysis()),
                    ("LDA, lsqr + auto shrinkage", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                    ("QDA", QuadraticDiscriminantAnalysis()),
                    ("QDA, reg_param 0.3", QuadraticDiscriminantAnalysis(reg_param=0.3)),
                    ("logistic regression (scaled)", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))]:
    print(f"{name:>30}: 5-fold CV accuracy {cross_val_score(model, Xw, yw, cv=5).mean():.3f}")

lda_w = LinearDiscriminantAnalysis().fit(Xw, yw)
print("discriminant coordinates of the wine data, shape:", lda_w.transform(Xw).shape,
      "| explained variance ratio:", lda_w.explained_variance_ratio_.round(3))
```

Expected output:

```text
                      LDA, svd: 5-fold CV accuracy 0.966
    LDA, lsqr + auto shrinkage: 5-fold CV accuracy 0.966
                           QDA: 5-fold CV accuracy 0.955
            QDA, reg_param 0.3: 5-fold CV accuracy 0.972
  logistic regression (scaled): 5-fold CV accuracy 0.983
discriminant coordinates of the wine data, shape: (178, 2) | explained variance ratio: [0.687 0.313]
```

On the wine data, with 13 features and about 60 wines per class, LDA with or without shrinkage does very well; plain QDA is a little worse, because it estimates a 13 × 13 covariance per class, and shrinking its covariances (`reg_param`) more than repairs that. Logistic regression on scaled features is the best of the five here. When the classes are roughly Gaussian and similarly shaped, discriminant analysis is a strong, fast baseline; when the boundary is complex or the features are far from Gaussian (counts, heavy tails, many binary columns), prefer logistic regression, trees or boosting.

## Common mistakes

- **Treating the discriminant scores as probabilities.** The scores δ_k are log-densities up to a constant; only the softmax gives posteriors, and those are trustworthy only to the extent the Gaussian assumption holds.
- **Using QDA with many features and few rows per class.** Each class needs its own p × p covariance. With n_k near or below p it is singular; use LDA, shrinkage or `reg_param`.
- **Assuming LDA needs Gaussian data to work at all.** The classifier can still perform well on non-Gaussian data, because a linear boundary is often a good one, but its probabilities and its efficiency advantage over logistic regression are no longer guaranteed.
- **Forgetting that the priors are part of the rule.** Class frequencies shift the boundary toward the rarer class; with a different deployment mix, set `priors` explicitly.
- **Comparing coefficients with logistic regression one to one.** The two models fit different objectives and scale their coefficients differently; compare predictions or boundaries.
- **Expecting more than K − 1 discriminant directions.** The between-class scatter has rank at most K − 1; asking for more returns noise.

## Summary

- A generative classifier models x | y = k as a Gaussian and applies Bayes' rule; the posterior is a softmax of the discriminant scores δ_k.
- A shared covariance makes δ_k linear in x (LDA, boundary normal Σ⁻¹(μ₁ − μ₀)); a covariance per class makes it quadratic (QDA). With a shared covariance the log-odds are linear, the same form as logistic regression.
- Fisher's criterion maximizes wᵀS_Bw / wᵀS_Ww; the solution S_W⁻¹(μ₁ − μ₀) is the LDA direction, and K classes give at most K − 1 directions (supervised dimension reduction).
- LDA has K p + p(p + 1)/2 parameters and QDA K p + K p(p + 1)/2: LDA is biased when covariances differ, QDA has high variance when data are scarce. Shrinkage and `reg_param` interpolate; Gaussian naive Bayes is QDA with diagonal covariances.
- On two features, LDA and logistic regression give nearly the same regions; trees give staircases; additive models bend smoothly.
- Log-odds against a reference class: LDA and multinomial logistic are linear, QDA is quadratic, naive Bayes is additive (a + Σ gⱼ(xⱼ)); LDA is a special case of QDA, a Gaussian NB with shared variances is LDA with a diagonal covariance, and every linear classifier is a naive Bayes with gⱼ(xⱼ) = bⱼxⱼ. kNN assumes no form and needs n much larger than p.
- No classifier dominates: on six simulated scenarios the linear methods win when the truth is linear-Gaussian, QDA when covariances differ or the boundary is quadratic, and CV-tuned kNN when the boundary is strongly nonlinear.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188. https://doi.org/10.1111/j.1469-1809.1936.tb02137.x
- Rao, C. R. (1948). The utilization of multiple measurements in problems of biological classification. *Journal of the Royal Statistical Society, Series B*, 10(2), 159–203.
- Friedman, J. H. (1989). Regularized discriminant analysis. *Journal of the American Statistical Association*, 84(405), 165–175. https://doi.org/10.1080/01621459.1989.10478752
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 5, sections "Discriminant Analysis" and "Exploring the Predictions".
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. Chapter 4 (linear methods for classification).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 4.4 (generative models for classification) and 4.5 (an analytic comparison of the log-odds of LDA, QDA, naive Bayes and logistic regression, and six simulated scenarios).
- scikit-learn documentation: `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis`.
