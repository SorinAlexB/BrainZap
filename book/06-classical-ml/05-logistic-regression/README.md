# 6.5 Logistic regression

> Track: **Core** · Time: ~90 min · Prerequisites: [6.2 Linear regression](../02-linear-regression/README.md), [6.4 Regularization](../04-regularization/README.md), [3.9 Estimation: MLE and MAP](../../03-probability-and-statistics/09-mle-and-map/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md)
>
> You will be able to: derive the log-loss of logistic regression from maximum likelihood, derive its gradient and Hessian, fit it by gradient descent and by Newton's method, explain why perfectly separable data break the unpenalized model, and reproduce scikit-learn's `LogisticRegression` coefficients by matching its `C` parameter.

**Origin.** The logistic curve comes from Pierre-François Verhulst's models of population growth in the 1830s and 1840s ([Cramer 2002](#references)). Joseph Berkson coined the word "logit" in 1944 for the log-odds transform used in bioassay ([Berkson 1944](#references)), and David Cox's 1958 paper set out logistic regression for binary outcomes in the form used today ([Cox 1958](#references)).

## Why this matters

Many decisions need a probability, not just a label: approve a loan if the default risk is under 3%, send a patient for a biopsy if the cancer risk is above 10%, show the ad with the highest expected click value. Logistic regression turns a linear score into a probability that is often reasonably well calibrated, trains in milliseconds, and has coefficients you can read as changes in log-odds. It is the default first classifier, the output layer of most neural networks for binary tasks, and the clearest place to learn cross-entropy loss, which you will minimize for the rest of the book.

## Intuition

A linear score z = w·x + b can be any number, but a probability must lie in [0, 1]. Logistic regression squashes the score with the **sigmoid** σ(z) = 1/(1 + e^(−z)):

| z | −4 | −2 | 0 | 2 | 4 |
| --- | --- | --- | --- | --- | --- |
| σ(z) | 0.018 | 0.119 | 0.5 | 0.881 | 0.982 |

Score 0 means a coin flip; each step of +2 in the score moves you most of the way to certainty. Run backwards, the score is the **log-odds**: if p = σ(z) then z = log(p/(1 − p)). So the model says "the log-odds are linear in x": increasing feature xⱼ by one unit adds wⱼ to the log-odds, which multiplies the odds by e^(wⱼ). With wⱼ = 0.7, each unit roughly doubles the odds (e^0.7 ≈ 2.01).

To train it, we ask the probabilities to be honest: when the label is 1 the model should have said a high p, when it is 0 a low p. The penalty for saying p when the truth was 1 is −log p: nearly 0 for p = 0.99, 2.3 for p = 0.1, and unbounded as p → 0. Confident and wrong is punished hardest.

### Why not just use linear regression?

Code the label as 0 and 1 and fit ordinary least squares. It is not absurd: the fitted value estimates P(y = 1 | x), and for two classes the resulting classifier is a decent one (the numbers below show its direction equals the linear discriminant direction of [6.23](../23-discriminant-analysis/README.md)). But the fitted values are not probabilities. A line has no reason to stay between 0 and 1, so some predictions are below 0 or above 1, and the noise of a 0/1 target is far from constant (a Bernoulli's variance is p(1 − p)). With three or more classes the problem is worse: coding the classes as 1, 2, 3 tells the model that class 2 sits between 1 and 3 and that the gaps are equal. Another coding of the same classes implies a different order and gives different predictions, although nothing about the data changed.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer as _load_bc, load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler as _SS

from logit_extras import coded_class_predictions, cosine, ols_scores

bc = _load_bc()
Xbc = _SS().fit_transform(bc.data)
fitted_bc, w_ols = ols_scores(Xbc, bc.target)
print(f"OLS on the 0/1 label: {int((fitted_bc < 0).sum())} fitted values below 0 and {int((fitted_bc > 1).sum())} above 1 (of {len(fitted_bc)})")
lda_dir = LinearDiscriminantAnalysis(solver="svd").fit(Xbc, bc.target).coef_[0]
print(f"cosine between the OLS direction and the LDA direction: {cosine(w_ols, lda_dir):.6f}")

iris = load_iris()
petal, species = iris.data[:, 2:4], iris.target
pred_a = coded_class_predictions(petal, species, [1, 2, 3])     # setosa 1, versicolor 2, virginica 3
pred_b = coded_class_predictions(petal, species, [2, 1, 3])     # setosa 2, versicolor 1, virginica 3
print(f"coding 1/2/3: accuracy {np.mean(pred_a == species):.3f}; coding 2/1/3: accuracy {np.mean(pred_b == species):.3f}; "
      f"the two codings disagree on {int(np.sum(pred_a != pred_b))} of {len(species)} flowers")
```

Expected output:

```text
OLS on the 0/1 label: 68 fitted values below 0 and 110 above 1 (of 569)
cosine between the OLS direction and the LDA direction: 1.000000
coding 1/2/3: accuracy 0.960; coding 2/1/3: accuracy 0.420; the two codings disagree on 87 of 150 flowers
```

Roughly a third of the fitted values leave the unit interval, so they cannot be read as probabilities, and the direction OLS finds is the same as linear discriminant analysis's (cosine 1): its ranking of cases is fine, its probabilities are not. The class-coding experiment is the sharper warning: merely relabelling which species gets which number moves accuracy from 0.96 to 0.42. Logistic regression and softmax regression need no order, because each class gets its own score.

## The idea, precisely

**Model.** For input x ∈ ℝᵈ, label y ∈ {0, 1}:

```text
P(y = 1 | x) = p(x) = σ(wᵀx + b),     σ(z) = 1 / (1 + e^(−z))
```

The **decision boundary** p = 0.5 is the hyperplane wᵀx + b = 0, so logistic regression is a linear classifier.

**Loss from maximum likelihood.** Each label is a Bernoulli draw with probability pᵢ = p(xᵢ), so P(yᵢ | xᵢ) = pᵢ^(yᵢ) (1 − pᵢ)^(1−yᵢ). The negative log-likelihood of the data is

```text
NLL(w, b) = Σᵢ ℓᵢ,     ℓᵢ = −[ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
```

ℓᵢ is the **log-loss** or **binary cross-entropy**: the cross-entropy between the true label distribution and the predicted one ([3.14](../../03-probability-and-statistics/14-information-theory/README.md)). Writing it in terms of the score zᵢ = wᵀxᵢ + b, and using log σ(z) = −log(1 + e^(−z)) and log(1 − σ(z)) = −z − log(1 + e^(−z)), it simplifies to

```text
ℓᵢ = log(1 + e^(zᵢ)) − yᵢ zᵢ
```

which is how you should compute it: `np.logaddexp(0, z) - y * z` never takes the log of 0.

**The gradient, derived.** Two facts. First, the sigmoid's derivative is σ'(z) = σ(z)(1 − σ(z)) (differentiate (1 + e^(−z))⁻¹: e^(−z)/(1 + e^(−z))², which factors as σ(z) · e^(−z)/(1 + e^(−z)) = σ(z)(1 − σ(z))). Second, from the simplified form, dℓᵢ/dzᵢ = e^(zᵢ)/(1 + e^(zᵢ)) − yᵢ = σ(zᵢ) − yᵢ = pᵢ − yᵢ. By the chain rule, with ∂zᵢ/∂w = xᵢ and ∂zᵢ/∂b = 1:

```text
∇_w NLL = Σᵢ (pᵢ − yᵢ) xᵢ = Xᵀ(p − y),        ∂NLL/∂b = Σᵢ (pᵢ − yᵢ)
```

This is the same shape as linear regression's gradient Xᵀ(ŷ − y), with predicted probabilities in place of predicted values. It is not a coincidence: both are generalized linear models, and the logistic link is the one for which the gradient takes the form Xᵀ(prediction − y) (see McCullagh and Nelder, *Generalized Linear Models*, for the general theory).

**Hessian and convexity.** Differentiating again, ∂pᵢ/∂w = pᵢ(1 − pᵢ) xᵢ, so

```text
H = Σᵢ pᵢ(1 − pᵢ) xᵢ xᵢᵀ = Xᵀ S X,      S = diag(pᵢ(1 − pᵢ))
```

All weights pᵢ(1 − pᵢ) are positive, so vᵀHv = Σ pᵢ(1 − pᵢ)(xᵢᵀv)² ≥ 0: the NLL is convex, and any local minimum is global. There is no closed form, because setting Xᵀ(σ(Xw) − y) = 0 is a nonlinear equation in w.

**Two solvers.**

- *Gradient descent*: θ ← θ − η∇. Since pᵢ(1 − pᵢ) ≤ 1/4, the Hessian is at most XᵀX/4, so η = 4/λ_max(XᵀX) is always a safe step.
- *Newton's method*: θ ← θ − H⁻¹∇. It minimizes the local quadratic model ∇ᵀh + ½hᵀHh of the loss around the current θ, whose minimizer is the step h = −H⁻¹∇ (optional reading: [2.13 Taylor series and approximation](../../02-math-foundations/13-taylor-series-and-approximation/README.md)). It uses curvature, so near the optimum it converges quadratically (the number of correct digits roughly doubles each step). Rearranged, each Newton step solves a weighted least-squares problem, (XᵀSX)θ_new = XᵀS z̃ (X is the design matrix, the features with a ones column for the intercept) with "working response" z̃ = Xθ + S⁻¹(y − p), which is why statisticians call it **iteratively reweighted least squares (IRLS)**. Each step costs a (d+1) × (d+1) solve, cheap for tens or hundreds of features.

**Separable data break maximum likelihood.** If some hyperplane separates the classes perfectly, scaling its weights up pushes every pᵢ toward its label and the NLL toward 0, without ever reaching it. The maximum likelihood estimate does not exist: the weights grow forever. This is common with many features and few rows. A penalty fixes it.

**Regularization in scikit-learn's convention.** `LogisticRegression` with its default L2 penalty minimizes

```text
J(w, b) = ½ ‖w‖² + C · Σᵢ ℓᵢ
```

C is the *inverse* of the regularization strength: large C means little regularization, and C = ∞ (`C=np.inf`) means none. Equivalently it minimizes Σℓᵢ + (1/(2C))‖w‖², which is Σℓᵢ + (λ/2)‖w‖² with λ = 1/C (in 6.4's α‖w‖² form, α = 1/(2C)); on the mean loss, λ = 1/(nC). The intercept is not penalized by the default `lbfgs` solver (the `liblinear` solver does penalize it, a source of surprising differences). The gradient and Hessian just pick up the penalty: ∇_w J = C·Xᵀ(p − y) + w and H_J = C·XᵀSX + I on the w block. As in 6.4, standardize features first so the penalty treats them alike.

**More than two classes.** **Softmax regression** (multinomial logistic regression) gives each class k its own score zₖ = wₖᵀx + bₖ and sets P(y = k | x) = e^(zₖ) / Σⱼ e^(zⱼ). Its loss is the categorical cross-entropy −log P(y = true class | x), and its gradient with respect to wₖ is Σᵢ (pᵢₖ − [yᵢ = k]) xᵢ, the same "prediction minus truth" pattern. scikit-learn uses it for three or more classes (exercise 5 builds it). The scores are only defined up to a common shift, so statistics texts fix a baseline class instead; Step 7 shows the two forms are the same model.

## Build it

The code is in [`src/logreg_scratch.py`](src/logreg_scratch.py). The data: scikit-learn's breast cancer set, 569 tumours described by 30 measurements of cell nuclei from images, labelled malignant (0) or benign (1). We split once, stratified by label, and standardize using the training statistics only.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.25,
                                          random_state=0, stratify=data.target)
scaler = StandardScaler().fit(X_tr)
X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)
print(X_tr.shape, X_te.shape, "class counts:", np.bincount(data.target), data.target_names)
```

```text
(426, 30) (143, 30) class counts: [212 357] ['malignant' 'benign']
```

### Step 1: a sigmoid and a log-loss that do not overflow

```python
from logreg_scratch import log_loss_from_logits, sigmoid

z = np.array([-800.0, -2.0, 0.0, 2.0, 800.0])
print("sigmoid:", sigmoid(z).round(4))

with np.errstate(over="ignore", divide="ignore"):
    p_naive = 1 / (1 + np.exp(-np.array([-800.0, 800.0])))
    print("naive log-loss for y=1 at z=-800, y=0 at z=800:", -np.log(p_naive[0]), -np.log(1 - p_naive[1]))
print("stable log-loss:", log_loss_from_logits(np.array([1, 0]), np.array([-800.0, 800.0])))
```

```text
sigmoid: [0.     0.1192 0.5    0.8808 1.    ]
naive log-loss for y=1 at z=-800, y=0 at z=800: inf inf
stable log-loss: [800. 800.]
```

A confidently wrong score of 800 should cost 800, not infinity. The naive version rounds p to exactly 0 or 1 and then takes log 0. The `logaddexp` form never forms p at all.

### Step 2: check the gradient

```python
from logreg_scratch import gradient, objective

theta = np.random.default_rng(0).normal(size=31) * 0.1      # (b, w)
h = 1e-6
numeric = np.array([(objective(theta + h * e, X_tr, y_tr, 1.0) - objective(theta - h * e, X_tr, y_tr, 1.0)) / (2 * h)
                    for e in np.eye(31)])
analytic = gradient(theta, X_tr, y_tr, 1.0)
print(f"max relative difference: {np.abs(numeric - analytic).max() / np.abs(analytic).max():.0e}")
```

```text
max relative difference: 3e-10
```

### Step 3: gradient descent versus Newton

```python
from logreg_scratch import fit_gradient_descent, fit_newton

theta_newton, iters = fit_newton(X_tr, y_tr, C=1.0)
print(f"Newton: {iters} iterations, objective {objective(theta_newton, X_tr, y_tr, 1.0):.6f}")

theta_gd, hist = fit_gradient_descent(X_tr, y_tr, C=1.0, n_iter=5000)
print("gradient descent objective after 0, 10, 100, 1000, 5000 steps:",
      [round(hist[k], 3) for k in (0, 10, 100, 1000, 5000)])
print(f"max |theta_gd - theta_newton| after 5000 steps: {np.abs(theta_gd - theta_newton).max():.4f}")
```

```text
Newton: 10 iterations, objective 27.059159
gradient descent objective after 0, 10, 100, 1000, 5000 steps: [295.281, 62.716, 32.681, 27.242, 27.059]
max |theta_gd - theta_newton| after 5000 steps: 0.0065
```

The starting objective is 426 · log 2 = 295.28 (every p = 0.5). Newton reaches machine precision in 10 steps. Gradient descent with the safe step size gets the objective right to three decimals after 5,000 steps, but its weights are still off in the third decimal: the objective is flat along some directions, the correlated-feature problem again.

### Step 4: what C does

```python
from logreg_scratch import LogisticRegressionScratch

print(f"{'C':>6} {'||w||':>6} {'test acc':>8} {'Newton iters':>12}")
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    m = LogisticRegressionScratch(C=C).fit(X_tr, y_tr)
    acc = (m.predict(X_te) == y_te).mean()
    print(f"{C:>6} {np.linalg.norm(m.coef_):>6.2f} {acc:>8.3f} {m.n_iter_:>12}")
```

```text
     C  ||w|| test acc Newton iters
 0.001   0.29    0.881            5
  0.01   0.81    0.951            7
   0.1   1.79    0.958            9
     1   3.60    0.958           10
    10   8.56    0.951           12
   100  24.22    0.951           15
```

Small C shrinks the weights toward zero (all probabilities near the base rate), large C lets them grow. Accuracy on 143 test tumours is flat from C = 0.01 to 100: a difference of one tumour is 0.007. Choosing C properly needs cross-validation and a better metric than accuracy ([6.6](../06-evaluation-metrics/README.md), [6.7](../07-cross-validation-and-tuning/README.md)).

### Step 5: separable data

Forty points labelled by the sign of x₁ + x₂: a line separates them perfectly.

```python
rng = np.random.default_rng(1)
X_sep = rng.normal(size=(40, 2))
y_sep = (X_sep[:, 0] + X_sep[:, 1] > 0).astype(float)

for n_iter in [10, 100, 1000, 10000]:
    th, hist = fit_gradient_descent(X_sep, y_sep, C=np.inf, n_iter=n_iter)
    print(f"no penalty, {n_iter:>5} steps: ||w|| = {np.linalg.norm(th[1:]):6.2f}, NLL = {hist[-1]:.3f}")
th, _ = fit_newton(X_sep, y_sep, C=1.0)
print("C = 1: w =", th[1:].round(3))
```

```text
no penalty,    10 steps: ||w|| =   3.84, NLL = 7.406
no penalty,   100 steps: ||w|| =   9.09, NLL = 3.511
no penalty,  1000 steps: ||w|| =  20.41, NLL = 1.698
no penalty, 10000 steps: ||w|| =  48.52, NLL = 0.635
C = 1: w = [1.749 2.06 ]
```

Without a penalty the weights keep growing and the loss keeps shrinking toward 0; the direction converges (toward the maximum-margin separator, a fact connected to support vector machines in [6.13](../13-support-vector-machines/README.md)) but the length never does ([Soudry et al. 2018](#references)). Our `fit_newton` with C = ∞ fails outright on these data with a "singular matrix" error: after a few large steps every pᵢ(1 − pᵢ) underflows toward 0 and so does the Hessian. With C = 1 the solution is finite and unique.



### Step 6: odds ratios, deviance and the likelihood-ratio test

The weights of a logistic model have a plain reading on the odds scale. Since log(p/(1 − p)) = b + wᵀx, raising feature j by one unit multiplies the odds by e^{wⱼ}, the **odds ratio** (OR). OR = 1 means no effect, OR = 2 means the odds double, OR = 0.5 means they halve. A 95% confidence interval for the OR is the exponential of the interval wⱼ ± 1.96·SE(wⱼ), where the standard errors come from the inverse Hessian at the unpenalized optimum (Step 2 already built that Hessian, XᵀSX).

For comparing models, the quantity to use is the **deviance**, D = −2 log L. With 0/1 outcomes the saturated model fits every point perfectly with log L = 0, so D is simply twice the summed log-loss. The **null deviance** is D for the intercept-only model, and the **residual deviance** is D for the fitted one. The drop in deviance between a smaller model and a larger one that adds k parameters is, if the extra parameters are truly zero, approximately chi-square with k degrees of freedom. That is the **likelihood-ratio test** (LRT), usually more trustworthy than a Wald p-value in small samples. Two summaries follow from D: AIC = D + 2p (p counts fitted parameters, intercept included) and **McFadden's pseudo-R²** = 1 − D/D_null.

Finally, Newton's method has a regression reading. Define the working response z = Xθ + (y − p)/s with weights s = p(1 − p). One Newton step lands exactly on the weighted-least-squares fit of z on X, which is why the algorithm is called **iteratively reweighted least squares** (IRLS) and why it is how classic GLM software fits the model.

```python
import statsmodels.api as sm
from logit_inference import (aic, deviance, irls_step, likelihood_ratio_test, mcfadden_r2,
                             null_deviance, odds_ratio_table)
from logreg_scratch import fit_newton, gradient, hessian

cols = [0, 1, 4]                                  # mean radius, mean texture, mean smoothness
Xs = X_tr[:, cols]                                # already standardized: one unit = one SD
th_full, _ = fit_newton(Xs, y_tr, C=np.inf)
tab = odds_ratio_table(Xs, y_tr, th_full)
for name, (orr, lo, hi) in zip(["intercept"] + [str(data.feature_names[c]) for c in cols], tab):
    print(f"{name:>16}: OR = {orr:7.3f}  95% CI [{lo:7.3f}, {hi:7.3f}]")

d_null, d_full = null_deviance(y_tr), deviance(Xs, y_tr, th_full)
print(f"null deviance {d_null:.1f}, residual deviance {d_full:.1f}, "
      f"AIC {aic(d_full, 4):.1f}, McFadden R2 {mcfadden_r2(d_full, d_null):.3f}")

# does smoothness add anything once radius and texture are in?
th_small, _ = fit_newton(Xs[:, :2], y_tr, C=np.inf)
stat, pval = likelihood_ratio_test(deviance(Xs[:, :2], y_tr, th_small), d_full, df=1)
print(f"LRT for smoothness: chi2 = {stat:.2f}, p = {pval:.3f}")

# the same numbers from statsmodels
fit = sm.Logit(y_tr, sm.add_constant(Xs)).fit(disp=0)
print("llf, llnull, AIC agree:", np.isclose(-d_full / 2, fit.llf), np.isclose(-d_null / 2, fit.llnull),
      np.isclose(aic(d_full, 4), fit.aic))
print("OR interval agrees    :", np.allclose(np.log(tab[:, 1:]), fit.conf_int(), atol=1e-6))

# one IRLS step is one Newton step
t0 = np.array([0.1, 0.5, -0.2, 0.3])
newton = t0 - np.linalg.solve(hessian(t0, Xs, y_tr, np.inf), gradient(t0, Xs, y_tr, np.inf))
print("IRLS step equals Newton step:", np.allclose(irls_step(Xs, y_tr, t0), newton))
```

Expected output:

```text
       intercept: OR =   2.727  95% CI [  1.681,   4.423]
     mean radius: OR =   0.005  95% CI [  0.001,   0.020]
    mean texture: OR =   0.189  95% CI [  0.106,   0.337]
 mean smoothness: OR =   0.131  95% CI [  0.070,   0.246]
null deviance 562.9, residual deviance 128.9, AIC 136.9, McFadden R2 0.771
LRT for smoothness: chi2 = 77.58, p = 0.000
llf, llnull, AIC agree: True True True
OR interval agrees    : True
IRLS step equals Newton step: True
```

Read the odds ratios per standard deviation of the feature, since the inputs were standardized; an OR is only comparable across features when they share a scale. A confidence interval that straddles 1 means the data cannot rule out "no effect". Keep in mind that this data set codes y = 1 as benign, so an OR below 1 means *more likely malignant*. These inference tools apply to the unpenalized fit (C = ∞): with an L2 penalty the weights are deliberately biased and the inverse-Hessian standard errors no longer describe their sampling variability.

**Confounding in multiple logistic regression.** The coefficient of a predictor in a model with other predictors is its effect *at fixed values of the others*, which can differ in sign from its effect alone. Here a binary group g tends to have a higher risk score x, and the outcome rises with x. At any fixed x, group 1 does *worse* at producing the outcome (its coefficient is −0.8), but because group 1 mostly has high x, its raw outcome rate is higher. This is a confounder at work ([3.15](../../03-probability-and-statistics/15-causal-inference/README.md)).

```python
from logit_extras import confounded_data

g_c, x_c, y_c = confounded_data(n=4000, seed=0)
alone = sm.Logit(y_c, sm.add_constant(g_c)).fit(disp=0)
adjusted = sm.Logit(y_c, sm.add_constant(np.column_stack([g_c, x_c]))).fit(disp=0)
print(f"outcome rate: group 0 {y_c[g_c == 0].mean():.3f}, group 1 {y_c[g_c == 1].mean():.3f}; corr(g, x) = {np.corrcoef(g_c, x_c)[0, 1]:.2f}")
print(f"y ~ g:      coefficient of g = {alone.params[1]:+.3f}, odds ratio {np.exp(alone.params[1]):.2f}")
print(f"y ~ g + x:  coefficient of g = {adjusted.params[1]:+.3f}, odds ratio {np.exp(adjusted.params[1]):.2f}  (true -0.800)")
```

Expected output:

```text
outcome rate: group 0 0.334, group 1 0.572; corr(g, x) = 0.59
y ~ g:      coefficient of g = +0.982, odds ratio 2.67
y ~ g + x:  coefficient of g = -0.943, odds ratio 0.39  (true -0.800)
```

The simple regression reports the *marginal* association, which mixes the group's own effect with the fact that its members have higher x. The multiple regression reports the *conditional* one, comparing a person in group 1 with a person in group 0 who has the same x. Neither number is wrong; they answer different questions, and only the second is the effect of the group "holding x fixed". Which one is the right question depends on the causal story, and a regression alone cannot tell you.

### Step 7: several classes, baseline coding and softmax

Softmax regression has one weight vector per class, but the probabilities do not change if the same vector is added to every class's score: the parameters are not identified. The classical fix, used by `statsmodels.MNLogit` and most statistics texts, is **baseline-category coding**: pick a reference class (statsmodels uses the first) and write the model as K − 1 log-odds against it,

```text
log( P(y = k | x) / P(y = baseline | x) ) = (w_k − w_baseline) · x + (b_k − b_baseline),    k ≠ baseline
```

so the K − 1 coefficient vectors are *differences* of softmax weights. Converting is just subtraction (`to_baseline_coding` in [`logit_extras.py`](src/logit_extras.py)). The numbers are interpreted against the baseline, so they change with it, while the probabilities and the log-odds between any two classes do not. Data: three wine cultivars described by alcohol and colour intensity. (Iris is not suitable here: with each of the sepal and petal feature pairs we tried, the classes separate and the unpenalized fit diverges.)

```python
import warnings
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from logit_extras import probs_from_baseline, to_baseline_coding

wine = load_wine()
Xw = _SS().fit_transform(wine.data[:, [0, 9]])
yw = wine.target
soft = LogisticRegression(C=np.inf, tol=1e-12, max_iter=100_000).fit(Xw, yw)       # unpenalized softmax
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mnl = sm.MNLogit(yw, sm.add_constant(Xw)).fit(disp=0, maxiter=500, method="newton")

b0 = to_baseline_coding(soft.coef_, soft.intercept_, baseline=0)
b2 = to_baseline_coding(soft.coef_, soft.intercept_, baseline=2)
print("MNLogit params (rows: intercept, alcohol, colour; columns: class 1 vs 0, class 2 vs 0):")
print(np.round(np.asarray(mnl.params), 3))
print("converted from softmax, baseline 0:")
print(np.round(b0, 3))
print("max difference to MNLogit:", float(np.abs(b0 - np.asarray(mnl.params)).max().round(4)))
print("baseline 2 coding (class 0 vs 2, class 1 vs 2):")
print(np.round(b2, 3))

p0, p2 = probs_from_baseline(Xw, b0, 0), probs_from_baseline(Xw, b2, 2)
print("probabilities identical under both baselines:", np.allclose(p0, p2),
      "| equal to scikit-learn's:", np.allclose(p0, soft.predict_proba(Xw), atol=1e-6))
print("log-odds of class 1 vs 2 identical:", np.allclose(np.log(p0[:, 1] / p0[:, 2]), np.log(p2[:, 1] / p2[:, 2])))
```

Expected output:

```text
MNLogit params (rows: intercept, alcohol, colour; columns: class 1 vs 0, class 2 vs 0):
[[-0.71   0.257]
 [-3.764 -2.609]
 [-3.002  1.938]]
converted from softmax, baseline 0:
[[-0.71   0.257]
 [-3.764 -2.609]
 [-3.002  1.938]]
max difference to MNLogit: 0.0
baseline 2 coding (class 0 vs 2, class 1 vs 2):
[[-0.257 -0.966]
 [ 2.609 -1.155]
 [-1.938 -4.939]]
probabilities identical under both baselines: True | equal to scikit-learn's: True
log-odds of class 1 vs 2 identical: True
```

The coefficients differ completely between the two codings (they answer "against class 0" and "against class 2"), yet the probabilities and every pairwise log-odds agree to rounding error. Report which baseline you used, and when a reader cares about one particular contrast pick the baseline that makes it a coefficient. In the neural-network world the redundant softmax form is kept because it is symmetric and, with weight decay, still has a unique solution.

## Use it

`LogisticRegression` minimizes the same J. Its default solver, L-BFGS, is a quasi-Newton method that stops at `tol=1e-4`; the `newton-cholesky` solver is our Newton method, so with a tight tolerance the two agree to rounding error.

```python
from sklearn.linear_model import LogisticRegression

ours = LogisticRegressionScratch(C=1.0).fit(X_tr, y_tr)
for solver, tol in [("lbfgs", 1e-4), ("lbfgs", 1e-10), ("newton-cholesky", 1e-12)]:
    sk = LogisticRegression(C=1.0, solver=solver, tol=tol, max_iter=10_000).fit(X_tr, y_tr)
    diff = np.abs(sk.coef_[0] - ours.coef_).max()
    print(f"{solver:>15} tol={tol:.0e}: max |coef diff| {'< 1e-12' if diff < 1e-12 else f'= {diff:.1e}'}, "
          f"same test predictions: {np.array_equal(sk.predict(X_te), ours.predict(X_te))}")

sk = LogisticRegression(C=1.0, solver="newton-cholesky", tol=1e-12).fit(X_tr, y_tr)
print("max |predict_proba diff| < 1e-12:", np.abs(sk.predict_proba(X_te) - ours.predict_proba(X_te)).max() < 1e-12)
```

```text
          lbfgs tol=1e-04: max |coef diff| = 8.6e-03, same test predictions: True
          lbfgs tol=1e-10: max |coef diff| = 5.1e-07, same test predictions: True
newton-cholesky tol=1e-12: max |coef diff| < 1e-12, same test predictions: True
max |predict_proba diff| < 1e-12: True
```

With the default tolerance, coefficients agree to about 10⁻², plenty for prediction. If you compare implementations, match the objective (C, penalty, intercept handling) and tighten the tolerance before suspecting a bug.

For unpenalized fits with standard errors and p-values, `statsmodels` maximizes the plain likelihood. On five features (too few to separate the classes), our Newton fit with C = ∞ matches it and scikit-learn with `C=np.inf`:

```python
import statsmodels.api as sm

X5_tr = X_tr[:, :5]
theta_ml, _ = fit_newton(X5_tr, y_tr, C=np.inf)
sm_fit = sm.Logit(y_tr, sm.add_constant(X5_tr)).fit(disp=0)
sk_ml = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(X5_tr, y_tr)
print("features:", [str(f) for f in data.feature_names[:5]])
print("our MLE:", theta_ml.round(3))
print("statsmodels agrees:", np.allclose(sm_fit.params, theta_ml, atol=1e-8),
      "| sklearn C=inf agrees:", np.allclose(sk_ml.coef_[0], theta_ml[1:], atol=1e-4))
```

```text
features: ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
our MLE: [ -0.703  24.583  -1.581 -16.218 -16.467  -1.684]
statsmodels agrees: True | sklearn C=inf agrees: True
```

Notice the coefficients: +24.6 for radius, −16.2 for perimeter, −16.5 for area. Radius, perimeter, and area of the same nucleus are almost deterministic functions of each other, so, as with s1 and s2 in 6.2, the individual unpenalized weights are unstable and should not be read as effects. Larger nuclei are *more* likely malignant (here y = 1 is benign, so "larger → malignant" means the size features should push the log-odds down overall); no single one of these signs says that cleanly.

## Common mistakes

- **Reading C as the regularization strength.** It is the inverse. `C=0.01` is strong regularization; `C=100` is weak. The default `C=1.0` is a real penalty, which surprises people who expect plain maximum likelihood.
- **Computing log-loss as `-np.log(p)` after the sigmoid.** p rounds to 0 or 1 for large scores and the loss becomes infinite or NaN. Work with scores (logits) and `logaddexp`, which is what `torch.nn.BCEWithLogitsLoss` does too.
- **Forgetting to scale.** Unscaled features make the penalty uneven and slow down gradient-based solvers; `lbfgs` then hits `max_iter` and warns about convergence.
- **Treating 0.5 as the only threshold.** The model outputs probabilities; the right cut-off depends on the costs of each kind of error ([6.6](../06-evaluation-metrics/README.md)).
- **Trusting huge coefficients.** Very large weights mean either separable data (the MLE does not exist) or strongly correlated features. Both call for regularization, not interpretation.

## Summary

- Logistic regression models P(y = 1 | x) = σ(wᵀx + b); the log-odds are linear in x, and the decision boundary is a hyperplane.
- Maximum likelihood gives the log-loss ℓ = log(1 + e^z) − yz; its gradient is Xᵀ(p − y) and its Hessian XᵀSX with S = diag(p(1 − p)), so the problem is convex.
- Newton's method (IRLS) converges in about ten steps on moderate problems; gradient descent is cheaper per step but slow on ill-conditioned data.
- On separable data the unpenalized weights diverge; L2 regularization gives a unique finite solution.
- scikit-learn minimizes ½‖w‖² + C·Σℓᵢ with an unpenalized intercept; C is the inverse strength, and C = ∞ means no penalty.
- exp(wⱼ) is the odds ratio for a one-unit increase in feature j. Deviance D = −2 log L compares models: the drop in D when k parameters are added is about chi-square with k degrees of freedom (the likelihood-ratio test), AIC = D + 2p, and McFadden R² = 1 − D/D_null. One Newton step equals one weighted-least-squares fit (IRLS).
- Linear regression on a 0/1 label gives fitted values outside [0, 1] and non-constant noise; its direction equals LDA's for two classes. Coding K > 2 classes as numbers imposes an order and equal gaps, so a different coding gives different predictions; logistic and softmax models give each class its own score.
- A coefficient in a multiple logistic regression is a conditional effect at fixed other predictors; the marginal effect can have the opposite sign when a confounder is omitted.
- Softmax weights are identified only up to a common shift; baseline-category coding subtracts a reference class's weights (statsmodels `MNLogit` uses the first). Coefficients change with the baseline; probabilities and pairwise log-odds do not.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Berkson, J. (1944). Application of the logistic function to bio-assay. *Journal of the American Statistical Association*, 39(227), 357–365. https://doi.org/10.1080/01621459.1944.10500699
- Cox, D. R. (1958). The regression analysis of binary sequences. *Journal of the Royal Statistical Society, Series B*, 20(2), 215–242. https://doi.org/10.1111/j.2517-6161.1958.tb00292.x
- Cramer, J. S. (2002). The origins of logistic regression. Tinbergen Institute Discussion Paper.
- Soudry, D., Hoffer, E., Nacson, M. S., Gunasekar, S., Srebro, N. (2018). The implicit bias of gradient descent on separable data. *Journal of Machine Learning Research*, 19(70), 1–57.
- McCullagh, P., Nelder, J. A. (1989). *Generalized Linear Models*, 2nd ed. Chapman and Hall. Chapter 4 (binary data) and Section 2.5 (iteratively reweighted least squares).
- Street, W. N., Wolberg, W. H., Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proc. SPIE 1905, Biomedical Image Processing and Biomedical Visualization*, 861–870. https://doi.org/10.1117/12.148698 (source of the breast cancer data set).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 4.3, "Logistic Regression".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 4, section on logistic regression.
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 5, sections "Logistic Regression" and "Interpreting the Coefficients and Odds Ratios".
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 4.2 (why not linear regression), 4.3.4 (multiple logistic regression and confounding) and 4.3.5 (multinomial logistic regression, baseline coding and the softmax form).
