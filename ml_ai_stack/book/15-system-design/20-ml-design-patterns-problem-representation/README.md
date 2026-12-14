# 15.20 ML design patterns: problem representation

> Track: **Core** · Time: ~95 min · Prerequisites: [15.15 ML design patterns](../15-ml-design-patterns/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md), [8.6 Loss functions](../../08-deep-learning-core/06-loss-functions/README.md)
>
> You will be able to: recast a regression as a classification (and back) and say what each choice loses, give a regression an uncertainty band, notice that a training label is not the goal, route inputs through a cascade without hiding its first-stage errors, add a neutral class where labels are arbitrary, and use the rebalancing tools beyond class weights.

**Origin.** The names and the grouping come from Lakshmanan, Robinson and Munn, *Machine Learning Design Patterns* (2020): Reframing, Multilabel, Ensembles, Cascade, Neutral Class and Rebalancing. The ideas under them are older and have their own sources: quantile regression ([Koenker and Bassett 1978](#references)), hurdle models for zero-inflated counts ([Mullahy 1986](#references)), multitask learning ([Caruana 1997](#references)), and balanced bagging ([Liu, Wu and Zhou 2009](#references)). All data below are synthetic and all code is this book's own.

## Why this matters

The same problem can be written down in several ways, and the way you choose decides what the model can say. A price model trained with squared error answers "about 40" when the truth is "either 10 or 70", and 40 is wrong every time. A recommender trained to predict clicks promotes the items that win clicks and lose viewers. A returns model trained on perfectly labelled segments is surprised by the real classifier's mistakes. A sentiment label forced into positive or negative punishes the model for a coin flip in the data. This chapter, a sequel to [15.15](../15-ml-design-patterns/README.md), is a set of ways to write the problem down so that the model's output means what you need.

## Intuition

Before training, three questions decide the representation: *what shape is the answer* (a number, a class, a distribution, a set of tags), *whose label is it* (is the label the goal, or a proxy), and *is one model enough* (or does the problem have stages whose errors compound).

```mermaid
flowchart TD
    Q[Problem as first stated] --> A{Shape of the answer}
    A -->|number with several plausible values| B[Reframe as classification over bins]
    A -->|need a range, not a point| C[Quantile or mean + variance head]
    A -->|several answers at once| D[Multilabel: one sigmoid per tag]
    Q --> E{Is the label the goal?}
    E -->|no, it is a proxy| F[Label bias: train on the real outcome]
    E -->|labels arbitrary near a boundary| G[Neutral class]
    Q --> H{One model enough?}
    H -->|stages or segments| I[Cascade]
    H -->|rare class| J[Rebalancing, bagging, anomaly scores]
```

The patterns and where they are built:

| # | Pattern | Problem it solves | Built in |
| --- | --- | --- | --- |
| 5 | Reframing | a regression whose target is bimodal, or a classification with too few rows per class | steps 1 to 4 |
| 6 | Multilabel | several tags per example | step 7 |
| 7 | Ensembles | bias and variance; other families | step 10 (balanced bagging), step 11 |
| 8 | Cascade | stages whose errors feed the next stage | step 8 |
| 9 | Neutral Class | labels that are arbitrary near a boundary, or raters who disagree | step 9 |
| 10 | Rebalancing | rare outcomes | step 10, and [15.15](../15-ml-design-patterns/README.md) |

## The idea, precisely

**Squared error learns the mean.** For any input x, the prediction c that minimises the expected squared error E[(y − c)² | x] is the conditional mean E[y | x], and the error it leaves is the conditional variance Var(y | x). So the best possible RMSE of a squared-error model is `sqrt(E[Var(y | x)])` however large the network. When the conditional distribution has two modes, the mean lies between them. In the data of step 1, y = ±(2 + x) + noise (sd 0.3), so Var(y | x) = (2 + x)² + 0.09 and the floor is `sqrt(E[(2 + x)²] + 0.09) = sqrt(6.333 + 0.09) = 2.534`.

**Pinball loss learns a quantile.** For a level τ in (0, 1) define ρ_τ(u) = τ u for u ≥ 0 and (τ − 1) u for u < 0, and the loss ρ_τ(y − q). Its expectation has derivative F(q) − τ in q, where F is the conditional distribution function, so it is minimised where F(q) = τ: at the τ-quantile. For τ = 0.5 it is half the absolute error. Two models at τ = 0.1 and τ = 0.9 give a band that holds about 80% of the targets.

**Mean and variance by maximum likelihood.** If y | x ~ N(μ(x), σ²(x)), the negative log-likelihood is `0.5 (ln σ² + (y − μ)² / σ²)` plus a constant. A network with two outputs trained on it learns both functions. The network outputs ln σ² so that the variance stays positive.

**A cascade multiplies its stages' errors.** If stage 1 routes an input to the right branch with probability a, the end-to-end error of the pair is a mix: `a · (error of a right-branch model) + (1 − a) · (error of a wrong-branch model)`. The wrong-branch error can be far larger than either branch's own error, which is why training stage 2 only on correctly routed rows overstates the pair's quality.

**Hurdle models.** For a target that is zero with probability 1 − p(x) and positive otherwise, E[y | x] = p(x) · E[y | x, y > 0]. Predicting that product minimises squared error. Predicting 0 when p(x) < 1/2 and the conditional amount otherwise is a hard decision, closer to the *median* of y | x, and minimises absolute error.

**The ceiling of an arbitrary label.** If a share a of the rows is always class A, a share b always B, and the remaining 1 − a − b gets a fair coin flip, then every classifier is right on the first two groups at best and right half the time on the third: accuracy ≤ a + b + (1 − a − b)/2. With a = b = 0.1 that is 0.6.

**The loss of "just the base rate".** A classifier that outputs the constant q has expected cross-entropy −p ln q − (1 − p) ln (1 − q) on labels with positive rate p. It is smallest at q = p, where it equals the entropy H(p) = −p ln p − (1 − p) ln (1 − p). A logit of 0 (q = 1/2) costs ln 2 whatever p is. The logit that gives q = p is `b₀ = ln(p / (1 − p))`.

## Build it

The code is in [`src/mlpat_reframing.py`](src/mlpat_reframing.py), [`src/mlpat_labelbias.py`](src/mlpat_labelbias.py), [`src/mlpat_multilabel.py`](src/mlpat_multilabel.py), [`src/mlpat_cascade.py`](src/mlpat_cascade.py), [`src/mlpat_neutral.py`](src/mlpat_neutral.py) and [`src/mlpat_rebalance_more.py`](src/mlpat_rebalance_more.py). Every network is small and trained for a few hundred full-batch steps on one CPU thread.

### Step 1: Reframing, regression as classification

The target here is bimodal given the input: for x in [0, 1], y is either about +(2 + x) or about −(2 + x), with equal chance. The conditional mean is near 0, a place where almost no data lie.

```python
import numpy as np, torch
torch.set_num_threads(1)
from mlpat_reframing import (make_bimodal, conditional_std_bimodal, bin_edges, bin_centres, to_bins,
                             expected_value, fit_regressor, fit_bin_classifier, predict_probs)

xb, yb = make_bimodal(2000, seed=0)
xb_te, yb_te = make_bimodal(2000, seed=1)

reg = fit_regressor(xb, yb)
with torch.no_grad():
    pred_reg = reg(torch.tensor(xb_te, dtype=torch.float32)[:, None])[:, 0].numpy()
floor = np.sqrt(np.mean(conditional_std_bimodal(xb_te) ** 2))
print(f"regressor: RMSE {np.sqrt(np.mean((pred_reg - yb_te) ** 2)):.3f}, floor sqrt(E[Var(y|x)]) {floor:.3f}")
print(f"regressor predictions lie in [{pred_reg.min():.2f}, {pred_reg.max():.2f}]")

edges = bin_edges(-3.5, 3.5, 14)                 # 14 bins of width 0.5
clf = fit_bin_classifier(xb, yb, edges)
P = predict_probs(clf, xb_te)
centres = bin_centres(edges)
print("each row of softmax sums to 1:", np.allclose(P.sum(axis=1), 1, atol=1e-5))
near_plus = np.array([P[i, np.abs(centres - (2 + xb_te[i])) < 0.75].sum() for i in range(len(xb_te))])
near_minus = np.array([P[i, np.abs(centres + (2 + xb_te[i])) < 0.75].sum() for i in range(len(xb_te))])
print(f"classifier mass near the upper mode {near_plus.mean():.2f}, near the lower mode {near_minus.mean():.2f}, "
      f"in the gap |y| < 1: {P[:, np.abs(centres) < 1].sum(axis=1).mean():.5f}")
mode_pred = centres[P.argmax(axis=1)]
print(f"share of test targets within 0.5 of the point prediction: regressor {np.mean(np.abs(pred_reg - yb_te) < 0.5):.2f}, "
      f"classifier mode {np.mean(np.abs(mode_pred - yb_te) < 0.5):.2f}")
print(f"expected value of the classifier: RMSE {np.sqrt(np.mean((expected_value(P, edges) - yb_te) ** 2)):.3f}")
```

Expected output:

```text
regressor: RMSE 2.551, floor sqrt(E[Var(y|x)]) 2.536
regressor predictions lie in [-0.55, 0.16]
each row of softmax sums to 1: True
classifier mass near the upper mode 0.48, near the lower mode 0.50, in the gap |y| < 1: 0.00001
share of test targets within 0.5 of the point prediction: regressor 0.00, classifier mode 0.43
expected value of the classifier: RMSE 2.546
```

The regressor reaches an RMSE of 2.551, within 0.02 of the floor 2.536 from the derivation: squared error cannot do better. It is also useless as a point answer, because its predictions all lie in [-0.55, 0.16], and none of the test targets is within 0.5 of them. The classifier puts 0.48 of its probability near the upper mode, 0.50 near the lower mode and 0.00001 in the gap. Its most probable bin is within 0.5 of the truth 43% of the time (the bins are 0.5 wide, and it must pick one of two equally likely modes). The expected value of its distribution is the regressor again (RMSE 2.546): the information is in the *shape* of the softmax, and the mean throws it away.

### Step 2: how wide should the bins be, and keeping an output in range

A smooth target y = sin(3x) + noise (sd 0.1) on [0, 1], 600 training rows. We turn it into K bins, train a softmax, and read the answer two ways: the centre of the most probable bin (the mode) and the probability-weighted mean of the centres (the expected value).

```python
sin_rng = np.random.default_rng(0)
xs = sin_rng.uniform(0, 1, 600);  ys = np.sin(3 * xs) + sin_rng.normal(0, 0.1, 600)
xs_te = np.random.default_rng(1).uniform(0, 1, 2000)
ys_te = np.sin(3 * xs_te) + np.random.default_rng(2).normal(0, 0.1, 2000)

print("  K  width  RMSE(mode)  RMSE(expected)  width/sqrt(12)")
for K in (2, 4, 8, 16, 64):
    e = bin_edges(-1.5, 1.5, K)
    Pk = predict_probs(fit_bin_classifier(xs, ys, e), xs_te)
    mode_k = bin_centres(e)[Pk.argmax(axis=1)]
    print(f"{K:>3}  {3 / K:5.3f}  {np.sqrt(np.mean((mode_k - ys_te) ** 2)):10.3f}  "
          f"{np.sqrt(np.mean((expected_value(Pk, e) - ys_te) ** 2)):14.3f}  {3 / K / np.sqrt(12):14.3f}")
```

Expected output:

```text
  K  width  RMSE(mode)  RMSE(expected)  width/sqrt(12)
  2  1.500       0.314           0.272           0.433
  4  0.750       0.241           0.171           0.217
  8  0.375       0.137           0.104           0.108
 16  0.188       0.116           0.101           0.054
 64  0.047       0.106           0.100           0.014
```

Read the mode column first. Its RMSE falls from 0.314 with 2 bins to 0.106 with 64, close to the noise floor of 0.1 (no model can beat the noise). The last column is the error of rounding a value to the centre of a bin that wide; it falls below the noise from K = 16 on. The expected value is better when the bins are coarse (0.171 at K = 4) because the weighted average interpolates between centres, and from K = 16 on nothing improves: bins narrower than the noise (sd 0.1) have nothing left to resolve. The price of more bins is fewer rows per bin. Here the smooth network shares strength between neighbouring bins, so 600 rows were enough for 64 of them; a model that treats the bins as unrelated classes would not be so lucky.

Next, a bounded output. A regression head that must stay inside [lo, hi] (a rating from 1 to 5, a probability scaled to a price band) can end in `lo + (hi − lo) · sigmoid(z)`. It never leaves the range, whatever the logit z.

```python
from mlpat_reframing import bounded_output
z = torch.tensor([-50.0, -1.0, 0.0, 1.0, 50.0])
print(bounded_output(z, 1.0, 5.0).numpy().round(3))
```

Expected output:

```text
[1.    2.076 3.    3.924 5.   ]
```

The two extreme logits, ±50, land exactly on the bounds 1 and 5, and a logit of 0 lands in the middle.

### Step 3: changing the objective, coordinates instead of many classes

Forty "stations" sit at random places in the unit square. A reading of ten noisy beacon signals tells you roughly where a device is; the class is the station nearest to it. With 10 rows per class a softmax has little to learn from, but the *position* is a smooth function of the signals, and every row, whatever its class, teaches that function. So predict the position, then pick the nearest station.

```python
from mlpat_reframing import make_stations, nearest_station, fit_multi

for n_rows in (200, 800):
    acc_cls, acc_reg = [], []
    for seed in range(3):
        F, L, C, S = make_stations(40, n_rows, 10, seed=seed)
        Ft, Lt, Ct, _ = make_stations(40, 2000, 10, seed=100 + seed)
        mu, sd = F.mean(axis=0), F.std(axis=0)
        Ftn = torch.tensor((Ft - mu) / sd, dtype=torch.float32)
        net_cls = fit_multi((F - mu) / sd, C, "classify", seed=seed)
        net_reg = fit_multi((F - mu) / sd, L, "regress", seed=seed)
        with torch.no_grad():
            acc_cls.append((net_cls(Ftn).argmax(1).numpy() == Ct).mean())
            pos = net_reg(Ftn).numpy()
        acc_reg.append((nearest_station(pos, S) == Ct).mean())
    print(f"{n_rows // 40:>3} rows per class: classify directly {np.mean(acc_cls):.3f}, "
          f"regress position then nearest station {np.mean(acc_reg):.3f}")
```

Expected output:

```text
  5 rows per class: classify directly 0.712, regress position then nearest station 0.768
 20 rows per class: classify directly 0.805, regress position then nearest station 0.823
```

With 5 training rows per class, predicting the position and snapping to the nearest station beats the softmax (0.768 against 0.712 accuracy), because every row, whatever its class, teaches the smooth map from signals to position. With 20 rows per class the gap shrinks to 0.018 (0.823 against 0.805). The reframing pays most when classes are many and rows are few. Its limit is that the regression error is measured in distance, so a point that lands just across a boundary is an error however small the distance.

### Step 4: uncertainty, three ways

A model that answers "17.3" hides how sure it is. The data below have a spread that grows with x: y = 2x + (0.5 + x)·e with e standard normal. **Pinball loss** for a quantile level τ is `τ(y − q)` when the prediction q is below the target and `(1 − τ)(q − y)` when it is above; its minimiser is the τ-quantile of the conditional distribution ([Koenker and Bassett 1978](#references)). We minimise it by gradient descent for a straight line and compare with scikit-learn's exact linear-programming solution.

```python
from sklearn.linear_model import QuantileRegressor
from mlpat_reframing import (pinball_loss, fit_linear_quantile, make_heteroscedastic, fit_mean_logvar)

print("hand example: y = [1, 3], q = [2, 2], tau = 0.9 ->", round(pinball_loss(np.array([1.0, 3.0]), np.array([2.0, 2.0]), 0.9), 3),
      "(= (0.1 * 1 + 0.9 * 1) / 2 = 0.5)")
xh, yh = make_heteroscedastic(3000, seed=0)
xh_te, yh_te = make_heteroscedastic(3000, seed=1)
bands = {}
for tau in (0.1, 0.5, 0.9):
    a, b = fit_linear_quantile(xh, yh, tau)
    sk = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(xh[:, None], yh)
    bands[tau] = a + b * xh_te
    print(f"tau {tau}: ours  q(x) = {a:+.3f} + {b:.3f} x | sklearn {sk.intercept_:+.3f} + {sk.coef_[0]:.3f} x | "
          f"test pinball ours {pinball_loss(yh_te, bands[tau], tau):.4f}, sklearn {pinball_loss(yh_te, sk.predict(xh_te[:, None]), tau):.4f}")
inside = np.mean((yh_te > bands[0.1]) & (yh_te < bands[0.9]))
print(f"share of test targets inside the 10-90 band: {inside:.3f} (target 0.80)")
```

Expected output:

```text
hand example: y = [1, 3], q = [2, 2], tau = 0.9 -> 0.5 (= (0.1 * 1 + 0.9 * 1) / 2 = 0.5)
tau 0.1: ours  q(x) = -0.558 + 0.687 x | sklearn -0.555 + 0.685 x | test pinball ours 0.2637, sklearn 0.2638
tau 0.5: ours  q(x) = -0.002 + 2.003 x | sklearn -0.003 + 2.004 x | test pinball ours 0.6009, sklearn 0.6009
tau 0.9: ours  q(x) = +0.688 + 3.259 x | sklearn +0.688 + 3.259 x | test pinball ours 0.2664, sklearn 0.2664
share of test targets inside the 10-90 band: 0.796 (target 0.80)
```

The hand example is `(0.1 · 1 + 0.9 · 1) / 2`: the first prediction is above its target (cost 1 − τ = 0.1 per unit) and the second below (cost τ = 0.9). Gradient descent on the pinball loss lands on the same lines as the exact solver (intercept and slope within 0.004), and the test pinball losses agree to three decimals. The 10-90 band holds 79.6% of the test targets. The exact 0.9-quantile line of this data is `0.641 + 3.282 x`, so the fit is close.

The second way is to predict a distribution's parameters. The network has two outputs, a mean μ(x) and a log-variance, and is trained with the Gaussian negative log-likelihood `0.5 (log σ² + (y − μ)² / σ²)` (`torch.nn.GaussianNLLLoss`). Here the truth is σ(x) = 0.5 + x.

```python
hn = fit_mean_logvar(xh, yh)
grid = np.array([0.1, 0.5, 1.0, 1.5, 1.9])
with torch.no_grad():
    out = hn(torch.tensor(grid, dtype=torch.float32)[:, None]).numpy()
print("x          ", grid)
print("true sigma ", (0.5 + grid).round(2))
print("learned    ", np.exp(out[:, 1] / 2).round(2))
print("true mean  ", (2 * grid).round(2))
print("learned    ", out[:, 0].round(2))
```

Expected output:

```text
x           [0.1 0.5 1.  1.5 1.9]
true sigma  [0.6 1.  1.5 2.  2.4]
learned     [0.57 1.02 1.5  1.97 2.39]
true mean   [0.2 1.  2.  3.  3.8]
learned     [0.27 1.03 2.04 3.   3.79]
```

The network recovers σ(x) = 0.5 + x within 0.03 at all five points, and the mean within 0.07. One head gives both the point answer and the width of the band, in a single training run. A quantile model needs one run per level but makes no assumption about the shape; the Gaussian head assumes the noise is normal. When the noise is skewed or has two modes, use the quantile heads or the bins of step 1.

The third way is to turn the regression into a classification over bins (step 1), whose softmax is a histogram of the answer. A practical note: for the same data a regression head usually needs more rows than a classifier, because it must be right about a number and not only about a bucket; if you can live with bins, a classifier is the cheaper starting point.

### Step 5: label bias, when the label is not the goal

A video catalogue has two visible features: how *sensational* the title is (s) and how *deep* the content is (d). A viewer clicks with probability 0.05 + 0.9 s, and a viewer who clicks watches a fraction 0.9 d (1 − 0.8 s) of the video. Sensational items win clicks and lose watch time. We show 1,000 items to 50 viewers each, train one model on the click label and one on the watched minutes, and let each choose the top 50 of 2,000 fresh items. The score of a choice is the *true* expected watch time per viewer, which the simulation knows.

```python
from sklearn.ensemble import GradientBoostingRegressor
from mlpat_labelbias import make_catalogue, simulate_impressions, expected_watch_of_top

cat = make_catalogue(3000, seed=0)
seen, fresh = np.arange(1000), np.arange(1000, 3000)
imp = simulate_impressions(cat, seen, per_item=50, seed=1)
feats = cat["X"][imp["item"]]
click_model = GradientBoostingRegressor(max_depth=3, n_estimators=100, random_state=0).fit(feats, imp["click"])
watch_model = GradientBoostingRegressor(max_depth=3, n_estimators=100, random_state=0).fit(feats, imp["minutes"])

fresh_cat = {k: v[fresh] for k, v in cat.items()}
for name, scores in [("trained on clicks", click_model.predict(cat["X"][fresh])),
                     ("trained on watch time", watch_model.predict(cat["X"][fresh])),
                     ("oracle", fresh_cat["watch"]), ("random order", np.random.default_rng(0).random(len(fresh)))]:
    top = np.argsort(-scores)[:50]
    print(f"{name:<22} true watch minutes per viewer of the top 50: {fresh_cat['watch'][top].sum():6.1f}   mean sensational score {fresh_cat['s'][top].mean():.2f}")
```

Expected output:

```text
trained on clicks      true watch minutes per viewer of the top 50:   46.9   mean sensational score 0.98
trained on watch time  true watch minutes per viewer of the top 50:  166.1   mean sensational score 0.58
oracle                 true watch minutes per viewer of the top 50:  167.5   mean sensational score 0.61
random order           true watch minutes per viewer of the top 50:   63.0   mean sensational score 0.49
```

The click-trained ranking puts the most sensational items on top (mean score 0.98) and collects 46.9 minutes of watch time per viewer, *less* than the 63.0 of a random order. The watch-time-trained ranking picks items with a sensational score of 0.58 and collects 166.1 minutes, close to the oracle's 167.5. The click label was not wrong as a click; it was the wrong target for the business. Check what a proxy label is correlated with in the *other* direction before building a ranker on it.

### Step 6: Multitask learning with soft parameter sharing

Two related tasks and only 40 labelled rows each: `y_a = f(x)` and `y_b = f(x) + 0.5 x₀`, where f is a fixed smooth curve. Three designs. *Independent* networks ignore the relation. *Hard sharing* ([8.5](../../08-deep-learning-core/05-pytorch-essentials/README.md)) uses one trunk and two heads. *Soft sharing* keeps two networks of the same shape and adds `λ · Σ (θ_a − θ_b)²` to the loss, a spring that pulls corresponding weights together without forcing them to be equal. At λ = 0 the pair is independent; as λ grows it approaches one shared network.

```python
from mlpat_labelbias import SoftSharedPair, HardSharedPair, make_related_tasks, fit_pair, pair_mse

def test_mse(make_model, tie, seeds=range(8)):
    out = []
    for s in seeds:
        x, ya, yb = make_related_tasks(40, s)
        xt, yat, ybt = make_related_tasks(2000, 100 + s)
        out.append(pair_mse(fit_pair(make_model(), x, ya, yb, tie=tie, seed=s), xt, yat, ybt))
    return np.mean(out)

print(f"independent (lambda 0)     {test_mse(lambda: SoftSharedPair(2), 0.0):.4f}")
print(f"hard sharing               {test_mse(lambda: HardSharedPair(2), 0.0):.4f}")
for lam in (0.01, 0.1, 1.0, 10.0):
    print(f"soft sharing, lambda {lam:<5} {test_mse(lambda: SoftSharedPair(2), lam):.4f}")
```

Expected output:

```text
independent (lambda 0)     0.0298
hard sharing               0.0287
soft sharing, lambda 0.01  0.0239
soft sharing, lambda 0.1   0.0290
soft sharing, lambda 1.0   0.0279
soft sharing, lambda 10.0  0.1138
```

Hard sharing helps a little (0.0287 against 0.0298 for independent networks). Soft sharing with a small tie (λ = 0.01) is the best here, 0.0239, a 20% lower error than independent, because the two tasks really are close and the spring lets one task's data regularise the other's. The gain is not monotone in λ: 0.1 and 1 are near the independent result. At λ = 10 the networks are forced to be nearly the same function, and since the tasks differ by `0.5 x₀` the error jumps to 0.1138, almost four times worse. Treat λ as a hyperparameter, validated on held-out data like any other, and note that these are means over 8 small datasets, so differences in the third decimal are noise.

### Step 7: Multilabel, with a neural network

One article can carry several tags. The target is a row of 0/1 values, the network has one logit per tag, and `BCEWithLogitsLoss` treats each tag as its own yes/no question. The probabilities do *not* sum to 1 across tags, unlike a softmax. The synthetic data have six tags with different base rates, and "election" is only ever drawn together with "politics". We compare four ways of turning probabilities into tags: a fixed 0.5, a per-tag threshold chosen so the share of predicted positives matches the tag's training frequency, a per-tag threshold that maximises F1 on a validation set, and always switching on the top K tags.

```python
from mlpat_multilabel import (LABELS, make_tagging, fit_multilabel, predict_label_probs, f1_per_label, macro_f1,
                              frequency_thresholds, per_label_thresholds, top_k_predictions,
                              cooccurrence, conditional_cooccurrence, alone_fraction, vote_tags)

x_all, y_all = make_tagging(6000, seed=0)
x_tr, y_tr, x_va, y_va = x_all[:3000], y_all[:3000], x_all[3000:4500], y_all[3000:4500]
x_te, y_te = make_tagging(3000, seed=1)
tag_net = fit_multilabel(x_tr, y_tr)
p_va, p_te = predict_label_probs(tag_net, x_va), predict_label_probs(tag_net, x_te)
print("tag frequencies in training:", {l: round(float(v), 3) for l, v in zip(LABELS, y_tr.mean(axis=0))})
t_freq, t_f1 = frequency_thresholds(y_tr, p_va), per_label_thresholds(y_va, p_va)
print("tuned thresholds:", {l: round(float(v), 2) for l, v in zip(LABELS, t_f1)})
print("rows of probabilities sum to 1:", np.allclose(p_te.sum(axis=1), 1))
for name, pred in [("fixed 0.5", (p_te >= 0.5) * 1.0), ("frequency rule", (p_te >= t_freq) * 1.0),
                   ("per-tag F1 threshold", (p_te >= t_f1) * 1.0), ("top 1", top_k_predictions(p_te, 1)),
                   ("top 2", top_k_predictions(p_te, 2))]:
    print(f"{name:<22} macro-F1 {macro_f1(y_te, pred):.3f}   F1 of election {f1_per_label(y_te, pred)[5]:.3f}")
print("average tags per article:", y_te.sum(axis=1).mean().round(2))
```

Expected output:

```text
tag frequencies in training: {'sports': 0.461, 'politics': 0.384, 'economy': 0.324, 'health': 0.225, 'science': 0.176, 'election': 0.048}
tuned thresholds: {'sports': 0.36, 'politics': 0.37, 'economy': 0.41, 'health': 0.33, 'science': 0.35, 'election': 0.17}
rows of probabilities sum to 1: False
fixed 0.5              macro-F1 0.651   F1 of election 0.253
frequency rule         macro-F1 0.687   F1 of election 0.403
per-tag F1 threshold   macro-F1 0.689   F1 of election 0.431
top 1                  macro-F1 0.422   F1 of election 0.000
top 2                  macro-F1 0.556   F1 of election 0.150
average tags per article: 1.58
```

The 0.5 rule is worst for the rare tags: the F1 of "election" is 0.253, because its probability seldom reaches 0.5. Matching the predicted share to the tag's frequency lifts macro-F1 from 0.651 to 0.687, and tuning each threshold for F1 on validation data gives 0.689. The "top K" rules lose badly (0.422 for K = 1 and 0.556 for K = 2) because the number of tags per article varies (1.58 on average); top-K suits problems where every row has exactly K tags. The probabilities of the six tags do not sum to 1 per row, which is the point of using sigmoids and not a softmax.

The co-occurrence matrix says which tags travel together. Entry (i, j) of the conditional matrix is P(tag j is on | tag i is on).

```python
print("          " + " ".join(f"{l[:8]:>8}" for l in LABELS))
for l, row in zip(LABELS, conditional_cooccurrence(y_te)):
    print(f"{l:<9} " + " ".join(f"{v:8.2f}" for v in row))
print("share of each tag's articles where it is the only tag:", {l: round(float(v), 2) for l, v in zip(LABELS, alone_fraction(y_te))})
```

Expected output:

```text
            sports politics  economy   health  science election
sports        1.00     0.43     0.34     0.30     0.16     0.05
politics      0.51     1.00     0.35     0.16     0.26     0.13
economy       0.50     0.43     1.00     0.26     0.18     0.07
health        0.59     0.25     0.34     1.00     0.13     0.04
science       0.43     0.60     0.34     0.18     1.00     0.06
election      0.47     1.00     0.44     0.20     0.19     1.00
share of each tag's articles where it is the only tag: {'sports': 0.22, 'politics': 0.18, 'economy': 0.19, 'health': 0.18, 'science': 0.14, 'election': 0.0}
```

The "election" row shows P(politics | election) = 1.00, and the last line confirms that "election" is never the only tag. A tag like this is a refinement of its parent: predict it only where the parent is predicted, or feed the parent's probability in. Tags that nearly always travel together are also a hint that the tag set mixes levels of detail.

The "election" row shows P(politics | election) = 1: the tag is never alone, so a model has no reason to learn "election" separately from the pattern for "politics" plus an extra signal. Two tips follow. For such a tag, predict it only when its parent tag is predicted, or add the parent's probability as an input. And a label that *rarely* occurs without another is a sign that the label set mixes levels of detail. Two more pieces of the pattern: **hierarchical labels**, and **aggregating raters**. For a single-label problem with fine classes grouped under coarse ones, you can predict the fine class directly (flat), or predict the coarse group first and then the fine class within it. Here 4 groups of 3 fine classes; the fine classes differ by small shifts, the groups by larger ones.

```python
from sklearn.linear_model import LogisticRegression
from mlpat_multilabel import make_hierarchy

flat_fine, flat_coarse, hier_fine, hier_coarse = [], [], [], []
for seed in range(5):
    xh_tr, c_tr, f_tr = make_hierarchy(600, seed)
    xh_te2, c_te, f_te = make_hierarchy(3000, 100 + seed)
    flat = LogisticRegression(max_iter=2000).fit(xh_tr, f_tr).predict(xh_te2)
    coarse_hat = LogisticRegression(max_iter=2000).fit(xh_tr, c_tr).predict(xh_te2)
    two_stage = np.zeros(len(xh_te2), dtype=int)
    for g in range(4):
        inner = LogisticRegression(max_iter=2000).fit(xh_tr[c_tr == g], f_tr[c_tr == g])
        two_stage[coarse_hat == g] = inner.predict(xh_te2[coarse_hat == g]) if np.any(coarse_hat == g) else 0
    flat_fine.append(np.mean(flat == f_te));       flat_coarse.append(np.mean(flat // 3 == c_te))
    hier_fine.append(np.mean(two_stage == f_te));  hier_coarse.append(np.mean(two_stage // 3 == c_te))
print(f"flat:            fine accuracy {np.mean(flat_fine):.3f}, group accuracy {np.mean(flat_coarse):.3f}")
print(f"coarse then fine: fine accuracy {np.mean(hier_fine):.3f}, group accuracy {np.mean(hier_coarse):.3f}")

votes = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 1, 0], [1, 0, 0, 0]])   # 5 raters, 4 tags
print("tags with at least 3 of 5 votes:", vote_tags(votes, 3), "| at least 4 of 5:", vote_tags(votes, 4))
```

Expected output:

```text
flat:            fine accuracy 0.487, group accuracy 0.776
coarse then fine: fine accuracy 0.476, group accuracy 0.776
tags with at least 3 of 5 votes: [1 0 1 1] | at least 4 of 5: [1 0 1 0]
```

Coarse-then-fine gives no accuracy gain on this linear problem (0.476 against 0.487 for fine accuracy; the group accuracy is identical at 0.776), and none is promised. What the two-stage design offers is an answer that is consistent by construction (the fine class always belongs to the predicted group) and the option to return only the group when the fine step is unsure. Rater votes are aggregated with a minimum count: the second tag keeps 2 of 5 votes, which is not enough at either threshold, while the last tag keeps 3 and survives only the lower one.

### Step 8: Cascade, a chain of models

An online shop predicts the days until an order is returned. Most orders follow one rule. About 20% (gifts) follow another: regular `10 + 3 x₀ − 2 x₁`, gift `40 − 6 x₀ + 4 x₂`, plus noise. The segment is not a column; five noisy signals predict it, and a logistic classifier gets about 84% of orders right. We build the cascade `classifier → one regressor per segment` three ways, and judge each *end to end*: the test orders are routed by the classifier's predictions, as they will be in production.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from mlpat_cascade import (make_returns, fit_segment_models, routed_predict, cross_fitted_segments, rmse,
                           upstream_reader)

tr, te = make_returns(3000, seed=0), make_returns(5000, seed=100)
seg_clf = LogisticRegression(max_iter=500).fit(tr["signals"], tr["seg"])
route_te = seg_clf.predict(te["signals"])
print(f"segment classifier accuracy {np.mean(route_te == te['seg']):.3f} (always 'regular' would score {1 - te['seg'].mean():.3f})")

models_true = fit_segment_models(tr["x"], tr["days"], tr["seg"])                                    # (a) true segment labels
models_pred = fit_segment_models(tr["x"], tr["days"], cross_fitted_segments(tr["signals"], tr["seg"]))   # (b) predicted segments
single = LinearRegression().fit(tr["x"], tr["days"])
print(f"one model for everything                         RMSE {rmse(single.predict(te['x']), te['days']):6.2f}")
print(f"cascade, trained on true segments, routed by clf RMSE {rmse(routed_predict(models_true, te['x'], route_te), te['days']):6.2f}")
print(f"cascade, trained on predicted segments           RMSE {rmse(routed_predict(models_pred, te['x'], route_te), te['days']):6.2f}")
print(f"cascade with the TRUE segment known at serving   RMSE {rmse(routed_predict(models_true, te['x'], te['seg']), te['days']):6.2f}")
```

Expected output:

```text
segment classifier accuracy 0.837 (always 'regular' would score 0.797)
one model for everything                         RMSE  12.58
cascade, trained on true segments, routed by clf RMSE  12.49
cascade, trained on predicted segments           RMSE  11.36
cascade with the TRUE segment known at serving   RMSE   0.99
```

The segment classifier is right on 83.7% of orders, barely above the 79.7% of always answering "regular", so stage 1 is weak, and the cascade can only be as good as it is. The cascade trained on true segments is no better than one model for everything (12.49 against 12.58), because its second stage has never seen a misrouted order. The cascade trained on predicted segments is better (11.36). With the true segment known the error drops to 0.99, which is what a perfect first stage would be worth.

The mistakes of the first stage are part of the data the second stage will see, so the second stage should be trained on *predicted* segments (here from cross-fitted predictions, so the training rows are routed as imperfectly as test rows will be). When the condition is a known input and not a prediction, there is no cascade to build; a flexible model with the condition as a feature does the same job:

```python
X_with = np.c_[tr["x"], tr["seg"]]
one_model = HistGradientBoostingRegressor(random_state=0).fit(X_with, tr["days"])
print(f"one boosted model with the segment as a column  RMSE {rmse(one_model.predict(np.c_[te['x'], te['seg']]), te['days']):.2f}")
```

Expected output:

```text
one boosted model with the segment as a column  RMSE 1.19
```

When the segment is a known input, one model with the segment as a column gets RMSE 1.19, close to the 0.99 of the two hand-routed linear models: no cascade is needed. Use a cascade only for a condition you have to *predict*.

**Pre-trained upstream models.** If an earlier model of someone else's feeds yours, train yours on the upstream model's *outputs*, noise included. Here an upstream "reader" of a printed amount shrinks values toward 50 and adds noise. A downstream model fitted to the true amounts is wrong on those reads; one fitted to the reads is right on them. When the upstream model is upgraded, the downstream model is stale until you retrain it.

```python
rng_amt = np.random.default_rng(0)
amount = rng_amt.uniform(0, 100, 4000)
outcome = 0.5 * amount + rng_amt.normal(0, 2, 4000)
amount_te = np.random.default_rng(1).uniform(0, 100, 4000)
outcome_te = 0.5 * amount_te + np.random.default_rng(2).normal(0, 2, 4000)

reads_v1, reads_v1_te = upstream_reader(amount, 1, 0), upstream_reader(amount_te, 1, 5)
reads_v2, reads_v2_te = upstream_reader(amount, 2, 0), upstream_reader(amount_te, 2, 5)
on_truth = LinearRegression().fit(amount[:, None], outcome)
on_v1 = LinearRegression().fit(reads_v1[:, None], outcome)
on_v2 = LinearRegression().fit(reads_v2[:, None], outcome)
print(f"fitted to true amounts, fed v1 reads        RMSE {rmse(on_truth.predict(reads_v1_te[:, None]), outcome_te):.2f}")
print(f"fitted to v1 reads, fed v1 reads            RMSE {rmse(on_v1.predict(reads_v1_te[:, None]), outcome_te):.2f}")
print(f"fitted to v1 reads, upstream upgraded to v2 RMSE {rmse(on_v1.predict(reads_v2_te[:, None]), outcome_te):.2f}")
print(f"retrained on v2 reads                       RMSE {rmse(on_v2.predict(reads_v2_te[:, None]), outcome_te):.2f}")
```

Expected output:

```text
fitted to true amounts, fed v1 reads        RMSE 6.83
fitted to v1 reads, fed v1 reads            RMSE 5.18
fitted to v1 reads, upstream upgraded to v2 RMSE 4.90
retrained on v2 reads                       RMSE 2.68
```

A model fitted to the true amounts is worst on the upstream reads (6.83), because it never saw the shrinking and the noise. Fitted to the v1 reads it gets 5.18, which is the best a linear model can do with that noisy input. When the upstream model is upgraded to v2 (less shrinkage, less noise) the stale model improves slightly to 4.90, since the input got better, but retraining on v2 reads gets 2.68. The downstream model is coupled to the upstream model's *version*: record which version a model was trained on, and retrain when it changes.

**A hurdle model for zero-inflated targets.** Rainfall is zero on most days and positive-and-skewed otherwise. A single regressor trained with squared error predicts a small positive amount on dry days. The cascade is a rain / no-rain classifier, then an amount regressor that only sees wet rows. For the amount model there are two training choices: the rows that were truly wet, or the rows the classifier *flags* as wet (cross-fitted), which include some dry days it will meet in production.

```python
from mlpat_cascade import make_rainfall, HurdleModel

rain_tr, rain_te = make_rainfall(4000, seed=0), make_rainfall(4000, seed=1)
dry = rain_te["mm"] == 0
single_rain = HistGradientBoostingRegressor(random_state=0).fit(rain_tr["x"], rain_tr["mm"]).predict(rain_te["x"])
print(f"share of dry days {dry.mean():.3f}")
print(f"{'model':<34}{'RMSE':>7}{'MAE':>7}{'MAE on dry days':>17}{'MAE on wet days':>17}")
rows = [("single regressor", single_rain)]
for how in ("true", "predicted"):
    rows.append((f"hurdle, amount fit on {how}", HurdleModel(how).fit(rain_tr["x"], rain_tr["wet"], rain_tr["mm"]).predict(rain_te["x"])))
for name, p in rows:
    print(f"{name:<34}{rmse(p, rain_te['mm']):7.3f}{np.mean(np.abs(p - rain_te['mm'])):7.3f}"
          f"{np.mean(np.abs(p[dry])):17.3f}{np.mean(np.abs(p[~dry] - rain_te['mm'][~dry])):17.3f}")
```

Expected output:

```text
share of dry days 0.558
model                                RMSE    MAE  MAE on dry days  MAE on wet days
single regressor                    2.621  1.574            1.138            2.125
hurdle, amount fit on true          2.901  1.465            0.724            2.401
hurdle, amount fit on predicted     2.825  1.383            0.457            2.553
```

Dry days are 55.8% of the test set. The single regressor trained with squared error predicts a small positive amount on dry days (mean absolute error 1.138 there) and has the best RMSE (2.621), as it should: it is aiming at the conditional mean. The hurdle models predict exactly 0 on days the classifier calls dry, so their error on dry days is lower (0.724 when the amount model was fitted to truly wet rows, 0.457 when it was fitted to the rows the classifier flags) and their overall mean absolute error is lower (1.465 and 1.383 against 1.574). The price is a larger squared error (2.901 and 2.825), because a wrongly routed day costs the whole amount. Fitting the amount model on flagged rows is better overall, but slightly worse on truly wet days (2.553 against 2.401), because it also saw some dry days. Choose by the metric that matches the decision.

**Rebalancing with a reframe and a cascade.** A regression target whose extremes are rare is badly served by a single model, because the loss is dominated by the ordinary rows. Bucket the target (under / average / over), train a *balanced* classifier on the bucket, then one regressor per bucket. Here 4% of rows jump to a level near 60.

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from mlpat_cascade import make_heavy_tail, bucket_of

xt_tr, yt_tr = make_heavy_tail(6000, seed=0)
xt_te, yt_te = make_heavy_tail(6000, seed=1)
print("bucket counts (under, average, over) in training:", np.bincount(bucket_of(yt_tr, 0, 35), minlength=3))
is_over = (yt_tr > 35).astype(int)
bucket_clf = GradientBoostingClassifier(random_state=0).fit(xt_tr, is_over, sample_weight=compute_sample_weight("balanced", is_over))
reg_avg = HistGradientBoostingRegressor(random_state=0).fit(xt_tr[~is_over.astype(bool)], yt_tr[~is_over.astype(bool)])
reg_over = HistGradientBoostingRegressor(random_state=0).fit(xt_tr[is_over.astype(bool)], yt_tr[is_over.astype(bool)])
flag = bucket_clf.predict(xt_te) == 1
cascade_pred = np.where(flag, reg_over.predict(xt_te), reg_avg.predict(xt_te))
single_pred = HistGradientBoostingRegressor(random_state=0).fit(xt_tr, yt_tr).predict(xt_te)
tail = yt_te > 35
for name, p in [("single regressor", single_pred), ("balanced bucket cascade", cascade_pred)]:
    print(f"{name:<24} MAE on the rare high rows {np.mean(np.abs(p[tail] - yt_te[tail])):6.2f}   MAE on the rest {np.mean(np.abs(p[~tail] - yt_te[~tail])):5.2f}   RMSE {rmse(p, yt_te):5.2f}")
```

Expected output:

```text
bucket counts (under, average, over) in training: [   1 5753  246]
single regressor         MAE on the rare high rows  32.12   MAE on the rest  2.32   RMSE  8.83
balanced bucket cascade  MAE on the rare high rows   9.16   MAE on the rest  6.15   RMSE 16.21
```

The cascade finds the rare jumps: the mean absolute error on the 4% high rows falls from 32.12 to 9.16. It pays for it. With balanced weights the classifier flags many ordinary rows as "over", the error on the rest rises from 2.32 to 6.15 and the RMSE doubles. This is Rebalancing as in [15.15](../15-ml-design-patterns/README.md): it moves the operating point. Pick the classifier's threshold by the relative cost of missing a jump and of a false alarm, instead of accepting the balanced one.

### Step 9: Neutral class

Suppose 10% of rows are always A, 10% always B, and the 80% in the middle get an arbitrary coin flip between the two. No model can beat a coin on the middle, so binary accuracy is capped at `0.1 + 0.1 + 0.8 × 0.5 = 0.6`. A third class "neutral" for the middle rows makes the labels learnable and, more usefully, makes "this one is arbitrary" an answer the model can give.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from mlpat_neutral import (make_arbitrary_region, binary_accuracy_cap, threshold_labels, likert_to_classes,
                           make_contested_items, majority_label, agreement_weight, neutral_label)

nr_tr, nr_te = make_arbitrary_region(5000, seed=0), make_arbitrary_region(5000, seed=1)
bin_model = HistGradientBoostingClassifier(random_state=0).fit(nr_tr["u"][:, None], nr_tr["binary"])
tri_model = HistGradientBoostingClassifier(random_state=0).fit(nr_tr["u"][:, None], nr_tr["three"])
print(f"derived cap on binary accuracy {binary_accuracy_cap(0.1, 0.1):.2f}; "
      f"measured {np.mean(bin_model.predict(nr_te['u'][:, None]) == nr_te['binary']):.3f}")
print(f"three-class accuracy {np.mean(tri_model.predict(nr_te['u'][:, None]) == nr_te['three']):.3f}")

print("subjective score 0-100, bands <40 / 40-60 / >=60:", threshold_labels(np.array([10, 39, 40, 59, 60, 95]), 40, 60))
print("1-10 rating to negative / neutral / positive:", likert_to_classes(np.array([1, 4, 5, 6, 7, 10])))
```

Expected output:

```text
derived cap on binary accuracy 0.60; measured 0.611
three-class accuracy 0.998
subjective score 0-100, bands <40 / 40-60 / >=60: [0 0 2 2 1 1]
1-10 rating to negative / neutral / positive: [0 0 1 1 2 2]
```

The best any classifier can do on the binary labels is 0.60, and the boosted model scores 0.611 on 5,000 test rows, inside the noise of a 0.6 ceiling. With the neutral class the same model scores 0.998. The two scores are not comparable as quality, since they answer different questions, but the second says something useful: for 80% of inputs the honest answer is "neutral". The remaining lines show the two ways to build the class from a score: bands on a subjective score, and a 1-10 rating cut into three groups.

**When experts disagree.** Five raters label each item. Two ways to use the split votes: weight each row by its agreement (`|2 × share − 1|`, so unanimous rows count fully and a 50/50 split counts about nothing), or add a neutral class for items where neither side has 4 of 5 votes. The items come in three kinds that the model can tell apart: clear (all five say A), contested (votes split), and *unpredictable* (all five agree, but on a coin flip the model cannot see).

```python
items = make_contested_items(3000, seed=0)
onehot_kind = np.eye(3)[items["kind"]]
weighted = LogisticRegression().fit(onehot_kind, majority_label(items["votes_a"]), sample_weight=agreement_weight(items["votes_a"]))
three_way = LogisticRegression(max_iter=500).fit(onehot_kind, neutral_label(items["votes_a"]))
kinds = ["clear A", "contested", "unpredictable"]
print("weighted binary model, P(B):", {k: round(float(v), 2) for k, v in zip(kinds, weighted.predict_proba(np.eye(3))[:, 1])})
print("three-class model, P(A), P(B), P(neutral):")
for k, row in zip(kinds, three_way.predict_proba(np.eye(3))):
    print(f"  {k:<14}{row.round(2)}")
```

Expected output:

```text
weighted binary model, P(B): {'clear A': 0.0, 'contested': 0.49, 'unpredictable': 0.49}
three-class model, P(A), P(B), P(neutral):
  clear A       [1. 0. 0.]
  contested     [0.19 0.19 0.62]
  unpredictable [0.51 0.49 0.  ]
```

Under weighting, both the contested and the unpredictable items get P(B) = 0.49: the same output for two different situations (raters disagree among themselves, against raters agree on something the model cannot see). The three-class model separates them. For contested items it puts 0.62 of the mass on neutral, which matches the 20 / 32 = 0.625 chance that five fair raters split 2-3 or 3-2. For unpredictable items it puts nothing on neutral and splits A and B evenly: the data are consistent, the model just cannot know. Two smaller uses of the same idea. Rows that belong to *no* class of the task (a photo of a dog in a cat-versus-bird data set) can be kept with a neutral label, which gives an embedding something to place them by and keeps the model from forcing them into a class. And for decisions, such as buy or sell, a three-way up / down / neutral target with a dead band avoids training on moves too small to act on.

### Step 10: Rebalancing, the rest of the toolbox

Extending [15.15's Rebalancing](../15-ml-design-patterns/README.md#pattern-10-rebalancing).

**Output-bias initialisation.** A classifier starts with constant output sigmoid(b). If the positive rate is p, the best constant is b₀ = log(p / (1 − p)), and the loss of that constant is the entropy of the labels, H(p) = −p ln p − (1 − p) ln (1 − p), not ln 2 = 0.693. With 1% positives, H is 0.055: starting at b = 0 wastes the first steps learning that positives are rare.

```python
from mlpat_rebalance_more import (prior_entropy, make_rare_binary, initial_and_early_loss, balanced_bagging_scores,
                                  downsample_with_weights, fit_ar1, ar1_residual_flags, kmeans_distance_scores)

xr, yr = make_rare_binary(20000, 0.01, seed=0)
print(f"positive rate {yr.mean():.4f}, H(p) = {prior_entropy(yr.mean()):.4f}, ln 2 = {np.log(2):.4f}")
for flag_name, flag_val in [("bias 0", False), ("bias log(p/(1-p))", True)]:
    first, early = initial_and_early_loss(xr, yr, flag_val)
    print(f"{flag_name:<18} loss before training {first:.4f}, mean loss over the first 50 steps {early:.4f}")
```

Expected output:

```text
positive rate 0.0098, H(p) = 0.0553, ln 2 = 0.6931
bias 0             loss before training 0.6931, mean loss over the first 50 steps 0.3775
bias log(p/(1-p))  loss before training 0.0553, mean loss over the first 50 steps 0.0552
```

With the bias at 0 the loss starts at ln 2 = 0.693 and the first 50 steps average 0.3775, because the early steps are spent learning that positives are rare. With `b₀ = ln(p / (1 − p))` the loss starts at the entropy of the labels, H(p) = 0.0553, and stays there on average (0.0552): the network does not waste its first updates on the prior. The weights of the last layer start at zero in both runs so that the first prediction is exactly the constant.

**Balanced bagging** ([Liu, Wu and Zhou 2009](#references), "EasyEnsemble"). One downsample throws most majority rows away and its model depends on which ones survived. Instead train K models, each on *all* minority rows and a *different* majority slice of the same size, and average their scores. Below, a depth-4 decision tree, 10 repetitions with different data, average precision on a fixed test set with 1% positives.

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score

tree = DecisionTreeClassifier(max_depth=4, random_state=0)
x_big, y_big = make_rare_binary(40000, 0.01, seed=99)
ap = {"single downsample": [], "bagging, mean of 10": [], "bagging, median of 10": []}
for s in range(10):
    xs_, ys_ = make_rare_binary(20000, 0.01, seed=s)
    rng_s = np.random.default_rng(1000 + s)
    pos = np.flatnonzero(ys_ == 1)
    idx = np.r_[pos, rng_s.choice(np.flatnonzero(ys_ == 0), len(pos), replace=False)]
    ap["single downsample"].append(average_precision_score(y_big, tree.fit(xs_[idx], ys_[idx]).predict_proba(x_big)[:, 1]))
    ap["bagging, mean of 10"].append(average_precision_score(y_big, balanced_bagging_scores(tree, xs_, ys_, x_big, 10, s)))
    ap["bagging, median of 10"].append(average_precision_score(y_big, balanced_bagging_scores(tree, xs_, ys_, x_big, 10, s, "median")))
print(f"base rate (what a random ranking scores): {y_big.mean():.4f}")
for k, v in ap.items():
    print(f"{k:<24} AP mean {np.mean(v):.4f}  sd {np.std(v):.4f}")
```

Expected output:

```text
base rate (what a random ranking scores): 0.0092
single downsample        AP mean 0.0334  sd 0.0051
bagging, mean of 10      AP mean 0.0820  sd 0.0093
bagging, median of 10    AP mean 0.0701  sd 0.0100
```

One downsample gives an average precision of 0.033 against a base rate of 0.009, and it varies with which majority rows survive. Averaging ten models, each on all minority rows and a different majority slice, gives 0.082, almost two and a half times better, with a lower relative spread (11% of the mean against 15%). The median of the ten scores is a little worse than the mean here (0.070). This is the useful form of an ensemble for rare classes: it uses most of the majority data without ever training on an imbalanced set.

**Downsample, then reweight.** Keep 10% of the majority rows and give each kept row weight 10. The weighted class ratio equals the original one, so the model's probabilities stay calibrated without the prior correction of 15.15. **How few minority rows is too few?** Average precision on the fixed test set as the number of minority rows grows, for downsample-and-reweight and for class weights on the full data (5 repetitions each).

```python
from sklearn.linear_model import LogisticRegression as LR
print("minority rows  downsample+weights  class weights")
for n_pos in (10, 20, 50, 100, 300):
    a, b = [], []
    for s in range(5):
        xm, ym = make_rare_binary(int(n_pos / 0.01), 0.01, seed=s)
        xd, yd, wd = downsample_with_weights(xm, ym, 0.1, seed=s)
        a.append(average_precision_score(y_big, LR(max_iter=500).fit(xd, yd, sample_weight=wd).predict_proba(x_big)[:, 1]))
        b.append(average_precision_score(y_big, LR(max_iter=500, class_weight="balanced").fit(xm, ym).predict_proba(x_big)[:, 1]))
    print(f"{n_pos:>13}  {np.mean(a):18.3f}  {np.mean(b):13.3f}")
xd, yd, wd = downsample_with_weights(xr, yr, 0.1)
pd_ = LR(max_iter=500).fit(xd, yd, sample_weight=wd).predict_proba(x_big)[:, 1]
print(f"weighted-downsample model: mean predicted probability {pd_.mean():.4f}, true rate {y_big.mean():.4f}")
```

Expected output:

```text
minority rows  downsample+weights  class weights
           10               0.103          0.087
           20               0.132          0.127
           50               0.142          0.139
          100               0.147          0.148
          300               0.150          0.150
weighted-downsample model: mean predicted probability 0.0098, true rate 0.0092
```

Down to about 100 minority rows both approaches climb together to the ceiling of this problem (0.147 and 0.148) and stay there up to 300 rows. Below 50 the curve falls, and with 10 minority rows the weights version is worse (0.087) than downsample-and-reweight (0.103). With so few positives no remedy replaces data; collect more, or treat the problem as anomaly detection. Keeping 10% of the majority and weighting it by 10 also keeps the probabilities honest: the mean predicted probability is 0.0098, the training rate, and close to the test rate 0.0092.

**Anomaly scores as rebalancing.** When the rare class is "something is wrong", often there is too little of it to learn. Model the *normal* behaviour instead and score the deviation. Two ways. A **forecast residual**: fit an AR(1) model on a clean history and flag points whose one-step forecast error exceeds 4 standard deviations. A **distance to a centroid**: fit k-means on mostly normal rows and score each new row by its distance to the nearest centroid (`KMeans.transform`), compared with an isolation forest ([6.17](../../06-classical-ml/17-anomaly-detection/README.md)).

```python
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

rng_ts = np.random.default_rng(0)
noise = rng_ts.normal(0, 1, 4000)
series = np.zeros(4000)
for t in range(1, 4000):
    series[t] = 0.8 * series[t - 1] + noise[t]
phi, sigma = fit_ar1(series[:2000])
stream = series[2000:].copy()
spikes = rng_ts.choice(np.arange(10, 2000), 12, replace=False)
stream[spikes] += 8.0
flags = ar1_residual_flags(stream, phi, sigma, k=4.0)
print(f"fitted phi {phi:.3f} (true 0.8), residual sd {sigma:.3f}")
print(f"injected {len(spikes)} spikes; flagged {flags.sum()} points; spikes caught {np.isin(spikes, np.flatnonzero(flags)).sum()}; "
      f"flags that are the point right after a spike {np.isin(np.flatnonzero(flags), spikes + 1).sum()}")

rng_km = np.random.default_rng(1)
centres = np.array([[0, 0], [6, 0], [3, 5]])
normal = centres[rng_km.integers(3, size=1500)] + rng_km.normal(0, 0.7, (1500, 2))
test_norm = centres[rng_km.integers(3, size=500)] + rng_km.normal(0, 0.7, (500, 2))
test_anom = rng_km.uniform(-3, 9, (25, 2))
X_eval = np.vstack([test_norm, test_anom]); y_eval = np.r_[np.zeros(500), np.ones(25)]
print(f"k-means distance score ROC-AUC {roc_auc_score(y_eval, kmeans_distance_scores(normal, X_eval, 3)):.3f}, "
      f"isolation forest {roc_auc_score(y_eval, -IsolationForest(random_state=0).fit(normal).score_samples(X_eval)):.3f}")
```

Expected output:

```text
fitted phi 0.799 (true 0.8), residual sd 1.000
injected 12 spikes; flagged 24 points; spikes caught 12; flags that are the point right after a spike 12
k-means distance score ROC-AUC 0.969, isolation forest 0.953
```

The AR(1) coefficient fitted on the clean first half is 0.799 (true 0.8). All 12 injected spikes are caught. 24 points are flagged: each spike is followed by a second flag at the next point, whose forecast leaned on the spiked value and therefore overshoots. Fit the forecaster on a clean history; if the spikes are in the training data they pull the coefficient down. The distance-to-centroid score ranks the 25 anomalies of the two-dimensional example about as well as an isolation forest does (ROC-AUC 0.969 against 0.953); on one data set that is a tie, not a ranking of the methods.

### Step 11: other ensemble methods

[15.15](../15-ml-design-patterns/README.md) points to [Part 6](../../06-classical-ml/README.md) for bagging, boosting and stacking. Two more families appear in the pattern catalogue. **Bayesian model averaging** weights each candidate model by its posterior probability given the data, p(M | D) ∝ p(D | M) p(M), and averages the predictions with those weights; with equal priors, exp(−BIC/2) is a common approximation of the weights, so a model 10 BIC points worse gets about 0.7% of the weight of the best one. It beats picking the single best model when several are almost equally good. **AutoML and neural architecture search** train many candidate models as a side effect; the leaders can be averaged like any other ensemble, at the price of the cost of the search. Neither is built here.

## Use it

The library versions agree with ours.

```python
from sklearn.metrics import f1_score, mean_pinball_loss
from sklearn.preprocessing import MultiLabelBinarizer

pred_lib = (p_te >= t_f1) * 1.0
print("macro F1 matches scikit-learn:", np.isclose(macro_f1(y_te, pred_lib), f1_score(y_te, pred_lib, average="macro")))
print("pinball loss matches scikit-learn:", np.isclose(pinball_loss(yh_te, bands[0.9], 0.9), mean_pinball_loss(yh_te, bands[0.9], alpha=0.9)))

mu_t, logv_t, y_t = torch.tensor([0.5, 2.0]), torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0])
by_hand = (0.5 * (logv_t + (y_t - mu_t) ** 2 / torch.exp(logv_t))).mean()
print("GaussianNLLLoss equals 0.5 (ln var + err^2 / var):", torch.isclose(torch.nn.GaussianNLLLoss()(mu_t, y_t, torch.exp(logv_t)), by_hand).item())

logits, targets = torch.tensor([[2.0, -1.0], [0.0, 3.0]]), torch.tensor([[1.0, 0.0], [0.0, 1.0]])
manual = -(targets * torch.log(torch.sigmoid(logits)) + (1 - targets) * torch.log(1 - torch.sigmoid(logits))).mean()
print("BCEWithLogitsLoss equals the per-label log loss:", torch.isclose(torch.nn.BCEWithLogitsLoss()(logits, targets), manual).item())

mlb = MultiLabelBinarizer(classes=["sports", "politics", "economy"])
print("MultiLabelBinarizer builds the multi-hot target:", mlb.fit_transform([["sports"], ["politics", "economy"], []]).tolist())
```

Expected output:

```text
macro F1 matches scikit-learn: True
pinball loss matches scikit-learn: True
GaussianNLLLoss equals 0.5 (ln var + err^2 / var): True
BCEWithLogitsLoss equals the per-label log loss: True
MultiLabelBinarizer builds the multi-hot target: [[1, 0, 0], [0, 1, 1], [0, 0, 0]]
```

Each of our functions agrees with the library one.

`QuantileRegressor` and `GradientBoostingRegressor(loss="quantile")` are the library routes to quantile bands, `torch.nn.GaussianNLLLoss` is the mean-and-variance head, `torch.nn.BCEWithLogitsLoss` the multilabel loss, `sklearn.multioutput.MultiOutputClassifier` the multilabel wrapper for classical models, and `KMeans.transform` the centroid distances used above. The imbalanced-learn package (not installed here) has `BalancedBaggingClassifier`, which is balanced bagging with the sampling done for you.

## Common mistakes

- **Using squared error on a target with several plausible values.** The model answers with the mean, in the empty gap between the modes. Look at a histogram of the target given a binned input before choosing the loss.
- **Reading a softmax over bins as a number.** The probabilities describe a histogram. Its mode and its mean can be far apart (step 1); say which one you report.
- **Training on the label that is easy to get.** A click, a purchase, a thumbs-up is a proxy. If the ranking you build from it moves a different quantity (watch time, returns, complaints) the wrong way, change the label before you tune the model.
- **Training stage 2 of a cascade on the true stage-1 labels and testing it on predicted ones.** The second model never saw the first model's mistakes. Cross-fit stage 1 and train stage 2 on its predictions, and always report the end-to-end score.
- **Cascading when the condition is an input.** If the segment is known at serving time, give it to one model as a feature. Stages are for conditions you must predict.
- **Using one global 0.5 threshold on a multilabel model.** Tags with low base rates rarely reach 0.5. Tune a threshold per tag on validation data, and report macro-F1 as well as a micro average.
- **Seeding two draws identically.** If the data generator and the subsampler both use seed 0, the "random" subsample is correlated with the labels. The weighted ratio test in this chapter's tests caught exactly this; offset seeds or use one generator.

## Summary

- Squared error returns the conditional mean and cannot beat `sqrt(E[Var(y | x)])`. For a bimodal target, bin it and use a softmax: the output then has mass on each mode. Bins narrower than the noise buy nothing; the expected value of the bins is smoother than the mode.
- Predicting a position and snapping to the nearest class beats a direct softmax when each class has few rows. Bound a regression with `lo + (hi − lo) · sigmoid(z)`.
- Uncertainty: pinball loss gives quantiles (coverage of the 10-90 band is about 80%); a mean-and-log-variance head with Gaussian NLL gives σ(x).
- A label can be a biased proxy: a click-trained ranker picked far less true watch time than a watch-time-trained one. Multitask learning with a soft L2 tie between two networks can beat independent and hard-shared networks at a good λ, and hurts when λ is too large.
- Multilabel: one sigmoid per tag and `BCEWithLogitsLoss`; tune thresholds per tag; a tag that never appears alone depends on its parent.
- Cascade: train later stages on the earlier stage's predictions (cross-fitted), judge end to end, and do not cascade a known input. A hurdle model wins on absolute error and on the zero mass, not on squared error.
- Neutral class: with an arbitrary middle, binary accuracy is capped (0.6 here); a third class lifts the cap and lets "contested" be told apart from "unpredictable".
- Rebalancing toolbox: initialise the output bias at `ln(p / (1 − p))` so the starting loss is H(p), bag balanced downsamples, downsample and reweight to keep calibration, check the minority floor, and model normal behaviour (forecast residuals, centroid distances) when the rare class is too small.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly Media. Patterns Reframing, Multilabel, Ensembles, Cascade, Neutral Class and Rebalancing.
- Koenker, R., Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33-50. https://doi.org/10.2307/1913643
- Nix, D. A., Weigend, A. S. (1994). Estimating the mean and variance of the target probability distribution. *Proceedings of the IEEE International Conference on Neural Networks (ICNN)*, 55-60.
- Mullahy, J. (1986). Specification and testing of some modified count data models. *Journal of Econometrics*, 33(3), 341-365. https://doi.org/10.1016/0304-4076(86)90002-3
- Caruana, R. (1997). Multitask learning. *Machine Learning*, 28, 41-75. https://doi.org/10.1023/A:1007379606734
- Ruder, S. (2017). An overview of multi-task learning in deep neural networks. https://arxiv.org/abs/1706.05098
- Liu, X.-Y., Wu, J., Zhou, Z.-H. (2009). Exploratory undersampling for class-imbalance learning. *IEEE Transactions on Systems, Man, and Cybernetics, Part B*, 39(2), 539-550. https://doi.org/10.1109/TSMCB.2008.2007853
- Hoeting, J. A., Madigan, D., Raftery, A. E., Volinsky, C. T. (1999). Bayesian model averaging: a tutorial. *Statistical Science*, 14(4), 382-417.
- Schwarz, G. (1978). Estimating the dimension of a model. *Annals of Statistics*, 6(2), 461-464.
