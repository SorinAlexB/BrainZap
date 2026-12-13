# 3.15 Causal inference

> Track: **Deep** · Time: ~90 min · Prerequisites: [3.2 Conditional probability and Bayes' rule](../02-conditional-probability-and-bayes/README.md), [3.11 Hypothesis testing and p-values](../11-hypothesis-testing/README.md), [3.12 Statistical inference for regression](../12-regression-inference/README.md)
>
> You will be able to: explain why association is not causation with potential outcomes and DAGs, resolve Simpson's paradox with the backdoor adjustment formula, pick a valid adjustment set from a causal graph, and estimate a causal effect by randomization, regression adjustment, inverse propensity weighting and difference-in-differences.

**Origin.** The potential-outcomes notation goes back to Jerzy Neyman's 1923 analysis of agricultural experiments and was extended to observational studies by Donald Rubin in 1974 ([Rubin 1974](#references)). Judea Pearl developed causal diagrams (DAGs), the do-operator and the backdoor criterion in the 1990s ([Pearl 1995](#references); [Pearl 2009](#references)). Paul Rosenbaum and Donald Rubin introduced the propensity score in 1983 ([Rosenbaum & Rubin 1983](#references)). Miguel Hernán and James Robins' textbook *Causal Inference: What If* ([Hernán & Robins 2020](#references)) unifies both languages and is the main reference for this chapter.

## Why this matters

Every model in this book so far learns associations: P(y | x). Many real questions are about interventions. Will this discount reduce churn? Will showing this recommendation increase purchases? Does this drug help? Customers who receive retention discounts often churn *more*, because the discounts are sent to customers already about to leave. A churn model trained on such data learns "discount predicts churn", which is a true association and a terrible guide to action. Causal inference is the toolbox for getting from data to the effect of doing something, and for knowing which assumptions that takes.

## Intuition

A real study compared two treatments for kidney stones: open surgery (A) and a less invasive procedure, percutaneous nephrolithotomy (B) ([Charig et al. 1986](#references)). Success rates:

| | Treatment A | Treatment B |
| --- | --- | --- |
| small stones | 81/87 = **93%** | 234/270 = 87% |
| large stones | 192/263 = **73%** | 55/80 = 69% |
| all patients | 273/350 = 78% | 289/350 = **83%** |

A is better for small stones and better for large stones, yet worse overall. This reversal is **Simpson's paradox** ([Simpson 1951](#references)). There is no arithmetic trick; look at who got which treatment. Large stones are harder to treat, and doctors gave the more invasive A mostly to large-stone patients (263 of A's 350) and B mostly to small-stone patients (270 of B's 350). B's overall rate looks good because B was given the easy cases.

Which number answers "which treatment should a new patient get"? Stone size affects both the choice of treatment and the outcome; it is a **confounder**. To compare like with like we compare within stone size, then average over the size distribution of all patients. A wins.

But Simpson's paradox does not always resolve in favour of the stratified table. If the third variable were caused *by* the treatment (say, "had a complication during surgery"), stratifying on it would be the mistake. The data alone cannot tell you which situation you are in. You need a causal model, which is what DAGs are for.

## The idea, precisely

### Potential outcomes

For a binary treatment T, each unit i has two **potential outcomes**: Yᵢ(1), the outcome it would have under treatment, and Yᵢ(0), under control. The individual causal effect is Yᵢ(1) − Yᵢ(0). The **average treatment effect** is

```text
ATE = E[ Y(1) − Y(0) ]
```

The **fundamental problem of causal inference**: we observe only one of the two for each unit (Yᵢ = Yᵢ(Tᵢ), an assumption called **consistency**). The naive comparison of treated and untreated units decomposes as

```text
E[Y | T=1] − E[Y | T=0] = E[Y(1) − Y(0) | T=1]  +  ( E[Y(0) | T=1] − E[Y(0) | T=0] )
                          effect on the treated     selection bias
```

The selection bias term is how different the treated group would have been *without* treatment. For the discount example it is large and positive (discount recipients would have churned more anyway).

**Randomization kills selection bias.** If a coin decides T, then T is independent of (Y(0), Y(1)), so E[Y(0) | T=1] = E[Y(0) | T=0], the bias term is zero, and the naive difference is an unbiased estimate of the ATE. This is why randomized experiments (A/B tests, [5.6](../../05-data-science/06-experiments-and-ab-testing/README.md)) are the gold standard, as Fisher argued in 1935.

**Without randomization**, causal estimates from observational data rest on three assumptions (Hernán & Robins' terms):

1. **Conditional exchangeability** (no unmeasured confounding): given measured covariates X, treatment is as good as random: T ⟂ (Y(0), Y(1)) | X.
2. **Positivity**: every kind of unit had a chance of either treatment: 0 < P(T = 1 | X = x) < 1.
3. **Consistency**: the treatment is well defined, so Yᵢ = Yᵢ(Tᵢ).

Under these, the ATE is identified by averaging within-X comparisons over the distribution of X:

```text
E[Y(t)] = Σₓ E[Y | T=t, X=x] · P(X=x)        (the adjustment formula, or standardization)
```

### Causal graphs

A **causal DAG** (directed acyclic graph) has a node per variable and an arrow A → B when A is a direct cause of B. The kidney stone study:

```mermaid
graph LR
    Z[stone size] --> T[treatment]
    Z --> Y[success]
    T --> Y
```

Paths between T and Y carry association. The arrow T → Y carries the causal effect. The path T ← Z → Y is a **backdoor path**: it starts with an arrow *into* T and carries association that is not causal. Adjusting for Z (comparing within its levels) blocks it.

Three building blocks decide what blocks a path:

| structure | example | without conditioning | conditioning on the middle node |
| --- | --- | --- | --- |
| chain A → M → B | treatment → mediator → outcome | open | blocks the path |
| fork A ← C → B | confounder | open | blocks the path |
| collider A → K ← B | two causes of one effect | **blocked** | **opens** the path |

The collider row surprises people. Talent and good looks may be independent in the population, but among film stars (selected for having enough of talent plus looks) they become negatively related: knowing a star is not talented tells you she is probably good-looking. Conditioning on a collider, or on a descendant of one, creates association out of nothing. This is **collider bias** (also called selection bias or Berkson's paradox).

Pearl's **do-operator** names the quantity we want: P(Y | do(T = t)) is the distribution of Y if we *set* T to t for everyone, as opposed to P(Y | T = t), which looks at those who happened to have T = t.

**Backdoor criterion** ([Pearl 1995](#references)). A set of variables Z is a valid adjustment set for the effect of T on Y if

1. no variable in Z is a descendant of T, and
2. Z blocks every backdoor path between T and Y.

Then

```text
P(Y = y | do(T = t)) = Σ_z P(Y = y | T = t, Z = z) · P(Z = z)
```

which is the adjustment formula with the conditions spelled out. Condition 1 rules out adjusting for mediators (which removes part of the effect) and for descendants of colliders.

### Propensity scores

With many covariates X, stratifying on all of them is impossible. The **propensity score** e(x) = P(T = 1 | X = x) is a single number per unit, and Rosenbaum and Rubin showed that if adjusting for X removes confounding, adjusting for e(X) does too. One way to use it is **inverse probability weighting (IPW)**: weight each treated unit by 1/e(x) and each control by 1/(1 − e(x)). A treated unit that was unlikely to be treated stands in for the many similar units that were not. The weighted groups mimic a randomized trial:

```text
ATE_IPW = (1/n) Σ Tᵢ Yᵢ / e(xᵢ) − (1/n) Σ (1 − Tᵢ) Yᵢ / (1 − e(xᵢ))
```

In practice the propensity is estimated (often by logistic regression) and each sum is divided by its total weight (the "normalized" or Hájek form), which is more stable. Propensities near 0 or 1 produce huge weights: a positivity problem in disguise.

### Difference-in-differences

Sometimes the confounders are unmeasured but stable over time. A policy starts in one region (treated) and not in another (control). Measure both before and after:

```text
DiD = (Ȳ_treated,after − Ȳ_treated,before) − (Ȳ_control,after − Ȳ_control,before)
```

The first difference removes the treated region's fixed peculiarities; the second removes changes over time that affect everyone (season, economy). What is left is the effect, under the **parallel trends** assumption: without treatment, the treated region's outcome would have changed by the same amount as the control's. Card and Krueger's study of a 1992 minimum wage increase in New Jersey, with neighbouring Pennsylvania as control, is the classic application ([Card & Krueger 1994](#references)). The same estimate is the interaction coefficient in the regression Y = β₀ + β₁·treated + β₂·after + β₃·(treated × after) + ε.

## Build it

The functions live in [`src/causal_inference.py`](src/causal_inference.py).

### Step 1: Simpson's paradox and the backdoor adjustment

```python
import numpy as np
from causal_inference import backdoor_adjusted_rate

successes = {("A", "small"): 81, ("A", "large"): 192, ("B", "small"): 234, ("B", "large"): 55}
totals = {("A", "small"): 87, ("A", "large"): 263, ("B", "small"): 270, ("B", "large"): 80}

for t in "AB":
    crude = sum(successes[(t, z)] for z in ("small", "large")) / sum(totals[(t, z)] for z in ("small", "large"))
    print(f"{t}: crude P(success | T={t}) = {crude:.3f}, "
          f"adjusted P(success | do(T={t})) = {backdoor_adjusted_rate(successes, totals, t):.3f}")
```

Expected output:

```text
A: crude P(success | T=A) = 0.780, adjusted P(success | do(T=A)) = 0.833
B: crude P(success | T=B) = 0.826, adjusted P(success | do(T=B)) = 0.779
```

The adjustment weights each stratum by its share of *all* patients (357 small, 343 large), not by its share of each treatment group. If every patient got A, about 83% would succeed; if every patient got B, about 78%. This relies on the DAG above (stone size is the only confounder), which is a substantive assumption, not something the table proves.

### Step 2: a simulated world where we know the truth

Simulation lets us check estimators against a known answer. Severity X makes treatment more likely and outcomes worse; the true effect of treatment is +1.

```mermaid
graph LR
    X[severity] --> T[treatment]
    X --> Y[outcome]
    T -->|"+1"| Y
```

```python
from causal_inference import naive_difference, regression_adjusted_ate

def simulate(n, rng, randomized=False):
    x = rng.normal(size=n)
    p_treat = np.full(n, 0.5) if randomized else 1 / (1 + np.exp(-1.5 * x))
    t = rng.random(n) < p_treat
    y = 1.0 * t - 2.0 * x + rng.normal(size=n)
    return x, t, y

rng = np.random.default_rng(2)
x, t, y = simulate(20_000, rng)
print(f"observational, naive difference: {naive_difference(t, y):+.3f}")
print(f"observational, adjusted for X:   {regression_adjusted_ate(t, y, x):+.3f}")
xr, tr, yr = simulate(20_000, rng, randomized=True)
print(f"randomized,    naive difference: {naive_difference(tr, yr):+.3f}")
```

Expected output:

```text
observational, naive difference: -1.076
observational, adjusted for X:   +1.012
randomized,    naive difference: +0.945
```

The naive comparison says the treatment *hurts* (−1.08); the truth is +1. Sicker patients were treated more, and the selection bias (about −2) swamped the effect. Adjusting for the confounder, or randomizing, recovers it up to sampling noise (the randomized estimate has a standard error of about 0.03, so +0.945 is an ordinary draw).

### Step 3: propensity scores

```python
from causal_inference import fit_propensity, ipw_ate, stratified_ate

e = fit_propensity(x, t)
print(f"propensity range: {e.min():.3f} to {e.max():.3f}")
print(f"IPW (Horvitz-Thompson): {ipw_ate(t, y, e, normalized=False):+.3f}")
print(f"IPW (normalized):       {ipw_ate(t, y, e):+.3f}")

quintile = np.searchsorted(np.quantile(e, [0.2, 0.4, 0.6, 0.8]), e)
print(f"stratified on propensity quintiles: {stratified_ate(t, y, quintile):+.3f}")
```

Expected output:

```text
propensity range: 0.003 to 0.997
IPW (Horvitz-Thompson): +0.974
IPW (normalized):       +0.985
stratified on propensity quintiles: +0.776
```

Both IPW versions land near +1. Five coarse strata remove most of the bias but not all (+0.78): within each quintile, treated units are still somewhat sicker than controls. Finer strata, or combining strata with regression, would reduce the remainder. The extreme propensities (0.003, 0.997) mean a few units carry very large weights; with real data that is a warning sign worth inspecting.

### Step 4: reading a DAG with code

A subscription product. Does the premium plan increase spending?

```mermaid
graph LR
    I[income] --> P[premium]
    I --> S[spend]
    P --> E[engagement]
    E --> S
    P --> V[survey sent]
    S --> V
```

Income confounds. Engagement is a mediator (part of how premium works). "Survey sent" is a collider: the company surveys premium users and big spenders.

```python
import networkx as nx
from causal_inference import all_valid_backdoor_sets, backdoor_paths, is_valid_backdoor_set

G = nx.DiGraph([("income", "premium"), ("income", "spend"), ("premium", "engagement"),
                ("engagement", "spend"), ("premium", "survey"), ("spend", "survey")])
print("backdoor paths:", backdoor_paths(G, "premium", "spend"))
for Z in [set(), {"income"}, {"income", "engagement"}, {"income", "survey"}]:
    print(f"adjust for {sorted(Z)!s:<26} valid: {is_valid_backdoor_set(G, 'premium', 'spend', Z)}")
print("all valid sets:", all_valid_backdoor_sets(G, "premium", "spend"))
```

Expected output:

```text
backdoor paths: [['premium', 'income', 'spend']]
adjust for []                         valid: False
adjust for ['income']                 valid: True
adjust for ['engagement', 'income']   valid: False
adjust for ['income', 'survey']       valid: False
all valid sets: [{'income'}]
```

Only {income} works. Adding engagement blocks the very effect we want to measure; adding "survey sent" conditions on a collider and opens a new non-causal path. "Adjust for everything you have" is not a safe rule.

### Step 5: collider bias in numbers

```python
r = np.random.default_rng(1)
talent, looks = r.normal(size=100_000), r.normal(size=100_000)
famous = talent + looks > 2.0                         # selection on a common effect
print(f"corr(talent, looks), everyone:   {np.corrcoef(talent, looks)[0, 1]:+.3f}")
print(f"corr(talent, looks), famous only: {np.corrcoef(talent[famous], looks[famous])[0, 1]:+.3f}")
```

Expected output:

```text
corr(talent, looks), everyone:   +0.002
corr(talent, looks), famous only: -0.726
```

### Step 6: difference-in-differences

Weekly sales for 50 stores in a city that launched a loyalty programme and 50 in a city that did not, 10 weeks before and 10 after. The treated city has higher baseline sales (+5), everyone's sales rise after the launch date for seasonal reasons (+3), and the programme adds +2.

```python
from causal_inference import diff_in_diff

r = np.random.default_rng(2)
stores, weeks = 50, 10
def sales(base, n):
    return base + r.normal(0, 2, size=n)
treat_pre, treat_post = sales(25, stores * weeks), sales(25 + 3 + 2, stores * weeks)
ctrl_pre, ctrl_post = sales(20, stores * weeks), sales(20 + 3, stores * weeks)

print(f"after-period comparison, treated vs control: {treat_post.mean() - ctrl_post.mean():+.3f}")
print(f"before-after change in the treated city:     {treat_post.mean() - treat_pre.mean():+.3f}")
print(f"difference-in-differences:                   {diff_in_diff(treat_pre, treat_post, ctrl_pre, ctrl_post):+.3f}")
```

Expected output:

```text
after-period comparison, treated vs control: +7.105
before-after change in the treated city:     +5.124
difference-in-differences:                   +1.937
```

The cross-sectional comparison mixes in the +5 city difference; the before-after comparison mixes in the +3 season. DiD removes both, but only because we built parallel trends into the simulation. With real data, plot several pre-period weeks for both groups and check that they move together before trusting the estimate.

## Use it

statsmodels does regression adjustment and DiD with standard errors; scikit-learn fits propensity models; networkx checks d-separation.

```python
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression

obs = pd.DataFrame({"y": y, "t": t.astype(int), "x": x})
adj = smf.ols("y ~ t + x", data=obs).fit(cov_type="HC1")
print(f"regression adjustment: {adj.params['t']:.3f}, 95% CI [{adj.conf_int().loc['t', 0]:.3f}, {adj.conf_int().loc['t', 1]:.3f}]")

e_sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(x[:, None], t).predict_proba(x[:, None])[:, 1]
print("propensities match sklearn:", np.allclose(e_sk, e, atol=1e-6), f" IPW = {ipw_ate(t, y, e_sk):+.3f}")

n = stores * weeks
panel = pd.DataFrame({
    "sales": np.concatenate([treat_pre, treat_post, ctrl_pre, ctrl_post]),
    "treated": np.repeat([1, 1, 0, 0], n),
    "after": np.repeat([0, 1, 0, 1], n),
})
did = smf.ols("sales ~ treated * after", data=panel).fit(cov_type="HC1")
print(f"DiD interaction coefficient: {did.params['treated:after']:.3f} (se {did.bse['treated:after']:.3f})")

print("premium independent of spend given income, with premium's out-edges removed:",
      nx.is_d_separator(nx.DiGraph([("income", "premium"), ("income", "spend")]), {"premium"}, {"spend"}, {"income"}))
```

Expected output:

```text
regression adjustment: 1.012, 95% CI [0.980, 1.045]
propensities match sklearn: True  IPW = +0.985
DiD interaction coefficient: 1.937 (se 0.178)
premium independent of spend given income, with premium's out-edges removed: True
```

The DiD regression gives the same +1.937 as the hand computation, with a standard error. Treating every store-week as independent is optimistic here: in real panels, errors within a store are correlated, and standard practice is to cluster standard errors by store (`cov_type="cluster"`). Dedicated libraries such as DoWhy and EconML automate these steps; they are not in this book's requirements.

## Common mistakes

- **Adjusting for everything.** Adjusting for a mediator removes part of the effect; adjusting for a collider (or anything caused by the treatment) creates bias. Choose adjustment sets from a DAG, as in Step 4.
- **Assuming the measured covariates are all the confounders.** Regression adjustment, stratification and IPW all assume no unmeasured confounding. No amount of data checks it. Say it explicitly and, where possible, run a sensitivity analysis.
- **Ignoring positivity.** If some kinds of units never receive treatment, the data contain no information about their treated outcome. Extreme propensity scores flag this; trimming or restricting the population is more honest than enormous weights.
- **Reading regression coefficients causally because they are "controlled for".** A coefficient is causal only if its adjustment set is valid for *that* variable. In one regression, the coefficient on treatment may be causal and the coefficients on the covariates are usually not (the "Table 2 fallacy").
- **Trusting DiD without checking pre-trends.** Parallel trends is an assumption about the unobserved counterfactual. Check that the groups moved together before treatment, and be wary when treatment timing was chosen because of an expected change.

## Summary

- The ATE is E[Y(1) − Y(0)]; the naive treated-versus-untreated difference equals an effect plus selection bias. Randomization makes the bias zero.
- Simpson's paradox: aggregate and stratified comparisons can disagree; the causal structure, not the data, says which to use.
- In a DAG, forks and chains are blocked by conditioning on the middle node, colliders are opened by it. Backdoor criterion: Z contains no descendant of T and blocks all backdoor paths; then P(y | do(t)) = Σ_z P(y | t, z) P(z).
- Propensity score e(x) = P(T = 1 | x); IPW weights by 1/e and 1/(1 − e). Needs no unmeasured confounding and positivity.
- Difference-in-differences removes fixed group differences and common time trends, assuming parallel trends.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hernán, M. A., Robins, J. M. (2020). *Causal Inference: What If*. Chapman & Hall/CRC, Boca Raton. Part I (definitions, randomized experiments, exchangeability, positivity, consistency, graphical models, confounding and selection bias); Chapter 12 (IP weighting); Chapter 15 (propensity scores). Freely available from the authors' website.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*, 2nd ed. Cambridge University Press. https://doi.org/10.1017/CBO9780511803161
- Pearl, J. (1995). Causal diagrams for empirical research. *Biometrika*, 82(4), 669–688. https://doi.org/10.1093/biomet/82.4.669
- Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology*, 66(5), 688–701. https://doi.org/10.1037/h0037350
- Rosenbaum, P. R., Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika*, 70(1), 41–55. https://doi.org/10.1093/biomet/70.1.41
- Simpson, E. H. (1951). The interpretation of interaction in contingency tables. *Journal of the Royal Statistical Society, Series B*, 13(2), 238–241. https://doi.org/10.1111/j.2517-6161.1951.tb00088.x
- Charig, C. R., Webb, D. R., Payne, S. R., Wickham, J. E. A. (1986). Comparison of treatment of renal calculi by open surgery, percutaneous nephrolithotomy, and extracorporeal shockwave lithotripsy. *British Medical Journal*, 292(6524), 879–882. https://doi.org/10.1136/bmj.292.6524.879
- Card, D., Krueger, A. B. (1994). Minimum wages and employment: a case study of the fast-food industry in New Jersey and Pennsylvania. *American Economic Review*, 84(4), 772–793.
