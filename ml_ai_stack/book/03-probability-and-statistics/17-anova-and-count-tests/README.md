# 3.17 Comparing many groups: ANOVA, chi-square by simulation, and Fisher's exact test

> Track: **Deep** · Time: ~85 min · Prerequisites: [3.11 Hypothesis testing and p-values](../11-hypothesis-testing/README.md), [3.12 Statistical inference for regression](../12-regression-inference/README.md)
>
> You will be able to: test whether several group means differ with one-way and two-way ANOVA (from the sum-of-squares decomposition, by permutation, and as a regression), read a chi-square test through its Pearson residuals, run it by resampling, and compute Fisher's exact test from the hypergeometric distribution.

**Origin.** Ronald Fisher introduced the analysis of variance in 1918 and 1921 while analysing crop experiments at Rothamsted, and set out the F-test in *Statistical Methods for Research Workers* (1925). He described the exact test for a 2 × 2 table in *The Design of Experiments* (1935) with a lady who claimed to taste whether milk or tea was poured first. Karl Pearson's chi-square test for counts dates from 1900 ([Fisher 1925](#references), [Fisher 1935](#references), [Pearson 1900](#references)).

## Why this matters

[3.11](../11-hypothesis-testing/README.md) compared two groups. Real questions have more: four landing pages, five model variants, three fertilizers on two soils. Running a t-test on every pair multiplies the false-positive rate, and many of the questions are about counts (which headline gets clicked) where the t-test does not apply at all. This chapter gives the standard tools: the F-test that asks "do any of the group means differ?", the two-factor version that also asks whether the factors interact, the chi-square test of counts with a diagnostic for which cells drive the result, and Fisher's exact test for when the counts are too small for the chi-square approximation. Each has a resampling version that needs no distribution tables.

## Intuition

Four web pages are shown to ten visitors each and we record the time they stay. The group means differ a little. Is that more than chance? Compare two kinds of spread. *Within* a page, visitors vary a lot for reasons unrelated to the page. *Between* pages, the four group means vary because of that same individual variation, plus the page effect if there is one. If the pages made no difference, the spread of the group means should be about what the within-page spread predicts. ANOVA divides the two and calls the ratio F. A large F says the group means are further apart than the noise explains.

The same idea runs through the rest of the chapter: compute a statistic that measures how far the data are from "no effect", then judge it against what shuffling the data under "no effect" produces. For counts, the statistic adds up the squared difference between observed and expected counts. For tiny counts, shuffling can be replaced by listing every table that has the same margins.

## The idea, precisely

### One-way ANOVA

There are k groups. Group j has n_j observations y_ij, with n = Σ n_j in total. Let ȳ be the grand mean and ȳ_j the mean of group j. Each observation splits into three parts:

```text
y_ij  =  ȳ  +  (ȳ_j − ȳ)  +  (y_ij − ȳ_j)
        grand    group         residual
```

Square the deviation y_ij − ȳ = (ȳ_j − ȳ) + (y_ij − ȳ_j) and sum over all observations. The cross term is 2 Σ_j (ȳ_j − ȳ) Σ_i (y_ij − ȳ_j), and for every group the inner sum of deviations from the group's own mean is exactly zero. So

```text
SS_total = SS_between + SS_within
Σ (y_ij − ȳ)²   =   Σ_j n_j (ȳ_j − ȳ)²   +   Σ (y_ij − ȳ_j)²
```

Divide each sum of squares by its degrees of freedom to get a *mean square*: MS_between = SS_between/(k − 1) and MS_within = SS_within/(n − k). The ANOVA table lists them, and

```text
F = MS_between / MS_within
```

Under the null hypothesis that all group means are equal, MS_within and MS_between both estimate the noise variance σ². If the errors are normal with equal variances, F follows the **F distribution** with (k − 1, n − k) degrees of freedom, and the p-value is its upper tail. A large F means the group means are spread out more than noise predicts.

**The omnibus test versus pairwise tests.** With k groups there are C(k, 2) pairs. Four pages give 6 pairwise t-tests; if each has a 5% false-positive rate, the chance of at least one false alarm is about 1 − 0.95⁶ = 26% when nothing differs ([3.11](../11-hypothesis-testing/README.md) discusses multiple testing). ANOVA asks one question, *is there any difference?*, at the stated level. If it rejects, a **post-hoc** procedure such as Tukey's honest significant difference (`scipy.stats.tukey_hsd`) then says which pairs differ while controlling the error over the whole family.

**ANOVA is regression on dummies.** Give each group but one a 0/1 indicator column and regress y on them. The fitted values are the group means, so the residual sum of squares is SS_within, and the regression F-statistic of [3.12](../12-regression-inference/README.md) (testing that all slope coefficients are zero) is the ANOVA F. With k = 2 groups, F equals the square of the pooled-variance t statistic.

**Permutation ANOVA.** The F distribution needs normal errors. Without that assumption: pool all n values, shuffle them, deal them back into groups of the original sizes, and compute SS_between. Repeat B times. The p-value is the fraction of shuffles at least as extreme as the observed SS_between. Under the null, any assignment of values to groups is equally likely.

### Two-way ANOVA

Now two factors, A with a levels and B with b levels, and every combination (cell) observed m times (a *balanced* design). The model

```text
y = μ + α_i + β_j + (αβ)_ij + ε
```

has main effects for A and B and an *interaction*: the effect of A depends on the level of B. With cell means ȳ_ij, row means ȳ_i·, column means ȳ_·j and grand mean ȳ, the balanced decomposition is

```text
SS_A  = b m Σ_i (ȳ_i· − ȳ)²
SS_B  = a m Σ_j (ȳ_·j − ȳ)²
SS_AB = m Σ_ij (ȳ_ij − ȳ_i· − ȳ_·j + ȳ)²
SS_E  = Σ (y − ȳ_ij)²                       (within cells)
```

The four parts add up to SS_total. Each effect has an F = MS_effect / MS_E with degrees of freedom (a − 1), (b − 1) and (a − 1)(b − 1), and MS_E on ab(m − 1). In an **interaction plot** each line is the profile of cell means across the levels of B for one level of A: parallel lines mean no interaction. With unbalanced cells the sums of squares no longer separate cleanly, and software offers "Type I/II/III" variants. This chapter stays with the balanced case, where all agree. Two-way ANOVA is the first step toward regression with factors and their interactions ([3.12](../12-regression-inference/README.md), [5.5](../../05-data-science/05-feature-engineering/README.md)).

### Counts: chi-square and Pearson residuals

For a table of counts with r rows and c columns, independence of rows and columns predicts the expected count E_ij = (row total)(column total)/(grand total). The Pearson statistic is χ² = Σ (O_ij − E_ij)²/E_ij, and [3.11](../11-hypothesis-testing/README.md) gives its asymptotic χ² distribution with (r − 1)(c − 1) degrees of freedom. Each cell contributes the square of its **Pearson residual** (O − E)/√E, which is roughly a standard normal under independence, so a residual of 3 or more in size marks a cell that drives the result.

The **resampling** version needs no asymptotics. Write the table as one (row label, column label) pair per observation, shuffle the column labels (which keeps both sets of margins), rebuild the table, and recompute χ². The share of shuffles at least as large as the observed χ² is the p-value. The asymptotic distribution is a large-sample approximation and degrades when expected counts fall below about 5.

### Fisher's exact test

For a 2 × 2 table with cells a, b, c, d, fix the margins: row totals r₁ = a + b and r₂ = c + d, column total c₁ = a + c, and n = a + b + c + d. If rows and columns are independent, the count a is the number of "column-1 items" that land in row 1 when c₁ items are drawn without replacement from n items of which r₁ belong to row 1. That is the hypergeometric distribution:

```text
P(table) = C(r₁, a) · C(r₂, c) / C(n, c₁)
```

The two-sided Fisher p-value adds up P over every table with the same margins that is no more probable than the observed one. It is exact for any counts, however small.

## Build it

The functions live in [`src/anova_counts.py`](src/anova_counts.py).

### Step 1: one-way ANOVA from the decomposition

Ten visitors saw each of four pages. We build the table by hand and check the identity.

```python
import numpy as np

from anova_counts import anova_oneway, perm_anova

rng = np.random.default_rng(3)
pages = {"A": rng.normal(160, 40, 10), "B": rng.normal(175, 40, 10),
         "C": rng.normal(172, 40, 10), "D": rng.normal(150, 40, 10)}
groups = list(pages.values())
for name, g in pages.items():
    print(f"page {name}: mean {g.mean():6.1f} s, sd {g.std(ddof=1):5.1f}")

t = anova_oneway(groups)
print(f"{'source':<8}{'df':>4}{'SS':>12}{'MS':>11}{'F':>8}{'p':>8}")
print(f"{'between':<8}{t['df_between']:>4}{t['ss_between']:12.1f}{t['ms_between']:11.1f}{t['F']:8.3f}{t['p']:8.4f}")
print(f"{'within':<8}{t['df_within']:>4}{t['ss_within']:12.1f}{t['ms_within']:11.1f}")
print("SS_total = SS_between + SS_within to 1e-9:", abs(t['ss_total'] - t['ss_between'] - t['ss_within']) < 1e-9)

obs, p_perm = perm_anova(groups, n_perm=5000, seed=0)
print(f"permutation ANOVA: SS_between = {obs:.1f}, p = {p_perm:.4f}   (F-distribution p = {t['p']:.4f})")
print("pairwise t-tests needed:", len(groups) * (len(groups) - 1) // 2, "; chance of a false alarm if all 6 are tested at 5%:", round(1 - 0.95 ** 6, 3))
```

Expected output:

```text
page A: mean  155.5 s, sd  69.6
page B: mean  168.9 s, sd  23.0
page C: mean  189.6 s, sd  33.3
page D: mean  136.4 s, sd  50.0
source    df          SS         MS       F       p
between    3     15017.5     5005.8   2.231  0.1013
within    36     80781.2     2243.9
SS_total = SS_between + SS_within to 1e-9: True
permutation ANOVA: SS_between = 15017.5, p = 0.0956   (F-distribution p = 0.1013)
pairwise t-tests needed: 6 ; chance of a false alarm if all 6 are tested at 5%: 0.265
```

The identity holds to rounding error (the check prints True), and the permutation p-value is close to the F-distribution one, because these data really are normal with equal variances.

### Step 2: ANOVA is a regression, and Tukey's follow-up

```python
import pandas as pd
import statsmodels.api as sm
from scipy import stats

labels = np.repeat(list(pages), 10)
dummies = pd.get_dummies(labels, drop_first=True).astype(float)
reg = sm.OLS(np.concatenate(groups), sm.add_constant(dummies)).fit()
print(f"regression F = {reg.fvalue:.4f}   ANOVA F = {t['F']:.4f}")

two = anova_oneway(groups[:2])
tt = stats.ttest_ind(groups[0], groups[1], equal_var=True)
print(f"two groups: F = {two['F']:.4f}, t^2 = {tt.statistic ** 2:.4f}")

tk = stats.tukey_hsd(*groups)
print("Tukey HSD p-values (rows and columns A to D):")
print(np.round(tk.pvalue, 3))
```

Expected output:

```text
regression F = 2.2308   ANOVA F = 2.2308
two groups: F = 0.3354, t^2 = 0.3354
Tukey HSD p-values (rows and columns A to D):
[[1.    0.92  0.387 0.805]
 [0.92  1.    0.765 0.429]
 [0.387 0.765 1.    0.076]
 [0.805 0.429 0.076 1.   ]]
```

The regression's coefficients are the differences between each page and page A, its intercept is A's mean, and its overall F-test is the ANOVA test. Tukey's matrix adjusts for the six comparisons at once, so its p-values are larger than six separate t-tests would give.

### Step 3: two-way ANOVA with an interaction

A balanced design: three fertilizers (A) on two soils (B), twenty plots per cell. Fertilizer 3 only helps on the second soil, which is an interaction.

```python
from anova_counts import anova_twoway_balanced, cell_means

rng2 = np.random.default_rng(5)
fert = np.repeat(["f1", "f2", "f3"], 40)
soil = np.tile(np.repeat(["clay", "sand"], 20), 3)
yield_ = (rng2.normal(50, 4, 120) + 3 * (fert == "f2") + 2 * (soil == "sand")
          + 6 * ((fert == "f3") & (soil == "sand")))
tab2 = anova_twoway_balanced(yield_, fert, soil)
print(f"{'source':<10}{'df':>4}{'SS':>10}{'MS':>9}{'F':>8}{'p':>9}")
for name in ("A", "B", "A:B"):
    ss, df, ms, F, p = tab2[name]
    print(f"{name:<10}{df:>4}{ss:10.1f}{ms:9.1f}{F:8.2f}{p:9.2e}")
ss, df, ms = tab2["Residual"]
print(f"{'Residual':<10}{df:>4}{ss:10.1f}{ms:9.1f}")
print("cell means (rows f1 f2 f3; columns clay, sand):")
print(np.round(cell_means(yield_, fert, soil), 2))
```

Expected output:

```text
source      df        SS       MS       F        p
A            2     405.0    202.5   16.13 6.76e-07
B            1     541.0    541.0   43.10 1.60e-09
A:B          2     480.6    240.3   19.14 6.78e-08
Residual   114    1430.9     12.6
cell means (rows f1 f2 f3; columns clay, sand):
[[49.23 50.2 ]
 [53.   54.88]
 [48.21 58.1 ]]
```

The interaction row is significant: the sand-minus-clay gap is not the same for every fertilizer, so "the effect of fertilizer" has no single answer. In an interaction plot the f3 line would climb steeply from clay to sand while the others stay nearly flat. The plot itself:

```python
# no-run
import matplotlib.pyplot as plt
means = cell_means(yield_, fert, soil)
for row, label in zip(means, ["f1", "f2", "f3"]):
    plt.plot(["clay", "sand"], row, marker="o", label=label)
plt.ylabel("mean yield"); plt.legend(); plt.show()
```

### Step 4: chi-square by resampling, with Pearson residuals

Three headlines were shown to different visitors, and we count clicks.

```python
from anova_counts import chi2_statistic, expected_counts, pearson_residuals, perm_chi2

clicks = np.array([[34, 966],     # headline 1: clicked, not clicked
                   [52, 948],     # headline 2
                   [27, 973]])    # headline 3
print("expected counts:\n", np.round(expected_counts(clicks), 1))
res_p = pearson_residuals(clicks)
print("Pearson residuals:\n", np.round(res_p, 2))
print(f"sum of squared residuals = chi-square = {(res_p ** 2).sum():.4f} = {chi2_statistic(clicks):.4f}")
stat, p_sim = perm_chi2(clicks, n_perm=5000, seed=0)
print(f"asymptotic p = {stats.chi2.sf(stat, 2):.4f}   resampled p = {p_sim:.4f}")
```

Expected output:

```text
expected counts:
 [[ 37.7 962.3]
 [ 37.7 962.3]
 [ 37.7 962.3]]
Pearson residuals:
 [[-0.6   0.12]
 [ 2.34 -0.46]
 [-1.74  0.34]]
sum of squared residuals = chi-square = 9.1775 = 9.1775
asymptotic p = 0.0102   resampled p = 0.0100
```

The large residuals sit in the headline 2 and headline 3 rows (more clicks than expected for 2, fewer for 3). The two p-values agree because every expected count is large. When counts are small they diverge:

```python
sparse = np.array([[1, 9],
                   [6, 4]])
print("expected counts:\n", np.round(expected_counts(sparse), 2))
p_asym = stats.chi2.sf(chi2_statistic(sparse), 1)
print(f"asymptotic p = {p_asym:.4f},  resampled p = {perm_chi2(sparse, 20_000, seed=0)[1]:.4f},  Fisher exact p = {stats.fisher_exact(sparse)[1]:.4f}")
```

Expected output:

```text
expected counts:
 [[3.5 6.5]
 [3.5 6.5]]
asymptotic p = 0.0191,  resampled p = 0.0581,  Fisher exact p = 0.0573
```

The asymptotic p falls below 0.05 while the exact and resampled p-values sit just above it. The approximation is too eager here, and the resampled version follows the exact answer.

### Step 5: Fisher's exact test from the hypergeometric

```python
from anova_counts import fisher_exact_2x2, hypergeom_table_prob

tea = [[7, 1], [2, 6]]            # 8 cups of each kind, a guesser gets 13 of 16 right
r1, r2, c1 = 8, 8, 9
print("tables with the same margins and their probabilities:")
for a in range(max(0, c1 - r2), min(r1, c1) + 1):
    print(f"  a = {a}: P = {hypergeom_table_prob(a, r1 - a, c1 - a, r2 - (c1 - a)):.4f}")
print(f"two-sided p (sum of tables no more likely than the observed): {fisher_exact_2x2(tea):.4f}")
print(f"scipy.stats.fisher_exact: {stats.fisher_exact(tea)[1]:.4f}")
for tbl in ([[3, 9], [10, 2]], [[1, 1], [0, 5]], [[20, 15], [10, 35]]):
    print(tbl, round(fisher_exact_2x2(tbl), 6), round(stats.fisher_exact(tbl)[1], 6))
```

Expected output:

```text
tables with the same margins and their probabilities:
  a = 1: P = 0.0007
  a = 2: P = 0.0196
  a = 3: P = 0.1371
  a = 4: P = 0.3427
  a = 5: P = 0.3427
  a = 6: P = 0.1371
  a = 7: P = 0.0196
  a = 8: P = 0.0007
two-sided p (sum of tables no more likely than the observed): 0.0406
scipy.stats.fisher_exact: 0.0406
[[3, 9], [10, 2]] 0.012278 0.012278
[[1, 1], [0, 5]] 0.285714 0.285714
[[20, 15], [10, 35]] 0.002262 0.002262
```

The probabilities of the eight possible tables sum to 1. The observed table (a = 7) has probability 0.0196; adding every table no more likely than it (a = 8, and a = 2 and 1 on the other side) gives the exact p of about 0.04.

### Step 6: two practical uses

**Goodness of fit to a uniform distribution.** Digits in the middle of a genuine measurement, such as an invoice amount in cents, are close to uniform on 0 to 9 because nobody controls them. People who fabricate numbers tend to favour some digits. A chi-square goodness-of-fit test on the counts of interior digits is a cheap fraud screen.

```python
from anova_counts import digit_counts, interior_digits

rng3 = np.random.default_rng(0)
honest = rng3.integers(10_000, 1_000_000, 2_000)
biased_p = np.array([.02, .02, .15, .15, .15, .02, .15, .15, .15, .04])
made_up = np.array([int("1" + "".join(str(d) for d in rng3.choice(10, 5, p=biased_p)) + "7") for _ in range(2_000)])
for name, vals in [("honest amounts", honest), ("made-up amounts", made_up)]:
    cnt = digit_counts(interior_digits(vals))
    gof = stats.chisquare(cnt)
    print(f"{name:<16} digit counts {cnt.tolist()}  chi-square = {gof.statistic:.1f}, p = {gof.pvalue:.3g}")
```

Expected output:

```text
honest amounts   digit counts [750, 757, 776, 791, 783, 802, 791, 794, 793, 791]  chi-square = 3.3, p = 0.951
made-up amounts  digit counts [183, 209, 1547, 1493, 1523, 174, 1478, 1502, 1475, 416]  chi-square = 3838.4, p = 0
```

**Chi-square as a feature filter.** For non-negative count features and a class label, the chi-square statistic of the (feature total by class) table scores how unevenly a feature's counts are spread over classes. `SelectKBest(chi2)` ranks features by it. It is a quick screen, not a model: it ignores interactions and redundancy.

```python
from sklearn.feature_selection import SelectKBest, chi2

rng4 = np.random.default_rng(0)
y4 = rng4.integers(0, 2, 500)
X4 = rng4.poisson(3, (500, 6)).astype(float)
X4[:, 4] = rng4.poisson(2 + 3 * y4)            # feature 4 carries the class signal
sel = SelectKBest(chi2, k=2).fit(X4, y4)
print("chi2 scores:", np.round(sel.scores_, 1).tolist())
print("selected columns:", np.flatnonzero(sel.get_support()).tolist(), " (column 4 is the informative one)")
```

Expected output:

```text
chi2 scores: [0.1, 2.2, 0.9, 1.9, 301.7, 0.2]
selected columns: [1, 4]  (column 4 is the informative one)
```

**Low-rate experiments.** When only a handful of conversions are expected per arm, the chi-square approximation is unreliable and Fisher's exact test (or a resampled version) is the safe choice. [5.6](../../05-data-science/06-experiments-and-ab-testing/README.md) uses this when sizing tests for rare events.

## Use it

The libraries have each of these tests. We check that ours agree.

```python
from statsmodels.formula.api import ols

df_use = pd.DataFrame({"y": np.concatenate(groups), "page": labels})
lm = sm.stats.anova_lm(ols("y ~ C(page)", df_use).fit())
fo = stats.f_oneway(*groups)
print(f"scipy f_oneway F, p: {fo.statistic:.4f} {fo.pvalue:.4f}")
print("statsmodels anova_lm F, p:", round(float(lm.loc["C(page)", "F"]), 4), round(float(lm.loc["C(page)", "PR(>F)"]), 4))

df2 = pd.DataFrame({"y": yield_, "a": fert, "b": soil})
lm2 = sm.stats.anova_lm(ols("y ~ C(a) * C(b)", df2).fit(), typ=2)
print("two-way SS, ours  :", [round(tab2[k][0], 3) for k in ("A", "B", "A:B")])
print("two-way SS, statsmodels:", np.round(lm2["sum_sq"].values[:3], 3).tolist())

chi = stats.chi2_contingency(clicks, correction=False)
print(f"chi2_contingency: chi2 = {chi.statistic:.4f}, dof = {chi.dof}, p = {chi.pvalue:.4f}")
print("chisquare on digits agrees with the manual statistic:",
      bool(np.isclose(stats.chisquare(cnt).statistic, ((cnt - cnt.mean()) ** 2 / cnt.mean()).sum())))
```

Expected output:

```text
scipy f_oneway F, p: 2.2308 0.1013
statsmodels anova_lm F, p: 2.2308 0.1013
two-way SS, ours  : [405.005, 541.018, 480.587]
two-way SS, statsmodels: [405.005, 541.018, 480.587]
chi2_contingency: chi2 = 9.1775, dof = 2, p = 0.0102
chisquare on digits agrees with the manual statistic: True
```

## Common mistakes

- **Running every pairwise t-test.** The family-wise false-positive rate grows quickly with the number of pairs. Test overall with ANOVA, then use Tukey or another multiplicity-controlled follow-up.
- **Reading a significant F as "all groups differ".** It says at least one mean differs. It does not say which, nor by how much.
- **Interpreting main effects when an interaction is present.** If the lines in the interaction plot cross or fan out, "the effect of A" depends on B; report the effect separately for each level.
- **Using unbalanced two-way ANOVA with the balanced formulas.** The decomposition above needs equal cell counts. With unequal counts, fit the model with a regression package and state which type of sum of squares you report.
- **Trusting the chi-square approximation with small expected counts.** Check the expected counts first. If several fall below 5, use Fisher's exact test (2 × 2) or the resampled version.
- **Applying chi-square to percentages or to non-independent rows.** The test needs counts of independent observations; a table of means, or repeated measures on the same visitors, breaks it.

## Summary

- SS_total = SS_between + SS_within, because the deviations inside each group sum to zero. F = MS_between / MS_within follows an F(k − 1, n − k) distribution under normal errors and equal variances; the permutation version needs neither.
- One omnibus F-test avoids the multiplicity cost of C(k, 2) pairwise tests; follow a significant result with a family-wise procedure such as Tukey's HSD. ANOVA is regression on group dummies, and for two groups F = t².
- Two-way ANOVA splits variation into main effects A and B, an interaction A:B and residual; with an interaction, the effect of one factor depends on the other.
- Squared Pearson residuals (O − E)/√E sum to χ² and show which cells drive it. Resample by shuffling labels when expected counts are small.
- Fisher's exact test sums hypergeometric table probabilities, P = C(r₁, a) C(r₂, c)/C(n, c₁), over the tables no more likely than the observed one. Uniform-digit goodness of fit and `SelectKBest(chi2)` are quick practical uses of the same statistic.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Fisher, R. A. (1925). *Statistical Methods for Research Workers*. Oliver and Boyd, Edinburgh.
- Fisher, R. A. (1935). *The Design of Experiments*. Oliver and Boyd, Edinburgh.
- Pearson, K. (1900). On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling. *Philosophical Magazine*, 50(302), 157–175. https://doi.org/10.1080/14786440009463897
- Tukey, J. W. (1949). Comparing individual means in the analysis of variance. *Biometrics*, 5(2), 99–114. https://doi.org/10.2307/3001913
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 3, sections "ANOVA", "Two-Way ANOVA", "Chi-Square Test", "Fisher's Exact Test" and "Relevance for Data Science".
- SciPy documentation: `scipy.stats.f_oneway`, `tukey_hsd`, `chi2_contingency`, `fisher_exact`, `chisquare`. https://docs.scipy.org/doc/scipy/reference/stats.html
- statsmodels documentation: `statsmodels.stats.anova.anova_lm`. https://www.statsmodels.org/stable/anova.html
