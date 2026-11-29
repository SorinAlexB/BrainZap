# 5.3 Exploratory data analysis

> Track: **Core** · Time: ~75 min · Prerequisites: [5.1 pandas essentials](../01-pandas-essentials/README.md), [3.4 Expectation, variance, covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md). Helpful: [5.2 Data cleaning](../02-data-cleaning/README.md)
>
> You will be able to: summarize a column with robust and non-robust statistics and say when they disagree, measure linear and monotone association, read a contingency table without falling for Simpson's paradox, and run a repeatable first-look checklist on a new dataset.

**Origin.** John Tukey argued in 1962 that data analysis is a discipline of its own, not just a branch of mathematical statistics, and his 1977 book *Exploratory Data Analysis* introduced the box plot and the habit of looking before modeling ([Tukey 1977](#references)). Francis Anscombe's 1973 quartet showed that four datasets with the same summary statistics can look completely different ([Anscombe 1973](#references)).

## Why this matters

A model is only as good as your understanding of the table it learns from. Exploratory data analysis (EDA) is how you find out, before training, that a column is 40% missing, that a "numeric" feature is really a category code, that the target is heavily skewed, that two features are near-copies of each other, or that a column is suspiciously well correlated with the target because it was recorded after the outcome (leakage). Each of these changes what model you build. Finding them after a week of tuning is expensive; finding them in the first hour is EDA.

## Intuition

EDA asks a short list of questions, in order:

1. **What is a row?** One patient, one visit, one transaction? How many rows, how many columns?
2. **What is each column?** Numeric, categorical, date, free text, an ID? Is its type in the table the right one?
3. **What does each column look like alone?** Center, spread, shape (skewed? two peaks?), missing values, impossible values.
4. **How do columns relate?** To the target first, then to each other.
5. **What surprised you?** Write it down; each surprise is either a data bug or a modeling insight.

Our dataset is the diabetes data of [Efron et al. (2004)](#references), bundled with scikit-learn: 442 patients, ten baseline measurements (age, sex, body mass index, average blood pressure, six blood serum measurements `s1`..`s6`), and a target that measures disease progression one year later. We load the unscaled version so the numbers keep their real units.

A summary number compresses a whole column into one value, and different summaries keep different things. Five people earn 30, 32, 35, 38 and 400 thousand. The mean is 107: nobody earns anything like it. The median is 35: a typical person. Neither is wrong; they answer different questions ("total divided by people" and "the middle person"). When the two disagree strongly, the column is skewed or has outliers, and that disagreement is itself a finding.

## The idea, precisely

For data x₁, ..., xₙ:

**Location.**

```text
mean          x̄ = (1/n) Σ xᵢ
median        the middle value of the sorted data (average of the two middle values if n is even)
trimmed mean  the mean after dropping the k = ⌊αn⌋ smallest and k largest values, e.g. α = 0.1
```

The median and trimmed mean are **robust**: moving a few extreme values arbitrarily far barely changes them. The mean is not: one value can drag it anywhere.

**Spread.**

```text
sample variance   s² = Σ (xᵢ − x̄)² / (n − 1)
standard dev.     s = √s²
quantile q(p)     sort the data into x₍₀₎ ≤ ... ≤ x₍ₙ₋₁₎, set h = (n − 1)·p,
                  q(p) = x₍⌊h⌋₎ + (h − ⌊h⌋)·(x₍⌊h⌋+1₎ − x₍⌊h⌋₎)
IQR               q(0.75) − q(0.25)
MAD               median(|xᵢ − median(x)|)
```

Dividing by n − 1 instead of n makes s² an unbiased estimate of the population variance ([3.4](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)). There are several conventions for quantiles; the one above is NumPy's and pandas' default (method "linear", type 7 in [Hyndman and Fan 1996](#references)). Other tools may give slightly different quartiles on small samples.

**Shape.** The sample skewness is

```text
g₁ = m₃ / m₂^(3/2),   where m_k = (1/n) Σ (xᵢ − x̄)^k
```

g₁ > 0 means a long right tail (usually with mean > median, typical of incomes, counts, waiting times); g₁ < 0 a long left tail; |g₁| < 0.5 is roughly symmetric.

**Association between two numeric columns.**

```text
Pearson    r = Σ (xᵢ − x̄)(yᵢ − ȳ) / √( Σ (xᵢ − x̄)² · Σ (yᵢ − ȳ)² )
Spearman   ρ = Pearson r computed on the ranks of x and of y (ties get the average rank)
```

r measures how well a straight line fits, from −1 to 1. ρ measures how well *any increasing (or decreasing) function* fits, so it is unchanged by monotone transforms such as log and is robust to outliers. Neither measures dependence in general: for y = x² with x symmetric around 0, r = 0 although y is a function of x. A correlation also says nothing about cause.

**Association with a categorical column.** Compare the distribution of the numeric column within each category (`groupby` then `describe`, or side-by-side box plots). For two categorical columns, use a **contingency table** of counts, then row or column proportions.

**Simpson's paradox.** A relationship that holds in every subgroup can reverse when the subgroups are pooled, if a third variable is related to both group membership and outcome. We will see one with real numbers below.

## Build it

The functions live in [`src/eda_stats.py`](src/eda_stats.py). They work on plain Python lists.

### Step 1: location and spread

```python
from eda_stats import iqr, mad, mean, median, quantile, skewness, std, trimmed_mean

incomes = [30, 32, 35, 38, 400]
print(f"mean {mean(incomes):.1f}, median {median(incomes):.1f}, 20% trimmed mean {trimmed_mean(incomes, 0.2):.1f}")
print(f"std {std(incomes):.1f}, IQR {iqr(incomes):.1f}, MAD {mad(incomes):.1f}")
print(f"q(0.25) = {quantile(incomes, 0.25)}, q(0.9) = {quantile(incomes, 0.9):.1f}, skew {skewness(incomes):.2f}")
```

Expected output:

```text
mean 107.0, median 35.0, 20% trimmed mean 35.0
std 163.8, IQR 6.0, MAD 3.0
q(0.25) = 32.0, q(0.9) = 255.2, skew 1.50
```

Work one quantile by hand. For p = 0.9 and n = 5, h = 4 × 0.9 = 3.6, so q = x₍₃₎ + 0.6·(x₍₄₎ − x₍₃₎) = 38 + 0.6 × 362 = 255.2. The 400 dominates the mean and the standard deviation; the median, trimmed mean, IQR and MAD ignore it.

### Step 2: describe a real column

```python
from sklearn.datasets import load_diabetes
from eda_stats import describe

df = load_diabetes(as_frame=True, scaled=False).frame
print(df.shape)
for col in ["age", "bmi", "s3", "target"]:
    d = describe(df[col].tolist())
    print(f"{col:6s} " + "  ".join(f"{k} {v:.2f}" if k != "n" else f"n {v}" for k, v in d.items()))
```

Expected output:

```text
(442, 11)
age    n 442  mean 48.52  std 13.11  min 19.00  q1 38.25  median 50.00  q3 59.00  max 79.00  skew -0.23
bmi    n 442  mean 26.38  std 4.42  min 18.00  q1 23.20  median 25.70  q3 29.27  max 42.20  skew 0.60
s3     n 442  mean 49.79  std 12.93  min 22.00  q1 40.25  median 48.00  q3 57.75  max 99.00  skew 0.80
target n 442  mean 152.13  std 77.09  min 25.00  q1 87.00  median 140.50  q3 211.50  max 346.00  skew 0.44
```

Read each line as a sentence. Age runs 19 to 79 with the median a little above the mean (slight left skew). BMI and the target are right-skewed: the mean exceeds the median, and the maximum is far above the third quartile. `s3` (HDL cholesterol) has the longest right tail. A right-skewed target is a hint to try modeling log(target) or to use a loss that is less sensitive to large values.

### Step 3: correlation, linear and monotone

```python
from eda_stats import pearson, spearman, rank

print(rank([10, 20, 20, 5]))
x = [float(v) for v in range(-5, 6)]
print("y = x^2:     r =", round(pearson(x, [v * v for v in x]), 3))
pos = [float(v) for v in range(1, 11)]
print("y = exp(x):  r =", round(pearson(pos, [2.718281828 ** v for v in pos]), 3),
      " rho =", round(spearman(pos, [2.718281828 ** v for v in pos]), 3))

y = df["target"].tolist()
for col in ["bmi", "s5", "bp", "s3", "sex"]:
    print(f"{col:4s} r = {pearson(df[col].tolist(), y):+.3f}   rho = {spearman(df[col].tolist(), y):+.3f}")
```

Expected output:

```text
[2.0, 3.5, 3.5, 1.0]
y = x^2:     r = 0.0
y = exp(x):  r = 0.717  rho = 1.0
bmi  r = +0.586   rho = +0.561
s5   r = +0.566   rho = +0.589
bp   r = +0.441   rho = +0.416
s3   r = -0.395   rho = -0.410
sex  r = +0.043   rho = +0.037
```

`rank` gave the two 20s the average of ranks 3 and 4. The parabola has r = 0 although y is a function of x. The exponential is perfectly monotone, so ρ = 1, but far from a straight line, so r is smaller. On the diabetes data, BMI and `s5` are the strongest single predictors of progression; `s3` (HDL, often called "good" cholesterol) is negatively associated; sex alone says almost nothing.

### Step 4: Anscombe's quartet

```python
from eda_stats import ANSCOMBE

sets = {"I": ("x123", "y1"), "II": ("x123", "y2"), "III": ("x123", "y3"), "IV": ("x4", "y4")}
for name, (xs, ys) in sets.items():
    x, y = ANSCOMBE[xs], ANSCOMBE[ys]
    slope = pearson(x, y) * std(y) / std(x)
    print(f"{name:3s} mean x {mean(x):.2f}  mean y {mean(y):.2f}  var y {std(y)**2:.2f}"
          f"  r {pearson(x, y):.3f}  line y = {mean(y) - slope * mean(x):.2f} + {slope:.3f} x")
```

Expected output:

```text
I   mean x 9.00  mean y 7.50  var y 4.13  r 0.816  line y = 3.00 + 0.500 x
II  mean x 9.00  mean y 7.50  var y 4.13  r 0.816  line y = 3.00 + 0.500 x
III mean x 9.00  mean y 7.50  var y 4.12  r 0.816  line y = 3.00 + 0.500 x
IV  mean x 9.00  mean y 7.50  var y 4.12  r 0.817  line y = 3.00 + 0.500 x
```

The four datasets agree on every number printed, to within 0.01, including the least-squares line (slope = r·s_y/s_x, which you will derive in [6.2 Linear regression](../../06-classical-ml/02-linear-regression/README.md)). Their scatter plots, which the plotting code in "Use it" draws, are entirely different: I is a noisy line, II a smooth curve, III a perfect line with one outlier, and IV a vertical stack of points plus one far point that alone creates the correlation. Summaries are a compression; always plot.

### Step 5: Simpson's paradox in a contingency table

A 1986 study compared two treatments for kidney stones ([Charig et al. 1986](#references)): open surgery (A) and a less invasive procedure, percutaneous nephrolithotomy (B). Success counts by stone size:

```python
import pandas as pd

stones = pd.DataFrame({
    "treatment": ["A", "A", "B", "B"],
    "size": ["small", "large", "small", "large"],
    "success": [81, 192, 234, 55],
    "patients": [87, 263, 270, 80],
})
by_size = stones.pivot_table(index="size", columns="treatment", values=["success", "patients"], aggfunc="sum")
rate_by_size = (by_size["success"] / by_size["patients"]).round(3)
overall = stones.groupby("treatment")[["success", "patients"]].sum()
print(rate_by_size)
print((overall["success"] / overall["patients"]).round(3).to_dict())
print(stones.assign(share=lambda d: d["patients"] / d.groupby("treatment")["patients"].transform("sum"))
      .pivot_table(index="size", columns="treatment", values="share").round(2))
```

Expected output:

```text
treatment      A      B
size                   
large      0.730  0.688
small      0.931  0.867
{'A': 0.78, 'B': 0.826}
treatment     A     B
size                 
large      0.75  0.23
small      0.25  0.77
```

A wins for small stones (93% against 87%) and for large stones (73% against 69%), yet B wins overall (83% against 78%). The last table shows why: 75% of A's patients had large stones, which are harder to treat, against 23% of B's. Stone size affected both which treatment a patient got and how likely success was. Pooling mixed a treatment comparison with a difficulty comparison. Which table is "right" depends on the causal question ([3.15 Causal inference](../../03-probability-and-statistics/15-causal-inference/README.md)); here, comparing within size is the fair comparison.

## Use it

### pandas summaries

```python
summary = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
summary["skew"] = df.skew()
print(summary.loc[["age", "bmi", "s3", "target"]].round(3))

ours = describe(df["bmi"].tolist())
print(abs(ours["q1"] - df["bmi"].quantile(0.25)) < 1e-12, abs(ours["std"] - df["bmi"].std()) < 1e-12)
```

Expected output:

```text
           mean     std   min    25%    50%      75%    max   skew
age      48.518  13.109  19.0  38.25   50.0   59.000   79.0 -0.231
bmi      26.376   4.418  18.0  23.20   25.7   29.275   42.2  0.598
s3       49.788  12.934  22.0  40.25   48.0   57.750   99.0  0.799
target  152.133  77.093  25.0  87.00  140.5  211.500  346.0  0.441
True True
```

`df.describe()` is Step 2 for every column at once. pandas' `skew()` is the *adjusted* sample skewness G₁ = g₁·√(n(n−1))/(n−2), a small-sample correction, so it differs slightly from our g₁ (and equals `scipy.stats.skew(x, bias=False)`); for n = 442 the factor is 1.003, so the two agree to two decimals here.

### Correlations and the full checklist

```python
corr = df.corr(method="pearson")["target"].drop("target").sort_values()
rank_corr = df.corr(method="spearman")["target"].drop("target")
print(pd.DataFrame({"pearson": corr, "spearman": rank_corr[corr.index]}).round(3).T)

pairs = df.drop(columns="target").corr().abs().stack()
pairs = pairs[pairs.index.get_level_values(0) < pairs.index.get_level_values(1)]
print(pairs.sort_values(ascending=False).head(3).round(3))

checklist = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "distinct": df.nunique()})
print(checklist.T.to_string())
```

Expected output:

```text
             s3    sex     s2    age     s1     s6     s4     bp     s5    bmi
pearson  -0.395  0.043  0.174  0.188  0.212  0.382  0.430  0.441  0.566  0.586
spearman -0.410  0.037  0.196  0.198  0.232  0.351  0.449  0.416  0.589  0.561
s1  s2    0.897
s3  s4    0.738
s2  s4    0.660
dtype: float64
              age      sex      bmi       bp       s1       s2       s3       s4       s5       s6   target
dtype     float64  float64  float64  float64  float64  float64  float64  float64  float64  float64  float64
missing         0        0        0        0        0        0        0        0        0        0        0
distinct       58        2      163      100      141      302       63       66      184       56      214
```

Three findings worth writing down. First, `s1` (total cholesterol) and `s2` (LDL) correlate at 0.9: they carry nearly the same information, which matters for linear models ([6.4 Regularization](../../06-classical-ml/04-regularization/README.md)) and for reading feature importances. Second, `sex` has two distinct values: it is a category stored as a float, not a measurement. Third, `s4` has only 66 distinct values among 442 rows. It is a ratio (total cholesterol / HDL), yet 86% of its values are whole numbers: it was rounded for most patients and not for others, a recording inconsistency that makes its plots look like stacked stripes.

### Look at the pictures

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
axes[0].hist(df["target"], bins=20, color="#4c72b0", edgecolor="white")
axes[0].set(title="Target: right-skewed", xlabel="progression after one year", ylabel="patients")
axes[1].boxplot([df.loc[df["sex"] == s, "bmi"] for s in (1.0, 2.0)])
axes[1].set_xticks([1, 2], ["sex = 1", "sex = 2"])
axes[1].set(title="BMI by sex", ylabel="BMI")
axes[2].scatter(df["bmi"], df["target"], s=8, alpha=0.5)
axes[2].set(title=f"r = {df['bmi'].corr(df['target']):.2f}", xlabel="BMI", ylabel="progression")
fig.tight_layout()

fig2, axs = plt.subplots(1, 4, figsize=(12, 3), sharex=True, sharey=True)
for ax, (name, (xs, ys)) in zip(axs, sets.items()):
    ax.scatter(ANSCOMBE[xs], ANSCOMBE[ys])
    ax.set_title(f"Anscombe {name}")
fig2.tight_layout()
plt.show()
```

The box plot shows the median (line), the quartiles (box), whiskers reaching to the furthest points within 1.5 × IQR of the box (Tukey's fences from [5.2](../02-data-cleaning/README.md)), and the points beyond them drawn one by one. [5.4 Visualization that tells the truth](../04-visualization/README.md) covers how to choose and draw such charts honestly.

## Common mistakes

- **Trusting the mean of a skewed column.** Always print the median beside it. A large gap is a finding.
- **Reading r = 0 as "unrelated".** Pearson's r misses curved and non-monotone relationships. Plot, and also compute Spearman's ρ.
- **Treating codes as numbers.** `sex` here, ZIP codes, product IDs: computing their mean or correlation is meaningless. Count distinct values to catch them.
- **Pooling groups blindly.** Before comparing rates across a pooled table, check whether a third variable (stone size, region, device, time) differs across the groups.
- **Exploring the test set.** Do your EDA on the training split. Decisions taken after staring at test data (which features to keep, which outliers to drop) leak information and make the final test score optimistic.

## Summary

- EDA answers: what a row is, what each column is, how each column looks alone, how columns relate, and what surprised you.
- Mean and standard deviation are pulled by extremes; median, trimmed mean, IQR and MAD are robust. Their disagreement signals skew or outliers.
- Pearson's r measures linear fit; Spearman's ρ measures monotone fit on ranks; neither detects every dependence, and neither implies cause.
- Anscombe's quartet: identical summary statistics, completely different data. Plot.
- Simpson's paradox: a comparison can reverse when groups are pooled if a third variable drives both group and outcome.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
- Tukey, J. W. (1962). The future of data analysis. *The Annals of Mathematical Statistics*, 33(1), 1–67. https://doi.org/10.1214/aoms/1177704711
- Anscombe, F. J. (1973). Graphs in statistical analysis. *The American Statistician*, 27(1), 17–21. https://doi.org/10.1080/00031305.1973.10478966
- Charig, C. R., Webb, D. R., Payne, S. R., Wickham, J. E. (1986). Comparison of treatment of renal calculi by open surgery, percutaneous nephrolithotomy, and extracorporeal shockwave lithotripsy. *British Medical Journal*, 292(6524), 879–882. https://doi.org/10.1136/bmj.292.6524.879
- Efron, B., Hastie, T., Johnstone, I., Tibshirani, R. (2004). Least angle regression. *The Annals of Statistics*, 32(2), 407–499. https://doi.org/10.1214/009053604000000067
- Hyndman, R. J., Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365. https://doi.org/10.1080/00031305.1996.10473566
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*. O'Reilly. Chapter 1, "Exploratory Data Analysis".
