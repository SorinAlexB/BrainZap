# 6.17 Anomaly detection

> Track: **Deep** · Time: ~85 min · Prerequisites: [6.6 Evaluation metrics](../06-evaluation-metrics/README.md), [6.8 k-nearest neighbors](../08-k-nearest-neighbors/README.md), [6.10 Decision trees](../10-decision-trees/README.md), [3.6 The multivariate Gaussian](../../03-probability-and-statistics/06-multivariate-gaussian/README.md)
>
> You will be able to: flag outliers with robust univariate and Mahalanobis scores, implement an isolation forest and the local outlier factor from scratch and match scikit-learn, explain the one-class SVM, and evaluate detectors on rare anomalies with precision-recall curves instead of accuracy.

**Origin.** Outlier rules are old statistics: Tukey's box-plot fences (1977) and Mahalanobis's distance (1936). Machine-learning detectors came later: Breunig, Kriegel, Ng and Sander introduced the local outlier factor in 2000, Schölkopf and colleagues the one-class SVM in 2001, and Liu, Ting and Zhou the isolation forest in 2008. Chandola, Banerjee and Kumar (2009) wrote the standard survey ([references](#references)).

## Why this matters

Fraud, a failing disk, an intrusion, a defective part, a corrupted row in a data pipeline: in each case the thing you want to find is rare, you have few or no labelled examples of it, and it may look like nothing you have seen. Ordinary classifiers need labelled positives and are judged by accuracy, which is useless here (a model that never flags anything is 99.9% accurate). Anomaly detection turns the problem around: describe what normal looks like, and score how far each point is from it. The methods differ in what "far" means, and each fails in a different, predictable way.

## Intuition

A point can be strange in three different ways:

- **Globally.** It is far from everything: a temperature reading of 400 °C in a room.
- **Locally.** It is unremarkable in absolute terms but isolated compared with its own neighbourhood: a 3-minute gap between orders is normal for a small shop and alarming for a busy one.
- **In combination.** Each feature is ordinary, but the pair is not: height 1.90 m and weight 45 kg.

Chandola et al. also distinguish **contextual** anomalies (normal in one context, odd in another: a heavy electricity load at noon versus at 3 am) and **collective** anomalies (a group of points that is odd together). This chapter scores individual points; contexts such as time are handled by feeding them as features or by the time-series methods of [6.19](../19-time-series-forecasting/README.md).

There are also three **settings**, depending on what labels you have:

| setting | training data | task |
| --- | --- | --- |
| unsupervised (outlier detection) | unlabelled, may contain anomalies | rank the training points themselves |
| semi-supervised (novelty detection) | assumed all normal | score new points |
| supervised | labelled normal and anomalous | an ordinary, very imbalanced classifier ([6.6](../06-evaluation-metrics/README.md)) |

The first two are this chapter's subject. Every detector below outputs a **score**, higher meaning more anomalous; turning it into a yes/no decision is a separate choice of threshold.

## The idea, precisely

### Univariate scores: z-score, MAD, IQR

The **z-score** of a value is z = |x − x̄| / s. A common rule flags |z| > 3. Its flaw is that x̄ and s are computed from the data that contain the outliers: a few large values inflate s and shrink every z, so the outliers hide each other (**masking**). The cure is statistics with a high **breakdown point**, the fraction of points that can be corrupted before the statistic can be moved arbitrarily far. The mean and std have breakdown point 0; the median and the median absolute deviation (MAD) have 50%:

```text
MAD = median_i |x_i − median(x)|          modified z-score  m_i = |x_i − median(x)| / (1.4826 · MAD)
```

The constant 1.4826 = 1/Φ⁻¹(3/4) makes the MAD equal the standard deviation when the data are normal, so m can be read like a z-score; Iglewicz and Hoaglin (1993) recommend flagging m > 3.5. Tukey's **fences** use quartiles: flag x below Q1 − 1.5·IQR or above Q3 + 1.5·IQR, where IQR = Q3 − Q1. For normal data the fences cover about 99.3% of the mass.

All three rules assume a roughly symmetric, unimodal distribution. For skewed data such as amounts or counts, transform first (usually a logarithm).

### Mahalanobis distance: the multivariate z-score

With mean μ and covariance matrix Σ, the squared Mahalanobis distance of x is

```text
d²(x) = (x − μ)ᵀ Σ⁻¹ (x − μ)
```

It rescales every direction by its spread and accounts for correlation, so a point that is ordinary in each coordinate but breaks the correlation structure gets a large d². If the data are p-dimensional Gaussian, d² follows a chi-square distribution with p degrees of freedom (with the true μ and Σ; with estimates from a large sample it is close) ([3.6](../../03-probability-and-statistics/06-multivariate-gaussian/README.md)), which gives a principled threshold, for example the 99th percentile of χ²_p. This is a **one-class** model: fit a single Gaussian to the normal data and score the distance from it. Like the z-score, μ and Σ are distorted by outliers in the training data; the minimum covariance determinant estimator (Rousseeuw 1984, `EllipticEnvelope` in scikit-learn) fits them on the most tightly packed subset instead. And a single Gaussian cannot describe data with several clusters or curved shapes.

### Isolation forest

Isolation forest rests on a different idea: anomalies are **few and different**, so a random partition separates them from the rest in fewer steps. An **isolation tree** is grown on a random subsample by repeatedly choosing a random feature and a random split value between that feature's minimum and maximum in the current node, until every point is alone (or a depth limit is reached). A point in a dense region needs many splits to be cut off from its neighbours; an isolated point is cut off after a few. The **path length** h(x) is the number of splits from the root to x's leaf. Averaged over many trees, E[h(x)] is short for anomalies.

To compare path lengths across subsample sizes ψ, normalize by the expected path length of an unsuccessful search in a binary search tree of ψ points:

```text
c(ψ) = 2 H(ψ − 1) − 2 (ψ − 1)/ψ,      H(i) ≈ ln i + 0.5772 (the harmonic number),   c(2) = 1, c(1) = 0
s(x, ψ) = 2^(−E[h(x)] / c(ψ))
```

When a branch is cut short by the depth limit with s points left, the path length is increased by c(s), the expected depth the tree would still need. The score s lies in (0, 1): s → 1 when E[h] → 0 (clearly anomalous), s = 0.5 when E[h] = c(ψ) (as deep as an average point), and s → 0 when E[h] → ψ − 1 (very normal). Two choices keep the method fast and effective: a small subsample (the paper uses ψ = 256) and a depth limit of ⌈log₂ ψ⌉, since we only care about the short paths. Training and scoring cost O(t ψ log ψ) and O(t log ψ) per point for t trees, independent of n.

### Local outlier factor

LOF handles the "locally strange" case by comparing a point's density with the density around its neighbours. For a point a and a number k:

```text
k-distance(a)     = distance from a to its k-th nearest neighbour
N_k(a)            = the k nearest neighbours of a
reach-dist_k(a,b) = max( k-distance(b), d(a, b) )
lrd(a)            = 1 / [ (1/k) Σ_{b ∈ N_k(a)} reach-dist_k(a, b) ]
LOF(a)            = (1/k) Σ_{b ∈ N_k(a)} lrd(b) / lrd(a)
```

The reachability distance replaces d(a, b) by at least b's k-distance, which smooths out statistical fluctuation in very close pairs. lrd(a), the local reachability density, is the inverse of the average reachability distance from a to its neighbours: small when a is far from them. LOF(a) is the average ratio of the neighbours' density to a's own. A value near 1 means a is as dense as its neighbours, whichever the absolute density; values clearly above 1 mean a sits in a sparser patch than its neighbours. That ratio is what lets LOF flag a point near a dense cluster that a global distance threshold would consider ordinary.

### One-class SVM

The one-class SVM (Schölkopf et al. 2001) finds a boundary around the normal data in a kernel feature space φ ([6.13](../13-support-vector-machines/README.md)). It separates the data from the origin with the largest margin:

```text
minimize   ½‖w‖² + (1/νn) Σ_i ξ_i − ρ      subject to   w · φ(x_i) ≥ ρ − ξ_i,  ξ_i ≥ 0
decision:  f(x) = w · φ(x) − ρ  (negative means outlier)
```

The parameter ν ∈ (0, 1] has a clean meaning: it is an **upper bound on the fraction of training points that are outliers** (ξ_i > 0) and a **lower bound on the fraction of support vectors**. With the RBF kernel k(x, x') = exp(−γ‖x − x'‖²), this is equivalent to fitting the smallest enclosing sphere in feature space, the support vector data description of Tax and Duin (2004). Because the RBF kernel is flexible, the boundary can follow several clusters or a curved shape, but γ and ν must be chosen well and there is no probability interpretation.

### Evaluation when anomalies are rare

Suppose 1 point in 1,000 is anomalous. **Accuracy** is 99.9% for a detector that flags nothing. **ROC-AUC** is the probability that a random anomaly outscores a random normal point; it does not depend on the class ratio, which hides a problem: with 1,000 normal points per anomaly, a false-positive rate of 1% still means 10 false alarms for every true anomaly caught. The **precision-recall curve** shows precision (the share of flags that are real) against recall (the share of anomalies found) and reflects that cost. Its summary, **average precision**,

```text
AP = Σ_n (R_n − R_{n−1}) P_n
```

sums precision P_n times the recall gain at each threshold n (the same quantity as the area under the PR curve with step interpolation). The AP of a random scorer equals the prevalence of anomalies, not 0.5, so compare it with that baseline. When an analyst can only review a fixed number of alerts, **precision@k** (the fraction of anomalies among the k highest-scoring points) is the metric closest to the job ([6.6](../06-evaluation-metrics/README.md)).

## Build it

The code is in [`src/anomaly_scratch.py`](src/anomaly_scratch.py): `zscore`, `robust_zscore`, `iqr_score`, `mahalanobis_scores`, `IsolationForest`, `LocalOutlierFactor`, and the evaluation functions `roc_auc`, `average_precision`, `precision_at_k`. Higher score always means more anomalous.

### Step 1: masking, and why robust statistics help

Eight sensor readings near 10 and two bad values, 25 and 30.

```python
import numpy as np
from anomaly_scratch import zscore, robust_zscore, iqr_score

x = np.array([9.8, 10.1, 10.0, 9.9, 10.2, 10.0, 10.1, 9.9, 25.0, 30.0])
print("mean {:.2f}, std {:.2f} | median {:.2f}, MAD {:.2f}".format(
    x.mean(), x.std(), np.median(x), np.median(np.abs(x - np.median(x)))))
print("z-score        :", zscore(x).round(2))
print("modified z     :", robust_zscore(x).round(1))
print("IQR fence score:", iqr_score(x).round(1))
print("flagged by |z| > 3  :", np.flatnonzero(zscore(x) > 3).tolist())
print("flagged by m > 3.5  :", np.flatnonzero(robust_zscore(x) > 3.5).tolist())
print("flagged by IQR fence:", np.flatnonzero(iqr_score(x) > 0).tolist())
```

Expected output:

```text
mean 13.50, std 7.09 | median 10.05, MAD 0.15
z-score        : [0.52 0.48 0.49 0.51 0.47 0.49 0.48 0.51 1.62 2.33]
modified z     : [ 1.1  0.2  0.2  0.7  0.7  0.2  0.2  0.7 67.2 89.7]
IQR fence score: [ 0.   0.   0.   0.   0.   0.   0.   0.  57.8 77.8]
flagged by |z| > 3  : []
flagged by m > 3.5  : [8, 9]
flagged by IQR fence: [8, 9]
```

The two bad values pull the mean from 10 to 13.5 and inflate the std to 7.1, so the largest z-score is only 2.3 and nothing is flagged: the outliers masked each other. The median and MAD barely move (10.05 and 0.15), so the modified z-scores of the bad values are about 67 and 90. Tukey's fences, which use quartiles, also catch both.

### Step 2: Mahalanobis distance and the chi-square threshold

```python
from scipy.stats import chi2
from anomaly_scratch import mahalanobis_scores

rng = np.random.default_rng(0)
cov = np.array([[1.0, 0.9], [0.9, 1.0]])
G = rng.multivariate_normal([0, 0], cov, size=5000)
p_odd = np.array([[1.5, -1.5]])        # each coordinate is ordinary, the pair is not
print("max |coordinate| of the odd point:", np.abs(p_odd).max(), "(typical coordinates have sd 1)")
d2 = mahalanobis_scores(np.vstack([G, p_odd]), G.mean(0), np.cov(G, rowvar=False))
print(f"squared Mahalanobis distance of the odd point: {d2[-1]:.1f}")
thr = chi2.ppf(0.99, df=2)
print(f"chi-square(2) 99% threshold {thr:.2f}; share of the Gaussian sample above it: {np.mean(d2[:-1] > thr):.4f}")
print("rank of the odd point among 5001:", int((d2 > d2[-1]).sum()) + 1)
```

Expected output:

```text
max |coordinate| of the odd point: 1.5 (typical coordinates have sd 1)
squared Mahalanobis distance of the odd point: 46.0
chi-square(2) 99% threshold 9.21; share of the Gaussian sample above it: 0.0078
rank of the odd point among 5001: 1
```

The odd point would pass any per-coordinate rule, since each coordinate is within 1.5 standard deviations. But the two variables have correlation 0.9, so (1.5, −1.5) points across the thin axis of the cloud. Close to the nominal 1% of the Gaussian sample exceeds the 99% chi-square threshold, as the theory says it should, and the odd point is the most extreme of all 5,001 points.

### Step 3: isolation forest

First the normalizer c(n), then a forest on two-dimensional data: a dense cluster, a sparse cluster, and 20 anomalies (10 ringing the dense cluster, 10 scattered). `make_two_density_data` generates it.

```python
from anomaly_scratch import IsolationForest, average_path_length, make_two_density_data

print("c(n) for n = 1, 2, 3, 256:", average_path_length(np.array([1, 2, 3, 256])).round(3).tolist())

X, y = make_two_density_data(seed=0)
print("data:", X.shape, "anomalies:", int(y.sum()))
forest = IsolationForest(n_trees=100, max_samples=256, seed=0).fit(X)
h = forest.mean_path_length(X)
s = forest.score_samples(X)
print(f"mean path length: normal {h[y == 0].mean():.2f}, anomalous {h[y == 1].mean():.2f}, c(256) = {average_path_length(256):.2f}")
print(f"score: normal {s[y == 0].mean():.3f}, anomalous {s[y == 1].mean():.3f}")
print("most anomalous 5 points (index, score):", [(int(i), round(float(s[i]), 3)) for i in np.argsort(-s)[:5]])
```

Expected output:

```text
c(n) for n = 1, 2, 3, 256: [0.0, 1.0, 1.207, 10.245]
data: (620, 2) anomalies: 20
mean path length: normal 12.07, anomalous 6.81, c(256) = 10.24
score: normal 0.446, anomalous 0.634
most anomalous 5 points (index, score): [(610, 0.772), (547, 0.73), (619, 0.727), (618, 0.721), (604, 0.676)]
```

Anomalies are isolated after fewer splits (a shorter mean path) and get scores above the normal points. Our tree and scikit-learn's draw different random splits, so the scores differ in detail; compare them in the next block.

### Step 4: local outlier factor, by hand and against scikit-learn

Four points of a unit square and one point E = (3, 0), with k = 2. By hand for E: its two nearest neighbours are B = (1, 0) at distance 2 and D = (1, 1) at distance √5 ≈ 2.236. B and D each have k-distance 1, so reach-dist(E, B) = max(1, 2) = 2 and reach-dist(E, D) = 2.236, giving lrd(E) = 1/((2 + 2.236)/2) = 0.472. Every square corner has lrd = 1. So LOF(E) = ((1 + 1)/2)/0.472 = 2.118, while each corner's LOF is 1.

```python
from sklearn.neighbors import LocalOutlierFactor as SkLOF
from anomaly_scratch import LocalOutlierFactor

P5 = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [3, 0]], dtype=float)
lof5 = LocalOutlierFactor(n_neighbors=2).fit(P5)
print("lrd:", lof5.lrd_.round(3).tolist())
print("LOF:", lof5.lof_.round(3).tolist(), "| by hand for E: (2 + 5 ** 0.5) / 2 =", round((2 + 5 ** 0.5) / 2, 3))

lof = LocalOutlierFactor(n_neighbors=20).fit(X)
sk_lof = SkLOF(n_neighbors=20).fit(X)
print("matches scikit-learn on the 620-point data:", bool(np.allclose(lof.lof_, -sk_lof.negative_outlier_factor_)))
```

Expected output:

```text
lrd: [1.0, 1.0, 1.0, 1.0, 0.472]
LOF: [1.0, 1.0, 1.0, 1.0, 2.118] | by hand for E: (2 + 5 ** 0.5) / 2 = 2.118
matches scikit-learn on the 620-point data: True
```

(scikit-learn stores the negative of the LOF in `negative_outlier_factor_` so that "larger is more normal" in all its detectors.)

### Step 5: which detector finds which anomaly?

On the two-density data the 10 anomalies that ring the dense cluster sit at a distance (about 3) that would be unremarkable inside the sparse cluster (sd 2). A global rule has trouble with them; LOF should not.

```python
from sklearn.neighbors import NearestNeighbors
from anomaly_scratch import average_precision, precision_at_k, precision_recall_points, roc_auc

def kth_neighbour_distance(X, k=20):
    return NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[0][:, -1]

scores = {
    "max |z| over features": np.abs((X - X.mean(0)) / X.std(0)).max(axis=1),
    "Mahalanobis": mahalanobis_scores(X),
    "20th-neighbour distance": kth_neighbour_distance(X),
    "isolation forest": s,
    "LOF (k=20)": lof.lof_,
}
print(f"anomaly rate {y.mean():.3f} (AP of a random scorer)")
print(f"{'detector':<26}{'ROC-AUC':>8}{'AP':>7}{'P@20':>7}")
for name, sc in scores.items():
    print(f"{name:<26}{roc_auc(y, sc):8.3f}{average_precision(y, sc):7.3f}{precision_at_k(y, sc, 20):7.2f}")
ring = np.zeros(len(y), dtype=bool)
ring[600:610] = True                    # rows 600-609 are the 10 anomalies around the dense cluster
print("ring anomalies (of 10) among the 20 top-scored points:",
      {name: int(ring[np.argsort(-sc)[:20]].sum()) for name, sc in scores.items()})
```

Expected output:

```text
anomaly rate 0.032 (AP of a random scorer)
detector                   ROC-AUC     AP   P@20
max |z| over features        0.790  0.199   0.20
Mahalanobis                  0.874  0.393   0.35
20th-neighbour distance      0.961  0.547   0.40
isolation forest             0.968  0.629   0.60
LOF (k=20)                   0.953  0.870   0.80
ring anomalies (of 10) among the 20 top-scored points: {'max |z| over features': 0, 'Mahalanobis': 0, '20th-neighbour distance': 0, 'isolation forest': 6, 'LOF (k=20)': 10}
```

The single-Gaussian and per-feature rules fail badly: there are two clusters, so the mean sits in empty space between them. The distance to the 20th neighbour finds the scattered anomalies (ROC-AUC 0.96) but none of the ring points, which are no farther from the dense cluster than ordinary points of the sparse cluster are from their neighbours. The isolation forest finds some of them (6 of 10 in the top 20). LOF compares each point with its own neighbourhood and finds all 10. No detector wins on every kind of anomaly, and a high ROC-AUC (the kth-distance row) can coexist with a mediocre average precision.

### Step 6: why ROC-AUC is not enough

A detector whose scores are N(0, 1) for normal points and N(2.5, 1) for anomalies has ROC-AUC Φ(2.5/√2) ≈ 0.96 whatever the class ratio. Vary the prevalence.

```python
rng = np.random.default_rng(1)
print(f"{'prevalence':>10}{'anomalies':>10}{'ROC-AUC':>9}{'AP':>7}{'precision at recall 0.8':>25}")
for n_anom in [5000, 500, 50]:
    n_norm = 10000 - n_anom
    yy = np.r_[np.zeros(n_norm), np.ones(n_anom)]
    ss = np.r_[rng.normal(0, 1, n_norm), rng.normal(2.5, 1, n_anom)]
    p, r = precision_recall_points(yy, ss)
    print(f"{n_anom / 10000:10.3f}{n_anom:10d}{roc_auc(yy, ss):9.3f}{average_precision(yy, ss):7.3f}{p[np.searchsorted(r, 0.8)]:25.3f}")
```

Expected output:

```text
prevalence anomalies  ROC-AUC     AP  precision at recall 0.8
     0.500      5000    0.961  0.961                    0.940
     0.050       500    0.962  0.733                    0.471
     0.005        50    0.962  0.370                    0.113
```

The ROC-AUC is the same in every row, but when anomalies are 0.5% of the data, catching 80% of them costs a precision of about 11%: roughly 8 false alarms per real anomaly. Report AP (with the prevalence beside it) or precision at the alert volume you can handle.

### Step 7: novelty detection on real data

The breast-cancer data have 357 benign and 212 malignant tumours. Treat benign as normal and malignant as the anomaly: train on 250 benign tumours only (the semi-supervised setting), then score 107 held-out benign tumours plus 10 malignant ones (8.5% anomalies). Standardize with training statistics, and average over 10 random draws.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

Xb, yb = load_breast_cancer(return_X_y=True)
benign, malignant = Xb[yb == 1], Xb[yb == 0]
results = {}
for seed in range(10):
    rng = np.random.default_rng(seed)
    pb, pm = rng.permutation(len(benign)), rng.permutation(len(malignant))
    train = benign[pb[:250]]
    test = np.vstack([benign[pb[250:]], malignant[pm[:10]]])
    y_test = np.r_[np.zeros(len(pb) - 250), np.ones(10)]
    sc = StandardScaler().fit(train)
    tr, te = sc.transform(train), sc.transform(test)
    out = {
        "max |z| over features": np.abs(te).max(axis=1),
        "Mahalanobis": mahalanobis_scores(te, tr.mean(0), np.cov(tr, rowvar=False)),
        "isolation forest": IsolationForest(100, 256, seed).fit(tr).score_samples(te),
        "LOF novelty (k=20)": LocalOutlierFactor(20).fit(tr).score_new(te),
        "one-class SVM (nu=0.05)": -OneClassSVM(nu=0.05, gamma="scale").fit(tr).score_samples(te),
    }
    for name, sc_ in out.items():
        results.setdefault(name, []).append((roc_auc(y_test, sc_), average_precision(y_test, sc_)))
print(f"anomaly rate in the test set: {10 / 117:.3f}")
print(f"{'detector':<26}{'ROC-AUC':>8}{'AP':>7}")
for name, vals in results.items():
    a, b = np.mean(vals, axis=0)
    print(f"{name:<26}{a:8.3f}{b:7.3f}")
```

Expected output:

```text
anomaly rate in the test set: 0.085
detector                   ROC-AUC     AP
max |z| over features        0.954  0.721
Mahalanobis                  0.961  0.777
isolation forest             0.962  0.761
LOF novelty (k=20)           0.958  0.800
one-class SVM (nu=0.05)      0.966  0.814
```

All five reach a ROC-AUC near 0.96, yet their average precisions range from about 0.72 to 0.81, a clearer separation. With only 10 random draws and 10 anomalies each, the differences between neighbouring rows are small relative to the noise; treat them as a rough ordering, not a ranking. Choosing a threshold is a separate step: one common choice is the (1 − c) quantile of the scores on held-out normal data, where c is the false-alarm rate you accept.

## Use it

scikit-learn provides `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM` and `EllipticEnvelope`. All have `score_samples` (`LocalOutlierFactor` only with `novelty=True`; otherwise read `negative_outlier_factor_`), where higher is more normal, the opposite sign of ours). `contamination` tells `IsolationForest` and `LocalOutlierFactor` what fraction of the training data to call outliers when they choose their threshold for `predict`; it does not change the scores.

```python
from sklearn.ensemble import IsolationForest as SkIsolationForest
from sklearn.covariance import EllipticEnvelope
from scipy.stats import spearmanr

sk_if = SkIsolationForest(n_estimators=100, max_samples=256, random_state=0).fit(X)
sk_s = -sk_if.score_samples(X)
print(f"isolation forest: score correlation with sklearn {np.corrcoef(s, sk_s)[0, 1]:.3f} "
      f"(Spearman {spearmanr(s, sk_s)[0]:.3f}); ROC-AUC ours {roc_auc(y, s):.3f}, sklearn {roc_auc(y, sk_s):.3f}; "
      f"AP ours {average_precision(y, s):.3f}, sklearn {average_precision(y, sk_s):.3f}")

novel = SkLOF(n_neighbors=20, novelty=True).fit(X[:500])
print("LOF novelty scores equal ours:", bool(np.allclose(-novel.score_samples(X[500:]), LocalOutlierFactor(20).fit(X[:500]).score_new(X[500:]))))

ee = EllipticEnvelope(contamination=0.05, random_state=0).fit(G)
print(f"robust Mahalanobis (EllipticEnvelope) flags {np.mean(ee.predict(G) == -1):.3f} of the training sample")

for nu in [0.01, 0.05, 0.2]:
    oc = OneClassSVM(nu=nu, gamma="scale").fit(G)
    print(f"one-class SVM nu={nu}: training outliers {np.mean(oc.predict(G) == -1):.3f} (at most about nu), "
          f"support vectors {len(oc.support_) / len(G):.3f} (at least about nu)")
```

Expected output:

```text
isolation forest: score correlation with sklearn 0.988 (Spearman 0.986); ROC-AUC ours 0.968, sklearn 0.970; AP ours 0.629, sklearn 0.639
LOF novelty scores equal ours: True
robust Mahalanobis (EllipticEnvelope) flags 0.050 of the training sample
one-class SVM nu=0.01: training outliers 0.009 (at most about nu), support vectors 0.011 (at least about nu)
one-class SVM nu=0.05: training outliers 0.050 (at most about nu), support vectors 0.051 (at least about nu)
one-class SVM nu=0.2: training outliers 0.200 (at most about nu), support vectors 0.200 (at least about nu)
```

The two isolation forests are not identical because their random splits differ, but they agree closely in what they rank and score nearly the same ROC-AUC and AP. The LOF scores for new points match exactly, since the algorithm is deterministic. The one-class SVM output shows the ν property: the share of training points called outliers is at most about ν and the share of support vectors at least about ν (up to the solver's tolerance).

## Common mistakes

- **Judging by accuracy.** With 0.1% anomalies, never flagging anything scores 99.9%. Use average precision, precision@k and a stated false-alarm budget.
- **Not scaling.** Distance-based methods (LOF, one-class SVM with an RBF kernel, kNN distance) are dominated by the feature with the largest units. Standardize with training statistics.
- **Assuming the training data are clean.** The z-score, Mahalanobis distance and one-class models all learn "normal" from the data you give them; a contaminated training set teaches them to accept anomalies. Use robust estimators, trim the obvious ones, or check how the model changes when its highest-scoring points are removed.
- **Using the z-score on skewed data.** Incomes, durations and counts have long right tails, so a fixed |z| > 3 flags a steady fraction of ordinary points. Take logs, or use quantiles.
- **Tuning on the test anomalies.** With very few labelled anomalies it is tempting to choose k, ν or the contamination by looking at the metric on the same handful of points. Keep them separate or cross-validate, and report variance across draws, as in Step 7.
- **Treating the threshold as given.** `contamination=0.05` does not mean 5% of the data are anomalous; it sets where `predict` cuts the scores. Choose the threshold from the cost of a false alarm versus a miss.
- **Ignoring time.** A detector that is fitted on all history and scored on the same history leaks the future. Fit on the past and score the future, and refit as "normal" drifts.

## Summary

- Anomalies can be global, local or only visible in combination of features, and detectors differ in which they find: no method wins on all of them.
- z-scores mask themselves because the mean and std move with the outliers; use the median and MAD (modified z-score) or Tukey's fences, and log-transform skewed data. Mahalanobis distance extends this to correlated features, with a χ²_p threshold for Gaussian data.
- Isolation forest scores s = 2^(−E[h]/c(ψ)): anomalies are isolated by few random splits. It is fast (subsamples of 256, depth ⌈log₂ ψ⌉) and a good default for tabular data.
- LOF compares a point's local reachability density with that of its neighbours, so it finds anomalies near dense regions that global distances miss; it needs scaled features and a choice of k.
- The one-class SVM learns a kernel boundary around normal data; ν bounds the training outlier fraction from above and the support-vector fraction from below.
- Evaluate with precision-recall curves, average precision (baseline: the prevalence) and precision@k; ROC-AUC does not reflect the cost of false alarms when anomalies are rare.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Chandola, V., Banerjee, A., Kumar, V. (2009). Anomaly detection: a survey. *ACM Computing Surveys*, 41(3), Article 15. https://doi.org/10.1145/1541880.1541882
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation forest. *Proceedings of the 8th IEEE International Conference on Data Mining (ICDM)*, 413–422. https://doi.org/10.1109/ICDM.2008.17
- Breunig, M. M., Kriegel, H.-P., Ng, R. T., Sander, J. (2000). LOF: identifying density-based local outliers. *Proceedings of the ACM SIGMOD International Conference on Management of Data*, 93–104. https://doi.org/10.1145/342009.335388
- Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., Williamson, R. C. (2001). Estimating the support of a high-dimensional distribution. *Neural Computation*, 13(7), 1443–1471. https://doi.org/10.1162/089976601750264965
- Tax, D. M. J., Duin, R. P. W. (2004). Support vector data description. *Machine Learning*, 54, 45–66. https://doi.org/10.1023/B:MACH.0000008084.60811.49
- Rousseeuw, P. J. (1984). Least median of squares regression. *Journal of the American Statistical Association*, 79(388), 871–880. https://doi.org/10.1080/01621459.1984.10477105
- Iglewicz, B., Hoaglin, D. C. (1993). *How to Detect and Handle Outliers*. ASQC Quality Press.
- Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
- Mahalanobis, P. C. (1936). On the generalised distance in statistics. *Proceedings of the National Institute of Sciences of India*, 2(1), 49–55.
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 8, including the section on other algorithms for anomaly and novelty detection (isolation forest, LOF, one-class SVM).
- scikit-learn developers. Novelty and outlier detection, user guide. https://scikit-learn.org/stable/modules/outlier_detection.html
