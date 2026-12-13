# 7.2 VC dimension and generalization bounds

> Track: **Deep** · Time: ~80 min · Prerequisites: [7.1 PAC learning](../01-pac-learning/README.md), [1.5 Discrete math, sets, and logic](../../01-cs-foundations/05-discrete-math-and-logic/README.md)
>
> You will be able to: decide by proof and by brute force whether a class shatters a point set, compute VC dimensions of thresholds, intervals and half-planes, state the Sauer-Shelah lemma and the fundamental theorem of statistical learning, and check a VC generalization bound against simulation.

**Origin.** Vladimir Vapnik and Alexey Chervonenkis introduced the growth function, shattering and the dimension now named after them in 1968 (journal version [Vapnik and Chervonenkis 1971](#references)). The polynomial bound on the growth function was proved independently by [Sauer 1972](#references) and [Shelah 1972](#references). [Blumer et al. 1989](#references) connected the VC dimension to Valiant's PAC model.

## Why this matters

The bound in [7.1](../01-pac-learning/README.md) depends on ln|H|, which is infinite for nearly every model you use: a linear classifier has a continuum of weight vectors. Yet linear classifiers clearly learn. Something other than the number of hypotheses must measure capacity. The VC dimension is that measure for binary classification. It explains why the threshold simulation in 7.1 needed far less data than ln 1001 suggested, it gives the right scaling of sample complexity for every class (finite VC dimension is *equivalent* to learnability), and it is the first tool to reach for when someone asks "how complex is this model class, really?"

## Intuition

Capacity is not how many hypotheses a class has; it is how many *different labellings* it can produce on the data you actually see.

Take three points on a line, x₁ < x₂ < x₃, and the class of thresholds h_t(x) = 1[x ≥ t]. Of the 2³ = 8 possible labellings, thresholds can produce only 4: 000, 001, 011, 111. A threshold can never output 1 then 0, so labelling 100 is impossible. However many thresholds there are (infinitely many), on m points they behave like only m + 1 distinct classifiers. That small effective count is what enters a generalization bound.

A class *shatters* a set of points if it can produce all 2^m labellings. Thresholds shatter any single point but no pair. Their VC dimension is 1.

## The idea, precisely

Let H be a class of functions X → {0, 1} and C = (c₁, ..., c_m) a finite set of points in X.

- The **restriction** of H to C is the set of label vectors H_C = {(h(c₁), ..., h(c_m)) : h ∈ H}. It has at most 2^m elements.
- H **shatters** C if |H_C| = 2^m.
- The **VC dimension** VCdim(H) is the size of the largest set H shatters; it is ∞ if H shatters sets of every size.
- The **growth function** is τ_H(m) = max over all C with |C| = m of |H_C|.

To prove VCdim(H) = d you must show two things: **some** set of size d is shattered, and **no** set of size d + 1 is shattered. The asymmetry matters: one good set suffices for the lower bound; the upper bound must defeat every set.

### Three worked classes

**Thresholds on ℝ, VCdim = 1.** Any single point is shattered (t below it gives 1, above it gives 0). For two points x₁ < x₂, the labelling (1, 0) needs x₁ ≥ t > x₂, impossible. On m distinct points the realizable labellings are 0...0 1...1 with the switch in one of m + 1 places, so τ(m) = m + 1.

**Intervals [a, b] on ℝ, VCdim = 2.** Two points are shattered (an interval can cover none, either one, or both). For three points x₁ < x₂ < x₃, labelling (1, 0, 1) is impossible: an interval containing x₁ and x₃ contains x₂. On m distinct points a realizable labelling is a contiguous block of 1s: choose its two ends among m positions (m(m+1)/2 ways counting single-point blocks) or have no 1s, so τ(m) = m(m+1)/2 + 1.

**Half-planes in ℝ², h(x) = 1[w·x + b ≥ 0], VCdim = 3.** Three points that are not collinear are shattered: any subset of a triangle's vertices can be cut off by a line. No four points are shattered. Either one of the four lies inside the triangle of the other three (then label it 0 and the others 1; but a half-plane is convex, so it contains the whole triangle), or the four are in convex position (label one diagonal pair 1 and the other 0; the two diagonals cross, and the crossing point would belong to both the positive and the negative half-plane), or three are collinear (label the middle one differently from the outer two). More generally, half-spaces in ℝ^d have VCdim = d + 1, a consequence of Radon's theorem ([Shalev-Shwartz and Ben-David 2014](#references), section 9.1.3). For points in general position (no three on a line), [Cover 1965](#references) counted the labellings exactly: τ(m) = m(m − 1) + 2.

**Parameters are not capacity.** VCdim often equals the number of parameters (d + 1 for half-spaces), but not always. The one-parameter class {x ↦ 1[sin(θx) > 0]} on the real line has infinite VC dimension, a classic example from [Vapnik 1998](#references): for the points xᵢ = 10⁻ⁱ (i = 1, ..., m) and any labels yᵢ ∈ {0, 1}, the choice θ = π(1 + Σᵢ (1 − yᵢ) 10ⁱ) produces exactly those labels, so every finite set of this form is shattered (exercise 5 checks it numerically).

### Sauer-Shelah lemma

**Lemma.** If VCdim(H) = d < ∞, then for every m

```text
tau_H(m)  <=  sum_{i=0}^{d} C(m, i),
```

and for m ≥ d ≥ 1 the right side is at most (e·m/d)^d.

So the growth function jumps from 2^m (while m ≤ d) to a polynomial of degree d. There is no middle ground: either a class shatters arbitrarily large sets or its growth is polynomial.

**Proof sketch.** Show the stronger statement that |H_C| is at most the number of subsets of C that H shatters, by induction on |C|. Remove one point c from C, giving C'. Labellings of C are counted by (i) labellings of C' and (ii) labellings of C' that extend in *both* ways at c. Part (i) is bounded by the induction hypothesis on C'. The labellings in (ii) form a class that shatters a set B ⊆ C' only if H shatters B ∪ {c}, which yields the second half of the count. Every shattered set has size at most d, and there are Σ_{i ≤ d} C(m, i) such subsets. The (em/d)^d bound follows from Σ_{i ≤ d} C(m,i) ≤ (m/d)^d Σ_i C(m,i)(d/m)^i ≤ (m/d)^d (1 + d/m)^m ≤ (m/d)^d e^d. Full proof: [Shalev-Shwartz and Ben-David 2014](#references), Lemma 6.10. ∎

For thresholds (d = 1) and intervals (d = 2) the lemma is tight: m + 1 = C(m,0) + C(m,1), and m(m+1)/2 + 1 = C(m,0) + C(m,1) + C(m,2). For half-planes (d = 3) it is not: 14 < 15 at m = 4.

### A generalization bound

**Theorem (growth-function bound).** Let H take values in {0, 1}, use the 0-1 loss, and let δ ∈ (0, 1). With probability at least 1 − δ over S ~ D^m, for **every** h ∈ H simultaneously,

```text
L_D(h)  <=  L_S(h)  +  sqrt( 2 ln tau_H(m) / m )  +  sqrt( ln(1/delta) / (2m) ).
```

If VCdim(H) = d and m ≥ d, Sauer-Shelah turns this into

```text
L_D(h)  <=  L_S(h)  +  sqrt( 2 d ln(e m / d) / m )  +  sqrt( ln(1/delta) / (2m) ).
```

**Where it comes from (sketch).** McDiarmid's bounded-differences inequality shows that sup_h (L_D(h) − L_S(h)) concentrates around its mean, giving the last term. A symmetrization argument bounds that mean by the *Rademacher complexity* of H, the expected best correlation between hypotheses and random ±1 signs. On a fixed sample H acts as at most τ_H(m) label vectors, and Massart's lemma bounds the best correlation among N vectors of length m with entries ±1 by sqrt(2 ln N / m). Full proof: [Mohri, Rostamizadeh and Talwalkar 2018](#references), chapter 3. Different books state VC bounds with different constants; only the form, sqrt(d log m / m), is universal.

Note the price compared with 7.1: |H| is replaced by τ_H(m) ≤ (em/d)^d, so ln|H| becomes d ln(em/d).

### The fundamental theorem of statistical learning

For binary classification with 0-1 loss the following are equivalent ([Shalev-Shwartz and Ben-David 2014](#references), Theorem 6.7): H has uniform convergence; any ERM rule agnostically PAC learns H; H is agnostically PAC learnable; H is PAC learnable; any ERM rule PAC learns H; VCdim(H) is finite.

Quantitatively (their Theorem 6.8), if VCdim(H) = d < ∞ there are absolute constants C₁, C₂ such that

```text
realizable:  C1 (d + ln(1/delta)) / eps    <=  m_H(eps, delta)  <=  C2 (d ln(1/eps) + ln(1/delta)) / eps
agnostic:    C1 (d + ln(1/delta)) / eps^2  <=  m_H(eps, delta)  <=  C2 (d + ln(1/delta)) / eps^2
```

The VC dimension plays the role ln|H| played for finite classes, and the lower bounds show it cannot be beaten: no algorithm learns a class of VC dimension d from fewer than about d/ε examples in the worst case.

### What VC theory does not explain

Modern neural networks have VC dimensions far above their training-set sizes, so the bound above is vacuous for them, yet they generalize. [Zhang et al. 2017](#references) showed that standard image classifiers can fit random labels perfectly, so any bound that depends only on the class (and not on the data or the algorithm) cannot explain their test accuracy. Data-dependent and algorithm-dependent tools (margins, norms, PAC-Bayes, stability) are the current answers; VC theory is the foundation they build on.

## Build it

We brute-force shattering: enumerate all 2^m labellings and ask whether the class realizes each. The code is in [`src/vc_dimension.py`](src/vc_dimension.py).

### Step 1: realizability tests

For thresholds and intervals the test is a sorting argument. For half-planes it is a linear program: the labelling is realizable exactly when there are (w, b) with sᵢ(w·xᵢ + b) ≥ 1 for all i, where sᵢ = +1 for label 1 and −1 for label 0 (a strict separator can always be rescaled to margin 1).

```python
import itertools
import numpy as np
from scipy.optimize import linprog


def threshold_realizable(x, y):
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    if np.any(ys == 1):
        t = xs[ys == 1].min()
        return bool(np.all(ys[xs >= t] == 1) and np.all(ys[xs < t] == 0))
    return True


def interval_realizable(x, y):
    if not np.any(y == 1):
        return True
    a, b = x[y == 1].min(), x[y == 1].max()
    return bool(np.all(y[(x >= a) & (x <= b)] == 1))


def halfplane_realizable(X, y):
    s = np.where(y == 1, 1.0, -1.0)
    A = -s[:, None] * np.hstack([X, np.ones((len(X), 1))])
    res = linprog(np.zeros(X.shape[1] + 1), A_ub=A, b_ub=-np.ones(len(X)),
                  bounds=[(None, None)] * (X.shape[1] + 1), method="highs")
    return res.status == 0


def realizable_labelings(points, check):
    return [lab for lab in itertools.product((0, 1), repeat=len(points))
            if check(points, np.array(lab))]


x3 = np.array([0.2, 0.5, 0.9])
print("thresholds on 3 points:", realizable_labelings(x3, threshold_realizable))
```

Expected output:

```text
thresholds on 3 points: [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)]
```

Exactly the m + 1 = 4 "switch once from 0 to 1" labellings.

### Step 2: shattering and VC dimension

```python
def is_shattered(points, check):
    return len(realizable_labelings(points, check)) == 2 ** len(points)


print("thresholds shatter 1 point: ", is_shattered(np.array([0.3]), threshold_realizable))
print("thresholds shatter 2 points:", is_shattered(np.array([0.3, 0.6]), threshold_realizable))
print("intervals shatter 2 points: ", is_shattered(np.array([0.3, 0.6]), interval_realizable))
print("intervals shatter 3 points: ", is_shattered(x3, interval_realizable))

triangle = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
collinear = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
square = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
print("half-planes shatter a triangle:        ", is_shattered(triangle, halfplane_realizable))
print("half-planes shatter 3 collinear points:", is_shattered(collinear, halfplane_realizable))
print("half-planes shatter a square:          ", is_shattered(square, halfplane_realizable))
print("XOR labelling of the square realizable:", halfplane_realizable(square, np.array([1, 0, 0, 1])))
```

Expected output:

```text
thresholds shatter 1 point:  True
thresholds shatter 2 points: False
intervals shatter 2 points:  True
intervals shatter 3 points:  False
half-planes shatter a triangle:         True
half-planes shatter 3 collinear points: False
half-planes shatter a square:           False
XOR labelling of the square realizable: False
```

The collinear line confirms that VC dimension asks whether *some* set of size 3 is shattered: the triangle is, the collinear triple is not, and the VC dimension is still 3. The square fails on XOR, the case from the proof. Brute force on a few sets cannot prove "no set of size 4 is shattered"; that needed the convexity argument above. It can, however, catch a wrong claim quickly.

### Step 3: the growth function and Sauer-Shelah

Count realizable labellings on random points (distinct, and in general position with probability 1) and compare with the exact formulas and with the Sauer-Shelah bound.

```python
import math
from vc_dimension import growth_formula, sauer_bound

rng = np.random.default_rng(0)
print(f"{'m':>2} | {'thr':>3} {'Sauer d=1':>9} | {'int':>3} {'Sauer d=2':>9} | {'half-pl':>7} {'formula':>7} {'Sauer d=3':>9} | {'2^m':>3}")
for m in range(1, 7):
    t = len(realizable_labelings(rng.random(m), threshold_realizable))
    i = len(realizable_labelings(rng.random(m), interval_realizable))
    h = len(realizable_labelings(rng.normal(size=(m, 2)), halfplane_realizable))
    print(f"{m:>2} | {t:>3} {sauer_bound(m, 1):>9} | {i:>3} {sauer_bound(m, 2):>9} | "
          f"{h:>7} {growth_formula(m, 'halfplane'):>7} {sauer_bound(m, 3):>9} | {2**m:>3}")
```

Expected output:

```text
 m | thr Sauer d=1 | int Sauer d=2 | half-pl formula Sauer d=3 | 2^m
 1 |   2         2 |   2         2 |       2       2         2 |   2
 2 |   3         3 |   4         4 |       4       4         4 |   4
 3 |   4         4 |   7         7 |       8       8         8 |   8
 4 |   5         5 |  11        11 |      14      14        15 |  16
 5 |   6         6 |  16        16 |      22      22        26 |  32
 6 |   7         7 |  22        22 |      32      32        42 |  64
```

For thresholds and intervals the count equals the Sauer-Shelah bound at every m; for half-planes it equals Cover's formula m(m − 1) + 2 and falls below the Sauer-Shelah bound from m = 4 on. Once m exceeds the VC dimension, every class falls further and further behind 2^m. The same check as assertions:

```python
for m in range(1, 7):
    assert len(realizable_labelings(rng.random(m), threshold_realizable)) == sauer_bound(m, 1) == m + 1
    assert len(realizable_labelings(rng.random(m), interval_realizable)) == sauer_bound(m, 2)
print("thresholds and intervals meet the Sauer-Shelah bound with equality")
```

Expected output:

```text
thresholds and intervals meet the Sauer-Shelah bound with equality
```

### Step 4: a generalization bound against simulation

For thresholds over all real t (an infinite class, VCdim = 1) with x ~ U[0, 1] and target t* = 0.4, the true risk is L_D(h_t) = |t − t*|, so the worst gap sup_t (L_D(h_t) − L_S(h_t)) can be computed exactly from the sorted sample (`sup_gap_thresholds`). We draw 5,000 samples per m and compare the 95th percentile of the gap, which is what the bound with δ = 0.05 must exceed, with the bound itself.

```python
from vc_dimension import sup_gap_thresholds, vc_generalization_bound

rng = np.random.default_rng(1)
print(f"{'m':>5} {'95th pct of sup gap':>20} {'VC bound':>9} {'fraction above bound':>21}")
for m in [20, 100, 1000]:
    gaps = np.array([sup_gap_thresholds(rng.random(m), 0.4) for _ in range(5000)])
    bound = vc_generalization_bound(m, d=1, delta=0.05)
    print(f"{m:>5} {np.quantile(gaps, 0.95):>20.3f} {bound:>9.3f} {np.mean(gaps > bound):>21.3f}")
```

Expected output:

```text
    m  95th pct of sup gap  VC bound  fraction above bound
   20                0.261     0.906                 0.000
  100                0.121     0.457                 0.000
 1000                0.039     0.164                 0.000
```

The bound holds in every one of the 15,000 samples, is 3.5 to 4.2 times too large, and shrinks at the predicted rate: from m = 100 to m = 1000 the 95th-percentile gap falls by a factor of 3.1, close to sqrt(10) ≈ 3.2, and the bound by 2.8, slightly less because of its ln m factor.

### Step 5: ln|H| versus VC dimension

The 7.1 threshold grid had |H| = 1001, so its finite-class agnostic term was sqrt(ln(2|H|/δ)/(2m)) for each side. The VC term for d = 1 does not care how fine the grid is.

```python
for k in [10, 1000, 10**6]:
    finite = math.sqrt(math.log(2 * (k + 1) / 0.05) / (2 * 1000))
    print(f"grid of {k + 1:>8} thresholds: finite-class term {finite:.3f}, VC term {vc_generalization_bound(1000, 1, 0.05):.3f}")
```

Expected output:

```text
grid of       11 thresholds: finite-class term 0.055, VC term 0.164
grid of     1001 thresholds: finite-class term 0.073, VC term 0.164
grid of  1000001 thresholds: finite-class term 0.094, VC term 0.164
```

For a coarse grid the finite-class bound is tighter (its constants are better); as the grid becomes finer it keeps growing with ln|H|, while the VC bound stays put, and it alone survives the limit of a continuum of thresholds.

## Use it

No library computes VC dimensions, but libraries can confirm realizability. On separable data the perceptron makes at most (R/γ)² mistakes, where R bounds the point norms and γ is the margin, so it reaches zero training error after finitely many updates ([Novikoff 1962](#references)); on non-separable data it cannot. So scikit-learn's `Perceptron`, run for 2,000 epochs here, is an independent check of our LP on every labelling of six random points.

```python
from sklearn.linear_model import Perceptron

pts = np.random.default_rng(0).normal(size=(6, 2))
agree, separable = 0, 0
for lab in itertools.product((0, 1), repeat=6):
    y = np.array(lab)
    if y.min() == y.max():
        sk_ok = True                      # Perceptron needs two classes; a constant labelling is trivially realizable
    else:
        clf = Perceptron(max_iter=2000, tol=None, random_state=0).fit(pts, y)
        sk_ok = bool((clf.predict(pts) == y).all())
    lp_ok = halfplane_realizable(pts, y)
    agree += sk_ok == lp_ok
    separable += lp_ok
print(f"LP and Perceptron agree on {agree}/64 labellings; {separable} are separable (formula: {growth_formula(6, 'halfplane')})")
```

Expected output:

```text
LP and Perceptron agree on 64/64 labellings; 32 are separable (formula: 32)
```

## Common mistakes

- **Proving the upper bound with one example.** Showing that one particular set of size d + 1 is not shattered proves nothing; three collinear points are not shattered by half-planes, yet VCdim = 3. The upper bound must hold for every set.
- **Equating VC dimension with parameter count.** It matches for half-spaces, fails for sin(θx), and for ReLU networks the VC dimension grows like W·L·log W for W weights and L layers ([Bartlett et al. 2019](#references)), so it depends on depth as well as parameter count.
- **Treating the bound as an estimate.** Step 4 shows the bound is several times larger than the real gap. Use it for rates and comparisons, and use a held-out set for numbers.
- **Forgetting that the bound is uniform.** It holds for every h simultaneously, including the one your algorithm picked after looking at the data. That is its strength and why it is loose.
- **Believing small VC dimension is necessary for generalization.** It is necessary for distribution-free guarantees over the whole class. A particular algorithm on particular data can do much better, which is why overparameterized networks are not a contradiction.

## Summary

- H shatters C if it realizes all 2^|C| labellings; VCdim(H) is the largest shattered size. Lower bound: exhibit one set. Upper bound: defeat every set.
- Thresholds: 1. Intervals: 2. Half-planes in ℝ²: 3 (half-spaces in ℝ^d: d + 1).
- Sauer-Shelah: τ_H(m) ≤ Σ_{i≤d} C(m, i) ≤ (em/d)^d, so growth is polynomial once m > d.
- With probability 1 − δ, every h has L_D(h) ≤ L_S(h) + sqrt(2d ln(em/d)/m) + sqrt(ln(1/δ)/(2m)).
- Fundamental theorem: finite VC dimension ⇔ PAC learnable ⇔ uniform convergence; sample complexity is Θ((d + ln(1/δ))/ε²) in the agnostic case.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Vapnik, V. N., Chervonenkis, A. Ya. (1971). On the uniform convergence of relative frequencies of events to their probabilities. *Theory of Probability and Its Applications*, 16(2), 264–280. https://doi.org/10.1137/1116025
- Sauer, N. (1972). On the density of families of sets. *Journal of Combinatorial Theory, Series A*, 13(1), 145–147. https://doi.org/10.1016/0097-3165(72)90019-2
- Shelah, S. (1972). A combinatorial problem; stability and order for models and theories in infinitary languages. *Pacific Journal of Mathematics*, 41(1), 247–261. https://doi.org/10.2140/pjm.1972.41.247
- Cover, T. M. (1965). Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition. *IEEE Transactions on Electronic Computers*, EC-14(3), 326–334. https://doi.org/10.1109/PGEC.1965.264137
- Blumer, A., Ehrenfeucht, A., Haussler, D., Warmuth, M. K. (1989). Learnability and the Vapnik-Chervonenkis dimension. *Journal of the ACM*, 36(4), 929–965. https://doi.org/10.1145/76359.76371
- Shalev-Shwartz, S., Ben-David, S. (2014). *Understanding Machine Learning: From Theory to Algorithms*. Cambridge University Press. Chapters 6 and 9.
- Mohri, M., Rostamizadeh, A., Talwalkar, A. (2018). *Foundations of Machine Learning*, 2nd ed. MIT Press. Chapter 3.
- Vapnik, V. N. (1998). *Statistical Learning Theory*. Wiley.
- Zhang, C., Bengio, S., Hardt, M., Recht, B., Vinyals, O. (2017). Understanding deep learning requires rethinking generalization. *ICLR 2017*. https://arxiv.org/abs/1611.03530
- Novikoff, A. B. (1962). On convergence proofs on perceptrons. *Symposium on the Mathematical Theory of Automata*, 12, 615–622.
- Bartlett, P. L., Harvey, N., Liaw, C., Mehrabian, A. (2019). Nearly-tight VC-dimension and pseudodimension bounds for piecewise linear neural networks. *Journal of Machine Learning Research*, 20(63), 1–17. https://jmlr.org/papers/v20/17-612.html
