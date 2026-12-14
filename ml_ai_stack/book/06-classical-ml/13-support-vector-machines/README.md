# 6.13 Support vector machines and kernels

> Track: **Deep** · Time: ~90 min · Prerequisites: [6.5 Logistic regression](../05-logistic-regression/README.md), [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [2.16 Convexity, Lagrange multipliers, KKT](../../02-math-foundations/16-convexity-and-constrained-optimization/README.md)
>
> You will be able to: state the hard- and soft-margin SVM problems, explain hinge loss and support vectors, derive the dual and see where the kernel trick enters, and train a linear SVM (subgradient descent) and a kernel SVM (SMO) from scratch that match scikit-learn.

**Origin.** The maximum-margin classifier with kernels was introduced by Boser, Guyon and Vapnik at COLT 1992, and the soft margin that tolerates overlapping classes by Cortes and Vapnik in 1995, who named the method "support-vector networks" ([Boser et al. 1992; Cortes and Vapnik 1995](#references)). Platt's sequential minimal optimization (SMO) made training on large datasets practical ([Platt 1998](#references)).

## Why this matters

Before deep learning, SVMs with kernels were the strongest general-purpose classifiers for small and medium datasets, and they are still a good choice when you have a few thousand rows and many features (text, bioinformatics). More importantly, the ideas outlived the method: hinge loss, margins, the dual view where only inner products matter, and kernels as similarity functions reappear in kernel methods (chapter 7.3), Gaussian processes (chapter 7.7) and the analysis of wide neural networks. If you skip the derivation, `SVC(C=..., gamma=...)` is two magic numbers.

## Intuition

Two classes of points in the plane can usually be separated by many lines. Logistic regression picks the line that makes the training labels most probable. An SVM picks the line with the widest empty strip (the **margin**) around it.

```mermaid
flowchart LR
    A["many separating lines"] --> B["keep the one with the widest margin"]
    B --> C["only the points on the margin<br/>(support vectors) fix the line"]
    C --> D["move any other point a little:<br/>the line does not change"]
```

Two consequences follow. First, the solution depends only on the few points closest to the boundary, the **support vectors**. Second, when the classes overlap, insisting on a perfectly empty margin is impossible or harmful, so the soft-margin SVM pays a penalty for every point that is inside the margin or on the wrong side, weighted by a constant C.

When no line works at all (two interleaved half-moons), we could map each point to a richer feature space where a plane does work. The **kernel trick** lets us do that without ever computing the new features, because the SVM only ever needs inner products between points.

## The idea, precisely

### Hard margin

Data: n points xᵢ ∈ ℝᵈ with labels yᵢ ∈ {−1, +1}. A linear classifier is f(x) = w·x + b, predicting sign(f(x)). The distance from xᵢ to the hyperplane f = 0 is |f(xᵢ)|/‖w‖. Scaling w and b by the same positive number changes nothing, so fix the scale by requiring yᵢ f(xᵢ) ≥ 1 for every point, with equality for the closest ones. Then the margin (distance from the boundary to the closest points) is 1/‖w‖, and the strip between f = −1 and f = +1 has width 2/‖w‖. Maximizing it is the same as

```text
minimize    ½‖w‖²
subject to  y_i (w·x_i + b) ≥ 1    for i = 1..n
```

a convex quadratic program with one optimal solution when the data are separable.

### Margin geometry from scratch

Why is the distance |f(x)|/‖w‖ and why can the margin be set to 1? Both follow from the projection facts of [2.6](../../02-math-foundations/06-norms-inner-products-projections/README.md).

**The normal vector.** If xₐ and x_b both lie on the hyperplane {x : w·x + b = 0}, subtracting the two equations gives w·(xₐ − x_b) = 0. So w is orthogonal to every direction inside the hyperplane: w is its normal vector. The sign of f(x) = w·x + b says which side x is on, since moving along +w increases f.

**The distance.** Let x′ be the orthogonal projection of x onto the hyperplane. The difference x − x′ is orthogonal to the hyperplane, so it is parallel to w: x = x′ + r·w/‖w‖ with r the signed distance. Apply f: f(x) = f(x′) + r·w·w/‖w‖ = 0 + r‖w‖, hence r = f(x)/‖w‖.

**The traditional formulation.** With the distance in hand, "widest margin" reads: choose w, b to maximize the smallest distance r, where every point is on its correct side:

```text
maximize over (w, b, r)    r
subject to   yᵢ (w·xᵢ + b) ≥ r  for all i,      ‖w‖ = 1.
```

The condition ‖w‖ = 1 makes yᵢ(w·xᵢ + b) the actual distance. It is not convex (a sphere constraint), so this form is not the one to solve, but it is the one that states the goal.

**Equivalence with the form above.** Take any feasible (w, b, r) with r > 0 and rescale w′ = w/r, b′ = b/r. The constraints become yᵢ(w′·xᵢ + b′) ≥ 1, and the norm becomes ‖w′‖ = 1/r. Maximizing r is therefore the same as minimizing ‖w′‖, or equivalently ½‖w′‖². The unit-norm constraint has been traded for the margin being fixed at 1, and the problem became convex. Step 5 solves both forms numerically and compares them.

### Soft margin and hinge loss

Add a slack ξᵢ ≥ 0 that lets point i violate its constraint, and pay C·ξᵢ for it:

```text
minimize    ½‖w‖² + C Σ ξ_i
subject to  y_i (w·x_i + b) ≥ 1 - ξ_i,   ξ_i ≥ 0
```

At the optimum each slack is as small as allowed, ξᵢ = max(0, 1 − yᵢ f(xᵢ)). Substituting gives an unconstrained problem:

```text
minimize    ½‖w‖² + C Σ_i max(0, 1 - y_i f(x_i))
```

The term max(0, 1 − m) of the functional margin m = y·f(x) is the **hinge loss**. It is zero for points safely on the right side (m ≥ 1), and grows linearly as a point enters the margin or crosses the boundary. The **zero-one loss** (1 if m ≤ 0, else 0) counts mistakes but is flat almost everywhere and discontinuous, so it cannot be minimized by gradient methods; the hinge loss is a convex upper bound on it (max(0, 1 − m) ≥ 1 when m ≤ 0), and minimizing the bound is what makes the problem tractable. Compare logistic loss log(1 + e^(−m)): both punish small margins, but hinge loss is exactly zero beyond m = 1, which is why most points end up with no influence. Large C means "violations are expensive" (narrow margin, low bias, high variance); small C means a wide margin with more violations.

**Subgradient.** Hinge loss has a kink at m = 1, so instead of a gradient we use a subgradient: for a point with m < 1 it is −yᵢxᵢ (and −yᵢ for b), otherwise 0. That is enough for subgradient descent, which is what our `LinearSVMScratch` does.

### Loss plus penalty: one template for many models

The unconstrained soft-margin form has the shape that most of the book's models share:

```text
minimize    Σ_i L(y_i, f(x_i))  +  λ · P(β)
```

A **loss** L measures how badly the fit misses the data, and a **penalty** P keeps the coefficients small. Choosing the pair gives the familiar models:

| Model | Loss L | Penalty P |
|---|---|---|
| Ridge regression | squared error (y − f)² | Σ βⱼ² |
| Lasso | squared error | Σ \|βⱼ\| |
| Logistic regression | log(1 + e^(−y f)) | Σ βⱼ² (or Σ \|βⱼ\|) |
| Support vector classifier | hinge max(0, 1 − y f) | Σ βⱼ² |
| Support vector regression | ε-insensitive max(0, \|y − f\| − ε) | Σ βⱼ² |

In the SVM form ½‖w‖² + C Σ hinge, the roles are swapped: C is large when λ is small. Hinge and logistic loss are close cousins. Both are convex, decrease as the margin y·f grows, and are nearly the same for points on the wrong side. They differ for confidently correct points: the hinge loss is exactly 0 once y·f ≥ 1, so those points have no say in the fit (which is why only support vectors matter), while the logistic loss never reaches 0, so every point keeps pulling a little. Step 9 prints the numbers.

Rules of thumb that follow. When the classes are well separated, the SVM's focus on the points near the boundary works well, and logistic regression is fine too. When the classes overlap heavily, logistic regression's use of every point is steadier, and it gives probabilities directly; the SVM's scores need extra calibration to become probabilities (see [6.6](../06-evaluation-metrics/README.md)). Neither rule is strict, so tune and compare on held-out data.

**Support vector regression.** Replace the hinge loss by the ε-insensitive loss max(0, |y − f(x)| − ε): residuals smaller than ε cost nothing, larger ones cost linearly. The fitted function runs in a tube of half-width ε around the data, and only points on or outside the tube become support vectors. A wider tube means fewer support vectors and a smoother fit, and when ε exceeds every residual of a constant function the fit is flat.

### More than two classes

An SVM is a two-class machine. Two standard reductions turn K classes into binary problems:

- **One versus one (OvO).** Train one classifier for every pair of classes, K(K − 1)/2 in all, each on only the data of its two classes. To classify a point, let every pairwise classifier vote and pick the class with the most votes. Each training problem is small, but the number of models grows with K².
- **One versus rest (OvR, also called one versus all).** Train K classifiers, each separating one class from all others. To classify a point, evaluate all K decision values and pick the class with the largest. There are fewer models, but each is trained on all the data and faces imbalanced classes.

In scikit-learn, `SVC` uses OvO internally (whatever `decision_function_shape` shows), while `LinearSVC` uses OvR. Step 8 builds both reductions on top of a binary `SVC`.

### The dual

Attach a multiplier αᵢ ≥ 0 to each margin constraint and μᵢ ≥ 0 to each ξᵢ ≥ 0. The Lagrangian (chapter 2.16) is

```text
L = ½‖w‖² + C Σ ξ_i - Σ α_i [ y_i (w·x_i + b) - 1 + ξ_i ] - Σ μ_i ξ_i
```

Setting the derivatives with respect to the primal variables to zero:

```text
∂L/∂w   = 0   =>   w = Σ_i α_i y_i x_i
∂L/∂b   = 0   =>   Σ_i α_i y_i = 0
∂L/∂ξ_i = 0   =>   C - α_i - μ_i = 0   =>   0 ≤ α_i ≤ C
```

Substituting w back in leaves a problem in α alone, the **dual**:

```text
maximize    Σ_i α_i  -  ½ Σ_i Σ_j α_i α_j y_i y_j (x_i·x_j)
subject to  0 ≤ α_i ≤ C,    Σ_i α_i y_i = 0
```

and the classifier becomes f(x) = Σᵢ αᵢyᵢ (xᵢ·x) + b. The complementary slackness conditions sort the points into three groups:

| α_i | where the point is | name |
| --- | --- | --- |
| 0 | outside the margin, yᵢf(xᵢ) ≥ 1 | ignored |
| strictly between 0 and C | exactly on the margin, yᵢf(xᵢ) = 1 | free support vector |
| C | inside the margin or misclassified, yᵢf(xᵢ) ≤ 1 | bounded support vector |

Only support vectors (α > 0) appear in f, which is where the name comes from. The intercept follows from any free support vector: yᵢf(xᵢ) = 1 gives b = yᵢ − Σⱼ αⱼyⱼ(xⱼ·xᵢ).

### The kernel trick

The data enter the dual and the classifier *only* through inner products xᵢ·xⱼ. Replace every inner product by a kernel K(x, z) = φ(x)·φ(z) for some feature map φ, and you train a linear SVM in φ-space without ever computing φ. Example in two dimensions: for K(x, z) = (x·z + 1)²,

```text
φ(x) = (1, √2·x1, √2·x2, x1², x2², √2·x1·x2)
```

and expanding (x1z1 + x2z2 + 1)² gives exactly φ(x)·φ(z). A degree-p polynomial kernel in d dimensions corresponds to all monomials up to degree p, a number of features that grows like dᵖ, while K costs only one d-dimensional inner product. The Gaussian (RBF) kernel

```text
K(x, z) = exp(-γ ‖x - z‖²)
```

corresponds to an infinite-dimensional φ. Its γ sets how fast similarity decays with distance: large γ means each support vector influences only its close neighbourhood, so the boundary can wiggle around individual points. A symmetric function K is a valid kernel (some φ exists) exactly when every kernel matrix it produces, for any finite set of points, is positive semidefinite (chapter 7.3 proves this and builds the feature space).

### Solving the dual: SMO in one paragraph

The dual is a quadratic program with a box constraint and one equality constraint. Changing a single αᵢ would break Σαᵢyᵢ = 0, so SMO changes *two* at a time, αᵢ by +yᵢd and αⱼ by −yⱼd, which keeps the equality. Along that direction the objective is a one-dimensional quadratic with an exact minimizer, clipped to the box. Which pair? Write G = Qα − 1 for the gradient of the (minimized) dual, with Q_ij = yᵢyⱼK(xᵢ, xⱼ). The KKT conditions hold exactly when the largest value of −yₜGₜ over points that can move "up" is no bigger than the smallest over points that can move "down"; the **maximal violating pair** is the pair achieving these two extremes, and the algorithm stops when the gap is below a tolerance. The maximal violating pair is the first-order rule of [Keerthi et al. (2001)](#references). LIBSVM, the library behind scikit-learn's `SVC`, keeps the first index but picks the second with second-order information (the partner that most decreases the objective), which converges in fewer steps ([Fan et al. 2005; Chang and Lin 2011](#references)). Both stop at the same KKT tolerance and reach the same optimum.

### The dual as a closest-points problem

In the hard-margin dual the constraints Σαᵢyᵢ = 0 and αᵢ ≥ 0 split the multipliers into two groups with equal sums, say Σ_{i:y=+1} αᵢ = Σ_{j:y=−1} αⱼ = s. Divide by s: the positive-class weights aᵢ = αᵢ/s are non-negative and sum to 1, so p₊ = Σ aᵢxᵢ is a point of the **convex hull** of the positive points, and likewise p₋ for the negatives. Then w = Σαᵢyᵢxᵢ = s(p₊ − p₋), and the dual objective becomes a function of ‖p₊ − p₋‖². Solving the dual is the same as finding the **closest pair of points between the two convex hulls**:

```text
minimize ‖p₊ − p₋‖²   over   p₊ ∈ hull(positive points),  p₋ ∈ hull(negative points).
```

The hyperplane is the perpendicular bisector of the segment from p₋ to p₊: w is proportional to p₊ − p₋ and the margin 1/‖w‖ is half the distance ‖p₊ − p₋‖/2. Only the points with nonzero weight, the support vectors, are on the faces of the hulls nearest each other. If the hulls overlap the data are not separable and the problem has no solution. The soft-margin SVM caps each weight, 0 ≤ aᵢ ≤ U, with U = C/s, which shrinks each hull toward its centre (a **reduced convex hull**); for small enough U the reduced hulls are disjoint even when the data overlap, and the same closest-points picture applies to them.

### SVMs as standard-form quadratic programs

A **quadratic program** (QP) minimizes ½zᵀQz + cᵀz subject to Gz ≤ h and Az = e, with Q positive semidefinite. Collect the soft-margin primal's variables as z = (w, b, ξ) ∈ ℝ^{d+1+n}. Then

```text
Q = [[I_d, 0, 0], [0, 0, 0], [0, 0, 0]],      c = (0, 0, C·1),
G = [[−diag(y)X, −y, −I_n], [0, 0, −I_n]],    h = (−1, 0),
```

where the first block row of G encodes yᵢ(w·xᵢ + b) + ξᵢ ≥ 1 and the second ξᵢ ≥ 0. Q is only semidefinite because b and ξ carry no quadratic term. The dual is a QP in the n variables α with Q = (yyᵀ) ∘ K (K the Gram matrix of the kernel), c = −1, box constraints 0 ≤ αᵢ ≤ C and the single equality yᵀα = 0.

**Which one to solve.** The primal has d + 1 + n variables and the dual n; but the primal can be reduced to d + 1 unknowns with the hinge loss (the subgradient method of Step 2), and its cost scales with d, so it suits a linear kernel with d ≪ n. The dual touches the data only through the Gram matrix, which is what makes kernels possible, so it is the choice for non-linear kernels or for d ≫ n. In scikit-learn, `LinearSVC` (LIBLINEAR, coordinate descent in the primal or dual) is the linear specialist, and `SVC` (LIBSVM, SMO in the dual) handles kernels.

## Build it

The code is in [`src/svm_scratch.py`](src/svm_scratch.py).

### Step 1: a hard margin you can check by hand

Four points: (1, 1) and (2, 3) labelled +1, (−1, −1) and (−2, −1) labelled −1. The two closest opposite points are (1, 1) and (−1, −1), 2√2 apart, so the widest strip is the one perpendicular to (1, 1) through the origin: w = (0.5, 0.5), b = 0, margin width 2/‖w‖ = 2√2 ≈ 2.828. A very large C makes the soft-margin SVM behave like the hard-margin one.

```python
import numpy as np
from sklearn.svm import SVC

X4 = np.array([[1.0, 1.0], [2.0, 3.0], [-1.0, -1.0], [-2.0, -1.0]])
y4 = np.array([1, 1, -1, -1])
hard = SVC(kernel="linear", C=1e6).fit(X4, y4)
w = hard.coef_[0]
print("w =", w.round(4), " b =", round(float(hard.intercept_[0]), 4) + 0.0)  # + 0.0 turns -0.0 into 0.0
print("margin width 2/||w|| =", round(2 / np.linalg.norm(w), 4))
print("support vectors:", hard.support_vectors_.tolist())
print("y * f(x):", (y4 * hard.decision_function(X4)).round(4))
```

Expected output:

```text
w = [0.5 0.5]  b = 0.0
margin width 2/||w|| = 2.8284
support vectors: [[-1.0, -1.0], [1.0, 1.0]]
y * f(x): [1.  2.5 1.  1.5]
```

The two support vectors sit exactly on the margin (y·f = 1). The other two points have margins 2.5 and 1.5 and could be moved anywhere outside the strip without changing the answer.

### Step 2: a linear soft-margin SVM by subgradient descent

`LinearSVMScratch` minimizes (λ/2)‖w‖² + (1/n)Σ hinge with λ = 1/(nC). That is the C-form objective divided by nC, so it has the same minimizer, and the scaling lets us use the Pegasos step size ηₜ = 1/(λt) for λ-strongly convex objectives ([Shalev-Shwartz et al. 2011](#references)). The guarantee is for w without an intercept; with an unpenalized b it is a heuristic that works well here. Each iteration:

```text
active = rows with y_i (w·x_i + b) < 1
grad_w = λ w - (1/n) Σ_active y_i x_i
grad_b =     - (1/n) Σ_active y_i
w, b  <- w - η_t grad_w,  b - η_t grad_b
```

SVMs depend on distances, so standardize features first.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from svm_scratch import LinearSVMScratch, primal_objective

X, y01 = load_breast_cancer(return_X_y=True)
y = np.where(y01 == 1, 1, -1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

C = 0.1
svm = LinearSVMScratch(C=C, n_iter=5000).fit(X_train_s, y_train)
for t in [1, 10, 100, 1000, 5000]:
    print(f"iteration {t:>4}: objective {svm.objective_[t - 1]:10.4f}")
print(f"test accuracy: {(svm.predict(X_test_s) == y_test).mean():.4f}")
```

Expected output:

```text
iteration    1: objective  7666.5305
iteration   10: objective    83.8118
iteration  100: objective     8.8186
iteration 1000: objective     3.1967
iteration 5000: objective     3.1473
test accuracy: 0.9510
```

The first step is huge (η₁ = 1/λ = nC ≈ 43) and overshoots; after that the objective falls steadily. Subgradient methods converge slowly near the optimum, which is why libraries use dual coordinate methods instead.

### Step 3: kernels and the feature map

Check the degree-2 identity numerically, then build our kernels' matrices.

```python
from svm_scratch import polynomial_kernel, rbf_kernel

def phi(x):
    x1, x2 = x
    r2 = np.sqrt(2)
    return np.array([1, r2 * x1, r2 * x2, x1 ** 2, x2 ** 2, r2 * x1 * x2])

a, z = np.array([0.5, -1.0]), np.array([2.0, 3.0])
print("phi(a).phi(z)      =", round(float(phi(a) @ phi(z)), 6))
print("(a.z + 1)^2        =", round(float((a @ z + 1) ** 2), 6))
print("polynomial_kernel  =", round(float(polynomial_kernel(a[None], z[None], degree=2)[0, 0]), 6))
K = rbf_kernel(X_train_s[:5], X_train_s[:5], gamma=0.05)
print("RBF kernel matrix: symmetric", np.allclose(K, K.T), ", min eigenvalue", round(float(np.linalg.eigvalsh(K).min()), 6))
```

Expected output:

```text
phi(a).phi(z)      = 1.0
(a.z + 1)^2        = 1.0
polynomial_kernel  = 1.0
RBF kernel matrix: symmetric True , min eigenvalue 0.189476
```

Here a·z = 1 − 3 = −2, so (a·z + 1)² = 1, and the six explicit features give the same number.

### Step 4: a kernel SVM with SMO

Two interleaved half-moons cannot be separated by a line. `KernelSVMScratch` solves the dual with the maximal-violating-pair SMO described above.

```python
from sklearn.datasets import make_moons
from svm_scratch import KernelSVMScratch

Xm, ym01 = make_moons(n_samples=200, noise=0.2, random_state=0)
ym = np.where(ym01 == 1, 1, -1)
ksvm = KernelSVMScratch(C=1.0, kernel="rbf", gamma=1.0, tol=1e-6).fit(Xm, ym)
alpha = ksvm.alpha_
print(f"SMO steps: {ksvm.n_iter_}, support vectors: {len(ksvm.support_)} of {len(ym)}")
print(f"free (0 < alpha < C): {np.sum((alpha > 1e-8) & (alpha < 1 - 1e-8))}, at bound C: {np.sum(alpha >= 1 - 1e-8)}")
print("sum alpha_i y_i is zero:", abs(alpha @ ym) < 1e-12)
print(f"training accuracy: {(ksvm.predict(Xm) == ym).mean():.3f}")
```

Expected output:

```text
SMO steps: 124, support vectors: 51 of 200
free (0 < alpha < C): 7, at bound C: 44
sum alpha_i y_i is zero: True
training accuracy: 0.950
```

Only about a quarter of the points carry the model. The 44 points at the bound α = C are inside the margin or misclassified; the 7 free ones lie exactly on it. The equality constraint Σαᵢyᵢ = 0 holds to rounding error because every SMO step preserves it.

### Step 5: the traditional formulation and the QP give the same margin

Forty separable points in the plane. Solve the unit-norm formulation (with a general constrained optimizer) and the convex QP, and compare with a hard-margin `SVC`.

```python
from sklearn.datasets import make_blobs
from svm_scratch import distance_to_hyperplane, hard_margin_qp, max_margin_unit_norm

Xs, ys01 = make_blobs(40, centers=[[-2, -1], [2, 1.5]], cluster_std=0.8, random_state=0)
ys = np.where(ys01 == 1, 1, -1)
w_u, b_u, r_u = max_margin_unit_norm(Xs, ys)
w_q, b_q = hard_margin_qp(Xs, ys)
sv = SVC(kernel="linear", C=1e6, tol=1e-8).fit(Xs, ys)
print("unit-norm form : direction", np.round(w_u, 4), " margin r =", round(r_u, 4))
print("QP form        : direction", np.round(w_q / np.linalg.norm(w_q), 4), " margin 1/||w|| =", round(1 / np.linalg.norm(w_q), 4))
print("SVC (C = 1e6)  : direction", np.round(sv.coef_[0] / np.linalg.norm(sv.coef_[0]), 4), " margin 1/||w|| =", round(1 / np.linalg.norm(sv.coef_[0]), 4))
d = distance_to_hyperplane(Xs, w_q, b_q)
print("smallest signed distance times label:", round(float((ys * d).min()), 4), " (equals the margin)")
```

Expected output:

```text
unit-norm form : direction [0.9056 0.4241]  margin r = 0.9161
QP form        : direction [0.9056 0.4241]  margin 1/||w|| = 0.9161
SVC (C = 1e6)  : direction [0.9056 0.4241]  margin 1/||w|| = 0.9161
smallest signed distance times label: 0.9161  (equals the margin)
```

The traditional and the rescaled forms are the same problem: the QP's direction and margin match the unit-norm solution, and the minimum of y·(distance to the hyperplane) is the margin itself.

### Step 6: the closest points between the convex hulls

```python
from svm_scratch import closest_hull_points

p_pos, p_neg, a, b_ = closest_hull_points(Xs[ys > 0], Xs[ys < 0])
gap = p_pos - p_neg
print("closest points  :", np.round(p_pos, 3), np.round(p_neg, 3))
print("direction of p+ - p-:", np.round(gap / np.linalg.norm(gap), 4), " (the SVM direction above)")
print("half the distance:", round(float(np.linalg.norm(gap) / 2), 4), " (the margin)")
print("points with positive weight:", int((a > 1e-6).sum()), "+", int((b_ > 1e-6).sum()), "| support vectors in SVC:", len(sv.support_))

# Overlapping classes: the soft margin is the reduced hull with weights capped at U = C_soft / s.
Xo, yo01 = make_blobs(60, centers=[[-1, -0.5], [1, 0.8]], cluster_std=1.2, random_state=1)
yo = np.where(yo01 == 1, 1, -1)
C_soft = 1.0
soft = SVC(kernel="linear", C=C_soft, tol=1e-8).fit(Xo, yo)
dual = soft.dual_coef_[0]
s_sum = dual[dual > 0].sum()
q_pos, q_neg, _, _ = closest_hull_points(Xo[yo > 0], Xo[yo < 0], upper=C_soft / s_sum)
print("sum of positive-class multipliers s =", round(float(s_sum), 3), " cap U = C/s =", round(float(C_soft / s_sum), 4))
print("s * (p+ - p-):", np.round(s_sum * (q_pos - q_neg), 4), " SVC w:", np.round(soft.coef_[0], 4))
```

Expected output:

```text
closest points  : [0.886 0.953] [-0.774  0.175]
direction of p+ - p-: [0.9056 0.4241]  (the SVM direction above)
half the distance: 0.9161  (the margin)
points with positive weight: 2 + 1 | support vectors in SVC: 3
sum of positive-class multipliers s = 8.144  cap U = C/s = 0.1228
s * (p+ - p-): [1.1255 0.6644]  SVC w: [1.1255 0.6644]
```

The segment between the hulls points along the SVM normal and has length twice the margin. For the overlapping data, rescaling the reduced-hull difference by s recovers the soft-margin weight vector.

### Step 7: both SVM programs as generic QPs

```python
from sklearn.svm import LinearSVC
from svm_scratch import soft_margin_dual_qp, soft_margin_primal_qp

w_p, b_p, xi = soft_margin_primal_qp(Xo, yo, C_soft)
alpha = soft_margin_dual_qp(Xo @ Xo.T, yo, C_soft)
w_d = (alpha * yo) @ Xo
free = (alpha > 1e-6) & (alpha < C_soft - 1e-6)
b_d = float(np.mean(yo[free] - Xo[free] @ w_d))
lin = LinearSVC(C=C_soft, loss="hinge", max_iter=200_000, tol=1e-10).fit(Xo, yo)
print("primal QP : w =", np.round(w_p, 4), " b =", round(b_p, 4))
print("dual QP   : w =", np.round(w_d, 4), " b =", round(b_d, 4))
print("SVC       : w =", np.round(soft.coef_[0], 4), " b =", round(float(soft.intercept_[0]), 4))
print("LinearSVC : w =", np.round(lin.coef_[0], 4), " b =", round(float(lin.intercept_[0]), 4))
print("all four agree to 1e-3:", all(np.allclose(w, soft.coef_[0], atol=1e-3) for w in (w_p, w_d, lin.coef_[0])))
print("primal objective", round(float(0.5 * w_p @ w_p + C_soft * xi.sum()), 4), "= dual objective", round(float(alpha.sum() - 0.5 * w_d @ w_d), 4))
```

Expected output:

```text
primal QP : w = [1.1255 0.6644]  b = -0.1967
dual QP   : w = [1.1255 0.6644]  b = -0.1967
SVC       : w = [1.1255 0.6644]  b = -0.1967
LinearSVC : w = [1.1255 0.6644]  b = -0.1967
all four agree to 1e-3: True
primal objective 15.4343 = dual objective 15.4343
```

Strong duality: the primal and dual objectives agree. Both QP routes, SMO inside `SVC` and LIBLINEAR's solver reach the same hyperplane.

### Step 8: one versus one and one versus rest, built from a binary SVM

Our wrappers in `svm_extras.py` take a factory for a binary classifier. We use `SVC(kernel="linear")` as the base, so we can compare with scikit-learn's own wrappers `OneVsOneClassifier` and `OneVsRestClassifier`, and with `SVC`'s built-in handling of three classes. The data are the first six features of the wine data (three classes, standardized), with 40% held out. The small number of features keeps the problem from being trivial.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from svm_extras import OneVsOneScratch, OneVsRestScratch

Xw, yw = load_wine(return_X_y=True)
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw[:, :6], yw, test_size=0.4, random_state=0, stratify=yw)
scw = StandardScaler().fit(Xw_tr)
Xw_tr, Xw_te = scw.transform(Xw_tr), scw.transform(Xw_te)
base = lambda: SVC(kernel="linear", C=1.0)

ovo = OneVsOneScratch(base).fit(Xw_tr, yw_tr)
ovr = OneVsRestScratch(base).fit(Xw_tr, yw_tr)
sk_ovo = OneVsOneClassifier(base()).fit(Xw_tr, yw_tr)
sk_ovr = OneVsRestClassifier(base()).fit(Xw_tr, yw_tr)
svc3 = SVC(kernel="linear", C=1.0).fit(Xw_tr, yw_tr)

print("pairwise models:", len(ovo.models_), " one-vs-rest models:", len(ovr.models_))
votes, _ = ovo.votes(Xw_te)
print("votes for the first test point (classes 0, 1, 2):", votes[0], " true class:", yw_te[0])
for name, model in [("our OvO", ovo), ("OneVsOneClassifier", sk_ovo), ("SVC (built-in OvO)", svc3),
                    ("our OvR", ovr), ("OneVsRestClassifier", sk_ovr)]:
    print(f"{name:<20} test accuracy {np.mean(model.predict(Xw_te) == yw_te):.3f}")
print("our OvO equals OneVsOneClassifier:", np.array_equal(ovo.predict(Xw_te), sk_ovo.predict(Xw_te)))
print("our OvR equals OneVsRestClassifier:", np.array_equal(ovr.predict(Xw_te), sk_ovr.predict(Xw_te)))
print("test points where SVC's own OvO differs from ours:", int(np.sum(svc3.predict(Xw_te) != ovo.predict(Xw_te))))
```

Expected output:

```text
pairwise models: 3  one-vs-rest models: 3
votes for the first test point (classes 0, 1, 2): [1. 2. 0.]  true class: 1
our OvO              test accuracy 0.903
OneVsOneClassifier   test accuracy 0.903
SVC (built-in OvO)   test accuracy 0.903
our OvR              test accuracy 0.944
OneVsRestClassifier  test accuracy 0.944
our OvO equals OneVsOneClassifier: True
our OvR equals OneVsRestClassifier: True
test points where SVC's own OvO differs from ours: 1
```

Both of our reductions reproduce scikit-learn's wrappers exactly. With three classes there are three pairwise models and three one-versus-rest models, and each test point collects three votes. The two schemes can reach different accuracies on the same data: they train different binary problems. Neither is uniformly better, and with K = 3 the cost difference is small. With K = 100, OvO trains 4,950 models on small subsets while OvR trains 100 on everything, and which is cheaper depends on the solver, since SVM training time grows faster than linearly with the number of rows. `SVC` agrees with our OvO except at the number of points printed on the last line: it resolves vote ties its own way, and a tie is where identical pairwise models can still disagree.

### Step 9: loss values, and a support vector regression

First the numbers behind "hinge versus logistic". For margins y·f from −2 to 3:

```python
from svm_extras import epsilon_insensitive_loss, logistic_loss, zero_one_loss

margins = np.arange(-2, 4)
print("margin       " + "".join(f"{m:>7}" for m in margins))
print("zero-one     " + "".join(f"{v:>7.2f}" for v in zero_one_loss(margins)))
print("hinge        " + "".join(f"{v:>7.2f}" for v in np.maximum(0, 1 - margins)))
print("logistic     " + "".join(f"{v:>7.2f}" for v in logistic_loss(margins)))
```

Expected output:

```text
margin            -2     -1      0      1      2      3
zero-one        1.00   1.00   1.00   0.00   0.00   0.00
hinge           3.00   2.00   1.00   0.00   0.00   0.00
logistic        2.13   1.31   0.69   0.31   0.13   0.05
```

Wrong on the left (margin < 0), both losses are close to linear and similar in size. At margin 1 the hinge loss is exactly 0, while the logistic loss is still 0.31 and only tends to 0 as the margin grows. A point with margin 3 costs nothing under the hinge loss and still costs 0.05 under logistic loss.

Now support vector regression on a noisy sine, with four tube widths:

```python
from sklearn.svm import SVR

r_sv = np.random.default_rng(0)
x_sv = np.sort(r_sv.uniform(0, 6, 80))
y_sv = np.sin(x_sv) + 0.15 * r_sv.standard_normal(80)
print(f"{'epsilon':>7} {'#SV':>4} {'share inside tube':>18} {'sd of fitted values':>20}")
for eps in [0.05, 0.2, 0.5, 3.0]:
    svr = SVR(kernel="rbf", C=10, gamma=1, epsilon=eps).fit(x_sv[:, None], y_sv)
    resid = y_sv - svr.predict(x_sv[:, None])
    outside_sv = np.ones(80, bool)
    outside_sv[svr.support_] = False
    assert np.all(np.abs(resid[outside_sv]) <= eps + 1e-6)          # non-support points are inside the tube
    print(f"{eps:>7} {len(svr.support_):>4} {np.mean(np.abs(resid) <= eps + 1e-6):>18.2f} "
          f"{svr.predict(x_sv[:, None]).std():>20.3f}")
print("mean epsilon-insensitive loss at eps = 0.2:",
      round(float(epsilon_insensitive_loss(y_sv - SVR(kernel="rbf", C=10, gamma=1, epsilon=0.2).fit(x_sv[:, None], y_sv).predict(x_sv[:, None]), 0.2).mean()), 3))
```

Expected output:

```text
epsilon  #SV  share inside tube  sd of fitted values
   0.05   55               0.39                0.688
    0.2   17               0.85                0.715
    0.5    4               0.95                0.486
    3.0    0               1.00                0.000
mean epsilon-insensitive loss at eps = 0.2: 0.003
```

As ε grows, fewer points are support vectors (55 of 80, 17, 4, then none) and more residuals fall inside the tube. At ε = 3, wider than any residual of a constant fit, nothing is penalized, no point is a support vector, and the fitted function is flat (standard deviation 0). The assert inside the loop checks the property that defines the tube: every point that is not a support vector lies inside it.

### Step 10: more features than rows

With p much larger than n a linear classifier can separate any labels. We draw n = 60 samples with p = 2,000 "gene" features. Only the first 50 features differ between the classes (their mean shifts by ±0.3), the other 1,950 are noise. Then we test on 2,000 fresh samples.

```python
rg = np.random.default_rng(0)
n_g, p_g, informative = 60, 2000, 50


def make_genes(n):
    labels = rg.integers(0, 2, n)
    data = rg.standard_normal((n, p_g))
    data[:, :informative] += 0.3 * (2 * labels[:, None] - 1)
    return data, labels


Xg, yg = make_genes(n_g)
Xg_new, yg_new = make_genes(2000)
for C_g in [0.001, 1.0, 1000.0]:
    clf_g = SVC(kernel="linear", C=C_g).fit(Xg, yg)
    print(f"C = {C_g:>7}: train accuracy {clf_g.score(Xg, yg):.3f}, test accuracy {clf_g.score(Xg_new, yg_new):.3f}, "
          f"support vectors {len(clf_g.support_)} of {n_g}")
oracle = SVC(kernel="linear", C=1.0).fit(Xg[:, :informative], yg)
print(f"same model on only the {informative} informative features: "
      f"test accuracy {oracle.score(Xg_new[:, :informative], yg_new):.3f}")
```

Expected output:

```text
C =   0.001: train accuracy 1.000, test accuracy 0.708, support vectors 60 of 60
C =     1.0: train accuracy 1.000, test accuracy 0.708, support vectors 60 of 60
C =  1000.0: train accuracy 1.000, test accuracy 0.708, support vectors 60 of 60
same model on only the 50 informative features: test accuracy 0.957
```

The training accuracy is 1.0 for every C: with 2,000 features and 60 points the classes are separable by chance, every point becomes a support vector, and the training score says nothing about quality. The test accuracy is far lower, and it is identical for the three values of C in this run, so tuning C does not rescue the model. Restricting to the informative features raises the test accuracy, which is the argument for feature selection or strong regularization when p is much larger than n (see [6.4](../04-regularization/README.md) for the lasso on the same kind of data). Report test accuracy from data the model never saw, never the training score.

## Use it

### SVC and LinearSVC

`sklearn.svm.SVC` wraps LIBSVM (the dual with SMO, any kernel). `sklearn.svm.LinearSVC` wraps LIBLINEAR, a coordinate-descent solver for linear SVMs that scales to millions of rows ([Fan et al. 2008](#references)). Two defaults of `LinearSVC` differ from the textbook SVM: it uses the **squared** hinge loss unless you pass `loss="hinge"`, and it penalizes the intercept as if it were one more weight. So its solution is close to, but not exactly, the one above.

```python
from sklearn.svm import LinearSVC

svc_lin = SVC(kernel="linear", C=C, tol=1e-6).fit(X_train_s, y_train)
lsvc = LinearSVC(C=C, loss="hinge", max_iter=100_000, tol=1e-8).fit(X_train_s, y_train)
print(f"{'model':<26} {'objective':>10} {'test acc':>9}")
for name, wv, bv, pred in [
    ("ours (subgradient)", svm.coef_, svm.intercept_, svm.predict(X_test_s)),
    ("SVC linear (exact dual)", svc_lin.coef_[0], svc_lin.intercept_[0], svc_lin.predict(X_test_s)),
    ("LinearSVC, hinge", lsvc.coef_[0], lsvc.intercept_[0], lsvc.predict(X_test_s)),
]:
    print(f"{name:<26} {primal_objective(wv, bv, X_train_s, y_train, C):>10.4f} {(pred == y_test).mean():>9.4f}")
print(f"correlation of our w with SVC's w: {np.corrcoef(svm.coef_, svc_lin.coef_[0])[0, 1]:.4f}")
```

Expected output:

```text
model                       objective  test acc
ours (subgradient)             3.1472    0.9510
SVC linear (exact dual)        3.1453    0.9580
LinearSVC, hinge               3.1490    0.9510
correlation of our w with SVC's w: 0.9987
```

Our objective (the best iterate, slightly below the last one printed in Step 2) is within 0.1% of the exact optimum, and the weight vectors point in almost the same direction. `LinearSVC` is slightly higher on this objective because it optimizes a slightly different one (penalized intercept). The one-point difference in test accuracy (143 test rows) is within noise.

Now compare our SMO solution with `SVC` on the moons. `SVC` stores αᵢyᵢ for the support vectors in `dual_coef_`, so we can also rebuild its decision function by hand from the dual formula f(x) = Σ αᵢyᵢK(xᵢ, x) + b.

```python
sk = SVC(C=1.0, kernel="rbf", gamma=1.0, tol=1e-6).fit(Xm, ym)
print("same support vectors:", np.array_equal(np.sort(sk.support_), ksvm.support_))
print(f"max |alpha y| difference: {np.abs(np.sort(sk.dual_coef_[0]) - np.sort(ksvm.dual_coef_)).max():.1e}")
print(f"max decision-function difference: {np.abs(sk.decision_function(Xm) - ksvm.decision_function(Xm)).max():.1e}")
by_hand = rbf_kernel(Xm, sk.support_vectors_, gamma=1.0) @ sk.dual_coef_[0] + sk.intercept_[0]
print(f"SVC rebuilt from its dual: max difference {np.abs(by_hand - sk.decision_function(Xm)).max():.1e}")
```

Expected output:

```text
same support vectors: True
max |alpha y| difference: 9.2e-07
max decision-function difference: 3.7e-07
SVC rebuilt from its dual: max difference 7.8e-15
```

### Choosing C and γ

The two hyperparameters of an RBF SVM work together: C controls how much violations cost, γ how local each support vector's influence is. Tune both on a log grid with cross-validation.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

Xm_test, ym_test01 = make_moons(n_samples=1000, noise=0.2, random_state=1)
ym_test = np.where(ym_test01 == 1, 1, -1)
print(f"{'gamma':>6} {'train acc':>9} {'test acc':>8} {'#SV':>4}")
for g in [0.1, 1, 10, 100]:
    m = SVC(C=1.0, gamma=g).fit(Xm, ym)
    print(f"{g:>6} {m.score(Xm, ym):>9.3f} {m.score(Xm_test, ym_test):>8.3f} {len(m.support_):>4}")

grid = GridSearchCV(SVC(), {"C": [0.1, 1, 10, 100], "gamma": [0.1, 1, 10]}, cv=5).fit(Xm, ym)
print("best:", grid.best_params_, f"test acc {grid.score(Xm_test, ym_test):.3f}")
```

Expected output:

```text
 gamma train acc test acc  #SV
   0.1     0.835    0.857   89
     1     0.950    0.954   51
    10     0.980    0.960   74
   100     0.990    0.940  182
best: {'C': 100, 'gamma': 1} test acc 0.967
```

At γ = 0.1 the kernel is so wide that the boundary is almost linear (underfit). At γ = 100 each support vector influences only a tiny neighbourhood: training accuracy 0.99, 182 of 200 points are support vectors, and test accuracy drops (overfit). The joint search picks γ = 1 with a large C.

### Scaling is not optional

```python
raw = SVC().fit(X_train, y_train).score(X_test, y_test)
scaled = make_pipeline(StandardScaler(), SVC()).fit(X_train, y_train).score(X_test, y_test)
print(f"RBF SVC on raw features: {raw:.4f}, after StandardScaler: {scaled:.4f}")
```

Expected output:

```text
RBF SVC on raw features: 0.9161, after StandardScaler: 0.9580
```

In the raw breast cancer data, "worst area" is in the thousands while "smoothness" is around 0.1, so the RBF distance is almost entirely the area feature. Put the scaler inside a pipeline so cross-validation fits it on training folds only.

## Common mistakes

- **Forgetting to scale features.** Both the margin and the RBF kernel are distance based. One large-valued feature dominates, as the last example showed.
- **Tuning C and γ separately.** Their effects interact; search them jointly on a log scale.
- **Reading `decision_function` as a probability.** It is a signed, scaled distance to the boundary. `SVC(probability=True)` fits a separate calibration (Platt scaling with internal cross-validation), which is slow and can disagree with `predict`.
- **Using kernel SVC on large n.** Training cost grows between quadratically and cubically in n and the kernel matrix alone is n². Beyond tens of thousands of rows use `LinearSVC`, `SGDClassifier(loss="hinge")`, or a kernel approximation (`Nystroem`, `RBFSampler`) plus a linear model.
- **Assuming `LinearSVC` and `SVC(kernel="linear")` give the same model.** Different losses by default (squared hinge versus hinge) and a penalized intercept make them differ slightly.

## Summary

- Hard margin: minimize ½‖w‖² subject to yᵢ(w·xᵢ + b) ≥ 1; the margin width is 2/‖w‖.
- Soft margin: minimize ½‖w‖² + C Σ max(0, 1 − yᵢf(xᵢ)), the hinge loss; C trades margin width against violations.
- Dual: maximize Σαᵢ − ½ΣΣ αᵢαⱼyᵢyⱼ K(xᵢ, xⱼ) with 0 ≤ αᵢ ≤ C and Σαᵢyᵢ = 0; f(x) = Σ αᵢyᵢK(xᵢ, x) + b, and only support vectors (α > 0) matter.
- Kernel trick: the dual needs only inner products, so replacing them by K(x, z) = φ(x)·φ(z) trains a linear classifier in a huge feature space at the cost of K.
- In practice: scale features, tune C and γ jointly, use `LinearSVC` or SGD for large linear problems.
- Loss plus penalty is a shared template: ridge, lasso, logistic regression, the SVM (hinge loss) and support vector regression (ε-insensitive loss) differ only in the loss and the penalty. Hinge loss is exactly 0 beyond margin 1, logistic loss never is (Step 9).
- Multi-class SVMs reduce to binary ones: one versus one trains K(K − 1)/2 pairwise classifiers and takes a vote; one versus rest trains K classifiers and takes the largest decision value. `SVC` uses OvO, `LinearSVC` uses OvR (Step 8).
- With p much larger than n, a linear SVM always reaches training accuracy 1.0, so only held-out accuracy is informative (Step 10).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Boser, B. E., Guyon, I. M., Vapnik, V. N. (1992). A training algorithm for optimal margin classifiers. *Proceedings of the Fifth Annual Workshop on Computational Learning Theory (COLT)*, 144–152. https://doi.org/10.1145/130385.130401
- Cortes, C., Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297. https://doi.org/10.1007/BF00994018
- Platt, J. C. (1998). Sequential minimal optimization: a fast algorithm for training support vector machines. Microsoft Research Technical Report MSR-TR-98-14.
- Keerthi, S. S., Shevade, S. K., Bhattacharyya, C., Murthy, K. R. K. (2001). Improvements to Platt's SMO algorithm for SVM classifier design. *Neural Computation*, 13(3), 637–649. https://doi.org/10.1162/089976601300014493
- Fan, R.-E., Chen, P.-H., Lin, C.-J. (2005). Working set selection using second order information for training support vector machines. *Journal of Machine Learning Research*, 6, 1889–1918.
- Chang, C.-C., Lin, C.-J. (2011). LIBSVM: a library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 27. https://doi.org/10.1145/1961189.1961199
- Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., Lin, C.-J. (2008). LIBLINEAR: a library for large linear classification. *Journal of Machine Learning Research*, 9, 1871–1874.
- Shalev-Shwartz, S., Singer, Y., Srebro, N., Cotter, A. (2011). Pegasos: primal estimated sub-gradient solver for SVM. *Mathematical Programming*, 127(1), 3–30. https://doi.org/10.1007/s10107-010-0420-4
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Chapter 9, "Support Vector Machines".
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Chapter 12, "Classification with Support Vector Machines", including Sections 12.2.4 (the convex-hull view) and 12.5 (the QP form).
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Sections 9.4 (SVMs with more than two classes), 9.5 (relationship to logistic regression) and 9.6 (lab).
