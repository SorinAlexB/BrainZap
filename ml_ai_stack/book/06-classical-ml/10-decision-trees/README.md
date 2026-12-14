# 6.10 Decision trees

> Track: **Core** · Time: ~90 min · Prerequisites: [6.3 Bias, variance, and overfitting](../03-bias-variance-and-overfitting/README.md), [6.7 Cross-validation and hyperparameter tuning](../07-cross-validation-and-tuning/README.md), [3.14 Information theory: entropy, cross-entropy, KL](../../03-probability-and-statistics/14-information-theory/README.md)
>
> You will be able to: compute Gini, entropy and variance impurity by hand, implement the CART algorithm for classification and regression from scratch and match scikit-learn's trees, prune a tree by cost-complexity with cross-validation, and explain why single trees are interpretable but unstable.

**Origin.** Morgan and Sonquist published the first regression tree method, AID (Automatic Interaction Detection), for survey data in 1963 ([Loh 2014](#references) surveys the history). The method most libraries use today is CART, from the 1984 book by Breiman, Friedman, Olshen and Stone, which introduced binary splits chosen by impurity and pruning by cost-complexity. Independently, Quinlan developed ID3 (1986) and C4.5 (1993), which split on information gain ([references](#references)).

## Why this matters

Decision trees are the building block of the strongest models for tabular data: random forests ([6.11](../11-random-forests/README.md)) average hundreds of them and gradient boosting ([6.12](../12-gradient-boosting/README.md)) adds them up in sequence. Every knob of those libraries (`max_depth`, `min_samples_leaf`, `max_features`, `ccp_alpha`) is a knob of a single tree. A tree on its own is also one of the few models a domain expert can read line by line, which is why credit and medical rules are often still trees. And a tree with default settings memorizes its training set perfectly, so you need to know how to stop it.

## Intuition

A tree is a game of twenty questions. Each question looks at one feature and one threshold ("is minutes on site ≤ 4.5?"), and each answer sends you down one branch until you reach a leaf that makes a prediction.

Ten visitors of an online shop, with the minutes they spent on the site, the pages they viewed, and whether they bought something:

| visitor | minutes | pages | bought |
| --- | --- | --- | --- |
| A | 1 | 3 | no |
| B | 2 | 8 | no |
| C | 3 | 2 | no |
| D | 4 | 7 | no |
| E | 5 | 9 | yes |
| F | 6 | 4 | yes |
| G | 7 | 10 | no |
| H | 8 | 5 | yes |
| I | 9 | 1 | yes |
| J | 10 | 6 | no |

Which first question separates buyers from non-buyers best? "minutes ≤ 4.5" puts four visitors on the left, all non-buyers: that side is **pure**, nothing left to decide. The right side has 4 buyers and 2 non-buyers, still mixed. A split on pages cannot do as well; the best one, "pages ≤ 5.5", leaves both sides mixed (2 no and 3 yes, 4 no and 1 yes).

The algorithm makes this "how mixed is it" precise with an **impurity** score, tries every feature and every threshold, keeps the split that lowers impurity the most, and then asks the same question again inside each side. That is the whole algorithm: greedy, recursive, and one feature at a time.

```mermaid
flowchart TD
    R["10 visitors: 4 yes, 6 no<br/>minutes <= 4.5 ?"] -->|yes| L["4 visitors: all no<br/>predict no"]
    R -->|no| S["6 visitors: 4 yes, 2 no<br/>pages <= 5.5 ?"]
    S -->|yes| SL["3 visitors: all yes<br/>predict yes"]
    S -->|no| SR["3 visitors: 1 yes, 2 no<br/>split again"]
```

## The idea, precisely

### What a tree computes

A tree splits the feature space into J non-overlapping boxes R₁, ..., R_J, one per leaf, with sides parallel to the axes. Every point in box R_j gets the same prediction:

- **Classification:** the class proportions of the training points in R_j (that is `predict_proba`), and the majority class as the label.
- **Regression:** the mean of the training targets in R_j.

So a tree is a piecewise-constant function. Finding the best partition overall is hopeless: building an optimal binary decision tree is NP-complete ([Hyafil and Rivest 1976](#references)). CART builds the tree greedily instead, one split at a time, without looking ahead.

### Impurity

At a node with n training points, let p_k be the fraction that belong to class k (k = 1..K). Three ways to measure how mixed the node is:

```text
Gini impurity            G = 1 − Σ_k p_k²   =  Σ_k p_k (1 − p_k)
Entropy                  H = − Σ_k p_k log₂ p_k                (bits)
Misclassification error  E = 1 − max_k p_k
```

All three are 0 for a pure node and largest when the classes are equally mixed (for two classes: G = 0.5, H = 1 bit, E = 0.5 at p = 0.5). Gini has a direct reading: it is the probability that two points drawn at random (with replacement) from the node have different labels. Entropy measures, in bits, how much information is still missing, on average, to identify a point's label ([3.14](../../03-probability-and-statistics/14-information-theory/README.md)).

**Worked example.** At the root of the shop data, p(yes) = 0.4 and p(no) = 0.6:

```text
G(root) = 1 − (0.4² + 0.6²) = 1 − 0.52 = 0.48
```

Split "minutes ≤ 4.5": the left child (4 no) has G = 0; the right child (4 yes, 2 no) has G = 1 − ((4/6)² + (2/6)²) = 1 − 20/36 = 4/9 ≈ 0.444. Weight each child by its share of the points:

```text
weighted child impurity = (4/10)·0 + (6/10)·(4/9) = 0.267
impurity decrease       = 0.48 − 0.267 = 0.213
```

### Choosing a split

For a split of a node with n points into a left child with n_L points and a right child with n_R points, the **impurity decrease** is

```text
Δ = I(parent) − (n_L / n)·I(left) − (n_R / n)·I(right)
```

where I is the chosen impurity. CART picks the feature j and threshold t that maximize Δ, with "x_j ≤ t" going left. With entropy, Δ is called **information gain**, and it equals the mutual information between the split and the label.

Only thresholds between consecutive distinct values of a feature matter, because every threshold strictly between two neighbouring values gives the same partition. CART (and scikit-learn) uses their midpoint. So for one feature: sort the n values, then sweep from left to right, moving one point at a time from the right child to the left, and update the class counts of both sides. That costs O(n log n) for the sort plus O(n·K) for the sweep, done for every feature at every node.

**Why not grow with misclassification error?** It is not sensitive enough. Take a node with 50 positives and 50 negatives and two candidate splits:

| split | left child (pos, neg) | right child (pos, neg) | error | weighted Gini |
| --- | --- | --- | --- | --- |
| A | (40, 10) | (10, 40) | 0.20 | 0.320 |
| B | (50, 20) | (0, 30) | 0.20 | 0.286 |

Both make 20 mistakes, so error cannot choose. Gini prefers B, which creates a pure node that never needs to be split again. Gini and entropy are strictly concave in the proportions, so any split that changes the proportions in the children lowers them; error is piecewise linear and often stays flat. Use error, if at all, only for pruning.

### Regression trees

For a real-valued target the impurity of a node is the **variance** of its targets (mean squared error around the node mean ȳ):

```text
I(node) = (1/n) Σ_{i in node} (y_i − ȳ)²
```

The best constant for squared error is the mean, so leaves predict ȳ, and the impurity decrease is the reduction in variance. The same sweep works, with running sums of y and y² instead of class counts, since n·variance = Σ y² − (Σ y)²/n.

### When to stop

Grown until every leaf is pure, a tree fits its training data perfectly (unless two identical inputs have different labels) and has high variance. The usual pre-pruning controls, with scikit-learn's names and defaults:

| hyperparameter | stops splitting when | default |
| --- | --- | --- |
| `max_depth` | the node is at this depth | None (no limit) |
| `min_samples_split` | the node has fewer points than this | 2 |
| `min_samples_leaf` | a child would have fewer points than this | 1 |
| `max_leaf_nodes` | the tree already has this many leaves (grown best-first) | None |
| `min_impurity_decrease` | the best Δ, weighted by n/N, is smaller than this | 0 |

### Cost-complexity pruning

Pre-pruning is short-sighted: a split with little gain can enable a very good split below it (the classic case is XOR, where no single split helps but two do). CART's answer is to grow a large tree and then cut it back. For a tree T with leaf set leaves(T), define

```text
R(T)   = Σ_{leaves t} (n_t / N) · I(t)          total weighted leaf impurity
R_α(T) = R(T) + α · |leaves(T)|                 cost-complexity, α ≥ 0
```

α is a price per leaf. At α = 0 the full tree wins; as α grows, smaller subtrees win. Breiman et al. showed that the best subtree for every α can be found by **weakest-link pruning**. For each internal node t, compare keeping its subtree T_t with collapsing it into a leaf:

```text
g(t) = ( R(t) − R(T_t) ) / ( |leaves(T_t)| − 1 )
```

R(t) is the weighted impurity of t as a single leaf, R(T_t) that of its subtree's leaves. g(t) is the impurity saved per extra leaf; collapsing t pays off exactly when α ≥ g(t). Repeatedly collapse the node with the smallest g(t). The successive g values form an increasing sequence α₁ ≤ α₂ ≤ ..., and the trees between them form a nested sequence ending at the root alone. Choose α by cross-validation ([6.7](../07-cross-validation-and-tuning/README.md)). scikit-learn calls this `ccp_alpha` and uses R exactly as above with Gini, entropy or squared error as I.

### Feature importance

The **mean decrease in impurity** (MDI) of feature j adds up, over every node that splits on j, the impurity decrease weighted by the share of training points that reach the node, then normalizes so that all features sum to 1. It is cheap and comes for free with the tree, but it is measured on training data and favours features with many distinct values. Chapter [6.20](../20-interpretability/README.md) treats permutation importance, which avoids both problems.

## Build it

The code is in [`src/cart_scratch.py`](src/cart_scratch.py). `best_split` is the exhaustive search for one node; `DecisionTreeScratch` grows the tree recursively; `cost_complexity_path` and `prune` do weakest-link pruning.

### Step 1: impurity and every split of one feature

```python
import numpy as np
from cart_scratch import gini, entropy, best_split, DecisionTreeScratch

minutes = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
pages = np.array([3, 8, 2, 7, 9, 4, 10, 5, 1, 6], dtype=float)
bought = np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 0])
X_shop = np.column_stack([minutes, pages])

print(f"root: Gini {gini(np.bincount(bought)):.3f}, entropy {entropy(np.bincount(bought)):.3f} bits")
print("threshold  left(no,yes)  right(no,yes)  weighted Gini")
for t in [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]:
    left, right = bought[minutes <= t], bought[minutes > t]
    cl, cr = np.bincount(left, minlength=2), np.bincount(right, minlength=2)
    w = (len(left) * gini(cl) + len(right) * gini(cr)) / len(bought)
    print(f"{t:>9}  {str(cl.tolist()):>12}  {str(cr.tolist()):>13}  {w:>13.3f}")
print("best split over both features (feature, threshold, weighted Gini):", best_split(X_shop, bought, "gini", 2))
```

Expected output:

```text
root: Gini 0.480, entropy 0.971 bits
threshold  left(no,yes)  right(no,yes)  weighted Gini
      1.5        [1, 0]         [5, 4]          0.444
      2.5        [2, 0]         [4, 4]          0.400
      3.5        [3, 0]         [3, 4]          0.343
      4.5        [4, 0]         [2, 4]          0.267
      5.5        [4, 1]         [2, 3]          0.400
      6.5        [4, 2]         [2, 2]          0.467
best split over both features (feature, threshold, weighted Gini): (0, 4.5, 0.26666666666666666)
```

The 4.5 row is the hand calculation above. `best_split` also tried all nine thresholds on pages (the best there gives 0.400) and kept feature 0, minutes, at 4.5.

### Step 2: grow the tree

`DecisionTreeScratch._grow` makes a leaf, stops if the node is pure or a stopping rule fires, otherwise calls `best_split`, sends each row left or right, and recurses on both halves.

```python
shop_tree = DecisionTreeScratch(criterion="gini").fit(X_shop, bought)
print(shop_tree.export_text(["minutes", "pages"]))
print("training accuracy:", (shop_tree.predict(X_shop) == bought).mean())
```

Expected output:

```text
if minutes <= 4.50:
    predict 0  (n=4, proportions [1.0, 0.0])
else:
    if pages <= 5.50:
        predict 1  (n=3, proportions [0.0, 1.0])
    else:
        if minutes <= 6.00:
            predict 1  (n=1, proportions [0.0, 1.0])
        else:
            predict 0  (n=2, proportions [1.0, 0.0])
training accuracy: 1.0
```

The last split, "minutes ≤ 6", exists only to isolate visitor E (5 minutes, 9 pages, bought). With ten points that is harmless; on real data, splits like it are how a tree memorizes noise.

### Step 3: a regression tree is a staircase

Fit trees of increasing depth to a noisy sine wave and evaluate on fresh data from the same curve.

```python
rng = np.random.default_rng(0)
x_tr = np.sort(rng.uniform(0, 6, 200))
y_tr = np.sin(x_tr) + rng.normal(0, 0.3, 200)
x_te = rng.uniform(0, 6, 1000)
y_te = np.sin(x_te) + rng.normal(0, 0.3, 1000)

print("depth  leaves  train MSE  test MSE")
for depth in [1, 2, 3, 5, 8, None]:
    reg = DecisionTreeScratch(criterion="squared_error", max_depth=depth).fit(x_tr[:, None], y_tr)
    mse_tr = np.mean((reg.predict(x_tr[:, None]) - y_tr) ** 2)
    mse_te = np.mean((reg.predict(x_te[:, None]) - y_te) ** 2)
    print(f"{str(depth):>5}  {reg.n_leaves():>6}  {mse_tr:>9.3f}  {mse_te:>8.3f}")

stump = DecisionTreeScratch(criterion="squared_error", max_depth=2).fit(x_tr[:, None], y_tr)
print(stump.export_text(["x"]))
```

Expected output:

```text
depth  leaves  train MSE  test MSE
    1       2      0.170     0.177
    2       4      0.123     0.135
    3       8      0.098     0.124
    5      27      0.065     0.127
    8      95      0.026     0.160
 None     200      0.000     0.179
if x <= 2.99:
    if x <= 0.29:
        predict 0.04  (n=12)
    else:
        predict 0.71  (n=75)
else:
    if x <= 3.50:
        predict -0.19  (n=19)
    else:
        predict -0.75  (n=94)
```

The depth-2 tree is a four-step staircase: the first split is near π, where sin x changes sign, then each half is split once more, near x = 0.3 where the curve is still low and just after π where it is still close to 0. Training error falls with every extra level, test error is lowest at depth 3 and then rises: the U-shape of chapter [6.3](../03-bias-variance-and-overfitting/README.md). The noise variance is 0.3² = 0.09, so no model can get test MSE below about 0.09. The fully grown tree has one training point per leaf, so it predicts each new x with the noisy target of a nearby training point; its test error, 0.179, is close to 2 × 0.09, the error of copying one noisy value to predict another.

### Step 4: overfitting on real data

The breast cancer dataset has 569 tumours described by 30 measurements; the label says whether the tumour is malignant (0) or benign (1).

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.3,
                                          random_state=0, stratify=data.target)
print("depth  leaves  train acc  test acc")
for depth in [1, 2, 3, 4, 6, None]:
    clf = DecisionTreeScratch(max_depth=depth).fit(X_tr, y_tr)
    print(f"{str(depth):>5}  {clf.n_leaves():>6}  {(clf.predict(X_tr) == y_tr).mean():>9.3f}  "
          f"{(clf.predict(X_te) == y_te).mean():>8.3f}")
```

Expected output:

```text
depth  leaves  train acc  test acc
    1       2      0.932     0.889
    2       4      0.942     0.906
    3       8      0.980     0.906
    4      12      0.990     0.912
    6      16      1.000     0.918
 None      16      1.000     0.918
```

A single split on one of the 30 features already gets 89% of test tumours right. By depth 6 the tree classifies all 398 training tumours correctly and stops by itself (every leaf is pure), with 16 leaves. The 8-point gap between training and test accuracy is the price of fitting each training point exactly. On this fairly clean dataset deeper trees do not get worse on the test set, unlike the noisy sine wave in Step 3; whether they do depends on how much label noise there is to memorize.

### Step 5: prune by cost-complexity

Grow the full tree, compute the weakest-link sequence, and pick α by 5-fold cross-validation on the training set only.

```python
from sklearn.model_selection import StratifiedKFold
from cart_scratch import cost_complexity_path, prune

full = DecisionTreeScratch().fit(X_tr, y_tr)
alphas, impurities = cost_complexity_path(full)
print(f"{len(alphas)} subtrees; first alphas {alphas[:4].round(5)}, last {alphas[-1]:.4f}")

folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X_tr, y_tr))
fold_trees = [DecisionTreeScratch().fit(X_tr[a], y_tr[a]) for a, _ in folds]
a = np.unique(alphas)
candidates = np.r_[0.0, np.sqrt(a[1:-1] * a[2:])]   # one alpha inside each interval; the last prunes to the root
cv_acc = [np.mean([(prune(t, a).predict(X_tr[b]) == y_tr[b]).mean()
                   for t, (_, b) in zip(fold_trees, folds)]) for a in candidates]
best_alpha = candidates[int(np.argmax(cv_acc))]
pruned = prune(full, best_alpha)
print(f"best alpha {best_alpha:.5f}, CV accuracy {max(cv_acc):.3f}")
print(f"full tree:   {full.n_leaves()} leaves, test acc {(full.predict(X_te) == y_te).mean():.3f}")
print(f"pruned tree: {pruned.n_leaves()} leaves, test acc {(pruned.predict(X_te) == y_te).mean():.3f}")
```

Expected output:

```text
12 subtrees; first alphas [0.      0.00249 0.0025  0.00419], last 0.3435
best alpha 0.01327, CV accuracy 0.927
full tree:   16 leaves, test acc 0.918
pruned tree: 5 leaves, test acc 0.918
```

Each α in the path is the value at which one more node collapses, so any α between two consecutive values gives the same subtree; we test one point (the geometric mean) inside each interval. Each fold grows its own full tree on 4/5 of the training data and is pruned at the candidate α, then scored on the held-out fifth. Cross-validation picks a 5-leaf tree that has the same test accuracy as the 16-leaf one: a third of the size, far easier to read, and less prone to chase noise.

## Use it

### scikit-learn's DecisionTreeClassifier

scikit-learn implements an optimized CART. With the same settings, it should find the same partition of the training data, the same pruning path, and the same importances.

```python
from sklearn.tree import DecisionTreeClassifier, export_text

sk_full = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
path = sk_full.cost_complexity_pruning_path(X_tr, y_tr)
print("leaves, ours vs sklearn:", full.n_leaves(), sk_full.get_n_leaves())
print("training predictions identical:", np.array_equal(full.predict(X_tr), sk_full.predict(X_tr)))
print("pruning path max |difference|:", np.abs(path.ccp_alphas - alphas).max())
print("test predictions that agree:", (full.predict(X_te) == sk_full.predict(X_te)).mean())

sk_pruned = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=0).fit(X_tr, y_tr)
print("pruned: leaves", sk_pruned.get_n_leaves(), ", test predictions that agree:",
      (pruned.predict(X_te) == sk_pruned.predict(X_te)).mean())
print(export_text(sk_pruned, feature_names=list(data.feature_names)))
```

Expected output:

```text
leaves, ours vs sklearn: 16 16
training predictions identical: True
pruning path max |difference|: 1.214306433183765e-16
test predictions that agree: 0.9883040935672515
pruned: leaves 5 , test predictions that agree: 1.0
|--- worst perimeter <= 106.10
|   |--- worst concave points <= 0.16
|   |   |--- class: 1
|   |--- worst concave points >  0.16
|   |   |--- class: 0
|--- worst perimeter >  106.10
|   |--- worst perimeter <= 115.35
|   |   |--- mean texture <= 19.48
|   |   |   |--- class: 1
|   |   |--- mean texture >  19.48
|   |   |   |--- class: 0
|   |--- worst perimeter >  115.35
|   |   |--- class: 0
```

The pruning paths agree to rounding error and the pruned trees are identical. The full trees partition the training data identically but disagree on 2 of 171 test tumours. The reason is ties. Deep in the tree, a node may hold only two or three training points, and several features separate them equally well. scikit-learn visits the features in a random order (set by `random_state`) and keeps the first best one; we visit them in column order. Both choices are equally good on the training data and differ only on new points that fall between them.

The five-leaf tree reads as a rule: a tumour with "worst perimeter" (the largest perimeter among its cells) above 115 is predicted malignant; below 106 it is benign unless the "worst concave points" value is high; in between, texture decides.

### Choosing ccp_alpha with GridSearchCV

One train/test split is a noisy judge with 171 test points (one tumour is 0.6 points of accuracy). In practice you let `GridSearchCV` choose α, and you compare on many splits:

```python
from sklearn.model_selection import GridSearchCV

rows = []
for seed in range(20):
    a_tr, a_te, b_tr, b_te = train_test_split(data.data, data.target, test_size=0.3,
                                              random_state=seed, stratify=data.target)
    big = DecisionTreeClassifier(random_state=0).fit(a_tr, b_tr)
    al = np.unique(big.cost_complexity_pruning_path(a_tr, b_tr).ccp_alphas)
    grid = {"ccp_alpha": np.r_[0.0, np.sqrt(al[1:-1] * al[2:])]}
    search = GridSearchCV(DecisionTreeClassifier(random_state=0), grid, cv=5).fit(a_tr, b_tr)
    rows.append([big.score(a_te, b_te), search.score(a_te, b_te),
                 big.get_n_leaves(), search.best_estimator_.get_n_leaves()])
rows = np.array(rows)
print(f"over 20 splits: full tree test acc {rows[:, 0].mean():.3f} with {rows[:, 2].mean():.1f} leaves, "
      f"pruned {rows[:, 1].mean():.3f} with {rows[:, 3].mean():.1f} leaves")
```

Expected output:

```text
over 20 splits: full tree test acc 0.930 with 16.6 leaves, pruned 0.932 with 7.2 leaves
```

On average, pruning cuts the tree to less than half its size at the same accuracy. That is the typical outcome on clean data: the gain is a simpler, more stable model, not a big jump in accuracy. On noisy data, limiting the tree improves accuracy, as Step 3's depth sweep showed.

### Importances

```python
top = np.argsort(sk_pruned.feature_importances_)[::-1][:3]
for j in top:
    print(f"{data.feature_names[j]:<22} sklearn {sk_pruned.feature_importances_[j]:.3f}  ours {pruned.feature_importances()[j]:.3f}")
print("features with nonzero importance:", int((sk_pruned.feature_importances_ > 0).sum()), "of 30")
```

Expected output:

```text
worst perimeter        sklearn 0.891  ours 0.891
mean texture           sklearn 0.062  ours 0.062
worst concave points   sklearn 0.047  ours 0.047
features with nonzero importance: 3 of 30
```

The pruned tree uses three features, so the other 27 get importance 0. That does not mean they are useless: "worst radius" and "worst area" carry nearly the same information as "worst perimeter", and the tree simply had no reason to use them once it had perimeter. Importance is a property of this tree, not of the data.

### Trees only cut along the axes

Every split is "one feature ≤ threshold", so a diagonal boundary must be approximated by a staircase. Here the label is simply "x₁ > x₂".

```python
rng = np.random.default_rng(1)
Z_tr, Z_te = rng.uniform(0, 1, (500, 2)), rng.uniform(0, 1, (2000, 2))
c_tr, c_te = (Z_tr[:, 0] > Z_tr[:, 1]).astype(int), (Z_te[:, 0] > Z_te[:, 1]).astype(int)
raw = DecisionTreeClassifier(random_state=0).fit(Z_tr, c_tr)
print(f"raw features:      {raw.get_n_leaves():>3} leaves, test acc {raw.score(Z_te, c_te):.3f}")
diff = lambda Z: np.column_stack([Z, Z[:, 0] - Z[:, 1]])        # add the feature x1 - x2
eng = DecisionTreeClassifier(random_state=0).fit(diff(Z_tr), c_tr)
print(f"with x1 - x2 added: {eng.get_n_leaves():>3} leaves, test acc {eng.score(diff(Z_te), c_te):.3f}")
```

Expected output:

```text
raw features:       20 leaves, test acc 0.968
with x1 - x2 added:   2 leaves, test acc 0.998
```

On the raw features the tree needs 20 leaves for a boundary a linear model draws with one line, and it is still wrong near the diagonal. Give it the feature x₁ − x₂ and one split at 0 does the job. When you know a useful combination of features, add it; trees will not discover it on their own.

### Trees are unstable

Refit the full tree on five bootstrap resamples of the training set (draw 398 rows with replacement, [3.8](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md)) and look at the root split and the test predictions.

```python
rng = np.random.default_rng(0)
preds = []
for b in range(5):
    idx = rng.integers(0, len(y_tr), len(y_tr))
    t = DecisionTreeClassifier(random_state=0).fit(X_tr[idx], y_tr[idx])
    preds.append(t.predict(X_te))
    root = t.tree_
    print(f"resample {b}: root splits on '{data.feature_names[root.feature[0]]}' at {root.threshold[0]:.2f}, "
          f"{t.get_n_leaves()} leaves, test acc {t.score(X_te, y_te):.3f}")
preds = np.array(preds)
print("test points on which the five trees disagree:", f"{(preds.min(0) != preds.max(0)).mean():.1%}")
```

Expected output:

```text
resample 0: root splits on 'worst perimeter' at 110.05, 11 leaves, test acc 0.901
resample 1: root splits on 'worst perimeter' at 114.45, 13 leaves, test acc 0.895
resample 2: root splits on 'mean concave points' at 0.06, 12 leaves, test acc 0.895
resample 3: root splits on 'worst perimeter' at 106.10, 12 leaves, test acc 0.947
resample 4: root splits on 'worst radius' at 17.03, 6 leaves, test acc 0.936
test points on which the five trees disagree: 16.4%
```

Five resamples of the same data give three different root features, thresholds that move by 8 units, and trees whose test predictions disagree on one tumour in six, while each tree alone is about 90% accurate. This is the high variance of a single tree. Because the split search is greedy, a different root changes everything below it. Averaging many such trees cancels much of this variance, which is the idea of the next chapter.

### Missing values and categories

Since version 1.3, scikit-learn's trees accept `NaN`: at each split the learner tries sending the missing values left and right and keeps the better option. Categorical features must still be encoded as numbers first (chapter [5.5](../../05-data-science/05-feature-engineering/README.md)). An integer code imposes an arbitrary order, which a tree can still split usefully with enough depth; one-hot encoding a feature with many categories spreads it over many weak binary columns.

## Common mistakes

- **Leaving the defaults on.** `max_depth=None, min_samples_leaf=1` grows the tree until it memorizes the training set (Step 4). Always set a depth, a minimum leaf size or `ccp_alpha`, chosen by cross-validation.
- **Reading meaning into one tree.** A small change in the data can change the root split and most of the tree. Before telling a stakeholder "the model uses feature X first", refit on a few resamples.
- **Trusting MDI importances.** They are computed on training data and inflate features with many distinct values, including pure noise. Check with permutation importance on held-out data ([6.20](../20-interpretability/README.md)).
- **Expecting a regression tree to extrapolate.** Outside the training range it predicts the constant of the nearest leaf. A tree trained on prices from 2015-2020 cannot predict a 2025 trend.
- **Scaling features for a tree.** Splits depend only on the order of values within each feature, so standardizing or any monotone transform leaves the tree unchanged. It is harmless, but it is not the fix for a bad tree.

## Summary

- A decision tree partitions feature space into axis-aligned boxes and predicts a constant (class proportions or the mean) in each.
- CART grows the tree greedily: at each node, try every feature and every midpoint threshold, and keep the split with the largest impurity decrease I(parent) − (n_L/n)I(L) − (n_R/n)I(R).
- Impurities: Gini 1 − Σp_k², entropy −Σp_k log₂ p_k, variance for regression. Misclassification error is too flat to grow with.
- Unpruned trees overfit. Limit depth or leaf size, or grow fully and prune by cost-complexity R(T) + α|leaves(T)|, with α chosen by cross-validation.
- Trees need no scaling and read like rules, but they are unstable and staircase-shaped, which is exactly what averaging many of them fixes ([6.11](../11-random-forests/README.md)).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Morgan, J. N., Sonquist, J. A. (1963). Problems in the analysis of survey data, and a proposal. *Journal of the American Statistical Association*, 58(302), 415–434. https://doi.org/10.1080/01621459.1963.10500855
- Loh, W.-Y. (2014). Fifty years of classification and regression trees. *International Statistical Review*, 82(3), 329–348. https://doi.org/10.1111/insr.12016
- Breiman, L., Friedman, J. H., Olshen, R. A., Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth. Chapters 2–3 (splitting and pruning).
- Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*, 1(1), 81–106. https://doi.org/10.1007/BF00116251
- Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan Kaufmann.
- Hyafil, L., Rivest, R. L. (1976). Constructing optimal binary decision trees is NP-complete. *Information Processing Letters*, 5(1), 15–17. https://doi.org/10.1016/0020-0190(76)90095-8
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 8.1, "The Basics of Decision Trees".
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 5, "Decision Trees".
- scikit-learn developers. Decision trees, user guide. https://scikit-learn.org/stable/modules/tree.html
