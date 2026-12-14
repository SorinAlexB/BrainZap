# 6.9 Naive Bayes

> Track: **Deep** · Time: ~80 min · Prerequisites: [3.2 Conditional probability and Bayes' rule](../../03-probability-and-statistics/02-conditional-probability-and-bayes/README.md), [3.9 Estimation: MLE and MAP](../../03-probability-and-statistics/09-mle-and-map/README.md), [3.13 Bayesian inference](../../03-probability-and-statistics/13-bayesian-inference/README.md), [6.5 Logistic regression](../05-logistic-regression/README.md), [6.7 Cross-validation and hyperparameter tuning](../07-cross-validation-and-tuning/README.md)
>
> You will be able to: derive and implement Gaussian, multinomial and Bernoulli naive Bayes with log-space arithmetic and additive smoothing, match scikit-learn to rounding error, explain why the classifier can be accurate while its probabilities are not, and say when it loses to logistic regression.

**Origin.** Bayes' rule comes from Thomas Bayes's essay, published after his death by Richard Price in 1763. Using it with the "naive" assumption that features are independent given the class has a long history in text work; the best-known early statistical application is Mosteller and Wallace's 1964 study of who wrote the disputed *Federalist* papers, based on word frequencies. Domingos and Pazzani (1997) explained why the classifier works well despite its false assumption, and Ng and Jordan (2001) compared it with logistic regression ([references](#references)).

## Why this matters

Naive Bayes (NB) is the model you can build in ten lines, train in one pass over the data, update online, and run on a million-word vocabulary. It was the standard spam filter and text classifier for years, and it is still a strong baseline when you have few labelled examples. It also teaches three ideas that return in every probabilistic model: **generative classification** (model how the features arise from each class, then invert with Bayes' rule), **smoothing** (never let a count of zero become a probability of zero), and the difference between **a good decision and a good probability** (NB is often right about which class wins and badly wrong about how sure it should be).

## Intuition

Teach a filter from six short messages, three spam and three ham.

| class | messages |
| --- | --- |
| spam | "win money now", "win a free prize now", "free money" |
| ham | "meeting at noon", "lunch at noon now", "project meeting notes" |

A new message says "free money now". Count how often each word occurs in each class: "free" appears twice among the 10 spam words and never among the 10 ham words, "money" twice in spam and never in ham, "now" twice in spam and once in ham. Each word votes for the class it appeared in more, and the votes multiply. The spam side wins by a wide margin.

Two things go wrong if you stop there. First, a message like "free lunch" contains a word seen only in spam and a word seen only in ham, and a raw count says both classes have probability 0. The fix is to add a small pseudo-count to every word so that nothing is impossible. Second, "free" and "money" tend to appear together, so multiplying their votes counts the same evidence twice. That is the "naive" part: the model treats words as independent once the class is known. We will see that this mostly hurts the probabilities, not the decisions.

## The idea, precisely

### Bayes' rule as a classifier

Let x = (x₁, ..., x_d) be the features and y ∈ {1, ..., K} the class. By Bayes' rule ([3.2](../../03-probability-and-statistics/02-conditional-probability-and-bayes/README.md)),

```text
P(y = c | x) = P(y = c) P(x | y = c) / P(x)        P(x) = Σ_c P(y = c) P(x | y = c)
```

P(y = c) is the **prior**, P(x | y = c) the **likelihood**, and P(x) only normalizes. To predict, we need only the numerator. The trouble is the likelihood: for d binary features, P(x | y = c) has 2ᵈ − 1 free numbers per class, far more than any data set can estimate.

**The naive assumption** is that the features are independent given the class:

```text
P(x | y = c) = Π_{j=1..d} P(x_j | y = c)
```

Now each class needs only d one-dimensional distributions. The classifier is

```text
ŷ = argmax_c [ log P(y = c) + Σ_j log P(x_j | y = c) ]
```

We work with logs for two reasons. Products of hundreds of small probabilities underflow to 0.0 in floating point, and sums are easier to differentiate and to reason about. To turn the scores back into probabilities use the **log-sum-exp** trick: with s_c the score of class c and m = max_c s_c,

```text
log Σ_c exp(s_c) = m + log Σ_c exp(s_c − m)        P(y = c | x) = exp(s_c − log Σ_c' exp(s_c'))
```

Subtracting m makes the largest exponent exp(0) = 1, so nothing overflows and at least one term survives.

NB is a **generative** classifier: it models P(x, y) = P(y) P(x | y), the joint distribution, and gets P(y | x) by inversion. Logistic regression ([6.5](../05-logistic-regression/README.md)) is **discriminative**: it models P(y | x) directly and never models x.

### Three likelihoods

The rest of the model is the choice of P(x_j | y = c). Each choice has closed-form maximum-likelihood estimates ([3.9](../../03-probability-and-statistics/09-mle-and-map/README.md)).

**Gaussian NB** for real-valued features. For class c and feature j, x_j | y = c ~ N(μ_cj, σ²_cj), and the maximum-likelihood estimates are the class mean and the class variance with divisor n_c (not n_c − 1):

```text
μ_cj = (1/n_c) Σ_{i: y_i = c} x_ij        σ²_cj = (1/n_c) Σ_{i: y_i = c} (x_ij − μ_cj)²
log P(x_j | y = c) = −½ [ log(2π σ²_cj) + (x_j − μ_cj)² / σ²_cj ]
```

A constant feature has σ² = 0 and would divide by zero. A tiny **variance smoothing**, a small fraction of the largest feature variance added to every σ², prevents it.

**Multinomial NB** for counts, typically word counts. A document is a bag of words: x_j is how many times word j occurs. Within class c each word position is an independent draw from a distribution θ_c = (θ_c1, ..., θ_cV) over the V vocabulary words, Σ_j θ_cj = 1. Up to a factor that does not depend on the class, the likelihood of a document with counts x is Π_j θ_cj^{x_j}, so

```text
log P(x | y = c) = const(x) + Σ_j x_j log θ_cj
```

Maximizing Σ_j n_cj log θ_cj subject to Σ_j θ_cj = 1 (a Lagrange multiplier gives n_cj / θ_cj = λ for every j) yields θ_cj = n_cj / N_c, where n_cj is the total count of word j in class-c documents and N_c = Σ_j n_cj is the total number of word tokens in class c.

**Bernoulli NB** for binary features: x_j ∈ {0, 1} says whether word j occurs at all. With p_cj = P(x_j = 1 | y = c),

```text
log P(x | y = c) = Σ_j [ x_j log p_cj + (1 − x_j) log(1 − p_cj) ]
```

It differs from the multinomial model in two ways: it ignores how many times a word occurs, and it penalizes a class for a word being **absent**. McCallum and Nigam (1998) compared the two event models on text; the multinomial model usually wins on longer documents.

### Smoothing

A word that never occurs in a class's training documents gets θ_cj = 0 and log θ_cj = −∞, which vetoes the class for every document containing that word. **Additive smoothing** adds a pseudo-count α to every word of every class:

```text
θ_cj = (n_cj + α) / (N_c + α V)          Bernoulli:  p_cj = (m_cj + α) / (n_c + 2α)
```

where m_cj is the number of class-c documents containing word j and n_c the number of class-c documents. α = 1 is **Laplace** smoothing (add one) and 0 < α < 1 is Lidstone smoothing. It has a Bayesian reading ([3.13](../../03-probability-and-statistics/13-bayesian-inference/README.md)): put a Dirichlet(α, ..., α) prior on θ_c; the posterior is Dirichlet(n_c1 + α, ..., n_cV + α) and its mean is exactly the formula above. (The posterior mode, the MAP estimate, is (n_cj + α − 1)/(N_c + V(α − 1)), so add-one smoothing is the posterior mean, not the MAP, under a uniform prior.) The denominator N_c + αV grows by αV so the θ's still sum to 1. α is a hyperparameter: choose it by cross-validation ([6.7](../07-cross-validation-and-tuning/README.md)).

The class prior is estimated as P(y = c) = n_c / n, the class frequency in the training set. If the deployment class mix differs from the training mix, replace it.

### A linear classifier in disguise

For multinomial NB the score of class c is

```text
log P(y = c) + Σ_j x_j log θ_cj  =  b_c + w_c · x        with  b_c = log P(y = c),  w_cj = log θ_cj
```

so its decision boundaries are hyperplanes, the same functional form as multinomial logistic regression with the softmax of [6.5](../05-logistic-regression/README.md). The two differ only in how the weights are fit: NB sets each w_cj by counting, independently per feature; logistic regression fits all weights jointly by minimizing log-loss, so it can down-weight redundant features. Gaussian NB with class-independent variances σ²_j is also linear; with class-specific variances the boundary is quadratic (it is a quadratic discriminant analysis model with diagonal covariance matrices, [ISLP 4.4](#references)).

### Why a wrong assumption still classifies well

Real features are correlated, so NB's probabilities are wrong. But the decision is only an argmax, and Domingos and Pazzani (1997) showed that under 0-1 loss NB can be optimal even when features are strongly dependent, as long as the dependence does not change which class has the highest score. Two things help in practice: estimating d one-dimensional distributions has low variance, so NB suffers little from small samples, and a high-bias model can beat a flexible one when data are scarce ([6.3](../03-bias-variance-and-overfitting/README.md)).

The price is paid in the probabilities. Suppose a feature is copied m times. NB treats the copies as independent evidence, so the log-likelihood ratio between two classes is multiplied by m, and the posterior is pushed toward 0 or 1. Step 4 measures this.

**NB versus logistic regression.** Ng and Jordan (2001) compared the two on many data sets. In their analysis the generative model reaches its (higher) asymptotic error with fewer samples, roughly in proportion to log d versus d, while the discriminative model has the lower error once data are plentiful. Step 5 shows both sides of that on one synthetic and one real data set. Treat it as a tendency, not a law.

## Build it

The code is in [`src/naive_bayes_scratch.py`](src/naive_bayes_scratch.py): `GaussianNB` (with `partial_fit`), `MultinomialNB`, `BernoulliNB`, `logsumexp`, a small bag-of-words helper `count_matrix` and a synthetic corpus generator `make_topic_corpus`.

### Step 1: the spam example, by hand and by code

```python
import numpy as np
from naive_bayes_scratch import MultinomialNB, count_matrix

docs = ["win money now", "win a free prize now", "free money",
        "meeting at noon", "lunch at noon now", "project meeting notes"]
labels = np.array(["spam", "spam", "spam", "ham", "ham", "ham"])
X, vocab = count_matrix(docs)
print("vocabulary:", len(vocab), "words:", vocab)

q, _ = count_matrix(["free money now"], vocab)
nb = MultinomialNB(alpha=1.0).fit(X, labels)
print("classes:", nb.classes_.tolist(), " priors:", np.exp(nb.class_log_prior_).tolist())
print("P(ham), P(spam | 'free money now') =", nb.predict_proba(q).round(4)[0].tolist())

# By hand: spam has 10 tokens, ham has 10, V = 12. Laplace: (count + 1) / (10 + 12).
spam_score = 0.5 * (3 / 22) * (3 / 22) * (3 / 22)   # free, money, now
ham_score = 0.5 * (1 / 22) * (1 / 22) * (2 / 22)
print("by hand P(spam):", round(spam_score / (spam_score + ham_score), 4), "= 27/29 =", round(27 / 29, 4))

q2, _ = count_matrix(["free lunch"], vocab)
raw = MultinomialNB(alpha=0).fit(X, labels)
print("alpha=0, 'free lunch' log joint:", raw.joint_log_likelihood(q2)[0].tolist())
print("alpha=1, 'free lunch' P(ham), P(spam):", nb.predict_proba(q2).round(3)[0].tolist())
```

Expected output:

```text
vocabulary: 12 words: ['a', 'at', 'free', 'lunch', 'meeting', 'money', 'noon', 'notes', 'now', 'prize', 'project', 'win']
classes: ['ham', 'spam']  priors: [0.5, 0.5]
P(ham), P(spam | 'free money now') = [0.069, 0.931]
by hand P(spam): 0.931 = 27/29 = 0.931
alpha=0, 'free lunch' log joint: [-inf, -inf]
alpha=1, 'free lunch' P(ham), P(spam): [0.4, 0.6]
```

The by-hand number and the code agree: 27/29. "free" has count 2 in spam, so θ = (2 + 1)/(10 + 12) = 3/22; in ham its count is 0 and θ = 1/22. Without smoothing the message "free lunch" gets log joint −∞ for both classes, so there is no prediction at all. With α = 1 the model is honestly unsure (40% ham, 60% spam), since each class explains one of the two words and has the other as a rare word.

### Step 2: Gaussian NB on iris, formula checked by hand

```python
from sklearn.datasets import load_iris
from naive_bayes_scratch import GaussianNB

iris = load_iris()
Xi, yi = iris.data, iris.target
g = GaussianNB().fit(Xi, yi)
print("class means (rows setosa, versicolor, virginica; columns sepal l, sepal w, petal l, petal w):")
print(g.theta_.round(2))
print("class variances:")
print(g.var_.round(3))

x = Xi[100:101]    # a virginica flower
manual = np.log(1 / 3) + sum(
    -0.5 * (np.log(2 * np.pi * g.var_[2, j]) + (x[0, j] - g.theta_[2, j]) ** 2 / g.var_[2, j])
    for j in range(4))
print("manual log joint for class 2:", round(manual, 4), "| code:", round(g.joint_log_likelihood(x)[0, 2], 4))
print("P(class | x):", g.predict_proba(x).round(4)[0].tolist(), "| training accuracy:", round(g.score(Xi, yi), 4))
```

Expected output:

```text
class means (rows setosa, versicolor, virginica; columns sepal l, sepal w, petal l, petal w):
[[5.01 3.43 1.46 0.25]
 [5.94 2.77 4.26 1.33]
 [6.59 2.97 5.55 2.03]]
class variances:
[[0.122 0.141 0.03  0.011]
 [0.261 0.097 0.216 0.038]
 [0.396 0.102 0.298 0.074]]
manual log joint for class 2: -3.7447 | code: -3.7447
P(class | x): [0.0, 0.0, 1.0] | training accuracy: 0.96
```

The estimated parameters are just per-class means and variances. Setosa is the easy class: its petal length (about 1.46 cm) is far from the other two.

### Step 3: smoothing on a synthetic corpus

Real text corpora need downloads, so we generate documents. Each of 3 topics has its own distribution over a 100-word vocabulary, and each document is 10 words drawn from its topic. Short documents and a sparse vocabulary make unseen words common, which is where smoothing matters.

```python
from sklearn.model_selection import train_test_split
from naive_bayes_scratch import log_loss, make_topic_corpus

Xc, yc = make_topic_corpus(600, vocab_size=100, n_topics=3, doc_len=10, concentration=0.5, seed=1)
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.5, random_state=0)
print("train", Xtr.shape, "test", Xte.shape, "| docs per topic in train:", np.bincount(ytr).tolist())
print(" alpha  accuracy  docs with every class at -inf")
for a in [0, 0.01, 0.1, 1, 10]:
    m = MultinomialNB(alpha=a).fit(Xtr, ytr)
    dead = int(np.isinf(m.joint_log_likelihood(Xte)).all(axis=1).sum())
    print(f"{a:6}  {m.score(Xte, yte):.3f}    {dead}")
```

Expected output:

```text
train (300, 100) test (300, 100) | docs per topic in train: [95, 90, 115]
 alpha  accuracy  docs with every class at -inf
     0  0.947    23
  0.01  0.997    0
   0.1  1.000    0
     1  0.997    0
    10  0.990    0
```

With α = 0 some test documents contain, for every class, a word that class never produced in training, so every class is vetoed and `argmax` of a row of −∞ silently returns class 0. A little smoothing fixes that. Too much (α = 10) starts to wash out the real differences between the topics: each class's distribution is pulled toward uniform. In a real application you choose α by cross-validation.

### Step 4: right answer, wrong confidence

Copy every feature of the breast-cancer data m times. No information is added, but NB counts each copy as new evidence.

```python
from sklearn.datasets import load_breast_cancer

Xb, yb = load_breast_cancer(return_X_y=True)
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, yb, test_size=0.3, random_state=0, stratify=yb)
print(" copies  accuracy  log-loss  mean max-probability")
base = GaussianNB().fit(Xb_tr, yb_tr)
lo1 = base.predict_log_proba(Xb_te)
for m_copies in [1, 2, 5, 10]:
    A, B = np.tile(Xb_tr, (1, m_copies)), np.tile(Xb_te, (1, m_copies))
    g = GaussianNB().fit(A, yb_tr)
    p = g.predict_proba(B)
    print(f"{m_copies:6}  {g.score(B, yb_te):.3f}     {log_loss(yb_te, p, g.classes_):.3f}     {p.max(axis=1).mean():.4f}")

# The log posterior odds minus the log prior odds grow exactly m-fold.
prior_odds = base.class_log_prior_[1] - base.class_log_prior_[0]
g5 = GaussianNB().fit(np.tile(Xb_tr, (1, 5)), yb_tr)
lo5 = g5.predict_log_proba(np.tile(Xb_te, (1, 5)))
odds1 = lo1[:, 1] - lo1[:, 0] - prior_odds
odds5 = lo5[:, 1] - lo5[:, 0] - prior_odds
print("max |odds5 - 5 * odds1| =", float(np.abs(odds5 - 5 * odds1).max().round(8)))
```

Expected output:

```text
 copies  accuracy  log-loss  mean max-probability
     1  0.924     1.081     0.9928
     2  0.924     1.500     0.9963
     5  0.924     2.105     0.9989
    10  0.924     2.569     0.9998
max |odds5 - 5 * odds1| = 0.0
```

Accuracy does not change, but the log-loss climbs from 1.08 to 2.57 as the model becomes ever more certain, including about its mistakes. The last line verifies the claim of the section above: duplicating all features m times multiplies the evidence term of the log-odds by exactly m. Real redundancy is partial, not exact copies, but the direction is the same, and it is why NB scores should be calibrated ([6.6](../06-evaluation-metrics/README.md)) before being used as probabilities, or ranked rather than trusted.

### Step 5: naive Bayes versus logistic regression

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def curve(make_nb, make_lr, X, y, sizes, repeats=20):
    rows = []
    for n in sizes:
        accs = []
        for s in range(repeats):
            perm = np.random.default_rng(s).permutation(len(y))
            tr, te = perm[:n], perm[n:]
            if len(np.unique(y[tr])) < len(np.unique(y)):
                continue
            accs.append((make_nb().fit(X[tr], y[tr]).score(X[te], y[te]),
                         make_lr().fit(X[tr], y[tr]).score(X[te], y[te])))
        rows.append((n, *np.mean(accs, axis=0)))
    return rows

print("breast cancer (30 correlated real features): train size, NB, logistic")
for n, a, b in curve(GaussianNB, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                     Xb, yb, [20, 80, 320]):
    print(f"{n:4}  {a:.3f}  {b:.3f}")

print("synthetic text (NB's assumptions hold exactly): train size, NB, logistic")
sizes = [10, 30, 100]
rows = []
for n in sizes:
    accs = []
    for s in range(10):
        Xs, ys = make_topic_corpus(n + 1000, 100, 3, 10, 0.5, seed=100 + s)
        accs.append((MultinomialNB(1).fit(Xs[:n], ys[:n]).score(Xs[n:], ys[n:]),
                     LogisticRegression(max_iter=3000).fit(Xs[:n], ys[:n]).score(Xs[n:], ys[n:])))
    rows.append((n, *np.mean(accs, axis=0)))
for n, a, b in rows:
    print(f"{n:4}  {a:.3f}  {b:.3f}")
```

Expected output:

```text
breast cancer (30 correlated real features): train size, NB, logistic
  20  0.926  0.931
  80  0.937  0.964
 320  0.936  0.974
synthetic text (NB's assumptions hold exactly): train size, NB, logistic
  10  0.833  0.722
  30  0.951  0.899
 100  0.987  0.978
```

On the real data, the 30 measurements are strongly correlated (radius, perimeter and area measure nearly the same thing), so NB counts the same evidence several times and plateaus near 0.94 while logistic regression, which can share weight among correlated features, keeps improving. On the synthetic text, generated exactly as NB assumes, NB is the better model and learns faster from few documents. The lesson is not "NB is bad": the right model for the data wins, and NB's assumptions are cheap to state and to check.

### Step 6: online updates

Gaussian NB needs only per-class counts, means and variances, so a new batch can be merged into the model without revisiting old data. `GaussianNB.partial_fit` merges batch statistics with the formula of Chan, Golub and LeVeque (1983).

```python
batched = GaussianNB(var_smoothing=0.0)
for chunk in np.array_split(np.arange(len(yb_tr)), 5):
    batched.partial_fit(Xb_tr[chunk], yb_tr[chunk], classes=[0, 1])
full = GaussianNB(var_smoothing=0.0).fit(Xb_tr, yb_tr)
print("same means:", np.allclose(batched.theta_, full.theta_),
      "| same variances:", np.allclose(batched.var_, full.var_),
      "| same predictions:", np.array_equal(batched.predict(Xb_te), full.predict(Xb_te)))
```

Expected output:

```text
same means: True | same variances: True | same predictions: True
```

Multinomial and Bernoulli NB update even more simply: add the new counts to `feature_count_` and recompute the logs.

### Step 7: a flexible density for each feature

Gaussian NB forces every feature, within a class, to be one bump. When a class has two bumps (a mixture of two sub-populations), that assumption throws away exactly the information that separates the classes. NB does not need a normal, though. All it needs is some estimate p̂(xⱼ | c) of the one-dimensional class-conditional density, and a **kernel density estimate** (KDE) provides a flexible one: put a small normal bump of width h on every training value of that class and feature, and average,

```text
p̂(x | c) = (1/n_c) Σᵢ N(x; xᵢ, h²)        h by Silverman's rule: 0.9 · min(sd, IQR/1.34) · n_c^(−1/5)
```

(density estimation is the subject of [5.10](../../05-data-science/10-density-and-multivariable-plots/README.md); a histogram per class and feature works the same way). The rest of the classifier is unchanged: add log p̂(xⱼ | c) over the features in log space, add the log prior, take the argmax. The code is [`kde_naive_bayes.py`](src/kde_naive_bayes.py), with `log_kde` checked against `scipy.stats.gaussian_kde`.

The test bed has three features. Feature 0 is N(0, 1.2²) in class 0 and two narrow bumps at ±1.5 in class 1, so both classes have mean 0 and nearly the same variance: to a Gaussian model that feature is useless, while its shape separates the classes. Features 1 and 2 are weak Gaussian features. As a control, a second version of the problem uses a plain Gaussian feature 0 (class means 0 and 1.2). 300 training rows, 3,000 test rows, 10 repetitions.

```python
from kde_naive_bayes import KDENaiveBayes, bimodal_problem
from naive_bayes_scratch import GaussianNB

for label, bim in [("bimodal feature 0", True), ("Gaussian feature 0", False)]:
    acc_g, acc_k = [], []
    for s in range(10):
        Xk, yk = bimodal_problem(300, s, bimodal=bim)
        Xk_te, yk_te = bimodal_problem(3000, 100 + s, bimodal=bim)
        acc_g.append(np.mean(GaussianNB().fit(Xk, yk).predict(Xk_te) == yk_te))
        acc_k.append(np.mean(KDENaiveBayes().fit(Xk, yk).predict(Xk_te) == yk_te))
    print(f"{label:>19}: Gaussian NB {np.mean(acc_g):.3f} +- {np.std(acc_g):.3f}   KDE NB {np.mean(acc_k):.3f} +- {np.std(acc_k):.3f}")

Xk, yk = bimodal_problem(300, 0)
Xk_te, yk_te = bimodal_problem(3000, 100)
print("bandwidth multiplier -> test accuracy (one data set):",
      {m: round(float(np.mean(KDENaiveBayes(m).fit(Xk, yk).predict(Xk_te) == yk_te)), 3) for m in (0.25, 1.0, 4.0)})
```

Expected output:

```text
  bimodal feature 0: Gaussian NB 0.644 +- 0.013   KDE NB 0.729 +- 0.009
 Gaussian feature 0: Gaussian NB 0.711 +- 0.009   KDE NB 0.705 +- 0.010
bandwidth multiplier -> test accuracy (one data set): {0.25: 0.734, 1.0: 0.743, 4.0: 0.637}
```

With the bimodal feature KDE-NB gains about eight points over Gaussian NB; on the Gaussian control the two are within noise of each other, so the extra flexibility costs nothing there. The price is a tuning choice, the bandwidth: too large and the bimodality is smoothed away (4 times Silverman's value drops the accuracy to 0.637, the last line), while a smaller one does little harm with 300 rows but turns every training point into its own spike on small samples. Cross-validation ([6.7](../07-cross-validation-and-tuning/README.md)) can choose it, and the usual NB properties remain: features are treated as independent given the class, and the model is still an additive model in the features, which [6.23](../23-discriminant-analysis/README.md) makes precise.

## Use it

scikit-learn's `GaussianNB`, `MultinomialNB` and `BernoulliNB` implement the same models, and `CountVectorizer` builds the count matrix from raw text.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB as SkBernoulliNB
from sklearn.naive_bayes import GaussianNB as SkGaussianNB
from sklearn.naive_bayes import MultinomialNB as SkMultinomialNB
from naive_bayes_scratch import BernoulliNB

sk_g = SkGaussianNB().fit(Xb_tr, yb_tr)
our_g = GaussianNB().fit(Xb_tr, yb_tr)
print("Gaussian: same predictions:", np.array_equal(sk_g.predict(Xb_te), our_g.predict(Xb_te)),
      "| probabilities within 1e-12:", bool(np.allclose(sk_g.predict_proba(Xb_te), our_g.predict_proba(Xb_te), atol=1e-12)))

cv = CountVectorizer(token_pattern=r"[a-z]+")   # the default drops one-letter words such as "a"
Xs = cv.fit_transform(docs).toarray()
print("CountVectorizer: same vocabulary:", cv.get_feature_names_out().tolist() == vocab,
      "| same counts:", np.array_equal(Xs, X))

sk_m = SkMultinomialNB(alpha=1.0).fit(Xs, labels)
queries = np.vstack([q, q2])
print("Multinomial (spam toy): probabilities within 1e-12:",
      bool(np.allclose(sk_m.predict_proba(queries), nb.predict_proba(queries), atol=1e-12)))

for a in [0.1, 1.0]:
    ours_m = MultinomialNB(alpha=a).fit(Xtr, ytr)
    sk_m2 = SkMultinomialNB(alpha=a).fit(Xtr, ytr)
    print(f"Multinomial alpha={a}: log-probabilities within 1e-12:",
          bool(np.allclose(ours_m.feature_log_prob_, sk_m2.feature_log_prob_, atol=1e-12)),
          "| same predictions:", np.array_equal(ours_m.predict(Xte), sk_m2.predict(Xte)))

ours_b = BernoulliNB(alpha=1.0).fit(Xtr, ytr)
sk_b = SkBernoulliNB(alpha=1.0).fit(Xtr, ytr)
print("Bernoulli: probabilities within 1e-12:",
      bool(np.allclose(ours_b.predict_proba(Xte), sk_b.predict_proba(Xte), atol=1e-12)),
      "| accuracy ours/sklearn:", round(ours_b.score(Xte, yte), 3), round(sk_b.score(Xte, yte), 3))
```

Expected output:

```text
Gaussian: same predictions: True | probabilities within 1e-12: True
CountVectorizer: same vocabulary: True | same counts: True
Multinomial (spam toy): probabilities within 1e-12: True
Multinomial alpha=0.1: log-probabilities within 1e-12: True | same predictions: True
Multinomial alpha=1.0: log-probabilities within 1e-12: True | same predictions: True
Bernoulli: probabilities within 1e-12: True | accuracy ours/sklearn: 0.997 0.997
```

Every probability agrees to floating-point rounding. A few practical notes on scikit-learn's versions:

- `GaussianNB(var_smoothing=1e-9)` adds 1e-9 times the largest feature variance to every variance, as ours does.
- `MultinomialNB` accepts non-negative real-valued features such as TF-IDF weights, which behave like fractional counts. `ComplementNB` (Rennie et al. 2003) estimates each class's weights from the documents of all the *other* classes and is often better when classes are imbalanced.
- `CategoricalNB` handles categorical columns by counting category frequencies per class, with the same additive smoothing.
- Because NB probabilities are poorly calibrated (Step 4), wrap it in `CalibratedClassifierCV` when you need real probabilities.

## Common mistakes

- **Using Gaussian NB on counts, or multinomial NB on negative or standardized features.** Each variant assumes a distribution: Gaussian for real values, multinomial for counts, Bernoulli for presence. `MultinomialNB` rejects negative inputs; standardizing a count matrix first breaks it.
- **No smoothing.** One word that never appeared in a class makes that class impossible for every document containing it. Keep α > 0 and tune it.
- **Trusting the probabilities.** A NB model that says 99.9% is usually just a model with many correlated features. Use the ranking, or calibrate on held-out data ([6.6](../06-evaluation-metrics/README.md)).
- **Multiplying probabilities instead of adding logs.** With a few hundred features the product underflows to exactly 0.0, and every class ties. Work in logs and normalize with log-sum-exp.
- **Keeping redundant features.** Ten near-copies of one signal count ten times. Drop or merge them, or use logistic regression, which learns to share the weight.
- **Fitting the vocabulary or the scaler on the test data.** Fit `CountVectorizer`, TF-IDF and any scaler inside a pipeline so cross-validation refits them per fold ([6.7](../07-cross-validation-and-tuning/README.md)).

## Summary

- Naive Bayes classifies with argmax_c [log P(c) + Σ_j log P(x_j | c)]: Bayes' rule plus the assumption that features are independent given the class.
- Gaussian NB uses per-class means and variances; multinomial NB uses smoothed word frequencies θ_cj = (n_cj + α)/(N_c + αV); Bernoulli NB models presence and absence. All fit in one pass by counting.
- Additive smoothing (α = 1 is Laplace) is the posterior mean under a Dirichlet prior and prevents zero probabilities from vetoing a class.
- Always compute in log space and normalize with log-sum-exp.
- NB is a generative classifier: multinomial, Bernoulli and shared-variance Gaussian NB are linear; Gaussian NB with class-specific variances is quadratic. It is data-efficient and often accurate, but with correlated features its probabilities are overconfident, and logistic regression usually overtakes it once data are plentiful.
- Naive Bayes only needs a one-dimensional density per class and feature: replacing the Gaussian by a kernel density estimate (or a histogram) lets it use bimodal or skewed features, beats Gaussian NB when a feature's shape separates the classes, ties it on Gaussian data, and adds a bandwidth to tune.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Mosteller, F., Wallace, D. L. (1964). *Inference and Disputed Authorship: The Federalist*. Addison-Wesley.
- Domingos, P., Pazzani, M. (1997). On the optimality of the simple Bayesian classifier under zero-one loss. *Machine Learning*, 29, 103–130. https://doi.org/10.1023/A:1007413511361
- McCallum, A., Nigam, K. (1998). A comparison of event models for naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*, 41–48.
- Ng, A. Y., Jordan, M. I. (2001). On discriminative vs. generative classifiers: a comparison of logistic regression and naive Bayes. *Advances in Neural Information Processing Systems 14*.
- Rennie, J. D. M., Shih, L., Teevan, J., Karger, D. R. (2003). Tackling the poor assumptions of naive Bayes text classifiers. *Proceedings of ICML 2003*, 616–623.
- Chan, T. F., Golub, G. H., LeVeque, R. J. (1983). Algorithms for computing the sample variance: analysis and recommendations. *The American Statistician*, 37(3), 242–247. https://doi.org/10.1080/00031305.1983.10483115
- Manning, C. D., Raghavan, P., Schütze, H. (2008). *Introduction to Information Retrieval*, Chapter 13 (text classification and naive Bayes). Cambridge University Press. https://nlp.stanford.edu/IR-book/
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 4.4 (generative models for classification; naive Bayes in 4.4.4).
- scikit-learn developers. Naive Bayes, user guide. https://scikit-learn.org/stable/modules/naive_bayes.html
- James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer. Section 4.4.4 (naive Bayes with kernel density estimates of the class-conditional densities).
- Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman and Hall. Section 3.4 (the rule-of-thumb bandwidth).
