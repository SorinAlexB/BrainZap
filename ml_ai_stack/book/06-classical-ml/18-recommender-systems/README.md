# 6.18 Recommender systems

> Track: **Deep** · Time: ~130 min · Prerequisites: [6.4 Regularization](../04-regularization/README.md), [6.8 k-nearest neighbors](../08-k-nearest-neighbors/README.md), [2.8 Singular value decomposition](../../02-math-foundations/08-singular-value-decomposition/README.md), [2.15 Optimization and gradient descent](../../02-math-foundations/15-gradient-descent/README.md)
>
> You will be able to: build bias baselines, item-based collaborative filtering and matrix factorization (SGD and ALS) from scratch, evaluate them with RMSE and with ranking metrics (precision@k, recall@k, NDCG@k), explain why the model with the best RMSE is often not the best recommender, train BPR on implicit feedback with a time split, build a two-stage retrieval and ranking system, measure coverage, novelty and diversity, and compare rankers online with A/B tests and interleaving.

**Origin.** The term "collaborative filtering" comes from Xerox PARC's Tapestry mail system ([Goldberg et al. 1992](#references)), and GroupLens automated it for Usenet news by predicting a user's rating from the ratings of similar users ([Resnick et al. 1994](#references)). Matrix factorization became the dominant method during the Netflix Prize (2006 to 2009), after Simon Funk published a simple SGD recipe in 2006; [Koren, Bell and Volinsky (2009)](#references) summarize the approach.

## Why this matters

A shop with 100,000 products, a music service with 50 million tracks, a news site with fresh articles every minute: no user can browse the catalogue, so a model decides what they see. Two things make this unlike the supervised problems of earlier chapters. First, the data is a huge, almost empty user-by-item table: a typical user has rated or bought a tiny fraction of a percent of the items. Second, the goal is a short ordered *list* per user, not one prediction per row. A team that optimizes rating error because that is what a regression course taught them can ship a model that is worse at the actual job than "recommend the bestsellers". This chapter shows that happening and how to measure the right thing.

## Intuition

Four people have rated four films, two action (A1, A2) and two romance (R1, R2), on a 1 to 5 scale. Question marks are films they have not rated.

| | A1 | A2 | R1 | R2 |
| --- | --- | --- | --- | --- |
| Ann | 5 | 4 | 1 | ? |
| Bob | ? | 1 | 5 | 4 |
| Cat | 4 | ? | 2 | 1 |
| Dan | 1 | 2 | ? | 5 |

You can fill in the gaps without knowing anything about the films. Ann and Cat have the same tastes on everything they both rated (both like action, dislike romance), and so do Bob and Dan. Ann should dislike R2; Dan should like R1. That is **collaborative filtering**: predictions come from patterns across users, not from item descriptions (which would be **content-based** filtering).

There are two ways to turn this into an algorithm.

- **Neighbourhood methods.** To predict Dan's rating of R1, find the films most similar to R1 (similar = rated alike by the same people; R2 here) and average Dan's ratings of those. This is item-based kNN, the method of [Sarwar et al. (2001)](#references), and it is chapter 6.8's kNN applied to the columns of the table.
- **Latent factor models.** Suppose each film has a hidden "action versus romance" score and each user a hidden taste for it. A rating is roughly taste × score. If we learn one or a few such numbers per user and per item from the known cells, their products fill in the unknown ones. This is **matrix factorization**: approximate the ratings table R by a product P Qᵀ of a tall thin user matrix and a tall thin item matrix.

Nobody tells the model that the hidden dimension means "action versus romance". It discovers whatever dimensions best explain the ratings, the way PCA (chapter 6.15) discovers directions of variance.

## The idea, precisely

**Data.** Users u = 0..m−1, items i = 0..n−1, and a set K of observed pairs (u, i) with rating r_ui. K is tiny compared to m·n. We store it as three arrays (users, items, ratings), never as a dense m × n matrix.

**Baseline predictor.** Some users rate everything high; some items are loved by all. Model that first:

```text
b_ui = μ + b_u + b_i
```

where μ is the global mean rating, b_u the user's offset and b_i the item's offset. Fit the offsets by minimizing Σ_(u,i)∈K (r_ui − μ − b_u − b_i)² + λ(Σ b_u² + Σ b_i²). With the item offsets fixed, setting the derivative in b_u to zero gives

```text
b_u = Σ_{i rated by u} (r_ui − μ − b_i) / (λ + n_u)
```

where n_u is how many items u rated, and symmetrically for b_i. The λ in the denominator shrinks the offset of a user with only two ratings towards 0, which is ridge regression (chapter 6.4) in disguise. Alternating these two closed-form updates converges to the ridge solution.

**Item-based kNN.** Let z_ui = r_ui − b_ui be the residual after the baseline (0 where unobserved). The similarity of items i and j is the cosine of their residual columns, s_ij = z_iᵀz_j / (‖z_i‖‖z_j‖). The prediction for (u, i) uses the k items j that u rated and that are most similar to i:

```text
r̂_ui = b_ui + Σ_j s_ij · z_uj / Σ_j |s_ij|
```

**Matrix factorization.** Give each user a vector p_u ∈ ℝ^f and each item a vector q_i ∈ ℝ^f, with f (the number of factors) small, say 5 to 200. The biased model of [Koren et al. (2009)](#references) predicts

```text
r̂_ui = μ + b_u + b_i + p_uᵀ q_i
```

and minimizes the squared error over the **observed cells only**, plus an L2 penalty:

```text
J = Σ_{(u,i) ∈ K} (r_ui − r̂_ui)²  +  λ (b_u² + b_i² + ‖p_u‖² + ‖q_i‖²)
```

As in Koren et al., the penalty sits inside the sum, so a user with 50 ratings has their ‖p_u‖² penalized 50 times; that is exactly what the one-rating-at-a-time SGD below minimizes. The ALS version penalizes each vector once, λ(Σ‖p_u‖² + Σ‖q_i‖²). Both are reasonable; they just need different λ values. "Observed cells only" is the whole point. Classical SVD (chapter 2.8) needs a complete matrix, and filling the gaps with zeros or means tells the model that unrated means "rated 0", which is false.

**Training by SGD** (Funk's recipe). Visit the observed ratings in random order. For each one compute the error e = r_ui − r̂_ui and step against the gradient of that rating's term. The gradient of (r − r̂)² + λ‖p_u‖² with respect to p_u is −2e·q_i + 2λp_u, so with step size γ/2:

```text
b_u ← b_u + γ (e − λ b_u)
b_i ← b_i + γ (e − λ b_i)
p_u ← p_u + γ (e · q_i − λ p_u)
q_i ← q_i + γ (e · p_u − λ q_i)      (p_u and q_i updated simultaneously)
```

**Training by alternating least squares (ALS).** J is not convex in (P, Q) jointly, because of the product p_uᵀq_i. But fix Q and J becomes, for each user separately, a ridge regression of that user's centred ratings on the factor vectors of the items they rated:

```text
p_u = (Q_uᵀ Q_u + λ I)⁻¹ Q_uᵀ (r_u − μ)
```

where Q_u stacks the rows q_i for the items u rated and r_u are those ratings. Then fix P and solve for every q_i the same way. Each half-step finds the exact minimum over half the variables, so J can never increase. Every user's solve is independent of every other user's, which is why ALS parallelizes well and was the method of choice for the Netflix data on clusters ([Zhou et al. 2008](#references); they scale λ by n_u, the number of the user's ratings, which recovers the per-rating penalty of the SGD objective). Our ALS uses the model μ + p_uᵀq_i without explicit biases; the factors absorb them.

**Ranking metrics.** In the end each user sees a list. For one user, let `rec` be the top-k recommended items and `rel` the set of relevant held-out items (here: held-out items rated 4 or 5).

```text
precision@k = |rec ∩ rel| / k
recall@k    = |rec ∩ rel| / |rel|
DCG@k       = Σ_{pos=1..k} gain(rec_pos) / log₂(pos + 1)
NDCG@k      = DCG@k / (DCG@k of the best possible ordering)
```

Precision and recall ignore order inside the top k. **Discounted cumulative gain** ([Järvelin and Kekäläinen 2002](#references)) rewards putting good items first: a hit at position 1 counts fully, at position 3 it counts 1/log₂4 = 0.5. Dividing by the ideal DCG puts NDCG in [0, 1]. We use the held-out rating as the gain; another common choice is 2^rel − 1, which rewards 5-star hits even more. Every metric is averaged over users.

## Build it

The code lives in [`src/recsys_scratch.py`](src/recsys_scratch.py).

### Step 1: factorize the four-film table

`ALS` takes ratings as arrays of user ids, item ids and values. With f = 2 factors it fills in the question marks of the Intuition table.

```python
import numpy as np
from recsys_scratch import ALS, Ratings, rmse

R_toy = np.array([[5, 4, 1, np.nan],
                  [np.nan, 1, 5, 4],
                  [4, np.nan, 2, 1],
                  [1, 2, np.nan, 5]])
u_toy, i_toy = np.nonzero(~np.isnan(R_toy))
toy = Ratings(u_toy, i_toy, R_toy[u_toy, i_toy], n_users=4, n_items=4)

als_toy = ALS(n_factors=2, reg=0.5, n_iters=50).fit(toy)
missing_u, missing_i = np.array([0, 1, 2, 3]), np.array([3, 0, 1, 2])
for name, film, pred in zip(["Ann", "Bob", "Cat", "Dan"], ["R2", "A1", "A2", "R1"],
                            als_toy.predict(missing_u, missing_i)):
    print(f"{name} on {film}: {pred:.2f}")
print("item factors (rows A1, A2, R1, R2):")
print(als_toy.Q_.round(2))
```

Expected output:

```text
Ann on R2: 1.27
Bob on A1: 1.27
Cat on A2: 3.35
Dan on R1: 4.39
item factors (rows A1, A2, R1, R2):
[[ 1.17 -0.61]
 [ 1.03  0.13]
 [-1.29  0.25]
 [-0.83  1.18]]
```

The predictions match common sense, and the first factor came out positive for both action films and negative for both romance films. Nobody told it about genres.

### Step 2: a realistic synthetic dataset

Real rating data (MovieLens, Netflix) cannot be downloaded here, so `make_synthetic_ratings` simulates it. 500 users and 300 items each get a hidden 4-dimensional taste or profile vector plus a bias; ratings are the model's score plus noise, rounded to 1..5 stars. Two features of real data are built in: popular items get far more ratings (a long tail), and users mostly rate items they expect to like. Because we know the true scores, we can also compute the best RMSE any model could reach.

```python
from recsys_scratch import make_synthetic_ratings, split_ratings

data = make_synthetic_ratings(n_users=500, n_items=300, seed=0)
train_full, test = split_ratings(data, test_frac=0.2, seed=0)
train, valid = split_ratings(train_full, test_frac=0.2, seed=1)

counts = np.sort(np.bincount(data.items, minlength=data.n_items))[::-1]
print(f"{len(data)} ratings, density {len(data) / (data.n_users * data.n_items):.1%}")
print("stars 1..5:", np.bincount(data.ratings.astype(int))[1:])
print(f"ratings per item: max {counts.max()}, median {np.median(counts):.0f}, min {counts.min()}")
print(f"the top 10% of items hold {counts[:30].sum() / counts.sum():.0%} of the ratings")
print(f"train {len(train)}, valid {len(valid)}, test {len(test)}")
best = rmse(test.ratings, np.clip(test.true_scores, 1, 5))
print(f"RMSE of the true noise-free scores on test: {best:.3f}")
```

Expected output:

```text
17644 ratings, density 11.8%
stars 1..5: [ 194 1054 3644 5515 7237]
ratings per item: max 405, median 41, min 12
the top 10% of items hold 33% of the ratings
train 11263, valid 2842, test 3539
RMSE of the true noise-free scores on test: 0.480
```

Most ratings are 4 or 5 stars, as on real platforms, because people choose what to watch. Real datasets are far sparser (MovieLens 1M is about 4% dense and Netflix about 1%), which only makes the problem harder. The 0.480 is the floor: the noise and the rounding to whole stars cannot be predicted.

### Step 3: baselines and item-based kNN

Every recommender should be compared with the trivial models first.

```python
from recsys_scratch import BiasBaseline, GlobalMean, ItemKNN

def val_rmse(model):
    return rmse(valid.ratings, model.predict(valid.users, valid.items))

print(f"global mean        valid RMSE {val_rmse(GlobalMean().fit(train)):.3f}")
print(f"mu + b_u + b_i     valid RMSE {val_rmse(BiasBaseline(reg=5).fit(train)):.3f}")
for k in [10, 50]:
    print(f"item kNN, k = {k:<3}  valid RMSE {val_rmse(ItemKNN(k=k).fit(train)):.3f}")
```

Expected output:

```text
global mean        valid RMSE 0.964
mu + b_u + b_i     valid RMSE 0.799
item kNN, k = 10   valid RMSE 0.754
item kNN, k = 50   valid RMSE 0.747
```

The biases alone remove much of the error: "this user is generous" and "this item is good" explain a lot. Neighbours explain more.

### Step 4: matrix factorization by SGD

`FunkSVD` implements the four update rules above. Watch the training and validation error per epoch, without and with regularization.

```python
from recsys_scratch import FunkSVD

for reg in [0.0, 0.1]:
    sgd = FunkSVD(n_factors=10, lr=0.03, reg=reg, n_epochs=30, seed=0).fit(train, valid)
    print(f"reg = {reg}")
    print("  train RMSE every 5 epochs:", np.round(sgd.train_rmse_[4::5], 3))
    print("  valid RMSE every 5 epochs:", np.round(sgd.valid_rmse_[4::5], 3))
    print(f"  best valid {min(sgd.valid_rmse_):.3f} at epoch {int(np.argmin(sgd.valid_rmse_)) + 1}")
```

Expected output:

```text
reg = 0.0
  train RMSE every 5 epochs: [0.725 0.568 0.453 0.392 0.356 0.332]
  valid RMSE every 5 epochs: [0.8   0.795 0.812 0.834 0.852 0.868]
  best valid 0.794 at epoch 8
reg = 0.1
  train RMSE every 5 epochs: [0.759 0.723 0.639 0.564 0.519 0.49 ]
  valid RMSE every 5 epochs: [0.8   0.792 0.766 0.744 0.734 0.724]
  best valid 0.724 at epoch 30
```

Without regularization the model memorizes: training error keeps falling to 0.33, well below the 0.48 noise floor, while validation error turns up after epoch 8. A user with 10 ratings and 10 free factor values plus a bias can fit their ratings exactly. With λ = 0.1 the validation error is still falling at epoch 30. Regularization strength, number of factors and number of epochs are the hyperparameters to tune on the validation set.

### Step 5: matrix factorization by ALS

ALS needs no learning rate. Each iteration solves 500 + 300 small ridge regressions exactly.

```python
for reg in [1, 3, 10]:
    for f in [5, 10]:
        als = ALS(n_factors=f, reg=reg, n_iters=10, seed=0).fit(train)
        print(f"reg = {reg:<2} factors = {f:<2}  valid RMSE {val_rmse(als):.3f}")
als = ALS(n_factors=10, reg=3, n_iters=10, seed=0).fit(train)
print("objective J per iteration:", np.round(als.objective_[:6]).astype(int))
```

Expected output:

```text
reg = 1  factors = 5   valid RMSE 0.709
reg = 1  factors = 10  valid RMSE 0.783
reg = 3  factors = 5   valid RMSE 0.726
reg = 3  factors = 10  valid RMSE 0.727
reg = 10 factors = 5   valid RMSE 0.838
reg = 10 factors = 10  valid RMSE 0.831
objective J per iteration: [11081  9057  6372  5780  5542  5431]
```

The objective falls at every iteration, as the theory promised. Too little regularization with many factors overfits (reg 1, 10 factors); too much shrinks everything towards the global mean (reg 10). The data was generated with 4 taste dimensions plus two biases, and our ALS has no explicit bias terms, so it needs a factor or two beyond 4 to represent them, which is consistent with 5 factors doing well.

A rating table with most cells missing is a matrix-completion problem. The alternation in ALS (solve for the users, then for the items) has a cousin that works on a small, mostly observed matrix: fill the gaps, take a truncated SVD, copy the approximation into the gaps only, and repeat. That is iterative SVD imputation, built in [6.15](../15-pca/README.md) (Step 7). ALS differs in that it never fills the gaps, it fits the factors on the observed ratings alone with a ridge penalty, which is what lets it scale to a table where 99% of the cells are missing.

### Step 6: RMSE is not the goal; ranking is

Now refit the tuned models on train + valid and do what a recommender actually does: for every user, score every item they have not rated, show the top 10, and check the list against their held-out test ratings. We add one more model that ignores the user entirely: rank items by how many 4 or 5 star ratings they received.

```python
from recsys_scratch import Popularity, evaluate_ranking

models = {
    "popularity": Popularity(),
    "mu + b_u + b_i": BiasBaseline(reg=5),
    "item kNN (k=50)": ItemKNN(k=50),
    "FunkSVD (SGD)": FunkSVD(n_factors=10, lr=0.03, reg=0.1, n_epochs=30, seed=0),
    "ALS": ALS(n_factors=5, reg=1, n_iters=10, seed=0),
}
print(f"{'model':<17} {'test RMSE':>9} {'P@10':>6} {'R@10':>6} {'NDCG@10':>8}")
for name, model in models.items():
    model.fit(train_full)
    err = "" if name == "popularity" else f"{rmse(test.ratings, model.predict(test.users, test.items)):.3f}"
    m = evaluate_ranking(model, train_full, test, k=10)
    print(f"{name:<17} {err:>9} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['ndcg']:>8.3f}")
print(f"users evaluated: {m['users']}")
```

Expected output:

```text
model             test RMSE   P@10   R@10  NDCG@10
popularity                   0.115  0.215    0.209
mu + b_u + b_i        0.807  0.032  0.057    0.042
item kNN (k=50)       0.737  0.052  0.095    0.083
FunkSVD (SGD)         0.675  0.065  0.129    0.107
ALS                   0.686  0.088  0.169    0.150
users evaluated: 485
```

The model with the best RMSE (SGD, 0.675) is far *worse* than "show everyone the bestsellers" at recommending, and so is every other rating model. Popularity cannot even predict a rating, yet it wins at ranking. Why?

A test item counts as a hit only if the user both **chose to rate it** and liked it. Rating-prediction models are trained only on the cells people chose to fill in, so they learn "if you watched it, how much did you like it", and they happily rank obscure items with high predicted stars that the user would never have picked. Which items get rated is itself information, and the popularity model uses it. This is the **missing-not-at-random** problem ([Steck 2010](#references)), and it is why [Cremonesi, Koren and Turrin (2010)](#references) found that rating-error rankings of algorithms do not carry over to top-N accuracy. The lesson: **evaluate the way the system will be used**, with ranking metrics on held-out interactions, and always include popularity as a baseline.

The fix is to model what users interact with, not only how they rate it. That is the subject of Step 7, of PureSVD in Use it, and of Exercise 4.

### Step 7: implicit feedback, a time split and BPR

Most real systems never see a star. They see clicks, plays, purchases and dwell time: **implicit feedback**, where a recorded event says "the user chose this" and a missing one is ambiguous (did not like it, or never saw it). Two habits change with it. The model learns to **rank** chosen items above the rest instead of predicting a rating, and the evaluation **splits by time**, because the system will be judged next week on what users do next week.

The code is in [`src/recsys_pipeline.py`](src/recsys_pipeline.py). `make_interactions` simulates 60 days of clicks by 1,000 users on 500 items. A user picks an item with probability proportional to its popularity times exp(taste match), never the same item twice. Item vectors cluster by genre, and the catalogue carries a noisy content vector for each item (think of an embedding of its description). Thirty percent of items are released during the period, and a new item gets a boost that fades over about a week. We train on days 0 to 49 and test on days 50 to 59.

**Bayesian personalized ranking (BPR)** ([Rendle et al. 2009](#references)) learns a vector per user and item from clicks alone. For a click (u, i) it samples an item j the user did not click and pushes the score x_ui = b_i + p_u·q_i above x_uj by maximising log σ(x_ui − x_uj), with L2 regularisation. It optimises the order directly, which is what top-k metrics reward, and it is the standard baseline for implicit feedback next to the weighted ALS of exercise 4.

```python
from recsys_pipeline import BPR, PopularityModel, make_interactions, ranking_report, recommend_lists, time_split

clicks = make_interactions()
c_train, c_test = time_split(clicks, 50)
test_users = sorted(set(c_test.users.tolist()))
unreleased = np.mean(clicks.release[c_test.items] >= 50)
print(f"{len(clicks.users)} clicks; train {len(c_train.users)}, test {len(c_test.users)} from {len(test_users)} users")
print(f"test clicks on items released after the cut-off: {unreleased:.1%}")

pop_model = PopularityModel().fit(c_train)
bpr = BPR(n_factors=16, lr=0.05, reg=0.01, n_epochs=30, seed=0).fit(c_train)
print("BPR loss every 5 epochs:", [round(x, 3) for x in bpr.loss_[::5]])
for name, model in {"popularity": pop_model, "BPR": bpr}.items():
    rep = ranking_report(recommend_lists(model, c_train, test_users), c_test, c_train)
    print(f"{name:<10} recall@10 {rep['recall']:.3f}  NDCG@10 {rep['ndcg']:.3f}")
```

Expected output:

```text
33698 clicks; train 28152, test 5546 from 969 users
test clicks on items released after the cut-off: 16.6%
BPR loss every 5 epochs: [0.497, 0.415, 0.326, 0.252, 0.219, 0.197]
popularity recall@10 0.116  NDCG@10 0.099
BPR        recall@10 0.173  NDCG@10 0.149
```

BPR beats popularity by about half on both metrics. Look at the second line, though: a sixth of next week's clicks go to items that did not exist when the model was trained. No collaborative model can recommend those; that share is the **item cold-start** problem, and only content features, a "new arrivals" slot or deliberate exploration can serve it. A random split of the clicks would have hidden it, because every item would have training clicks.

### Step 8: two stages, retrieval then ranking

A catalogue of millions cannot be scored by a heavy model for every request. Production recommenders split the work ([Covington et al. 2016](#references); [Yi et al. 2019](#references)): **candidate generation** pulls a few hundred items from cheap sources (an embedding model with an approximate-nearest-neighbour index, "trending now", "more from the same artist"), and a **ranker** with rich features orders them. The retriever is judged by **recall at the candidate count** (did the good items make it into the pool at all?); the ranker by NDCG@10 on that pool.

```mermaid
flowchart LR
    user["Request:<br/>user u, context"]:::client
    subgraph retrieval["Candidate generation (cheap, recall)"]
        emb["BPR / two-tower embeddings<br/>top 100 by dot product (ANN)"]:::service
        trend["Trending last 7 days<br/>top 20 not yet seen"]:::service
    end
    feats["Features per candidate:<br/>retrieval score and rank, popularity,<br/>recent clicks, item age,<br/>content match, genre share"]:::data
    ranker["Gradient-boosted ranker<br/>P(click in the next days)"]:::infra
    out["Top 10 shown<br/>+ logged impressions"]:::client
    logs[("Click and impression logs")]:::data
    cold["Item released after training<br/>(no clicks, no vector)"]:::risk
    loop["Feedback loop:<br/>only shown items get clicks"]:::risk
    user -->|"user vector"| emb
    user -->|"exclude seen"| trend
    emb -->|"100 ids + scores"| feats
    trend -->|"20 ids"| feats
    feats -->|"120 rows"| ranker
    ranker -->|"sort by P(click)"| out
    out -->|"clicks, skips"| logs
    logs -->|"retrain daily on a time split"| emb
    logs -->|"labels from the following days"| ranker
    cold -.->|"missed by the embedding source"| emb
    loop -.->|"popular items get more popular"| logs
    classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
    classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
    classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
    classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
    classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Several cheap sources feed one ranker; the red boxes are the cold-start gap and the feedback loop that the logs feed back into training.*

The ranker needs labels from a period the retriever did not train on. `TwoStage.fit` mimics production: it fits BPR on days 0 to 39, retrieves 100 candidates per user plus 20 trending items, labels each candidate 1 if the user clicked it on days 40 to 49, and trains a `HistGradientBoostingClassifier` on the features in the diagram. For serving, BPR is refitted on all 50 days.

```python
from recsys_pipeline import TwoStage, retrieve, trending_counts

seen_train, trend7 = c_train.seen(), trending_counts(c_train)
for label, n_trend in (("BPR top 100", 0), ("BPR top 100 + 20 trending", 20)):
    recall = []
    for u in test_users:
        cand, _ = retrieve(bpr, u, seen_train[u], 100, trend7, n_trend)
        truth = set(c_test.items[c_test.users == u].tolist())
        recall.append(len(truth & set(cand.tolist())) / len(truth))
    print(f"retrieval recall, {label:<26} {np.mean(recall):.3f}")

two_stage = TwoStage(lambda: BPR(n_factors=16, lr=0.05, reg=0.01, n_epochs=30, seed=0), n_candidates=100,
                     n_trending=20, label_days=10).fit(c_train)
print(f"{'':<12}{'recall@10':>10}{'NDCG@10':>9}{'coverage':>9}{'novelty':>8}{'genres':>7}")
for name, model in {"popularity": pop_model, "BPR": bpr, "two-stage": two_stage}.items():
    rep = ranking_report(recommend_lists(model, c_train, test_users), c_test, c_train)
    print(f"{name:<12}{rep['recall']:>10.3f}{rep['ndcg']:>9.3f}{rep['coverage']:>9.1%}{rep['novelty']:>8.2f}{rep['diversity']:>7.2f}")
```

Expected output:

```text
retrieval recall, BPR top 100                0.553
retrieval recall, BPR top 100 + 20 trending  0.594
             recall@10  NDCG@10 coverage novelty genres
popularity       0.116    0.099     5.6%    1.59   5.87
BPR              0.173    0.149    64.6%    2.64   4.29
two-stage        0.185    0.160    46.2%    2.61   4.32
```

The trending source lifts retrieval recall by 4 points: it catches recently released items that BPR has seen too few clicks for. The ranker adds about 7% NDCG over BPR's own order (0.160 against 0.149) by combining the BPR score with item age, recent clicks and the content match, signals that BPR cannot represent. In real systems the ranker's gains come from exactly such features (context, recency, price, the user's last session), and it is also where business rules and multiple objectives (clicks, watch time, purchases) are combined.

The last three columns are the **beyond-accuracy** metrics ([Kaminskas and Bridge 2016](#references)). **Coverage** is the share of the catalogue that appears in anyone's top 10: popularity shows the same 28 items to everyone (5.6%). **Novelty** is the mean of −log₂(share of users who clicked the item), higher for less obvious items. **Diversity** here is the number of distinct genres in a list. Popularity has the most genres per list but the least personal lists; the personal models trade some genre spread for relevance. A recommender that only optimises clicks drifts toward popular items, and the feedback loop in the diagram amplifies it, because items that are never shown never get the clicks that would make them look good. Teams track coverage and novelty next to NDCG and reserve slots for exploration.

Neural models slot into the same two stages. A **two-tower** model is BPR with networks: one tower embeds the user and context, the other the item and its content, trained with in-batch negatives and a correction for how often popular items appear as negatives ([Yi et al. 2019](#references)); its item tower also embeds new items from their content, which addresses the cold-start gap above. Sequence models such as SASRec ([Kang and McAuley 2018](#references)) read the user's recent items in order with self-attention and predict the next one. Language-model recommenders that phrase recommendation as text generation are an active area; whichever you try, judge it with this protocol: a time split, a popularity baseline, retrieval recall, NDCG@k and the beyond-accuracy columns.

### Step 9: online evaluation, A/B tests and interleaving

Offline metrics are computed on logs that the old system produced: users could only click what it showed them. The decision to ship is made online. An **A/B test** shows half of the sessions list A and half list B, and compares clicks (or purchases, or retention) per session ([Kohavi et al. 2020](#references)). **Team-draft interleaving** ([Radlinski et al. 2008](#references)) shows every session one merged list: in each round a coin decides which ranker picks first, each adds its best item not yet shown, and clicks are credited to the ranker that contributed the item. The ranker with more credited clicks wins the session. Because each user compares both rankers on the same request, the large differences between users (some click a lot, some never) cancel, and [Chapelle et al. (2012)](#references) found interleaving needed one to two orders of magnitude less traffic than A/B tests on the same changes.

We simulate it. Users click item k of a list with probability 0.85^k (they look less far down) times a sigmoid of the same utility that generated the data. We run each experiment 20 times with different random users and clicks, and count how often it finds a significant difference at the 5% level (its **power**).

```python
from recsys_pipeline import ab_test, click_probs, interleaving_test

all_users = range(clicks.n_users)
lists = {name: recommend_lists(model, c_train, all_users) for name, model in
         {"popularity": pop_model, "BPR": bpr, "two-stage": two_stage}.items()}
for name, rec in lists.items():
    print(f"expected clicks per session, {name:<10}: {np.mean([click_probs(clicks, u, rec[u], day=50).sum() for u in all_users]):.3f}")

for a, b in (("popularity", "BPR"), ("BPR", "two-stage")):
    for n in (1000, 4000):
        ab_power = np.mean([ab_test(lists[a], lists[b], clicks, n, day=50, seed=s)[1] < 0.05 for s in range(20)])
        il_power = np.mean([interleaving_test(lists[a], lists[b], clicks, n, day=50, seed=s)[1] < 0.05 for s in range(20)])
        print(f"{a} vs {b}, {n} sessions: power A/B {ab_power:.2f}, interleaving {il_power:.2f}")
```

Expected output:

```text
expected clicks per session, popularity: 0.371
expected clicks per session, BPR       : 0.624
expected clicks per session, two-stage : 0.684
popularity vs BPR, 1000 sessions: power A/B 1.00, interleaving 1.00
popularity vs BPR, 4000 sessions: power A/B 1.00, interleaving 1.00
BPR vs two-stage, 1000 sessions: power A/B 0.05, interleaving 0.55
BPR vs two-stage, 4000 sessions: power A/B 0.50, interleaving 1.00
```

The simulated users agree with the offline ranking: BPR earns far more clicks than popularity, and the two-stage system earns about 10% more than BPR. A large gap is found by either method with 1,000 sessions. The small one is where the methods differ. With 1,000 sessions the A/B test finds it 5% of the time, no better than its false-alarm rate, while interleaving finds it 55% of the time; with 4,000 sessions interleaving finds it every time and the A/B test half the time. Interleaving is therefore the standard first online filter for ranking changes; the A/B test then measures what the business cares about (revenue, retention, complaints) on the winners, with **guardrail metrics** that must not get worse.

Three things break online tests in recommendation. **Novelty effects**: users click a new layout because it is new, so run long enough to see the effect settle. **Interference**: a recommender changes what items become popular, so treatment and control share a catalogue and are not independent (marketplaces test by region or time slice for this reason). **Feedback loops**: tomorrow's training data is today's recommendations, so log which items were shown, not only which were clicked; with the show probabilities logged, inverse propensity weighting can estimate a new policy's clicks offline before any traffic is spent (the propensity weighting of [3.15](../../03-probability-and-statistics/15-causal-inference/README.md) applied to logged recommendations; the bandits of [11.1](../../11-reinforcement-learning/01-bandits/README.md) build exploration in from the start).

## Use it

scikit-learn has no recommender module, but its pieces do the heavy lifting, and they let us check our code.

### PureSVD: truncated SVD of the zero-filled matrix

Fill every missing cell with 0 and take a rank-f truncated SVD. As a rating predictor this is bad: it believes every unrated item was rated 0. As a ranking model it is strong, because a 0 really does mean "did not pick this", which is exactly the signal the rating-only models ignore. [Cremonesi et al. (2010)](#references) called this PureSVD.

```python
from sklearn.decomposition import TruncatedSVD
from recsys_scratch import to_dense

R_filled = np.nan_to_num(to_dense(train_full))           # missing -> 0

class PureSVD:
    def __init__(self, n_factors):
        self.svd = TruncatedSVD(n_components=n_factors, random_state=0)
    def fit(self, R):
        self.scores_ = self.svd.fit_transform(R) @ self.svd.components_
        return self
    def predict(self, users, items):
        return self.scores_[users, items]

for f in [5, 20]:
    m = evaluate_ranking(PureSVD(f).fit(R_filled), train_full, test, k=10)
    print(f"PureSVD f = {f:<2}  P@10 {m['precision']:.3f}  R@10 {m['recall']:.3f}  NDCG@10 {m['ndcg']:.3f}")
```

Expected output:

```text
PureSVD f = 5   P@10 0.179  R@10 0.333  NDCG@10 0.333
PureSVD f = 20  P@10 0.116  R@10 0.210  NDCG@10 0.192
```

Five factors beat popularity clearly. Twenty factors start to fit noise. The widely used model for this "implicit feedback" setting (clicks, plays, purchases) is the weighted ALS of [Hu, Koren and Volinsky (2008)](#references), which you build in Exercise 4.

### Check NDCG against scikit-learn

`sklearn.metrics.ndcg_score` takes the true gains and the model scores for every candidate item and uses the same linear gain and log₂ discount as our function.

```python
from sklearn.metrics import ndcg_score
from recsys_scratch import ndcg_at_k

rng = np.random.default_rng(0)
gains = rng.integers(0, 4, 50).astype(float)
scores = rng.normal(size=50)
order = np.argsort(-scores)
print(f"ours {ndcg_at_k(gains[order], gains, 10):.6f}   sklearn {ndcg_score([gains], [scores], k=10):.6f}")
```

Expected output:

```text
ours 0.510129   sklearn 0.510129
```

### Check an ALS half-step against Ridge

Each user's update is a ridge regression without intercept. scikit-learn's `Ridge` gives the same answer.

```python
from sklearn.linear_model import Ridge
from recsys_scratch import als_solve_side

t = train_full.ratings - train_full.ratings.mean()
Q = models["ALS"].Q_
P = als_solve_side(train_full.users, train_full.items, Q, t, train_full.n_users, reg=1.0)
sel = train_full.users == 7
ridge = Ridge(alpha=1.0, fit_intercept=False).fit(Q[train_full.items[sel]], t[sel])
print("max |difference| for user 7:", float(np.abs(ridge.coef_ - P[7]).max()) < 1e-12)
```

Expected output:

```text
max |difference| for user 7: True
```

### item2vec: embeddings for candidate generation

Item-based kNN stores a similarity table over all item pairs, which does not scale to millions of items. An alternative is to train word2vec on sessions (playlists, baskets, click streams), one vector per item, and retrieve nearest neighbours from an approximate-nearest-neighbour index ([Barkan and Koenigstein 2016](https://arxiv.org/abs/1603.04259)). We build it on synthetic playlists and compare it with item kNN and popularity in [10.5 Word embeddings, Step 8](../../10-applied-domains/05-word-embeddings/README.md). The trade-off is the usual one: the table is more exact on a small catalogue, the embedding is cheaper and generalises better when items have few interactions, and it is the natural candidate-generation stage in front of a reranker.

### Libraries

Two Python libraries cover most classical needs (not installed here, so the code is optional and not run). Surprise implements the explicit-rating models of this chapter (baselines, kNN variants, biased SVD) with cross-validation tools; `implicit` implements weighted ALS and related models for implicit feedback, with sparse matrices and multithreading.

```python
# no-run  (optional: pip install scikit-surprise implicit)
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
import pandas as pd

df = pd.DataFrame({"user": train_full.users, "item": train_full.items, "rating": train_full.ratings})
surprise_data = Dataset.load_from_df(df, Reader(rating_scale=(1, 5)))
cross_validate(SVD(n_factors=10, n_epochs=30, lr_all=0.03, reg_all=0.1), surprise_data, measures=["RMSE"], cv=5)

import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
user_items = sp.csr_matrix((train_full.ratings, (train_full.users, train_full.items)))
model = AlternatingLeastSquares(factors=16, regularization=0.1)
model.fit(user_items)
ids, scores = model.recommend(0, user_items[0], N=10)
```

At industrial scale (millions of users and items) recommendation is usually two stages: a cheap **candidate generation** step retrieves a few hundred items, for example by nearest-neighbour search over learned user and item embeddings, and a heavier **ranking** model, often gradient-boosted trees or a neural network over many features, orders them ([Covington, Adams and Sargin 2016](#references)). The factor vectors of this chapter are the simplest such embeddings; chapters [13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md) and [15.14](../../15-system-design/14-ml-system-design/README.md) take the system view.

## Common mistakes

- **Optimizing RMSE and shipping a ranker.** Step 6: the lowest-RMSE model was worse than popularity at top-10. Choose the offline metric that matches what users see, usually precision@k, recall@k or NDCG@k on held-out interactions.
- **Filling missing ratings with zeros or means and calling it a rating model.** For rating prediction, fit only the observed cells (SGD or ALS on K). Zero-filling is a deliberate choice that changes the question to "will the user interact?", which is fine for ranking (PureSVD) if you mean it.
- **Forgetting to exclude what the user already has.** Recommending items from the training history inflates offline numbers in some setups and annoys users in all of them. `recommend_top_k` masks them.
- **Leaking the future.** A random split of ratings lets the model train on a user's 2024 ratings to predict their 2021 ones. If timestamps exist, split by time (hold out each user's latest interactions), as chapter [6.19](../19-time-series-forecasting/README.md) does for forecasting.
- **Evaluating implicit feedback with a random split.** It hides the items that did not exist at training time (a sixth of next week's clicks in Step 7). Split by time, as the system will be used.
- **Judging the retriever by NDCG.** Candidate generation is judged by recall at the candidate count; the ranker can only reorder what reaches it.
- **Tracking only accuracy.** Popularity-heavy lists can score well and show 5% of the catalogue; track coverage and novelty and leave room for exploration, or the feedback loop narrows the catalogue further.
- **A/B testing every ranking tweak.** Small ranking differences need far more traffic in an A/B test than in an interleaved one (Step 9); filter with interleaving, confirm business metrics with an A/B test and guardrails.
- **No plan for cold start.** A new user or item has no factors. Fall back to popularity or content features, or fold the user in from their first few ratings with one ALS solve (Exercise 2).

## Summary

- Collaborative filtering predicts from patterns across users. Neighbourhood methods average similar items; latent factor models learn a vector per user and item and predict with a dot product.
- Always start with μ + b_u + b_i: per-user and per-item offsets with ridge shrinkage.
- Matrix factorization minimizes squared error on observed cells plus L2 regularization; train it by SGD (one rating at a time) or ALS (alternate exact ridge solves, monotone decrease, parallel per user).
- Ranking metrics: precision@k and recall@k count hits in the top k; NDCG@k also rewards putting them first and is normalized to [0, 1].
- Which items users choose to rate is information. Rating-only models ignore it and can lose to popularity; models of interactions (PureSVD, implicit ALS) use it. Always report a popularity baseline.

- Implicit feedback (clicks, plays) is modelled as a ranking problem: BPR pushes each clicked item above a sampled unclicked one. Evaluate with a time split; the share of test clicks on items unseen at training time is the cold-start gap no collaborative model can close.
- Production systems retrieve a few hundred candidates from several cheap sources (judged by recall) and order them with a feature-rich ranker trained on the following period (judged by NDCG). Two-tower and sequence models fit the same stages. Track coverage, novelty and diversity next to accuracy.
- Ship decisions are made online: team-draft interleaving detects small ranking differences with far less traffic than an A/B test; the A/B test then measures business and guardrail metrics. Watch for novelty effects, interference and feedback loops, and log impressions.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Goldberg, D., Nichols, D., Oki, B. M., Terry, D. (1992). Using collaborative filtering to weave an information tapestry. *Communications of the ACM*, 35(12), 61–70. https://doi.org/10.1145/138859.138867
- Resnick, P., Iacovou, N., Suchak, M., Bergstrom, P., Riedl, J. (1994). GroupLens: an open architecture for collaborative filtering of netnews. *Proceedings of CSCW 1994*, 175–186. https://doi.org/10.1145/192844.192905
- Sarwar, B., Karypis, G., Konstan, J., Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. *Proceedings of WWW 2001*, 285–295. https://doi.org/10.1145/371920.372071
- Funk, S. (2006). Netflix update: try this at home. Blog post, 11 December 2006. https://sifter.org/~simon/journal/20061211.html
- Zhou, Y., Wilkinson, D., Schreiber, R., Pan, R. (2008). Large-scale parallel collaborative filtering for the Netflix Prize. *Algorithmic Aspects in Information and Management (AAIM 2008)*, LNCS 5034, 337–348.
- Hu, Y., Koren, Y., Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. *Proceedings of ICDM 2008*, 263–272. https://doi.org/10.1109/ICDM.2008.22
- Koren, Y., Bell, R., Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer*, 42(8), 30–37. https://doi.org/10.1109/MC.2009.263
- Järvelin, K., Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446. https://doi.org/10.1145/582415.582418
- Steck, H. (2010). Training and testing of recommender systems on data missing not at random. *Proceedings of KDD 2010*, 713–722.
- Cremonesi, P., Koren, Y., Turrin, R. (2010). Performance of recommender algorithms on top-N recommendation tasks. *Proceedings of RecSys 2010*, 39–46.
- Covington, P., Adams, J., Sargin, E. (2016). Deep neural networks for YouTube recommendations. *Proceedings of RecSys 2016*, 191–198.
- Rendle, S., Freudenthaler, C., Gantner, Z., Schmidt-Thieme, L. (2009). BPR: Bayesian personalized ranking from implicit feedback. *Proceedings of UAI 2009*, 452–461. https://arxiv.org/abs/1205.2618
- Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumthekar, A., Zhao, Z., Wei, L., Chi, E. (2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. *Proceedings of RecSys 2019*, 269–277. https://research.google/pubs/pub48840/
- Kang, W.-C., McAuley, J. (2018). Self-attentive sequential recommendation. *Proceedings of ICDM 2018*, 197–206. https://arxiv.org/abs/1808.09781
- Kaminskas, M., Bridge, D. (2016). Diversity, serendipity, novelty, and coverage: a survey and empirical analysis of beyond-accuracy objectives in recommender systems. *ACM Transactions on Interactive Intelligent Systems*, 7(1), 2:1–2:42.
- Radlinski, F., Kurup, M., Joachims, T. (2008). How does clickthrough data reflect retrieval quality? *Proceedings of CIKM 2008*, 43–52. https://www.cs.cornell.edu/people/tj/publications/radlinski_etal_08b.pdf
- Chapelle, O., Joachims, T., Radlinski, F., Yue, Y. (2012). Large-scale validation and analysis of interleaved search evaluation. *ACM Transactions on Information Systems*, 30(1), 6:1–6:41. https://doi.org/10.1145/2094072.2094078
- Kohavi, R., Tang, D., Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
