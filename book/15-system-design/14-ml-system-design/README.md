# 15.14 ML system design

> Track: **Core** · Time: ~95 min · Prerequisites: [15.11 A method for system design](../11-system-design-method/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md), [14.6 Model serving](../../14-ml-production/06-model-serving/README.md), [14.8 Monitoring and drift](../../14-ml-production/08-monitoring-and-drift/README.md)
>
> You will be able to: walk an ML system design question from business problem to monitoring in a fixed order, show with a simulation how a training feature computed differently from its serving twin inflates offline metrics, choose between an alert budget and a cost threshold, size a two-stage recommender and an online model with unit-checked estimates, and explain how a feedback loop starves a model of data.

**Origin.** "ML system design" is the interview and design-review version of what practitioners learned the hard way: the model is a small part of a larger system. Sculley and colleagues named the maintenance costs of that larger system in "Hidden technical debt in machine learning systems" (2015). Chip Huyen's *Designing Machine Learning Systems* (2022, chapter 8 develops degenerate feedback loops) and *AI Engineering* (2025) turned the lifecycle into a teachable sequence ([references](#references)). This chapter follows that sequence with its own simulations, and builds on the estimation method of [15.11](../11-system-design-method/README.md).

## Why this matters

A fraud model scores 0.56 average precision in the notebook and 0.30 in production. A recommender is retrained weekly and gets worse every week, because it only learns from what it chose to show. A "real-time" model is deployed for 10 million users and 80% of its predictions are never read. None of these is a modelling mistake. Each comes from a step of the design that was skipped: how the label is defined, which features exist at prediction time, what the metric rewards, how the model is served, what the model's own output does to its future data. An interviewer asking "design a fraud detector" is checking whether you walk through these steps in order.

## Intuition

An ML system is a loop, not a pipeline. Predictions change what users do, and what users do becomes tomorrow's training data.

```mermaid
flowchart LR
    P[1 Business problem<br/>and ML framing] --> D[2 Data and labels]
    D --> F[3 Features<br/>offline = online]
    F --> T[4 Training and<br/>offline metrics]
    T --> S[5 Serving<br/>batch or online]
    S --> M[6 Monitoring and<br/>online metrics]
    M -->|feedback, drift| D
```

Six questions, in this order, with the failure each one prevents:

| Step | Question | Typical failure if skipped |
| --- | --- | --- |
| 1 Framing | What decision does a prediction change, and what does a wrong one cost? | A model that is accurate on a metric nobody cares about |
| 2 Data and labels | Where do labels come from, how late, and how biased? | Training on yesterday's fraud rate; labels that exist only for what was shown |
| 3 Features | Can the serving system compute this feature at prediction time, the same way? | Training-serving skew; leaking the future |
| 4 Training and offline metrics | How is the split made, and which metric matches the decision? | A random split that leaks; accuracy on 3% positives |
| 5 Serving | Batch or online, how many requests per second, what latency? | An over- or under-built serving stack |
| 6 Monitoring | What tells us the world or the loop changed? | Silent decay |

A second picture: most real designs are a **funnel**. Scoring every item for every user with an expensive model is too costly, so a cheap stage cuts millions of candidates to hundreds and an expensive stage ranks those. Fraud detection uses the same shape (cheap rules, then a model, then human review) because the last stage is the most expensive per case.

## The idea, precisely

**Framing.** Turn the business goal into a prediction, a decision rule, and a cost. For fraud: predict P(fraud | transaction, history); block or review when the expected loss of letting it through exceeds the cost of friction. If a false negative costs c_FN and a false positive costs c_FP, and the model's probabilities are calibrated, flagging when

```text
p · c_FN > (1 − p) · c_FP        i.e.        p > c_FP / (c_FP + c_FN)
```

minimises expected cost. When people cannot review more than K cases a day, use an **alert budget** instead: flag the top K scores.

**Labels.** A label is an event that arrives later. If fraud is confirmed by a chargeback with a delay of mean d days (assume exponentially distributed), an event of age a days has been confirmed with probability 1 − e^(−a/d). The most recent data therefore looks cleaner than it is. Averaged over ages uniform on [0, W], the share of true positives already labelled is

```text
1 − (d / W) · (1 − e^(−W/d))
```

**Skew.** *Training-serving skew* means the model sees a different feature distribution at serving than in training. The most damaging cause is **leakage by time**: a training pipeline computes a feature with information from after the prediction moment (a daily batch aggregate that includes later events), while the online system can only know the past. Fix it with point-in-time features, one feature definition shared by both paths, and a logged-feature parity check ([15.15](../15-ml-design-patterns/README.md) covers the Transform and Feature Store patterns).

**Capacity.** The method of [15.11](../11-system-design-method/README.md) applies unchanged. Average QPS is daily requests divided by 86,400; peak QPS is average times a peak factor; Little's law gives requests in flight, peak QPS × service time; divide by what a server can run concurrently at a safe utilisation to get the server count. Memory for a dense table is rows × dimension × bytes per value.

## Build it

The code is in [`src/ml_sysdesign.py`](src/ml_sysdesign.py). All data are synthetic.

### Step 1: a fraud problem

Card transactions for 3,000 cards over six days. Ordinary use is about three transactions per card per day. A compromised card-day has a burst of 3 to 8 transactions in 30 minutes with larger amounts. The label `is_fraud` is known for every row (in real life it arrives late; see step 4).

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from ml_sysdesign import (make_transactions, count_whole_day, count_so_far_today, count_in_past,
                          feature_parity, average_precision, alert_budget_metrics, best_cost_threshold)

df = make_transactions()
print(df.head(3).round(2).to_string())
print(f"{len(df)} transactions, {df.is_fraud.sum()} fraudulent ({df.is_fraud.mean():.1%})")
```

```text
   card     t  amount  is_fraud  day
0  1386  0.05   12.88         0    0
1  2647  0.25   10.31         0    0
2  2821  0.27   13.10         0    0
55856 transactions, 1831 fraudulent (3.3%)
```

Fraud is rare, so accuracy is useless and we report average precision (the area under the precision-recall curve, see [6.6](../../06-classical-ml/06-evaluation-metrics/README.md)). The split is by time: train on days 0-3, test on days 4-5. A random split would put a burst of one card-day on both sides.

### Step 2: the same feature, computed two ways

The feature is "how many other transactions did this card make recently". A burst makes it large. Three ways to compute it:

- **whole day**: a nightly batch job counts all of the card's transactions that day, including ones after the row.
- **so far today**: the online system counts the card's earlier transactions today.
- **last 10 minutes**: a point-in-time sliding window, using only the past.

```python
feats = {"whole day (batch)": count_whole_day(df),
         "so far today (online)": count_so_far_today(df),
         "last 10 minutes": count_in_past(df, 10)}
y = df.is_fraud.to_numpy()
train = (df.day < 4).to_numpy()
test = ~train

def fit_eval(train_feature, serve_feature):
    """Fit on one version of the feature, score on another; return average precision on the test days."""
    X = lambda f: np.column_stack([np.log1p(df.amount), f])
    model = LogisticRegression(max_iter=1000).fit(X(train_feature)[train], y[train])
    return average_precision(y[test], model.predict_proba(X(serve_feature)[test])[:, 1])

print("rows where batch and online disagree:",
      round(feature_parity(feats["whole day (batch)"], feats["so far today (online)"]), 3))
cases = [("whole day / whole day  (offline report)", "whole day (batch)", "whole day (batch)"),
         ("whole day / online     (in production)", "whole day (batch)", "so far today (online)"),
         ("online / online", "so far today (online)", "so far today (online)"),
         ("last 10 min / last 10 min", "last 10 minutes", "last 10 minutes")]
for label, a, b in cases:
    print(f"{label:<42} AP {fit_eval(feats[a], feats[b]):.3f}")
```

```text
rows where batch and online disagree: 0.693
whole day / whole day  (offline report)    AP 0.561
whole day / online     (in production)     AP 0.299
online / online                            AP 0.304
last 10 min / last 10 min                  AP 0.737
```

The offline report says 0.56. Deployed, the same model scores 0.30, because the whole-day count it learned from (it "knows" a burst is coming) does not exist at decision time. The two feature versions disagree on 69% of rows, and a parity monitor on logged features would flag this on day one. Training with the honest online feature gives 0.30 as well: that is what "so far today" is worth. The best result, 0.74, comes from a better point-in-time feature, not from a better model. Moral: fix features and their timing before the model.

### Step 3: from scores to decisions

The model outputs a score. Two ways to turn it into a decision.

```python
X10 = np.column_stack([np.log1p(df.amount), feats["last 10 minutes"]])
model = LogisticRegression(max_iter=1000).fit(X10[train], y[train])
p = model.predict_proba(X10[test])[:, 1]
yt = y[test]
print(f"test days: {len(yt)} transactions, {yt.sum()} fraudulent")
for budget in (100, 200, 400):
    m = alert_budget_metrics(yt, p, budget)
    print(f"alert budget {budget:>3}: caught {m['caught']:>3}  precision {m['precision']:.3f}  recall {m['recall']:.3f}")

c_fp, c_fn = 5, 200            # a wrongly blocked purchase costs 5, a missed fraud costs 200 (made-up units)
t_star = best_cost_threshold(yt, p, c_fp, c_fn)
for name, t in [("threshold 0.5", 0.5), ("cost-optimal", t_star)]:
    flag = p >= t
    cost = c_fp * (flag & (yt == 0)).sum() + c_fn * (~flag & (yt == 1)).sum()
    print(f"{name:<14} t = {t:.3f}  flagged {flag.sum():>4}  total cost {cost:>6}")
print(f"theory: c_FP / (c_FP + c_FN) = {c_fp / (c_fp + c_fn):.3f}")
```

```text
test days: 18603 transactions, 605 fraudulent
alert budget 100: caught  99  precision 0.990  recall 0.164
alert budget 200: caught 197  precision 0.985  recall 0.326
alert budget 400: caught 347  precision 0.868  recall 0.574
threshold 0.5  t = 0.500  flagged  390  total cost  53455
cost-optimal   t = 0.023  flagged 2529  total cost  27045
theory: c_FP / (c_FP + c_FN) = 0.024
```

With a budget of 200 reviews the team catches 197 of 605 frauds at 98.5% precision. More reviews catch more fraud at lower precision. The cost view reaches a different design: when a miss costs 40 times a false alarm, the best threshold is about 0.023, which flags 2,529 transactions, far more than any review team reads, so those cases need an automated action (a step-up verification, for example) rather than a human. The default threshold 0.5 flags only 390 and costs almost twice as much. Choosing the threshold is a product decision, and the search over observed scores lands near the theoretical c_FP / (c_FP + c_FN). The theory assumes calibrated probabilities, which resampling would break ([15.15](../15-ml-design-patterns/README.md)).

### Step 4: labels arrive late

```python
import math
from ml_sysdesign import observed_positive_rate, window_positive_rate

true_rate, d = 0.01, 10.0       # 1% of transactions are fraud; chargebacks confirm after 10 days on average
for age in (1, 7, 30):
    print(f"events {age:>2} days old: labelled fraud rate {observed_positive_rate(true_rate, d, age):.4f}")
for w in (7, 60):
    print(f"last {w:>2} days of data: labelled rate {window_positive_rate(true_rate, d, w):.4f}")

rng = np.random.default_rng(0)                    # check the closed form by simulation
ages = rng.uniform(0, 7, 400_000)
is_fraud = rng.random(400_000) < true_rate
delay = rng.exponential(d, 400_000)
print(f"simulated, 7-day window:  {np.mean(is_fraud & (delay < ages)):.4f}")
```

```text
events  1 days old: labelled fraud rate 0.0010
events  7 days old: labelled fraud rate 0.0050
events 30 days old: labelled fraud rate 0.0095
last  7 days of data: labelled rate 0.0028
last 60 days of data: labelled rate 0.0083
simulated, 7-day window:  0.0028
```

A model retrained on the freshest week sees a fraud rate of 0.28% where the truth is 1%, and its predicted base rate comes out about 3.6 times too low. The usual remedies are to train on data old enough to be mostly labelled, to use a fast proxy label (a customer dispute opened today) next to the slow one, or to model the delay explicitly. The choice is a trade between freshness and label quality.

## A second worked design: the feed recommender

Fraud was a classification problem with delayed labels. A feed recommender has the opposite shape: labels (clicks) are immediate but only exist for what was shown, and the candidate set is huge.

### Step 5: the two-stage funnel

Items and users are unit vectors. The "true" relevance an expensive ranker computes is the dot product plus a quality term and a freshness bonus; cheap retrieval uses the dot product alone, the approach of the two-stage systems described by Covington et al. (2016). With 20,000 items, how many candidates must retrieval pass on?

```python
from ml_sysdesign import make_catalogue, funnel_recall

users, items, quality, fresh = make_catalogue(n_items=20_000, n_users=100, dim=16, seed=0)
print("candidates  full-model scores per request  recall of the exhaustive top 10")
for n_cand in (50, 200, 1000, 5000):
    print(f"{n_cand:>10}  {n_cand:>29,}  {funnel_recall(users, items, quality, fresh, n_cand):>30.3f}")
```

```text
candidates  full-model scores per request  recall of the exhaustive top 10
        50                             50                           0.273
       200                            200                           0.584
      1000                          1,000                           0.929
      5000                          5,000                           1.000
```

The funnel is a recall-versus-cost curve. 1,000 candidates recover 93% of the exhaustive top 10 while running the expensive model on 5% of the catalogue. The loss comes from the retrieval stage never passing an item the ranker would have chosen, a mistake no later stage can undo, so measure the recall of each stage against the stage after it. At production scale the dot-product stage is an approximate nearest-neighbour search ([13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)).

### Step 6: the feedback loop

The recommender shows 5 items per round, ranks by estimated click rate, and learns only from what it shows. There are 300 items. 200 have history; 100 are new with no estimate. Five of the new items are genuinely better (click rate 0.12 against 0.03). With no exploration they are never shown, so the data can never reveal them. Exploration replaces each slot, with probability ε, by a random item.

```python
from ml_sysdesign import simulate_feedback_loop

true_ctr = np.full(300, 0.03)
true_ctr[200:205] = 0.12
print("epsilon  clicks (mean of 10 runs)  distinct items ever shown")
for eps in (0.0, 0.1, 0.3, 1.0):
    runs = [simulate_feedback_loop(true_ctr, seen_before=200, rounds=1000, slots=5, epsilon=eps, seed=s)
            for s in range(10)]
    print(f"{eps:>7.1f}  {np.mean([r['clicks'] for r in runs]):>23.1f}  "
          f"{np.mean([r['items_ever_shown'] for r in runs]):>25.1f}")
```

```text
epsilon  clicks (mean of 10 runs)  distinct items ever shown
    0.0                    146.4                      200.0
    0.1                    182.4                      282.2
    0.3                    221.1                      299.3
    1.0                    158.9                      300.0
```

Without exploration, 100 items are never shown and clicks stay at 146. Some exploration finds the good items and raises clicks to about 221 at ε = 0.3. Pure random display (ε = 1) gets about 159, because it never uses what it has learned. The best ε is in between and depends on how long items live. This is a degenerate feedback loop ([Huyen 2025](#references), chapter 10): the model's output decides which data it will ever see. Remedies are exploration, logging the propensity (the probability with which each item was shown) so that later training can correct for it, and a small holdout slice served by a random or old policy to measure the truth.

### Step 6b: engagement versus exposure diversity

A ranker that maximises predicted clicks shows each user more of what they already click. For a user whose taste is one topic, the best list for the click metric is ten items from that topic. Nothing in the system is broken, yet the sum over millions of users is a feed that narrows what everyone sees. The remedy that fits in a ranking stage is **re-ranking for diversity**. **Maximal marginal relevance** (MMR, [Carbonell and Goldstein 1998](#references)) builds the list greedily: at each position pick the item that maximises

```text
(1 − λ) · relevance(item)  −  λ · max over already-chosen items j of similarity(item, j)
```

With λ = 0 this is plain top-k by relevance; as λ grows, an item too similar to something already in the list is pushed down. We measure two things per list of 10 items, averaged over users. **Expected clicks** is the sum of click probabilities (a logistic function of the user-item cosine, 50% at 0.8). **Exposure diversity** is the entropy of the topic shares in the list (0 for a one-topic list, ln 8 ≈ 2.08 for all eight topics in equal parts), and the share of users who see at least three topics. The synthetic catalogue has 8 topics and 3,000 items, and 300 users who mostly like one or two topics; the re-ranker works on the 200 most relevant items for each user.

```python
from ml_sysdesign import feed_tradeoff, make_topic_feed, mmr_rerank, top_k_indices

users_t, items_t, topic_t = make_topic_feed(n_items=3000, n_users=300, n_topics=8, dim=16, seed=0)
print("lambda  expected clicks per feed  topic entropy  users seeing >= 3 topics")
for lam in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
    r = feed_tradeoff(users_t, items_t, topic_t, lam)
    print(f"{lam:6.1f}  {r['clicks']:24.2f}  {r['entropy']:13.3f}  {100 * r['three_topics']:23.0f}%")
u = users_t[0]
rel = items_t @ u
pure = top_k_indices(rel, 10).tolist()
print("lambda = 0 equals top-10 by relevance:", mmr_rerank(rel, items_t, 10, 0.0) == pure)
```

```text
lambda  expected clicks per feed  topic entropy  users seeing >= 3 topics
   0.0                      5.73          0.299                       17%
   0.1                      5.72          0.328                       20%
   0.2                      5.67          0.360                       22%
   0.3                      5.49          0.419                       27%
   0.4                      4.93          0.511                       35%
   0.5                      3.56          0.649                       48%
   0.7                      1.96          0.821                       63%
   1.0                      1.73          0.846                       65%
lambda = 0 equals top-10 by relevance: True
```

The curve is flat at first and then falls. Up to λ = 0.3 the feed gains topic entropy (0.30 to 0.42) and the share of users who see three topics rises from 17% to 27% while expected clicks fall by under 5%, because a user with two tastes loses little by seeing the second one. Beyond λ = 0.4 each extra step of diversity costs clicks quickly, and at λ = 1 the lists reach 0.85 nats at 30% of the clicks. There is no right λ in the data: the table shows what each choice buys and costs, and someone has to decide. Two cautions. This click model is static and counts only the clicks on the list shown, so it cannot see the long-run effects the diversity is meant to protect (users who tire of a narrow feed, creators who never get shown); only an experiment over weeks can. And topic entropy is a crude proxy: eight labelled topics are a modelling choice, and what counts as a different viewpoint inside one topic is invisible to it.

The cost of a narrow feed falls partly on people outside the click metric: users who are never shown a different view, creators in topics that lose exposure, and a public conversation that the platform shapes without being paid or measured for it. Economists call such costs **externalities**. An optimisation that sees only clicks will not weigh them, so they have to enter the system as an explicit objective (the MMR term above), a constraint (at least three topics in every list), or an audit with its own metric and owner; [16.2 Fairness](../../16-safety-ethics-law/02-fairness/README.md) treats measurement of unequal exposure and its trade-offs in detail. Gift and Deza (2021) raise the same concern when they discuss the unintended consequences of engagement-driven systems: a team shipping a recommender is responsible for effects that no metric on its dashboard shows.

### Step 7: batch or online, and how many servers

```python
from ml_sysdesign import prediction_workload, capacity_plan, embedding_table_bytes

users_total, active_share, requests_each = 10_000_000, 0.20, 5
for refresh in (1, 2):
    w = prediction_workload(users_total, active_share, requests_each, refresh_per_day=refresh)
    print(f"batch, {refresh}x per day: {w['batch_predictions']:>12,.0f} predictions, "
          f"{w['batch_wasted_fraction']:.0%} never seen, stale up to {w['batch_max_staleness_h']:.0f} h")
print(f"online: {w['online_predictions']:>20,.0f} predictions, only for requests that happen, fresh context")

plan = capacity_plan(daily_requests=w["online_predictions"], peak_to_average=3, service_time_s=0.040,
                     cores_per_server=8, target_utilisation=0.5)
print({k: round(v, 1) for k, v in plan.items()})
assert abs(plan["peak_qps"] * 0.040 - plan["in_flight"]) < 1e-9        # Little's law, by hand
print(f"item table, 100M items x 64 dims x 4 bytes: {embedding_table_bytes(100e6, 64) / 1e9:.1f} GB")
```

```text
batch, 1x per day:   10,000,000 predictions, 80% never seen, stale up to 24 h
batch, 2x per day:   20,000,000 predictions, 90% never seen, stale up to 12 h
online:           10,000,000 predictions, only for requests that happen, fresh context
{'avg_qps': 115.7, 'peak_qps': 347.2, 'in_flight': 13.9, 'servers': 4.0}
item table, 100M items x 64 dims x 4 bytes: 25.6 GB
```

10 million users with 20% active per day make 10 million requests either way, but batch scoring computes a recommendation for every user once a day (80% of them never read) and is up to 24 hours stale; scoring twice a day halves staleness and doubles the work (the 90% assumes each active user reads only one of the two refreshes; a user with five requests spread over the day often sees both, which would make it nearer 80%). Online serving computes only what is asked for and can use the current context, at the price of a latency budget and servers sized for the peak: 116 average QPS becomes 347 at peak, which keeps about 14 requests in flight, and at 4 usable concurrent requests per server (8 cores at 50% utilisation) that is 4 servers. Such a table of the arithmetic is what an interviewer wants to see, with its assumptions listed. A hybrid is common: precompute for heavy users, compute online for the rest. The 25.6 GB table is where the memory question comes from, and it is the reason retrieval stages shard or compress their vectors ([15.6](../06-partitioning/README.md)).

## Use it

scikit-learn computes the metrics we wrote. Check ours against it, and use a pipeline so that feature preparation and model travel together (the fix for skew in the deployed artifact).

```python
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

print("average precision agrees with scikit-learn:",
      bool(np.isclose(average_precision(yt, p), average_precision_score(yt, p))))

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X10[train], y[train])
print("pipeline AP on the test days:", round(average_precision_score(yt, pipe.predict_proba(X10[test])[:, 1]), 3))
```

```text
average precision agrees with scikit-learn: True
pipeline AP on the test days: 0.737
```

Model-agnostic structure still lives outside the library: a feature store for point-in-time joins, a model registry, and a monitoring job that compares logged serving features with the training distribution ([14.8](../../14-ml-production/08-monitoring-and-drift/README.md)). For an LLM application the same six steps apply, with the "model" being a prompt, a retriever and a model call; the evaluation and feedback chapters of [Part 13](../../13-llm-and-agent-engineering/README.md) and the agent patterns of [15.16](../16-ai-agent-design-patterns/README.md) are the continuation.

## Common mistakes

- **Starting with the model.** A design that begins with "I would use a transformer" has skipped framing, labels and cost. Start with the decision and what an error costs.
- **Reporting offline numbers from features that do not exist online.** Any aggregate over a window that extends past the prediction time leaks. Compute training features as of the prediction time and compare logged serving features with them.
- **Random splits on time-dependent or grouped data.** Fraud bursts, user sessions and repeated customers put near-copies on both sides of the split. Split by time, or by the entity (card, user), at the level where the model will meet new data.
- **Picking accuracy or a 0.5 threshold.** With rare positives, use precision-recall metrics, then choose the threshold from costs or an alert budget.
- **Ignoring the feedback loop.** If the model decides what is shown, its training data is biased by its own past choices. Plan exploration, log propensities, keep a holdout.
- **Optimising clicks alone and calling the narrow feed a success.** The cost of a narrow feed falls on people outside the metric. Measure exposure diversity next to engagement, and make the trade-off an explicit, owned decision (Step 6b).
- **Skipping the numbers.** "Scale to millions of users" is not a design. Give QPS, latency, memory and server counts with units and stated assumptions, then say which assumption would change the answer.

## Summary

- Walk the design in order: business problem and framing, data and labels, features, training and offline metrics, serving, monitoring; the loop feeds new data back.
- Training-serving skew inflates offline metrics. In the fraud simulation a whole-day count scored 0.56 offline and 0.30 deployed, while a point-in-time window scored 0.74. Fix feature timing before touching the model.
- Choose the decision rule from costs (flag when p > c_FP / (c_FP + c_FN) for calibrated p) or from an alert budget when reviewers are limited.
- Labels arrive late: with mean delay d, the freshest W days show only the fraction 1 − (d / W)(1 − e^(−W/d)) of the true positives (28% for d = 10 and W = 7). Plan for it.
- A recommender is a funnel: cheap retrieval for recall, an expensive ranker for precision. Feedback loops starve the model of data on what it did not show, so explore, log propensities and hold out.
- Re-ranking with maximal marginal relevance trades clicks for exposure diversity along a curve (flat at first, steep later); the cost of a narrow feed falls outside the click metric, so it must be an explicit objective, constraint or audit.
- Estimate with units: QPS, Little's law for requests in flight, servers at a safe utilisation, bytes for tables, and compare batch against online by wasted and stale predictions.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28 (NeurIPS 2015)*.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media. Chapter 8 (data distribution shifts and monitoring; degenerate feedback loops).
- Huyen, C. (2025). *AI Engineering*. O'Reilly Media. Chapter 10, "AI Engineering Architecture and User Feedback" (degenerate feedback loops).
- Covington, P., Adams, J., Sargin, E. (2016). Deep neural networks for YouTube recommendations. *Proceedings of the 10th ACM Conference on Recommender Systems (RecSys 2016)*.
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly Media.
- Carbonell, J., Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. *Proceedings of SIGIR 1998*, 335–336. https://doi.org/10.1145/290941.291025
- Gift, N., Deza, A. (2021). *Practical MLOps*. O'Reilly. Chapter 12 (unintended consequences, engagement and exposure).
- Little, J. D. C. (1961). A proof for the queuing formula L = λW. *Operations Research* 9(3), 383-387.
