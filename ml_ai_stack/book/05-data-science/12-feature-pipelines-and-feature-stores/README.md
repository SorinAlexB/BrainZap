# 5.12 Feature pipelines and feature stores

> Track: **Deep** · Time: ~80 min · Prerequisites: [5.11 Data modelling and incremental pipelines](../11-data-modelling-and-incremental-pipelines/README.md), [5.5 Feature engineering](../05-feature-engineering/README.md), [15.10 Stream processing](../../15-system-design/10-stream-processing/README.md)
>
> You will be able to: compute window features from an event log, build a point-in-time correct training set with an as-of join written from scratch and checked against pandas, show how joining labels to the latest feature values leaks the future and inflates offline metrics, compute the same features in a streaming job and find the small definitional differences that create training-serving skew, serve features from an online store with a time-to-live, and detect skew by comparing logged serving features with an offline recomputation.

**Origin.** Uber's Michelangelo platform ([Hermann and Del Balso 2017](#references)) introduced the shared feature store with offline and online stores fed by the same definitions; Feast (2019) and Tecton followed, and the pattern is in the ML design-pattern catalogue ([Lakshmanan, Robinson and Munn 2020](#references); a short version is pattern 26 in [15.15](../../15-system-design/15-ml-design-patterns/README.md)). Training-serving skew is one of the [Google Rules of ML](#references) (rules 29 to 37) and a central theme of [Sculley et al. 2015](#references). Point-in-time joins are as-of joins from time-series databases (kdb+, `pandas.merge_asof`). Chip Huyen's *Designing Machine Learning Systems* ([Huyen 2022](#references), chapters 5 and 10) covers feature engineering, leakage and feature stores in production.

## Why this matters

Most of an ML system's code computes features, and most of its silent failures live there. The two classic ones are leakage (training features that contain information from after the moment of prediction, so offline metrics look great and production disappoints) and skew (the training pipeline and the serving pipeline compute "the same" feature differently, so the model sees inputs in production it never saw in training). Both are invisible to unit tests on the model. Feature stores exist to make features computed once, correct at every point in time, and identical offline and online.

## Intuition

A prediction is made at a moment; it can only use what was known at that moment. A training example must therefore be assembled exactly as the prediction would have been: the label from later, the features from strictly before. The serving path must compute those features the same way, from the same definition, or the model is evaluated on one distribution and used on another.

```mermaid
flowchart LR
  events([Event log]):::client --> batch[Batch job: window features<br/>at many past times]:::service
  events --> stream[Streaming job: same features,<br/>updated per event]:::service
  batch --> offline[(Offline store:<br/>full history)]:::data
  stream --> online[(Online store:<br/>latest value per key, TTL)]:::data
  labels([Labels with timestamps]):::client --> join{"Join features<br/>to labels"}
  offline --> join
  join -->|"latest values"| leak[Future leaks into training:<br/>inflated offline metrics]:::risk
  join -->|"as-of: strictly before<br/>each label time"| train[Point-in-time<br/>training set]:::data
  train --> model[Model]:::service
  online -->|"request time"| model
  stream -->|"different definition<br/>or a lagging pipeline"| skew[Training-serving skew]:::risk
  model --> log[(Logged served features)]:::data
  log -->|"compare with offline<br/>recomputation"| skew
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

The offline store must answer "what was this feature at time t" for training, the online store "what is it now" for serving, and both must agree on the definition.

## The idea, precisely

**Window features.** For entity $u$ at time $t$, a feature aggregates events in $[t - w, t)$: counts, sums, the time since the last event. The open right end matters: the event that triggers a prediction is not known to a batch job that computes features "as of" that time.

**Point-in-time (as-of) join.** For each label row $(u, t_\ell, y)$ and feature rows $(u, t_f, x)$, attach $x$ from the row with the largest $t_f < t_\ell$. Joining instead to the latest $t_f$ overall (often after $t_\ell$) leaks the future: features then reflect what happened after the prediction moment, including the outcome itself.

**Training-serving skew.** Let $x_{\text{train}}(u, t)$ and $x_{\text{serve}}(u, t)$ be the values the two paths compute. Skew is any systematic difference between them: a different window boundary, a different source, a lagging stream, a unit change. Detect it by logging $x_{\text{serve}}$ at request time and recomputing $x_{\text{train}}$ offline for the same $(u, t)$.

**Online store and TTL.** The online store keeps the latest value per key and its write time. A read older than a time-to-live returns a default and is counted, so a stalled pipeline becomes a visible rate of defaults instead of silently stale features.

## Build it

The code is in [`src/feature_pipelines.py`](src/feature_pipelines.py). The data are synthetic purchase events for 400 users over 120 days. Users churn (stop buying) at random times, after a period of declining activity. The label at day $d$ is "no purchase in the next 14 days", for users active in the previous 30.

### Step 1: events, labels and window features

```python
import pandas as pd
from feature_pipelines import *

events = simulate_events()
labels = make_labels(events, range(40, 100, 5))
print(f"{len(events)} purchases; {len(labels)} labelled (user, day) pairs, churn rate {labels.churned.mean():.3f}")
sample = labels.iloc[:3]
print(pd.concat([sample, window_features(events, sample)], axis=1).to_string(index=False))
```

Expected output:

```text
28129 purchases; 4244 labelled (user, day) pairs, churn rate 0.228
 user_id   ts  churned  n_7d  n_30d  spend_30d  days_since
       0 40.0        1     0     13     367.92   14.586616
       1 40.0        1     0     19     630.64   11.143028
       2 40.0        0     6     23     660.42    1.487664
```

Each labelled row gets features computed only from purchases strictly before its timestamp. Because the window ends at the label time, the same function produces training rows for any past moment and serving rows for now.

### Step 2: the leak in a "latest value" join

A common shortcut: the training job runs on day 100 and joins each label to the feature table the nightly job wrote that day. Compare it with point-in-time features, validating on later labels as an offline team would, and then on production (labels from day 85 on, with features computed at prediction time).

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
train = labels[labels.ts <= 60].reset_index(drop=True)
valid = labels[(labels.ts > 60) & (labels.ts <= 75)].reset_index(drop=True)
prod = labels[labels.ts >= 85].reset_index(drop=True)

def point_in_time(df):
    return pd.concat([df, window_features(events, df)], axis=1)

latest = snapshot_features(events, 100.0).drop(columns="ts")
prod_x = point_in_time(prod)
for name, tr, va in [("latest-value join", train.merge(latest, on="user_id"), valid.merge(latest, on="user_id")),
                     ("point-in-time join", point_in_time(train), point_in_time(valid))]:
    model = GradientBoostingClassifier(random_state=0).fit(tr[FEATURES], tr.churned)
    auc_val = roc_auc_score(va.churned, model.predict_proba(va[FEATURES])[:, 1])
    auc_prod = roc_auc_score(prod_x.churned, model.predict_proba(prod_x[FEATURES])[:, 1])
    print(f"{name:19} offline validation AUC {auc_val:.3f}, production AUC {auc_prod:.3f}")
```

Expected output:

```text
latest-value join   offline validation AUC 0.928, production AUC 0.885
point-in-time join  offline validation AUC 0.909, production AUC 0.946
```

The leaky model even looks better than the honest one in offline validation, because its validation rows leak in exactly the same way: a user's day-100 features say whether they bought anything after the label day, which is the label. In production, features come from before the prediction, the leaked signal is gone, and the model is clearly worse than the one trained on point-in-time features, which never saw the future and needed nothing that production cannot give it. Offline validation cannot catch this, since it shares the bug; only building training data the way serving works can.

### Step 3: an as-of join from scratch

A feature store's offline store holds feature values at many times (here, a nightly snapshot for days 30 to 89). Write the as-of join and check it against `pandas.merge_asof`.

```python
snapshots = pd.concat([snapshot_features(events, float(d)) for d in range(30, 90)], ignore_index=True)
ours = asof_join(train, snapshots, "user_id", "ts")
theirs = pd.merge_asof(train.sort_values("ts"), snapshots.sort_values("ts"), on="ts", by="user_id",
                       allow_exact_matches=False)
merged = ours.merge(theirs, on=["user_id", "ts", "churned"], suffixes=("", "_pd"))
print(f"{len(snapshots)} snapshot rows; joined {len(ours)} labels")
print("identical to pandas:", all(((merged[f] == merged[f + "_pd"]) | (merged[f].isna() & merged[f + "_pd"].isna())).all()
                                  for f in FEATURES))
print(ours.iloc[:2].to_string(index=False))
```

Expected output:

```text
23820 snapshot rows; joined 1933 labels
identical to pandas: True
 user_id   ts  churned  n_7d  n_30d  spend_30d  days_since
       0 40.0        1   0.0   14.0     390.49   13.586616
       1 40.0        1   0.0   20.0     666.95   10.143028
```

For a label at day 40, the join takes the snapshot written on day 39, the last one strictly before. "Strictly" matters: a snapshot stamped at the label time may have been computed from data up to that moment, which can include the event being predicted. Production feature stores add a lookback limit (ignore feature rows older than the feature's freshness guarantee) and key the join by entity and event time, exactly as here.

### Step 4: streaming features and training-serving skew

At serving time a streaming job maintains the same features event by event. Score 1,000 purchases as they happen (the request is triggered by the purchase) and compare the streaming values with the batch definition, for three versions of the streaming job.

```python
requests = events[events.ts > 80].sample(1000, random_state=0)[["user_id", "ts"]].reset_index(drop=True)
batch = window_features(events, requests)
for name, kw in [("same definition", {}), ("includes the triggering purchase", {"include_current": True}),
                 ("pipeline 12 hours behind", {"lag": 0.5})]:
    report = skew_report(replay(events, requests, **kw), batch, FEATURES)
    print(f"{name}:")
    print("  " + report.round(3).to_string(index=False).replace("\n", "\n  "))
```

Expected output:

```text
same definition:
     feature  mismatch_rate  mean_abs_diff
        n_7d            0.0            0.0
       n_30d            0.0            0.0
   spend_30d            0.0            0.0
  days_since            0.0            0.0
includes the triggering purchase:
     feature  mismatch_rate  mean_abs_diff
        n_7d            1.0          1.000
       n_30d            1.0          1.000
   spend_30d            1.0         30.684
  days_since            1.0          1.407
pipeline 12 hours behind:
     feature  mismatch_rate  mean_abs_diff
        n_7d          0.392          0.566
       n_30d          0.392          0.566
   spend_30d          0.392         16.584
  days_since          0.392          0.499
```

With the same definition the two paths agree exactly. Two realistic differences break that. If the online path counts the purchase that triggered the request, every single request differs from training: one more purchase in each window, more spend, and "days since last purchase" is always zero, a value the model never saw in training. If the streaming job lags by half a day, about 40% of requests see features missing recent events. Either would leave the model's offline metrics untouched and degrade it in production.

### Step 5: an online store with a time-to-live

The online store is refreshed nightly. Requests arrive throughout the day; the refresh job fails on days 95 to 97.

```python
defaults = {"n_7d": 0, "n_30d": 0, "spend_30d": 0.0, "days_since": 999.0}
store = OnlineStore(ttl=1.5, defaults=defaults)
hits = {}
for day in range(90, 101):
    if not 95 <= day <= 97:
        store.materialise(snapshot_features(events, float(day)), "user_id", written_at=float(day))
    todays = requests.assign(ts=day + (requests.index % 10) / 10.0)
    fresh = [store.get(u, t)[1] for u, t in zip(todays.user_id, todays.ts)]
    hits[day] = sum(fresh) / len(fresh)
print("share of reads served fresh features, by day:")
print(" ".join(f"{d}:{h:.2f}" for d, h in hits.items()))
```

Expected output:

```text
share of reads served fresh features, by day:
90:1.00 91:1.00 92:1.00 93:1.00 94:1.00 95:0.60 96:0.00 97:0.00 98:1.00 99:1.00 100:1.00
```

The first missed refresh is absorbed by the TTL (yesterday's values are still under 1.5 days old for most of the day); then reads fall back to defaults and the fresh-read rate drops, an obvious signal for an alert. Without a TTL the store would keep serving four-day-old features with no sign of trouble. The TTL should match how fast the features change and what the model tolerates; a default the model was trained on (or a fallback model) keeps predictions sane while the pipeline is fixed.

## Use it

Feature stores package these pieces: Feast (open source) defines features once in Python, materialises them to an online store (Redis, DynamoDB) and builds point-in-time training sets with `get_historical_features`; Tecton, Databricks and Vertex AI Feature Store are managed equivalents. pandas covers the core join for small data:

```python
pit = pd.merge_asof(labels.sort_values("ts"), snapshots.sort_values("ts"), on="ts", by="user_id",
                    allow_exact_matches=False, tolerance=3.0)
print(f"labels with a feature row less than 3 days old: {pit[FEATURES[0]].notna().mean():.3f}")
```

Expected output:

```text
labels with a feature row less than 3 days old: 0.931
```

`tolerance` is the lookback limit: labels after day 92 have no snapshot within three days, so they get no features instead of stale ones. Logging the exact features served with each prediction, and joining them to labels later, is the most reliable way to build training data: training then uses what serving actually saw, and skew cannot exist ([14.18](../../14-ml-production/18-continual-learning-and-testing-in-production/README.md) covers the retraining loop).

## Common mistakes

- **Joining labels to the latest feature values.** The future leaks into training; offline metrics are inflated and production is worse. Use as-of joins.
- **Validating with the same leaky pipeline.** A leak shared by training and validation is invisible offline; build validation sets exactly like serving.
- **Window boundaries that differ between batch and stream.** Including or excluding the current event, inclusive versus exclusive edges, time zones: each creates skew.
- **Ignoring pipeline lag.** A streaming job behind real time serves features that miss recent events; monitor lag and simulate it in training if it is unavoidable.
- **No TTL in the online store.** Stale features are served silently; make staleness visible as defaults and alerts.
- **Not logging served features.** Without them, skew can only be guessed; with them, it is a join and a comparison.

## Summary

- Window features over $[t - w, t)$ work for any moment, past (training) or present (serving).
- Point-in-time joins attach the latest feature value strictly before each label; "latest overall" leaks the future.
- A leak shared by training and validation inflates offline metrics and shows up only in production.
- Streaming and batch computations must share one definition; small differences (the current event, lag) create training-serving skew.
- Online stores need a TTL so stale features become visible.
- Logging served features and comparing them with offline recomputation detects skew directly.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Sculley, D. et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015*.
- Hermann, J., Del Balso, M. (2017). Meet Michelangelo: Uber's machine learning platform. Uber Engineering Blog. https://www.uber.com/blog/michelangelo-machine-learning-platform/
- Zinkevich, M. (2017). Rules of machine learning: best practices for ML engineering. https://developers.google.com/machine-learning/guides/rules-of-ml
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. (Feature Store pattern.)
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 5 (feature engineering, data leakage) and chapter 10 (feature stores).
- Feast documentation: point-in-time joins. https://docs.feast.dev/getting-started/concepts/point-in-time-joins
