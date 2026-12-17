# 14.17 Feature pipelines and feature stores

> Track: **Deep** · Time: ~90 min · Prerequisites: [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [14.8 Monitoring and drift](../08-monitoring-and-drift/README.md), [15.10 Stream processing](../../15-system-design/10-stream-processing/README.md)
>
> You will be able to: write a batch feature job and backfill it over history, build training sets with point-in-time joins that respect both when a value was true and when it landed, measure what a leaky join costs, materialize features to an online store and monitor their freshness, decide when a feature must be computed in streaming, detect training-serving skew from logged features, and gate each new partition with validation checks.

**Origin.** Uber described the first named feature store as part of its Michelangelo platform in 2017 ([Hermann and Del Balso 2017](#references)). Gojek and Google Cloud released the open-source Feast in early 2019 ([Google Cloud 2019](#references)). The warning that training and serving must compute features the same way is older: Google's *Rules of Machine Learning* recommends logging the features used at serving time and training on them ([Zinkevich](#references)). Lakshmanan, Robinson and Munn (2020) list the Feature Store as one of their ML design patterns, which this book introduces in [15.15](../../15-system-design/15-ml-design-patterns/README.md).

## Why this matters

A fraud model reaches 0.95 AUC offline and 0.79 in production. Nothing is wrong with the model. Its training set joined each transaction to that day's feature snapshot, which was computed at midnight and so already counted the rest of the day, including the fraud burst the model was meant to catch. Most ML systems have more feature code than model code, and the bugs in it are silent: they raise offline scores and lower live ones. This chapter builds the pieces that prevent them: one feature definition, run as a batch job and a backfill, joined to training examples by time, served from an online store, and checked for freshness, skew and bad batches.

## Intuition

A feature is a value about an entity (a user, a card, a driver) at a moment in time. "Transactions in the last 7 days for user 42" has a different value every day. A feature store keeps the history of those values (the **offline store**, for training) and the latest value per entity (the **online store**, for serving), and computes both from one definition.

```mermaid
flowchart LR
  subgraph SRC["Sources"]
    LOG[(Transaction log)]:::data
    STREAM[Event stream]:::async
  end
  subgraph PIPE["Feature pipelines: one definition"]
    BATCH[Daily batch job and backfill]:::service
    STRM[Streaming aggregates]:::service
    VAL{Validation gate}:::risk
  end
  subgraph STORE["Feature store"]
    OFF[(Offline store: every value with feature_ts and created_ts)]:::data
    ON[(Online store: latest value per key)]:::data
  end
  subgraph USE["Consumers"]
    TRAIN[Training set builder: point-in-time join]:::service
    SERVE[Model service]:::client
    MON[Freshness and skew monitors]:::infra
  end
  LOG -->|"read history"| BATCH
  STREAM -->|"events in seconds"| STRM
  BATCH -->|"new partition"| VAL
  VAL -->|"pass: publish"| OFF
  VAL -.->|"fail: keep last good, alert"| MON
  OFF -->|"materialize latest"| ON
  STRM -->|"upsert"| ON
  OFF -->|"as-of join on created_ts"| TRAIN
  ON -->|"lookup by key in ms"| SERVE
  SERVE -.->|"log served features"| MON
  OFF -.->|"recompute same requests"| MON
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*One definition feeds both stores; training reads history by time, serving reads the latest value by key, and monitors compare the two.*

Three timestamps decide whether a training example is honest:

| Timestamp | Meaning | Example |
| --- | --- | --- |
| request time `ts` | when the model is asked | a card payment at 01:30 on day 151 |
| `feature_ts` (event time) | the moment the value describes | counts up to midnight starting day 151 |
| `created_ts` (landing time) | when the value was available to read | the nightly job finished at 06:00 on day 151 |

The payment at 01:30 can use day 150's counts only if they had landed by 01:30. They land at 06:00, so production used day 149's counts, and the training example must use them too.

## The idea, precisely

Let a feature table hold rows (k, f, c, x): entity key k, feature time f, creation time c ≥ f, and values x. A training example is a request (k, t) with its label. The **point-in-time join** gives it

```text
x(k, t) = x of the row with key k and the largest c such that c ≤ t
```

Rules that follow from it:

- **No future values.** Joining on f alone (or on calendar date) lets in values that were computed after t. Requiring c ≤ t also excludes values that were true before t but had not been computed yet.
- **Labels are features too.** A count of past chargebacks may only include chargebacks known by t. If labels arrive with delay L, a fraud at time s counts only once s + L ≤ t.
- **Training data has a horizon.** A model trained at time T can only use examples whose labels are known: s ≤ T − L.
- **Freshness** of a served value is t − f. A feature's freshness SLA bounds it, and a batch job that runs every P hours and takes D hours to land gives ages between D and P + D.
- **Skew** is any difference between the x served at t and the x(k, t) the training set would compute. Measure it by logging served values and recomputing them offline.

## Build it

The code is in [`src/feature_pipelines.py`](src/feature_pipelines.py). The data is a synthetic card-transaction log: 600 users over 180 days, with account takeovers that add bursts of large fraudulent payments over one or two days. Chargebacks (the fraud labels) arrive 20 days after the payment.

### Step 1: the event log

```python
import numpy as np
import pandas as pd
from feature_pipelines import (FEATURES, backfill, count_last_24h, daily_features, feature_age,
                               fit_and_score, freshness_report, make_events, materialize,
                               model_matrix, point_in_time_join, same_day_join,
                               serving_amount_mean, skew_report, table_digest, validate_batch)

events = make_events()
print(len(events), "transactions,", events.user_id.nunique(), "users")
print(f"fraud rate {events.is_fraud.mean():.3f}")
print(events.head(3).round(3).to_string(index=False))
```

Expected output:

```text
92415 transactions, 600 users
fraud rate 0.034
 user_id    ts  amount  is_fraud  label_ts
     479 0.001   32.34         0    20.001
     363 0.001   58.80         0    20.001
     431 0.002   61.81         0    20.002
```

### Step 2: the daily job and its backfill

The batch job for day d reads every event before midnight and writes one row per user: transactions in the last day and week, mean amount over 30 days, and chargebacks known in the last 90 days. It lands six hours after midnight. A **backfill** runs the same job for every past day, so training has history from the first day the feature exists.

```python
table = backfill(events, 0, 179)
print(len(table), "rows,", table.feature_ts.nunique(), "daily partitions")
print(table[table.user_id == 42].tail(3).to_string(index=False))
print("digest", table_digest(table), "rerun", table_digest(backfill(events, 0, 179)))
```

Expected output:

```text
106771 rows, 180 daily partitions
 user_id  feature_ts  created_ts  txn_count_1d  txn_count_7d  amount_mean_30d  chargebacks_90d
      42       178.0      178.25             0             3          46.5183               10
      42       179.0      179.25             0             3          46.5183               10
      42       180.0      180.25             2             5          48.2558               10
digest 63ad6999d631 rerun 63ad6999d631
```

The rerun gives the same digest: the job is a pure function of the log and the day, so a backfill can be repeated or run in parallel by day and a failed day can be rerun on its own. Jobs that read "now", call a live API, or append instead of overwriting the day's partition lose that property.

### Step 3: the point-in-time join

User 2's card is taken over at about 02:00 on day 150. Take three of that day's fraudulent payments: one at 02:18 (before the night's job landed at 06:00), one at 10:44 and one in the evening.

```python
reqs = events[(events.user_id == 2) & (events.ts >= 150) & (events.ts < 151)].iloc[[0, 2, 6]]
cols = ["ts", "is_fraud", "feature_ts"] + FEATURES
print(point_in_time_join(reqs, table)[cols].round(3).to_string(index=False))
print(same_day_join(reqs, table)[cols].round(3).to_string(index=False))
```

Expected output:

```text
     ts  is_fraud  feature_ts  txn_count_1d  txn_count_7d  amount_mean_30d  chargebacks_90d
150.096         1       149.0           0.0           3.0           86.034              0.0
150.447         1       150.0           1.0           4.0           84.422              0.0
150.800         1       150.0           1.0           4.0           84.422              0.0
     ts  is_fraud  feature_ts  txn_count_1d  txn_count_7d  amount_mean_30d  chargebacks_90d
150.096         1       151.0             8            12          122.064                0
150.447         1       151.0             8            12          122.064                0
150.800         1       151.0             8            12          122.064                0
```

The point-in-time join gives the 02:18 payment the snapshot up to the end of day 148 (`feature_ts` 149.0), because the one up to the end of day 149 had not landed yet. From 06:00 on it uses the newer one. Either way the burst is invisible to these batch features, which is the truth in production. The same-day join hands all three payments the snapshot computed at the *end* of day 150 (`feature_ts` 151.0): it counts every payment of the takeover, including the ones that came after each request. A model trained on that learns "many payments today means fraud" from information it will never have in time.

### Step 4: what a leaky training set costs

Train on days 30 to 130 (labels for later days are not known yet at training time on day 150) and test on days 150 to 180. Each variant is scored twice: on test rows built the same leaky way (what the offline report would say) and on test rows built point-in-time (what production sees).

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

train = events[(events.ts >= 30) & (events.ts < 130)]
test = events[events.ts >= 150]
leaky_labels = backfill(events, 0, 179, respect_label_delay=False)
prod_test = point_in_time_join(test, table)

def offline_vs_production(join, tbl):
    tr = join(train, tbl)
    clf = LogisticRegression(max_iter=1000).fit(model_matrix(tr), tr.is_fraud)
    off = join(test, tbl)
    return (roc_auc_score(off.is_fraud, clf.predict_proba(model_matrix(off))[:, 1]),
            roc_auc_score(prod_test.is_fraud, clf.predict_proba(model_matrix(prod_test))[:, 1]))

print(len(train), "train rows,", len(test), "test rows")
for name, join, tbl in [("point-in-time", point_in_time_join, table),
                        ("same-day join", same_day_join, table),
                        ("labels without delay", point_in_time_join, leaky_labels),
                        ("both mistakes", same_day_join, leaky_labels)]:
    off, prod = offline_vs_production(join, tbl)
    print(f"{name:<22} offline {off:.3f}  production {prod:.3f}")
```

Expected output:

```text
51248 train rows, 15431 test rows
point-in-time          offline 0.880  production 0.880
same-day join          offline 0.950  production 0.785
labels without delay   offline 0.900  production 0.877
both mistakes          offline 0.980  production 0.807
```

Only the point-in-time model's offline number predicts its production number. The same-day join looks best offline and is the worst in production: it learned to rely on counts that include the burst it should detect. Counting chargebacks the moment the fraud happens is a smaller leak here, but the direction is the same: optimism offline, a loss live.

### Step 5: the online store and freshness

The online store keeps the latest landed row per user. Reading it at request time must give what the point-in-time join gives for the same moment, or training and serving disagree.

```python
store = materialize(table, as_of=151.3)
print(store.get(42))
print(point_in_time_join(pd.DataFrame({"user_id": [42], "ts": [151.3]}), table)[["feature_ts"] + FEATURES].to_dict("records")[0])
```

Expected output:

```text
{'feature_ts': 151.0, 'txn_count_1d': 2, 'txn_count_7d': 7, 'amount_mean_30d': 44.9271, 'chargebacks_90d': 10}
{'feature_ts': 151.0, 'txn_count_1d': 2.0, 'txn_count_7d': 7.0, 'amount_mean_30d': 44.9271, 'chargebacks_90d': 10.0}
```

The SLA for these batch features is 36 hours. Now the nightly runs for days 160 to 162 fail and only land together on day 164 at 06:00. Measure the age of every served value, and the model's AUC on payments during the outage.

```python
late = lambda d: 164.25 - (d + 1) if 160 <= d <= 162 else 0.25
table_outage = backfill(events, 140, 179, landing_delay=late)
served_outage = point_in_time_join(test, table_outage)
print("normal ", freshness_report(feature_age(prod_test), sla_h=36))
print("outage ", freshness_report(feature_age(served_outage), sla_h=36))

clf = LogisticRegression(max_iter=1000).fit(model_matrix(point_in_time_join(train, table)), train.is_fraud)
window = ((test.ts >= 161) & (test.ts < 164.25)).to_numpy()
for name, df in [("fresh", prod_test), ("stale", served_outage)]:
    p = clf.predict_proba(model_matrix(df[window]))[:, 1]
    print(f"AUC during the outage, {name} features: {roc_auc_score(df.is_fraud[window], p):.3f}")
```

Expected output:

```text
normal  {'p50_h': 17.6, 'p99_h': 29.8, 'over_sla': 0.0}
outage  {'p50_h': 19.1, 'p99_h': 95.0, 'over_sla': 0.093}
AUC during the outage, fresh features: 0.900
AUC during the outage, stale features: 0.873
```

Nothing crashed and every request got an answer, but a tenth of the test period was served with values older than the SLA and the model was worse during the outage. Stale features are invisible unless the age of served values is a monitored metric with an alert, like latency.

### Step 6: when a feature must be fresher than a batch job

Daily counts are up to 30 hours old when served, and a takeover lasts a day or two. A count of the user's payments in the 24 hours before the request has to come from a streaming job or be computed at request time ([15.10](../../15-system-design/10-stream-processing/README.md)).

```python
tr = point_in_time_join(train, table)
tr["count_24h"] = count_last_24h(events, tr)
prod_test["count_24h"] = count_last_24h(events, prod_test)
print("batch features only      train %.3f  test %.3f" % fit_and_score(tr, prod_test))
print("plus a real-time count   train %.3f  test %.3f" % fit_and_score(tr, prod_test, realtime=True))
```

Expected output:

```text
batch features only      train 0.892  test 0.880
plus a real-time count   train 0.943  test 0.937
```

A fresh signal is worth several points of AUC here. That is the trade to price: a streaming aggregate costs a stream processor, state, and a second code path that has to match the batch one (the next step shows what happens when it does not). Use it for features whose value changes faster than the batch period and matters to the decision; keep slow features (30-day averages, chargeback history) in batch.

### Step 7: detect training-serving skew

The serving team re-implemented `amount_mean_30d` in the service as "the mean of the last 30 payments" instead of "the mean over the last 30 days". Log what the service actually used for each request, recompute the same requests offline, and compare.

```python
served = prod_test.copy()
served["amount_mean_30d"] = serving_amount_mean(events, test)
print(skew_report(served, prod_test).to_string(index=False))
for name, df in [("consistent", prod_test), ("skewed", served)]:
    print(f"{name:<10} test AUC {roc_auc_score(df.is_fraud, clf.predict_proba(model_matrix(df))[:, 1]):.3f}")
```

Expected output:

```text
        feature  mismatch  mean_abs_diff
   txn_count_1d     0.000           0.00
   txn_count_7d     0.000           0.00
amount_mean_30d     0.973           2.48
chargebacks_90d     0.000           0.00
consistent test AUC 0.880
skewed     test AUC 0.861
```

The two definitions disagree on almost every request, while no offline evaluation could notice, because offline both training and test use the batch definition. The fixes, in order of strength: compute serving features from the same code (the feature store's single definition), train on logged serving features ("log and wait"), and run this skew report on a sample of traffic every day.

### Step 8: a validation gate before publishing

Each new partition passes checks before it replaces the last good one: no nulls, no negative counts, internal consistency, and no sudden drop in rows or volume. On day 170 the upstream export loses half of the users' payments.

```python
yesterday = daily_features(events, 169)
print("good day   ", validate_batch(daily_features(events, 170), yesterday))
partial = events[(events.user_id % 2 == 0) | (events.ts < 170)]
print("broken day ", validate_batch(daily_features(partial, 170), yesterday))
```

Expected output:

```text
good day    []
broken day  ['daily volume fell from 502 to 255']
```

The row count alone did not catch it: every user still has history, so the table has 600 rows either way. A volume check did. When a gate fails, keep serving the last good partition (features get older, which the freshness monitor shows), alert, and rerun the day once the source is fixed; never publish a partial day, because the online store would serve its wrong counts immediately and the offline store would put them into the next training set.

## Use it

The point-in-time join is a standard operation. In pandas it is `merge_asof`; DuckDB has `ASOF JOIN` in SQL. Both should agree with the from-scratch version.

```python
import duckdb

req = test[["user_id", "ts"]].reset_index(drop=True).assign(row=lambda d: d.index)
mine = point_in_time_join(req, table).sort_values("row")
asof = pd.merge_asof(req.sort_values("ts"), table.sort_values("created_ts"), left_on="ts",
                     right_on="created_ts", by="user_id", direction="backward").sort_values("row")
con = duckdb.connect()
con.register("req", req)
con.register("feats", table)
sql = con.sql("""SELECT req.row, feats.feature_ts, feats.txn_count_7d, feats.amount_mean_30d
                 FROM req ASOF LEFT JOIN feats
                 ON req.user_id = feats.user_id AND req.ts >= feats.created_ts
                 ORDER BY req.row""").df()
print("merge_asof matches:", np.allclose(mine[FEATURES].to_numpy(float), asof[FEATURES].to_numpy(float), equal_nan=True))
print("DuckDB matches:", np.allclose(mine[["feature_ts", "txn_count_7d", "amount_mean_30d"]].to_numpy(float),
                                     sql[["feature_ts", "txn_count_7d", "amount_mean_30d"]].to_numpy(float), equal_nan=True))
```

Expected output:

```text
merge_asof matches: True
DuckDB matches: True
```

A feature store product wraps the same ideas: feature definitions in code, `get_historical_features` for point-in-time training sets, `materialize` into an online store, and `get_online_features` at serving. With Feast (open source, self-hosted) the definitions look like this:

```python
# no-run: needs `pip install feast` and a feature repository (`feast init`)
from datetime import timedelta

from feast import Entity, FeatureStore, FeatureView, Field, FileSource
from feast.types import Float64, Int64

user = Entity(name="user", join_keys=["user_id"])
daily = FileSource(path="data/user_daily.parquet", timestamp_field="feature_ts",
                   created_timestamp_column="created_ts")
user_daily = FeatureView(name="user_daily", entities=[user], ttl=timedelta(days=2),
                         schema=[Field(name="txn_count_7d", dtype=Int64),
                                 Field(name="amount_mean_30d", dtype=Float64)],
                         source=daily)

store = FeatureStore(repo_path=".")
training = store.get_historical_features(entity_df=requests_df,      # user_id + event_timestamp + label
                                         features=["user_daily:txn_count_7d",
                                                   "user_daily:amount_mean_30d"]).to_df()
store.materialize_incremental(end_date=now)                          # offline -> online
online = store.get_online_features(features=["user_daily:txn_count_7d"],
                                   entity_rows=[{"user_id": 42}]).to_dict()
```

The `ttl` is a freshness bound: a value older than it is treated as missing instead of served. Managed equivalents include Databricks feature engineering, Vertex AI Feature Store and SageMaker Feature Store (as of late 2026); they differ mostly in how streaming features are defined and where the online store lives.

## Common mistakes

- **Joining by date or by "latest".** The day's snapshot was computed after the request; the latest snapshot was computed after all of them. Join as-of the landing time.
- **Forgetting that labels arrive late.** A "past fraud count" that includes frauds nobody had reported yet is a label leak, and a training set that includes the last weeks has wrong labels (not yet charged back). Respect the label delay in features and in the training window.
- **Two implementations of one feature.** A SQL job for training and Java in the service will drift. Generate both from one definition, or log served features and train on them.
- **Not monitoring freshness.** A stuck job keeps serving old values with no error. Alert on the age of served values against a per-feature SLA.
- **Backfills that are not reproducible.** Reading the current time, current reference tables or a live API inside a backfill makes history depend on when you ran it. Make each day a pure function of the log and overwrite its partition.
- **Publishing without a gate.** A partial upstream export becomes wrong counts in production within minutes, and in the next training set. Check counts, ranges and volume before publishing.

## Summary

- A feature has a value per entity per moment; the offline store keeps its history for training, the online store keeps the latest value for serving, and both come from one definition.
- Build training sets with a point-in-time join on landing time: the newest row with created_ts ≤ request time. Same-day and latest joins leak the future; here the same-day join scored 0.95 offline and 0.79 in production.
- Labels are delayed: count only chargebacks known at request time, and train only on examples whose labels have arrived.
- A backfill runs the same job over history; make each day a pure, idempotent function of the log.
- Monitor the age of served values against an SLA; batch features range from the landing delay to the period plus the landing delay old.
- Compute fast-changing features in streaming or at request time when freshness pays for the extra path; keep slow ones in batch.
- Detect skew by logging served features and recomputing them offline; gate each new partition with validation checks.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hermann, J., and Del Balso, M. (2017). Meet Michelangelo: Uber's machine learning platform. Uber Engineering blog. https://www.uber.com/blog/michelangelo-machine-learning-platform/
- Zinkevich, M. *Rules of Machine Learning: Best Practices for ML Engineering*. Google for Developers. Rules 29 to 37 (training-serving skew). https://developers.google.com/machine-learning/guides/rules-of-ml
- Breck, E., Polyzotis, N., Roy, S., Whang, S. E., and Zinkevich, M. (2019). Data validation for machine learning. *SysML 2019*.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015*.
- Lakshmanan, V., Robinson, S., and Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Feature Store and Transform patterns.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 10 (feature stores).
- Google Cloud (2019). Introducing Feast: an open source feature store for machine learning. https://cloud.google.com/blog/products/ai-machine-learning/introducing-feast-an-open-source-feature-store-for-machine-learning
- Feast documentation: point-in-time joins, feature views and materialization. https://docs.feast.dev/
- DuckDB documentation: ASOF JOIN. https://duckdb.org/docs/current/guides/sql_features/asof_join
- pandas documentation: `merge_asof`. https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html
