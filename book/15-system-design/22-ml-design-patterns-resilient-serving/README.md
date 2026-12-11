# 15.22 ML design patterns: resilient serving

> Track: **Deep** · Time: ~130 min · Prerequisites: [15.15 ML design patterns](../15-ml-design-patterns/README.md), [14.6 Model serving](../../14-ml-production/06-model-serving/README.md), [14.8 Monitoring and drift](../../14-ml-production/08-monitoring-and-drift/README.md)
>
> You will be able to: export a model with several named serving signatures and say when to ship it as a library or a service, carry keys through sharded batch jobs and merged request batches, keep a prediction log and read a retraining trigger and a retraining interval from it, recover ground truth that your own intervention hides, build a two-phase device-and-cloud predictor with an offline queue, and decide whether a model change is a new version or a new endpoint. The prediction log also carries the system action, an input sample and per-server records, the retraining cadence is read against the label lag, and online learning is contrasted with full retraining.

**Origin.** The patterns are those of Lakshmanan, Robinson and Munn, *Machine Learning Design Patterns* (2020): Stateless Serving Function, Batch Serving, Continued Model Evaluation, Two-Phase Predictions, Keyed Predictions and Model Versioning. The sampled Shapley estimate used in `explain` follows the permutation-sampling idea of Strumbelj and Kononenko (2014). The retraining-interval and control-group ideas are standard practice in monitoring and experimentation (see [14.8](../../14-ml-production/08-monitoring-and-drift/README.md) and [5.6](../../05-data-science/06-experiments-and-ab-testing/README.md)). All data are synthetic and the code is this book's own.

## Why this matters

A model that is accurate in a notebook still has to be called thousands of times a second, in batches of millions, from several clients, on a phone with no signal, for months while the world changes under it. Four things go wrong in a way that no unit test of the model sees. Batch scores are joined to the wrong rows. A model's accuracy quietly decays, and nobody has a log to prove it. The retraining that fixes it makes the next label unobservable. A new version changes the output labels and every client that switches on them breaks. This chapter, a sequel to [15.15](../15-ml-design-patterns/README.md) and [14.6](../../14-ml-production/06-model-serving/README.md), builds the small mechanisms that stop each of these.

## Intuition

```mermaid
flowchart LR
    C[Client] -->|signature name| S[Serving function]
    S --> P[(Prediction log: id, version, time)]
    L[(Late labels)] --> J[Join by id]
    P --> J
    J --> M[Weekly metric per version]
    M -->|below baseline minus tolerance| R[Retrain]
    R --> V[New version or new endpoint?]
    V --> S
```

| # | Pattern | Problem it solves | Built in |
| --- | --- | --- | --- |
| 16 | Stateless Serving Function | one model, several callers with different needs; postprocessing; library or service | steps 1 and 2 |
| 17, 20 | Batch Serving, Keyed Predictions | matching each prediction to its input in a parallel job | steps 3 and 4 |
| 18 | Continued Model Evaluation | models decay after deployment; labels arrive late; interventions hide labels | steps 5 to 8 |
| 19 | Two-Phase Predictions | a big model that cannot run on the device | step 9 |
| 27 | Model Versioning | changing a model without breaking clients | step 10 |

## The idea, precisely

**A positional join is correct only if the order is preserved.** If the collector concatenates results in arrival order and assumes position i is row i, a row is right only when its shard happened to finish in its original place. With 8 shards finishing in a random order, the chance that all 8 are in place is 1/8! = 1 in 40,320. A key carried through the job makes the join independent of arrival order.

**Top-k merges exactly.** An item that belongs to the global top-k belongs to the top-k of its own shard: if it did not, its shard would hold k items better than it, and so would the whole data set, so it would not be in the global top-k. So each shard needs to send only k items, and the best k of the union of these lists is the global top-k.

**Noise in a weekly metric.** An accuracy a measured on n labelled predictions has standard deviation `sqrt(a (1 − a) / n)`. With a = 0.90 and n = 300 that is 0.017. A trigger with tolerance t has a false-alarm chance per week of about P(Z < −t / 0.017); over 52 weeks the chance of at least one false alarm is 1 − (1 − that)^52.

**Intervention hides the label.** Let q be the untreated churn probability of a flagged customer, e the share of churn the offer removes, and h the share held out as control. Among flagged customers, the expected observed churn is `(1 − h)(1 − e) q + h q`, below q whenever e > 0. The control group, chosen at random, has expected churn q: it measures what would have happened with no offer, so it is an unbiased estimate of the model's real hit rate. The cost is that a share h of the customers who would have been helped is not.

**Two-phase cost and recall.** If the gate sends a fraction s of events and keeps the rest, the end-to-end recall is `P(gate sends | event) · recall of the heavy model on what it receives`, and the cost per event is `c_device + s · c_cloud`. Raising the threshold lowers s and the first factor together.

**Contracts.** A client depends on the names and types of the inputs and outputs and on the set of values a label can take. A change that keeps all three is a new version of the same model. A change that does not is a different model, and giving it a different endpoint is what keeps the old clients working.

## Build it

The code is in [`src/mlpat_serving.py`](src/mlpat_serving.py), [`src/mlpat_keyed.py`](src/mlpat_keyed.py), [`src/mlpat_continued_eval.py`](src/mlpat_continued_eval.py), [`src/mlpat_twophase.py`](src/mlpat_twophase.py) and [`src/mlpat_contract.py`](src/mlpat_contract.py).

### Step 1: one model, several serving signatures

A support-ticket model predicts whether a ticket will escalate. The training graph is a scaler and a logistic regression and ends in a raw score. The serving object exports named **signatures**: `default` turns the score into a probability and a class name (clipping the probability away from 0 and 1), `logits` returns the raw score, and `explain` computes sampled Shapley values, deliberately costly. A signature is a contract: the caller names the one it wants, and an unknown name is an error, not a guess.

```python
import time
import numpy as np
from mlpat_serving import ServedModel, make_ticket_data, UnknownSignature, LocalEndpoint

x_tk, y_tk = make_ticket_data(3000, seed=0)
served = ServedModel(x_tk, y_tk)
one = x_tk[:1]

print("default:", {k: (v.round(3).tolist() if hasattr(v, "round") else v) for k, v in served.serve("default", x_tk[:2]).items()})
print("logits :", served.serve("logits", x_tk[:2])["logits"].round(3).tolist())
print("explain:", served.serve("explain", one)["attribution"].round(3).tolist())
try:
    served.serve("explian", one)
except UnknownSignature as e:
    print("error :", e)

def per_call_ms(signature, repeats):
    t0 = time.perf_counter()
    for _ in range(repeats):
        served.serve(signature, one)
    return (time.perf_counter() - t0) / repeats * 1e3

cost = {sig: per_call_ms(sig, reps) for sig, reps in (("default", 200), ("logits", 200), ("explain", 5))}
print(f"an explain request costs more than 20 times a default request: {cost['explain'] > 20 * cost['default']}")
```

Expected output:

```text
default: {'probability': [0.735, 0.262], 'class': ['escalate', 'keep']}
logits : [1.019, -1.036]
explain: [[0.169, 0.085, 0.079, -0.0, -0.055]]
error : "unknown signature 'explian'; available: ['default', 'explain', 'logits']"
an explain request costs more than 20 times a default request: True
```

`default` returns the probability (clipped to [0.0001, 0.9999]) and a class name; `logits` returns the raw score; `explain` returns one attribution per feature. The misspelled signature raises an error that lists the valid ones. In the run used to write this chapter a `default` request took about 0.23 ms and an `explain` request about 33 ms, over 100 times as much, and the cost falls only on the callers who ask. (Timings vary by machine, so the block prints only a comparison; the ratio is the point.)

Only callers that ask for `explain` pay for it, and the `default` path is unchanged by its existence. The attributions also satisfy an *efficiency* property that is easy to test. Each walk from a background row to the request telescopes, so the attributions add up to the request's probability minus the mean probability of the background rows that were sampled (returned as `baseline`):

```python
out = served.serve("explain", x_tk[5:6])
p_req = served.pipe.predict_proba(x_tk[5:6])[0, 1]
print(f"sum of attributions {out['attribution'][0].sum():+.4f}   probability of the request minus the baseline {p_req - out['baseline'][0]:+.4f}")
print("attributions per feature:", out["attribution"][0].round(3).tolist())
```

Expected output:

```text
sum of attributions +0.1646   probability of the request minus the baseline +0.1646
attributions per feature: [0.108, 0.233, -0.203, 0.007, 0.019]
```

The two numbers are equal to four decimals: this is an identity, not an estimate. Every sampled walk starts at a background row's probability and ends at the request's, and the credits along the walk are the steps in between, so they must sum to the difference. The sampling only decides how the credit is shared among the features (and which background rows define the baseline). An attribution method whose parts do not add up to the prediction minus its baseline has a bug.

### Step 2: library or microservice

The same model can be shipped as a library inside the caller's process or behind a network endpoint.

| | Library (in-process call) | Microservice (HTTP or RPC) |
| --- | --- | --- |
| Latency | a function call | adds a network round trip and serialisation |
| Language | caller must be able to load it | any client |
| Updating | every client must upgrade | change it in one place |
| Scaling | scales with the caller | scales on its own, can use special hardware |
| Failure | fails with the caller | a new failure mode: the network |

```python
endpoint = LocalEndpoint(served).start()
t0 = time.perf_counter()
for _ in range(200):
    served.serve("default", one)
in_process = (time.perf_counter() - t0) / 200 * 1e6
t0 = time.perf_counter()
for _ in range(200):
    endpoint.call("default", one)
over_http = (time.perf_counter() - t0) / 200 * 1e6
print("responses agree:", np.allclose(endpoint.call("logits", x_tk[:3])["logits"], served.serve("logits", x_tk[:3])["logits"]))
print(f"the HTTP round trip takes more than 2 times the in-process call: {over_http > 2 * in_process}")
endpoint.stop()
```

Expected output:

```text
responses agree: True
the HTTP round trip takes more than 2 times the in-process call: True
```

The two answers agree. On one machine, with no real network, a tiny payload and an unoptimised standard-library server, the HTTP call takes several times as long as the function call (between 5 and 9 times in the runs made while writing this chapter); the ratio will differ on other machines and is much larger across a network. If the caller can load the model and the model is small, a library call is cheaper in time and in moving parts; the service wins on reach and independent updates.

On one machine, with no real network and a tiny payload, the endpoint already costs several times the call. Real networks add more. The microservice is the choice when many callers in many languages share one model, or when the model needs hardware the callers lack; [14.6](../../14-ml-production/06-model-serving/README.md) builds the server, its input validation and its dynamic batching.

### Step 3: Keyed Predictions in a sharded batch job

A batch job scores 1,000 rows on 8 workers. Workers finish in any order and the results are collected as they arrive. If the collector concatenates the scores and assumes position i is row i, the join is silently wrong. If each worker passes the row's key through to its result, the join is by key and always right. Here the finishing order is a seeded permutation, so the run is repeatable.

```python
from sklearn.linear_model import LogisticRegression
from mlpat_keyed import (score_shards_out_of_order, join_positionally, join_by_key, shard_top_k, merge_top_k, KeyedModel,
                         run_merged_batch, results_for_client, accuracy_by_segment, RequestKey)

clf = LogisticRegression().fit(x_tk, y_tk)
X_job = x_tk[:1000]
keys = [f"ticket{i:04d}" for i in range(1000)]
score = lambda a: clf.predict_proba(a)[:, 1]
truth = score(X_job)

arrived = score_shards_out_of_order(score, X_job, keys, n_shards=8, seed=3)
print("shard finishing order (first key of each):", [ks[0] for ks, _ in arrived])
by_position = join_positionally([s for _, s in arrived])
by_key = join_by_key(arrived, keys)
print(f"positional join: {np.mean(np.isclose(by_position, truth)):.1%} of rows got the right score")
print(f"join by key:     {np.mean(np.isclose(by_key, truth)):.1%} of rows got the right score")
print("a positional join still has the right shape and plausible numbers:", by_position.shape, f"mean {by_position.mean():.3f} vs {truth.mean():.3f}")
```

Expected output:

```text
shard finishing order (first key of each): ['ticket0750', 'ticket0875', 'ticket0250', 'ticket0125', 'ticket0500', 'ticket0625', 'ticket0375', 'ticket0000']
positional join: 37.5% of rows got the right score
join by key:     100.0% of rows got the right score
a positional join still has the right shape and plausible numbers: (1000,) mean 0.507 vs 0.507
```

Only 37.5% of rows got their own score under the positional join, which is exactly the share of rows whose shard happened to finish in its original place (3 of 8 shards here). No exception is raised, and the shape, the mean (0.507) and the range all look right. The join by key recovers every row.

The wrong join keeps the shape, the mean and the range, so no schema check catches it. The same keys make a distributed top-k cheap: each shard sends only its own k best items, and the merge of these short lists is the global top-k.

```python
k = 10
shard_lists = []
for ks, sc in arrived:
    shard_lists.append(shard_top_k(ks, sc, k))
merged = merge_top_k(shard_lists, k)
global_top = sorted(zip(truth.tolist(), keys), reverse=True)[:k]
print("each shard sent", len(shard_lists[0]), "items instead of", 125)
print("merged top-10 equals the global top-10:", [key for _, key in merged] == [key for _, key in global_top])
```

Expected output:

```text
each shard sent 10 items instead of 125
merged top-10 equals the global top-10: True
```

Each shard sent 10 items instead of 125, and the merged list is exactly the global top 10. The same trick is how a search index or a recommender gets a top-k from many partitions without moving the scores of everything.

### Step 4: adding keys to a model that exists, and keys in merged batches

An existing model has `predict(x)`. A wrapper adds `predict_keyed(keys, x)` and leaves the old call as it was, so no old caller breaks. When a server merges requests from several clients into one batch (dynamic batching, [14.6](../../14-ml-production/06-model-serving/README.md)), the key must say which client and request a row came from, and may carry a *segment* so that evaluation can later be sliced by it.

```python
keyed = KeyedModel(clf)
print("old call unchanged:", np.array_equal(keyed.predict(X_job[:5]), clf.predict(X_job[:5])))
print("keyed call:", keyed.predict_keyed(["a", "b", "c"], X_job[:3]))

requests = [("app", 1, "mobile", X_job[:3]), ("web", 7, "desktop", X_job[3:5]), ("app", 2, "mobile", X_job[5:9])]
results = run_merged_batch(clf.predict, requests)
print("rows in the merged batch:", len(results), "| rows returned to client 'web':", len(results_for_client(results, "web")))
print("example key:", next(iter(results)))

truth_by_key = {k: int(y_tk[i]) for k, i in zip(results, [0, 1, 2, 3, 4, 5, 6, 7, 8])}
print("accuracy by segment carried in the key:", {k: round(v, 3) for k, v in accuracy_by_segment(results, truth_by_key).items()})
```

Expected output:

```text
old call unchanged: True
keyed call: {'a': 1, 'b': 0, 'c': 0}
rows in the merged batch: 9 | rows returned to client 'web': 2
example key: RequestKey(client='app', request=1, row=0, segment='mobile')
accuracy by segment carried in the key: {'desktop': 1.0, 'mobile': 0.714}
```

The wrapper leaves the old call untouched and adds the keyed one. In the merged batch of three requests, the key says that row 0 of request 1 came from the "app" client and a "mobile" segment, which lets the server hand each client its own rows and lets us compute accuracy per segment later (here 1.0 on the 2 desktop rows and 0.714 on the 7 mobile rows; a real evaluation needs far more rows per slice).

### Step 5: Continued Model Evaluation, a prediction log

Every prediction is written to a log with an id, the model version and the day; the true outcome arrives later (here 14 days later) and is joined by id. We replay 20 weeks. The model **v1** is trained on week-0 data; the decision boundary then rotates slowly. At day 91, a retrained **v2** takes over. SQLite is the log; `GROUP BY` computes accuracy per version and week. Predictions whose label has not arrived are left out by the join, not counted as wrong.

```python
from mlpat_continued_eval import (open_log, log_predictions, log_labels, weekly_accuracy, make_drifting_data, first_alarm,
                                  decay_curve, retrain_interval, simulate_intervention)

DAYS, PER_DAY, LABEL_DELAY = 140, 100, 14
rows_x, rows_y, rows_day = [], [], []
for d in range(DAYS):
    xd, yd = make_drifting_data(PER_DAY, 60.0 * d / DAYS, seed=1000 + d)
    rows_x.append(xd); rows_y.append(yd); rows_day.append(np.full(PER_DAY, d))
Xlog, ylog, dlog = np.vstack(rows_x), np.concatenate(rows_y), np.concatenate(rows_day)
ids = np.arange(len(ylog))

x0, y0 = make_drifting_data(5000, 0.0, seed=1)
v1 = LogisticRegression().fit(x0, y0)
recent = (dlog >= 77) & (dlog < 91)                                     # days whose labels are known at day 91
v2 = LogisticRegression().fit(Xlog[recent], ylog[recent])
serving_v2 = dlog >= 91
p = np.where(serving_v2, v2.predict_proba(Xlog)[:, 1], v1.predict_proba(Xlog)[:, 1])

con = open_log()
log_predictions(con, ids[~serving_v2], "v1", dlog[~serving_v2], p[~serving_v2])
log_predictions(con, ids[serving_v2], "v2", dlog[serving_v2], p[serving_v2])
arrived_labels = dlog <= DAYS - 1 - LABEL_DELAY                          # labels older than 14 days
log_labels(con, ids[arrived_labels], ylog[arrived_labels])
print("predictions logged:", con.execute("SELECT COUNT(*) FROM preds").fetchone()[0],
      "| labels that have arrived:", con.execute("SELECT COUNT(*) FROM labels").fetchone()[0])
table = weekly_accuracy(con)
print("version  week  labelled  accuracy")
for v, w, n, a in table:
    print(f"{v:>7}  {w:>4}  {n:>8}  {a:8.3f}")
```

Expected output:

```text
predictions logged: 14000 | labels that have arrived: 12600
version  week  labelled  accuracy
     v1     0       700     0.860
     v1     1       700     0.877
     v1     2       700     0.870
     v1     3       700     0.881
     v1     4       700     0.840
     v1     5       700     0.864
     v1     6       700     0.853
     v1     7       700     0.821
     v1     8       700     0.836
     v1     9       700     0.807
     v1    10       700     0.814
     v1    11       700     0.807
     v1    12       700     0.773
     v2    13       700     0.889
     v2    14       700     0.879
     v2    15       700     0.857
     v2    16       700     0.864
     v2    17       700     0.849
```

14,000 predictions were logged and only 12,600 have a label yet: the last 14 days have none, so weeks 18 and 19 are absent from the table, not shown as wrong. Accuracy of v1 sags from about 0.87 to 0.77 as the boundary rotates. v2, trained on the labelled data of days 77 to 90 and switched on at day 91 (week 13), starts at 0.889 and then decays too, more slowly at first because it was trained on a more recent boundary.

A trigger reads this table. The baseline is the first four weeks of v1; the alarm is the first week below the baseline minus a tolerance.

```python
v1_weeks = np.array([a for v, w, n, a in table if v == "v1"])
baseline = v1_weeks[:4].mean()
for tol in (0.03, 0.05, 0.08):
    print(f"baseline {baseline:.3f}, tolerance {tol:.2f}: first alarm in week {first_alarm(v1_weeks, baseline, tol)}")
```

Expected output:

```text
baseline 0.872, tolerance 0.03: first alarm in week 4
baseline 0.872, tolerance 0.05: first alarm in week 7
baseline 0.872, tolerance 0.08: first alarm in week 12
```

With the baseline at 0.872, a tolerance of 0.03 fires in week 4 (a noisy dip in a model that is, at that point, only slightly worse), 0.05 in week 7 and 0.08 in week 12, when v1 is already about 0.10 below where it started. The next step puts a number on this trade-off.

### Step 5b: a prediction-log schema that survives many servers and your own actions

The log of Step 5 had an id, a version, a day and a probability. A production log needs more, and the extra columns are what make the later questions answerable ([Treveil et al. 2020](#references), chapter 7, list the same fields). The code is in [`src/mlpat_predlog.py`](src/mlpat_predlog.py).

| Field | Why it is there |
| --- | --- |
| `request_id` | joins the later outcome and any downstream log |
| `ts` | orders events and slices by week |
| `model`, `version` | the logical model and the exact version that answered (a canary serves two at once) |
| `server` | finds a bad host; one server may run an old version |
| `input_hash`, `input_json` | the hash always, which proves what was scored; the inputs themselves only for a sample, to cap volume and limit personal data |
| `output` | the score or class |
| `action` | what the system did with the output: blocked, warned, assigned a senior agent, showed an item |
| `explanation` | the top contributing features, kept where a regulation or an auditor may ask why |

**Sampling the inputs.** Whole inputs are the bulky part. Decide whether to store one from a hash of the request id, not from a random number drawn on each server: every server and every rerun then decides identically, the stored requests are a uniform random subset of all of them, and a downstream system that applies the same rule keeps the same requests. We replay 6,000 support tickets through three servers (`s1` and `s2` serve v1, `s3` serves a canary v2), log each request, and store the explanation, computed by the chapter's sampled Shapley signature, for ten of the requests the system acted on. The system **acts** on the model: a ticket with predicted escalation probability of at least 0.7 is assigned to a senior agent.

```python
import hashlib
from mlpat_predlog import (PredictionLogger, add_outcomes, open_prediction_log, outcome_by_action, per_model_version,
                           per_server, sampled_inputs, top_k_explanation, keep_input)

x_lg, y_lg = make_ticket_data(6000, seed=7)
p_lg = served.serve("default", x_lg)["probability"]
con_lg = open_prediction_log()
servers = ["s1", "s2", "s3"]
loggers = {s: PredictionLogger(con_lg, s, input_sample_rate=0.05) for s in servers}
explained = 0
for i in range(6000):
    server = servers[int(hashlib.sha256(f"req-{i}".encode()).hexdigest()[:4], 16) % 3]
    action = "senior_assigned" if p_lg[i] >= 0.7 else "standard"
    explanation = None
    if action == "senior_assigned" and explained < 10:
        explanation = top_k_explanation(served.serve("explain", x_lg[i:i + 1])["attribution"][0], ["f0", "f1", "f2", "f3", "f4"])
        explained += 1
    loggers[server].log(f"req-{i}", float(i), "escalation", "v2" if server == "s3" else "v1", x_lg[i], p_lg[i], action, explanation)

print("model, version, servers, requests, mean output (pooled over servers):")
for row in per_model_version(con_lg):
    print(" ", row[0], row[1], row[2], row[3], round(row[4], 3))
print("per server:", per_server(con_lg))
stored, = con_lg.execute("SELECT COUNT(input_json) FROM prediction_log").fetchone()
print("inputs stored:", stored, "of 6000 =", round(stored / 6000, 4), "| explanations stored:",
      con_lg.execute("SELECT COUNT(explanation) FROM prediction_log").fetchone()[0])
print("an explanation:", con_lg.execute("SELECT explanation FROM prediction_log WHERE explanation IS NOT NULL LIMIT 1").fetchone()[0])

means = []
for run in range(100):                               # 100 different draws of request ids: is the sample mean unbiased?
    keep = [keep_input(f"run{run}-req-{i}", 0.05) for i in range(6000)]
    means.append(x_lg[keep, 0].mean())
print(f"feature 0: population mean {x_lg[:, 0].mean():.4f}, mean of 100 sampled estimates {np.mean(means):.4f}, "
      f"spread of one estimate {np.std(means):.3f}")
```

Expected output:

```text
model, version, servers, requests, mean output (pooled over servers):
  escalation v1 2 4000 0.507
  escalation v2 1 2000 0.498
per server: [('s1', 'v1', 1980), ('s2', 'v1', 2020), ('s3', 'v2', 2000)]
inputs stored: 279 of 6000 = 0.0465 | explanations stored: 10
an explanation: {"f0": 0.2902, "f1": -0.0422}
feature 0: population mean -0.0052, mean of 100 sampled estimates -0.0079, spread of one estimate 0.052
```

Pooled over servers, each model version has one row with the servers that served it; the canary shows up as a second version with a single server. Hash-based sampling kept 4.65% of the inputs for a target of 5% (the sampling is exact in expectation, with ordinary binomial noise), and the estimate of a feature's mean from the stored inputs is unbiased: the mean of 100 estimates is within noise of the population value, and one estimate has a spread of about 0.05. If you store a sample, say so in the data documentation, and compute any metric that needs inputs from the sample only.

**Why the action is a column.** Labels that arrive later describe a world your system changed. Tickets assigned to a senior agent escalate less because they were assigned. We simulate that: a senior agent prevents 70% of the escalations that would have happened. Joining the outcomes to the log and grouping by action:

```python
rng_out = np.random.default_rng(0)
prevented = (rng_out.random(6000) < 0.7) & (p_lg >= 0.7)
observed = np.where(prevented, 0, y_lg)
add_outcomes(con_lg, {f"req-{i}": int(observed[i]) for i in range(6000)})
print("action            labelled  mean predicted  observed escalation rate")
for action, n, mean_p, rate in outcome_by_action(con_lg):
    print(f"{action:<17} {n:>8}  {mean_p:>14.3f}  {rate:>24.3f}")
print(f"accuracy against the observed outcomes of all rows: {np.mean((p_lg >= 0.5) == observed):.3f}")
print(f"accuracy against what would have happened with no action: {np.mean((p_lg >= 0.5) == y_lg):.3f}")
print("version v2 only:", [(a, n) for a, n, _, _ in outcome_by_action(con_lg, "v2")])
```

Expected output:

```text
action            labelled  mean predicted  observed escalation rate
senior_assigned       2502           0.917                     0.267
standard              3498           0.209                     0.206
accuracy against the observed outcomes of all rows: 0.590
accuracy against what would have happened with no action: 0.859
version v2 only: [('senior_assigned', 809), ('standard', 1191)]
```

Among tickets that were not acted on, predictions match outcomes (0.209 predicted against 0.206 observed). Among those assigned to a senior agent, 0.917 was predicted and 0.267 observed: the system did its job and the model looks badly wrong. Scoring the model against the observed outcomes of all rows gives 0.590 instead of 0.859, so a monitor that ignores the action would raise a false alarm and retrain on labels that mix the effects of the model and of the action. With the `action` column you can evaluate where the system did not intervene, keep a random control group as in step 8, or model the effect explicitly. The same column serves A/B tests and audits.

### Step 6: when to trigger retraining

A trigger compares the weekly metric with a baseline minus a tolerance. A tight tolerance reacts early and also fires on noise; a loose one is quiet and slow. Weekly accuracy from 300 labelled rows has a standard deviation of about 0.017 around a true 0.90. First, how often does a tolerance fire during a year with *no* drift? Then, how late does it fire when accuracy decays by 20 points over 26 weeks?

```python
rng_tr = np.random.default_rng(0)
print("tolerance  false alarm in a stable year  week of first alarm under drift (median of 200 runs)")
for tol in (0.02, 0.04, 0.06, 0.08):
    stable = np.mean([first_alarm(rng_tr.binomial(300, 0.9, 52) / 300, 0.9, tol) is not None for _ in range(200)])
    decay = np.linspace(0.90, 0.70, 26)
    weeks = [first_alarm(rng_tr.binomial(300, decay) / 300, 0.9, tol) for _ in range(200)]
    print(f"{tol:9.2f}  {stable:24.2f}  {np.median([w if w is not None else 26 for w in weeks]):.0f}")
```

Expected output:

```text
tolerance  false alarm in a stable year  week of first alarm under drift (median of 200 runs)
     0.02                      1.00  2
     0.04                      0.45  4
     0.06                      0.06  6
     0.08                      0.00  9
```

With a tolerance of 0.02, one year with *no* drift produces at least one false alarm every time (probability 1.00), 0.04 still gives one 45% of the years, 0.06 gives 6%, and 0.08 none. The price of a quiet trigger is delay: when accuracy actually falls 20 points over 26 weeks, the median first alarm moves from week 2 (tolerance 0.02) to week 9 (0.08). Choose the tolerance from the cost of an unneeded retraining against the cost of the weeks of worse predictions.

The trade-off is the cost of a needless retraining against the cost of weeks of a worse model. The tolerance should sit a few standard deviations of the weekly noise below the baseline, and a larger weekly sample lowers that noise.

### Step 7: estimating the retraining interval before you have drifted

You can read a cadence off a *decay curve*. Train on month 0. Score the frozen model on each later month. Here the true boundary rotates by 5 degrees a month, 60 in a year.

```python
curve = decay_curve(months=12, total_angle=60.0)
print("month   accuracy of the frozen model")
for m in (0, 1, 2, 3, 4, 6, 8, 10, 12):
    print(f"{m:>5}   {curve[m]:.3f}")
print("accuracy never rises by more than 0.01 from one month to the next:", bool(np.all(np.diff(curve) < 0.01)))
for drop in (0.02, 0.05, 0.10):
    m = retrain_interval(curve, drop)
    print(f"tolerated drop {drop:.2f}: the model falls below that in month {m}, so retrain at least every {m - 1} months")
```

Expected output:

```text
month   accuracy of the frozen model
    0   0.880
    1   0.876
    2   0.871
    3   0.858
    4   0.839
    6   0.803
    8   0.764
   10   0.711
   12   0.668
accuracy never rises by more than 0.01 from one month to the next: True
tolerated drop 0.02: the model falls below that in month 3, so retrain at least every 2 months
tolerated drop 0.05: the model falls below that in month 5, so retrain at least every 4 months
tolerated drop 0.10: the model falls below that in month 8, so retrain at least every 7 months
```

The frozen model loses 2 points by month 3, 5 points by month 5, 10 by month 8 and 21 by month 12, and the curve is nearly monotone (never up by more than 0.01 in a month). A team that tolerates a 5-point drop should plan to retrain at least every 4 months; one that tolerates 2 points, every 2. This is an estimate from one assumed drift process: real drift can be faster, slower or sudden.

The curve measures one drift process on one history. Use it to choose a starting cadence, then let the trigger of step 6 catch what the curve did not foresee.

### Step 7b: label lag, organisational bounds and online learning

Step 7 asked how fast a frozen model decays. A second number sets how often retraining can help: the **ground-truth lag** L, the time from a prediction to the arrival of its true outcome (the loan is repaid, the customer churns, the parcel arrives). A model retrained today can learn only from outcomes up to L days old, so the freshest L days of the world are invisible to it, whatever the schedule. Two consequences follow ([Treveil et al. 2020](#references), chapter 7). A world that changes faster than L cannot be tracked by label-based monitoring at all; you need input drift checks and proxy outcomes ([14.8](../../14-ml-production/08-monitoring-and-drift/README.md)). And retraining much more often than L days adds little, because most of what separates one retraining from the next is data the model cannot yet see. The code is in [`src/mlpat_retrain_lag.py`](src/mlpat_retrain_lag.py).

We replay 400 days of the rotating-boundary data of Step 5 (60 requests a day, 0.43 degrees of rotation a day). A policy retrains every k days on the last 21 days of labels that have arrived. The table gives the mean daily accuracy of the deployed model for a lag of 1 day and of 30 days, and the average age of the training data at serving time, which for a window of 21 days is L + 10.5 + (k − 1)/2.

```python
from mlpat_retrain_lag import make_stream, mean_accuracy, online_fit

Xs_lag, ys_lag, ds_lag = make_stream(400, 60, 0.43)
print("retrain every k days    L = 1: accuracy  data age    L = 30: accuracy  data age")
for k in (1, 3, 7, 14, 30, 60):
    cells = []
    for lag in (1, 30):
        cells.append(f"{mean_accuracy(k, lag, Xs_lag, ys_lag, ds_lag):>10.4f}  {lag + 10.5 + (k - 1) / 2:>8.1f}")
    print(f"{k:>20}    {cells[0]}    {cells[1]}")
```

Expected output:

```text
retrain every k days    L = 1: accuracy  data age    L = 30: accuracy  data age
                   1        0.8756      11.5        0.8459      40.5
                   3        0.8748      12.5        0.8445      41.5
                   7        0.8738      14.5        0.8415      43.5
                  14        0.8702      18.0        0.8356      47.0
                  30        0.8617      26.0        0.8232      55.0
                  60        0.8422      41.0        0.7971      70.0
```

Retraining daily instead of weekly raises accuracy by 0.002 when labels arrive after one day and by 0.004 when they take 30 days. The 30-day lag itself costs 0.03 to 0.045 at every cadence (compare the two columns row by row). Going from weekly to daily makes the training data only 3 days fresher, out of 14.5 or 43.5, while the extra 29 days of lag are staleness that no schedule removes. Faster retraining cannot buy back time that labels have not yet spent, so where the lag is long the lever is cutting the lag (a faster outcome, a proxy label), and a cadence much shorter than the lag buys a small gain for a large cost. The accuracy curve is also steeper at greater data age, which is why the same 3 days are worth more at L = 30 than at L = 1.

**Organisational bounds.** The cadence is bounded on both sides by things that are not statistics. The lower bound on the interval is the time to validate a new model before it takes traffic (a shadow run, an A/B test, a review, [14.9](../../14-ml-production/09-mlops-pipelines-and-ci-cd/README.md)): with automatic validation this is rarely more than a day, and with a human sign-off it can be a week. The upper bound is set by people: a model that is retrained rarely, say never in two years, leaves a team that has forgotten how to do it, a toolchain whose dependencies have moved on, and a pipeline that fails the day it is needed. Retraining at least about once a year, even if the metrics say it is not needed, keeps the skills and the tooling alive and is itself a test of reproducibility ([14.1](../../14-ml-production/01-reproducibility/README.md)).

**Online learning.** The extreme of frequent retraining is a model that updates after every batch of data and never starts from scratch. It is attractive for streams, and it changes what "the model" means. The model's weights depend on the **order** of the stream and on its entire history, so two runs over the same data in a different order produce different models, and reproducing a model that served last month needs the stream from the start in the same order. We train a logistic regression with stochastic gradient descent, one `partial_fit` per batch of 50, on 3,000 rows in their original order, in a shuffled order, and again in the original order.

```python
from mlpat_continued_eval import make_drifting_data
from sklearn.linear_model import LogisticRegression

xs_on, ys_on = make_drifting_data(3000, 0.0, seed=5)
order_a = np.arange(3000)
order_b = np.random.default_rng(1).permutation(3000)
online_a, online_b, online_a2 = (online_fit(xs_on, ys_on, o) for o in (order_a, order_b, order_a))
print("coefficients, order A      :", online_a.coef_.round(4).tolist())
print("coefficients, order B      :", online_b.coef_.round(4).tolist())
print("share of predictions that differ between A and B:", round(float((online_a.predict(xs_on) != online_b.predict(xs_on)).mean()), 4))
print("replay of order A is bit-for-bit identical:", bool(np.array_equal(online_a.coef_, online_a2.coef_)))
full_a = LogisticRegression().fit(xs_on[order_a], ys_on[order_a])
full_b = LogisticRegression().fit(xs_on[order_b], ys_on[order_b])
print("full retraining, largest coefficient difference between orders:", float(np.abs(full_a.coef_ - full_b.coef_).max()) < 1e-9)
```

Expected output:

```text
coefficients, order A      : [[3.8861, -0.0327]]
coefficients, order B      : [[3.9121, 0.2341]]
share of predictions that differ between A and B: 0.0247
replay of order A is bit-for-bit identical: True
full retraining, largest coefficient difference between orders: True
```

The same data in two orders gives different online models (and 2.5% of the predictions differ). Replaying the stream in the original order with the same seed reproduces a past model exactly, so an online system must log the stream and its order, and snapshot the model at each release. A full retraining on the same rows is the same model whatever the order of the rows (to rounding), which is why batch retraining is easier to audit, to roll back and to compare. Online learning also has no natural validation moment: an update that goes wrong is live at once, so many teams run an online learner next to a frozen champion and promote through the shadow route of [14.8](../../14-ml-production/08-monitoring-and-drift/README.md).

### Step 8: the intervention that hides the ground truth

A churn model flags customers whose predicted risk exceeds 0.5. The business offers each flagged customer a discount, which cuts their chance of churning by 60%. Afterwards, flagged customers churn much less than predicted, and the model *looks* wrong. The labels are real but they describe the treated world. A randomly chosen 10% of flagged customers is held out from the offer. That control group churns at the untreated rate.

```python
sim = simulate_intervention(n=200_000, holdout=0.1, discount_effect=0.6, seed=0)
print(f"flagged customers {sim['n_flagged']}, of which in the control group {sim['n_control']}")
print(f"churn rate the model predicted, mean risk of the flagged:  {sim['untreated_truth']:.3f}")
print(f"observed among all flagged (mostly treated):              {sim['observed_among_flagged']:.3f}")
print(f"observed in the control group:                            {sim['observed_in_control']:.3f}")
```

Expected output:

```text
flagged customers 62780, of which in the control group 6243
churn rate the model predicted, mean risk of the flagged:  0.640
observed among all flagged (mostly treated):              0.293
observed in the control group:                            0.636
```

The model predicted a 0.640 churn rate for the flagged customers. Among all of them only 0.293 churned, because 90% of them got the offer. A team reading that number alone would conclude that the model over-predicts by a factor of two. The control group (6,243 customers who were flagged and not contacted) churned at 0.636, matching the prediction. The offer worked and the model was right; only the control group can show both.

### Step 9: Two-Phase Predictions

Events arrive at a device. A cheap logistic model on two features (the "device") decides which events deserve a call to a heavy neural network on all ten features (the "cloud"). About 6% of events are real. We report the fraction sent, the end-to-end recall (a missed event is a missed event, wherever it was dropped) and a cost with the cloud call at ten times the device's.

```python
from mlpat_twophase import make_events, TwoPhase, OfflineQueue, estimate_gate_recall_from_sample

ev_x, ev_y = make_events(30000, 0)
ev_xt, ev_yt = make_events(30000, 1)
two = TwoPhase.fit(ev_x, ev_y)
print(f"cloud model alone (everything sent): recall {np.mean(two.heavy.predict(ev_xt[ev_yt == 1]) == 1):.3f}, cost {len(ev_yt) * (two.cost_device + two.cost_cloud):.0f}")
print("gate threshold  fraction sent  end-to-end recall  precision     cost")
for th in (0.03, 0.06, 0.1, 0.2, 0.4, 0.7):
    r = two.report(ev_xt, ev_yt, th)
    print(f"{th:14.2f}  {r['sent']:13.3f}  {r['recall']:17.3f}  {r['precision']:9.3f}  {r['cost']:7.0f}")
```

Expected output:

```text
cloud model alone (everything sent): recall 0.626, cost 33000
gate threshold  fraction sent  end-to-end recall  precision     cost
          0.03          0.416              0.598      0.775    15481
          0.06          0.254              0.549      0.791    10612
          0.10          0.161              0.488      0.802     7828
          0.20          0.072              0.368      0.841     5172
          0.40          0.024              0.200      0.888     3728
          0.70          0.005              0.065      0.967     3144
```

Sending everything to the cloud model costs 33,000 units and catches 62.6% of the real events. With a gate threshold of 0.10 the device sends 16% of the events, costs 7,828 (24% as much) and keeps 48.8% recall; at 0.03 it sends 42% for 59.8% recall; at 0.70 it sends almost nothing and catches 6.5%. Recall falls monotonically as the threshold rises, and so does the number of cloud calls, while precision rises, since the cloud model only ever sees the confident cases. The gate only reads two of the ten features, so its misses are events that look ordinary in those two.

Raising the threshold sends less, costs less and loses recall, since an event dropped by the gate never reaches the better model. Most events never reach the cloud, so we cannot score the gate on logged cloud outcomes alone: it would look perfect, having never been tested on what it dropped. Every event the cloud logs has already passed the gate, so those logs can never show a miss. Send a small random share of *all* events to the cloud (or to labelling) regardless of the gate, and estimate the gate's recall from that sample:

```python
rng_s = np.random.default_rng(0)
sample = rng_s.random(len(ev_yt)) < 0.05
gs = two.gate_scores(ev_xt)
true_recall_gate = np.mean(gs[ev_yt == 1] >= 0.1)
est = estimate_gate_recall_from_sample(gs, ev_yt[sample], np.flatnonzero(sample), 0.1)
print(f"gate recall at threshold 0.1: true {true_recall_gate:.3f}; estimated from a random 5% sample ({sample.sum()} events, {int(ev_yt[sample].sum())} real) {est:.3f}")
```

Expected output:

```text
gate recall at threshold 0.1: true 0.647; estimated from a random 5% sample (1499 events, 84 real) 0.655
```

The true recall of the gate at threshold 0.1 is 0.647 and the 5% random sample estimates 0.655 from only 84 real events, a rough but unbiased estimate (its uncertainty is about ±0.05 with so few positives; a larger sample or a longer collection period tightens it).

**Offline.** When the device cannot reach the cloud, it queues the requests and answers from a cache for requests it has seen. On reconnect it replays each queued request exactly once, in order:

```python
cloud = lambda key, x: int(two.heavy.predict(x[None])[0])
q = OfflineQueue(send=cloud, online=True)
first = q.request("e1", ev_xt[0])
again = q.request("e1", ev_xt[0])
print("online answer:", first, "| a repeat is served from the cache:", again == first, "| cloud calls so far:", len(q.calls))
q.online = False
print("offline answers:", [q.request(f"e{i}", ev_xt[i]) for i in (2, 3, 3, 4)], "| queued:", len(q.queue))
n_replayed = q.reconnect()
print(f"replayed {n_replayed} queued requests; cloud calls in total {len(q.calls)}; every key sent once: {len(q.calls) == len(set(q.calls))}")
print("cached answers available:", sorted(q.cache))
```

Expected output:

```text
online answer: 0 | a repeat is served from the cache: True | cloud calls so far: 1
offline answers: [None, None, None, None] | queued: 4
replayed 4 queued requests; cloud calls in total 4; every key sent once: True
cached answers available: ['e1', 'e2', 'e3', 'e4']
```

While online, the repeated request "e1" was served from the cache and cost no extra call. Offline, four requests (including "e3" twice) were queued and answered `None`. On reconnect four were replayed and, since "e3" was already cached after its first replay, the cloud saw each key exactly once.

### Step 10: Model Versioning, new version or new endpoint

[15.15](../15-ml-design-patterns/README.md) routes traffic between versions behind one endpoint, and lets clients pin one. That is only safe when the new version keeps the *contract* the clients rely on. A contract check compares input and output schemas and the label set:

```python
from mlpat_contract import Contract, breaking_changes, deployment_for

v1c = Contract(inputs=(("tenure_months", "float"), ("plan", "str")), outputs=(("probability", "float"),), labels=("keep", "escalate"))
v2c = Contract(inputs=v1c.inputs, outputs=(("probability", "float"), ("model_version", "str")), labels=v1c.labels)   # an extra output
v3c = Contract(inputs=v1c.inputs, outputs=v1c.outputs, labels=("keep", "escalate", "refund"))                          # a new label
v4c = Contract(inputs=(("tenure_months", "float"),), outputs=v1c.outputs, labels=v1c.labels)                           # an input removed
for name, new in [("v2 (adds an output)", v2c), ("v3 (adds a label)", v3c), ("v4 (drops an input)", v4c)]:
    d = deployment_for(v1c, new, "/escalation", "v1", name[:2])
    print(f"{name:<22}-> {d['endpoint']:<16} {d['action']}")
```

Expected output:

```text
v2 (adds an output)   -> /escalation      new version on the same endpoint
v3 (adds a label)     -> /escalation-v3   new model, new endpoint: label set changed ['refund']
v4 (drops an input)   -> /escalation-v4   new model, new endpoint: input 'plan' removed
```

Adding an output is compatible and goes behind the same endpoint. Adding a label to the label set is not: a client that switches on `keep` or `escalate` will meet `refund`. Removing an input is not either. Both go to a new endpoint named after the version, and the old endpoint keeps serving the old clients.

Who the clients are decides how long the old version stays up. **External developers** build against your interface and may not update for months: version the endpoint, announce a deprecation date and keep the old one until nobody pins it. **End users** of your own app get a new client with the new model baked in, so you can roll them forward quickly, and you control which clients see which version, as in the registry of [15.15](../15-ml-design-patterns/README.md).

## Use it

```python
import heapq
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# The weekly metric of step 5 with pandas instead of SQL.
frame = pd.DataFrame({"id": ids, "version": np.where(serving_v2, "v2", "v1"), "week": dlog // 7, "prob": p}).merge(
    pd.DataFrame({"id": ids[arrived_labels], "label": ylog[arrived_labels]}), on="id")
frame["correct"] = (frame["prob"] >= 0.5) == (frame["label"] == 1)
pd_table = frame.groupby(["version", "week"]).agg(n=("correct", "size"), acc=("correct", "mean")).reset_index()
print("pandas weekly accuracy equals the SQL result:", np.allclose(pd_table["acc"], [a for _, _, _, a in table]))

# Top-k: the standard library merges sorted lists too.
print("heapq.nlargest equals our merge:", [key for _, key in heapq.nlargest(10, zip(truth.tolist(), keys))] == [key for _, key in merged])

# Real concurrency finishes out of order, and the key still joins correctly.
def slow_shard(i):
    time.sleep(0.03 * (7 - i))                      # shard 7 finishes first, shard 0 last
    idx = np.arange(i * 125, (i + 1) * 125)
    return i, [keys[j] for j in idx], score(X_job[idx])

with ThreadPoolExecutor(8) as pool:
    futures = [pool.submit(slow_shard, i) for i in range(8)]
    finished = [f.result() for f in as_completed(futures)]
print("finishing order of the shards:", [i for i, _, _ in finished])
print("join by key still correct:", np.allclose(join_by_key([(k_, s_) for _, k_, s_ in finished], keys), truth))
```

Expected output:

```text
pandas weekly accuracy equals the SQL result: True
heapq.nlargest equals our merge: True
finishing order of the shards: [7, 6, 5, 4, 3, 2, 1, 0]
join by key still correct: True
```

The SQL and pandas results match, the standard library's `heapq.nlargest` agrees with our merge, and with real threads finishing in reverse order the join by key still gives the right score for every row.

The real systems behind these ideas are TensorFlow Serving and similar servers (named signatures), batch frameworks that pass keys through (map-reduce, Beam, Spark), model monitoring services that log predictions and join labels, and model registries (MLflow) for versions. What each adds is scale, access control and dashboards; the contracts are the ones built above.

## Common mistakes

- **Joining batch predictions by position.** The result looks plausible and is wrong. Carry a key from the input to the output of every worker.
- **Putting the expensive path on the default signature.** An explanation that every caller pays for turns a millisecond service into a 40 ms service.
- **Logging predictions without ids, versions or timestamps.** Late labels cannot be joined, and a drop cannot be tied to the model that caused it.
- **Not logging what the system did with the prediction.** Outcomes after a block, a warning or an assigned agent are not comparable with the rest. Store the action next to the output.
- **Retraining on a schedule shorter than the label lag.** The newest outcomes are not there yet, so the extra retrainings repeat the same data. Cut the lag or monitor inputs.
- **An online learner with no record of its stream.** Its weights depend on order and history; without the stream you cannot reproduce or audit a past model.
- **Counting unlabelled predictions as wrong.** Labels arrive late; the join must leave out rows still waiting for one.
- **A trigger tolerance below the weekly noise.** It fires every few months for nothing. Set it a few standard deviations below the baseline.
- **Judging a model on outcomes that your own action changed.** Keep a random control group, or measure what the model would have done without the offer.
- **Scoring the gate of a two-phase system only on events it sent on.** It never sees its own misses. Sample events regardless of the gate.
- **Adding a label to a live endpoint.** Old clients that switch on the label set will meet a value they do not know. New label set, new endpoint.

## Summary

- A serving function exports named signatures. Postprocessing happens there, an expensive output is opt-in (here over 100 times the cost of `default`), and an unknown name is an error. Library or microservice trades latency (a local HTTP call cost several times the in-process call) against language reach, central updates and independent scaling.
- Keyed Predictions: pass a key through every worker. A positional join of shards that finish out of order gave 37.5% right rows and no error message; the key gave 100%. A top-k can be merged from per-shard top-k lists, and keys that carry a client and a segment let merged batches be split and evaluations sliced.
- Continued Model Evaluation: a prediction log with id, version and time, joined to labels as they arrive, gives a weekly metric per version. Set the trigger tolerance against the weekly noise (sd about 0.017 here). A decay curve from a frozen model sets a first retraining cadence. An intervention changes the labels: a random control group recovers the untreated rate.
- A production prediction log also holds the model and version, the server, an input hash (and the input itself for a hash-sampled subset, unbiased and the same on every server), the output, the system action and optionally a top-k explanation. Group outcomes by action: after a block or an assignment the label describes the world your system changed.
- Label lag L sets the floor on data staleness, so retraining much more often than L gains little (0.002 to 0.004 of accuracy in the replay) while the lag costs 0.03 to 0.045; validation time and the need to keep the pipeline alive (retrain at least about yearly) bound the cadence. Online learning depends on the order and history of the stream: log and replay the stream to reproduce a model.
- Two-Phase Predictions: a cheap gate sends candidates to a heavy model, trading cost against end-to-end recall; evaluate the gate on a random sample that bypasses it; queue and replay requests when offline.
- Model Versioning: compare the input, output and label contracts. Same contract, new version on the same endpoint; changed contract, new model and new endpoint.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly Media. Patterns Stateless Serving Function, Batch Serving, Continued Model Evaluation, Two-Phase Predictions, Keyed Predictions, Model Versioning.
- Olston, C., Fiedel, N., Gorovoy, K., et al. (2017). TensorFlow-Serving: flexible, high-performance ML serving. *Workshop on ML Systems at NIPS 2017*. https://arxiv.org/abs/1712.06139
- Strumbelj, E., Kononenko, I. (2014). Explaining prediction models and individual predictions with feature contributions. *Knowledge and Information Systems*, 41, 647-665. https://doi.org/10.1007/s10115-013-0679-x
- Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II*, Princeton University Press, 307-317.
- Treveil, M., and the Dataiku Team (2020). *Introducing MLOps*. O'Reilly. Chapter 6 (logging across servers and versions) and chapter 7 (how often to retrain, logging, online learning).
- Sculley, D., Holt, G., Golovin, D., et al. (2015). Hidden technical debt in machine learning systems. *NIPS 2015*. https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
