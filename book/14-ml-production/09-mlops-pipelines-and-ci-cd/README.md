# 14.9 MLOps pipelines and CI/CD for models

> Track: **Core** · Time: ~80 min · Prerequisites: [14.1 Reproducibility](../01-reproducibility/README.md), [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [14.8 Monitoring and drift](../08-monitoring-and-drift/README.md), [1.10 Software engineering for ML](../../01-cs-foundations/10-software-engineering-for-ml/README.md)
>
> You will be able to: express a training workflow as a DAG with content-addressed caching so a change re-runs only what it affects, write the data, behaviour and quality tests an ML change must pass, read a GitHub Actions workflow for model CI, and decide when continuous training should fire and how a new model is rolled out safely.

**Origin.** Running a dependency graph and re-running only the out-of-date parts is the idea of `make` (Feldman 1979); build systems call re-using a downstream result when an upstream task reran but produced identical output "early cutoff" ([Mokhov et al. 2018](#references)). Applying software delivery discipline to ML was argued in "Hidden technical debt in machine learning systems" ([Sculley et al. 2015](#references)), and given a checklist form in the "ML Test Score" rubric ([Breck et al. 2017](#references)). The three maturity levels used below (manual, automated training pipeline, automated CI/CD of the pipeline) follow Google's MLOps guidance ([Google Cloud](#references)).

## Why this matters

A team ships a model by running a notebook, pickling the result and copying it to a server. Three months later nobody can say which data trained it, a colleague's "small fix" to feature code silently changed predictions, and retraining means two days of re-running steps by hand. A pipeline turns the notebook into steps whose inputs and outputs are explicit; CI turns "I think it still works" into checks that run on every change; continuous training turns "the model is stale" into a rule that triggers the pipeline. Without them, every model update is a risky manual operation and so happens too rarely.

## Intuition

Software CI asks: does this code change break the tests? An ML system has three things that can change, and any of them can break it.

| What changed | Example | What catches it |
| --- | --- | --- |
| **Code** | a feature function now divides by a different constant | unit tests, behaviour tests |
| **Data** | an upstream table starts sending nulls or a new category | data validation (schema, ranges) |
| **Model** | retraining on new data gives a worse or lopsided model | quality gates on a held-out set, per slice |

The unit of automation is the **pipeline**: a directed acyclic graph (DAG) whose nodes are tasks (load, validate, build features, train, evaluate, gate, register) and whose edges say "this task needs that task's output". Because the graph is explicit, a runner can (1) run tasks in a valid order, (2) run independent branches in parallel, (3) skip any task whose inputs have not changed, and (4) stop downstream work when something fails.

```mermaid
flowchart LR
  load --> validate
  validate --> features
  features --> train
  features --> baseline
  train --> evaluate
  evaluate --> gate
  baseline --> gate
  gate --> register
```

Google's three maturity levels describe how much of this is automated. Level 0: manual, notebook to deployment, rare releases. Level 1: the training pipeline is automated and triggered by new data or drift, so the model is continuously retrained, but the pipeline code itself is still deployed by hand. Level 2: changes to the pipeline code also go through CI (tests, build) and CD (automatic deployment of the pipeline), so the whole system can be changed safely and often.

## The idea, precisely

### Pipeline as a DAG

A **DAG** has no cycles. A **topological order** lists every task after all the tasks it depends on. Kahn's algorithm finds one: repeatedly take any task with no unmet dependencies, output it, and remove it from the graph. If tasks remain but none is ready, they form a cycle and the pipeline is invalid. Grouping tasks into **levels** (a task's level is one more than the deepest of its dependencies) shows what could run in parallel; the number of levels is the length of the longest chain, the lower bound on the number of sequential waves. With real task durations the bound on running time is the longest path weighted by task time (exercise 5).

### Content-addressed caching

Task t is a function of its code, its parameters and its inputs. Give each task a cache key

```text
key(t) = SHA-256( name, fingerprint of t's code, parameters, [ digest of each input ] )
```

and store the output under the key, along with the SHA-256 digest of the output. Re-running looks the key up: found means skip. Three consequences follow.

- **Correctness.** If the key matches, then by definition code, parameters and inputs are the same, so (for a deterministic task, see [14.1](../01-reproducibility/README.md)) the stored output is the one the task would produce. A non-deterministic task caches one arbitrary result, which is why reproducibility comes first.
- **Minimal rework.** Changing a parameter of `train` changes the key of `train`, hence its output digest, hence the keys of everything downstream, but not of anything upstream.
- **Early cutoff.** Keys use the *digests of the inputs*, not the inputs' keys. If an upstream task reruns and produces the same output, the downstream keys are unchanged and the downstream tasks are cached.

The key must include everything the output depends on. Anything missing (a reading from the clock, a file the task opens that is not an input, an environment variable) causes **stale cache hits**, the worst kind of bug here because everything looks fine. We fingerprint a function by its compiled bytecode and constants, so that editing a comment does not invalidate the cache but editing the logic does.

**Limitation.** The fingerprint covers only the task function itself, not the functions it calls or the globals it reads. Editing a helper such as `check_schema` inside `validate`, a function in an imported module, or a module-level constant leaves the key unchanged and gives exactly the stale hit described above (exercise 2 shows the global-variable case, and `tests/test_pipeline_ci.py` pins both cases down). Real tools avoid this by hashing the source files a task depends on (DVC `deps`) or the version of the whole package. In this chapter's pipeline, pass every setting as a parameter and keep each task self-contained.

### Tests for ML

A useful layering, cheapest first:

1. **Unit tests** of ordinary code (parsing, feature functions, metric code) against hand-computed cases.
2. **Data tests**: schema, types, null rates, value ranges, allowed categories, no row appearing in both train and test.
3. **Behavioural tests** of a trained model: an *invariance* test (a change that should not matter, such as swapping a name or adding a typo, must not flip the prediction), a *directional* test (raising the number of rooms must not lower the predicted price), and a minimum-functionality test on cases with known answers. This is the style of [Ribeiro et al. 2020](#references).
4. **Training sanity**: the model must be able to overfit 20 examples; if it cannot, there is a bug in the model code or the labels.
5. **Quality gates**: the candidate must beat a baseline (the production model, or a trivial rule), by a margin, **overall and on important slices**: a gain in the average can hide a collapse on one group.

A model's metric on a finite test set is noisy, so "0.3 points better" may be nothing. A paired bootstrap over test rows gives an interval for the gain; gate on the interval, not the point estimate.

### Continuous training and safe release

**Continuous training (CT)** runs the pipeline automatically. Triggers: a schedule, enough new labelled data, drift detected ([14.8](../08-monitoring-and-drift/README.md)), or a measured drop in a live metric. A CT run produces a *candidate*; it is promoted only if it passes the gates, never automatically because it is newer.

A passing candidate is still released gradually:

- **Shadow:** the candidate gets a copy of live traffic but its answers are not returned. You compare it with the current model on real inputs at no risk to users.
- **Canary:** a small fraction of real traffic is served by the candidate, increased in stages while its error rate is compared with the stable model's; a significant degradation triggers an automatic rollback. The traffic split should be deterministic per user or request, usually by hashing an ID.

## Build it

The code is in [`src/pipeline_dag.py`](src/pipeline_dag.py) (DAG runner and cache) and [`src/ml_ci_checks.py`](src/ml_ci_checks.py) (tests, gates, policies).

### Step 1: define the pipeline

Seven tasks on scikit-learn's digits data (1,797 images of 8 by 8 pixels, pixel values 0 to 16). `validate` raises if the data break the schema; `features` clips and scales and makes the split; `baseline` is the majority-class accuracy; `gate` requires both a minimum accuracy and a win over the baseline; `register` refuses to run when the gate failed.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

from ml_ci_checks import (RetrainPolicy, canary_rollout, canary_route, can_overfit_tiny_batch,
                          check_schema, directional_rate, invariance_flip_rate,
                          paired_bootstrap_gain, shadow_agreement, slice_gate, split_overlap)
from pipeline_dag import Cache, CycleError, Pipeline, Task, code_fingerprint, digest, to_mermaid


def load(n_rows, corrupt=False):
    X, y = load_digits(return_X_y=True)
    X = X[:n_rows].astype(float).copy()
    if corrupt:
        X[3, 5] = np.nan
    return {"X": X, "y": y[:n_rows]}


def validate(data):
    df = pd.DataFrame(data["X"])
    problems = check_schema(df, {c: {"kind": "number", "min": 0, "max": 16} for c in df.columns})
    if problems:
        raise ValueError(f"{len(problems)} data problems, first: {problems[0]}")
    return data


def features(data, clip_at):
    X = np.minimum(data["X"], clip_at) / 16.0
    idx = np.random.default_rng(0).permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = idx[:cut], idx[cut:]
    return {"X_train": X[tr], "y_train": data["y"][tr], "X_test": X[te], "y_test": data["y"][te]}


def train(f, C):
    return LogisticRegression(C=C, max_iter=200).fit(f["X_train"], f["y_train"])


def baseline(f):
    majority = np.bincount(f["y_train"]).argmax()
    return {"accuracy": round(float(np.mean(f["y_test"] == majority)), 4)}


def evaluate(model, f):
    return {"accuracy": round(float(model.score(f["X_test"], f["y_test"])), 4)}


def gate(metrics, base, min_accuracy):
    return {"passed": metrics["accuracy"] >= min_accuracy and metrics["accuracy"] > base["accuracy"],
            "accuracy": metrics["accuracy"]}


def register(g):
    if not g["passed"]:
        raise RuntimeError("gate failed: not registering")
    return {"registered": True}


pipe = Pipeline([
    Task("load", load, params={"n_rows": 1000}),
    Task("validate", validate, ["load"]),
    Task("features", features, ["validate"], {"clip_at": 100}),
    Task("train", train, ["features"], {"C": 1.0}),
    Task("baseline", baseline, ["features"]),
    Task("evaluate", evaluate, ["train", "features"]),
    Task("gate", gate, ["evaluate", "baseline"], {"min_accuracy": 0.9}),
    Task("register", register, ["gate"]),
])
print(to_mermaid(pipe))
print("levels:", pipe.levels())
print("affected by a change in features:", sorted(pipe.downstream("features")))
```

Expected output:

```text
flowchart LR
  load
  load --> validate
  validate --> features
  features --> train
  features --> baseline
  train --> evaluate
  features --> evaluate
  evaluate --> gate
  baseline --> gate
  gate --> register
levels: [['load'], ['validate'], ['features'], ['train', 'baseline'], ['evaluate'], ['gate'], ['register']]
affected by a change in features: ['baseline', 'evaluate', 'gate', 'register', 'train']
```

`levels` shows `train` and `baseline` in one wave: they share no dependency on each other and could run side by side. The runner here is sequential, to keep it small; real orchestrators such as Airflow, Dagster, Prefect, Kubeflow Pipelines and Metaflow add parallel execution, retries, scheduling and a UI around the same graph idea.

### Step 2: run, re-run, change one thing

```python
cache = Cache()
r = pipe.run(cache)
print(r.summary())
print(r.outputs["evaluate"], r.outputs["baseline"], r.outputs["gate"])
print("--- second run, nothing changed")
print(pipe.run(cache).summary().replace("\n", "; "))
```

Expected output:

```text
load       ran
validate   ran
features   ran
train      ran
baseline   ran
evaluate   ran
gate       ran
register   ran
{'accuracy': 0.97} {'accuracy': 0.06} {'passed': True, 'accuracy': 0.97}
--- second run, nothing changed
load       cached; validate   cached; features   cached; train      cached; baseline   cached; evaluate   cached; gate       cached; register   cached
```

The baseline's 0.06 is below the 0.10 of a uniform guess over ten classes: it always predicts the class that is most common in the training split, and that class happens to be rare in the test split. So "beats the baseline" is a floor, almost vacuous here; the real gate in a production pipeline compares against the current production model.

The second run does no work at all. Now change one parameter at a time through `overrides`, and read which tasks run.

```python
for label, ov in [("stronger regularisation, C=0.01", {"train": {"C": 0.01}}),
                  ("clip_at 100 -> 200 (no pixel exceeds 16)", {"features": {"clip_at": 200}}),
                  ("use 1,200 rows instead of 1,000", {"load": {"n_rows": 1200}})]:
    r = pipe.run(cache, ov)
    print(f"{label}\n   ran: {r.ran()}   cached: {[n for n in r.order if r.status[n] == 'cached']}")
```

Expected output:

```text
stronger regularisation, C=0.01
   ran: ['train', 'evaluate', 'gate']   cached: ['load', 'validate', 'features', 'baseline']
clip_at 100 -> 200 (no pixel exceeds 16)
   ran: ['features']   cached: ['load', 'validate', 'train', 'baseline', 'evaluate', 'gate', 'register']
use 1,200 rows instead of 1,000
   ran: ['load', 'validate', 'features', 'train', 'baseline', 'evaluate', 'gate', 'register']   cached: []
```

Read the three cases.

1. Changing `C` re-runs `train`, `evaluate` and `gate` (`register` runs and fails, because the gate fails at C = 0.01; Step 3 shows it). `load`, `validate`, `features` and `baseline` are cached.
2. Changing `clip_at` to 200 makes `features` run again, but its output is identical (no pixel is above 16, so clipping at 100 or 200 does nothing). Because keys use output digests, everything after it is a cache hit: early cutoff.
3. Changing the data changes everything downstream of `load`, because every output digest changes.

### Step 3: failures stop the right things

A pipeline should refuse to continue on bad data and should never register a model that fails its gate. Corrupt one pixel to NaN, then demand an impossible accuracy:

```python
r = pipe.run(cache, {"load": {"corrupt": True}})
print(r.summary().replace("\n", "; "))
print(r.errors)
r = pipe.run(cache, {"gate": {"min_accuracy": 0.999}})
print(r.summary().replace("\n", "; "))
print(r.errors)
r = pipe.run(cache, {"train": {"C": 0.01}})
print("C=0.01 ->", r.outputs["gate"], "| register:", r.status["register"], r.errors)
```

Expected output:

```text
load       ran; validate   failed; features   skipped; train      skipped; baseline   skipped; evaluate   skipped; gate       skipped; register   skipped
{'validate': 'ValueError: 1 data problems, first: 5: 1 null values'}
load       cached; validate   cached; features   cached; train      cached; baseline   cached; evaluate   cached; gate       ran; register   failed
{'register': 'RuntimeError: gate failed: not registering'}
C=0.01 -> {'passed': False, 'accuracy': 0.89} | register: failed {'register': 'RuntimeError: gate failed: not registering'}
```

When `validate` fails, every dependent task is marked `skipped`, nothing is trained, and the error says which rule broke. When the gate fails, `register` raises and the model is not registered. The cache still holds everything that did finish, so after fixing the cause only the affected tasks re-run. Here `C = 0.01` gives a model below the 0.9 bar: strong regularisation shrinks the weights too much.

A cache can also live on disk (`Cache(directory)`), so that a CI job or a teammate's machine re-uses results. The workflow in Step 6 restores such a directory between runs.

### Step 4: the pipeline's own tests

The pipeline code is code, and is tested. Three tests matter most: the graph is valid, the cache key reacts to the right things, and a task's output is deterministic.

```python
try:
    Pipeline([Task("a", load, ["b"]), Task("b", load, ["a"])])
except CycleError as exc:
    print("cycle detected:", exc)

def f1(x):
    return x + 1      # a comment does not change the bytecode

def f2(x):
    return x + 2

print("same code, same fingerprint:", code_fingerprint(f1) == code_fingerprint(lambda x: x + 1))
print("different logic, different fingerprint:", code_fingerprint(f1) != code_fingerprint(f2))
a = train(features(load(1000), 100), 1.0)
b = train(features(load(1000), 100), 1.0)
print("training is deterministic (digest of fitted model):", digest(a) == digest(b))
```

Expected output:

```text
cycle detected: cycle among tasks: ['a', 'b']
same code, same fingerprint: True
different logic, different fingerprint: True
training is deterministic (digest of fitted model): True
```

### Step 5: data, behaviour and quality tests

Data tests on a table of loan applications. Each violation is one readable string, so a failing CI log says exactly what to fix.

```python
loans = pd.DataFrame({"age": [34, 51, -2, 29], "income": [52000.0, np.nan, 61000.0, 48000.0],
                      "country": ["DE", "FR", "XX", "DE"]})
schema = {"age": {"kind": "number", "min": 18, "max": 100},
          "income": {"kind": "number", "min": 0},
          "country": {"kind": "string", "allowed": {"DE", "FR", "ES"}}}
for problem in check_schema(loans, schema):
    print(problem)
print("train/test ids in common:", split_overlap([1, 2, 3, 4], [4, 5]))
```

Expected output:

```text
age: 1 values below 18
income: 1 null values
country: unexpected values ['XX']
train/test ids in common: 1
```

Behavioural tests of the trained model. On the digits data, a model should not change its answer when the image is perturbed by tiny noise (invariance), and in a risk-style model raising a risk feature must raise the risk (direction). We test direction with a synthetic score model where feature 0 should increase P(class 1).

```python
rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
Xs = X / 16.0
model = LogisticRegression(max_iter=500).fit(Xs[:1200], y[:1200])
noise = lambda A: A + np.random.default_rng(1).normal(0, 0.005, A.shape)
print("flip rate under tiny noise:", invariance_flip_rate(model.predict, Xs[1200:], noise))

Xr = rng.normal(size=(2000, 3))
yr = (Xr[:, 0] + 0.5 * rng.normal(size=2000) > 0).astype(int)
risk = LogisticRegression().fit(Xr, yr)
print("P(class 1) rises when feature 0 rises, share of rows:",
      directional_rate(lambda A: risk.predict_proba(A)[:, 1], Xr, 0, 0.5, "up"))
print("direction test on a noise feature:",
      directional_rate(lambda A: risk.predict_proba(A)[:, 1], Xr, 2, 0.5, "up"))
print("can overfit 20 examples:", can_overfit_tiny_batch(lambda: LogisticRegression(max_iter=2000, C=100), Xs, y))
```

Expected output:

```text
flip rate under tiny noise: 0.0
P(class 1) rises when feature 0 rises, share of rows: 1.0
direction test on a noise feature: 1.0
can overfit 20 examples: True
```

The directional test passes for feature 0 (every row moves up) and is empty for the noise feature. For a linear model every row moves the same way, set by the sign of the coefficient, so the rate is always 0 or 1. The noise feature's coefficient happens to be slightly positive, so the test "passes" at 100 percent on pure noise. A directional test proves nothing unless the expected sign comes from domain knowledge and the effect size is checked too.

Now the quality gate. A candidate that improves overall accuracy by one point may do so by hurting a slice. We gate on the slice scores and put a bootstrap interval on the gain:

```python
base_slices = {"new_users": 0.88, "returning": 0.95}
cand_slices = {"new_users": 0.81, "returning": 0.97}
print("slices that regressed by more than 0.02:", slice_gate(cand_slices, base_slices, 0.02))

rng = np.random.default_rng(0)
old_ok = rng.random(2000) < 0.90
new_ok = np.where(rng.random(2000) < 0.2, rng.random(2000) < 0.90, old_ok)   # mostly the same answers
gain, lo, hi = paired_bootstrap_gain(new_ok, old_ok)
print(f"accuracy gain {gain:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}] -> gate "
      f"{'passes' if lo > 0 else 'fails: cannot rule out zero'}")
```

Expected output:

```text
slices that regressed by more than 0.02: ['new_users']
accuracy gain +0.0020, 95% interval [-0.0065, +0.0110] -> gate fails: cannot rule out zero
```

### Step 6: the CI workflow as text

A workflow is a YAML file in `.github/workflows/` of a GitHub repository. It is shown here as text; it is not run by this book. It has two jobs: `test` runs the fast tests, and `train-and-gate` (which `needs` the first) trains on a small CI sample and compares against the production baseline.

```yaml
name: model-ci

on:
  pull_request:
    paths: ["src/**", "tests/**", "configs/**", "requirements.txt"]
  push:
    branches: [main]
  schedule:
    - cron: "0 3 * * 1"        # Mondays 03:00 UTC: retrain on fresh data
  workflow_dispatch: {}

permissions:
  contents: read

concurrency:
  group: model-ci-${{ github.ref }}
  cancel-in-progress: true

jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
          cache: pip
      - run: pip install -r requirements.txt
      - name: Unit and data tests
        run: pytest -q tests/

  train-and-gate:
    needs: test
    runs-on: ubuntu-latest
    timeout-minutes: 45
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
          cache: pip
      - run: pip install -r requirements.txt
      - name: Restore pipeline cache
        uses: actions/cache@v4
        with:
          path: .pipeline_cache
          key: pipeline-${{ hashFiles('src/**', 'configs/**') }}
          restore-keys: pipeline-
      - name: Train on the CI sample
        run: python run_pipeline.py --config configs/ci.yaml --out metrics.json
      - name: Quality gate against the production baseline
        run: python gate.py --candidate metrics.json --baseline baselines/production.json
      - uses: actions/upload-artifact@v4
        with:
          name: candidate-metrics
          path: metrics.json
```

The file is also in [`data/ml_ci.yml`](data/ml_ci.yml), and a test checks that it parses and has the structure described here. `run_pipeline.py` and `gate.py` are the repository's own scripts (not part of this chapter): the first wraps the pipeline of Step 1 and writes metrics; the second exits with a non-zero status if the candidate fails the gates, which is what turns the job red and blocks the merge. Points worth knowing:

- Triggers: a pull request touching code or config, a push to `main`, a weekly schedule (continuous training on fresh data), and a manual button.
- `needs: test` keeps expensive training from running when the cheap tests already fail.
- `actions/cache` restores the pipeline cache between runs; its key is a hash of the code and config, so a code change gets a fresh cache but can start from the previous one (`restore-keys`).
- `permissions: contents: read` gives the job a read-only token, and `concurrency` cancels superseded runs.
- Pin action versions (`@v4`) and, for stricter supply-chain hygiene, to commit hashes.

Parse it to check the structure, the way a test would. Note that PyYAML follows YAML 1.1 and reads the key `on` as the boolean `True`:

```python
import yaml

wf = yaml.safe_load(open("data/ml_ci.yml"))
print("triggers:", sorted(wf[True]))
for name, job in wf["jobs"].items():
    print(f"job {name}: needs={job.get('needs')}, steps={len(job['steps'])}")
```

Expected output:

```text
triggers: ['pull_request', 'push', 'schedule', 'workflow_dispatch']
job test: needs=None, steps=4
job train-and-gate: needs=test, steps=7
```

### Step 7: continuous training triggers and gradual release

```python
policy = RetrainPolicy(psi_threshold=0.25, max_age_days=30, min_new_labeled_rows=10_000, max_metric_drop=0.03)
for case in [(0.04, 10, 2_000, 0.00), (0.31, 10, 2_000, 0.00), (0.04, 45, 2_000, 0.01), (0.12, 12, 25_000, 0.04)]:
    fire, why = policy.decide(*case)
    print(case, "->", "retrain" if fire else "wait", why)
```

Expected output:

```text
(0.04, 10, 2000, 0.0) -> wait []
(0.31, 10, 2000, 0.0) -> retrain ['drift: PSI 0.31 > 0.25']
(0.04, 45, 2000, 0.01) -> retrain ['schedule: model is 45 days old']
(0.12, 12, 25000, 0.04) -> retrain ['data: 25000 new labeled rows', 'quality: metric fell by 0.040']
```

Candidate release. Canary routing is deterministic per request ID, so a user does not flip between models. A shadow model is compared with the stable one on the same inputs, and a canary rollout advances through stages unless its error rate is significantly higher:

```python
ids = [f"user{i}" for i in range(20_000)]
share = np.mean([canary_route(i, 0.05) == "canary" for i in ids])
print(f"share of ids routed to a 5% canary: {share:.3f}; stable per id: {canary_route('user7', 0.05) == canary_route('user7', 0.05)}")
print("shadow agreement:", shadow_agreement(np.array([1, 0, 1, 1, 0]), np.array([1, 0, 0, 1, 0])))
stages = [0.01, 0.05, 0.25, 0.5]
for label, err_new in [("same quality (error 8%)", 0.08), ("regression (error 11%)", 0.11)]:
    outcome, log = canary_rollout(0.08, err_new, stages, total_requests=200_000)
    print(f"{label}: {outcome}")
    for row in log:
        print("   ", row)
```

Expected output:

```text
share of ids routed to a 5% canary: 0.050; stable per id: True
shadow agreement: 0.8
same quality (error 8%): promoted
    {'fraction': 0.01, 'canary_n': 2000, 'canary_error': 0.071, 'stable_error': 0.0801, 'z': -1.48}
    {'fraction': 0.05, 'canary_n': 10000, 'canary_error': 0.0806, 'stable_error': 0.0797, 'z': 0.32}
    {'fraction': 0.25, 'canary_n': 50000, 'canary_error': 0.0792, 'stable_error': 0.08, 'z': -0.63}
    {'fraction': 0.5, 'canary_n': 100000, 'canary_error': 0.0815, 'stable_error': 0.0802, 'z': 1.06}
regression (error 11%): rolled back at 1%
    {'fraction': 0.01, 'canary_n': 2000, 'canary_error': 0.1195, 'stable_error': 0.0801, 'z': 6.45}
```

The regression is caught at the first stage that has enough traffic to show it: at 1 percent of 200,000 requests, 2,000 canary requests are enough to distinguish an error rate of 11 percent from 8 percent. A real rollout needs a minimum sample per stage and a decision on the metric: here, error rate; for a recommender, an online business metric measured over days.

## Use it

Everything above exists in mature tools; the ideas are the same.

| Here | In practice |
| --- | --- |
| `Pipeline`, `Task`, levels | Airflow, Dagster, Prefect, Kubeflow Pipelines, Metaflow, Argo Workflows |
| `Cache` keyed by digests | DVC pipelines (`dvc.yaml` stages with `deps`, `params`, `outs` and `dvc repro`), Dagster asset materialisation, Bazel, `make` |
| `check_schema` | Great Expectations, Pandera, TensorFlow Data Validation |
| `invariance_flip_rate` and friends | CheckList (NLP), custom pytest suites |
| the YAML workflow | GitHub Actions, GitLab CI, Jenkins; a job can also call an orchestrator |
| `canary_route`, `canary_rollout` | service meshes and serving platforms (traffic splitting), feature-flag systems |

None of these is installed in this book's environment, so the code above is the executable version of the idea; check each tool's documentation for its exact configuration. Within the standard tools, the closest drop-in for the cache is `joblib.Memory`, which also hashes arguments and stores results on disk; `pytest` is the runner for every test in this chapter (see the `tests/` folder).

## Common mistakes

- **A cache key that misses an input.** A task that reads a file, the clock or an environment variable not named in its inputs will be served stale results. Make every input explicit and put code and parameters in the key.
- **Caching a non-deterministic task.** The cache then freezes one random outcome and hides the variance. Seed everything ([14.1](../01-reproducibility/README.md)).
- **Gating on overall accuracy only.** A gain of one point can hide a ten-point loss on a minority slice. Gate on important slices as well, and on an interval, not a point estimate.
- **Testing on the data the gate was tuned on.** If you adjust the thresholds until the candidate passes, the test set is no longer an honest estimate. Keep a final untouched set, or freeze the gate before looking.
- **Auto-promoting the newest model.** Retraining on drifted data can give a worse model. CT should produce a candidate; gates and a staged release decide.
- **A workflow nobody runs locally.** If the only way to run a check is to push and wait, people stop fixing failures properly. Make `run_pipeline.py` and `gate.py` work on a laptop with the same command as in CI.

## Summary

- A pipeline is a DAG of tasks with explicit inputs and outputs; a topological order (Kahn) runs it and levels show the parallelism.
- Key the cache on code, parameters and the digests of inputs: changes re-run only what they affect, and unchanged outputs stop propagation (early cutoff). Missing inputs in the key cause stale hits.
- ML CI tests code, data and model: unit tests, data validation, behavioural tests, an overfit-20-rows sanity check, and quality gates against a baseline, overall and per slice, with an interval on the gain.
- Continuous training is a trigger (schedule, new labelled data, drift, live metric drop) that produces a candidate; gates and staged release decide whether it ships.
- Release gradually: shadow first, then a deterministic canary with an automatic rollback rule.
- Maturity: manual, automated training pipeline, automated CI/CD of the pipeline itself.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Feldman, S. I. (1979). Make: a program for maintaining computer programs. *Software: Practice and Experience*, 9(4), 255-265.
- Mokhov, A., Mitchell, N. and Peyton Jones, S. (2018). Build systems a la carte. *Proceedings of the ACM on Programming Languages* 2 (ICFP), article 79.
- Sculley, D. et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015*.
- Breck, E., Cai, S., Nielsen, E., Salib, M. and Sculley, D. (2017). The ML Test Score: a rubric for ML production readiness and technical debt reduction. *IEEE Big Data 2017*.
- Ribeiro, M. T., Wu, T., Guestrin, C. and Singh, S. (2020). Beyond accuracy: behavioral testing of NLP models with CheckList. *ACL 2020*.
- Google Cloud. MLOps: continuous delivery and automation pipelines in machine learning. https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- GitHub Docs. Workflow syntax for GitHub Actions. https://docs.github.com/actions/using-workflows/workflow-syntax-for-github-actions
- Gift, N. and Deza, A. (2021). *Practical MLOps*. O'Reilly. (pipelines, CI/CD for models)
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (the model lifecycle and monitoring)
