# 14.9 MLOps pipelines and CI/CD for models

> Track: **Core** · Time: ~125 min · Prerequisites: [14.1 Reproducibility](../01-reproducibility/README.md), [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [14.8 Monitoring and drift](../08-monitoring-and-drift/README.md), [1.10 Software engineering for ML](../../01-cs-foundations/10-software-engineering-for-ml/README.md)
>
> You will be able to: express a training workflow as a DAG with content-addressed caching so a change re-runs only what it affects, write the data, behaviour and quality tests an ML change must pass, read a GitHub Actions workflow for model CI, decide when continuous training should fire and how a new model is rolled out safely (shadow, canary, blue-green), score a project on the MLOps hierarchy of needs, and describe infrastructure as code with a plan, an apply and drift detection.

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

### DevOps practices and the hierarchy of needs

**DevOps** is a bundle of practices for shipping software in small, frequent, automated steps: **continuous integration** (every change is merged and tested automatically), **continuous delivery** (every change that passes can be released with one action), **infrastructure as code** (servers, networks and permissions described in files and created by tools), services cut into small independently deployable **microservices** ([15.12](../../15-system-design/12-architecture-styles/README.md)), and monitoring whose findings feed the next small change. Gift and Deza (2021) define **MLOps** as this same bundle applied to a system whose behaviour also depends on data and a trained model: CI tests data and models as well as code, CD releases a model, infrastructure as code covers the training and serving infrastructure, and monitoring ([14.8](../08-monitoring-and-drift/README.md)) watches the data. They list reasons models stall before production: little automation around the model (data preparation, deployment), a business problem that was never made precise, and data that does not flow reliably. Their remedy, in their words an engineering attitude more than a tool, is that a component with a human as the lever is a component to automate: "if it is not automated, it is broken".

They draw the order of work as a pyramid, borrowing Maslow's hierarchy of needs. Their own caveat is that it is a starting point for a discussion, not a standard.

| Level | What must be true | Examples |
| --- | --- | --- |
| 4. MLOps | models are retrained, gated, released and watched by machines | retraining triggers, gates, staged release, automatic rollback |
| 3. Platform automation | training and serving run on managed, elastic infrastructure launched by code | a registry, jobs launched from code, pipelines run by an orchestrator |
| 2. Automated data flow | data arrives, is checked and is versioned without a person moving files | scheduled ingestion, validation, versioned datasets, shared feature code |
| 1. DevOps foundation | software is built, tested and deployed automatically | version control, CI, scripted deploys, infrastructure as code |

The argument for the order is dependency. Automated retraining on data that someone copies by hand every month is still manual; a gate is meaningless if the tests that would run in CI do not exist; a platform cannot reproduce a run if the environment cannot be rebuilt by a script. The three maturity levels used earlier (manual, automated training pipeline, automated CI/CD of the pipeline) measure how automated the ML workflow itself is, so they mostly live on levels 3 and 4; the hierarchy asks whether the layers underneath exist. A team can rate high on one view and low on the other.

The same authors attach the word **Kaizen** (Japanese for continuous improvement, in the lineage of lean manufacturing) to this: improve data, code, model and the feedback from users in small steps, every week, rather than in one large project. In their framing, choosing and tuning the model, which AutoML automates, is a small part of the system, an echo of the figure in Sculley et al. (2015) that the model code is a small box among much larger ones for data, serving and monitoring.

### Infrastructure as code

The server, the endpoint, the scaling limits and the permissions of a model service can be set by clicking in a console, which cannot be reviewed, repeated or rolled back. **Infrastructure as code (IaC)** describes them in a file instead. The file states the **desired state**: this endpoint serves that model, with two to six replicas on this instance type. A tool compares it with the **current state** of the cloud and computes a **plan**, an ordered list of creates, updates and deletes, each with its field changes; **apply** executes the plan. Three properties make this safe. The plan can be read and approved before anything happens (a pull request on the file is a code review of the infrastructure). Apply is **idempotent**: running it again changes nothing, because the current state already equals the desired state. And **drift**, a change made by hand outside the file, shows up in the next plan as a difference to undo (or to write back into the file). Large binary files such as models do not belong in git (size limits, unreadable diffs), so the file refers to a model by its **content digest** in an artifact store ([14.2](../02-data-and-model-versioning/README.md)); the digest also pins exactly which bytes are deployed.

### Release strategies compared

Shadow and canary were described above. **Blue-green** keeps two complete environments, blue serving and green idle. The new version is deployed in full to green and tested there with no user traffic, then the router flips all traffic to green in one step. If something is wrong, flipping back restores the old version at once, because blue is still running. The cost is double capacity while both exist.

| | Shadow | Canary | Blue-green |
| --- | --- | --- | --- |
| Users see the new version | never | a small, growing share | all at once, after pre-testing |
| Risk to users | none | small, bounded by the share | whatever the pre-test missed, for everyone |
| Extra cost | duplicate compute for the copied traffic | a few extra replicas | a full second environment during the switch |
| Rollback speed | not needed (no user impact) | stop routing to the canary | one switch back |
| What it can detect | disagreement with the old model on real inputs | errors and metric changes on real users | anything a full-environment test shows before traffic moves |

They combine well: blue-green gives instant rollback, a canary limits the damage of a change you could not fully test, and a shadow run collects evidence before either.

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

### Step 8: score a project on the hierarchy

`hierarchy_report` takes a yes/no checklist (the items are listed in `LEVELS` in `src/devops_hierarchy.py`; any item you leave out counts as "no"), scores each level, names the lowest level that is not complete, and flags higher levels that already have items done while a lower one is incomplete. Two fixed checklists show the difference between a team that is early and one that has skipped ahead:

```python
import sys
sys.path.append("../06-model-serving/src")        # chapter 14.6's server, used in Step 10
from devops_hierarchy import LEVELS, hierarchy_report

early = ["code_in_version_control", "tests_run_on_every_change", "one_command_setup"]
skipped_ahead = [item for _, items in LEVELS[:2] for item in items] + ["retraining_has_triggers"]
for name, done in [("early", early), ("skipped ahead", skipped_ahead)]:
    r = hierarchy_report({item: True for item in done})
    print(name)
    print("  scores:", {k: round(v, 2) for k, v in r["scores"].items()})
    print("  lowest incomplete level:", r["lowest_incomplete"], "| missing:", r["missing"])
    print("  built on an incomplete level:", r["built_on_sand"])
```

```text
early
  scores: {'devops': 0.6, 'data_flow': 0.0, 'platform': 0.0, 'mlops': 0.0}
  lowest incomplete level: devops | missing: ['deploys_are_scripted', 'infrastructure_as_code']
  built on an incomplete level: []
skipped ahead
  scores: {'devops': 1.0, 'data_flow': 1.0, 'platform': 0.0, 'mlops': 0.25}
  lowest incomplete level: platform | missing: ['training_launches_from_code', 'models_live_in_a_registry', 'pipeline_runs_without_a_human']
  built on an incomplete level: ['mlops']
```

The first team should script its deploys and describe its infrastructure as code before anything else. The second has automated data and even a retraining trigger, but its platform level is empty, so the trigger has nothing reliable to launch: the report names `platform` as the next piece of work and `mlops` as the level resting on a gap. The score is a conversation starter, not a measure of quality; change the items to fit your own organisation.

### Step 9: infrastructure as code, plan and apply

The desired state is a YAML document of named resources. The model is referenced by the digest of its bytes, and the "cloud" is a dict. `parse_desired` checks that every reference points at something and that the digest exists in the store; `plan` returns the actions; `apply` executes them.

```python
from iac_plan import apply, content_digest, parse_desired, plan

model_bytes = b"pretend these are the weights of churn model v1"
store = {content_digest(model_bytes): model_bytes}          # stands in for the content store of 14.2

desired_yaml = f"""
resources:
  - name: churn-endpoint
    type: endpoint
    model: churn-model
    instance_type: small
    replicas: 2
    autoscale: {{min: 2, max: 6}}
  - name: churn-model
    type: model
    digest: {content_digest(model_bytes)}
"""
desired = parse_desired(desired_yaml, store)
cloud = {}                                                   # nothing exists yet

print("first plan:")
actions = plan(desired, cloud)
for a in actions:
    print(" ", a)
print("applied", apply(actions, desired, cloud), "changes")
print("second plan:", plan(desired, cloud), "| applied", apply(plan(desired, cloud), desired, cloud), "changes")

cloud["churn-endpoint"]["replicas"] = 5                      # a person edits the endpoint by hand
print("after a manual change:")
for a in plan(desired, cloud):
    print(" ", a)
```

```text
first plan:
  + create churn-model (digest='sha256:bfbd1e10fcfc...', type='model')
  + create churn-endpoint (autoscale={'min': 2, 'max': 6}, instance_type='small', model='churn-model', replicas=2, type='endpoint')
applied 2 changes
second plan: [] | applied 0 changes
after a manual change:
  ~ update churn-endpoint (replicas: 5 -> 2)
```

The endpoint is listed first in the YAML but created second: the plan orders resources so that what a resource refers to exists before it. The second plan is empty and applying it does nothing, which is idempotence (a test asserts it). The manual change to `replicas` appears as drift in the next plan, which proposes setting it back to what the file says; a reviewer decides whether the file or the cloud is right. The same plan would also delete resources that are in the cloud but not in the file, in reverse dependency order. Terraform, Pulumi and CloudFormation do this at scale, with providers that know each cloud's resources; their commands are shown in [Use it](#use-it).

### Step 10: blue-green switching, a contract test and a smoke test

First the router. Two environments hold versions of a service; a switch is refused unless the idle one is completely deployed, so no request can reach a half-deployed version, and `rollback` flips back:

```python
from bluegreen_deploy import Router

router = Router(lambda request: {"score": 0.40}, "v1")
print(router.handle({}))
router.envs["green"].begin_deploy("v2")                       # green is being deployed
try:
    router.switch()
except RuntimeError as e:
    print("switch refused:", e)
print("still served by:", router.handle({})["served_by"])
router.envs["green"].finish_deploy(lambda request: {"score": 0.42})
router.switch()
print("after switch:", router.handle({}))
router.rollback()
print("after rollback:", router.handle({}))
```

```text
{'score': 0.4, 'served_by': 'v1'}
switch refused: green is deploying, not ready
still served by: v1
after switch: {'score': 0.42, 'served_by': 'v2'}
after rollback: {'score': 0.4, 'served_by': 'v1'}
```

Now the tests that decide whether to switch. A **contract test** checks the shape of a response, not just its values. Suppose a new version of a churn classifier starts returning the strings "true" and "false" instead of JSON booleans (a serializer change, say). An accuracy check that compares answers as text, which is easy to write when expected labels are read from a CSV file, passes. A JSON Schema, checked here with the `jsonschema` library, does not. The **smoke test** sends one known request through the whole stack of a live service, using the 14.6 server started in this process, and reports every layer, so you see where it first breaks: HTTP status, content type, JSON parsing, schema, then the known answer:

```python
import numpy as np
from serving import ModelServer
from bluegreen_deploy import contract_errors, smoke_test

schema = {"type": "object", "required": ["predictions"],
          "properties": {"predictions": {"type": "array", "items": {"type": "boolean"}}}}
body, expected = {"instances": [[0.9], [0.1]]}, {"predictions": [True, False]}
labels = [True, False]

v1 = ModelServer(lambda X: X[:, 0] > 0.5, 1, {"version": "v1"}).start()
v2 = ModelServer(lambda X: np.where(X[:, 0] > 0.5, "true", "false"), 1, {"version": "v2"}).start()
for name, server in [("v1", v1), ("v2", v2)]:
    rows = smoke_test(server.url, body, expected, schema)
    print(name, "->", "PASS" if all(ok for _, ok, _ in rows) else "FAIL")
    for check, ok, detail in rows:
        print("   ", "ok  " if ok else "FAIL", check + (" | " + detail if detail and not ok else ""))
v2_preds = [str(p) for p in np.where(np.array([0.9, 0.1]) > 0.5, "true", "false")]
print("text-based accuracy check on v2:", np.mean([p.lower() == str(y).lower() for p, y in zip(v2_preds, labels)]))
v1.stop()
v2.stop()
```

```text
v1 -> PASS
    ok   status is 200
    ok   content type is JSON
    ok   body parses as JSON
    ok   body matches the schema
    ok   known input gives known output
v2 -> FAIL
    ok   status is 200
    ok   content type is JSON
    ok   body parses as JSON
    FAIL body matches the schema | predictions/0: 'true' is not of type 'boolean'; predictions/1: 'false' is not of type 'boolean'
    FAIL known input gives known output | got {'predictions': ['true', 'false']}
text-based accuracy check on v2: 1.0
```

The text comparison reports perfect accuracy for v2 while every real client that expects a JSON boolean would break. A model server's first duty is its contract. In CI the same smoke test runs against a staging copy before the switch, and a few lines of workflow YAML can repeat the test suite on several Python versions (`strategy: matrix: python-version: ["3.12", "3.13"]` under a job).

### Step 11: a test suite that tells you what broke

A red CI run that says only "accuracy 0.74 < 0.76" starts an investigation. A run that says "`missing_values` raised an error; every other dataset passed" ends one. [Treveil et al. (2020)](#references), chapter 6, describe test suites built for that: a fixed reference set, one small dataset per oddity, and recent production data. The code is in [`src/ml_test_suite.py`](src/ml_test_suite.py).

**Four words that get mixed up.** The same chapter separates four steps of getting a change to users. **Integration** merges the change into the shared code line and runs the automatic tests. **Delivery** means the build is always in a state that could be released, with an artifact that passed every check. **Deployment** puts a version on the infrastructure. **Release** routes user traffic to it. Deployment is not release: a version can be deployed with no traffic (blue-green's idle side, a shadow, a canary at 0%). **Continuous delivery** keeps every build releasable and leaves the release to a person; **continuous deployment** releases every passing build automatically. Which one fits is a business choice (regulated or risky systems often want a human decision), not a technical one. Two cautions from the same chapter: a canary restricted to one region can hide a failure that only appears in another region (different data, languages or traffic mix), and portable model formats such as PMML, PFA or ONNX ([14.7](../07-edge-deployment/README.md)) support a limited set of model types and can behave slightly differently from the original, so check a converted model against the original on the same inputs.

**Named datasets.** The model is a churn predictor on invented customer records (income, tenure, age, plan). The suite has five cases. `base_case` is a fixed, representative set with a **loose** bound: if it fails, the code or the pipeline is broken, not slightly worse. Three cases isolate one oddity each, in 10% of the rows: a missing income, a unit bug that multiplies income by 100, a plan the model has never seen. `recent_window` is last month's labelled production data. We run the suite on three versions of the pipeline.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml_test_suite import (Case, failing_datasets, latency_check, max_output_change, prediction_churn,
                           run_suite, single_row_ms)

NUM = ["income", "tenure", "age"]

def customers(n, rng, recent=False):
    plan = rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.35, 0.15])
    income, tenure, age = rng.lognormal(10.5, 0.4, n), rng.exponential(24, n), rng.normal(42, 11, n)
    z = (-0.2 + 1.4 * (plan == "basic") - 1.4 * (plan == "pro") + (0.05 if recent else -0.05) * (tenure - 24)
         + 0.75 * (np.log(income) - 10.5) / 0.4 + 0.03 * (age - 42))
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"income": income, "tenure": tenure, "age": age, "plan": plan}), y

def churn_pipeline(imputer=True, strict_encoder=False):
    num = make_pipeline(*([SimpleImputer(strategy="median")] if imputer else []), StandardScaler())
    enc = OneHotEncoder(handle_unknown="error" if strict_encoder else "ignore")
    return make_pipeline(ColumnTransformer([("num", num, NUM), ("cat", enc, ["plan"])]), LogisticRegression(max_iter=1000))

def damaged(X, fn):
    X = X.copy()
    fn(X, np.random.default_rng(7).random(len(X)) < 0.10)
    return X

def set_missing(X, rows):
    v = X[NUM].to_numpy().copy(); v[rows, 0] = np.nan; X[NUM] = v
def scale_income(X, rows): X.loc[rows, "income"] *= 100
def new_plan(X, rows): X.loc[rows, "plan"] = "platinum"

suite_rng = np.random.default_rng(0)
X_tr_c, y_tr_c = customers(4000, suite_rng)
X_te_c, y_te_c = customers(1000, suite_rng)
X_rec_c, y_rec_c = customers(600, suite_rng, recent=True)
cases = [Case("base_case", X_te_c, y_te_c, 0.60),
         Case("missing_values", damaged(X_te_c, set_missing), y_te_c, 0.70),
         Case("extreme_values", damaged(X_te_c, scale_income), y_te_c, 0.70),
         Case("unseen_category", damaged(X_te_c, new_plan), y_te_c, 0.70),
         Case("recent_window", X_rec_c, y_rec_c, 0.70)]

for name, pipe in [("robust pipeline", churn_pipeline()), ("no imputer", churn_pipeline(imputer=False)),
                   ("strict encoder", churn_pipeline(strict_encoder=True))]:
    report = run_suite(pipe.fit(X_tr_c, y_tr_c).predict, cases)
    print(f"{name:<16}", {r["dataset"]: (r["status"] if r["accuracy"] is None else f"{r['status']} {r['accuracy']}") for r in report})
    print(f"{'':<16} failing datasets: {failing_datasets(report)}")
```

Expected output:

```text
robust pipeline  {'base_case': 'pass 0.762', 'missing_values': 'pass 0.755', 'extreme_values': 'pass 0.742', 'unseen_category': 'pass 0.752', 'recent_window': 'FAIL 0.585'}
                 failing datasets: ['recent_window']
no imputer       {'base_case': 'pass 0.762', 'missing_values': 'ERROR', 'extreme_values': 'pass 0.742', 'unseen_category': 'pass 0.752', 'recent_window': 'FAIL 0.585'}
                 failing datasets: ['missing_values', 'recent_window']
strict encoder   {'base_case': 'pass 0.762', 'missing_values': 'pass 0.755', 'extreme_values': 'pass 0.742', 'unseen_category': 'ERROR', 'recent_window': 'FAIL 0.585'}
                 failing datasets: ['unseen_category', 'recent_window']
```

Read it as a diagnosis. The robust pipeline fails only `recent_window`: last month's data behave differently from the training data (here the sign of the tenure effect flipped), which is a drift problem for [14.8](../08-monitoring-and-drift/README.md), not a bug. The pipeline with no imputer raises an error on `missing_values` while everything else passes: the fix is in preprocessing. The one with a strict encoder raises on `unseen_category`. If `base_case` itself failed, you would look for a broken artifact or a changed feature before anything subtle. Naming the failing dataset and keeping the base case loose are what make the report useful. Give the oddity sets telling names, add a new one every time production teaches you a new failure, and run the suite on a recent production window regularly, not only at release.

**Computational assertions.** Next to the statistical bound, assert the cost: the mean latency of single-row scoring below a limit, and no more than a set share of calls above a higher one (a percentile rule: "at most 5% above 5 ms" says that p95 is at most 5 ms). Timings vary between machines and runs, so give them generous bounds, and treat a failure as a prompt to look rather than proof ([14.6](../06-model-serving/README.md) has percentiles in detail).

```python
rows = [X_te_c.iloc[[i]] for i in range(200)]
r = latency_check(churn_pipeline().fit(X_tr_c, y_tr_c).predict, rows, mean_bound_ms=20.0, tail_bound_ms=50.0, max_tail_share=0.05)
print(f"share of calls above 50 ms {r['tail_share']:.1%}, within bounds: {r['ok']}")   # r also holds mean_ms and p95_ms
```

Expected output (the measured `mean_ms` and `p95_ms` in `r` vary from run to run; `within bounds` should stay True on an ordinary machine):

```text
share of calls above 50 ms 0.0%, within bounds: True
```

**Stability tests.** Two properties are cheap to test and often missed. First, a **perturbation test**: add a tiny relative noise to each numeric input and bound the largest change of the output. A decision tree jumps by 1.0 at a split, a linear model changes by an amount bounded by its coefficients. Second, **prediction churn**: retrain on two bootstrap resamples of the same training data and count the share of test rows whose predicted class flips ([Fard et al. 2016](#references) call this prediction churn and study how to reduce it). Accuracy can be identical while a fifth of individual decisions change, which matters if a customer is told no today and yes tomorrow, or if the model feeds a downstream system tuned to the old answers. The cost side matters too: a forest scores one row more slowly than a tree.

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

Xs, ys = make_classification(4000, n_features=20, n_informative=6, n_redundant=4, flip_y=0.08, class_sep=0.9, random_state=0)
Xs_tr, ys_tr, Xs_te, ys_te = Xs[:2500], ys[:2500], Xs[2500:], ys[2500:]
makers = {"decision tree": lambda: DecisionTreeClassifier(random_state=0),
          "random forest": lambda: RandomForestClassifier(60, random_state=0),
          "gradient boosting": lambda: GradientBoostingClassifier(random_state=0),
          "logistic regression": lambda: LogisticRegression(max_iter=1000)}
print("model                accuracy  churn  largest output change at 0.1% noise   time per row")
churn_by_model = {}
for name, make in makers.items():
    fitted = make().fit(Xs_tr, ys_tr)
    churn_by_model[name] = prediction_churn(make, Xs_tr, ys_tr, Xs_te, n_pairs=6)
    slow = single_row_ms(fitted, Xs_te) >= 1
    print(f"{name:<20} {fitted.score(Xs_te, ys_te):8.3f}  {churn_by_model[name]:5.3f}  "
          f"{max_output_change(fitted.predict_proba, Xs_te, 0.001):>34.4f}   {'over 1 ms' if slow else 'under 1 ms':>10}")
```

Expected output (the last column depends on the machine; the forest is the slow one on an ordinary laptop):

```text
model                accuracy  churn  largest output change at 0.1% noise   time per row
decision tree           0.799  0.229                              1.0000   under 1 ms
random forest           0.856  0.052                              0.0500    over 1 ms
gradient boosting       0.843  0.065                              0.2622   under 1 ms
logistic regression     0.799  0.036                              0.0014   under 1 ms
```

The single decision tree changes a fifth of its decisions between two training samples and flips a probability from 0 to 1 under a 0.1% perturbation; the logistic regression changes under 4% and moves its probability by under 0.002. The forest and boosting sit between, and the forest is the only one that needs over a millisecond to score one row here. A CI rule can enforce both: "churn against the production model's predictions on the golden set at most 5%" and "largest change under 0.1% noise at most 0.05", chosen from what the business can tolerate. Neither test says the model is wrong. Together they say how much a release will move the decisions people already see.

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
| `plan`, `apply`, drift | Terraform (`terraform plan`, `terraform apply`), Pulumi (`pulumi up`), AWS CloudFormation change sets; Kubernetes manifests applied declaratively |
| `Router.switch`, `rollback` | load-balancer or DNS target switching, Kubernetes services pointing at one of two deployments, cloud "deployment slots" |
| `contract_errors` | JSON Schema or OpenAPI validation in tests, `jsonschema`, Pydantic models |
| `run_suite` with named `Case`s | pytest parametrised over named datasets, Great Expectations suites, ML-specific test libraries such as Deepchecks |
| `prediction_churn`, `max_output_change` | custom CI checks comparing a candidate with the production model on a golden set |

None of these is installed in this book's environment, so the code above is the executable version of the idea; check each tool's documentation for its exact configuration. Within the standard tools, the closest drop-in for the cache is `joblib.Memory`, which also hashes arguments and stores results on disk; `pytest` is the runner for every test in this chapter (see the `tests/` folder).

## Common mistakes

- **A cache key that misses an input.** A task that reads a file, the clock or an environment variable not named in its inputs will be served stale results. Make every input explicit and put code and parameters in the key.
- **Caching a non-deterministic task.** The cache then freezes one random outcome and hides the variance. Seed everything ([14.1](../01-reproducibility/README.md)).
- **Gating on overall accuracy only.** A gain of one point can hide a ten-point loss on a minority slice. Gate on important slices as well, and on an interval, not a point estimate.
- **Testing on the data the gate was tuned on.** If you adjust the thresholds until the candidate passes, the test set is no longer an honest estimate. Keep a final untouched set, or freeze the gate before looking.
- **Auto-promoting the newest model.** Retraining on drifted data can give a worse model. CT should produce a candidate; gates and a staged release decide.
- **Clicking infrastructure into existence.** A console change leaves no review, no history and no way to rebuild; describe it as code, and treat a plan that shows unexpected drift as a finding, not noise.
- **Switching to green without testing green.** Blue-green only gives instant rollback if the idle environment was exercised (smoke and contract tests) before traffic moved, and if the database or other shared state is compatible with both versions.
- **A contract that nobody tests.** A response that returns `"false"` instead of `false` passes any check that compares text. Validate the schema as well as the values.
- **A suite that only says "failed".** One accuracy number on one test set gives no clue where to look. Keep a loose base case plus one named dataset per oddity, and let an exception count as a failure of that dataset, not a crash of the run.
- **Judging a retrain by accuracy alone.** Two models with the same accuracy can disagree on a fifth of the individual decisions. Measure churn against the production model before release.
- **A workflow nobody runs locally.** If the only way to run a check is to push and wait, people stop fixing failures properly. Make `run_pipeline.py` and `gate.py` work on a laptop with the same command as in CI.

## Summary

- A pipeline is a DAG of tasks with explicit inputs and outputs; a topological order (Kahn) runs it and levels show the parallelism.
- Key the cache on code, parameters and the digests of inputs: changes re-run only what they affect, and unchanged outputs stop propagation (early cutoff). Missing inputs in the key cause stale hits.
- ML CI tests code, data and model: unit tests, data validation, behavioural tests, an overfit-20-rows sanity check, and quality gates against a baseline, overall and per slice, with an interval on the gain.
- Continuous training is a trigger (schedule, new labelled data, drift, live metric drop) that produces a candidate; gates and staged release decide whether it ships.
- Release gradually: shadow first, then a deterministic canary with an automatic rollback rule.
- Maturity: manual, automated training pipeline, automated CI/CD of the pipeline itself.
- MLOps is DevOps practice applied to data and models too; the hierarchy of needs (DevOps foundation, automated data flow, platform automation, MLOps) says a higher level cannot work without the ones below it.
- Infrastructure as code declares the desired state; `plan` shows the ordered changes, `apply` is idempotent, and manual changes show up as drift. Models are referenced by content digest, not committed.
- Blue-green keeps two full environments and switches atomically, with one-step rollback; a contract (schema) test and an end-to-end smoke test decide whether to switch.
- A test suite is a set of named datasets (a loose base case, one per oddity, a recent production window), so a failure names its cause; add latency assertions with generous bounds, a perturbation test and a prediction-churn check.
- Integration, delivery, deployment and release are different steps; continuous delivery versus continuous deployment is a business choice, and a canary in one region says little about another.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Feldman, S. I. (1979). Make: a program for maintaining computer programs. *Software: Practice and Experience*, 9(4), 255-265.
- Mokhov, A., Mitchell, N. and Peyton Jones, S. (2018). Build systems a la carte. *Proceedings of the ACM on Programming Languages* 2 (ICFP), article 79.
- Sculley, D. et al. (2015). Hidden technical debt in machine learning systems. *NeurIPS 2015*.
- Breck, E., Cai, S., Nielsen, E., Salib, M. and Sculley, D. (2017). The ML Test Score: a rubric for ML production readiness and technical debt reduction. *IEEE Big Data 2017*.
- Ribeiro, M. T., Wu, T., Guestrin, C. and Singh, S. (2020). Beyond accuracy: behavioral testing of NLP models with CheckList. *ACL 2020*.
- Google Cloud. MLOps: continuous delivery and automation pipelines in machine learning. https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- GitHub Docs. Workflow syntax for GitHub Actions. https://docs.github.com/actions/using-workflows/workflow-syntax-for-github-actions
- Fowler, M. (2010). BlueGreenDeployment. https://martinfowler.com/bliki/BlueGreenDeployment.html
- HashiCorp. Terraform documentation: the `plan` and `apply` workflow. https://developer.hashicorp.com/terraform
- JSON Schema specification and the `jsonschema` library documentation. https://json-schema.org, https://python-jsonschema.readthedocs.io
- Gift, N. and Deza, A. (2021). *Practical MLOps*. O'Reilly. Chapter 1 (DevOps, the hierarchy of needs, Kaizen), Chapter 4 (infrastructure as code, controlled rollout, testing a deployment), Chapter 5 (KaizenML).
- Treveil, M. et al. (2020). *Introducing MLOps*. O'Reilly. (the model lifecycle and monitoring; the test suite, the delivery and deployment terms and the portable-format cautions of Step 11)
- Fard, M. M., Cormier, Q., Canini, K. and Gupta, M. (2016). Launch and iterate: reducing prediction churn. *NeurIPS 2016*.
