# 14.3 Experiment tracking

> Track: **Deep** · Time: ~80 min · Prerequisites: [14.1 Reproducibility](../01-reproducibility/README.md), [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [3.4 Expectation, variance and covariance](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md)
>
> You will be able to: build a small file-based experiment tracker that records parameters, metrics, artifacts and the environment of every run, compare runs and summarise them over seeds, re-run a recorded run and check that it repeats, and decide when a "best run" is only seed luck.

**Origin.** Computational scientists kept lab notebooks long before machine learning did; the tooling version for research code is Sacred, which logs the configuration, seed and results of each run ([Greff et al. 2017](#references)). MLflow, released as open source in 2018 with components for tracking, packaging projects and packaging models (a model registry was added later), made "log params, metrics and artifacts to a store, browse them in a UI" the standard workflow ([Zaharia et al. 2018](#references)). The need is stated plainly in industry texts: nothing is more frustrating than being unable to re-create the best result because nobody remembers the exact configuration ([Treveil et al. 2020](#references), chapter 4).

## Why this matters

You run 40 trainings over two weeks. The best validation accuracy is in a terminal you closed, and the notebook cell that produced it has since been edited. Which learning rate was it, which seed, which version of the data? A tracker answers that by writing every run to disk the moment it happens, so that "which run was best, and can I get it back?" is a query, not an archaeology project.

A tracker also protects you from a subtler mistake. If you only look at the best run in a table, you pick the luckiest seed, not the best setting. This chapter builds the tracker and then uses it to show exactly that.

## Intuition

A run is a record with five parts:

| Part | Example | Why |
| --- | --- | --- |
| Parameters | `lr=0.5, l2=0.001, epochs=10` | what you chose, fixed before the run |
| Seed | `4` | the randomness you fixed ([14.1](../01-reproducibility/README.md)) |
| Metrics | `val_loss` per epoch | what you measured, possibly many values over time |
| Artifacts | weights, plots, a curve CSV | files the run produced, with their digests |
| Environment | Python and package versions, code version | what is needed to rebuild the setup |

Parameters are inputs, metrics are outputs, and the seed and environment are the context that makes the pair meaningful. Comparing runs is then a table: one row per run, columns for the parameters you varied and the metrics you care about.

```mermaid
flowchart LR
    A[start_run: params, seed, env] --> B[training loop]
    B -->|log_metric each epoch| C[(metrics.jsonl)]
    B -->|log_artifact| D[(artifacts/ + digests)]
    A --> E[(run.json)]
    B --> F[finish: status, end time]
    F --> E
    E --> G[compare, best, aggregate over seeds]
    C --> G
```

## The idea, precisely

**What goes in a record.** Let a run be a tuple (θ, s, M, A, E). θ is the parameter dictionary, s the seed, M the metric history `{name: [(step, value), ...]}`, A the artifacts with SHA-256 digests (the same content-addressing idea as in [14.2](../02-data-and-model-versioning/README.md)), and E the environment. A run is **reproducible** if re-executing the training function on (θ, s, E) gives the same M up to a stated tolerance, which can be zero on one machine ([14.1](../01-reproducibility/README.md)).

**Design rules** that make a tracker trustworthy:

1. *Write early, append often.* Create `run.json` when the run starts and append each metric as one line of JSON. A crash then loses at most the last line, not the whole run.
2. *Write atomically.* Replace `run.json` through a temporary file and `os.replace`, so a reader sees the old or the new file, never half of one.
3. *Parameters are write-once.* Changing a logged parameter would falsify the record, so the tracker refuses.
4. *Claim run ids atomically.* `os.mkdir` either creates the directory or fails, so two processes cannot share an id.
5. *Always close the run.* A context manager marks the status `FINISHED` or `FAILED` (with the error) even when the code raises, and never hides the exception.

**Summarising a metric.** A metric logged over steps needs a rule to become one number per run. Common choices are the last value, the minimum (best validation loss) or the maximum (best accuracy). Choose before you look, and record which; picking the best step by looking at the test set leaks the test set.

**Seeds and the best run.** Let X be the metric of a configuration under a random seed; different seeds give different draws. If you train n configurations and keep the best single run, you keep the minimum of the draws, which is biased low (optimistic): for n independent draws with standard deviation σ the expected minimum lies about σ·c_n below the mean (c_n ≈ 1.16 for n = 5 and 1.54 for n = 10 under a normal model), so the more runs you try, the more optimistic the best one ([Henderson et al. 2018](#references) show how large seed effects are in deep reinforcement learning). The honest summary of a configuration is the mean and the sample standard deviation over several seeds,

```text
mean = (1/k) Σ xᵢ        std = sqrt( Σ (xᵢ − mean)² / (k − 1) )
```

where k is the number of seeds, and you compare configurations by those, as in [14.1](../01-reproducibility/README.md).

## Build it

The tracker is in [`src/runtracker.py`](src/runtracker.py) and a small seeded trainer is in [`src/tracked_training.py`](src/tracked_training.py). The trainer is multinomial logistic regression with minibatch SGD and an L2 penalty on scikit-learn's digits dataset. All that matters here is that it takes `(params, seed)` and is fully determined by them.

### Step 1: log one run

We use a fake clock so the timestamps in this README do not change between runs. In real use the default is `time.time`.

```python
import tempfile
from pathlib import Path

from runtracker import RunRecord, Tracker
from tracked_training import train_softmax


class FakeClock:
    """Returns 1000.0, 1001.0, ... so the printed output is stable."""
    def __init__(self):
        self.t = 999.0

    def __call__(self):
        self.t += 1.0
        return self.t


root = Path(tempfile.mkdtemp())
tracker = Tracker(root / "runs", clock=FakeClock())

params = {"lr": 0.5, "l2": 0.001, "epochs": 10, "batch_size": 32}
with tracker.start_run("digits", params, seed=0, tags={"note": "first try"}) as run:
    metrics = train_softmax(params, 0, run)
    curve = RunRecord(run.path).metric_history("train_loss")
    run.log_artifact("curve.csv", "epoch,train_loss\n" + "\n".join(f"{s},{v:.6f}" for s, v in curve))

print(run.run_id, sorted(p.name for p in run.path.iterdir()))
print({k: round(v, 4) for k, v in metrics.items()})
```

Expected output:

```text
run-0001 ['artifacts', 'metrics.jsonl', 'run.json']
{'train_loss': 0.2087, 'val_loss': 0.2394, 'val_acc': 0.9533}
```

Everything is plain files. The parameters, seed, tags, status and times live in `run.json`; each metric value is one line of `metrics.jsonl`:

```python
rec = tracker.load("digits", run.run_id)
print(rec.status, rec.seed, rec.params)
print((rec.path / "metrics.jsonl").read_text().splitlines()[0])
print(rec.record["artifacts"]["curve.csv"]["bytes"], "bytes in curve.csv; corrupted:", rec.verify_artifacts())
```

Expected output:

```text
FINISHED 0 {'batch_size': 32, 'epochs': 10, 'l2': 0.001, 'lr': 0.5}
{"name": "train_loss", "value": 1.0015318029914857, "step": 0, "time": 1001.0}
126 bytes in curve.csv; corrupted: []
```

`verify_artifacts` recomputes each artifact's SHA-256 and compares it with the digest stored at logging time, the same integrity check as the content store in [14.2](../02-data-and-model-versioning/README.md).

### Step 2: a sweep over parameters and seeds

Three learning rates, five seeds each. That is 15 runs, each a fraction of a second.

```python
base = {"l2": 0.001, "epochs": 10, "batch_size": 32}
for lr in (0.05, 0.5, 2.0):
    for seed in range(5):
        p = dict(base, lr=lr)
        with tracker.start_run("sweep", p, seed=seed) as run:
            train_softmax(p, seed, run)

runs = tracker.runs("sweep")
print(len(runs), "finished runs")
```

Expected output:

```text
15 finished runs
```

### Step 3: compare, then be suspicious

`compare` builds one row per run. Sort by validation loss and look at the top of the table and the bottom.

```python
from runtracker import best_run, compare, format_table

rows = compare(runs, ["val_loss", "val_acc"], ["lr"], sort_by="val_loss")
print(format_table(rows[:4]))
print("...")
print(format_table(rows[-2:]))
best = best_run(runs, "val_loss")
print("best single run:", best.run_id, "lr =", best.params["lr"], "seed =", best.seed)
```

Expected output:

```text
     run      lr  val_loss  val_acc
run-0015  2.0000    0.1846   0.9667
run-0011  2.0000    0.1924   0.9511
run-0014  2.0000    0.2129   0.9511
run-0010  0.5000    0.2334   0.9533
...
     run      lr  val_loss  val_acc
run-0003  0.0500    0.7254   0.9156
run-0012  2.0000    1.2585   0.5867
best single run: run-0015 lr = 2.0 seed = 4
```

The best run has lr = 2.0. The worst of the 15 also has lr = 2.0. Same parameters, different seed, a validation loss more than six times larger. A table of single runs cannot tell you which of those two facts to believe. Group the runs by their parameters, ignoring the seed, and summarise each group:

```python
from runtracker import aggregate_over_seeds

for a in sorted(aggregate_over_seeds(runs, "val_loss"), key=lambda a: a["params"]["lr"]):
    print(f"lr={a['params']['lr']:<5} n={a['n']}  val_loss mean={a['mean']:.4f}  std={a['std']:.4f}")
```

Expected output:

```text
lr=0.05  n=5  val_loss mean=0.7245  std=0.0013
lr=0.5   n=5  val_loss mean=0.2486  std=0.0138
lr=2.0   n=5  val_loss mean=0.4216  std=0.4687
```

With lr = 0.05 the model is simply too slow to converge in 10 epochs (mean 0.7245). With lr = 0.5 it is both good and stable (mean 0.2486, std 0.014). With lr = 2.0 the step is large enough that some seeds blow up (the worst run has validation loss 1.2585 and accuracy 0.5867): the mean is 0.4216 and the standard deviation 0.4687 is larger than the mean. The "best run" of the whole sweep was a lucky seed of an unstable setting. If you shipped lr = 2.0 because of the top row, you would be accepting a setting that diverged in 1 of 5 seeds; whether that is acceptable depends on the cost of a blow-up, which the mean and spread show and the top row hides. Comparing means over seeds, as in [14.1](../01-reproducibility/README.md), is the cure, and the tracker makes it a three-line query.

### Step 4: reproduce a recorded run

A run is only worth keeping if you can get it back. `reproduce` reads the parameters and seed from the record, calls the training function again and compares the metrics with what was logged. On one machine the comparison is exact.

```python
from runtracker import reproduce

for name, (old, new, ok) in reproduce(best, train_softmax, ["val_loss", "val_acc"]).items():
    print(f"{name}: recorded {old:.6f}  rerun {new:.6f}  identical={ok}")
```

Expected output:

```text
val_loss: recorded 0.184637  rerun 0.184637  identical=True
val_acc: recorded 0.966667  rerun 0.966667  identical=True
```

Across machines or library versions you would pass `tol=1e-6` or so, because the last bits of a float sum depend on the BLAS library ([14.1](../01-reproducibility/README.md)).

### Step 5: environment capture and mismatches

Each run stores `capture_env()`: Python and package versions, the platform, selected environment variables and an optional code version. To see what changed between two setups, diff the two records:

```python
from runtracker import capture_env, env_mismatches

here = best.env
other = {**here, "python": "3.11.4", "packages": {**here["packages"], "numpy": "1.26.4"}}
for key, (mine, theirs) in env_mismatches(here, other).items():
    print(f"{key}: differs (the other setup has {theirs})")
print("same environment as itself:", env_mismatches(here, capture_env()) == {})
```

Expected output:

```text
packages.numpy: differs (the other setup has 1.26.4)
python: differs (the other setup has 3.11.4)
same environment as itself: True
```

The record also has a `code_version` field. Fill it with the git commit of the code that ran (`git rev-parse HEAD`) plus a flag if the working tree was dirty; if a run used uncommitted changes, the commit alone does not identify the code, so also store a hash of the changed files (`hash_files` in the module does that for a list of source files).

### Step 6: failed runs are data too

An exception must not leave a run marked as running forever. The context manager closes the run as `FAILED`, stores the error text and lets the exception continue.

```python
try:
    with tracker.start_run("sweep", {"lr": -1.0}, seed=0) as bad:
        raise ValueError("learning rate must be positive")
except ValueError as e:
    print("raised:", e)

failed = tracker.runs("sweep", status=None)[-1]
print(failed.run_id, failed.status, "|", failed.record["error"])
print("finished runs still:", len(tracker.runs("sweep")))
```

Expected output:

```text
raised: learning rate must be positive
run-0016 FAILED | ValueError: learning rate must be positive
finished runs still: 15
```

Failed runs are hidden from `runs()` by default, so comparison tables only contain finished ones, but they stay on disk: a run that crashed at epoch 3 with an out-of-memory error is exactly the sort of fact you want to find later.

## Use it

MLflow Tracking has the same concepts under different names: an *experiment* holds *runs*, a run has *params*, *metrics* with steps, *artifacts* and *tags*. It is not installed here, so this block is not executed; it shows the same Step 1 and Step 3 in MLflow's API (as of its 2.x and 3.x releases; check the current documentation).

```python
# no-run
import mlflow

mlflow.set_tracking_uri("file:./mlruns")      # or a tracking server URL
mlflow.set_experiment("digits")

with mlflow.start_run(run_name="first try") as run:
    mlflow.log_params({"lr": 0.5, "l2": 0.001, "epochs": 10, "batch_size": 32})
    for epoch, loss in enumerate(train_losses):
        mlflow.log_metric("train_loss", loss, step=epoch)
    mlflow.log_metric("val_acc", 0.9533)
    mlflow.log_artifact("curve.csv")
    mlflow.set_tag("note", "first try")

# Compare: a table of runs as a pandas DataFrame, sorted by a metric.
runs = mlflow.search_runs(experiment_names=["digits"], order_by=["metrics.val_loss ASC"])
```

What a real tool adds beyond this chapter's 200 lines: a web UI with plots, a database backend and a remote artifact store so a team shares one view, automatic logging for common libraries, system metrics, and links from a run to a registered model ([14.2](../02-data-and-model-versioning/README.md)). What it does not add: the discipline of seeds, fixed splits and several seeds per configuration. A tracker records whatever you give it; it cannot make a single lucky run trustworthy.

Hosted trackers exist as well; they differ in features and pricing, which change often, so pick by what your team needs rather than by a ranking printed in a book.

## Common mistakes

- **Logging only the final metric.** A curve shows divergence, overfitting and where to stop. Log per-step values; summarise afterwards.
- **Picking the best of many single runs.** The minimum of many noisy draws is optimistic. Compare means and standard deviations over seeds and report the spread.
- **Choosing the best step on the test set.** Select epochs and parameters on validation data and look at the test set once at the end, otherwise the test metric is no longer an honest estimate.
- **Editable records.** If parameters can be changed after the fact, the table can disagree with what actually ran. Make parameters write-once and artifacts digest-checked.
- **Forgetting what was not a parameter.** A value read from an environment variable, a global constant or a data version that never reaches the tracker is invisible. Log the seed, the data digest ([14.2](../02-data-and-model-versioning/README.md)) and the code version with every run.

## Summary

- A run record holds parameters, seed, metric history, artifacts with digests and the environment; the tracker writes it as the run happens, not at the end.
- Append metrics line by line, replace `run.json` atomically, claim run ids with `mkdir`, make parameters write-once and always close the run with a status.
- The best single run of a sweep is biased towards luck; group runs by parameters, ignore the seed, and compare mean and sample standard deviation over seeds.
- Reproducing a run means re-running the training function on the recorded parameters and seed and comparing metrics: exactly on one machine, to a tolerance across machines.
- Store environment and code version with every run; diff two environment records to explain a result that no longer repeats. A tool such as MLflow adds a UI, shared storage and integrations, not trustworthy experiments by itself ([Gift and Deza 2021](#references) discuss the same operational side).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Zaharia, M., Chen, A., Davidson, A., et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin*, 41(4), 39-45.
- Greff, K., Klein, A., Chovanec, M., Hutter, F., Schmidhuber, J. (2017). The Sacred infrastructure for computational research. *Proceedings of the 16th Python in Science Conference (SciPy 2017)*, 49-56.
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., Meger, D. (2018). Deep reinforcement learning that matters. *AAAI 2018*. https://arxiv.org/abs/1709.06560
- Treveil, M., et al. (2020). *Introducing MLOps*, O'Reilly. Chapter 4, "Developing Models" (the sections on experimentation and on version management and reproducibility).
- Gift, N., Deza, A. (2021). *Practical MLOps*, O'Reilly.
- MLflow documentation, "MLflow Tracking". https://mlflow.org/docs/latest/tracking.html
