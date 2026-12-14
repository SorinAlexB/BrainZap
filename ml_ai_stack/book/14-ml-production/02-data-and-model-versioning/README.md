# 14.2 Data and model versioning

> Track: **Core** · Time: ~80 min · Prerequisites: [14.1 Reproducibility](../01-reproducibility/README.md), [1.10 Software engineering for ML](../../01-cs-foundations/10-software-engineering-for-ml/README.md)
>
> You will be able to: give every dataset and model a version that is derived from its content, keep large files out of git while committing a small pointer to them, tell exactly which files changed between two dataset versions, restore any old version and detect corruption, and run a model registry that records lineage and moves versions through Staging, Production and back.

**Origin.** Naming data by a hash of its content is the idea behind Git, which Linus Torvalds wrote in 2005 to store every file and directory as an object named by its SHA-1 digest ([Chacon and Straub 2014](#references), chapter 10). The trick of hashing a directory from the hashes of its children goes back to Merkle's hash trees ([Merkle 1987](#references)). DVC (Data Version Control, first released in 2017) applied the same design to datasets and models too large for git, and MLflow ([Zaharia et al. 2018](#references)) added a model registry in 2019 (MLflow 1.4) that popularised the "registered model with stages" workflow ([MLflow documentation](#references)).

## Why this matters

A fraud model starts flagging twice as many transactions as last week. To debug it you need answers to three questions: which model is in production, which data was it trained on, and what changed in that data since the previous model? If the training set lives in a folder called `data/final_v2_fixed/` that someone overwrote in March, there is no answer. Git cannot help directly: it is built for many small text files, and a 20 GB Parquet dataset either bloats the repository forever or is left out of it. Chapter [14.1](../01-reproducibility/README.md) made a run repeatable *given the same inputs*; this chapter makes sure you still have the inputs, can name them precisely, and know which model came from which.

## Intuition

Imagine a library where every book's shelf number is computed from the text of the book. Two identical copies get the same number, so the library keeps only one. Change a comma and the number changes, so the old edition is still there under its old number. And if you hand someone a shelf number, they can check the book they get back by recomputing the number from its text.

That is **content addressing**. A dataset version is not "v2" or "final": it is the hash of its bytes. The workflow has three pieces:

```mermaid
flowchart LR
  W[Working copy: data/train/ 20 GB] -- track --> S[(Content store: objects named by digest)]
  W -- track --> P[data/train.ptr.json: 200 bytes]
  P -- commit --> G[Git repository]
  S -- push / pull --> R[(Remote: S3, GCS, NFS)]
  P -- checkout --> W
```

- The **content store** (DVC calls it the cache) holds each distinct file once, under its digest.
- The **pointer file** is a few hundred bytes of JSON holding the digest. It goes into git next to the code, so a git commit pins code *and* data together.
- The **remote** is the same store on shared storage, so a teammate can pull the bytes that a pointer names.

Models are versioned the same way, plus one more layer. A **model registry** keeps, for each model name, a list of immutable versions (artifact digest, training lineage, metrics) and a few movable labels, the **stages**, that say which version is in Staging and which in Production. Deploying means moving a label, and rolling back means moving it back.

## The idea, precisely

**Digest.** A cryptographic hash function h maps any byte string to a fixed-size digest (256 bits for SHA-256) such that, in practice, nobody can find two inputs with the same digest. The content address of a file with bytes x is h(x), written as 64 hex characters.

**How safe is "no collisions"?** If n distinct objects get uniformly random b-bit digests, the birthday bound gives

```text
P(some two objects share a digest) ≤ n(n − 1) / 2^(b+1) < n² / 2^(b+1)
```

For a trillion files (n = 10¹²) and SHA-256 (b = 256) that is below 10²⁴ / 2²⁵⁷ ≈ 4·10⁻⁵⁴. Accidental collisions are not a practical concern; the real concern is deliberate ones for broken hash functions. SHA-1 collisions were demonstrated in 2017 ([Stevens et al. 2017](#references)), which is why new systems prefer SHA-256. MD5, which DVC uses by default as a fast checksum, is also broken against deliberate attacks, so it detects accidents, not tampering.

**Manifest and tree digest.** A directory D is described by its **manifest**: the map from each relative path to the digest of that file. Serialise the manifest canonically (sorted keys, fixed separators) and hash it to get the **tree digest**:

```text
tree(D) = h( canonical_json({ path: h(file) for every file in D }) )
```

It changes if any file is added, removed, renamed or edited, and it does not depend on the order in which the operating system lists the files. Because files are stored by their own digests, two dataset versions that share 9,999 of 10,000 files share 9,999 stored objects: storage grows by what changed, not by the size of the dataset.

**Pointer.** A pointer is a record `{path, kind, digest, algo}`. `checkout(pointer)` rebuilds the file or directory from the store, and `verify` recomputes every stored object's digest, including the manifest objects, so a tampered manifest is caught too, and reports those that no longer match their name.

**Lineage.** A model is a function of its training inputs, so its version record should name them all:

```text
model version = (artifact digest, code commit, data tree digest, hyperparameters, metrics, environment)
```

With content addresses for data and model and a commit hash for code, the question "what trained this model?" has an exact answer that anyone can check.

**Registry and stages.** For each model name the registry stores versions 1, 2, 3, ... that never change once written, plus a stage per version from {None, Staging, Production, Archived}. The rules this chapter implements:

- At most one version is in Production and one in Staging at a time. Promoting a version archives the previous holder. Moving the Staging version to Production empties Staging.
- Production can only move to Archived; an Archived version can return to Production (a **rollback**).
- Every registration and transition is appended to an audit log with a reason.

MLflow uses these same four stage names. Since MLflow 2.9 (late 2023) it marks stages as deprecated in favour of **aliases**, free-form labels such as `@champion` and `@challenger` that also point at one version each ([MLflow documentation](#references), as of 2026). The idea is unchanged: immutable versions, movable pointers.

## Build it

The code lives in [`src/contentstore.py`](src/contentstore.py) and [`src/model_registry.py`](src/model_registry.py). Everything below works in a temporary folder.

### Step 1: a digest that survives copies and catches edits

```python
import os
import tempfile
from pathlib import Path

from contentstore import file_digest

work = Path(tempfile.mkdtemp())
(work / "a.csv").write_text("id,amount\n1,9.99\n2,120.00\n")
(work / "b.csv").write_text("id,amount\n1,9.99\n2,120.00\n")          # identical copy
(work / "c.csv").write_text("id,amount\n1,9.99\n2,120.01\n")          # one character differs
da, db, dc = (file_digest(work / f) for f in ("a.csv", "b.csv", "c.csv"))
print(da == db, da == dc)
print(da[:16], dc[:16])
```

Expected output:

```text
True False
cecf561374d25150 7991151448af0f4c
```

The file name is not part of the digest; only the bytes are. One changed character gives an unrelated digest.

### Step 2: a store that keeps each distinct file once

```python
from contentstore import ContentStore

store = ContentStore(work / ".store")
for f in ("a.csv", "b.csv", "c.csv"):
    store.add_file(work / f)
print("files added: 3, objects stored:", len(store.digests()))
print("stored at:", store.path_of(da).relative_to(work).as_posix()[:30] + "...")
```

Expected output:

```text
files added: 3, objects stored: 2
stored at: .store/objects/ce/cf561374d251...
```

The first two hex characters become a subfolder so that no single folder holds millions of files; Git and DVC lay out their objects the same way.

### Step 3: track a dataset directory, change it, diff it

Build a dataset of 200 shard files, track it, then change one shard, delete one and add one. The pointer file is what you would commit.

```python
import json

import numpy as np

from contentstore import diff_manifests, manifest, track

rng = np.random.default_rng(0)
data_dir = work / "train"
data_dir.mkdir()
for i in range(200):
    rows = rng.integers(0, 1000, size=(500, 4))
    np.savetxt(data_dir / f"shard-{i:03d}.csv", rows, fmt="%d", delimiter=",")

ptr_v1 = track(data_dir, store)
man_v1 = manifest(data_dir)
size_v1 = store.size_bytes()
print(json.dumps({k: ptr_v1[k] for k in ("kind", "files")}), ptr_v1["digest"][:12])
print("pointer file bytes:", (work / "train.ptr.json").stat().st_size)

with open(data_dir / "shard-007.csv", "a") as f:     # append a row
    f.write("1,2,3,4\n")
(data_dir / "shard-150.csv").unlink()                # delete a shard
np.savetxt(data_dir / "shard-200.csv", rng.integers(0, 1000, size=(500, 4)), fmt="%d", delimiter=",")

ptr_v2 = track(data_dir, store)
man_v2 = manifest(data_dir)
print(diff_manifests(man_v1, man_v2))
new_shards = sum((data_dir / f).stat().st_size for f in ("shard-007.csv", "shard-200.csv"))
manifest_v2 = len(store.get_bytes(ptr_v2["digest"]))
print(f"dataset {sum(f.stat().st_size for f in data_dir.iterdir())} bytes; store grew by "
      f"{store.size_bytes() - size_v1} = {new_shards} (2 shards) + {manifest_v2} (manifest)")
```

Expected output:

```text
{"kind": "dir", "files": 200} 07076fecec27
pointer file bytes: 155
{'added': ['shard-200.csv'], 'removed': ['shard-150.csv'], 'modified': ['shard-007.csv']}
dataset 1555819 bytes; store grew by 32171 = 15570 (2 shards) + 16601 (manifest)
```

Version 2 cost two new shard objects (the edited one and the added one) plus its manifest: about 2% of the dataset, not a second copy. The 198 unchanged shards are shared with version 1. With millions of rows per shard the manifest becomes negligible and the cost is just the changed shards.

### Step 4: go back in time

The data folder now holds v2. Restore v1 elsewhere from nothing but its pointer, and check it is byte-for-byte the original.

```python
from contentstore import checkout, tree_digest

checkout(ptr_v1, store, work / "train_v1")
restored = manifest(work / "train_v1")
print(restored == man_v1, tree_digest(restored) == ptr_v1["digest"])
print(len(list((work / "train_v1").iterdir())), "files restored")
```

Expected output:

```text
True True
200 files restored
```

In a real project this is `git checkout <old-commit>` (which brings back the old pointer) followed by a checkout from the store.

### Step 5: detect silent corruption

Disks, copies and well-meaning colleagues change bytes. Because each object's name is its digest, the store can check itself.

```python
victim = store.path_of(man_v1["shard-042.csv"])
victim.write_bytes(victim.read_bytes().replace(b"1", b"7", 1))
print("corrupted objects:", [d[:12] for d in store.verify()])
print("expected        :", man_v1["shard-042.csv"][:12])
```

Expected output:

```text
corrupted objects: ['3a4831f07117']
expected        : 3a4831f07117
```

### Step 6: a registry with lineage and stages

Train two small models on two data versions and register both, each with the data digest and parameters that produced it. Here we hash the arrays directly; in a real pipeline this is the tree digest of the tracked data pointer.

```python
import hashlib
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from model_registry import ModelRegistry

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
reg = ModelRegistry(work / "registry.json")

for n_rows, C in [(150, 1.0), (len(Xtr), 0.1)]:
    model = LogisticRegression(C=C, max_iter=5000).fit(Xtr[:n_rows], ytr[:n_rows])
    data_digest = hashlib.sha256(Xtr[:n_rows].tobytes() + ytr[:n_rows].tobytes()).hexdigest()
    artifact = store.add_bytes(pickle.dumps(model))
    v = reg.register("tumour-clf", artifact,
                     lineage={"code_commit": "3f2a91c", "data_digest": data_digest,
                              "params": {"C": C}},
                     metrics={"test_accuracy": round(model.score(Xte, yte), 4)})
    print("version", v, reg.get("tumour-clf", v)["metrics"])
```

Expected output:

```text
version 1 {'test_accuracy': 0.924}
version 2 {'test_accuracy': 0.9298}
```

The commit hash `3f2a91c` is a placeholder; a real pipeline reads it from `git rev-parse HEAD`. Now deploy version 1, then promote version 2, then roll back.

```python
reg.transition("tumour-clf", 1, "Staging", reason="passed offline tests")
reg.transition("tumour-clf", 1, "Production", reason="approved")
reg.transition("tumour-clf", 2, "Staging", reason="better accuracy")
reg.transition("tumour-clf", 2, "Production", reason="approved")
print("production:", reg.latest("tumour-clf", "Production")["version"])
print("rolled back to:", reg.rollback("tumour-clf", reason="p99 latency regression"))
for e in reg.history("tumour-clf"):
    print(e["seq"], e["event"], f"v{e['version']}", e.get("to", "-"), e.get("reason", "-"))
```

Expected output:

```text
production: 2
rolled back to: 1
1 register v1 - -
2 register v2 - -
3 transition v1 Staging passed offline tests
4 transition v1 Production approved
5 transition v2 Staging better accuracy
6 transition v1 Archived replaced by version 2
7 transition v2 Production approved
8 transition v2 Archived replaced by version 1
9 transition v1 Production p99 latency regression
```

Finally, the serving side: load whatever is in Production, and refuse an artifact whose bytes do not match the registered digest.

```python
prod = reg.latest("tumour-clf", "Production")
blob = store.get_bytes(prod["artifact"])
assert hashlib.sha256(blob).hexdigest() == prod["artifact"], "artifact was modified"
served = pickle.loads(blob)
print("serving version", prod["version"], "accuracy", round(served.score(Xte, yte), 4))
```

Expected output:

```text
serving version 1 accuracy 0.924
```

Only unpickle files you produced yourself: `pickle.loads` can run arbitrary code. Checking the digest against a registry you control is one line of defence; formats that store only tensors (such as safetensors or ONNX, chapter [14.7](../07-edge-deployment/README.md)) are another.

### Step 7: a logical model and an evaluation store

The registry of Step 6 names a model and numbers its versions. Real teams soon have several **ways** to solve the same problem, and want to know which one is best today. Treveil and co-authors ([Treveil et al. 2020](#references), chapter 7) organise this in three levels. The **logical model** is the business problem ("which customers will cancel?"). A **model template** is one way to solve it: a feature set, a preprocessing recipe and an algorithm. A **version** is a template trained on one particular dataset. Per version the store keeps the features, the preprocessing, the algorithm and its hyperparameters, the digest of the training data and the metrics. The code is in [`src/evaluation_store.py`](src/evaluation_store.py).

The **evaluation store** adds one rule: every version is scored on the same labelled dataset, and the dataset is identified by its digest (Step 1), so a row of results says exactly what it was measured on. A version whose features the dataset cannot supply is **refused**, not scored on whatever columns happen to exist, so a ranking never mixes different inputs.

The simulation: a cancellation model on three features. In the original world only `tenure` and a little `usage` matter. Later the world changes: `usage` matters more, and `support_calls`, which was noise before, becomes the strongest signal. We keep three versions: the original (template `basic`, trained on old data), `basic` retrained on recent data, and a new template `with_support` with the extra feature, trained on recent data. We score all of them on the original test set and on a recent labelled set.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from evaluation_store import EvaluationStore, Template

def world(n, seed, new):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({"tenure": r.normal(size=n), "usage": r.normal(size=n), "support_calls": r.normal(size=n)})
    z = (0.5 * X.tenure + 1.2 * X.usage + 1.0 * X.support_calls) if new else (1.2 * X.tenure + 0.3 * X.usage)
    return X, (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X_old, y_old = world(3000, 0, new=False)
X_new, y_new = world(3000, 1, new=True)
X_old_te, y_old_te = world(1500, 2, new=False)
X_new_te, y_new_te = world(1500, 3, new=True)

store_ev = EvaluationStore("will-cancel")
store_ev.add_template(Template("basic", ("tenure", "usage"), lambda: LogisticRegression()))
store_ev.add_template(Template("with_support", ("tenure", "usage", "support_calls"), lambda: LogisticRegression()))
v_orig = store_ev.train_version("basic", X_old, y_old)
v_retrained = store_ev.train_version("basic", X_new, y_new)
v_new_template = store_ev.train_version("with_support", X_new, y_new)

store_ev.evaluate_all("original_test", X_old_te, y_old_te, when="2025-01")
store_ev.evaluate_all("recent_labelled", X_new_te, y_new_te, when="2025-06")
for ds, when in [("original_test", "2025-01"), ("recent_labelled", "2025-06")]:
    print(f"{ds:<16}", store_ev.ranking(ds, when))
print("history of", v_orig, store_ev.history(v_orig))
```

Expected output:

```text
original_test    [('basic/v1', 0.78), ('basic/v2', 0.675), ('with_support/v1', 0.651)]
recent_labelled  [('with_support/v1', 0.835), ('basic/v2', 0.755), ('basic/v1', 0.653)]
history of basic/v1 [('2025-01', 'original_test', 0.78), ('2025-06', 'recent_labelled', 0.653)]
```

The ranking changes with the dataset. On the original test set the original version wins (0.78): the others learned a different world. On recent data the new template wins (0.835) and the original falls to last (0.653). A store that only kept the number from the day each model was trained would have reported 0.78 for the original and 0.835 for the new one, and that comparison would be meaningless because the datasets differ. The history of one version shows the same model decaying as the world moves, which is the offline view of the drift seen in [14.8](../08-monitoring-and-drift/README.md).

Now the refusal rule. A dataset exported from an old system has no `support_calls` column.

```python
rows = store_ev.evaluate_all("legacy_export", X_new_te[["tenure", "usage"]], y_new_te, when="2025-06")
print("scored:", [r["version"] for r in rows])
print("refused:", store_ev.refusals)
print("one dataset digest in every compared row:", len({r["dataset_digest"] for r in rows}) == 1)
```

Expected output:

```text
scored: ['basic/v1', 'basic/v2']
refused: [{'version': 'with_support/v1', 'dataset': 'legacy_export', 'missing': ['support_calls']}]
one dataset digest in every compared row: True
```

The two `basic` versions are scored and the template that needs `support_calls` is refused and recorded, so nobody reads a missing score as a bad one. This is an offline ranking. The best version on recent labels is a good candidate, not a decision: it still goes through shadow mode or an A/B test ([Step 9 of 14.8](../08-monitoring-and-drift/README.md)), because offline data cannot show how users react to its answers. In MLflow's terms the logical model is a registered model name and a template is a tag you attach to its versions; the scoring loop is an evaluation job you schedule.

## Use it

Python's standard library has a file hasher since 3.11; it agrees with ours.

```python
with open(work / "a.csv", "rb") as f:
    print(hashlib.file_digest(f, "sha256").hexdigest() == da)
```

Expected output:

```text
True
```

Git names a file by `sha1(b"blob <size>\0" + content)`. Computing that by hand reproduces what `git hash-object` prints for a file containing `hello world` and a newline:

```python
content = b"hello world\n"
print(hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest())
```

Expected output:

```text
3b18e512dba79e4c8300dd08aeb37f8e728b8dad
```

DVC does at scale what Steps 2 to 5 did. DVC is not part of the book's setup, so these commands are optional:

```bash
pip install dvc                       # optional
dvc init                              # inside a git repository
dvc add data/train                    # hash, copy into .dvc/cache, write data/train.dvc
git add data/train.dvc data/.gitignore && git commit -m "Track training data v1"
dvc remote add -d storage s3://my-bucket/dvc
dvc push                              # upload objects the remote lacks
git checkout v1.0 && dvc checkout     # restore the data that belonged to v1.0
dvc status                            # which tracked files differ from their pointers
```

The `.dvc` file plays the role of our `train.ptr.json`, and `.dvc/cache` the role of our store. MLflow's registry does what Step 6 did, with a server and a web page in front. Optional, since MLflow is not installed:

```python
# no-run: requires `pip install mlflow` and a tracking server
import mlflow
from mlflow import MlflowClient

with mlflow.start_run():
    mlflow.log_params({"C": 0.1})
    mlflow.sklearn.log_model(model, "model", registered_model_name="tumour-clf")
client = MlflowClient()
client.set_registered_model_alias("tumour-clf", "champion", version=2)
champion = mlflow.pyfunc.load_model("models:/tumour-clf@champion")
```

Other tools in the same space include lakeFS and Delta Lake / Apache Iceberg tables with time travel for data, and the registries built into cloud ML platforms. They differ in interface, not in the core idea.

## Common mistakes

- **Versioning by name instead of content.** `data/v3_final/` can be overwritten in place; a digest cannot lie about what it names. If two people can produce different bytes under the same name, you do not have a version.
- **Hashing the path list but not the bytes, or the bytes but not the paths.** A directory version needs both: renaming `train.csv` to `test.csv` must change the tree digest.
- **Committing the pointer but never pushing the objects.** The pointer is useless to a teammate if the bytes exist only in your local store. Push to the remote in the same step as the git push, ideally in CI.
- **Registering a model without its lineage.** A registry entry with only a pickle and an accuracy cannot answer "which data?". Record data digest, code commit and parameters at registration time; afterwards nobody remembers.
- **Comparing numbers measured on different data.** A metric from the day a model was trained and one from last week's data say nothing about each other. Score every version on the same dataset (identified by its digest) and refuse versions whose features the dataset lacks.
- **Overwriting a registered version.** Versions must be immutable; retraining creates version N+1. Otherwise a rollback can restore something that never was in production.

## Summary

- Content addressing names data by the hash of its bytes: identical files are stored once, any edit gives a new name, and any copy can be verified.
- A directory's version is the hash of its canonical manifest (path to file digest), so storage grows only by changed files.
- Commit small pointer files to git and keep the bytes in a content store with a shared remote; a git commit then pins code and data together.
- A model version records artifact digest, code commit, data digest, parameters and metrics, and never changes after registration.
- Stages (or aliases) are movable labels on immutable versions: deploy and roll back by moving a label, and log every move with a reason.
- A logical model (the business problem) has templates (features, preprocessing, algorithm) and versions (a template trained on one dataset); an evaluation store scores all versions on the same dataset and refuses mismatched feature schemas, so the ranking can change with the data without ever mixing inputs.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Chacon, S., Straub, B. (2014). *Pro Git*, 2nd ed., Apress. Chapter 10, "Git Internals". https://git-scm.com/book/en/v2
- Merkle, R. C. (1987). A digital signature based on a conventional encryption function. *CRYPTO '87*, LNCS 293, Springer, 369–378. https://doi.org/10.1007/3-540-48184-2_32
- Stevens, M., Bursztein, E., Karpman, P., Albertini, A., Markov, Y. (2017). The first collision for full SHA-1. *CRYPTO 2017*. https://shattered.io/static/shattered.pdf
- Zaharia, M., Chen, A., Davidson, A., et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin*, 41(4), 39–45.
- DVC documentation. https://dvc.org/doc
- MLflow documentation. Model Registry. https://mlflow.org/docs/latest/model-registry.html
- Treveil, M., et al. (2020). *Introducing MLOps*, O'Reilly. Chapter 4 (version management and reproducibility), chapter 7 (logical models, model templates and the evaluation store) and chapter 8 (governance and lineage).
