# 14.1 Reproducibility

> Track: **Core** · Time: ~60 min · Prerequisites: [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [1.7 Floating point and numerical precision](../../01-cs-foundations/07-floating-point/README.md), [1.10 Software engineering for ML](../../01-cs-foundations/10-software-engineering-for-ml/README.md)
>
> You will be able to: list every source of randomness and drift in a training run, make a PyTorch run repeat bit for bit on one machine, prove it with a fingerprint, record the environment so someone else can rebuild it, and split data so the split never changes.

**Origin.** The demand that computational results come with everything needed to regenerate them goes back to Jon Claerbout's geophysics group at Stanford around 1990; Buckheit and Donoho summarised the idea as "an article about computational science ... is not the scholarship itself, it is merely advertising of the scholarship", the real scholarship being the code and data ([Buckheit and Donoho 1995](#references)). In machine learning, the cost of ignoring it was made concrete by studies showing that splitting runs of the same deep RL algorithm into two groups of random seeds can produce learning curves that look like two significantly different methods ([Henderson et al. 2018](#references)).

## Why this matters

A colleague reports that a new feature raised validation accuracy from 0.912 to 0.918. You rerun the old model with nothing changed and get 0.917. Was the feature worth anything? If a rerun of the same code gives a different number, you cannot tell an improvement from noise, you cannot debug a regression ("it worked yesterday"), and you cannot answer an auditor who asks how the model in production was made. Reproducibility is the floor every other chapter in this part stands on: versioning (14.2) and experiment tracking (14.3) only help if the thing they record can be regenerated.

## Intuition

Three words get used loosely. This book uses them as follows (the literature is not consistent, so always check what an author means):

| Term | Same code? | Same data? | Same machine and software? | What you expect |
| --- | --- | --- | --- | --- |
| **Repeatable** | yes | yes | yes | bit-identical results |
| **Reproducible** | yes | yes | no (another machine, maybe other library versions) | the same numbers up to tiny floating-point differences |
| **Replicable** | new implementation | new sample | anything | the same conclusion |

A training run is a function of more inputs than the code you wrote:

```mermaid
flowchart LR
  C[Your code] --> R[Training run]
  D[Data and its order] --> R
  S[Random seeds: init, shuffle, dropout, augmentation] --> R
  L[Library versions: NumPy, PyTorch, CUDA, cuDNN] --> R
  H[Hardware and thread count] --> R
  K[Kernel choices: deterministic or fast] --> R
  R --> M[Weights and metrics]
```

Repeatability means pinning every arrow. Seeds are the easy part. The surprising part is that floating-point arithmetic is not associative, so anything that changes the *order* of additions (more threads, a different GPU kernel, a library upgrade) can change the last bits of a result, and over thousands of training steps the last bits grow into visibly different weights.

## The idea, precisely

**Pseudo-random number generators.** A PRNG is a deterministic function: state → (number, next state). Its whole future is fixed by its initial state, the **seed**. A program usually has several independent generators: Python's `random`, NumPy's global generator (`np.random.seed`), NumPy `Generator` objects (`np.random.default_rng(seed)`), PyTorch's CPU generator and one generator per GPU (`torch.manual_seed` seeds all of them). Every one that your run touches must be seeded, and seeded *before* it is first used.

**Floating-point sums depend on order.** In IEEE 754 arithmetic each operation rounds its exact result to the nearest representable number, so in general (a + b) + c ≠ a + (b + c). A sum of n numbers computed in a different order can differ. For plain left-to-right summation the error against the exact sum is bounded by about (n − 1)·u·Σ|xᵢ|, where u is the unit roundoff (2⁻²⁴ ≈ 6·10⁻⁸ for float32, 2⁻⁵³ ≈ 1.1·10⁻¹⁶ for float64), and two different orders can differ by up to about twice that ([Higham 2002](#references), chapter 4). This is a worst case: typical errors are far smaller, and NumPy's pairwise summation (it adds halves of the array and then combines them) has a bound that grows only like log₂ n, which is why Step 1 shows errors near 10⁻⁴ for a million float32 numbers, not the thousands the worst-case bound allows. Parallel code splits a sum across threads and adds the partial results in an order that can depend on timing (GPU atomic adds are the classic case), so it can give different results run to run.

**Determinism switches in PyTorch** ([PyTorch reproducibility notes](#references)):

- `torch.use_deterministic_algorithms(True)` makes PyTorch use deterministic implementations where it has them and raise an error for operations that have none, instead of silently being nondeterministic.
- On CUDA, some cuBLAS operations additionally need the environment variable `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) set before the first CUDA/cuBLAS call (safest: in the shell before launching Python).
- `torch.backends.cudnn.benchmark = False` stops cuDNN from timing several convolution algorithms and picking the fastest, a choice that can differ between runs.
- A `DataLoader` with `shuffle=True` draws its order from a generator; pass `generator=torch.Generator().manual_seed(s)` to make that explicit. PyTorch reseeds `random`, `torch` and NumPy in each worker process from the loader's generator (a base seed drawn when the loader starts an epoch, plus the worker id), so crops that use them repeat as long as the seed is set before the loader is created. A `worker_init_fn` is needed only for other libraries with their own generator (the PyTorch notes show a `seed_worker` recipe that also makes the seeding explicit), and in PyTorch older than 1.9, which duplicated NumPy's state across workers.

**Fingerprint.** To check "bit-identical", hash the raw bytes of every weight tensor with SHA-256. Equal digests mean equal bytes (a collision has never been found for SHA-256), which is a far stricter test than "the loss looks the same".

**The environment record.** Repeating a run on another machine needs at least: the code version (a git commit), the data version (chapter 14.2), the interpreter and package versions, the seeds, the relevant environment variables, and the hardware class. Record them automatically at the start of every run.

## Build it

The functions below live in [`src/repro.py`](src/repro.py); the key ones are shown inline.

### Step 1: floating-point order matters

```python
a, b, c = 0.1, 0.2, 0.3
print((a + b) + c, a + (b + c), (a + b) + c == a + (b + c))
```

Expected output:

```text
0.6000000000000001 0.6 False
```

The same thing on a million float32 numbers: summing in a different order gives a different answer, while the float64 reference shows both are slightly off.

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.standard_normal(1_000_000).astype(np.float32)
forward = x.sum()
backward = x[::-1].sum()
exact = x.astype(np.float64).sum()
print("forward == backward:", forward == backward)
print(f"errors vs float64: {abs(forward - exact):.1e}, {abs(backward - exact):.1e}")
```

The first line prints `False`. The error sizes (here 1.1e-04 and 1.6e-05, for a sum near 1,000) depend on how your NumPy build vectorises the sum, so they may differ slightly on your machine. They are small, but they are not zero, and that is all it takes for two training runs to diverge.

### Step 2: seed everything

```python
import random
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # CPU and every CUDA device
    return np.random.default_rng(seed)


seed_everything(42); first = (random.random(), np.random.rand(), torch.rand(1).item())
seed_everything(42); second = (random.random(), np.random.rand(), torch.rand(1).item())
print(first == second)
```

Expected output:

```text
True
```

### Step 3: a fingerprint for weights

Comparing losses to four decimals hides differences. Hash the bytes instead.

```python
import hashlib


def fingerprint(model):
    h = hashlib.sha256()

    def feed(b):                          # length-prefix every field so fields cannot run together
        h.update(len(b).to_bytes(8, "big") + b)

    for name, t in sorted(model.state_dict().items()):
        feed(name.encode())
        feed(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


torch.manual_seed(0)
net = torch.nn.Linear(3, 2)
before = fingerprint(net)
with torch.no_grad():
    net.weight[0, 0] += 1e-7          # a change far below "print precision"
after = fingerprint(net)
print(before == after)
print(before[:12], after[:12], "(varies with the PyTorch version)")
```

Expected output:

```text
False
daeebe30f191 65f00c7f5167 (varies with the PyTorch version)
```

### Step 4: a training run that repeats bit for bit

The run below creates data, initialises a network, shuffles mini-batches and applies dropout: four separate uses of randomness.

```python
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train_tiny(seed, epochs=5, seed_torch=True):
    data_rng = np.random.default_rng(seed)
    X = data_rng.standard_normal((512, 10)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
    if seed_torch:
        torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2))
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=32,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(xb), yb).backward()
            opt.step()
    return model


torch.use_deterministic_algorithms(True)
a, b, c = train_tiny(0), train_tiny(0), train_tiny(1)
print("same seed, same weights:     ", fingerprint(a) == fingerprint(b))
print("different seed, same weights:", fingerprint(a) == fingerprint(c))
```

Expected output:

```text
same seed, same weights:      True
different seed, same weights: False
```

Now forget one seed. The data and the shuffle are still seeded, but the weight initialisation and dropout masks come from PyTorch's global generator, which is in whatever state earlier code left it.

```python
d, e = train_tiny(0, seed_torch=False), train_tiny(0, seed_torch=False)
print("torch unseeded, same weights:", fingerprint(d) == fingerprint(e))
```

Expected output:

```text
torch unseeded, same weights: False
```

### Step 5: hash randomisation, a seed you did not know you had

Python randomises `hash()` of strings per process (a defence against denial-of-service attacks on dictionaries; `{**os.environ, ...}` below keeps the rest of the environment, which a child Python may need to start), so the iteration order of a `set` of strings can change between runs. Code that builds a vocabulary with `list(set(words))` then gets different token ids each run. The environment variable `PYTHONHASHSEED` fixes it.

```python
import os
import subprocess
import sys

code = "print(list({'cat', 'dog', 'emu', 'fox', 'gnu', 'hen'}))"
orders = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONHASHSEED": str(s)}).stdout.strip() for s in range(6)}
print("distinct set orders across 6 hash seeds:", len(orders) > 1)
fixed = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                        env={**os.environ, "PYTHONHASHSEED": "0"}).stdout.strip() for _ in range(3)}
print("distinct orders with PYTHONHASHSEED=0:  ", len(fixed))
```

Expected output:

```text
distinct set orders across 6 hash seeds: True
distinct orders with PYTHONHASHSEED=0:   1
```

The cure in code is simpler than the environment variable: `sorted(set(words))`.

### Step 6: record the environment

```python
import importlib.metadata
import json
import os
import platform


def capture_environment(packages=("numpy", "torch")):
    return {
        "python": sys.version.split()[0],
        "os": platform.system(),
        "machine": platform.machine(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "env": {k: os.environ.get(k) for k in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG")},
        "torch_threads": torch.get_num_threads(),
        "torch_deterministic": torch.are_deterministic_algorithms_enabled(),
    }


env = capture_environment()
print(sorted(env))
print(json.dumps(env["env"]))
```

Expected output (the `env` values are what the book's checker sets; yours may be `null`):

```text
['env', 'machine', 'os', 'packages', 'python', 'torch_deterministic', 'torch_threads']
{"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": null}
```

Save this dictionary next to every model ([Treveil et al. 2020](#references) list the same items under environment management). When two runs disagree, the first question is "what is different?", and `diff_environments` in `src/repro.py` answers it:

```python
from repro import diff_environments

other = json.loads(json.dumps(env))
other["packages"]["torch"] = "2.0.1"
other["torch_threads"] = 8
print(diff_environments(env, other).keys())
```

Expected output:

```text
dict_keys(['packages.torch', 'torch_threads'])
```

### Step 7: a split that never changes

`train_test_split(df, random_state=0)` is repeatable only while the data is identical. Add one row and every row can move to the other side, so yesterday's test rows leak into today's training set. Deciding the split from a hash of a stable ID fixes this ([Lakshmanan et al. 2020](#references), "Repeatable Splitting"): each record's side depends only on its own key.

```python
def hash_split(key, test_fraction=0.2):
    digest = hashlib.sha256(key.encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64        # uniform in [0, 1)
    return "test" if u < test_fraction else "train"


ids = [f"user-{i}" for i in range(10_000)]
split_v1 = {k: hash_split(k) for k in ids}
split_v2 = {k: hash_split(k) for k in ids + [f"user-{i}" for i in range(10_000, 12_000)]}
moved = sum(split_v1[k] != split_v2[k] for k in ids)
test_share = sum(v == "test" for v in split_v1.values()) / len(ids)
print(f"test share {test_share:.3f}, rows that moved after adding data: {moved}")
```

Expected output:

```text
test share 0.203, rows that moved after adding data: 0
```

Hash the ID of the entity you want to keep together (the user, the patient, the document), not the row number, so that all rows of one user land on the same side.

## Use it

In everyday work you rarely write these helpers yourself; you use the switches the libraries provide.

```python
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
f1 = RandomForestClassifier(n_estimators=50, random_state=0).fit(Xtr, ytr)
f2 = RandomForestClassifier(n_estimators=50, random_state=0).fit(Xtr, ytr)
print((f1.predict_proba(Xte) == f2.predict_proba(Xte)).all(), round(f1.score(Xte, yte), 3))
```

Expected output:

```text
True 0.971
```

`random_state` is scikit-learn's seed: pass an integer to every estimator and splitter that accepts one. For PyTorch, the full recipe from the reproducibility notes is:

```python
# no-run: the full PyTorch recipe on a CUDA machine
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"     # before the first CUDA call (or export it in the shell)
torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):                           # optional here: PyTorch already reseeds workers
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=4,
                    worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
```

To pin the software, record exact versions and rebuild from them:

```bash
pip freeze > requirements-lock.txt          # exact versions of every installed package
pip install -r requirements-lock.txt        # rebuild on another machine
```

`pip freeze` records neither the Python version (pin the interpreter separately: in the environment record or the base image) nor file hashes. Lock tools add hashes, for example `pip-compile --generate-hashes` from pip-tools, `uv lock`, or `conda env export`.

A container image pins the operating system and system libraries too. This is optional (Docker is not part of the book's setup):

Dockerfile (a text file named `Dockerfile` next to the lock file):

```text
FROM python:3.13-slim
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
```

Then build and run:

```bash
docker build -t my-training:2026-11-24 .
docker run --rm my-training:2026-11-24 python train.py --seed 0
```

Even a pinned container is not a guarantee across GPU models: different hardware can choose different kernels. The honest goal across machines is "equal up to a stated tolerance", and the honest report of a result is a mean and spread over several seeds, never one lucky run; the reproducibility checklist of [Pineau et al. 2021](#references) asks for exactly this, plus code, data and compute details.

## Common mistakes

- **Seeding too late.** `torch.manual_seed` after the model is built leaves the initial weights random. Seed first, then build.
- **Seeding only one library.** NumPy for the data, PyTorch for the model, `random` inside an augmentation library: an unseeded one breaks the chain, as Step 4 showed.
- **Trusting "the loss looks the same".** Two runs that agree to four printed decimals can have different weights. Compare fingerprints.
- **Iterating over a set of strings.** Vocabulary, feature and label orders built from `set` change with `PYTHONHASHSEED`. Sort them.
- **Reporting one seed.** Bit-identical repeats prove your pipeline is under control, not that the result is robust. Report the spread over several seeds before claiming an improvement.

## Summary

- A run depends on code, data and its order, every random seed, library versions, hardware and kernel choices; repeatability means pinning all of them.
- Floating-point addition is not associative, so changing the order of a sum (threads, kernels, versions) changes the last bits, and training amplifies them.
- Seed `random`, NumPy and PyTorch before first use; use `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False` and `CUBLAS_WORKSPACE_CONFIG` on GPUs; give `DataLoader` an explicit generator.
- Check determinism with a SHA-256 fingerprint of the weights, and save an environment record with every model.
- Split data by hashing a stable entity ID, so splits survive new data and never leak test rows into training.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Buckheit, J. B., Donoho, D. L. (1995). WaveLab and reproducible research. In *Wavelets and Statistics*, Lecture Notes in Statistics 103, Springer, 55–81. https://doi.org/10.1007/978-1-4612-2544-7_5
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., Meger, D. (2018). Deep reinforcement learning that matters. *AAAI 2018*. https://arxiv.org/abs/1709.06560
- Pineau, J., Vincent-Lamarre, P., Sinha, K., et al. (2021). Improving reproducibility in machine learning research. *Journal of Machine Learning Research*, 22(164), 1–20. https://jmlr.org/papers/v22/20-303.html
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM. Chapter 4, "Summation".
- PyTorch documentation. Reproducibility. https://pytorch.org/docs/stable/notes/randomness.html
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*, O'Reilly. Chapter 6, "Reproducibility Design Patterns" (Repeatable Splitting).
- Treveil, M., et al. (2020). *Introducing MLOps*, O'Reilly. Chapter 4, "Developing Models" (reproducibility and environment management).
