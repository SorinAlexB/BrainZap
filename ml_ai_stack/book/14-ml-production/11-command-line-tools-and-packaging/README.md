# 14.11 Command-line tools and packaging for ML

> Track: **Core** · Time: ~90 min · Prerequisites: [1.10 Software engineering for ML](../../01-cs-foundations/10-software-engineering-for-ml/README.md), [14.6 Model serving](../06-model-serving/README.md)
>
> You will be able to: build a command-line tool with `argparse` subcommands, exit codes and separate output streams, keep the logic in importable functions so the command line stays thin, write a dataset linter that finds silent CSV faults, package a project with `pyproject.toml` and a console-script entry point, call a deployed model endpoint with a bearer token and sensible errors, and write a serverless-style handler and test it locally with event dictionaries.

**Origin.** The habit of building small programs that read standard input, write standard output and report success or failure through an exit status comes from Unix, where McIlroy's pipe (introduced in the early 1970s) let programs be chained ([Pike and Kernighan 1984](#references)). Python's standard `argparse` module, which this chapter uses, was proposed in [PEP 389](#references) and ships with the standard library. Declaring a project, its dependencies and its console commands in a `pyproject.toml` file is specified by [PEP 621](#references) and the build-system PEPs 517 and 518. The function-as-a-service model, where the cloud runs a small function per event and you manage no server, is surveyed in [Jonas et al. (2019)](#references).

## Why this matters

A data scientist trains a model in a notebook and sends the file to a colleague, who asks how to run it. A cron job needs a prediction every night at 02:00. A continuous-integration job must stop the build when a dataset is malformed. Each of these needs the same thing: a command that takes input, does one job and says plainly whether it worked. A command line is the shortest path from a model to a user, a scheduler or a pipeline, because a shell can run it, a scheduler can run it, and a CI job is nothing but a sequence of commands whose exit codes decide whether it continues. Teams that skip this step ship notebooks, and each reuse of a model becomes a conversation.

## Intuition

A command-line tool has three channels. **Arguments** go in (`--weight 180`). **Standard output** carries the result, so that another program can read it. **Standard error** carries messages for the human (warnings, error explanations), so they never corrupt the result. And a single integer, the **exit code**, goes back to whoever started the program: 0 means success, anything else means failure, and by convention 2 means "you used the command wrongly". Chaining then comes for free: `mltool lint data.csv && mltool retrain ...` runs the second command only when the first returned 0.

```mermaid
flowchart LR
  A["arguments<br>--weight 180"] --> T["mltool"]
  F["files<br>data.csv, model.joblib"] --> T
  T -->|"stdout: the result"| R["next program or a person"]
  T -->|"stderr: messages"| H["a person or a log"]
  T -->|"exit code 0 / 1 / 2"| S["shell, cron or CI"]
```

The second idea is **thin command line, thick library**. The code that trains a model and predicts belongs in plain importable functions (`retrain`, `predict`), tested like any function. The command line only parses arguments, calls those functions, prints and chooses an exit code. Then the same logic can be called from a notebook, a web service or a cloud function, which is also what this chapter does in its last section.

## The idea, precisely

**Exit codes.** A process ends with an integer from 0 to 255. This chapter uses 0 (success), 1 (the command ran and something failed: a check found problems, a file was missing, a server refused) and 2 (a usage error: an unknown option, a value that is not a number). `argparse` already exits with 2 on a usage error, which is the same code many Unix tools use.

**Streams.** Results go to stdout and diagnostics to stderr, so `mltool predict --json | jq .height` still works when a warning is printed.

**An entry point** is a string `"package.module:function"` in the project metadata. When the package is installed, the installer generates a small executable named `mltool` that imports that module and calls that function; the return value becomes the exit status.

**An editable install** (`pip install -e .`) does not copy the package into the environment. It adds a pointer to your source folder, so edits take effect without reinstalling.

**Application pins versus library ranges.** An application you deploy lists exact versions (`numpy==2.5.5`), usually in `requirements.txt` or a lock file, so that the environment can be rebuilt identically ([14.1](../01-reproducibility/README.md)). A library other people install lists ranges in the `dependencies` of `pyproject.toml` (`numpy>=1.26`), so that it can coexist with their other packages. A tool that is both (like this one) keeps ranges in `pyproject.toml` and pins in the deployment's requirements file.

**Serverless functions.** A function-as-a-service platform calls `handler(event, context)` once per event, where `event` is a dictionary describing the request and `context` carries platform information. The return value is a dictionary with an HTTP-style `statusCode` and a `body`. The platform starts function instances as needed and may stop them when idle. The first call in a fresh instance, a **cold start**, pays for importing code and loading the model; later calls on that instance, **warm** calls, reuse what the first call loaded. Code therefore loads the model lazily at module level and keeps it ([15.12](../../15-system-design/12-architecture-styles/README.md) has the cost model).

## Build it

The package lives in [`src/mltool/`](src/mltool/): `mlib.py` (the library: train, save, load, predict), `lint.py` (the dataset linter), `client.py` (the endpoint client), `handler.py` (the serverless function), `entrypoint.py` (entry-point resolution), `cli.py` (the command line) and `__main__.py`, which makes `python -m mltool` work without installing anything. A shared first block prepares a working folder and a helper that runs the tool the way a shell would:

```python
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["COLUMNS"] = "80"                     # makes argparse's help layout the same everywhere
work = Path(tempfile.mkdtemp())                  # a scratch folder for data and models
SRC = str(Path("src").resolve())


def mltool(*args, cwd=work, env=None):
    """Run `python -m mltool ...` in a subprocess and show its three channels."""
    r = subprocess.run([sys.executable, "-m", "mltool", *args], capture_output=True, text=True, cwd=cwd,
                       env={**os.environ, "PYTHONPATH": SRC, **(env or {})})
    mask = lambda t: re.sub(r"127\.0\.0\.1:\d{4,5}", "127.0.0.1:PORT", t)      # ports differ on every run
    print("$ mltool", mask(" ".join(args)))
    for label, text in (("stdout", r.stdout), ("stderr", r.stderr)):
        for line in mask(text).rstrip("\n").splitlines():
            print(f"  {label}: {line}")
    print("  exit code:", r.returncode)
    return r.returncode


from mltool import mlib

mlib.make_demo_csv(work / "data.csv", n=300, seed=0)       # weight in kg and height in cm, synthetic
print((work / "data.csv").read_text().splitlines()[:3])
```

```text
['weight,height', '76.5,176.5', '73.4,172.6']
```

### Step 1: argparse from zero

`argparse` turns the list of strings after the program name into typed values. Here is the smallest useful parser, before the package's own:

```python
import argparse

parser = argparse.ArgumentParser(prog="demo", description="Predict height from weight.")
parser.add_argument("--weight", type=float, required=True, help="body weight")
parser.add_argument("--unit", choices=["kg", "lb"], default="kg", help="unit of --weight")

args = parser.parse_args(["--weight", "180", "--unit", "lb"])
print(args, "| type of weight:", type(args.weight).__name__)
parser.print_help()
```

```text
Namespace(weight=180.0, unit='lb') | type of weight: float
usage: demo [-h] --weight WEIGHT [--unit {kg,lb}]

Predict height from weight.

options:
  -h, --help       show this help message and exit
  --weight WEIGHT  body weight
  --unit {kg,lb}   unit of --weight
```

`type=float` converts the text and rejects what is not a number; `choices` rejects other values; `required=True` makes the option mandatory; and the `--help` text came free from the declarations. A usage error (`--weight abc`) prints the usage line and the reason to stderr and exits with code 2. The real tool has **subcommands**, created with `add_subparsers`: `predict`, `retrain`, `lint`, `call` and `check`, each with its own options. Its top-level help:

```python
mltool("--help")
```

```text
$ mltool --help
  stdout: usage: mltool [-h] command ...
  stdout: 
  stdout: Train, query and check a small regression model.
  stdout: 
  stdout: positional arguments:
  stdout:   command
  stdout:     predict   predict from a saved model
  stdout:     retrain   fit a new model from a CSV file
  stdout:     lint      check a CSV file for structural problems
  stdout:     call      ask a deployed model endpoint for a prediction
  stdout:     check     validate a model file from chapter 14.7
  stdout: 
  stdout: options:
  stdout:   -h, --help  show this help message and exit
  exit code: 0
```

Now train a model from the CSV and use it, then deliberately misuse the tool. Watch the three channels: the result on stdout, the explanation on stderr, the code returned.

```python
mltool("retrain", "--data", "data.csv", "--target", "height", "--out", "model.joblib")
mltool("predict", "--weight", "80", "--model", "model.joblib")
mltool("predict", "--weight", "80", "--model", "model.joblib", "--json")
mltool("predict", "--weight", "abc")                                  # a usage error
mltool("predict", "--weight", "80", "--model", "missing.joblib")      # a failure at run time
```

```text
$ mltool retrain --data data.csv --target height --out model.joblib
  stdout: trained on 300 rows, R2 0.458; saved model.joblib
  exit code: 0
$ mltool predict --weight 80 --model model.joblib
  stdout: predicted height: 171.8
  exit code: 0
$ mltool predict --weight 80 --model model.joblib --json
  stdout: {"height": 171.79, "unit": "kg", "weight": 80.0}
  exit code: 0
$ mltool predict --weight abc
  stderr: usage: mltool predict [-h] --weight WEIGHT [--unit {kg,lb}] [--model MODEL]
  stderr:                       [--json]
  stderr: mltool predict: error: argument --weight: invalid float value: 'abc'
  exit code: 2
$ mltool predict --weight 80 --model missing.joblib
  stderr: mltool: error: model file not found: missing.joblib
  exit code: 1
```

Three different outcomes carry three different codes. The text output is for people and the `--json` output for programs: one stable line of sorted keys that another tool can parse. Because `main(argv)` takes the arguments as a list and returns the exit code instead of calling `sys.exit`, you can also test it without a subprocess:

```python
import contextlib
import io

from mltool.cli import main

out, err = io.StringIO(), io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    code = main(["predict", "--weight", "80", "--unit", "lb", "--model", str(work / "model.joblib")])
print("code:", code, "| stdout:", out.getvalue().strip(), "| stderr empty:", err.getvalue() == "")
```

```text
code: 0 | stdout: predicted height: 155.8 | stderr empty: True
```

(80 pounds are converted to 36.3 kg before the prediction. That input is far from the data, which is centred on 75 kg, and a linear model happily extrapolates; the tool does not know that, which is why input validation and monitoring exist.) The chapter's tests use both styles: direct calls to `main` for speed, and `subprocess` runs (as `mltool(...)` above) to prove that `python -m mltool` really works and that the streams and exit codes are what a shell sees.

### Step 2: library versus command line, and a bug the split prevents

Everything the command line does is a call into `mlib`. The tool could not be written the other way around, with logic inside argument handling, without becoming hard to test and hard to reuse. The split also prevents a mistake that is easy to make when you write a prediction script in a hurry, and that appears in real tutorials. The model was trained on **standardised** inputs, so at prediction time the same standardisation (the training data's mean and standard deviation) must be applied. A script that builds a *new* `StandardScaler` and fits it on the one row it is predicting subtracts that row's own mean and divides by a zero standard deviation (which scikit-learn replaces by 1): every input becomes 0, and so every prediction is the model's intercept.

```python
import numpy as np

X, y, _ = mlib.read_xy(work / "data.csv", "height")
bundle = mlib.load_model(work / "model.joblib")
print("weight   buggy (refit scaler on the input)   correct (scaler saved with the model)")
for w in (40.0, 75.0, 120.0):
    print(f"{w:6.0f}   {mlib.predict_refit_buggy(X, y, [w]):>34.2f}   {mlib.predict(bundle, [w]):>36.2f}")
```

```text
weight   buggy (refit scaler on the input)   correct (scaler saved with the model)
    40                               169.80                                 157.17
    75                               169.80                                 169.96
   120                               169.80                                 186.41
```

The buggy version returns 169.80 cm for a 40 kg person and for a 120 kg person: a plausible-looking number, no error, and a model that has stopped looking at its input. The fix is structural. `retrain` saves the scaler and the regression together as one scikit-learn `Pipeline` in the model file, so there is nothing to forget at prediction time, and the command line never touches preprocessing. This is also the first line of defence against training-serving skew ([15.14](../../15-system-design/14-ml-system-design/README.md)): one artifact, one code path. A test pins the bug down: three different inputs give one prediction, and that prediction equals the ridge model's intercept.

### Step 3: a dataset linter

CSV files break pipelines in quiet ways. `mltool lint data.csv` checks for four of them (`src/mltool/lint.py`), each reported as a structured finding with a level, a check name, a message and, where it applies, a row and column:

- a column whose every value is empty or a null marker (`all_null`, an error);
- a column with no name, or named `Unnamed: N` (`unnamed_column`, a warning), usually an index that leaked into the file;
- a field containing a carriage return or line feed (`embedded_newline`, an error), which breaks tools that read one record per line;
- the same column name twice (`duplicate_header`) or a column mixing numbers and text (`mixed_types`), both errors.

The `Unnamed` fault deserves a demonstration, because it appears after an innocent round trip. `DataFrame.to_csv()` writes the row index as an unnamed first column; reading the file back turns the empty name into `Unnamed: 0`; and writing again adds that column to the header, so the file grows one junk column per round trip:

```python
import pandas as pd

df = pd.DataFrame({"weight": [60.0, 75.0], "height": [165.0, 171.0]})
df.to_csv(work / "once.csv")                          # default index=True
back = pd.read_csv(work / "once.csv")
back.to_csv(work / "twice.csv")
for name in ("once", "twice"):
    print(f"{name}.csv header:", (work / f"{name}.csv").read_text().splitlines()[0])
print("columns after reading back:", list(back.columns))
```

```text
once.csv header: ,weight,height
twice.csv header: ,Unnamed: 0,weight,height
columns after reading back: ['Unnamed: 0', 'weight', 'height']
```

Now one small file per fault, and a clean one. The linter's exit code is 1 when there is at least one error-level finding, so a CI job can run it as a gate; `--strict` also counts warnings:

```python
import csv

def write(name, header, rows):
    with open(work / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

write("allnull.csv", ["weight", "notes"], [[60, ""], [75, "NA"], [90, ""]])
write("newline.csv", ["id", "comment"], [[1, "fine"], [2, "two\nlines"], [3, "ok"]])
write("mixed.csv", ["weight", "height"], [[60, 165], [75, "tall"], [90, 180]])
write("dupes.csv", ["a", "b", "a"], [[1, 2, 3], [4, 5, 6]])

for name in ("data.csv", "once.csv", "allnull.csv", "newline.csv", "mixed.csv", "dupes.csv"):
    mltool("lint", name)
mltool("lint", "once.csv", "--strict")
```

```text
$ mltool lint data.csv
  stdout: 0 finding(s), 0 counted as errors
  exit code: 0
$ mltool lint once.csv
  stdout: warning: unnamed_column: empty column name at position 0: probably an index written by to_csv
  stdout: 1 finding(s), 0 counted as errors
  exit code: 0
$ mltool lint allnull.csv
  stdout: error: all_null: column 'notes' has no values
  stdout: 1 finding(s), 1 counted as errors
  exit code: 1
$ mltool lint newline.csv
  stdout: error: embedded_newline: row 1, column 'comment': field contains a line break
  stdout: 1 finding(s), 1 counted as errors
  exit code: 1
$ mltool lint mixed.csv
  stdout: error: mixed_types: column 'height': 2 numbers and 1 text values
  stdout: 1 finding(s), 1 counted as errors
  exit code: 1
$ mltool lint dupes.csv
  stdout: error: duplicate_header: column name 'a' appears at positions 0 and 2
  stdout: 1 finding(s), 1 counted as errors
  exit code: 1
$ mltool lint once.csv --strict
  stdout: warning: unnamed_column: empty column name at position 0: probably an index written by to_csv
  stdout: 1 finding(s), 1 counted as errors
  exit code: 1
```

The clean file passes with exit code 0. `once.csv` has only a warning, so it passes by default and fails under `--strict`. Each faulty file fails with a message naming the column (and, for line breaks, the row), which is what turns "the pipeline broke somewhere" into a one-line fix. The check uses the standard `csv` module rather than pandas because pandas repairs several of these faults on load (it renames duplicate columns to `a.1`, for example) and so cannot report them. The linter is the same idea as the schema checks of [14.9](../09-mlops-pipelines-and-ci-cd/README.md), run from a shell on a file instead of inside a pipeline on a table.

The `check` subcommand wraps a different checker, the model-file validator of [14.7](../07-edge-deployment/README.md). It needs that chapter's modules on `PYTHONPATH`, so this run adds them. We save a small graph, corrupt one weight matrix, and check both files:

```python
import numpy as np

sys.path.append("../07-edge-deployment/src")
from edge_graph import export_mlp, save

rng = np.random.default_rng(0)
layers = [(rng.normal(size=(4, 3)), rng.normal(size=4)), (rng.normal(size=(2, 4)), rng.normal(size=2))]
graph, inits = export_mlp(layers)
save(work / "good.bin", graph, inits)
inits["W1"] = np.zeros((2, 7), dtype=np.float32)           # the second layer now expects 7 inputs
save(work / "bad.bin", graph, inits)
env = {"PYTHONPATH": SRC + os.pathsep + str(Path("../07-edge-deployment/src").resolve())}
mltool("check", "good.bin", env=env)
mltool("check", "bad.bin", env=env)
```

```text
$ mltool check good.bin
  stdout: 0 problem(s)
  exit code: 0
$ mltool check bad.bin
  stdout: node 2 (Gemm -> h1): weights 'W1' expect 7 inputs but 'a0' has 4
  stdout: 1 problem(s)
  exit code: 1
```

### Step 4: packaging, and what an entry point is

So far we ran the tool as `python -m mltool` from the folder that contains `src/mltool`, with `PYTHONPATH` pointing at `src`. To get a bare `mltool` command anywhere, the project needs metadata. [`data/pyproject.toml`](data/pyproject.toml) holds the whole of it:

```python
print((Path("data") / "pyproject.toml").read_text())
```

```text
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "mltool"
version = "0.1.0"
description = "Train, query and check a small regression model."
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "scikit-learn>=1.4",
    "joblib>=1.3",
]

[project.optional-dependencies]
test = ["pytest>=8"]

[project.scripts]
mltool = "mltool.cli:main"

[tool.setuptools.packages.find]
where = ["src"]
```

Four parts matter. `[build-system]` names the tool that builds the package (setuptools here). `[project]` has the name, version, the Python it needs and its `dependencies` as ranges (a library's view; the deployed application would pin them). `[project.scripts]` maps the command name to the entry point `mltool.cli:main`. `[tool.setuptools.packages.find]` says the code is under `src/`. With this file in the project folder, `pip install -e .` installs in editable mode and creates an `mltool` executable that calls `mltool.cli.main` and exits with its return value. This book's environment has no network, so the install stays a recipe; here is what an installer does with the string, in code that needs no install:

```python
from mltool.entrypoint import console_scripts, load_entry_point

scripts = console_scripts(Path("data") / "pyproject.toml")
print("declared console scripts:", scripts)
entry = load_entry_point(scripts["mltool"])
print("resolved:", entry.__module__ + "." + entry.__name__, "| same function as the one we tested:", entry is main)
print("exit code of the resolved entry point:", entry(["predict", "--weight", "70", "--model", str(work / "model.joblib"), "--json"]) )
```

```text
declared console scripts: {'mltool': 'mltool.cli:main'}
resolved: mltool.cli.main | same function as the one we tested: True
{"height": 168.13, "unit": "kg", "weight": 70.0}
exit code of the resolved entry point: 0
```

(The line before the exit code is the command's own stdout.) The generated script does the equivalent of `sys.exit(entry())`, which is why `main` returns an integer instead of calling `sys.exit` itself: `main()` with no arguments reads `sys.argv`, and passing a list makes it testable.

```bash
# no-run: needs a network and a virtual environment
python -m venv .venv && . .venv/bin/activate
pip install -e .          # editable: the environment points at ./src, edits apply at once
mltool predict --weight 180 --model model.joblib
pip install -e ".[test]"  # also the optional test dependencies
python -m build           # builds a wheel and a source archive into dist/ (pip install build)
```

### Step 5: a client for a deployed model

The same tool can talk to a model that someone else runs. `mltool call` posts one row as JSON to the `/predict` endpoint of the server from [14.6](../06-model-serving/README.md), puts the token in an `Authorization: Bearer ...` header, waits at most `--timeout` seconds, and turns every failure into a message a person can act on. It uses only `urllib.request` from the standard library. The token can also come from the environment variable `MLTOOL_TOKEN`, which keeps it out of the shell history and the process list ([14.12](../12-containers-and-supply-chain-security/README.md) treats secrets properly). The server below is the 14.6 `ModelServer` in this process, plus a minimal check that `/predict` carries the right token; a slow second server shows the timeout. The model here is a toy that returns twice the weight.

```python
import time

sys.path.append("../06-model-serving/src")
from mltool.demoserver import TokenModelServer
from serving import ModelServer

secured = TokenModelServer(lambda X: X[:, 0] * 2, 1, {"version": "demo"}, token="s3cret").start()
slow = ModelServer(lambda X: (time.sleep(0.6), X[:, 0])[1], 1, {"version": "slow"}).start()

mltool("call", "--url", secured.url, "--token", "s3cret", "--weight", "21")
mltool("call", "--url", secured.url, "--weight", "21")
mltool("call", "--url", secured.url, "--token", "wrong", "--weight", "21")
mltool("call", "--url", secured.url, "--weight", "21", env={"MLTOOL_TOKEN": "s3cret"})
mltool("call", "--url", slow.url, "--weight", "21", "--timeout", "0.2")
mltool("call", "--url", "http://127.0.0.1:9", "--weight", "21", "--timeout", "1")
secured.stop()
slow.stop()
```

```text
$ mltool call --url http://127.0.0.1:PORT --token s3cret --weight 21
  stdout: answer: [42.0]
  exit code: 0
$ mltool call --url http://127.0.0.1:PORT --weight 21
  stderr: mltool: error: authentication failed: the token is missing or not valid (use --token or MLTOOL_TOKEN)
  exit code: 1
$ mltool call --url http://127.0.0.1:PORT --token wrong --weight 21
  stderr: mltool: error: authentication failed: the token is missing or not valid (use --token or MLTOOL_TOKEN)
  exit code: 1
$ mltool call --url http://127.0.0.1:PORT --weight 21
  stdout: answer: [42.0]
  exit code: 0
$ mltool call --url http://127.0.0.1:PORT --weight 21 --timeout 0.2
  stderr: mltool: error: no answer within 0.2 s (see --timeout)
  exit code: 1
$ mltool call --url http://127.0.0.1:9 --weight 21 --timeout 1
  stderr: mltool: error: cannot reach http://127.0.0.1:9: [Errno 111] Connection refused
  exit code: 1
```

The messages tell the caller whose fault it is: a missing or wrong token says so and names the two ways to supply one; a timeout names the option that controls it; an unreachable address says it cannot reach the server. A 400 from the server is reported as "the server rejected the input", and a 5xx as a server-side failure that retrying later might fix. That difference decides what an automatic caller may do: retry a timeout or a 503, never a 401 (exercise 4). The port in the echoed commands is masked because it is different on every run.

### Step 6: serverless functions are handlers

A cloud function is a function that receives an event and returns a result. `mltool.handler.handler(event, context)` returns a dictionary with `statusCode` and a JSON string `body`, the shape HTTP-fronted function platforms expect. It validates the event (missing key, wrong type, non-finite number: 400), reports an unloadable model as 500 (our problem, not the caller's), and loads the model on first use at module level. To test it we call it with event dictionaries, no cloud involved:

```python
import json

from mltool import handler as fn

os.environ["MLTOOL_MODEL"] = str(work / "model.joblib")
fn.reset()                                               # a brand-new instance: nothing loaded yet
events = [{"weight": 80}, {}, {"weight": "heavy"}, {"weight": True}, {"weight": float("inf")}, "not an object"]
for event in events:
    reply = fn.handler(event, None)
    print(f"{event!r:28} -> {reply['statusCode']} {reply['body']}")
print("model loads so far:", fn.LOADS)
```

```text
{'weight': 80}               -> 200 {"height": 171.79}
{}                           -> 400 {"error": "missing key 'weight'"}
{'weight': 'heavy'}          -> 400 {"error": "'weight' must be a finite number, got 'heavy'"}
{'weight': True}             -> 400 {"error": "'weight' must be a finite number, got True"}
{'weight': inf}              -> 400 {"error": "'weight' must be a finite number, got inf"}
'not an object'              -> 400 {"error": "event must be an object"}
model loads so far: 1
```

Six events, one model load: the first call loaded the model into the module-level cache and later calls reused it. Now the cold-start effect. We time the first call of a fresh instance and the median of twenty later calls:

```python
import statistics

fn.reset()
t0 = time.perf_counter()
fn.handler({"weight": 70}, None)
cold = time.perf_counter() - t0
warm = []
for _ in range(20):
    t0 = time.perf_counter()
    fn.handler({"weight": 70}, None)
    warm.append(time.perf_counter() - t0)
print("model loads:", fn.LOADS, "for 21 calls")
print("cold call slower than the median warm call:", cold > statistics.median(warm))
fn.reset()
```

```text
model loads: 1 for 21 calls
cold call slower than the median warm call: True
```

The absolute times are not printed because they differ on every machine (here the gap is under a millisecond). On a real platform the cold start is larger still, because it includes starting the runtime and importing libraries, often a second or more for an ML function; the usual remedies are keeping a few instances warm, shrinking the package (a smaller model, fewer imports), and loading the model lazily only on the routes that need it. A real deployment is a platform's own command that takes the package and the handler's name; it is shown here as text because it needs a cloud account.

```bash
# no-run: needs a cloud account and the platform's command-line tool
#   1. package the code and the model file:  zip -r function.zip src/mltool model.joblib
#   2. create the function, pointing at "mltool.handler.handler" as its entry point
#   3. invoke it with a test event:           {"weight": 80}
```

## Use it

Everything above uses the standard library, which is enough for most tools. For a bigger interface, two popular libraries generate the parser from function signatures. They are not part of this book's environment, so the code is shown only:

```python
# no-run: needs `pip install typer` (click is its base)
import typer

app = typer.Typer()

@app.command()
def predict(weight: float, unit: str = "kg", model: str = "model.joblib", json_output: bool = False):
    ...                                            # call mlib.predict here; the type hints become the parser

if __name__ == "__main__":
    app()
```

Typer builds the same kind of parser from type hints, and click does it with decorators; both give colour in help, shell completion and nested groups of commands. For packaging, `pip` with `pyproject.toml` is the standard; `uv` and `poetry` add lock files and environment management, and `python -m build` with `twine` publishes to the Python Package Index (PyPI). A tool can be delivered through PyPI (`pip install mltool`), as a **container image** that has the tool and its dependencies baked in ([14.12](../12-containers-and-supply-chain-security/README.md)), or as a file on a shared mount that people run directly; pick by who the users are and how reproducible the environment must be. For serverless, each cloud has a local emulator and a command-line deployment tool; because `handler(event, context)` is a plain function, the tests of Step 6 work on any of them.

## Common mistakes

- **Printing errors to stdout.** A caller that pipes the output now parses an error message as data. Results to stdout, messages to stderr.
- **Always exiting with 0.** A CI job or `&&` chain cannot tell that the tool failed. Return non-zero on every failure, 2 for usage errors and 1 for the rest.
- **Logic in the command line.** If `retrain` is only reachable through argument parsing, it cannot be tested or reused. Keep `main` thin.
- **Fitting preprocessing at prediction time.** A scaler re-fitted on one row makes every input zero and every prediction constant (Step 2). Save the preprocessing with the model and test that different inputs give different outputs.
- **Passing secrets on the command line.** A token in `--token` appears in the shell history and in the process list. Prefer an environment variable or a file with restricted permissions.
- **No timeout on a network call.** A client without one hangs forever when the server stalls. Always set one, and make it an option.
- **Loading the model inside the handler on every call.** Each call then pays the cold-start cost. Load once at module level, lazily.
- **Trusting model files from anywhere.** `joblib` and `pickle` files run code when loaded ([14.2](../02-data-and-model-versioning/README.md)). Load only files you produced or can verify.

## Summary

- A command line has arguments in, results on stdout, messages on stderr and an exit code out: 0 success, 1 failure, 2 usage error. These compose in shells, cron and CI.
- `argparse` with `add_subparsers` gives typed options, `choices`, required options and `--help` for free; `main(argv)` returns the code so it can be tested directly and through `python -m`.
- Keep the logic in importable functions and the command line thin; save preprocessing and model together so prediction cannot refit a scaler (the refit bug returns the intercept for every input).
- A dataset linter reports structured findings (all-null columns, `Unnamed` index columns, embedded line breaks, duplicate and mixed columns) and exits 1 on any error-level finding, which makes it a CI gate.
- `pyproject.toml` declares dependencies (ranges for libraries, pins for deployments) and an entry point `package.module:function`; an editable install links the source; an installer resolves the entry point by importing the module and calling the function.
- A client sets a bearer token, a timeout and clear errors, and distinguishes the caller's fault (4xx) from the server's (5xx, timeout); a serverless handler takes `(event, context)`, validates the event, and caches the model at module level so only the cold start pays for loading.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Pike, R., Kernighan, B. W. (1984). Program design in the UNIX environment. *AT&T Bell Laboratories Technical Journal*, 63(8), 1595-1605.
- Bethard, S. (2009). PEP 389: argparse, a new command-line parsing module. https://peps.python.org/pep-0389/
- Python Software Foundation. `argparse`, `subprocess`, `urllib.request`, `tomllib` and `importlib` documentation. https://docs.python.org/3/library/argparse.html
- Smith, B., Stufft, D. et al. PEP 621: storing project metadata in `pyproject.toml`. https://peps.python.org/pep-0621/ (and PEPs 517 and 518 for the build system).
- Python Packaging User Guide. Writing your `pyproject.toml` and entry points. https://packaging.python.org/
- Jonas, E., Schleier-Smith, J., Sreekanti, V., et al. (2019). Cloud programming simplified: a Berkeley view on serverless computing. https://arxiv.org/abs/1902.03383
- Gift, N., Deza, A. (2021). *Practical MLOps*. O'Reilly. The chapters on command-line tools, packaging and serverless functions (chapter numbers not checked against the printed book).
