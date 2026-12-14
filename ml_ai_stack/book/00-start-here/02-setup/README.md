# 0.2 Set up your machine: Python, Jupyter, git

> Track: **Core** · Time: ~60 min · Prerequisites: [0.1 How to use this book](../01-how-to-use-this-book/README.md)
>
> You will be able to: install Python 3.13, create and activate a virtual environment, install the book's pinned packages, open a chapter as a notebook, make your own git branch and commit, and prove your setup works by running the book's checks.

**Origin.** Python's built-in `venv` module arrived in Python 3.3 (2012), proposed in PEP 405 by Carl Meyer ([PEP 405](#references)). Linus Torvalds wrote git in April 2005 to manage the Linux kernel's source code ([Chacon and Straub 2014](#references)). Jupyter split off from the IPython project, which Fernando Pérez started in 2001, in 2014 ([Pérez and Granger 2007](#references); [Kluyver et al. 2016](#references)).

## Why this matters

Code that runs on the author's laptop and fails on yours is the most common way a beginner loses an evening. Usually the cause is not a bug but a different version of a library: a function was renamed, a default changed, a random generator produces different numbers. This book pins an exact version of every package in [requirements.txt](../../../requirements.txt) so that every printed number in every chapter is the number you will see. The setup in this chapter makes your machine match.

## Intuition

Five pieces, each with one job:

| Piece | What it is | Analogy |
| --- | --- | --- |
| **Python interpreter** | The program that reads `.py` files and runs them | the engine |
| **Packages** | Code other people wrote: NumPy, pandas, scikit-learn, PyTorch | parts you bolt on |
| **Virtual environment** (venv) | A folder holding one interpreter link plus its own packages, separate from every other project | a separate garage per car |
| **Editor / Jupyter** | Where you read, write and run code | the workbench |
| **git** | A record of every version of the files, so you can experiment and go back | a logbook with undo |

```mermaid
flowchart LR
    PY[Python 3.13] --> VENV[.venv in the BrainZap folder]
    REQ[requirements.txt] -->|pip install -r| VENV
    VENV --> NB[Jupyter or VS Code]
    VENV --> CHK[python tools/check_all.py]
    GIT[git clone] --> REPO[BrainZap folder]
    REPO --> VENV
```

Why a separate environment for each project? Project A may need NumPy 1.26 and project B NumPy 2.5. Installed into one shared Python, only one version can exist. With one venv per project, each gets its own.

## The idea, precisely

Commands below go in a **terminal** (also called a shell or command line): *Terminal* on macOS, *PowerShell* on Windows, any terminal on Linux. Type a command and press Enter. Lines starting with `#` are comments; you do not type them.

### Step 1: install Python 3.13

Check whether you already have it:

```bash
python3 --version        # macOS and Linux
py -3.13 --version       # Windows (the "py" launcher comes with python.org installers)
```

If that prints `Python 3.13.x` (any x), skip ahead. Otherwise:

- **Windows.** Download the Python 3.13 installer from [python.org/downloads](https://www.python.org/downloads/). On the first screen, tick **Add python.exe to PATH**, then click *Install Now*.
- **macOS.** Use the python.org installer, or with [Homebrew](https://brew.sh/): `brew install python@3.13`.
- **Linux.** Use your distribution's package if it has 3.13 (for example `sudo apt install python3.13 python3.13-venv` where available). If it does not, a version manager installs any Python without touching the system one: for example `uv python install 3.13` with [uv](https://docs.astral.sh/uv/), or [pyenv](https://github.com/pyenv/pyenv).

Open a **new** terminal afterwards so it picks up the new program, and run the version check again.

### Step 2: get the book

With git (installation: [git-scm.com/downloads](https://git-scm.com/downloads)):

```bash
git clone https://github.com/SorinAlexB/BrainZap.git
cd BrainZap
```

`git clone` copies the whole repository, with its history, into a new folder. `cd` ("change directory") moves your terminal into it. Every later command in this book assumes the terminal is in this `BrainZap` folder, the **repository root**.

### Step 3: create and activate a virtual environment

```bash
# macOS / Linux
python3.13 -m venv .venv
source .venv/bin/activate

# Windows PowerShell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

`python -m venv .venv` runs the standard-library module `venv` and creates a folder named `.venv`. *Activating* it puts that folder's `python` and `pip` first on your PATH, so `python` now means "the environment's Python". Your prompt shows `(.venv)` while it is active. Type `deactivate` to leave. Activate it again in every new terminal you open for the book.

If PowerShell refuses to run the activation script, allow local scripts for your user once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

The `.venv` folder is listed in the book's `.gitignore`, so git never records it. It is easy to recreate and can be large.

### Step 4: install the packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`pip` is Python's package installer. `-r requirements.txt` tells it to install every line of that file; each line pins an exact version, like `numpy==2.5.5`. Writing `python -m pip` rather than `pip` guarantees you use the pip that belongs to the active `python`.

**Optional: a smaller PyTorch.** On Linux the default PyTorch package pulls in NVIDIA CUDA libraries, a download of a few gigabytes. Every chapter in this book runs on a CPU, so if you have no NVIDIA GPU you can install the CPU-only build first, from PyTorch's own package index, and then the rest:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The CPU build's version is `2.15.0+cpu`. The `+cpu` part is a *local version label*; pip treats `torch==2.15.0` as already satisfied by it, so the second command leaves it in place. For macOS, Windows and GPU options, use the selector at [pytorch.org](https://pytorch.org/get-started/locally/).

### Step 5: Jupyter and an editor

Each chapter comes with a `notebook.ipynb`: the README split into cells you can run one at a time. Jupyter itself is not pinned in requirements.txt because you only need it to read, not to run the checks. Install and start it with:

```bash
python -m pip install jupyterlab
jupyter lab
```

A browser tab opens. Navigate to `book/00-start-here/02-setup/notebook.ipynb`, open it, and press Shift+Enter to run a cell. Stop the server with Ctrl+C in the terminal.

**VS Code (optional).** [Visual Studio Code](https://code.visualstudio.com/) with Microsoft's *Python* and *Jupyter* extensions opens `.ipynb` files directly. Open the `BrainZap` folder, run the command *Python: Select Interpreter* and pick the one inside `.venv`. Any editor works; the book never depends on one.

If a notebook says a module is missing although you installed it, the notebook is running a different Python. Run `import sys; print(sys.executable)` in a cell; it should point inside `.venv`. Registering the environment as a named kernel fixes it:

```bash
python -m ipykernel install --user --name brainzap --display-name "BrainZap (.venv)"
```

Then choose the kernel "BrainZap (.venv)" in Jupyter or VS Code.

**Hidden state.** A notebook is a live Python session with a document wrapped around it. The session remembers every variable that any cell ever created, in the order you ran the cells, not the order they appear on the page. Three things follow. A cell you ran earlier and then deleted still leaves its variables alive, so later cells can work by accident. Cells run out of order give results that nobody can reproduce from the top of the file. And a cell that changes data in place gives a different answer the second time you run it. Here is a three-cell notebook where that bites:

```text
cell 1:  prices = [10, 20, 30]
cell 2:  prices.append(prices[-1] * 2)   # grow the list
cell 3:  print(sum(prices))
```

Run top to bottom once, cell 3 prints 120. Run cell 2 a second time before cell 3 and it prints 240, because `prices` now has five items. The page looks identical both times. The fix is a habit: before you trust a number, choose "Restart kernel and run all cells" (in VS Code, "Restart" then "Run All"). That throws away the hidden state and replays the page exactly as written. Code you want to reuse belongs in a `.py` module under `src/` that cells import, so it does not depend on what was run when.

### Step 6: git in five commands

git stores **commits**: snapshots of every tracked file, each with a message and a pointer to the previous one. A **branch** is a movable name for a line of commits. You will keep your notes and exercise attempts on your own branch, so updating the book never collides with your work.

```bash
git config --global user.name "Your Name"        # once per machine
git config --global user.email "you@example.com"

git switch -c my-work          # create a branch named my-work and move to it
mkdir my-work                  # a folder for your own notes
echo "# Notes" > my-work/notes.md   # create a first file (or use your editor)
git status                     # my-work/ shows up as untracked
git add my-work/notes.md       # choose the files for the next commit
git commit -m "Notes for 0.2"  # record the snapshot
git log --oneline              # list commits, newest first
```

`git switch -c` needs git 2.23 or newer; with older git use `git checkout -b my-work`. To get new chapters later: `git switch main`, then `git pull`, then `git switch my-work` and `git merge main`. If `git merge` reports a conflict in a book file, you edited that file on your branch: run `git merge --abort`, keep your notes in `my-work/` instead, and restore the book's version with `git checkout main -- <file>`.

### Step 7: prove it works

The book ships with the same checks its maintainers run. From the repository root, with the environment active:

```bash
python book/00-start-here/02-setup/src/env_check.py   # versions match requirements.txt?
python -m pytest book/00-start-here                   # tests of Part 0
python tools/check_all.py book/00-start-here          # structure, notebooks, code blocks, tests
```

`check_all.py` with a folder checks that part only; with no argument it checks the whole book (what the automated build runs, and slow). It ends with `ALL CHECKS PASSED` or `SOME CHECKS FAILED` and the reason above it. `--fast` skips executing the notebooks.

## Build it

The environment checker is in [`src/env_check.py`](src/env_check.py). You ran it as a script in setup Step 7; here it is in three pieces.

### Piece 1: read requirements.txt

```python
from env_check import parse_requirements

sample = """
# a comment line
numpy==2.5.5
torch==2.15.0   # a trailing comment
"""
print(parse_requirements(sample))
```

Expected output:

```text
{'numpy': '2.5.5', 'torch': '2.15.0'}
```

### Piece 2: compare with what is installed

`check_requirements` asks a `lookup` function for each installed version. By default that is `importlib.metadata.version`, which reads the metadata pip writes for every package it installs. Here we pass a fake lookup to see every possible outcome:

```python
from env_check import check_requirements, report

fake_installed = {"numpy": "2.5.5", "torch": "2.15.0+cpu", "pandas": "2.2.3"}
pins = {"numpy": "2.5.5", "torch": "2.15.0", "pandas": "3.1.1", "duckdb": "2.0.1"}
rows = check_requirements(pins, lookup=fake_installed.get)
print(report(rows))
```

Expected output:

```text
package  wanted      found           status
numpy    2.5.5       2.5.5           ok
torch    2.15.0      2.15.0+cpu      ok
pandas   3.1.1       2.2.3           different
duckdb   2.0.1       -               missing
```

The CPU build of PyTorch counts as a match because the local label `+cpu` is ignored, exactly as pip ignores it.

### Piece 3: check your real machine

```python
from pathlib import Path
from env_check import check_python, check_requirements, parse_requirements

ok, version = check_python()
print("Python", version, "ok" if ok else "TOO OLD: install 3.13")
pins = parse_requirements(Path("../../../requirements.txt").read_text(encoding="utf-8"))
rows = check_requirements(pins)
print(sum(r.status == "ok" for r in rows), "of", len(rows), "packages match")
```

On a correct setup this prints your exact Python version (for example `Python 3.13.5 ok`; the last number varies) and `N of N packages match`, where N is the number of pinned packages (16 when this chapter was written). If a package is `missing` or `different`, your environment is probably not active: activate it and run `python -m pip install -r requirements.txt` again.

## Use it

pip itself answers the same questions:

```bash
python -m pip list              # every installed package and its version
python -m pip show numpy        # one package: version, location, dependencies
python -m pip freeze            # installed packages in requirements.txt format
```

From Python, `importlib.metadata.version(name)` reads the installed version without importing the package, and most packages also expose `__version__` once imported. The two agree:

```python
import importlib.metadata
import numpy

print(importlib.metadata.version("numpy") == numpy.__version__)
```

Expected output:

```text
True
```

Note that the name you install is not always the name you import: `pip install scikit-learn` but `import sklearn`, `pip install PyYAML` but `import yaml`. Exercise 4 builds a check for that.

## Common mistakes

- **Installing outside the environment.** If `(.venv)` is not in your prompt, `pip install` goes to another Python, or fails with `externally-managed-environment` on recent Linux and Homebrew Pythons, which protect the system interpreter (PEP 668). Activate the environment first.
- **`python` means a different program.** On macOS and Linux `python` may be missing or be an old version; on Windows typing `python` can open the Microsoft Store. Inside an active venv, `python` is always the right one. Check with `python --version` and, in Python, `sys.executable`.
- **The notebook kernel is not your venv.** Packages "missing" in Jupyter but present in the terminal means two different Pythons. Register the kernel (setup Step 5).
- **Committing `.venv` or large data.** The `.gitignore` already excludes `.venv/`; keep it that way. An environment is rebuilt from requirements.txt, not copied.
- **Trusting a notebook you never restarted.** A result that came from cells run out of order, or from a deleted cell's leftover variable, may not appear when someone else runs the file. Restart the kernel and run all cells before you believe, save, or share a number.
- **Editing the generated notebooks.** Changes to `notebook.ipynb` are overwritten by `tools/build_notebooks.py`. Experiment in a copy, or in your own `my-work/` folder.

## Summary

- One project, one virtual environment: `python -m venv .venv`, then activate it in every new terminal.
- `python -m pip install -r requirements.txt` installs the exact versions the book was tested with, so your outputs match the book's.
- Open chapters as notebooks with `jupyter lab` (or VS Code), and make sure the kernel is the `.venv` Python (`sys.executable`).
- git: `clone` once, work on your own branch (`git switch -c my-work`), `add` and `commit` often.
- `python tools/check_all.py book/00-start-here` proves the setup works; `src/env_check.py` tells you which package is wrong if it does not.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Meyer, C. (2011). PEP 405: Python Virtual Environments. https://peps.python.org/pep-0405/
- Python Software Foundation. `venv`: Creation of virtual environments. https://docs.python.org/3/library/venv.html
- Coghlan, N., Stufft, D. (2013). PEP 440: Version Identification and Dependency Specification (local version labels). https://peps.python.org/pep-0440/
- Thomas, G., et al. (2021). PEP 668: Marking Python base environments as "externally managed". https://peps.python.org/pep-0668/
- Chacon, S., Straub, B. (2014). *Pro Git*, 2nd ed., Apress. Section 1.2, "A Short History of Git". https://git-scm.com/book/en/v2
- Pérez, F., Granger, B. E. (2007). IPython: A system for interactive scientific computing. *Computing in Science & Engineering*, 9(3), 21–29. https://doi.org/10.1109/MCSE.2007.53
- Kluyver, T., et al. (2016). Jupyter Notebooks: a publishing format for reproducible computational workflows. In *Positioning and Power in Academic Publishing*, IOS Press, 87–90. https://doi.org/10.3233/978-1-61499-649-1-87
- PyTorch. Get started locally. https://pytorch.org/get-started/locally/
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2.
