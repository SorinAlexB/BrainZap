# 0.5 Functions, classes, and modules

> Track: **Core** · Time: ~90 min · Prerequisites: [0.4 Python basics](../04-python-basics/README.md)
>
> You will be able to: write functions with default, keyword and variable arguments; pass functions to other functions; produce data lazily with generators; define classes with methods and inheritance, including a tiny model with scikit-learn's `fit`/`predict` interface; and split code into modules you can import.

**Origin.** Classes and objects come from Simula 67, designed by Ole-Johan Dahl and Kristen Nygaard at the Norwegian Computing Center ([Dahl, Myhrhaug and Nygaard 1968](#references)). Python's class mechanism, in its own documentation's words, mixes ideas from C++ and Modula-3 ([Python Tutorial, Classes](#references)). The running-variance method built below is due to B. P. Welford ([Welford 1962](#references)).

## Why this matters

ML code is organized around three ideas from this chapter. **Functions** package a computation so you can test it and reuse it: a loss, a metric, a data-cleaning step. **Classes** bundle data with the operations on it: every scikit-learn model is an object that remembers what it learned in `fit` and uses it in `predict`, and every PyTorch network is a class. **Modules** let a project grow beyond one file: this book keeps each chapter's code in `src/` and imports it. Without these, a notebook turns into 2,000 lines of copy-pasted cells that nobody, including you next month, can change safely.

## Intuition

- A **function** is a recipe with a name. You write it once (`def`), then *call* it with different ingredients (arguments) and get a result back (`return`).
- A **class** is a blueprint; an **object** (or *instance*) is a thing built from it. The blueprint "bank account" says every account has a balance and can `deposit`; your account and mine are two objects with different balances.
- A **module** is a `.py` file whose functions and classes other files can `import`. A **package** is a folder of modules.

```mermaid
flowchart TB
    subgraph module["module funcs_and_classes.py"]
        F["function batches()"]
        C["class RunningStats"]
    end
    C -->|"RunningStats() builds"| O1["object a: n=3, mean=2.0"]
    C -->|"RunningStats() builds"| O2["object b: n=8, mean=5.0"]
    NB["your notebook"] -->|import| module
```

## The idea, precisely

- `def name(parameters):` defines a function. **Parameters** are the names in the definition; **arguments** are the values passed in a call. `return value` ends the call and hands back `value`; a function without `return` returns `None`.
- Names assigned inside a function are **local**: they exist only during that call and do not clash with names outside. A function can *read* names from the enclosing module (globals), but assigning to a name inside a function makes a new local one.
- Functions are values. They can be stored in variables, passed as arguments and returned from other functions.
- `class Name:` defines a class. Functions defined inside it are **methods**; their first parameter, by convention `self`, is the object the method was called on. `__init__` runs when an object is created and sets its starting **attributes** (`self.n = 0`).
- `class Child(Parent):` makes a **subclass** that **inherits** every method of `Parent` and can **override** any of them by defining a method with the same name.
- `import module` runs a module once and makes its names available as `module.name`; `from module import name` brings in one name directly.

## Build it

### Step 1: defining and calling functions

```python
def area(width, height=1.0):
    """Area of a rectangle. height defaults to 1."""
    return width * height

print(area(3, 4))                 # positional arguments
print(area(3))                    # default used for height
print(area(height=2, width=5))    # keyword arguments, any order
print(area.__doc__)
```

Expected output:

```text
12
3.0
10
Area of a rectangle. height defaults to 1.
```
The string right under `def` is the **docstring**; it is stored in `area.__doc__`, and `help(area)` displays it. Every function in this book's `src/` folders has one. Keyword arguments make calls readable: `train_test_split(X, y, test_size=0.25)` says what 0.25 means.

A function can return several values by returning a tuple, which the caller unpacks:

```python
def min_max(values):
    return min(values), max(values)

low, high = min_max([4, 8, 15, 16, 23, 42])
print(low, high)
```

Expected output:

```text
4 42
```
### Step 2: local names

```python
rate = 0.1

def with_tax(price):
    tax = price * rate      # reads the global rate
    return price + tax

print(with_tax(50))
try:
    print(tax)
except NameError as err:
    print("NameError:", err)
```

Expected output:

```text
55.0
NameError: name 'tax' is not defined
```
`tax` existed only while `with_tax` was running. Functions that read only their parameters, and do not depend on or change outside names, are the easiest to test and reuse. Prefer passing `rate` as a parameter to reading a global.

### Step 3: flexible arguments

`*args` collects any number of extra positional arguments into a tuple; `**kwargs` collects extra keyword arguments into a dict. Parameters after `*args` (or after a bare `*`, as in `def f(a, *, key=1)`) can only be passed by keyword.

```python
def describe(*values, precision=2):
    mean = sum(values) / len(values)
    return f"n={len(values)} mean={mean:.{precision}f}"

print(describe(1, 2, 4))
print(describe(1, 2, 4, precision=4))

def make_config(**settings):
    return settings

print(make_config(lr=0.01, epochs=10))

numbers = [3, 1, 2]
print(max(*numbers), describe(*numbers))   # * in a call spreads a list into arguments

def keyed(a, *, key=1):    # a bare * ends the positional parameters
    return a, key

print(keyed(5, key=2))
```

Expected output:

```text
n=3 mean=2.33
n=3 mean=2.3333
{'lr': 0.01, 'epochs': 10}
3 n=3 mean=2.00
(5, 2)
```
You will see `**kwargs` throughout ML libraries, for example a function that accepts any settings and passes them on to a model.

### Step 3b: raising errors

`try`/`except` (from [0.4](../04-python-basics/README.md)) catches an error; `raise` creates one. Use it when the input makes the result meaningless, instead of returning a wrong number. `raise` stops the function at once and hands the error to the caller:

```python
def safe_mean(xs):
    if not xs:
        raise ValueError("need at least one value")
    return sum(xs) / len(xs)

print(safe_mean([1, 2, 6]))
try:
    safe_mean([])
except ValueError as problem:
    print("caught:", problem)

try:
    keyed(5, 2)      # the second argument must be passed by keyword
except TypeError as problem:
    print("TypeError:", problem)
```

Expected output:

```text
3.0
caught: need at least one value
TypeError: keyed() takes 1 positional argument but 2 were given
```

Choose the error type that names the problem: `ValueError` for a bad value, `TypeError` for a bad type, and `NotImplementedError` to mark a method that subclasses must override (Step 8). The source file of this chapter and the exercises use `raise` in exactly this way.

### Step 4: the mutable default trap

Default values are created **once**, when `def` runs, not on every call. With a list as default, every call shares the same list:

```python
def add_item_buggy(item, items=[]):
    items.append(item)
    return items

print(add_item_buggy("a"))
print(add_item_buggy("b"))      # surprise: "a" is still there

def add_item(item, items=None):
    if items is None:
        items = []              # a new list on every call
    items.append(item)
    return items

print(add_item("a"), add_item("b"))
```

Expected output:

```text
['a']
['a', 'b']
['a'] ['b']
```
Use `None` as the default for anything mutable (lists, dicts, sets) and create the object inside the function.

### Step 5: functions as values

```python
def square(x):
    return x * x

def apply_all(f, values):
    return [f(v) for v in values]

print(apply_all(square, [1, 2, 3]))
print(apply_all(abs, [-1, 2, -3]))

words = ["banana", "Fig", "apple", "cherry"]
print(sorted(words))                       # capital letters sort before lowercase
print(sorted(words, key=str.lower))        # compare by a computed key
print(sorted(words, key=len))
print(sorted(words, key=lambda w: (len(w), w.lower())))
```

Expected output:

```text
[1, 4, 9]
[1, 2, 3]
['Fig', 'apple', 'banana', 'cherry']
['apple', 'banana', 'cherry', 'Fig']
['Fig', 'apple', 'banana', 'cherry']
['Fig', 'apple', 'banana', 'cherry']
```
`lambda w: (len(w), w.lower())` is a small unnamed function: parameter `w`, returning the tuple after the colon. Tuples compare item by item, so this sorts by length and then alphabetically. Use `lambda` only for one-line functions like this; give anything longer a name with `def`.

A function can also *build and return* a function. The inner function remembers the variables of the call that created it, which is called a **closure**:

```python
def make_scaler(low, high):
    def scale(x):
        return (x - low) / (high - low)
    return scale

to_unit = make_scaler(0, 200)
print(to_unit(50), to_unit(200))
```

Expected output:

```text
0.25 1.0
```
### Step 6: generators

A function that uses `yield` instead of `return` is a **generator**: each `yield` hands out one value and pauses until the next value is asked for. Nothing is computed until a loop requests it, so a generator can walk through data far larger than memory. Training loops use exactly this to feed a model one mini-batch at a time.

```python
from funcs_and_classes import batches

for batch in batches(list(range(10)), size=4):
    print(batch)

gen = batches("abcdefg", 3)
print(next(gen), next(gen), next(gen))
print(list(batches([], 3)))
```

Expected output:

```text
[0, 1, 2, 3]
[4, 5, 6, 7]
[8, 9]
['a', 'b', 'c'] ['d', 'e', 'f'] ['g']
[]
```
`next(gen)` asks for one value. When a generator is exhausted, a `for` loop simply ends. (Asking `next` once more would raise `StopIteration`.) You will meet generators again in [5.7 File formats and data pipelines](../../05-data-science/07-file-formats-and-pipelines/README.md) and PyTorch's `DataLoader` in [8.5](../../08-deep-learning-core/05-pytorch-essentials/README.md).

### Step 7: a first class

We want the mean and variance of a stream of numbers without storing them all. An object is the right container: it has **state** (count, mean, a running sum) and **operations** that change it. Read the class in [`src/funcs_and_classes.py`](src/funcs_and_classes.py) first; here it is in use.

```python
from funcs_and_classes import RunningStats

stats = RunningStats()          # calls __init__: n = 0, mean = 0.0
for x in [2, 4, 4, 4, 5, 5, 7, 9]:
    stats.add(x)                # Python passes stats as self
print(stats)                    # uses __repr__
print(len(stats), stats.mean, stats.variance(), stats.std())
print(stats.variance(ddof=1))   # sample variance: divide by n - 1

other = RunningStats().update([1, 2, 3])
print(other, "and", stats, "are separate objects")
```

Expected output:

```text
RunningStats(n=8, mean=5)
8 5.0 4.0 2.0
4.571428571428571
RunningStats(n=3, mean=2) and RunningStats(n=8, mean=5) are separate objects
```
What happens inside `add` (Welford's update): after the n-th value x,

```text
delta = x - mean_old
mean_new = mean_old + delta / n
m2_new = m2_old + delta * (x - mean_new)
variance = m2 / n          (or m2 / (n - 1) for the sample variance)
```

where `m2` is the sum of squared differences from the mean. Why not the school formula "mean of squares minus square of the mean"? Because with large numbers it subtracts two almost equal floats, and the difference is lost:

```python
xs = [1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]
n = len(xs)
naive = sum(x * x for x in xs) / n - (sum(xs) / n) ** 2
print("naive:", naive, " Welford:", RunningStats().update(xs).variance())
```

Expected output:

```text
naive: 0.0  Welford: 22.5
```
The true variance is 22.5 (the same as for 4, 7, 13, 16: shifting every value does not change the spread). The naive formula returns 0.0, because x² ≈ 10¹⁸ and a float keeps only about 16 significant digits. [2.17 Numerical stability in practice](../../02-math-foundations/17-numerical-stability/README.md) is about this kind of error.

The special methods with double underscores (*dunder* methods) hook a class into Python's syntax: `__init__` runs on creation, `__repr__` decides what `print` shows, `__len__` makes `len(stats)` work. Others make `+`, `==`, `[]` or `for` work on your objects. The attribute `_m2` starts with an underscore: by convention that means "internal, do not use from outside", although Python does not enforce it.

### Step 8: inheritance, and the shape of every scikit-learn model

The models of [0.3](../03-your-first-model/README.md) all had `fit`, `predict` and `score`. Here is that interface as a base class, with two subclasses: baselines that ignore the features entirely.

```python
from funcs_and_classes import MajorityClassifier, MeanRegressor, Model

X = [[0], [1], [2], [3], [4]]          # features (unused by these baselines)
y_class = ["cat", "dog", "cat", "cat", "dog"]
y_value = [10.0, 12.0, 9.0, 11.0, 13.0]

clf = MajorityClassifier().fit(X, y_class)
print(clf.label_, clf.predict([[7], [8]]), clf.score(X, y_class))

reg = MeanRegressor().fit(X, y_value)
print(reg.mean_, reg.predict([[7]]), reg.score(X, y_value))

print(isinstance(clf, Model), isinstance(reg, MajorityClassifier))
try:
    Model().predict(X)
except NotImplementedError:
    print("the base class only defines the interface")
```

Expected output:

```text
cat ['cat', 'cat'] 0.6
11.0 [11.0] 0.0
True False
the base class only defines the interface
```
`MajorityClassifier` inherits `score` from `Model` (accuracy). `MeanRegressor` **overrides** `score` with R², the score scikit-learn reports for regressors: 1 minus the squared error of the predictions divided by the squared error of predicting the mean. A model that always predicts the training mean gets R² = 0 on its training data, by definition. Two scikit-learn conventions copied here: `fit` returns `self`, so `Model().fit(X, y).predict(X)` chains; and attributes learned from data end with an underscore (`label_`, `mean_`).

### Step 9: data classes

For classes that mostly hold data, the standard library's `dataclass` writes `__init__`, `__repr__` and `__eq__` for you from type-annotated fields:

```python
from dataclasses import dataclass

@dataclass
class Experiment:
    name: str
    learning_rate: float = 0.01
    epochs: int = 10

a = Experiment("baseline")
b = Experiment("baseline", epochs=10)
print(a, a == b)
a.epochs = 20
print(a.epochs, b.epochs)
```

Expected output:

```text
Experiment(name='baseline', learning_rate=0.01, epochs=10) True
20 10
```
`@dataclass` is a **decorator**: a function that takes the class and returns an improved version. The annotations (`name: str`) are **type hints**: they document what a value should be and let editors and checkers catch mistakes, but Python does not enforce them when the code runs. The book's `src/` code uses hints on public functions, such as `def mean(xs: list[float]) -> float`.

### Step 10: modules and packages

Every `.py` file is a module. These are the common ways to import a module, or names from it:

```python
import math
import funcs_and_classes as fc           # a shorter alias
from math import sqrt, pi
from pathlib import Path

print(math.sqrt(16), sqrt(16), round(pi, 4))
print(fc.RunningStats.__doc__.splitlines()[0])
print(Path("src/funcs_and_classes.py").exists(), Path("src/funcs_and_classes.py").suffix)
```

Expected output:

```text
4.0 4.0 3.1416
Mean and variance of a stream of numbers, updated one value at a time.
True .py
```
How does `import funcs_and_classes` find the file? Python searches the folders in the list `sys.path`, in order: the folder of the script you ran (or the current folder in a notebook), then the folders listed in the `PYTHONPATH` environment variable, then the standard library, then installed packages. The book's tools and notebooks add the chapter's `src/` folder to that list, which is why every chapter can simply `import` its own code. Module names must be unique across the book so that two chapters never shadow each other.

A module runs top to bottom the first time it is imported. Code that should run only when the file is executed as a script, not when imported, goes under a guard:

```text
if __name__ == "__main__":
    stats = RunningStats().update([2, 4, 4, 4, 5, 5, 7, 9])
    print(stats, "std", stats.std())
```

When you run `python src/funcs_and_classes.py`, Python sets `__name__` to `"__main__"` and the block runs; when another file imports it, `__name__` is `"funcs_and_classes"` and the block is skipped. Try it from the repository root:

```bash
python book/00-start-here/05-python-functions-classes-modules/src/funcs_and_classes.py
```

A **package** is a folder of modules, usually with an `__init__.py` file; `import sklearn.neighbors` imports the module `neighbors` from the package `sklearn`. When you install something with pip, you are installing packages into your environment's `site-packages` folder.

### Step 11: files and `with`

Data starts in files. `open` returns a file object; the `with` statement guarantees the file is closed when the block ends, even if an error is raised inside it. Reading or writing a closed-too-late file is a common source of lost data.

```python
from pathlib import Path

with open("tmp_notes.txt", "w", encoding="utf-8") as handle:
    handle.write("alpha\n")
    handle.write("beta\n")
print(handle.closed)

with open("tmp_notes.txt", encoding="utf-8") as handle:
    lines = [line.strip() for line in handle]
print(lines)

try:
    with open("tmp_notes.txt", encoding="utf-8") as handle:
        raise RuntimeError("something went wrong while reading")
except RuntimeError as problem:
    print("error:", problem, "| file closed anyway:", handle.closed)

Path("tmp_notes.txt").unlink()      # delete the scratch file
print(Path("tmp_notes.txt").exists())
```

Expected output:

```text
True
['alpha', 'beta']
error: something went wrong while reading | file closed anyway: True
False
```

`with` runs set-up code on entry and clean-up code on exit, whatever happens in between. Files are one use. The same mechanism appears later in the book: `with torch.no_grad():` switches off gradient tracking for the block and switches it back on afterwards. Pass `encoding="utf-8"` when you open text files so the result does not depend on the operating system.

## Use it

Our classes against the standard library and scikit-learn:

```python
import statistics
import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor

data = [2.5, 3.1, 4.7, 1.2, 9.8, 5.5]
rs = RunningStats().update(data)
print(abs(rs.variance() - statistics.pvariance(data)) < 1e-12,
      abs(rs.variance(ddof=1) - statistics.variance(data)) < 1e-12,
      abs(rs.std() - np.std(data)) < 1e-12)

sk_clf = DummyClassifier(strategy="most_frequent").fit(X, y_class)
print(list(sk_clf.predict([[7], [8]])) == clf.predict([[7], [8]]), sk_clf.score(X, y_class) == clf.score(X, y_class))

sk_reg = DummyRegressor(strategy="mean").fit(X, y_value)
print(abs(sk_reg.score(X, y_value) - reg.score(X, y_value)) < 1e-12)
```

Expected output:

```text
True True True
True True
True
```
Same numbers, same interface. Real scikit-learn estimators inherit from a base class (`BaseEstimator`) much as ours inherit from `Model`, which is how one `cross_val_score` or `Pipeline` can work with hundreds of different models ([6.7](../../06-classical-ml/07-cross-validation-and-tuning/README.md)).

## Common mistakes

- **Mutable default arguments.** `def f(x, items=[])` shares one list across all calls. Default to `None` and create the list inside.
- **Forgetting `self`.** Every method needs `self` as its first parameter, and attributes are reached through it: `self.n`, not `n`. Missing it gives `TypeError: ... takes 0 positional arguments but 1 was given`.
- **Calling versus referring.** `sorted(words, key=len)` passes the function; `key=len()` calls it immediately and fails. Likewise `model.fit` (the method) versus `model.fit(X, y)` (a call).
- **Printing instead of returning.** A function that `print`s its result returns `None`, so `total = f(x)` gives `None`. Return values; print at the top level.
- **Naming a file after a module you use.** A file called `random.py` or `numpy.py` in your folder is found first and hides the real module. Name your files after what they do.

## Summary

- `def f(a, b=default, *args, key=..., **kwargs)`: positional, default, variable and keyword arguments; `return` hands back a value (a tuple for several).
- Functions are values: pass them as arguments (`key=`), build them with `lambda` or closures; generators `yield` values lazily, one at a time.
- A class bundles state and methods; `__init__` sets attributes on `self`; a subclass inherits methods and can override them.
- The scikit-learn interface is a class convention: `fit` learns and returns `self`, `predict` uses what was learned, learned attributes end in `_`.
- Each `.py` file is a module; `import` searches `sys.path`; put script-only code under `if __name__ == "__main__":`.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Python Software Foundation. The Python Tutorial, sections 4.8 to 4.9 (functions), 6 (modules) and 9 (classes). https://docs.python.org/3/tutorial/
- Python Software Foundation. `dataclasses`: Data Classes. https://docs.python.org/3/library/dataclasses.html
- Dahl, O.-J., Myhrhaug, B., Nygaard, K. (1968). *SIMULA 67 Common Base Language*. Norwegian Computing Center, Oslo.
- Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420. https://doi.org/10.1080/00401706.1962.10490022
- Chan, T. F., Golub, G. H., LeVeque, R. J. (1983). Algorithms for computing the sample variance: Analysis and recommendations. *The American Statistician*, 37(3), 242–247. https://doi.org/10.1080/00031305.1983.10483115
- Buitinck, L., et al. (2013). API design for machine learning software: experiences from the scikit-learn project. *ECML PKDD Workshop: Languages for Data Mining and Machine Learning*. https://arxiv.org/abs/1309.0238
