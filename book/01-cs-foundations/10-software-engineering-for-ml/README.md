# 1.10 Software engineering for ML: tests, types, debugging

> Track: **Core** · Time: ~80 min · Prerequisites: [0.5 Functions, classes, and modules](../../00-start-here/05-python-functions-classes-modules/README.md), [1.7 Floating point and numerical precision](../07-floating-point/README.md)
>
> You will be able to: write pytest tests that compare ML code against a reference with the right tolerance, generate random inputs that check invariants, shrink a failing input to a minimal one, check a gradient numerically, use type hints and logging, find a hotspot with cProfile, and lay out a small ML project.

**Origin.** Python's type hints were specified in PEP 484 (van Rossum, Lehtosalo and Langa, 2014) and first shipped with Python 3.5 in 2015 ([PEP 484](#references)). Random testing of stated properties was popularized by QuickCheck for Haskell ([Claessen and Hughes 2000](#references)), and automatic shrinking of failing inputs by delta debugging ([Zeller and Hildebrandt 2002](#references)). Sculley et al. (2015) argued that ML systems pile up "hidden technical debt" faster than ordinary software, because so much of their behaviour comes from data rather than code ([Sculley et al. 2015](#references)).

## Why this matters

Most bugs in ordinary programs crash. Most bugs in ML code produce a number. A target column of shape (n, 1) minus predictions of shape (n,) broadcasts to an (n, n) matrix, and the "mean squared error" that comes out is a perfectly plausible float. A gradient missing a factor 1/n still trains, just badly. A scaler that divides by zero on a constant feature fills a column with NaN; depending on the library the model raises an error, treats the column as missing, or the loss turns into NaN three hours into training. Nothing tells you. The only defence is to make the code tell you: tests that compare with a trusted answer, checks that fail loudly, logs that record what happened, and a profiler that says where the time goes. Every later chapter of this book is tested this way.

## Intuition

Four questions, four tools:

| Question | Tool | Catches |
| --- | --- | --- |
| Is the answer right? | tests against a reference, random property tests, gradient checks | wrong formulas, edge cases, broadcasting |
| Is the input the kind I expect? | type hints, shape and value checks at function boundaries | strings where numbers belong, (n, 1) versus (n,) |
| What happened during a long run? | logging | the epoch where the loss went NaN, which config was used |
| Where is it wrong or slow? | tracebacks, a debugger, shrinking, a profiler | the line that breaks, the minimal failing input, the hot function |

A useful habit: whenever you find a bug, first write a test that fails because of it, then fix the code. The test keeps the bug from coming back.

## The idea, precisely

**A test** is a function that calls the code on an input with a known correct answer and raises `AssertionError` if the result differs. The known answer comes from one of:

1. a hand calculation or a closed form (the MSE of a perfect prediction is 0);
2. a trusted implementation (NumPy, SciPy, scikit-learn, PyTorch);
3. a property that must hold for every input (probabilities sum to 1; min-max scaled values lie in [0, 1]; scaling is unchanged if you shift the input).

**Comparing floats.** Computed floats are almost never exactly equal to the reference ([1.7](../07-floating-point/README.md)), so tests use a tolerance. NumPy's rule, with `actual` the value under test and `desired` the reference, is

```text
|actual - desired| <= atol + rtol * |desired|
```

`rtol` (relative tolerance) scales with the size of the reference; `atol` (absolute tolerance) matters near zero, where any relative tolerance shrinks to nothing. The defaults differ between tools, so read them:

| Function | default rtol | default atol | note |
| --- | --- | --- | --- |
| `math.isclose(a, b)` | 1e-9 | 0 | symmetric: uses max(\|a\|, \|b\|) |
| `numpy.isclose(a, b)` | 1e-5 | 1e-8 | loose; b is the reference |
| `numpy.testing.assert_allclose(actual, desired)` | 1e-7 | 0 | raises with a report |
| `pytest.approx(expected)` | 1e-6 | 1e-12 | relative to expected: `x == approx(y)` |

**Property-based (random) testing.** Instead of three hand-picked inputs, generate hundreds of random ones from a seeded generator and check properties. When one fails, **shrink** it: remove parts of the input as long as it still fails, so you debug `[75, 95]` instead of a 400-element list.

**Gradient check.** For a scalar loss f and its claimed gradient g, compare g(x) with the central difference

```text
∂f/∂xᵢ ≈ (f(x + h·eᵢ) − f(x − h·eᵢ)) / (2h)
```

where eᵢ is the i-th unit vector. The error of this approximation is O(h²), and with float64 and h ≈ 1e-6 a correct gradient agrees to a relative error of about 1e-8 or better; a wrong one is usually off by 1e-1 or more.

**Type hints** such as `def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float` say what each argument should be. Python stores them but does not enforce them; a static checker such as mypy reads them without running the code, and tests or a decorator can check them at run time.

## Build it

The tools live in [`src/sweng_ml.py`](src/sweng_ml.py). We build each one small enough to read, then meet the real tool in Use it.

### Step 1: a bug that does not crash

```python
import numpy as np
from sweng_ml import mse_buggy, mse

y_true = np.array([[1.0], [2.0], [3.0]])   # a column, shape (3, 1), as df[["y"]].to_numpy() gives
y_pred = np.array([1.0, 2.0, 3.0])         # perfect predictions, shape (3,)
print(mse_buggy(y_true, y_pred))
```

```text
1.3333333333333333
```

The predictions are perfect, so the answer should be 0. Broadcasting turned `y_true - y_pred` into the (3, 3) table of every yᵢ − ŷⱼ, whose squares are 0, 1, 4, 1, 0, 1, 4, 1, 0, with mean 12/9. The fix is a check at the boundary that turns a silent wrong answer into a loud error:

```python
try:
    mse(y_true, y_pred)
except ValueError as e:
    print("ValueError:", e)
print(mse(y_true.ravel(), y_pred))
```

```text
ValueError: shape mismatch: y_true (3, 1) vs y_pred (3,)
0.0
```

### Step 2: tests are just functions

A test calls the code and asserts. A test runner finds the functions named `test_*`, calls each, and reports which raised. Ours is about twenty lines (`run_tests` in the module): it walks a dictionary of names, calls every `test_*` function, and records the exception message of each one that fails.

```python
from sweng_ml import run_tests, minmax_scale_buggy


def test_mse_of_perfect_prediction_is_zero():
    assert mse(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0


def test_mse_known_value():
    # errors 1 and -3: (1 + 9) / 2 = 5
    assert mse(np.array([0.0, 0.0]), np.array([1.0, -3.0])) == 5.0


def test_mse_rejects_shape_mismatch():
    try:
        mse(np.zeros((3, 1)), np.zeros(3))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_minmax_constant_column():
    with np.errstate(invalid="ignore"):          # silence NumPy's warning for 0/0
        out = minmax_scale_buggy(np.array([5.0, 5.0, 5.0]))
    assert not np.isnan(out).any(), f"got {out}"


report = run_tests(dict(globals()))
print(report.summary())
for name, msg in report.failed.items():
    print(name, "->", msg)
```

```text
3 passed, 1 failed
test_minmax_constant_column -> AssertionError: got [nan nan nan]
```

Each test checks one behaviour, has a name that says which, and uses an input small enough to verify by hand. The failing one found a real bug: a constant feature (a column that is the same in every row, which happens often after filtering) makes min-max scaling divide 0 by 0. The fixed `minmax_scale` maps a constant column to zeros, as scikit-learn's `MinMaxScaler` does.

### Step 3: compare floats with a tolerance

```python
from sweng_ml import isclose

print(0.1 + 0.2 == 0.3, bool(isclose(0.1 + 0.2, 0.3)))
print(bool(isclose(1e-20, 0.0)), bool(isclose(1e-20, 0.0, atol=1e-12)))
print(bool(isclose(100, 105.1, rtol=0.05)), bool(isclose(105.1, 100, rtol=0.05)))
```

```text
False True
False True
True False
```

Line 2 is the trap near zero: with atol = 0 nothing is relatively close to 0 except 0. Line 3 shows the rule is not symmetric: the tolerance is 5% *of the reference* (the second argument): 5.255 when the reference is 105.1, but only 5 when it is 100, and the gap is 5.1. Swapping the arguments changed the answer. Put the trusted value second. Our function agrees with NumPy's on random inputs, including NaN and infinity:

```python
rng = np.random.default_rng(0)
a = rng.normal(size=10_000)
b = a + rng.normal(scale=1e-6, size=10_000) * rng.choice([1, 1e3], size=10_000)
a[:3], b[:3] = [np.nan, np.inf, np.inf], [np.nan, np.inf, -np.inf]
assert (isclose(a, b, rtol=1e-5, atol=1e-8) == np.isclose(a, b, rtol=1e-5, atol=1e-8)).all()
print("agrees with np.isclose on", a.size, "pairs")
```

```text
agrees with np.isclose on 10000 pairs
```

How tight should a tolerance be? Tight enough that a real bug fails. A missing factor of 2 is a relative error of 0.5; float64 rounding in a short computation is around 1e-15 relative. Anything from 1e-10 to 1e-6 separates them comfortably. For float32 code (most deep learning) use about 1e-5.

### Step 4: random inputs, invariants, and NumPy's error mode

Hand-picked inputs only test the cases you thought of. Random inputs from a seeded generator test the ones you did not, and the seed makes a failure reproducible.

```python
rng = np.random.default_rng(0)
for trial in range(200):
    x = rng.integers(0, 4, size=rng.integers(1, 8)).astype(float)
    with np.errstate(invalid="ignore"):
        out = minmax_scale_buggy(x)
    if np.isnan(out).any():
        print(f"trial {trial}: fails on {x.tolist()}")
        break
```

```text
trial 1: fails on [0.0]
```

A one-element input is constant, so it fails. To find *where* a NaN appears in a longer computation, ask NumPy to raise instead of warn: inside `np.errstate(invalid="raise")`, the operation that creates the NaN raises `FloatingPointError`, and the traceback points at that line.

```python
with np.errstate(divide="raise", invalid="raise"):
    try:
        minmax_scale_buggy(np.array([2.0, 2.0]))
    except FloatingPointError as e:
        print("FloatingPointError:", e)
```

```text
FloatingPointError: invalid value encountered in divide
```

The fixed function should satisfy properties that we can check on every random input: outputs lie in [0, 1], and shifting or positively rescaling the input does not change the output.

```python
from sweng_ml import minmax_scale

rng = np.random.default_rng(1)
for _ in range(500):
    x = rng.normal(size=rng.integers(1, 20)) * 10.0 ** rng.integers(-3, 4)
    out = minmax_scale(x)
    assert ((0 <= out) & (out <= 1)).all()
    np.testing.assert_allclose(minmax_scale(3 * x + 7), out, atol=1e-9)
print("properties hold on 500 random inputs")
```

```text
properties hold on 500 random inputs
```

Note the `atol`: `3 * x + 7` is rounded, so values that should be exactly 0 may come out as 1e-16.

### Step 5: shrink a failing input

This median looks right and is right on every odd-length list:

```python
def median_buggy(xs):
    return sorted(xs)[len(xs) // 2]


rng = np.random.default_rng(1)
for trial in range(100):
    xs = rng.integers(0, 100, size=rng.integers(1, 12)).tolist()
    if median_buggy(xs) != np.median(xs):
        print(f"trial {trial}: fails on {xs}")
        break
```

```text
trial 0: fails on [51, 75, 95, 3, 14, 82]
```

`shrink` implements ddmin, a simplified delta debugging: split the input into chunks, keep one chunk alone if it still fails, otherwise drop one chunk if the rest still fails, otherwise split finer. Removing one element at a time would get stuck here, because every 5-element list has odd length and passes; keeping a 2-element chunk does not.

```python
from sweng_ml import shrink


def fails(v):
    return len(v) > 0 and median_buggy(v) != np.median(v)


small = shrink(xs, fails)
print(small, "buggy:", median_buggy(small), "true:", float(np.median(small)))
```

```text
[75, 95] buggy: 95 true: 85.0
```

Two elements make the bug obvious: an even-length list has two middle values and the median is their mean. Write `fails` so that it is False for inputs outside the function's contract (here the empty list, whose median is undefined), or the shrinker will happily "find" those.

### Step 6: check a gradient

Logistic regression with labels y ∈ {0, 1} has the mean loss L(w) = mean(log(1 + e^z) − y·z) with z = Xw, and gradient ∇L = Xᵀ(σ(z) − y)/n, where σ is the sigmoid. (The derivation is in [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md); here we only check it.) A common slip is to forget the 1/n.

```python
from sweng_ml import grad_check

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 3))
y = (rng.random(50) < 0.5).astype(float)
w0 = rng.normal(size=3)


def loss(w):
    z = X @ w
    return float(np.mean(np.logaddexp(0, z) - y * z))   # logaddexp(0, z) = log(1 + e^z), stably


def grad(w):
    return X.T @ (1 / (1 + np.exp(-(X @ w))) - y) / len(y)


def grad_buggy(w):
    return X.T @ (1 / (1 + np.exp(-(X @ w))) - y)        # forgot / n


print("correct:", grad_check(loss, grad, w0) < 1e-6)
print(f"buggy:   {grad_check(loss, grad_buggy, w0):.2f}")
```

```text
correct: True
buggy:   0.96
```

The buggy gradient is n = 50 times too large, so each relative error is (50 − 1)/(50 + 1) ≈ 0.96. The buggy gradient points in the right direction, just 50 times too far, so with a small enough learning rate training still lowers the loss, which is why the bug survives without a check. [8.4](../../08-deep-learning-core/04-autograd-from-scratch/README.md) checks a whole autograd engine this way.

### Step 7: type hints, checked at run time

Python accepts `"3" * 2` and returns `"33"`, so a number read from a config file as a string can travel far before anything breaks. Hints document the intent; the `typechecked` decorator in the module reads them with `typing.get_type_hints` and checks each argument when the function is called.

```python
from sweng_ml import typechecked


def scale_unchecked(x: float, times: int = 2) -> float:
    return x * times


@typechecked
def scale(x: float, times: int = 2) -> float:
    return x * times


print(repr(scale_unchecked("3")))   # hints alone enforce nothing
print(scale(1.5), scale(3))          # an int is accepted where a float is expected
try:
    scale("3")
except TypeError as e:
    print("TypeError:", e)
```

```text
'33'
3.0 6
TypeError: scale(): argument 'x' should be float, got str
```

Run-time checks cost time on every call, so production code usually relies on a static checker (Use it) plus explicit checks at the boundaries where outside data enters: loading a file, parsing a config, receiving a request.

### Step 8: log, do not print

A training run that takes hours needs a record: which settings, what the loss did, when something went wrong. `print` cannot be switched off or filtered by importance, and it mixes with the program's real output. The `logging` module gives every message a **level** (DEBUG < INFO < WARNING < ERROR < CRITICAL) and a **logger name**, and a handler decides where messages at or above a level go. Here the handler writes to a string so we can print it; normally it writes to the terminal or a file.

```python
import io
import logging
from sweng_ml import get_logger

buf = io.StringIO()
log = get_logger("train", stream=buf, level=logging.INFO)

w, lr = 0.0, 0.1
log.info("start: w=%.1f lr=%.2f", w, lr)
for epoch in range(1, 31):
    w -= lr * 2 * (w - 3)                 # gradient step on loss (w - 3)^2
    loss_value = (w - 3) ** 2
    log.debug("epoch %d loss %.6f", epoch, loss_value)   # hidden at level INFO
    if epoch % 10 == 0:
        log.info("epoch %d loss %.6f", epoch, loss_value)
if loss_value > 1e-4:
    log.warning("not converged: loss %.2e", loss_value)
print(buf.getvalue(), end="")
```

```text
INFO train: start: w=0.0 lr=0.10
INFO train: epoch 10 loss 0.103763
INFO train: epoch 20 loss 0.001196
INFO train: epoch 30 loss 0.000014
```

Each step multiplies w − 3 by 0.8, so the loss after k steps is 9 · 0.64ᵏ (0.1038 at k = 10). No warning appeared because the loss fell below 1e-4. Pass values as arguments (`log.info("loss %.4f", x)`) rather than pre-formatting with an f-string: the string is only built if the message is actually emitted. To see the per-epoch DEBUG lines, change one argument (`level=logging.DEBUG`), not the code.

### Step 9: profile before you optimize

Guessing which line is slow is usually wrong. A **profiler** counts calls and time per function. Here is a pairwise-distance function written with Python loops, as you might first write a k-nearest-neighbours search:

```python
import math
from sweng_ml import profile_calls, Timer


def euclid(a, b):
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def pairwise_loops(rows):
    n = len(rows)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            D[i][j] = D[j][i] = euclid(rows[i], rows[j])
    return D


Xp = np.random.default_rng(0).normal(size=(200, 16))
_, calls = profile_calls(pairwise_loops, Xp.tolist())
print({name: calls[name] for name in ["pairwise_loops", "euclid", "<built-in method math.sqrt>"]})
print("calls to euclid:", calls["euclid"], "= 200*199/2 =", 200 * 199 // 2)
```

```text
{'pairwise_loops': 1, 'euclid': 19900, '<built-in method math.sqrt>': 19900}
calls to euclid: 19900 = 200*199/2 = 19900
```

cProfile names functions written in C, such as `math.sqrt`, as `<built-in method ...>`. Almost all the time is inside the 19,900 calls to `euclid` and the generator they run. The fix is to remove the Python loop entirely, using ‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b for all pairs at once:

```python
def pairwise_numpy(X):
    sq = (X ** 2).sum(axis=1)
    D2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    return np.sqrt(np.maximum(D2, 0.0))        # rounding can make D2 slightly negative


with Timer() as t_loop:
    D_loop = np.array(pairwise_loops(Xp.tolist()))
with Timer() as t_np:
    D_np = pairwise_numpy(Xp)
print(f"loops {t_loop.seconds:.3f} s, numpy {t_np.seconds:.4f} s")
```

The times vary by machine; the NumPy version is typically 10 to 100 times faster. Now the test, and a lesson about tolerances:

```python
off_diag = ~np.eye(200, dtype=bool)
np.testing.assert_allclose(D_np[off_diag], D_loop[off_diag], rtol=1e-10)
print("off-diagonal entries agree to 1e-10")
print("diagonal exactly 0:", bool((np.diag(D_np) == 0).all()))
print("diagonal below 1e-6:", bool((np.abs(np.diag(D_np)) < 1e-6).all()))
```

```text
off-diagonal entries agree to 1e-10
diagonal exactly 0: False
diagonal below 1e-6: True
```

The diagonal should be 0 but the fast formula computes ‖a‖² + ‖a‖² − 2a·a, a difference of two numbers near 30 that cancel ([1.7](../07-floating-point/README.md)). A rounding error of about 1e-15 survives, and its square root is around 1e-8 to 1e-7. (Which entries are hit depends on your CPU's arithmetic, but some almost always are.) A test with `rtol` only would fail on these entries; the cure is either `atol` for values that should be zero or setting the diagonal to 0 explicitly. Speedups that change the arithmetic always deserve a test against the slow, obvious version.

## Use it

### pytest

Real projects put tests in files named `test_*.py` and run `pytest`. It discovers the tests, rewrites `assert` so a failure shows the values involved, and adds tools you would otherwise write by hand: `pytest.approx` for tolerances, `pytest.raises` for expected errors, `@pytest.mark.parametrize` to run one test on many inputs, and **fixtures**, functions whose return value is passed to any test that names them as an argument (`tmp_path` is a built-in fixture giving a fresh temporary folder).

```python
import pathlib
import tempfile
import textwrap

import pytest

test_code = textwrap.dedent('''
    import numpy as np
    import pytest
    from sweng_ml import minmax_scale, mse

    @pytest.fixture
    def column():
        return np.array([3.0, 1.0, 2.0])

    def test_minmax_range(column):
        assert minmax_scale(column).tolist() == [1.0, 0.0, 0.5]

    @pytest.mark.parametrize("x", [[5.0], [2.0, 2.0], [0.0, 0.0, 0.0]])
    def test_minmax_constant(x):
        assert minmax_scale(np.array(x)).tolist() == [0.0] * len(x)

    def test_mse_value():
        assert mse(np.array([0.1, 0.2]), np.array([0.0, 0.0])) == pytest.approx(0.025)

    def test_mse_shape_error():
        with pytest.raises(ValueError, match="shape mismatch"):
            mse(np.zeros((3, 1)), np.zeros(3))

    def test_save_and_load(tmp_path, column):
        np.save(tmp_path / "col.npy", column)
        assert (np.load(tmp_path / "col.npy") == column).all()
''')

with tempfile.TemporaryDirectory() as d:
    path = pathlib.Path(d) / "test_scaling_demo.py"
    path.write_text(test_code)
    exit_code = pytest.main(["-q", "-p", "no:cacheprovider", str(path)])
print("pytest exit code:", int(exit_code))
```

pytest prints a dot per passing test and a line like `7 passed in 0.05s` (the time varies), and the exit code is 0 when everything passed. One function with `parametrize` over three inputs counts as three tests. From a terminal you would run:

```bash
python -m pytest tests/                # all tests in the folder
python -m pytest tests/ -k minmax      # only tests whose name contains "minmax"
python -m pytest tests/ -x --pdb       # stop at the first failure and open the debugger there
```

`numpy.testing.assert_allclose(actual, desired, rtol, atol)` is the array version of `approx` and prints how many elements mismatch and by how much; `torch.testing.assert_close` does the same for tensors, with defaults chosen by dtype. The [Hypothesis](https://hypothesis.readthedocs.io) library does Steps 4 and 5 properly (input strategies, shrinking, a database of past failures); it is not in this book's requirements, so install it if you want it.

### Static type checking

mypy (or pyright) reads your hints and reports calls that cannot be right, without running anything. It is not in the book's requirements; it is optional:

```bash
pip install mypy
mypy src/
```

It would flag `scale("3")` above, and a function that promises `-> float` but can return `None`. NumPy arrays can be hinted as `np.ndarray` or, more precisely, `numpy.typing.NDArray[np.float64]`; no mainstream checker verifies shapes, so keep the shape checks of Step 1.

### Debugging

Read a traceback from the bottom: the last line is the exception, the lines above it are the calls that led there, innermost last. To stop inside running code and look around, put `breakpoint()` on a line; Python then opens pdb, the standard debugger.

```python
# no-run: interactive, opens a debugger prompt
def train_step(w, X, y):
    z = X @ w
    breakpoint()              # execution pauses here
    return z
```

At the `(Pdb)` prompt the most useful commands are `p expr` (print an expression, such as `p z.shape`), `n` (next line), `s` (step into a call), `c` (continue), `w` (where: show the stack), `u`/`d` (move up or down the stack) and `q` (quit). `python -m pdb -c continue script.py` runs a script and stops at the line that crashes (post-mortem); in Jupyter, the `%debug` magic does the same after an exception. Setting the environment variable `PYTHONBREAKPOINT=0` disables every `breakpoint()` call.

### Profiling

```bash
python -m cProfile -s cumtime train.py | head -25     # whole script, sorted by cumulative time
```

In code, `cProfile.Profile().runcall(f, ...)` and `pstats.Stats(profiler).sort_stats("cumulative").print_stats(10)` print the top ten functions. `tottime` is time spent in the function itself, `cumtime` includes everything it calls. For one-line timings use `timeit` (`%timeit` in Jupyter), which repeats a statement many times and reports a typical time. For PyTorch on a GPU, use `torch.profiler`, since GPU work runs asynchronously and a Python-level timer would measure only the launch.

### Project layout

A small ML project that others (including you in six months) can run:

```text
my-project/
  pyproject.toml          name, dependencies, tool settings (pytest, mypy)
  README.md               how to install, train, evaluate
  src/myproject/          importable code: data loading, features, model, training
  tests/                  test_*.py, fast, no network, small synthetic data
  configs/                hyperparameters as YAML or TOML, one file per experiment
  scripts/                thin command-line entry points that call src/
  notebooks/              exploration only; move anything reused into src/
  data/                   not committed to git; documented in README.md
```

The rules behind it: code you reuse lives in an importable package, not in notebooks; settings live in config files, not edited constants; every random seed is set from the config; tests run in seconds so you run them on every change, and in continuous integration (CI) on every push. Breck et al. (2017) turn these habits, and the data and monitoring checks that production adds, into a scored rubric of 28 tests ([Breck et al. 2017](#references)). [Part 14](../../14-ml-production/01-reproducibility/README.md) builds on this with reproducibility, versioning and CI for models.

## Common mistakes

- **Tests that only check the code runs.** `model.fit(X, y)` without an assert proves nothing. Compare with a reference, a hand-computed value or a property.
- **Wrong tolerance.** `==` on computed floats fails at random; `rtol` alone fails on values that should be 0 (Step 9); a tolerance of 1e-2 lets a missing factor of 1.01 through. Choose it from what a real bug would change.
- **Unseeded random tests.** A test that fails once in fifty runs and cannot be reproduced is worse than no test. Seed every generator and print the failing input.
- **A bare `except:` or `except Exception: pass`.** It turns a loud failure back into a silent one. Catch the specific exception you expect, and only where you can do something about it.
- **Validating inputs with `assert`.** `python -O` strips `assert` statements, so a check that guards user input silently disappears. Use `if ...: raise ValueError(...)` at boundaries, as this chapter's `mse` does, and keep `assert` for tests and internal invariants.
- **Optimizing before profiling.** Rewriting the function you suspect, when 90% of the time is in data loading, wastes the afternoon. Measure, change one thing, test, measure again.

## Summary

- ML bugs usually produce plausible numbers, not crashes; tests and boundary checks are how you make them loud.
- Test against a closed form, a trusted library, or a property; use random seeded inputs and shrink failures to a minimal case.
- Compare floats with |actual − desired| ≤ atol + rtol·|desired|; know each tool's defaults and use atol near zero.
- Check every hand-written gradient against central differences; a correct one agrees to about 1e-8 in float64.
- Type hints document and enable static checking but are not enforced at run time; `logging` with levels replaces `print`; profile with cProfile before optimizing, and test the fast version against the slow one.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- van Rossum, G., Lehtosalo, J., Langa, Ł. (2014). PEP 484: Type Hints. https://peps.python.org/pep-0484/
- Claessen, K., Hughes, J. (2000). QuickCheck: a lightweight tool for random testing of Haskell programs. *Proceedings of ICFP 2000*, 268–279. https://doi.org/10.1145/351240.351266
- Zeller, A., Hildebrandt, R. (2002). Simplifying and isolating failure-inducing input. *IEEE Transactions on Software Engineering*, 28(2), 183–200. https://doi.org/10.1109/32.988498
- Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., Dennison, D. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28*.
- Breck, E., Cai, S., Nielsen, E., Salib, M., Sculley, D. (2017). The ML test score: A rubric for ML production readiness and technical debt reduction. *2017 IEEE International Conference on Big Data*, 1123–1132. https://doi.org/10.1109/BigData.2017.8258038
- pytest documentation: how to use fixtures, parametrize, and `approx`. https://docs.pytest.org
- Python Software Foundation. `logging`, `cProfile` and `pdb` modules. https://docs.python.org/3/library/logging.html, https://docs.python.org/3/library/profile.html, https://docs.python.org/3/library/pdb.html
- NumPy documentation. `numpy.isclose`, `numpy.testing.assert_allclose`, `numpy.errstate`. https://numpy.org/doc/stable/
