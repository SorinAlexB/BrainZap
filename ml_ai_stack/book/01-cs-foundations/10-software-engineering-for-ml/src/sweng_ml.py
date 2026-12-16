"""Small from-scratch tools for testing, type checking, debugging and profiling ML code.

Chapter 1.10. Each tool is a simplified version of something the standard
toolbox does better (pytest, numpy.testing, mypy, cProfile); writing them once
shows what those tools actually check.
"""
from __future__ import annotations

import functools
import inspect
import logging
import sys
import time
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# A silent bug and its fix
# ---------------------------------------------------------------------------


def mse_buggy(y_true, y_pred) -> float:
    """Mean squared error with no input checks: wrong, silently, on shape mismatch."""
    return float(np.mean((y_true - y_pred) ** 2))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error that refuses inputs of different shapes or size 0."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("mse of empty arrays is undefined")
    return float(np.mean((y_true - y_pred) ** 2))


def minmax_scale_buggy(x: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]. Bug: a constant input divides 0 by 0."""
    x = np.asarray(x, dtype=float)
    return (x - x.min()) / (x.max() - x.min())


def minmax_scale(x: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant input maps to all zeros (scikit-learn's convention)."""
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()
    if span == 0:
        return np.zeros_like(x)
    return (x - x.min()) / span


# ---------------------------------------------------------------------------
# Comparing floats
# ---------------------------------------------------------------------------


def isclose(actual, desired, rtol: float = 1e-7, atol: float = 0.0) -> np.ndarray:
    """Elementwise |actual - desired| <= atol + rtol * |desired|, NumPy's rule.

    `desired` is the trusted reference, so the rule is not symmetric. NaNs are
    never close; equal infinities are.
    """
    a = np.asarray(actual, dtype=float)
    d = np.asarray(desired, dtype=float)
    finite = np.isfinite(a) & np.isfinite(d)
    with np.errstate(invalid="ignore"):
        rule = np.abs(a - d) <= atol + rtol * np.abs(d)
    return np.where(finite, rule, a == d)


# ---------------------------------------------------------------------------
# A twenty-line test runner
# ---------------------------------------------------------------------------


@dataclass
class TestReport:
    """Names of passed tests, and failed tests with their error messages."""
    passed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        return f"{len(self.passed)} passed, {len(self.failed)} failed"


TestReport.__test__ = False  # tell pytest this class is not a test


def run_tests(namespace: dict[str, Any]) -> TestReport:
    """Call every callable whose name starts with `test_`, in definition order.

    A test passes if it returns without raising. This is the core of what
    pytest does; pytest adds discovery across files, fixtures, parametrize and
    readable reports of failed asserts.
    """
    report = TestReport()
    for name, obj in list(namespace.items()):
        if not (name.startswith("test_") and callable(obj)):
            continue
        try:
            obj()
        except Exception as e:  # noqa: BLE001 - a runner must catch everything
            report.failed[name] = f"{type(e).__name__}: {e}"
        else:
            report.passed.append(name)
    return report


run_tests.__test__ = False


# ---------------------------------------------------------------------------
# Checking type hints at run time
# ---------------------------------------------------------------------------


def matches_hint(value: Any, hint: Any) -> bool:
    """True if `value` fits the type hint `hint`.

    Handles plain classes, None, Any, unions (`int | None`) and generic
    containers such as `list[float]`, for which only the outer type is checked.
    Following PEP 484, an int is accepted where a float is expected.
    """
    if hint is Any:
        return True
    if hint is None or hint is type(None):
        return value is None
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        return any(matches_hint(value, h) for h in typing.get_args(hint))
    if origin is not None:
        return isinstance(value, origin)
    if hint is float:
        return isinstance(value, (int, float))
    if isinstance(hint, type):
        return isinstance(value, hint)
    raise TypeError(f"unsupported type hint: {hint!r}")


def typechecked(func: Callable) -> Callable:
    """Decorator: raise TypeError when an argument or the result breaks its hint."""
    hints = typing.get_type_hints(func)
    sig = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        for name, value in bound.arguments.items():
            if name in hints and not matches_hint(value, hints[name]):
                raise TypeError(f"{func.__name__}(): argument {name!r} should be "
                                f"{_hint_name(hints[name])}, got {type(value).__name__}")
        result = func(*args, **kwargs)
        if "return" in hints and not matches_hint(result, hints["return"]):
            raise TypeError(f"{func.__name__}(): return value should be "
                            f"{_hint_name(hints['return'])}, got {type(result).__name__}")
        return result

    return wrapper


def _hint_name(hint: Any) -> str:
    return hint.__name__ if isinstance(hint, type) else str(hint)


# ---------------------------------------------------------------------------
# Debugging: shrink a failing input
# ---------------------------------------------------------------------------


def shrink(items: list, fails: Callable[[list], bool]) -> list:
    """Return a small sublist of `items` that still makes `fails` return True.

    The ddmin algorithm of Zeller and Hildebrandt (2002): split the input into
    n chunks; keep a single chunk if it still fails, else drop a chunk if the
    rest still fails, else split finer. The result is 1-minimal: if it has two
    or more elements, removing any one of them makes the failure disappear.
    """
    current = list(items)
    if not fails(current):
        raise ValueError("the input does not fail, so there is nothing to shrink")
    n = 2
    while len(current) >= 2:
        bounds = [k * len(current) // n for k in range(n + 1)]
        chunks = [current[bounds[k]:bounds[k + 1]] for k in range(n)]
        for chunk in chunks:                      # 1. does one chunk alone fail?
            if fails(chunk):
                current, n = chunk, 2
                break
        else:
            for k in range(n):                    # 2. does dropping one chunk still fail?
                rest = [x for j, c in enumerate(chunks) if j != k for x in c]
                if fails(rest):
                    current, n = rest, max(n - 1, 2)
                    break
            else:
                if n >= len(current):             # 3. already at single elements: done
                    break
                n = min(2 * n, len(current))      # split finer
    return current


# ---------------------------------------------------------------------------
# Gradient checking
# ---------------------------------------------------------------------------


def numerical_grad(f: Callable[[np.ndarray], float], x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference gradient of a scalar function f at x."""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = h
        g.flat[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def grad_check(f: Callable[[np.ndarray], float], grad_f: Callable[[np.ndarray], np.ndarray],
               x: np.ndarray, h: float = 1e-6) -> float:
    """Largest relative error between grad_f(x) and a numerical gradient.

    Relative error is |a - n| / max(|a| + |n|, 1e-12), elementwise. With
    float64 and central differences, a correct gradient gives about 1e-8 or
    less; a wrong one gives something near 1e-1 or larger.
    """
    a = np.asarray(grad_f(x), dtype=float)
    n = numerical_grad(f, x, h)
    return float(np.max(np.abs(a - n) / np.maximum(np.abs(a) + np.abs(n), 1e-12)))


# ---------------------------------------------------------------------------
# Logging and profiling
# ---------------------------------------------------------------------------


def get_logger(name: str, stream: typing.TextIO | None = None, level: int = logging.INFO) -> logging.Logger:
    """A logger that writes 'LEVEL name: message' lines to `stream` (stderr if None).

    Calling it again with the same name replaces the handler instead of adding
    a second one, which would print every message twice.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


class Timer:
    """Context manager that measures wall-clock time with time.perf_counter.

    >>> with Timer() as t:
    ...     _ = sum(range(1000))
    >>> t.seconds >= 0
    True
    """

    def __enter__(self) -> "Timer":
        self.seconds = 0.0
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = time.perf_counter() - self._t0


def _cprofile_name(fn: Any) -> str:
    """Name a function written in C the way cProfile does."""
    owner = getattr(fn, "__self__", None)
    if owner is None or isinstance(owner, types.ModuleType):
        module = getattr(fn, "__module__", None)
        return f"<built-in method {module + '.' if module else ''}{fn.__name__}>"
    return f"<method '{fn.__name__}' of '{type(owner).__name__}' objects>"


def profile_calls(func: Callable, *args, **kwargs) -> tuple[Any, dict[str, int]]:
    """Run func and count calls per function name. Return (result, {name: calls}).

    Call counts are deterministic, unlike times, so they are what tests and
    this book's printed output rely on. Names follow cProfile's convention,
    including `<built-in method math.sqrt>` for functions written in C.

    Since Python 3.12 cProfile listens through `sys.monitoring`, which sees every
    thread. Inside a Jupyter kernel, whose background threads keep running
    Python code, their calls leak into the profile and can corrupt the counts.
    `sys.setprofile` hooks only the calling thread, so the counts here stay exact.
    """
    calls: dict[str, int] = {}

    def hook(frame, event, arg):
        if event == "call":
            name = frame.f_code.co_name
        elif event == "c_call":
            name = _cprofile_name(arg)
        else:
            return
        calls[name] = calls.get(name, 0) + 1

    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        result = func(*args, **kwargs)
    finally:
        sys.setprofile(previous)
    calls.pop("<built-in method sys.setprofile>", None)
    return result, calls
