"""Solutions to the exercises of chapter 14.11. Tested by tests/test_mltool_solutions.py.

Written answers are in the docstrings."""
from __future__ import annotations

import argparse
import csv
import math
import tomllib
from collections.abc import Callable
from pathlib import Path

from mltool.client import CallError
from mltool.lint import Finding, lint_csv


# Exercise 1 -----------------------------------------------------------------

def positive_float(text: str) -> float:
    """argparse `type=` for a threshold: a finite number above zero, else a usage error (exit code 2).

    Raising argparse.ArgumentTypeError makes argparse print the usage and the message and exit with 2,
    the same as for a value that is not a number at all."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} must be a finite number above 0")
    return value


def threshold_verdict(prediction: float, threshold: float) -> str:
    """'above' when prediction >= threshold, else 'below' (the boundary counts as above)."""
    return "above" if prediction >= threshold else "below"


# Exercise 2 -----------------------------------------------------------------

def describe_csv(path: str | Path) -> dict:
    """Rows, and for each fully numeric column its min, mean and max; other columns list their distinct count.

    A `describe` subcommand would print this dict as text or JSON and return 0."""
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict = {"rows": len(rows), "columns": {}}
    for name in (rows[0] if rows else {}):
        col = [r[name] for r in rows]
        try:
            nums = [float(v) for v in col]
        except ValueError:
            out["columns"][name] = {"distinct": len(set(col))}
        else:
            out["columns"][name] = {"min": min(nums), "mean": sum(nums) / len(nums), "max": max(nums)}
    return out


# Exercise 3 -----------------------------------------------------------------

def lint_with_config(path: str | Path, config_text: str) -> list[Finding]:
    """Run the linter, then apply a TOML config such as

        [checks]
        mixed_types = "off"          # drop these findings
        unnamed_column = "error"     # raise or lower the level

    Allowed values: "off", "warning", "error". Unknown check names or values raise ValueError."""
    known = {"all_null", "unnamed_column", "embedded_newline", "duplicate_header", "mixed_types", "empty_file"}
    config = tomllib.loads(config_text).get("checks", {})
    for check, setting in config.items():
        if check not in known:
            raise ValueError(f"unknown check {check!r}")
        if setting not in ("off", "warning", "error"):
            raise ValueError(f"{check}: setting must be off, warning or error, got {setting!r}")
    out = []
    for f in lint_csv(path):
        setting = config.get(f.check)
        if setting == "off":
            continue
        out.append(Finding(setting, f.check, f.message, f.row, f.column) if setting else f)
    return out


# Exercise 4 -----------------------------------------------------------------

def call_with_retries(call: Callable[[], dict], retries: int, sleep: Callable[[float], None],
                      base_delay: float = 0.5) -> dict:
    """Run `call`, retrying only failures worth retrying, with exponential backoff.

    A CallError whose message starts with 'the server failed' or 'no answer' (a 5xx or a timeout) is
    retried up to `retries` times, waiting base_delay, 2 * base_delay, 4 * base_delay, ... A 4xx
    error (bad input, bad token) is never retried: repeating the same request cannot fix it, and
    retrying a rejected login can lock an account. `sleep` is passed in so tests need no real waiting."""
    attempt = 0
    while True:
        try:
            return call()
        except CallError as e:
            retryable = str(e).startswith(("the server failed", "no answer"))
            if not retryable or attempt >= retries:
                raise
            sleep(base_delay * 2 ** attempt)
            attempt += 1
