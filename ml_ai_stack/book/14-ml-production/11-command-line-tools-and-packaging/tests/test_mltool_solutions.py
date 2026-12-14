"""Tests for the exercise solutions of chapter 14.11."""
import argparse
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from mltool.client import CallError  # noqa: E402
from mltool_solutions import (call_with_retries, describe_csv, lint_with_config, positive_float,  # noqa: E402
                              threshold_verdict)


def test_positive_float_in_an_argparse_parser(capsys):
    p = argparse.ArgumentParser(prog="t")
    p.add_argument("--threshold", type=positive_float)
    assert p.parse_args(["--threshold", "170.5"]).threshold == 170.5
    for bad in ("abc", "-1", "0", "nan", "inf"):
        with pytest.raises(SystemExit) as e:
            p.parse_args(["--threshold", bad])
        assert e.value.code == 2
    assert "must be a finite number above 0" in capsys.readouterr().err


def test_threshold_verdict():
    assert threshold_verdict(170.0, 170.0) == "above" and threshold_verdict(169.99, 170.0) == "below"


def test_describe_csv(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("w,city\n60,a\n80,b\n100,a\n")
    d = describe_csv(p)
    assert d == {"rows": 3, "columns": {"w": {"min": 60.0, "mean": 80.0, "max": 100.0}, "city": {"distinct": 2}}}
    p.write_text("w\n")
    assert describe_csv(p) == {"rows": 0, "columns": {}}


def test_lint_with_config(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(",x,y\n0,1,a\n1,2,3\n")
    base = lint_with_config(p, "")
    assert sorted((f.check, f.level) for f in base) == [("mixed_types", "error"), ("unnamed_column", "warning")]
    cfg = '[checks]\nmixed_types = "off"\nunnamed_column = "error"\n'
    out = lint_with_config(p, cfg)
    assert [(f.check, f.level) for f in out] == [("unnamed_column", "error")]
    with pytest.raises(ValueError, match="unknown check"):
        lint_with_config(p, '[checks]\nbogus = "off"\n')
    with pytest.raises(ValueError, match="must be off"):
        lint_with_config(p, '[checks]\nmixed_types = "maybe"\n')


def test_call_with_retries_backoff_and_which_errors_retry():
    delays = []
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise CallError("the server failed (HTTP 503); retry later")
        return {"ok": True}

    assert call_with_retries(flaky, retries=3, sleep=delays.append) == {"ok": True}
    assert delays == [0.5, 1.0] and attempts["n"] == 3

    def always_down():
        raise CallError("no answer within 1 s (see --timeout)")

    delays.clear()
    with pytest.raises(CallError):
        call_with_retries(always_down, retries=2, sleep=delays.append)
    assert delays == [0.5, 1.0]

    calls = []

    def bad_token():
        calls.append(1)
        raise CallError("authentication failed: the token is missing or not valid")

    with pytest.raises(CallError):
        call_with_retries(bad_token, retries=5, sleep=delays.append)
    assert len(calls) == 1                                   # a 4xx is not retried
