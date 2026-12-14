import io
import json
import logging
import trace

import pytest

from sweng_extras import (JsonFormatter, LineCoverage, configure_logging, coverage_report,
                          lint_source, remove_handlers, run_tasks)

# ------------------------------------------------------------------ task runner


def _tasks(log):
    return {
        "install": ([], lambda: log.append("install")),
        "lint": (["install"], lambda: log.append("lint")),
        "test": (["install"], lambda: log.append("test")),
        "all": (["lint", "test"], lambda: log.append("all")),
    }


def test_run_tasks_order_and_once():
    log = []
    order = run_tasks(_tasks(log), "all")
    assert order == ["install", "lint", "test", "all"]
    assert log == order                       # install ran once although two tasks need it


def test_run_tasks_skips_tasks_already_run():
    log = []
    ran = ["install"]
    run_tasks(_tasks(log), "lint", ran)
    assert log == ["lint"] and ran == ["install", "lint"]


def test_run_tasks_errors():
    with pytest.raises(ValueError, match="unknown task"):
        run_tasks(_tasks([]), "deploy")
    with pytest.raises(ValueError, match="cycle"):
        run_tasks({"a": (["b"], lambda: None), "b": (["a"], lambda: None)}, "a")


# ------------------------------------------------------------------ linter

def test_lint_finds_undefined_name_and_unused_import():
    bad = "import numpy as np\nimport os\n\ndef scale(x):\n    return np.asarray(x) / maximum\n"
    assert lint_source(bad) == [(2, "F401", "'os' imported but unused"),
                                (5, "F821", "undefined name 'maximum'")]


def test_lint_clean_code_has_no_findings():
    clean = ("import math\nfrom collections import Counter\n\n"
             "def f(xs, k=2):\n    c = Counter(xs)\n    try:\n        return [math.sqrt(v) ** k for v in c.values()]\n"
             "    except ValueError as err:\n        raise RuntimeError(str(err)) from err\n")
    assert lint_source(clean) == []


def test_lint_dotted_import_and_builtins():
    assert lint_source("import os.path\nprint(os.path.sep, len([]))\n") == []
    assert lint_source("import os.path\n") == [(1, "F401", "'os.path' imported but unused")]


# ------------------------------------------------------------------ coverage

SRC = '''def normalize(v, total):
    if total > 0:
        v = v / total
    return v


def unused(x):
    return x + 1
'''


def test_coverage_counts_and_missed_lines():
    r = coverage_report(SRC, "<mod>", lambda ns: ns["normalize"](2, 4))
    assert r["missed"] == [8] and r["total"] == 6
    assert r["percent"] == pytest.approx(100 * 5 / 6)


def test_full_line_coverage_can_miss_a_branch():
    def run(ns):
        ns["normalize"](2, 4)
        ns["unused"](1)

    r = coverage_report(SRC, "<mod>", run)
    assert r["percent"] == 100.0
    assert (2, 3) in r["arcs"] and (2, 4) not in r["arcs"]     # the skipped-if jump never happened
    r2 = coverage_report(SRC, "<mod>", lambda ns: (ns["normalize"](2, 4), ns["normalize"](2, 0)))
    assert (2, 4) in r2["arcs"]


def test_coverage_matches_standard_library_trace(tmp_path):
    path = tmp_path / "covmod.py"
    path.write_text(SRC)
    code = compile(SRC, str(path), "exec")

    def go():
        ns = {"__name__": "covmod", "__file__": str(path)}   # trace needs __file__
        exec(code, ns)
        ns["normalize"](2, 4)

    tracer = trace.Trace(count=True, trace=False)
    tracer.runfunc(go)
    std = {ln for (fn, ln) in tracer.results().counts if fn == str(path)}
    ours = LineCoverage(str(path))
    with ours:
        go()
    assert ours.lines == std


# ------------------------------------------------------------------ logging

def test_two_handlers_get_different_records():
    console, logfile = io.StringIO(), io.StringIO()
    handlers = configure_logging(console, logfile)
    try:
        logging.getLogger("app.data").debug("detail")
        logging.getLogger("app.data").warning("careful")
    finally:
        remove_handlers(handlers)
        logging.getLogger().setLevel(logging.WARNING)
    assert console.getvalue() == "WARNING careful\n"
    lines = logfile.getvalue().splitlines()
    assert len(lines) == 2 and "app.data DEBUG detail" in lines[0]


def test_child_logger_level_silences_noisy_library():
    console, logfile = io.StringIO(), io.StringIO()
    handlers = configure_logging(console, logfile)
    noisy = logging.getLogger("noisylib")
    try:
        noisy.debug("chatter")
        noisy.setLevel(logging.ERROR)
        noisy.debug("more chatter")
        noisy.error("real problem")
    finally:
        noisy.setLevel(logging.NOTSET)
        remove_handlers(handlers)
        logging.getLogger().setLevel(logging.WARNING)
    assert logfile.getvalue().count("chatter") == 1 and "real problem" in logfile.getvalue()


def test_exception_logs_traceback_and_bad_format_does_not_raise():
    logfile, errs = io.StringIO(), io.StringIO()
    log = logging.getLogger("tb_test")
    handler = logging.StreamHandler(logfile)
    log.addHandler(handler)
    log.propagate = False
    try:
        try:
            1 / 0
        except ZeroDivisionError:
            log.exception("division failed")
        old, logging.raiseExceptions = logging.raiseExceptions, True
        import contextlib
        with contextlib.redirect_stderr(errs):
            log.warning("count %d", "abc")           # wrong type for %d
            log.warning("still running")
        logging.raiseExceptions = old
    finally:
        log.removeHandler(handler)
    text = logfile.getvalue()
    assert "Traceback (most recent call last)" in text and text.rstrip().endswith("still running")
    assert "Logging error" in errs.getvalue()
    with pytest.raises(TypeError):
        "count %d" % "abc"


def test_json_formatter_one_object_per_line():
    buf = io.StringIO()
    log = logging.getLogger("json_test")
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    log.addHandler(h)
    log.propagate = False
    log.setLevel(logging.INFO)
    try:
        log.info("trained", extra={"fields": {"epoch": 3, "loss": 0.5}})
        try:
            {}["k"]
        except KeyError:
            log.exception("lookup failed")
    finally:
        log.removeHandler(h)
    rows = [json.loads(line) for line in buf.getvalue().splitlines()]
    assert rows[0] == {"level": "INFO", "logger": "json_test", "message": "trained", "epoch": 3, "loss": 0.5}
    assert rows[1]["exception"] == "KeyError: 'k'"


def test_exercise_unused_variables():
    from sweng_ml_solutions import unused_variables
    src = "def f(x):\n    scale = x.std()\n    _tmp = 1\n    return x\n"
    assert unused_variables(src) == [(2, "F841", "local variable 'scale' assigned but never used")]
    assert unused_variables("def f(x):\n    y = x + 1\n    return y\n") == []
    nested = "def outer(x):\n    k = 2\n    def inner(v):\n        return v * k\n    return inner\n"
    assert unused_variables(nested) == []
