"""Tests for chapter 14.11: the mltool package, its linter, client, handler and entry point."""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parent / "06-model-serving" / "src"))
sys.path.insert(0, str(HERE.parent / "07-edge-deployment" / "src"))

from mltool import handler as fn  # noqa: E402
from mltool import mlib  # noqa: E402
from mltool.cli import main  # noqa: E402
from mltool.client import CallError, call_endpoint  # noqa: E402
from mltool.demoserver import TokenModelServer  # noqa: E402
from mltool.entrypoint import console_scripts, load_entry_point  # noqa: E402
from mltool.lint import lint_csv, lint_rows  # noqa: E402
from serving import ModelServer  # noqa: E402


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("mltool")
    mlib.make_demo_csv(d / "data.csv")
    mlib.retrain(d / "data.csv", "height", d / "model.joblib")
    return d


def run_module(*args, cwd, **kw):
    env = {**os.environ, "PYTHONPATH": str(HERE / "src")}
    env.update(kw)
    return subprocess.run([sys.executable, "-m", "mltool", *args], capture_output=True, text=True, cwd=cwd, env=env)


# ------------------------------------------------------------------ library and the scaler bug

def test_retrain_and_predict_roundtrip(workdir):
    bundle = mlib.load_model(workdir / "model.joblib")
    assert bundle["features"] == ["weight"] and bundle["target"] == "height"
    lo, hi = mlib.predict(bundle, [60.0]), mlib.predict(bundle, [90.0])
    assert hi > lo                                           # taller at higher weight, as generated
    assert mlib.predict(bundle, [75.0]) == pytest.approx(170, abs=1.5)
    with pytest.raises(ValueError, match="expected 1 values"):
        mlib.predict(bundle, [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        mlib.predict(bundle, [float("nan")])
    with pytest.raises(FileNotFoundError):
        mlib.load_model(workdir / "missing.joblib")


def test_refit_scaler_bug_gives_one_constant_prediction(workdir):
    X, y, _ = mlib.read_xy(workdir / "data.csv", "height")
    wrong = {mlib.predict_refit_buggy(X, y, [w]) for w in (40.0, 75.0, 120.0)}
    assert len(wrong) == 1                                    # the same answer for every input
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    ridge = Ridge(alpha=1.0).fit(StandardScaler().fit_transform(X), y)
    assert wrong.pop() == pytest.approx(float(ridge.intercept_))
    right = {round(mlib.predict(mlib.load_model(workdir / "model.joblib"), [w]), 3) for w in (40.0, 75.0, 120.0)}
    assert len(right) == 3


def test_read_xy_errors(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("a,b\n1,2\n3,x\n")
    with pytest.raises(ValueError, match="non-numeric"):
        mlib.read_xy(p, "b")
    with pytest.raises(ValueError, match="no column named"):
        mlib.read_xy(p, "zzz")
    p.write_text("a,b\n")
    with pytest.raises(ValueError, match="no data rows"):
        mlib.read_xy(p, "b")


# ------------------------------------------------------------------ command line

def test_main_exit_codes_and_streams(workdir, capsys):
    model = str(workdir / "model.joblib")
    assert main(["predict", "--weight", "80", "--model", model]) == 0
    out = capsys.readouterr()
    assert out.out.startswith("predicted height: ") and out.err == ""
    assert main(["predict", "--weight", "80", "--model", model, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["unit"] == "kg" and payload["weight"] == 80.0
    assert main(["predict", "--weight", "abc"]) == 2                      # usage error
    err = capsys.readouterr().err
    assert "invalid float value" in err
    assert main(["predict", "--weight", "5", "--unit", "stone"]) == 2     # not in choices
    assert main([]) == 2
    assert main(["predict", "--weight", "80", "--model", str(workdir / "nope.joblib")]) == 1
    captured = capsys.readouterr()
    assert "model file not found" in captured.err and captured.out == ""
    assert main(["--help"]) == 0


def test_pounds_are_converted(workdir, capsys):
    model = str(workdir / "model.joblib")
    main(["predict", "--weight", "100", "--unit", "kg", "--model", model, "--json"])
    kg = json.loads(capsys.readouterr().out)["height"]
    main(["predict", "--weight", str(100 * 2.20462), "--unit", "lb", "--model", model, "--json"])
    lb = json.loads(capsys.readouterr().out)["height"]
    assert kg == pytest.approx(lb, abs=0.01)


def test_subprocess_module_invocation(workdir):
    ok = run_module("predict", "--weight", "70", "--model", str(workdir / "model.joblib"), cwd=workdir)
    assert ok.returncode == 0 and ok.stdout.startswith("predicted height") and ok.stderr == ""
    bad = run_module("predict", "--weight", "x", cwd=workdir)
    assert bad.returncode == 2 and "usage:" in bad.stderr and bad.stdout == ""
    missing = run_module("predict", "--weight", "70", "--model", "nope.joblib", cwd=workdir)
    assert missing.returncode == 1 and "mltool: error:" in missing.stderr
    helped = run_module("--help", cwd=workdir)
    assert helped.returncode == 0 and "retrain" in helped.stdout


def test_retrain_command(workdir, tmp_path, capsys):
    out = tmp_path / "m2.joblib"
    assert main(["retrain", "--data", str(workdir / "data.csv"), "--target", "height", "--out", str(out), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 300 and out.exists()
    assert main(["retrain", "--data", str(workdir / "data.csv"), "--target", "nope", "--out", str(out)]) == 1


# ------------------------------------------------------------------ linter

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def checks(findings):
    return sorted((f.check, f.level) for f in findings)


def test_lint_clean_file_passes(workdir):
    assert lint_csv(workdir / "data.csv") == []
    assert main(["lint", str(workdir / "data.csv")]) == 0


def test_lint_all_null_column(tmp_path):
    p = write_csv(tmp_path / "a.csv", ["x", "y"], [[1, ""], [2, "NA"], [3, ""]])
    f = lint_csv(p)
    assert checks(f) == [("all_null", "error")] and f[0].column == "y"
    assert main(["lint", str(p)]) == 1


def test_lint_unnamed_index_column_appears_after_roundtrip(tmp_path):
    import pandas as pd
    df = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    df.to_csv(tmp_path / "once.csv")                         # index written as an unnamed first column
    df2 = pd.read_csv(tmp_path / "once.csv")
    assert list(df2.columns) == ["Unnamed: 0", "x", "y"]
    df2.to_csv(tmp_path / "twice.csv")
    header = (tmp_path / "twice.csv").read_text().splitlines()[0]
    assert header == ",Unnamed: 0,x,y"
    assert checks(lint_csv(tmp_path / "once.csv")) == [("unnamed_column", "warning")]
    twice = lint_csv(tmp_path / "twice.csv")
    assert checks(twice) == [("unnamed_column", "warning")] * 2
    assert main(["lint", str(tmp_path / "once.csv")]) == 0               # warnings alone pass
    assert main(["lint", str(tmp_path / "once.csv"), "--strict"]) == 1   # unless --strict


def test_lint_embedded_newlines_reported_with_position(tmp_path):
    p = write_csv(tmp_path / "n.csv", ["id", "note"], [[1, "fine"], [2, "line one\nline two"], [3, "tab\rcr"]])
    f = [x for x in lint_csv(p) if x.check == "embedded_newline"]
    assert [(x.row, x.column) for x in f] == [(1, "note"), (2, "note")]
    assert main(["lint", str(p)]) == 1


def test_lint_duplicate_header_and_mixed_types():
    f = lint_rows(["a", "b", "a"], [["1", "x", "2"], ["2", "3", "4"]])
    got = checks(f)
    assert ("duplicate_header", "error") in got and ("mixed_types", "error") in got
    assert [x.column for x in f if x.check == "mixed_types"] == ["b"]
    assert lint_rows(["a"], [["1"], [""], ["2.5"]]) == []                # empty cells are nulls, not text
    assert lint_rows(["a"], []) == []                                    # header-only file: nothing to judge


def test_lint_json_output(tmp_path, capsys):
    p = write_csv(tmp_path / "a.csv", ["x", "y"], [[1, ""], [2, ""]])
    assert main(["lint", str(p), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data == [{"level": "error", "check": "all_null", "message": "column 'y' has no values", "row": None, "column": "y"}]


# ------------------------------------------------------------------ client against a live server

def test_call_against_open_and_token_servers(capsys):
    predict_fn = lambda X: X[:, 0] * 2
    with_token = TokenModelServer(predict_fn, 1, {"version": "t1"}, token="s3cret").start()
    open_server = ModelServer(predict_fn, 1, {"version": "o1"}).start()
    try:
        assert call_endpoint(open_server.url, [4.0])["predictions"] == [8.0]
        assert call_endpoint(with_token.url, [4.0], token="s3cret")["predictions"] == [8.0]
        with pytest.raises(CallError, match="authentication failed"):
            call_endpoint(with_token.url, [4.0])
        with pytest.raises(CallError, match="authentication failed"):
            call_endpoint(with_token.url, [4.0], token="wrong")
        assert main(["call", "--url", with_token.url, "--token", "s3cret", "--weight", "4"]) == 0
        assert json.loads(capsys.readouterr().out.split("answer: ")[1]) == [8.0]
        assert main(["call", "--url", with_token.url, "--weight", "4"]) == 1
        assert "authentication failed" in capsys.readouterr().err
        with pytest.raises(CallError, match="rejected the input"):
            call_endpoint(open_server.url, [float("inf")])
        with pytest.raises(CallError, match="endpoint not found"):
            call_endpoint(open_server.url + "/v2", [1.0])           # posts to /v2/predict
    finally:
        with_token.stop()
        open_server.stop()


def test_call_server_error_unreachable_and_timeout():
    crash = ModelServer(lambda X: 1 / 0, 1, {"version": "c"}).start()
    slow = ModelServer(lambda X: (time.sleep(0.6), X[:, 0])[1], 1, {"version": "s"}).start()
    try:
        with pytest.raises(CallError, match="the server failed"):
            call_endpoint(crash.url, [1.0])
        with pytest.raises(CallError, match="no answer within 0.1 s"):
            call_endpoint(slow.url, [1.0], timeout=0.1)
        assert call_endpoint(slow.url, [1.0], timeout=5)["predictions"] == [1.0]
    finally:
        crash.stop()
        slow.stop()
    with pytest.raises(CallError, match="cannot reach"):
        call_endpoint("http://127.0.0.1:9", [1.0], timeout=1)


def test_token_comes_from_environment(monkeypatch, capsys):
    server = TokenModelServer(lambda X: X[:, 0], 1, {"version": "e"}, token="envtoken").start()
    try:
        monkeypatch.setenv("MLTOOL_TOKEN", "envtoken")
        assert main(["call", "--url", server.url, "--weight", "3"]) == 0
    finally:
        server.stop()


# ------------------------------------------------------------------ serverless handler

def test_handler_valid_missing_and_bad_types(workdir, monkeypatch):
    monkeypatch.setenv("MLTOOL_MODEL", str(workdir / "model.joblib"))
    fn.reset()
    ok = fn.handler({"weight": 80}, None)
    assert ok["statusCode"] == 200 and "height" in json.loads(ok["body"])
    missing = fn.handler({}, None)
    assert missing["statusCode"] == 400 and "missing key 'weight'" in json.loads(missing["body"])["error"]
    for bad in ("heavy", None, True, float("inf"), [80]):
        r = fn.handler({"weight": bad}, None)
        assert r["statusCode"] == 400, bad
    assert fn.handler("not a dict", None)["statusCode"] == 400
    fn.reset()


def test_handler_loads_the_model_once_and_cold_call_is_slower(workdir, monkeypatch):
    monkeypatch.setenv("MLTOOL_MODEL", str(workdir / "model.joblib"))
    fn.reset()
    t0 = time.perf_counter()
    fn.handler({"weight": 70}, None)
    cold = time.perf_counter() - t0
    warm = []
    for _ in range(20):
        t0 = time.perf_counter()
        fn.handler({"weight": 70}, None)
        warm.append(time.perf_counter() - t0)
    assert fn.LOADS == 1
    assert cold > float(np.median(warm))
    fn.reset()


def test_handler_missing_model_is_a_500(tmp_path, monkeypatch):
    monkeypatch.setenv("MLTOOL_MODEL", str(tmp_path / "gone.joblib"))
    fn.reset()
    r = fn.handler({"weight": 70}, None)
    assert r["statusCode"] == 500 and "model unavailable" in json.loads(r["body"])["error"]
    fn.reset()


# ------------------------------------------------------------------ packaging

def test_entry_point_in_pyproject_resolves_to_main():
    scripts = console_scripts(HERE / "data" / "pyproject.toml")
    assert scripts == {"mltool": "mltool.cli:main"}
    assert load_entry_point(scripts["mltool"]) is main
    with pytest.raises(ValueError):
        load_entry_point("mltool.cli")
    with pytest.raises(AttributeError):
        load_entry_point("mltool.cli:nothing")


def test_check_command_validates_a_model_file(tmp_path, capsys):
    from edge_graph import export_mlp, save
    rng = np.random.default_rng(0)
    layers = [(rng.normal(size=(4, 3)), rng.normal(size=4)), (rng.normal(size=(2, 4)), rng.normal(size=2))]
    graph, inits = export_mlp(layers)
    good = tmp_path / "good.bin"
    save(good, graph, inits)
    assert main(["check", str(good)]) == 0
    bad_inits = dict(inits)
    bad_inits["W1"] = np.zeros((2, 7), dtype=np.float32)
    bad = tmp_path / "bad.bin"
    save(bad, graph, bad_inits)
    assert main(["check", str(bad)]) == 1
    assert "expect 7 inputs" in capsys.readouterr().out
