import json

import pytest

from runtracker import (FAILED, FINISHED, RUNNING, Tracker, aggregate_over_seeds, best_run,
                        capture_env, compare, config_hash, diff_params, env_mismatches,
                        format_table, hash_files, reproduce)
from tracked_training import train_softmax


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        self.t += 1.0
        return self.t


@pytest.fixture
def tracker(tmp_path):
    return Tracker(tmp_path / "runs", clock=FakeClock())


def test_run_roundtrip_params_metrics_artifacts(tracker):
    with tracker.start_run("exp", {"lr": 0.1}, seed=3, tags={"who": "me"}) as run:
        run.log_param("epochs", 5)
        for step, v in enumerate([3.0, 2.0, 2.5]):
            run.log_metric("loss", v, step)
        digest = run.log_artifact("notes/readme.txt", "hello")
    rec = tracker.load("exp", run.run_id)
    assert rec.status == FINISHED and rec.seed == 3
    assert rec.params == {"lr": 0.1, "epochs": 5}
    assert rec.metric_history("loss") == [(0, 3.0), (1, 2.0), (2, 2.5)]
    assert (rec.metric("loss"), rec.metric("loss", "min"), rec.metric("loss", "max")) == (2.5, 2.0, 3.0)
    assert rec.record["artifacts"]["notes/readme.txt"]["sha256"] == digest
    assert rec.verify_artifacts() == []
    (rec.path / "artifacts/notes/readme.txt").write_text("tampered")
    assert rec.verify_artifacts() == ["notes/readme.txt"]


def test_params_are_write_once(tracker):
    run = tracker.start_run("exp", {"lr": 0.1})
    run.log_param("lr", 0.1)   # same value is fine
    with pytest.raises(ValueError):
        run.log_param("lr", 0.2)


def test_failed_run_status_and_exception_propagates(tracker):
    with pytest.raises(RuntimeError):
        with tracker.start_run("exp", {}) as run:
            raise RuntimeError("boom")
    rec = tracker.load("exp", run.run_id)
    assert rec.status == FAILED and "boom" in rec.record["error"]
    assert tracker.runs("exp") == []                      # default hides failed runs
    assert len(tracker.runs("exp", status=None)) == 1


def test_running_status_before_finish(tracker):
    run = tracker.start_run("exp", {})
    assert tracker.load("exp", run.run_id).status == RUNNING


def test_run_ids_are_unique_and_sequential(tracker):
    ids = [tracker.start_run("exp", {}).run_id for _ in range(3)]
    assert ids == ["run-0001", "run-0002", "run-0003"]


def test_artifact_name_cannot_escape(tracker):
    run = tracker.start_run("exp", {})
    with pytest.raises(ValueError):
        run.log_artifact("../evil", "x")
    with pytest.raises(ValueError):
        run.log_artifact("/abs", "x")


def test_artifact_from_file_copies_bytes(tracker, tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"\x00\x01")
    run = tracker.start_run("exp", {})
    run.log_artifact("w.bin", f)
    assert (run.path / "artifacts/w.bin").read_bytes() == b"\x00\x01"


def test_config_hash_ignores_order_and_ignored_keys():
    a = {"lr": 0.1, "seed": 1, "epochs": 3}
    b = {"epochs": 3, "seed": 2, "lr": 0.1}
    assert config_hash(a) != config_hash(b)
    assert config_hash(a, ignore=["seed"]) == config_hash(b, ignore=["seed"])


def test_compare_best_diff_and_table(tracker):
    for lr, loss in [(0.1, 0.5), (0.2, 0.3), (0.3, 0.4)]:
        with tracker.start_run("exp", {"lr": lr, "l2": 0.0}) as run:
            run.log_metric("val_loss", loss, 0)
    runs = tracker.runs("exp")
    assert best_run(runs, "val_loss").params["lr"] == 0.2
    assert best_run(runs, "val_loss", mode="max").params["lr"] == 0.1
    assert diff_params(runs[0], runs[1]) == {"lr": (0.1, 0.2)}
    rows = compare(runs, ["val_loss"], ["lr"], sort_by="val_loss")
    assert [r["lr"] for r in rows] == [0.2, 0.3, 0.1]
    table = format_table(rows)
    assert table.splitlines()[0].split() == ["run", "lr", "val_loss"]
    assert format_table([]) == "(no runs)"


def test_aggregate_over_seeds(tracker):
    for lr, seed, v in [(0.1, 0, 1.0), (0.1, 1, 3.0), (0.2, 0, 2.0)]:
        with tracker.start_run("exp", {"lr": lr, "seed": seed}, seed=seed) as run:
            run.log_metric("m", v, 0)
    agg = {a["params"]["lr"]: a for a in aggregate_over_seeds(tracker.runs("exp"), "m")}
    assert agg[0.1]["n"] == 2 and agg[0.1]["mean"] == 2.0
    assert agg[0.1]["std"] == pytest.approx(2 ** 0.5)
    assert agg[0.2]["n"] == 1 and agg[0.2]["std"] != agg[0.2]["std"]   # nan


def test_training_is_repeatable_and_reproduce_detects_it(tracker):
    params = {"lr": 0.5, "l2": 1e-3, "epochs": 3, "batch_size": 64}
    with tracker.start_run("exp", params, seed=4) as run:
        out = train_softmax(params, 4, run)
    rec = tracker.load("exp", run.run_id)
    assert rec.metric("val_loss") == out["val_loss"]
    res = reproduce(rec, train_softmax, ["val_loss", "val_acc"])
    assert all(ok for _, _, ok in res.values())
    # a different seed gives a different number, and reproduce reports the mismatch
    rec.record["seed"] = 5
    assert not reproduce(rec, train_softmax, ["val_loss"])["val_loss"][2]
    assert reproduce(rec, train_softmax, ["val_loss"], tol=1.0)["val_loss"][2]


def test_env_capture_and_mismatch():
    a = capture_env(packages=["numpy"], code_version="abc")
    assert a["packages"]["numpy"] and a["code_version"] == "abc"
    assert capture_env(packages=["no-such-package-xyz"])["packages"]["no-such-package-xyz"] is None
    b = json.loads(json.dumps(a))
    assert env_mismatches(a, b) == {}
    b["packages"]["numpy"] = "0.0.1"
    b["python"] = "2.7.0"
    assert set(env_mismatches(a, b)) == {"packages.numpy", "python"}


def test_hash_files_depends_on_content_and_name(tmp_path):
    (tmp_path / "a.py").write_text("x=1")
    (tmp_path / "b.py").write_text("y=2")
    h = hash_files([tmp_path / "a.py", tmp_path / "b.py"])
    assert h == hash_files([tmp_path / "b.py", tmp_path / "a.py"])
    (tmp_path / "b.py").write_text("y=3")
    assert h != hash_files([tmp_path / "a.py", tmp_path / "b.py"])
