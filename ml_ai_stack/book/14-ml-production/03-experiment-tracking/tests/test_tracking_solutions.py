import pytest
from scipy import stats

from runtracker import Tracker
from tracking_solutions import latest_per_config, pareto_front, read_metrics_tolerant, win_rate


def test_latest_per_config(tmp_path):
    t = Tracker(tmp_path)
    for lr, seed in [(0.1, 0), (0.2, 0), (0.1, 0), (0.1, 1)]:
        with t.start_run("e", {"lr": lr}, seed=seed):
            pass
    kept = [r.run_id for r in latest_per_config(t.runs("e"))]
    assert kept == ["run-0002", "run-0003", "run-0004"]


def test_pareto_front():
    rows = [{"n": "a", "loss": 1, "ms": 5}, {"n": "b", "loss": 2, "ms": 2},
            {"n": "c", "loss": 2, "ms": 6}, {"n": "d", "loss": 1, "ms": 5}]
    names = sorted(r["n"] for r in pareto_front(rows, ["loss", "ms"]))
    assert names == ["a", "b", "d"]          # c is dominated; a and d tie, neither dominates
    assert pareto_front([], ["loss"]) == []


@pytest.mark.parametrize("a,b", [([1, 2, 3], [2, 3, 4]), ([1, 1], [1, 1, 1]), ([5.0], [1.0, 2.0])])
def test_win_rate_matches_mann_whitney(a, b):
    # scipy's U for sample x counts pairs with x > y; U for the flipped call counts x < y
    u = stats.mannwhitneyu(b, a, alternative="two-sided").statistic
    assert win_rate(a, b) == pytest.approx(u / (len(a) * len(b)))


def test_read_metrics_tolerant(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text('{"a": 1}\n{"a": 2}\n{"a"')
    assert read_metrics_tolerant(f) == [{"a": 1}, {"a": 2}]
    f.write_text('{"a": 1}\nBROKEN\n{"a": 3}\n')
    with pytest.raises(ValueError):
        read_metrics_tolerant(f)
    f.write_text("")
    assert read_metrics_tolerant(f) == []
