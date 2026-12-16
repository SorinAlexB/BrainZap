"""Tests for chapter 14.16: TCO model, fair sharing, quota admission, spot cost and the solutions."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from ml_platform import (Job, Option, admit, breakeven_gpu_hours, fair_share,  # noqa: E402
                         monthly_cost, spot_expected_cost, tco)
from ml_platform_solutions import (best_checkpoint_interval, guaranteed_then_fair,  # noqa: E402
                                   months_to_breakeven, showback)

MANAGED = Option("managed", 20_000, 1.0, 2_000, 4.10)
SELF = Option("self", 150_000, 3.0, 4_000, 2.60)


def test_tco_and_breakeven():
    h = breakeven_gpu_hours(SELF, MANAGED, 15_000)
    assert monthly_cost(SELF, h, 15_000) == pytest.approx(monthly_cost(MANAGED, h, 15_000))
    assert tco(MANAGED, [0, 0], 15_000) == 20_000 + 2 * 17_000
    assert breakeven_gpu_hours(MANAGED, MANAGED, 15_000) is None


def test_fair_share_properties():
    a = fair_share(64, {"a": 40, "b": 30, "c": 8})
    assert a == {"a": 28, "b": 28, "c": 8}
    assert fair_share(100, {"a": 10, "b": 20}) == {"a": 10, "b": 20}       # enough for everyone
    w = fair_share(60, {"a": 100, "b": 100}, {"a": 2, "b": 1})
    assert w["a"] == pytest.approx(40) and w["b"] == pytest.approx(20)
    assert sum(fair_share(10, {"a": 7, "b": 7, "c": 7}).values()) == pytest.approx(10)


def test_admit_borrows_and_preempts():
    jobs = [Job("x", "ads", 16), Job("y", "ads", 24), Job("z", "search", 32)]
    r = admit(jobs, {"search": 32, "ads": 16}, 48)
    assert r["preempted"] == ["y"] and r["used"] == 48
    r = admit([Job("big", "ads", 40)], {"ads": 16}, 32)
    assert r["queued"] == ["big"]


def test_spot_cost():
    s = spot_expected_cost(100, 3.0, 0.65, 0.0, 1.0, 0.2)
    assert s["wall_hours"] == 100 and s["saving"] == pytest.approx(0.65)
    assert spot_expected_cost(100, 3.0, 0.65, 0.3, 4.0, 0.2)["saving"] < 0
    assert spot_expected_cost(100, 3.0, 0.65, 1.0, 4.0, 0.2)["wall_hours"] == float("inf")


def test_solution_breakeven_months_and_guarantees():
    assert months_to_breakeven(2_000, 0.08, 21_333) == 31
    assert months_to_breakeven(2_000, 0.15, 21_333) == 17
    g = guaranteed_then_fair(64, {"search": 40, "ads": 30, "research": 8}, {"search": 32, "ads": 16, "research": 16})
    assert g["search"] >= 32 and g["research"] == 8 and sum(g.values()) == pytest.approx(64)


def test_solution_checkpoint_and_showback():
    r = best_checkpoint_interval(100, 0.3, 0.2, 0.05)
    assert abs(r["best_h"] - r["young_h"]) < 0.15
    bill = showback({"search": 9_000, "ads": 4_000, "research": 500}, 2_000, 2.60,
                    {"search": 32, "ads": 16, "research": 16})
    assert sum(bill.values()) == pytest.approx(2.60 * 15_500)
    assert bill["research"] > 2.60 * 500


def test_mig_packing():
    from ml_platform import gpus_mig, gpus_whole
    assert gpus_whole({"a": 3, "b": 2}) == 5
    assert gpus_mig({"a": 7}, {"a": 1}) == (1, 1.0)                 # seven 1-slice replicas fill one GPU
    assert gpus_mig({"a": 2}, {"a": 4}) == (2, 4 / 7)              # two 4-slice partitions cannot share
    used, share = gpus_mig({"a": 1, "b": 1}, {"a": 5, "b": 2})     # 5 rounds up to a 7-slice partition
    assert used == 2 and share == pytest.approx(9 / 14)


def test_backfill_never_delays_the_head_and_helps_small_jobs():
    from ml_platform import BatchJob, schedule
    jobs = [BatchJob("small-running", 0, 6, 4), BatchJob("big", 1, 8, 2), BatchJob("tiny", 1, 2, 2)]
    fifo, bf = schedule(jobs, 8, False), schedule(jobs, 8, True)
    assert fifo["waits"] == {"small-running": 0, "big": 3, "tiny": 5}
    assert bf["waits"]["tiny"] == 0 and bf["waits"]["big"] == fifo["waits"]["big"]
    too_long = [BatchJob("small-running", 0, 6, 4), BatchJob("big", 1, 8, 2), BatchJob("long", 1, 2, 10)]
    assert schedule(too_long, 8, True)["waits"]["big"] == 3          # a job that would delay the head waits


def test_backfill_on_a_day_of_jobs():
    from ml_platform import make_batch_jobs, schedule
    jobs = make_batch_jobs(40, seed=1)
    fifo, bf = schedule(jobs, 64, False), schedule(jobs, 64, True)
    assert bf["utilisation"] >= fifo["utilisation"] and 0 < bf["utilisation"] <= 1
    assert sum(bf["waits"].values()) <= sum(fifo["waits"].values())
    assert all(w >= 0 for w in bf["waits"].values())


def test_compile_job():
    from ml_platform import compile_job
    q = {"ads": 16}
    ok = compile_job({"name": "n", "team": "ads", "image": "r/x:1", "gpus": 8, "command": "c"}, q)
    assert ok["capacity"] == "guaranteed" and ok["checkpoint"] is None and ok["labels"]["cost_center"] == "ads"
    spot = compile_job({"name": "n", "team": "ads", "image": "r/x@sha256:ab", "gpus": 4, "command": "c",
                        "capacity": "spot"}, q)
    assert spot["checkpoint"]["uri"] == "s3://ckpt/ads/n/"
    with pytest.raises(ValueError, match="pinned"):
        compile_job({"name": "n", "team": "ads", "image": "r/x", "gpus": 1, "command": "c"}, q)


def test_mig_savings():
    from ml_platform_solutions import mig_savings
    r = mig_savings({"embed": 6, "rerank": 4, "classifier": 10, "llm-small": 2},
                    {"embed": 1, "rerank": 2, "classifier": 1, "llm-small": 4}, 3.0)
    assert r["whole_usd"] == 22 * 3 * 730 and r["mig_usd"] == 5 * 3 * 730 and r["saving_usd"] == 17 * 3 * 730
