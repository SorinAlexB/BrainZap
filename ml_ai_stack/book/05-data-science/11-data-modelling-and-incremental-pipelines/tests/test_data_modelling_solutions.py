import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from data_modelling_solutions import compact, dedupe_latest, max_delay_lookback, scd1_apply, versions_on, vacuum
from data_modelling import SnapshotTable, scd2_apply, simulate_source


def test_scd1_and_versions_on():
    s0 = pd.DataFrame({"id": [1], "plan": ["free"]})
    s1 = pd.DataFrame({"id": [1], "plan": ["pro"]})
    assert scd1_apply(s0, s1, "id").plan.tolist() == ["pro"]
    d = scd2_apply(scd2_apply(None, s0, 0, "id", ["plan"]), s1, 3, "id", ["plan"])
    assert versions_on(d, "id", 2).plan.tolist() == ["free"] and versions_on(d, "id", 3).plan.tolist() == ["pro"]


def test_lookback_and_dedupe():
    _, orders = simulate_source(days=10, n_customers=50)
    assert max_delay_lookback(orders) == 3
    df = pd.DataFrame({"k": [1, 1, 2], "t": [1, 2, 1], "v": ["old", "new", "x"]})
    assert dedupe_latest(df, "k", "t").v.tolist() == ["new", "x"]


def test_compact_and_vacuum():
    t = SnapshotTable()
    for i in range(3):
        t.commit(add=[pd.DataFrame({"x": [i]})])
    compact(t)
    assert len(t.versions[-1]) == 1 and sorted(t.read().x) == [0, 1, 2]
    assert vacuum(t, 1) == 3 and len(t.files) == 1
