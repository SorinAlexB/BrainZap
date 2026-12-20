import numpy as np
import pandas as pd
import pytest

from feature_pipelines import (FEATURES, OnlineStore, asof_join, make_labels, replay, simulate_events, skew_report,
                               snapshot_features, window_features)

EV = simulate_events(n_users=120, days=80, seed=2)


def test_window_features_strictly_before():
    ev = pd.DataFrame({"user_id": [1, 1, 1], "ts": [1.0, 5.0, 9.0], "amount": [10.0, 20.0, 30.0]})
    f = window_features(ev, pd.DataFrame({"user_id": [1, 1, 2], "ts": [9.0, 12.5, 3.0]}))
    assert f.iloc[0].tolist() == [1, 2, 30.0, 4.0]      # the event at t=9 itself is excluded
    assert f.iloc[1].tolist() == [1, 3, 60.0, 3.5]
    assert f.iloc[2].tolist() == [0, 0, 0.0, 999.0]


def test_labels():
    lab = make_labels(EV, [40, 50])
    assert set(lab.churned.unique()) <= {0, 1} and len(lab) > 50


def test_asof_matches_pandas():
    lab = make_labels(EV, [40, 45]).reset_index(drop=True)
    snaps = pd.concat([snapshot_features(EV, float(d)) for d in range(30, 45)], ignore_index=True)
    ours = asof_join(lab, snaps, "user_id", "ts")
    theirs = pd.merge_asof(lab.sort_values("ts"), snaps.sort_values("ts"), on="ts", by="user_id",
                           allow_exact_matches=False)
    m = ours.merge(theirs, on=["user_id", "ts", "churned"], suffixes=("", "_pd"))
    assert np.allclose(m.n_30d, m.n_30d_pd) and len(m) == len(lab)
    assert (ours.loc[ours.ts == 40, "n_30d"].notna()).all()


def test_stream_matches_batch_unless_definitions_differ():
    req = EV[EV.ts > 50].sample(200, random_state=1)[["user_id", "ts"]].reset_index(drop=True)
    batch = window_features(EV, req)
    assert skew_report(replay(EV, req), batch, FEATURES).mismatch_rate.max() == 0
    assert skew_report(replay(EV, req, include_current=True), batch, FEATURES).mismatch_rate.min() == 1.0
    assert skew_report(replay(EV, req, lag=1.0), batch, FEATURES).mismatch_rate.max() > 0.2


def test_online_store_ttl():
    s = OnlineStore(ttl=1.0, defaults={"a": 0})
    s.materialise(pd.DataFrame({"k": [1], "a": [5]}), "k", written_at=10.0)
    assert s.get(1, 10.5) == ({"a": 5}, True)
    assert s.get(1, 11.5) == ({"a": 0}, False)
    assert s.get(2, 10.5) == ({"a": 0}, False)
