"""Tests for chapter 14.17: backfill, point-in-time joins, online store, freshness, skew,
validation and the exercise solutions."""
import sys
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from feature_pipelines import (FEATURES, backfill, count_last_24h, daily_features,  # noqa: E402
                               feature_age, freshness_report, make_events, materialize,
                               point_in_time_join, same_day_join, serving_amount_mean,
                               skew_report, table_digest, validate_batch)
from feature_pipelines_solutions import (batch_age_bounds, join_with_ttl,  # noqa: E402
                                         known_fraud_rate, log_and_wait, stream_counts)


@lru_cache(maxsize=1)
def small():
    ev = make_events(n_users=60, n_days=40, seed=3)
    return ev, backfill(ev, 0, 39)


def brute_force_join(requests, table):
    rows = []
    for u, t in zip(requests.user_id, requests.ts):
        cand = table[(table.user_id == u) & (table.created_ts <= t)]
        rows.append(cand.loc[cand.created_ts.idxmax(), FEATURES].to_numpy(float) if len(cand)
                    else np.full(len(FEATURES), np.nan))
    return np.array(rows)


def test_daily_features_match_definitions():
    ev, _ = small()
    day = daily_features(ev, 20)
    u = int(day.user_id.iloc[5])
    mine = ev[ev.user_id == u]
    row = day[day.user_id == u].iloc[0]
    assert row.txn_count_1d == ((mine.ts >= 20) & (mine.ts < 21)).sum()
    assert row.txn_count_7d == ((mine.ts >= 14) & (mine.ts < 21)).sum()
    win = mine[(mine.ts >= -9) & (mine.ts < 21)]
    assert row.amount_mean_30d == pytest.approx(win.amount.mean(), abs=1e-4)
    known = mine[(mine.is_fraud == 1) & (mine.label_ts <= 21) & (mine.ts >= -69)]
    assert row.chargebacks_90d == len(known)
    assert (day.created_ts > day.feature_ts).all()


def test_backfill_is_reproducible_and_order_free():
    ev, tab = small()
    again = backfill(ev, 0, 39).sample(frac=1.0, random_state=0)
    assert table_digest(tab) == table_digest(again)


def test_point_in_time_join_matches_brute_force_and_asof_tools():
    ev, tab = small()
    req = ev.sample(300, random_state=1).sort_values("ts").reset_index(drop=True)
    mine = point_in_time_join(req, tab)
    np.testing.assert_allclose(mine[FEATURES].to_numpy(float), brute_force_join(req, tab), equal_nan=True)
    pd_asof = pd.merge_asof(req.reset_index().sort_values("ts"), tab.sort_values("created_ts"),
                            left_on="ts", right_on="created_ts", by="user_id").sort_values("index")
    np.testing.assert_allclose(mine[FEATURES].to_numpy(float), pd_asof[FEATURES].to_numpy(float), equal_nan=True)
    con = duckdb.connect()
    con.register("r", req.reset_index())
    con.register("f", tab)
    q = con.sql("SELECT f.txn_count_7d FROM r ASOF LEFT JOIN f ON r.user_id = f.user_id "
                "AND r.ts >= f.created_ts ORDER BY r.index").df()
    np.testing.assert_allclose(mine.txn_count_7d.to_numpy(float), q.txn_count_7d.to_numpy(float), equal_nan=True)


def test_no_future_values_and_same_day_leaks():
    ev, tab = small()
    req = ev[ev.ts > 5].reset_index(drop=True)
    pit = point_in_time_join(req, tab)
    assert (pit.feature_ts.dropna() <= pit.ts[pit.feature_ts.notna()]).all()
    sd = same_day_join(req, tab)
    assert (sd.feature_ts > sd.ts).all()


def test_online_store_equals_point_in_time_join():
    ev, tab = small()
    store = materialize(tab, as_of=30.1)
    req = pd.DataFrame({"user_id": sorted(store.rows)[:20], "ts": 30.1})
    pit = point_in_time_join(req, tab)
    for r in pit.itertuples():
        assert store.get(r.user_id)["txn_count_7d"] == r.txn_count_7d
        assert store.get(r.user_id)["feature_ts"] == r.feature_ts


def test_freshness_and_outage():
    ev, _ = small()
    req = ev[ev.ts >= 20].reset_index(drop=True)
    normal = freshness_report(feature_age(point_in_time_join(req, backfill(ev, 0, 39))), 36)
    assert 6 <= normal["p50_h"] <= 30 and normal["p99_h"] <= 30 and normal["over_sla"] == 0
    late = backfill(ev, 0, 39, landing_delay=lambda d: 28.25 - (d + 1) if 24 <= d <= 26 else 0.25)
    outage = freshness_report(feature_age(point_in_time_join(req, late)), 36)
    assert outage["over_sla"] > 0 and outage["p99_h"] > normal["p99_h"]


def test_count_last_24h_excludes_request_and_matches_stream():
    ev, _ = small()
    req = ev.reset_index(drop=True)
    batch = count_last_24h(ev, req)
    np.testing.assert_array_equal(batch, stream_counts(req))
    ts = np.array([1.0, 1.5, 2.2])
    toy = pd.DataFrame({"user_id": [0, 0, 0], "ts": ts})
    np.testing.assert_array_equal(count_last_24h(toy, toy), [0, 1, 1])


def test_skew_report_flags_only_the_reimplemented_feature():
    ev, tab = small()
    req = ev[ev.ts >= 20].reset_index(drop=True)
    pit = point_in_time_join(req, tab)
    rep = skew_report(pit, pit)
    assert (rep.mismatch == 0).all()
    served = pit.copy()
    served["amount_mean_30d"] = serving_amount_mean(ev, req)
    rep = skew_report(served, pit).set_index("feature")
    assert rep.loc["amount_mean_30d", "mismatch"] > 0.5
    assert rep.drop("amount_mean_30d").mismatch.eq(0).all()


def test_validation_gate():
    ev, _ = small()
    prev = daily_features(ev, 30)
    assert validate_batch(daily_features(ev, 31), prev) == []
    bad = daily_features(ev, 31)
    bad.loc[0, "txn_count_1d"] = -1
    assert "negative counts" in validate_batch(bad, prev)
    assert any("row count" in p for p in validate_batch(bad.iloc[:10], prev))


def test_solutions():
    assert batch_age_bounds(24, 6) == (6, 30)
    assert batch_age_bounds(1, 1 / 3)[1] == pytest.approx(4 / 3)
    ev, tab = small()
    req = ev[ev.ts >= 20].reset_index(drop=True)
    strict = join_with_ttl(req, tab, ttl_days=0.5)
    loose = join_with_ttl(req, tab, ttl_days=10)
    assert strict.txn_count_7d.isna().sum() > loose.txn_count_7d.isna().sum()
    known, true = known_fraud_rate(ev, as_of=40, window_days=10)
    assert known == 0 and true > 0                    # label delay (20 days) exceeds the window
    known, true = known_fraud_rate(ev, as_of=40, window_days=40)
    assert 0 < known < true
    train = point_in_time_join(ev[(ev.ts >= 5) & (ev.ts < 25)], tab)
    test = point_in_time_join(ev[ev.ts >= 30], tab)
    tr_auc, te_auc = log_and_wait(train, test)
    assert 0.5 < te_auc <= 1 and 0.5 < tr_auc <= 1
