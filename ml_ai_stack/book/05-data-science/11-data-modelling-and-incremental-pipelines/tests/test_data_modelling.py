import pandas as pd
import pytest

from data_modelling import (Contract, SnapshotTable, as_of_join, compatible_change, daily_revenue, incremental_load,
                            merge_upsert, naive_append, scd2_apply, simulate_source, table_total, write_partitions)

SNAPS, ORDERS = simulate_source(days=15, n_customers=80, seed=1)


def test_merge_is_idempotent_and_updates():
    t = pd.DataFrame({"k": [1, 2], "v": ["a", "b"]})
    b = pd.DataFrame({"k": [2, 3], "v": ["B", "c"]})
    once = merge_upsert(t, b, "k")
    assert once.equals(merge_upsert(once, b, "k"))
    assert list(once.v) == ["a", "B", "c"]
    assert len(naive_append(naive_append(t, b), b)) == 6


def test_scd2_closes_and_opens_versions():
    s0 = pd.DataFrame({"id": [1, 2], "plan": ["free", "pro"]})
    s1 = pd.DataFrame({"id": [1, 3], "plan": ["basic", "free"]})
    d = scd2_apply(scd2_apply(None, s0, 0, "id", ["plan"]), s1, 1, "id", ["plan"])
    assert len(d) == 4 and d.is_current.sum() == 2
    row = d[(d.id == 1) & ~d.is_current].iloc[0]
    assert row.valid_to == 1 and row.plan == "free"
    assert not d[d.id == 2].is_current.any()


def test_as_of_join_picks_valid_version():
    dim = None
    for day in range(15):
        dim = scd2_apply(dim, SNAPS[day], day, "customer_id", ["plan", "country"])
    j = as_of_join(ORDERS, dim, "customer_id", "event_day")
    assert len(j) == len(ORDERS)
    assert (j.plan != "free").all()


def test_incremental_watermarks():
    full = ORDERS.amount.sum()
    lossy = incremental_load(ORDERS, range(18), "event_day")
    exact = incremental_load(ORDERS, range(18), "arrival_day")
    assert lossy.amount.sum() < full and exact.amount.sum() == pytest.approx(full)
    assert len(incremental_load(ORDERS, range(18), "event_day", lookback=3)) == len(ORDERS)


def test_backfill_overwrite_is_idempotent():
    t = write_partitions({}, ORDERS, range(15))
    once = write_partitions(t, ORDERS, range(5, 10), fx=2.0)
    twice = write_partitions(once, ORDERS, range(5, 10), fx=2.0)
    assert table_total(once) == table_total(twice)
    assert table_total(write_partitions(once, ORDERS, range(5, 10), fx=2.0, mode="append")) > table_total(once)


def test_contract_and_compatibility():
    c = Contract({"a": {"type": "int"}, "b": {"type": "str", "nullable": True}}, key="a")
    assert c.validate(pd.DataFrame({"a": [1, 2], "b": ["x", None]})) == []
    assert any("duplicate" in p for p in c.validate(pd.DataFrame({"a": [1, 1], "b": ["x", "y"]})))
    assert compatible_change(c, Contract({**c.columns, "c": {"type": "float", "nullable": True}})) == []
    assert compatible_change(c, Contract({"a": {"type": "str"}, "b": c.columns["b"]}))


def test_snapshot_table():
    t = SnapshotTable()
    t.commit(add=[pd.DataFrame({"x": [1, 2]})])
    t.commit(add=[pd.DataFrame({"x": [3]})])
    v = len(t.versions) - 1
    t.delete_where(lambda df: df.x == 2)
    assert sorted(t.read().x) == [1, 3] and sorted(t.read(v).x) == [1, 2, 3]
    with pytest.raises(RuntimeError):
        t.commit(add=[pd.DataFrame({"x": [4]})], expected_version=v)
