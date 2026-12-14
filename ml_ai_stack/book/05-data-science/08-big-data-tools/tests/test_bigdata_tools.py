import datetime

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pytest

from bigdata_solutions import (TOP3_SQL, average_of_averages, external_sort,
                               mean_by_key_mapreduce, streaming_min_max_mean)
from bigdata_tools import (COUNTRIES, StreamStats, grouped_stats_streaming,
                           make_event_data, mini_mapreduce, stable_hash,
                           write_partitioned)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    table = make_event_data(200_000, seed=1)
    root = tmp_path_factory.mktemp("events")
    write_partitioned(table, root / "events", ["event_date"], row_group_rows=50_000)
    part = ds.partitioning(pa.schema([("event_date", pa.date32())]), flavor="hive")
    return table, root / "events", ds.dataset(root / "events", format="parquet", partitioning=part)


def test_make_event_data_shape_and_determinism():
    a, b = make_event_data(1000, seed=3), make_event_data(1000, seed=3)
    assert a.equals(b) and a.num_rows == 1000
    assert set(a["country"].to_pylist()) <= set(COUNTRIES)
    assert a.column_names == ["event_date", "country", "user_id", "amount", "latency_ms", "status"]


def test_partitioned_write_layout_and_roundtrip(data):
    table, root, dataset = data
    assert len(list(root.iterdir())) == 8
    back = dataset.to_table().to_pandas().sort_values(["user_id", "amount", "latency_ms"]).reset_index(drop=True)
    orig = table.to_pandas().sort_values(["user_id", "amount", "latency_ms"]).reset_index(drop=True)
    assert len(back) == len(orig)
    assert back["amount"].sum() == pytest.approx(orig["amount"].sum())


def test_streamstats_matches_numpy_for_random_splits():
    rng = np.random.default_rng(0)
    x = rng.normal(1e6, 3.0, 10_000)                 # large mean, small spread: stresses cancellation
    cuts = sorted(rng.choice(np.arange(1, len(x)), size=7, replace=False))
    stats = StreamStats()
    for part in np.split(x, cuts):
        stats = stats.merge(StreamStats.of(part))
    assert stats.n == len(x)
    assert stats.mean == pytest.approx(x.mean(), rel=1e-12)
    assert stats.variance() == pytest.approx(x.var(ddof=1), rel=1e-8)


def test_streamstats_merge_commutative_associative_and_identity():
    rng = np.random.default_rng(1)
    a, b, c = (StreamStats.of(rng.normal(size=n)) for n in (5, 50, 500))
    left, right = a.merge(b).merge(c), a.merge(b.merge(c))
    assert (left.n, left.mean, left.m2) == pytest.approx((right.n, right.mean, right.m2))
    ab, ba = a.merge(b), b.merge(a)
    assert (ab.n, ab.mean, ab.m2) == pytest.approx((ba.n, ba.mean, ba.m2))
    assert a.merge(StreamStats()) == a and StreamStats().merge(a) == a
    assert StreamStats.of(np.array([])) == StreamStats()


def test_naive_variance_formula_fails_where_merge_works():
    x = np.array([1e9 + 1, 1e9 + 2, 1e9 + 3] * 1000)
    naive = (np.sum(x ** 2) - np.sum(x) ** 2 / len(x)) / (len(x) - 1)
    stable = StreamStats.of(x[:1000]).merge(StreamStats.of(x[1000:])).variance()
    assert stable == pytest.approx(x.var(ddof=1), rel=1e-9)
    assert abs(naive - x.var(ddof=1)) > 1.0


def test_grouped_stats_streaming_matches_pandas(data):
    table, _, dataset = data
    stats = grouped_stats_streaming(dataset.to_batches(columns=["country", "amount"], batch_size=10_000),
                                    "country", "amount")
    ref = table.to_pandas().groupby("country")["amount"].agg(["count", "mean", "std"])
    for c in COUNTRIES:
        assert stats[c].n == ref.loc[c, "count"]
        assert stats[c].mean == pytest.approx(ref.loc[c, "mean"], rel=1e-10)
        assert stats[c].variance() ** 0.5 == pytest.approx(ref.loc[c, "std"], rel=1e-8)


def test_partition_pruning_counts_and_rows(data):
    table, _, dataset = data
    cutoff = datetime.date(2024, 1, 7)
    flt = ds.field("event_date") >= cutoff
    assert len(list(dataset.get_fragments())) == 8
    assert len(list(dataset.get_fragments(filter=flt))) == 2
    expected = int((table.to_pandas()["event_date"] >= cutoff).sum())
    assert dataset.scanner(columns=["amount"], filter=flt).count_rows() == expected


def test_mini_mapreduce_correct_and_combiner_shrinks_shuffle():
    rng = np.random.default_rng(0)
    keys = rng.choice(list("abcde"), 5000)
    vals = rng.random(5000)
    records = list(zip(keys, vals))
    mapf = lambda r: [(r[0], (1, r[1]))]
    redf = lambda vs: (sum(v[0] for v in vs), sum(v[1] for v in vs))
    plain, sp = mini_mapreduce(records, 6, 3, mapf, redf)
    comb, sc = mini_mapreduce(records, 6, 3, mapf, redf, combine=True)
    assert sp.emitted == sp.shuffled == 5000 and sc.emitted == 5000 and sc.shuffled <= 6 * 5
    assert sum(sp.reducer_loads) == 5000
    for k in "abcde":
        n = int((keys == k).sum())
        for res in (plain, comb):
            assert res[k][0] == n and res[k][1] == pytest.approx(vals[keys == k].sum())


def test_stable_hash_is_deterministic_and_spreads():
    assert stable_hash("DE") == stable_hash("DE")
    buckets = {stable_hash(f"user{i}") % 8 for i in range(200)}
    assert len(buckets) == 8


def test_mapreduce_with_more_reducers_than_keys():
    result, st = mini_mapreduce([("a", 1), ("a", 2), ("b", 5)], 2, 10,
                                lambda r: [r], lambda vs: sum(vs), combine=True)
    assert result == {"a": 3, "b": 5} and st.shuffled <= 4


def test_duckdb_matches_pandas_and_pushes_down(data):
    table, root, _ = data
    src = f"read_parquet('{root}/**/*.parquet', hive_partitioning = true)"
    con = duckdb.connect()
    q = f"""SELECT country, count(*) n, avg(amount) m FROM {src}
            WHERE event_date >= DATE '2024-01-07' GROUP BY country ORDER BY country"""
    got = con.sql(q).df()
    df = table.to_pandas()
    ref = df[df["event_date"] >= datetime.date(2024, 1, 7)].groupby("country")["amount"].agg(["count", "mean"])
    assert got["n"].tolist() == ref["count"].tolist()
    assert np.allclose(got["m"], ref["mean"])
    plan = con.sql("EXPLAIN " + q).fetchall()[0][1]
    assert "Scanning Files: 2/8" in plan


def test_duckdb_memory_limit_error_type():
    con = duckdb.connect()
    con.execute("SET memory_limit = '2MB'")
    with pytest.raises(duckdb.Error):
        con.execute("SELECT sum(x) FROM (SELECT range AS x, random() AS r FROM range(30000000) ORDER BY r)").fetchall()


# ---- exercise solutions ----

def test_streaming_min_max_mean(data):
    table, _, dataset = data
    batches = (b.column("latency_ms").to_numpy() for b in dataset.to_batches(columns=["latency_ms"], batch_size=7000))
    lo, hi, mean = streaming_min_max_mean(batches)
    s = table.to_pandas()["latency_ms"]
    assert (lo, hi) == (s.min(), s.max()) and mean == pytest.approx(s.mean())


def test_top3_sql_matches_pandas(data):
    table, root, _ = data
    con = duckdb.connect()
    src = f"read_parquet('{root}/**/*.parquet', hive_partitioning = true)"
    got = con.sql(TOP3_SQL.format(source=src)).df()
    df = table.to_pandas()
    tot = df.groupby(["country", "user_id"])["amount"].sum().reset_index()
    tot = tot.sort_values(["country", "amount", "user_id"], ascending=[True, False, True])
    ref = tot.groupby("country").head(3)
    assert got["country"].tolist() == ref["country"].tolist()
    assert got["user_id"].tolist() == ref["user_id"].tolist()
    assert np.allclose(got["total"], ref["amount"])


def test_average_of_averages_is_wrong_and_mapreduce_is_right():
    rng = np.random.default_rng(0)
    # uneven split: the pairs are ordered so that mappers see very different amounts of each key
    pairs = [("a", float(v)) for v in rng.normal(10, 1, 900)] + [("a", float(v)) for v in rng.normal(100, 1, 12)]
    truth = float(np.mean([v for _, v in pairs]))
    assert mean_by_key_mapreduce(pairs)["a"] == pytest.approx(truth)
    assert mean_by_key_mapreduce(pairs, combine=False)["a"] == pytest.approx(truth)
    assert abs(average_of_averages(pairs, [890])["a"] - truth) > 5


@pytest.mark.parametrize("n,run", [(0, 10), (1, 10), (10, 10), (1001, 100), (10_000, 333)])
def test_external_sort(n, run):
    x = np.random.default_rng(n).normal(size=n)
    assert np.array_equal(external_sort(iter(x.tolist()), run), np.sort(x))


def test_duckdb_output_is_repeatable(data):
    """The README prints rounded sums; they must not change from run to run."""
    _, root, _ = data
    src = f"read_parquet('{root}/**/*.parquet', hive_partitioning = true)"
    decimal_q = f"SELECT country, sum(amount::DECIMAL(18, 2)) AS s FROM {src} GROUP BY country ORDER BY country"
    float_q = f"""SELECT country, count(*) AS n, round(avg(amount), 3) AS m, round(stddev_samp(amount), 3) AS sd
                  FROM {src} GROUP BY country ORDER BY country"""
    decimal_runs, float_runs = set(), set()
    for _ in range(5):
        con = duckdb.connect()                      # default (multithreaded) connection
        decimal_runs.add(con.sql(decimal_q).df().round(1).to_csv())
        single = duckdb.connect()
        single.execute("SET threads = 1")           # the connection the README uses
        float_runs.add(single.sql(float_q).df().to_csv())
    assert len(decimal_runs) == 1 and len(float_runs) == 1
