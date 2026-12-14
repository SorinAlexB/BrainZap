import io
from graphlib import TopologicalSorter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from file_formats import (Task, atomic_write_bytes, bits_needed, dictionary_encode, make_events,
                          row_groups_to_read, run_length_decode, run_length_encode, run_pipeline,
                          topological_order)
from file_formats_solutions import csv_roundtrip_damage, delta_decode, delta_encode, execution_waves


@pytest.fixture(scope="module")
def events():
    return make_events(30_000, seed=1)


def test_dictionary_and_rle_round_trip():
    vals = ["a", "b", "a", "a", "c", "c", "c"]
    d, codes = dictionary_encode(vals)
    assert d == ["a", "b", "c"] and [d[c] for c in codes] == vals
    runs = run_length_encode(vals)
    assert runs == [("a", 1), ("b", 1), ("a", 2), ("c", 3)]
    assert run_length_decode(runs) == vals
    assert run_length_encode([]) == []


def test_bits_needed():
    assert [bits_needed(k) for k in (1, 2, 3, 4, 5, 256, 257)] == [1, 1, 2, 2, 3, 8, 9]


def test_dictionary_matches_pyarrow(events):
    d, codes = dictionary_encode(events["country"].tolist())
    arr = pa.array(events["country"].tolist()).dictionary_encode()
    assert arr.dictionary.to_pylist() == d
    assert arr.indices.to_pylist() == codes


def test_row_group_pruning_is_safe_and_selective(events, tmp_path):
    path = tmp_path / "e.parquet"
    events.to_parquet(path, row_group_size=3_000)
    meta = pq.ParquetFile(path).metadata
    lo, hi = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-07")
    keep = row_groups_to_read(meta, "ts", lo, hi)
    assert 0 < len(keep) < meta.num_row_groups
    # Every matching row lies in a kept row group.
    groups = np.arange(len(events)) // 3_000
    matching = events["ts"].between(lo, hi).to_numpy()
    assert set(groups[matching]) <= set(keep)


def test_parquet_round_trip_preserves_types(events, tmp_path):
    events.to_parquet(tmp_path / "e.parquet")
    back = pd.read_parquet(tmp_path / "e.parquet")
    assert back.equals(events)
    assert str(back["zip"].dtype) == "str"


def test_atomic_write(tmp_path):
    p = tmp_path / "out.txt"
    atomic_write_bytes(p, b"one")
    atomic_write_bytes(p, b"two")
    assert p.read_bytes() == b"two"
    assert [f.name for f in tmp_path.iterdir()] == ["out.txt"]     # no temp files left behind


def test_topological_order_and_cycles():
    deps = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}
    tasks = {k: Task(k, [], k, lambda i, o: None, deps=v) for k, v in deps.items()}
    order = topological_order(tasks)
    assert order[0] == "a" and order[-1] == "d"
    for k, v in deps.items():
        assert all(order.index(x) < order.index(k) for x in v)
    tasks["a"].deps = ["d"]
    with pytest.raises(ValueError):
        topological_order(tasks)


def test_run_pipeline_skips_unchanged(tmp_path):
    (tmp_path / "in.txt").write_text("1 2 3")
    calls = []

    def total(inputs, output):
        calls.append("total")
        output.write_text(str(sum(map(int, inputs[0].read_text().split()))))

    def double(inputs, output):
        calls.append("double")
        output.write_text(str(2 * int(inputs[0].read_text())))

    tasks = {"total": Task("total", ["in.txt"], "t.txt", total),
             "double": Task("double", ["t.txt"], "d.txt", double, deps=["total"])}
    assert run_pipeline(tasks, tmp_path) == ["double", "total"] or calls == ["total", "double"]
    assert (tmp_path / "d.txt").read_text() == "12"
    assert run_pipeline(tasks, tmp_path) == []
    (tmp_path / "in.txt").write_text("1 2 3 4")
    run_pipeline(tasks, tmp_path)
    assert (tmp_path / "d.txt").read_text() == "20"


def test_csv_roundtrip_damage(events):
    assert csv_roundtrip_damage(events) == ["ts", "zip"]
    assert csv_roundtrip_damage(pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})) == []


def test_delta_encoding(events):
    secs = (events["ts"].astype("int64") // 1_000_000).tolist()
    first, deltas = delta_encode(secs)
    assert delta_decode(first, deltas) == secs
    assert max(deltas).bit_length() < max(secs).bit_length()
    with pytest.raises(ValueError):
        delta_encode([])


def test_execution_waves_match_graphlib():
    deps = {"load": set(), "clean": {"load"}, "feat_a": {"clean"}, "feat_b": {"clean"},
            "train": {"feat_a", "feat_b"}, "report": {"clean"}}
    waves = execution_waves(deps)
    ts = TopologicalSorter(deps)
    ts.prepare()
    ref = []
    while ts.is_active():
        ready = set(ts.get_ready())
        ref.append(ready)
        ts.done(*ready)
    assert waves == ref
    with pytest.raises(ValueError):
        execution_waves({"a": {"b"}, "b": {"a"}})
