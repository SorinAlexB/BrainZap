import hashlib
import json

import pytest

from contentstore import (ContentStore, checkout, diff_manifests, file_digest, manifest,
                          tree_digest, track)
from model_registry import ModelRegistry
from versioning_solutions import (chunked_add, chunked_get, collision_bound,
                                  expected_colliding_pairs, garbage_collect, pointer_diff,
                                  promote_if_better)

LINEAGE = {"code_commit": "abc", "data_digest": "d0", "params": {}}


def make_dir(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def test_file_digest_matches_hashlib_and_git_blob(tmp_path):
    p = tmp_path / "x.bin"
    data = bytes(range(256)) * 10_000          # > 1 chunk boundary is not needed, but large
    p.write_bytes(data)
    assert file_digest(p) == hashlib.sha256(data).hexdigest()
    assert file_digest(p, "md5") == hashlib.md5(data).hexdigest()
    content = b"hello world\n"
    assert hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest() == \
        "3b18e512dba79e4c8300dd08aeb37f8e728b8dad"


def test_store_deduplicates_and_roundtrips(tmp_path):
    s = ContentStore(tmp_path / "s")
    d1 = s.add_bytes(b"abc")
    d2 = s.add_bytes(b"abc")
    d3 = s.add_bytes(b"abd")
    assert d1 == d2 != d3 and s.digests() == {d1, d3}
    assert s.get_bytes(d1) == b"abc" and s.has(d3) and not s.has("0" * 64)
    assert s.verify() == []


def test_tree_digest_sensitive_to_rename_and_edit_not_order(tmp_path):
    d = make_dir(tmp_path / "d", {"a.txt": "1", "sub/b.txt": "2"})
    m = manifest(d)
    assert list(m) == ["a.txt", "sub/b.txt"]
    reordered = dict(reversed(list(m.items())))
    assert tree_digest(reordered) == tree_digest(m)
    renamed = {"c.txt" if k == "a.txt" else k: v for k, v in m.items()}
    assert tree_digest(renamed) != tree_digest(m)
    (d / "a.txt").write_text("1!")
    assert tree_digest(manifest(d)) != tree_digest(m)


def test_track_checkout_roundtrip_and_pointer_file(tmp_path):
    s = ContentStore(tmp_path / "s")
    d = make_dir(tmp_path / "data", {"a.csv": "x\n1\n", "nested/b.csv": "y\n2\n"})
    ptr = track(d, s)
    assert json.loads((tmp_path / "data.ptr.json").read_text()) == ptr
    assert ptr["digest"] == tree_digest(manifest(d)) and ptr["files"] == 2
    (d / "a.csv").write_text("changed")
    checkout(ptr, s, tmp_path / "restored")
    assert tree_digest(manifest(tmp_path / "restored")) == ptr["digest"]
    f = tmp_path / "model.bin"
    f.write_bytes(b"\x00\x01")
    fptr = track(f, s)
    checkout(fptr, s, tmp_path / "copy.bin")
    assert (tmp_path / "copy.bin").read_bytes() == b"\x00\x01"


def test_diff_and_verify_detect_changes(tmp_path):
    old = {"a": "1", "b": "2", "c": "3"}
    new = {"a": "1", "b": "9", "d": "4"}
    assert diff_manifests(old, new) == {"added": ["d"], "removed": ["c"], "modified": ["b"]}
    s = ContentStore(tmp_path / "s")
    dg = s.add_bytes(b"precious")
    s.path_of(dg).write_bytes(b"tampered")
    assert s.verify() == [dg]


def test_registry_stages_exclusive_and_rollback(tmp_path):
    r = ModelRegistry(tmp_path / "reg.json")
    v1 = r.register("m", "a1", LINEAGE, {"acc": 0.9})
    v2 = r.register("m", "a2", LINEAGE, {"acc": 0.95})
    for v in (v1, v2):
        r.transition("m", v, "Staging")
        r.transition("m", v, "Production")
    assert [x["stage"] for x in r.versions("m")] == ["Archived", "Production"]
    assert r.rollback("m") == 1
    assert r.latest("m", "Production")["version"] == 1
    assert ModelRegistry(tmp_path / "reg.json").latest("m", "Production")["artifact"] == "a1"
    with pytest.raises(ValueError):
        r.transition("m", 1, "Staging")          # Production -> Staging is not allowed
    with pytest.raises(ValueError):
        r.register("m", "a3", {"code_commit": "x"})
    with pytest.raises(LookupError):
        ModelRegistry(tmp_path / "other.json").rollback("m")


def test_collision_bounds():
    assert collision_bound(10**9, 32) == 1.0
    assert expected_colliding_pairs(10**9, 32) == pytest.approx(1.164e8, rel=1e-3)
    assert collision_bound(10**9, 256) == pytest.approx(10**18 / 2**257, rel=1e-6)
    assert collision_bound(1, 8) == 0.0


def test_garbage_collect_keeps_reachable(tmp_path):
    s = ContentStore(tmp_path / "s")
    d = make_dir(tmp_path / "data", {"a": "1", "b": "2"})
    p1 = track(d, s)
    (d / "b").write_text("3")
    p2 = track(d, s)
    s.add_bytes(b"orphan")
    assert garbage_collect(s, [p2]) == 3          # v1 manifest, old b, orphan
    checkout(p2, s, tmp_path / "r")
    assert (tmp_path / "r" / "b").read_text() == "3"
    assert garbage_collect(s, [p2]) == 0
    assert not s.has(p1["digest"])


def test_pointer_diff_from_store_only(tmp_path):
    s = ContentStore(tmp_path / "s")
    d = make_dir(tmp_path / "data", {"a": "1", "b": "2"})
    p1 = track(d, s)
    (d / "a").write_text("x")
    (d / "c").write_text("new")
    (d / "b").unlink()
    p2 = track(d, s)
    assert pointer_diff(s, p1, p2) == {"added": ["c"], "removed": ["b"], "modified": ["a"]}


def test_chunked_dedup_append_vs_insert(tmp_path):
    s = ContentStore(tmp_path / "s")
    data = bytes(i % 251 for i in range(10_000))
    f = tmp_path / "f"
    f.write_bytes(data)
    r1 = chunked_add(s, f, 1000)
    assert chunked_get(s, r1) == data and len(r1) == 10
    f.write_bytes(data + b"tail")
    r2 = chunked_add(s, f, 1000)
    assert len(set(r2) - set(r1)) == 1
    f.write_bytes(b"!" + data)
    r3 = chunked_add(s, f, 1000)
    assert chunked_get(s, r3) == b"!" + data
    assert len(set(r3) - set(r1) - set(r2)) == len(r3)


def test_promote_if_better_gate(tmp_path):
    r = ModelRegistry(tmp_path / "reg.json")
    v1 = r.register("m", "a1", LINEAGE, {"auc": 0.80})
    v2 = r.register("m", "a2", LINEAGE, {"auc": 0.805})
    v3 = r.register("m", "a3", LINEAGE, {"auc": 0.83})
    assert promote_if_better(r, "m", v1, "auc", 0.01)
    assert not promote_if_better(r, "m", v2, "auc", 0.01)
    assert r.get("m", v2)["stage"] == "Staging"
    assert promote_if_better(r, "m", v3, "auc", 0.01)
    assert r.latest("m", "Production")["version"] == 3
    assert any(e["event"] == "gate_failed" and e["version"] == 2 for e in r.history("m"))
