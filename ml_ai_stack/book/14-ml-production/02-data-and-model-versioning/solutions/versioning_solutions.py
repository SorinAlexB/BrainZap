"""Reference solutions for the chapter 14.2 exercises.

Exercise 1. For n = 10^9 objects and a 32-bit checksum, n(n - 1)/2 is about 5·10^17
pairs and each collides with probability 2^-32, so about 1.2·10^8 colliding pairs are
expected: a collision is certain. With SHA-256 the bound is about 4·10^-60. A 32-bit
checksum detects accidental corruption of one file; it cannot name billions of files.
Use SHA-256 (or another unbroken 256-bit hash) as the content address.

Exercise 4. Fixed-size chunks are cut at offsets 0, c, 2c, ... An insertion near the
start shifts every later byte, so every chunk boundary falls on different content and
every chunk gets a new digest. Content-defined chunking (as in LBFS, restic or borg)
cuts a chunk wherever a rolling hash of the last ~48 bytes satisfies a condition such
as `hash % 4096 == 0`. Boundaries then depend on local content, so after an insertion
they resynchronise within a chunk or two and later chunks keep their digests.
"""
from __future__ import annotations

import json
import os

from contentstore import ContentStore, diff_manifests
from model_registry import ModelRegistry


def collision_bound(n: int, bits: int) -> float:
    """Birthday upper bound on P(two of n random `bits`-bit digests coincide)."""
    return min(1.0, n * (n - 1) / 2 ** (bits + 1))


def expected_colliding_pairs(n: int, bits: int) -> float:
    """Expected number of pairs among n objects whose digests coincide."""
    return n * (n - 1) / 2 * 2.0 ** -bits


def reachable(store: ContentStore, pointers: list[dict]) -> set[str]:
    """Every object digest a list of pointers needs."""
    keep: set[str] = set()
    for p in pointers:
        keep.add(p["digest"])
        if p["kind"] == "dir":
            keep.update(json.loads(store.get_bytes(p["digest"])).values())
    return keep


def garbage_collect(store: ContentStore, pointers: list[dict]) -> int:
    """Delete objects that no pointer reaches; return how many were removed."""
    keep = reachable(store, pointers)
    dead = store.digests() - keep
    for d in dead:
        os.remove(store.path_of(d))
    return len(dead)


def pointer_diff(store: ContentStore, old_ptr: dict, new_ptr: dict) -> dict[str, list[str]]:
    """Added/removed/modified files between two directory pointers, from the store alone."""
    old = json.loads(store.get_bytes(old_ptr["digest"]))
    new = json.loads(store.get_bytes(new_ptr["digest"]))
    return diff_manifests(old, new)


def chunked_add(store: ContentStore, path: str | os.PathLike, chunk_size: int) -> list[str]:
    """Store a file as fixed-size chunks; return the recipe (list of chunk digests)."""
    recipe = []
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            recipe.append(store.add_bytes(chunk))
    return recipe


def chunked_get(store: ContentStore, recipe: list[str]) -> bytes:
    """Reassemble a file from its recipe."""
    return b"".join(store.get_bytes(d) for d in recipe)


def promote_if_better(registry: ModelRegistry, name: str, version: int, metric: str,
                      min_gain: float) -> bool:
    """Stage a version and promote it to Production only if it beats Production by min_gain."""
    rec = registry.get(name, version)
    registry.transition(name, version, "Staging", reason="candidate")
    prod = registry.latest(name, "Production")
    score = rec["metrics"][metric]
    if prod is not None and score < prod["metrics"][metric] + min_gain:
        registry._log("gate_failed", name, version,
                      reason=f"{metric} {score} < {prod['metrics'][metric]} + {min_gain}")
        registry._save()
        return False
    base = "none" if prod is None else prod["metrics"][metric]
    registry.transition(name, version, "Production", reason=f"{metric} {score} vs {base}")
    return True


def winners(store, datasets: dict) -> dict:
    """Exercise 6 (Step 7). For each dataset name -> (X, y, when): the best version by AUC and its margin to the second best.
    A large margin on one dataset is still one offline comparison: the winner goes to shadow mode or an A/B test, because
    offline data cannot show how users react to the new answers."""
    out = {}
    for name, (X, y, when) in datasets.items():
        store.evaluate_all(name, X, y, when)
        rk = store.ranking(name, when)
        out[name] = {"best": rk[0][0], "margin": round(rk[0][1] - rk[1][1], 3) if len(rk) > 1 else None}
    return out
