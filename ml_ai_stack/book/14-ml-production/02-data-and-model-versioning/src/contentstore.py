"""A content-addressed store for data and model files: a mini DVC for chapter 14.2.

file_digest      hash a file in chunks (constant memory)
manifest         map every file of a directory to its digest
tree_digest      one digest for a whole directory: the hash of its canonical manifest
ContentStore     objects stored under their own digest: add, get, has, verify
track / checkout write a small pointer file to commit to git; restore the data from it
diff_manifests   which files were added, removed or modified between two versions
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

CHUNK = 1 << 20  # 1 MiB


def file_digest(path: str | os.PathLike, algo: str = "sha256") -> str:
    """Hex digest of a file's bytes, read in 1 MiB chunks."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def manifest(directory: str | os.PathLike, algo: str = "sha256") -> dict[str, str]:
    """Map every file under `directory` (POSIX relative path) to its digest."""
    root = Path(directory)
    return {p.relative_to(root).as_posix(): file_digest(p, algo)
            for p in sorted(root.rglob("*")) if p.is_file()}


def manifest_bytes(man: dict[str, str]) -> bytes:
    """Canonical serialisation of a manifest: sorted keys, no whitespace."""
    return json.dumps(man, sort_keys=True, separators=(",", ":")).encode()


def tree_digest(man: dict[str, str], algo: str = "sha256") -> str:
    """Digest of a directory: the hash of its canonical manifest.

    Renaming, adding, removing or editing any file changes it; the order in which
    the operating system lists files does not.
    """
    return hashlib.new(algo, manifest_bytes(man)).hexdigest()


class ContentStore:
    """Files stored at objects/<first 2 hex chars>/<remaining chars> of their digest."""

    def __init__(self, root: str | os.PathLike, algo: str = "sha256"):
        self.root = Path(root)
        self.algo = algo
        (self.root / "objects").mkdir(parents=True, exist_ok=True)

    def path_of(self, digest: str) -> Path:
        return self.root / "objects" / digest[:2] / digest[2:]

    def has(self, digest: str) -> bool:
        return self.path_of(digest).exists()

    def _write(self, digest: str, write_tmp) -> None:
        dest = self.path_of(digest)
        if dest.exists():
            return                      # already stored: deduplication for free
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        write_tmp(tmp)
        os.replace(tmp, dest)           # atomic: a crash never leaves a half-written object

    def add_file(self, path: str | os.PathLike) -> str:
        """Store a copy of the file (once, however often it is added) and return its digest."""
        d = file_digest(path, self.algo)
        self._write(d, lambda tmp: shutil.copyfile(path, tmp))
        return d

    def add_bytes(self, data: bytes) -> str:
        d = hashlib.new(self.algo, data).hexdigest()
        self._write(d, lambda tmp: tmp.write_bytes(data))
        return d

    def get_bytes(self, digest: str) -> bytes:
        return self.path_of(digest).read_bytes()

    def get_file(self, digest: str, dest: str | os.PathLike) -> None:
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.path_of(digest), dest)

    def digests(self) -> set[str]:
        objs = self.root / "objects"
        return {p.parent.name + p.name for p in objs.glob("??/*")
                if p.is_file() and p.suffix != ".tmp"}

    def size_bytes(self) -> int:
        return sum(self.path_of(d).stat().st_size for d in self.digests())

    def verify(self) -> list[str]:
        """Digests whose stored bytes no longer hash to their name (corruption)."""
        return sorted(d for d in self.digests() if file_digest(self.path_of(d), self.algo) != d)


def track(path: str | os.PathLike, store: ContentStore) -> dict:
    """Store a file or directory and write `<path>.ptr.json`, the small file you commit to git."""
    p = Path(path)
    if p.is_dir():
        man = manifest(p, store.algo)
        for rel in man:
            store.add_file(p / rel)
        ptr = {"path": p.name, "kind": "dir", "digest": store.add_bytes(manifest_bytes(man)),
               "files": len(man)}
    else:
        ptr = {"path": p.name, "kind": "file", "digest": store.add_file(p),
               "size": p.stat().st_size}
    ptr["algo"] = store.algo
    Path(str(p) + ".ptr.json").write_text(json.dumps(ptr, indent=2, sort_keys=True) + "\n")
    return ptr


def checkout(pointer: dict, store: ContentStore, dest: str | os.PathLike) -> None:
    """Rebuild the tracked file or directory at `dest` from the store."""
    dest = Path(dest)
    if pointer["kind"] == "file":
        store.get_file(pointer["digest"], dest)
        return
    man = json.loads(store.get_bytes(pointer["digest"]))
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for rel, d in man.items():
        store.get_file(d, dest / rel)


def diff_manifests(old: dict[str, str], new: dict[str, str]) -> dict[str, list[str]]:
    """Files added, removed and modified between two manifests, each sorted."""
    return {
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "modified": sorted(k for k in old.keys() & new.keys() if old[k] != new[k]),
    }
