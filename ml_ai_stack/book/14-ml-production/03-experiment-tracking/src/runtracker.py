"""A tiny file-based experiment tracker for chapter 14.3.

Layout on disk (everything is plain JSON, so you can read it with `cat`):

    root/<experiment>/<run_id>/run.json        params, tags, environment, status, times
    root/<experiment>/<run_id>/metrics.jsonl   one JSON object per logged metric value
    root/<experiment>/<run_id>/artifacts/...   files saved by the run, digests in run.json

A run id is claimed with `os.mkdir`, which either creates the directory or fails,
so two processes can never get the same id.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable

RUNNING, FINISHED, FAILED = "RUNNING", "FINISHED", "FAILED"
ENV_VARS = ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")


def capture_env(packages: Iterable[str] = ("numpy", "scikit-learn", "torch"),
                code_version: str | None = None) -> dict[str, Any]:
    """Record what is needed to rebuild the software environment of a run."""
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
        "env_vars": {k: os.environ.get(k) for k in ENV_VARS},
        "code_version": code_version,
    }


def hash_files(paths: Iterable[str | os.PathLike]) -> str:
    """SHA-256 over (name, bytes) of the given files, in sorted-name order."""
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def config_hash(params: dict[str, Any], ignore: Iterable[str] = ()) -> str:
    """Short digest of a parameter dict (key order does not matter)."""
    keep = {k: v for k, v in params.items() if k not in set(ignore)}
    blob = json.dumps(keep, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)   # readers see the old file or the new one, never half of one


class Run:
    """One tracked run. Use as a context manager so the status is always closed."""

    def __init__(self, path: Path, record: dict[str, Any], clock: Callable[[], float]):
        self.path, self.record, self._clock = path, record, clock

    @property
    def run_id(self) -> str:
        return self.record["run_id"]

    def log_param(self, key: str, value: Any) -> None:
        """Parameters are write-once: changing one after logging would falsify the record."""
        params = self.record["params"]
        if key in params and params[key] != value:
            raise ValueError(f"param {key!r} already set to {params[key]!r}")
        params[key] = value
        self._save()

    def log_params(self, params: dict[str, Any]) -> None:
        for k, v in params.items():
            self.log_param(k, v)

    def set_tag(self, key: str, value: str) -> None:
        self.record["tags"][key] = value
        self._save()

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        """Append one value. Appending a line is cheap and survives a crash."""
        line = {"name": name, "value": float(value), "step": step, "time": self._clock()}
        with open(self.path / "metrics.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    def log_artifact(self, name: str, data: bytes | str | os.PathLike) -> str:
        """Store content under artifacts/ and record its SHA-256.

        `bytes` are written as given, a `str` is text, a `Path` is the file to copy.
        """
        if isinstance(data, os.PathLike):
            data = Path(data).read_bytes()
        elif isinstance(data, str):
            data = data.encode()
        if ".." in Path(name).parts or Path(name).is_absolute():
            raise ValueError("artifact name must be a relative path inside the run")
        dest = self.path / "artifacts" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        self.record["artifacts"][name] = {"sha256": digest, "bytes": len(data)}
        self._save()
        return digest

    def finish(self, status: str = FINISHED, error: str | None = None) -> None:
        self.record["status"] = status
        self.record["end_time"] = self._clock()
        if error:
            self.record["error"] = error
        self._save()

    def _save(self) -> None:
        _write_json_atomic(self.path / "run.json", self.record)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.finish(FINISHED)
        else:
            self.finish(FAILED, "".join(traceback.format_exception_only(exc_type, exc)).strip())
        return False   # never swallow the exception


class Tracker:
    """Creates runs and reads them back."""

    def __init__(self, root: str | os.PathLike, clock: Callable[[], float] = time.time):
        self.root = Path(root)
        self.clock = clock

    def start_run(self, experiment: str, params: dict[str, Any] | None = None, *,
                  seed: int | None = None, tags: dict[str, str] | None = None,
                  code_version: str | None = None, env: dict[str, Any] | None = None) -> Run:
        exp_dir = self.root / experiment
        exp_dir.mkdir(parents=True, exist_ok=True)
        n = len([p for p in exp_dir.iterdir() if p.is_dir()]) + 1
        while True:
            run_id = f"run-{n:04d}"
            try:
                (exp_dir / run_id).mkdir()       # atomic claim
                break
            except FileExistsError:
                n += 1
        path = exp_dir / run_id
        (path / "artifacts").mkdir()
        record = {
            "run_id": run_id, "experiment": experiment, "status": RUNNING,
            "params": {}, "seed": seed, "tags": dict(tags or {}),
            "start_time": self.clock(), "end_time": None, "artifacts": {},
            "env": env if env is not None else capture_env(code_version=code_version),
        }
        run = Run(path, record, self.clock)
        run.log_params(params or {})
        run._save()
        return run

    def load(self, experiment: str, run_id: str) -> "RunRecord":
        return RunRecord(self.root / experiment / run_id)

    def runs(self, experiment: str, status: str | None = FINISHED) -> list["RunRecord"]:
        exp_dir = self.root / experiment
        if not exp_dir.exists():
            return []
        out = [RunRecord(p) for p in sorted(exp_dir.iterdir()) if (p / "run.json").exists()]
        return [r for r in out if status is None or r.status == status]


class RunRecord:
    """Read-only view of a run on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.record = json.loads((self.path / "run.json").read_text())

    run_id = property(lambda s: s.record["run_id"])
    params = property(lambda s: s.record["params"])
    status = property(lambda s: s.record["status"])
    seed = property(lambda s: s.record["seed"])
    env = property(lambda s: s.record["env"])

    def metric_history(self, name: str) -> list[tuple[int | None, float]]:
        """All (step, value) pairs for a metric, in the order logged."""
        f = self.path / "metrics.jsonl"
        if not f.exists():
            return []
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        return [(r["step"], r["value"]) for r in rows if r["name"] == name]

    def metric(self, name: str, how: str = "last") -> float:
        """Summary of a metric's history: last, min or max."""
        values = [v for _, v in self.metric_history(name)]
        if not values:
            raise KeyError(f"{self.run_id} has no metric {name!r}")
        return {"last": values[-1], "min": min(values), "max": max(values)}[how]

    def verify_artifacts(self) -> list[str]:
        """Names of artifacts whose bytes no longer match the recorded digest."""
        bad = []
        for name, info in self.record["artifacts"].items():
            data = (self.path / "artifacts" / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                bad.append(name)
        return bad


def best_run(runs: list[RunRecord], metric: str, mode: str = "min", how: str = "last") -> RunRecord:
    """The run with the smallest (mode='min') or largest (mode='max') metric."""
    pick = min if mode == "min" else max
    return pick(runs, key=lambda r: r.metric(metric, how))


def diff_params(a: RunRecord, b: RunRecord) -> dict[str, tuple[Any, Any]]:
    """Parameters that differ between two runs, as {name: (value_in_a, value_in_b)}."""
    keys = set(a.params) | set(b.params)
    return {k: (a.params.get(k), b.params.get(k)) for k in sorted(keys)
            if a.params.get(k) != b.params.get(k)}


def compare(runs: list[RunRecord], metrics: list[str], params: list[str] | None = None,
            sort_by: str | None = None, descending: bool = False) -> list[dict[str, Any]]:
    """One row per run: id, chosen params, last value of chosen metrics."""
    rows = []
    for r in runs:
        row: dict[str, Any] = {"run": r.run_id}
        for p in params or []:
            row[p] = r.params.get(p)
        for m in metrics:
            row[m] = r.metric(m)
        rows.append(row)
    if sort_by:
        rows.sort(key=lambda x: x[sort_by], reverse=descending)
    return rows


def format_table(rows: list[dict[str, Any]], digits: int = 4) -> str:
    """Fixed-width text table for a list of row dicts."""
    if not rows:
        return "(no runs)"
    cols = list(rows[0])

    def cell(v: Any) -> str:
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    width = {c: max(len(c), *(len(cell(r[c])) for r in rows)) for c in cols}
    lines = ["  ".join(c.rjust(width[c]) for c in cols)]
    lines += ["  ".join(cell(r[c]).rjust(width[c]) for c in cols) for r in rows]
    return "\n".join(lines)


def aggregate_over_seeds(runs: list[RunRecord], metric: str,
                         ignore: Iterable[str] = ("seed",)) -> list[dict[str, Any]]:
    """Group runs whose params match except for `ignore`; report mean, sample std, n."""
    groups: dict[str, list[RunRecord]] = {}
    for r in runs:
        groups.setdefault(config_hash(r.params, ignore), []).append(r)
    out = []
    for key, rs in groups.items():
        vals = [r.metric(metric) for r in rs]
        out.append({
            "config": key,
            "params": {k: v for k, v in rs[0].params.items() if k not in set(ignore)},
            "n": len(vals), "mean": statistics.fmean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else float("nan"),
        })
    return out


def reproduce(record: RunRecord, train_fn: Callable[[dict[str, Any], int], dict[str, float]],
              metrics: Iterable[str], tol: float = 0.0) -> dict[str, tuple[float, float, bool]]:
    """Re-run `train_fn(params, seed)` and compare with what the run recorded.

    Returns {metric: (recorded, new, within_tol)}. tol=0 asks for exact equality.
    """
    new = train_fn(dict(record.params), record.seed)
    result = {}
    for m in metrics:
        old = record.metric(m)
        ok = math.isclose(old, new[m], rel_tol=0.0, abs_tol=tol) if tol else old == new[m]
        result[m] = (old, new[m], ok)
    return result


def env_mismatches(a: dict[str, Any], b: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Fields of two environment records that differ (packages are flattened)."""
    def flat(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out.update(flat(v, f"{prefix}{k}."))
            else:
                out[f"{prefix}{k}"] = v
        return out
    fa, fb = flat(a), flat(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
