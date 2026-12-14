"""A small pipeline runner: tasks form a DAG, outputs are cached by content, and a
change re-runs only what it affects. Chapter 14.9."""
from __future__ import annotations

import hashlib
import json
import pickle
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np


# ------------------------------------------------------------------ hashing

def digest(obj: Any) -> str:
    """Stable SHA-256 hex digest of a Python object.

    Handles numbers, strings, None, lists, tuples, dicts (key order ignored),
    NumPy arrays (dtype, shape and bytes); anything else is pickled."""
    h = hashlib.sha256()
    _feed(h, obj)
    return h.hexdigest()


def _feed(h: "hashlib._Hash", obj: Any) -> None:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        h.update(f"{type(obj).__name__}:{obj!r};".encode())
    elif isinstance(obj, (list, tuple)):
        h.update(f"{type(obj).__name__}[{len(obj)}](".encode())
        for item in obj:
            _feed(h, item)
        h.update(b")")
    elif isinstance(obj, dict):
        h.update(f"dict[{len(obj)}](".encode())
        for k in sorted(obj, key=repr):
            _feed(h, k)
            _feed(h, obj[k])
        h.update(b")")
    elif isinstance(obj, np.ndarray):
        h.update(f"ndarray:{obj.dtype}:{obj.shape};".encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    else:
        h.update(b"pickle:")
        h.update(pickle.dumps(obj, protocol=4))


def code_fingerprint(fn: Callable) -> str:
    """Digest of a function's compiled code (bytecode, constants, names), so
    editing the logic changes it but editing a comment or whitespace does not.
    Works for functions defined with exec, where inspect.getsource cannot.

    Limitation: only the function's own code is hashed. Functions it calls and
    globals it reads are not, so editing a helper or a module-level constant leaves
    the fingerprint (and hence the cache key) unchanged and gives a stale cache hit.
    Pass settings as task parameters, which are part of the key."""
    def walk(code: types.CodeType) -> list:
        consts = [walk(c) if isinstance(c, types.CodeType) else c for c in code.co_consts]
        return [code.co_code, consts, code.co_names, code.co_varnames]
    return digest(walk(fn.__code__))


# ----------------------------------------------------------------- the DAG

@dataclass
class Task:
    """One step. `fn` is called as fn(*dep_outputs, **params), with the outputs
    of `deps` passed positionally in the order listed."""
    name: str
    fn: Callable
    deps: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


class CycleError(ValueError):
    """Raised when the task graph has a cycle."""


@dataclass
class Cache:
    """Content-addressed store of task outputs: key -> (output, output digest).
    With a directory, entries persist across processes as pickle files."""
    directory: Path | None = None
    _mem: dict[str, tuple[Any, str]] = field(default_factory=dict)

    def get(self, key: str) -> tuple[Any, str] | None:
        if key in self._mem:
            return self._mem[key]
        if self.directory is not None:
            p = Path(self.directory) / f"{key}.pkl"
            if p.exists():
                self._mem[key] = pickle.loads(p.read_bytes())
                return self._mem[key]
        return None

    def put(self, key: str, output: Any, out_digest: str) -> None:
        self._mem[key] = (output, out_digest)
        if self.directory is not None:
            Path(self.directory).mkdir(parents=True, exist_ok=True)
            (Path(self.directory) / f"{key}.pkl").write_bytes(pickle.dumps((output, out_digest), protocol=4))

    def __len__(self) -> int:
        return len(self._mem)


class Pipeline:
    """A DAG of tasks."""

    def __init__(self, tasks: list[Task]):
        self.tasks = {t.name: t for t in tasks}
        if len(self.tasks) != len(tasks):
            raise ValueError("duplicate task names")
        for t in tasks:
            for d in t.deps:
                if d not in self.tasks:
                    raise ValueError(f"task {t.name!r} depends on unknown task {d!r}")
        self.order = self.topological_order()

    def topological_order(self) -> list[str]:
        """Kahn's algorithm; ties broken by declaration order so the result is
        deterministic. Raises CycleError if some tasks can never run."""
        indeg = {n: len(t.deps) for n, t in self.tasks.items()}
        children: dict[str, list[str]] = {n: [] for n in self.tasks}
        for n, t in self.tasks.items():
            for d in t.deps:
                children[d].append(n)
        ready = [n for n in self.tasks if indeg[n] == 0]
        out: list[str] = []
        while ready:
            n = ready.pop(0)
            out.append(n)
            for c in children[n]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
        if len(out) != len(self.tasks):
            stuck = sorted(set(self.tasks) - set(out))
            raise CycleError(f"cycle among tasks: {stuck}")
        return out

    def levels(self) -> list[list[str]]:
        """Group tasks into waves: every task in a wave depends only on earlier
        waves, so each wave could run in parallel. len(levels) is the length of
        the longest dependency chain (the critical path in task counts)."""
        depth: dict[str, int] = {}
        for n in self.order:
            depth[n] = 1 + max((depth[d] for d in self.tasks[n].deps), default=-1)
        return [[n for n in self.order if depth[n] == k] for k in range(max(depth.values()) + 1)]

    def downstream(self, name: str) -> set[str]:
        """All tasks that (transitively) depend on `name`."""
        out: set[str] = set()
        frontier = [name]
        while frontier:
            cur = frontier.pop()
            for n, t in self.tasks.items():
                if cur in t.deps and n not in out:
                    out.add(n)
                    frontier.append(n)
        return out

    def run(self, cache: Cache, overrides: dict[str, dict[str, Any]] | None = None
            ) -> "RunReport":
        """Execute in topological order. A task is skipped (status "cached") when
        an entry exists under its key = digest of (name, code, params, digests
        of its inputs). A failing task is recorded as "failed" and everything
        that depends on it as "skipped"; independent branches still run.

        `overrides` replaces parameters per task for this run (task name -> dict)."""
        overrides = overrides or {}
        outputs: dict[str, Any] = {}
        out_digests: dict[str, str] = {}
        status: dict[str, str] = {}
        errors: dict[str, str] = {}
        for n in self.order:
            t = self.tasks[n]
            if any(status[d] in ("failed", "skipped") for d in t.deps):
                status[n] = "skipped"
                continue
            params = {**t.params, **overrides.get(n, {})}
            key = digest([n, code_fingerprint(t.fn), params, [out_digests[d] for d in t.deps]])
            hit = cache.get(key)
            if hit is not None:
                outputs[n], out_digests[n] = hit
                status[n] = "cached"
                continue
            try:
                result = t.fn(*[outputs[d] for d in t.deps], **params)
            except Exception as exc:  # noqa: BLE001 - a task may fail in any way
                status[n] = "failed"
                errors[n] = f"{type(exc).__name__}: {exc}"
                continue
            outputs[n], out_digests[n] = result, digest(result)
            cache.put(key, result, out_digests[n])
            status[n] = "ran"
        return RunReport(status=status, outputs=outputs, errors=errors, order=self.order)


@dataclass
class RunReport:
    status: dict[str, str]
    outputs: dict[str, Any]
    errors: dict[str, str]
    order: list[str]

    def summary(self) -> str:
        """One line per task in execution order."""
        return "\n".join(f"{n:<10} {self.status[n]}" for n in self.order)

    def ran(self) -> list[str]:
        return [n for n in self.order if self.status[n] == "ran"]

    def ok(self) -> bool:
        return all(s in ("ran", "cached") for s in self.status.values())


def to_mermaid(pipeline: Pipeline) -> str:
    """Mermaid flowchart text of the DAG."""
    lines = ["flowchart LR"]
    for n in pipeline.order:
        deps = pipeline.tasks[n].deps
        if deps:
            lines += [f"  {d} --> {n}" for d in deps]
        else:
            lines.append(f"  {n}")
    return "\n".join(lines)


def to_json(report: RunReport) -> str:
    """Status of a run as JSON, for logging."""
    return json.dumps({"order": report.order, "status": report.status, "errors": report.errors})
