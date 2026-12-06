"""Solutions to the exercises of chapter 14.9. Tested by tests/test_pipeline_ci.py.

Written answers are in the docstrings."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_ci_checks import canary_route  # noqa: E402
from pipeline_dag import Cache, Pipeline, Task  # noqa: E402


def critical_path(pipeline: Pipeline) -> list[str]:
    """Exercise 1. One longest chain of dependent tasks (by task count).

    Dynamic programming over the topological order: the best chain ending at a
    task extends the best chain of its deepest dependency. Its length equals
    len(pipeline.levels()), the lower bound on the number of sequential waves."""
    best: dict[str, list[str]] = {}
    for name in pipeline.order:
        deps = pipeline.tasks[name].deps
        prefix = max((best[d] for d in deps), key=len, default=[])
        best[name] = prefix + [name]
    return max(best.values(), key=len)


# Exercise 2 -----------------------------------------------------------------

_SETTINGS = {"scale": 2}


def _scaled_reads_global(x: int) -> int:
    return x * _SETTINGS["scale"]          # reads state that is NOT in the cache key


def _scaled_explicit(x: int, scale: int) -> int:
    return x * scale                        # scale is a parameter, so it is in the key


def stale_cache_demo() -> tuple[tuple[int, int], tuple[int, int]]:
    """Exercise 2. Returns ((first, second) for the buggy task, (first, second) for
    the fixed one), where `second` is the result after the setting changes from 2 to 3.

    The buggy task keeps returning 10 (a stale hit): its key is unchanged because
    the global is not an input. The fixed task gets scale as a parameter, so the key
    changes and it returns 15. Expected: ((10, 10), (10, 15))."""
    cache = Cache()
    buggy = Pipeline([Task("s", _scaled_reads_global, params={"x": 5})])
    _SETTINGS["scale"] = 2
    first = buggy.run(cache).outputs["s"]
    _SETTINGS["scale"] = 3
    second = buggy.run(cache).outputs["s"]
    _SETTINGS["scale"] = 2
    fixed = Pipeline([Task("s", _scaled_explicit, params={"x": 5, "scale": 2})])
    f1 = fixed.run(cache).outputs["s"]
    f2 = fixed.run(cache, {"s": {"scale": 3}}).outputs["s"]
    return (first, second), (f1, f2)


# Exercise 3 -----------------------------------------------------------------

def release_decision(new_slices: dict[str, float], base_slices: dict[str, float],
                     tolerance: float, gain_low: float) -> tuple[bool, list[str]]:
    """Exercise 3. Promote only if the lower end of the gain's confidence interval
    is above zero AND no slice regressed by more than `tolerance`.

    Returns (promote, reasons-for-refusal)."""
    reasons = []
    if gain_low <= 0:
        reasons.append("gain not distinguishable from zero")
    for name in sorted(s for s, b in base_slices.items() if new_slices.get(s, float("-inf")) < b - tolerance):
        reasons.append(f"slice {name} regressed")
    return not reasons, reasons


# Exercise 4 -----------------------------------------------------------------

def ramp_violations(ids: list[str], small: float, big: float) -> int:
    """Exercise 4. Number of ids sent to the canary at fraction `small` but to
    stable at the larger fraction `big`. It is 0 for canary_route because an id's
    bucket is a fixed number in [0, 1) and it is canary exactly when bucket < fraction;
    raising the fraction can only add ids. So users never bounce back to the stable
    model during a ramp-up."""
    return sum(1 for i in ids if canary_route(i, small) == "canary" and canary_route(i, big) == "stable")


# Exercise 5 -----------------------------------------------------------------

def rerun_time(pipeline: Pipeline, seconds: dict[str, float], changed: str) -> float:
    """Exercise 5. Wall-clock time of a re-run after `changed` changes, with
    unlimited workers and no early cutoff: the changed task and everything
    downstream of it re-run, the rest are cache hits that cost nothing.
    The answer is the heaviest chain (by seconds) inside the affected set."""
    affected = {changed} | pipeline.downstream(changed)
    finish: dict[str, float] = {}
    for name in pipeline.order:
        if name not in affected:
            continue
        start = max((finish[d] for d in pipeline.tasks[name].deps if d in affected), default=0.0)
        finish[name] = start + seconds[name]
    return max(finish.values())


# Exercise 6 -----------------------------------------------------------------

def risky_actions(actions, max_replica_drop: float = 0.5) -> list[str]:
    """Exercise 6. Names of plan actions that deserve a human's approval before apply.

    An action is risky if it deletes anything, or if it lowers an endpoint's
    `replicas` by more than `max_replica_drop` of the old value. Everything else
    (creates, harmless updates) can go through automatically."""
    risky = []
    for a in actions:
        if a.op == "delete":
            risky.append(a.name)
        elif a.op == "update" and "replicas" in a.changes:
            old, new = a.changes["replicas"]
            if old and new is not None and (old - new) / old > max_replica_drop:
                risky.append(a.name)
    return risky


def diagnose(report: list[dict]) -> list[str]:
    """Exercise 7 (Step 11). One sentence per non-passing dataset: an ERROR points at preprocessing (the pipeline cannot
    handle that oddity), a FAIL on `recent_window` at drift, a FAIL on `base_case` at a broken artifact or feature, any
    other FAIL at weak robustness to that oddity. After a production incident where age arrived as text, add an
    `age_as_text` dataset (a few percent of ages as strings) so the suite catches it next time."""
    out = []
    for r in report:
        if r["status"] == "pass":
            continue
        name = r["dataset"]
        if r["status"] == "ERROR":
            out.append(f"{name}: raised {r.get('detail', 'an error')}; fix preprocessing")
        elif name == "recent_window":
            out.append(f"{name}: accuracy {r['accuracy']} below {r['bound']}; recent data differ from training data (drift)")
        elif name == "base_case":
            out.append(f"{name}: failed the loose bound; suspect a broken artifact or a changed feature")
        else:
            out.append(f"{name}: accuracy {r['accuracy']} below {r['bound']}; the model is not robust to this oddity")
    return out
