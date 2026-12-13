"""Model versions: a contract check decides between a new version and a new endpoint (chapter 15.22)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    """What a client can rely on: input names and types, output names and types, and the label set."""
    inputs: tuple[tuple[str, str], ...]
    outputs: tuple[tuple[str, str], ...]
    labels: tuple[str, ...] = ()


def breaking_changes(old: Contract, new: Contract) -> list[str]:
    """Human-readable list of changes that can break an existing client. Empty means compatible.

    Compatible: extra optional outputs. Breaking: removed or retyped inputs or outputs, extra required inputs,
    removed labels, or labels added (a client that switches on the label set will meet an unknown value).
    """
    problems = []
    oi, ni = dict(old.inputs), dict(new.inputs)
    oo, no = dict(old.outputs), dict(new.outputs)
    for name, t in oi.items():
        if name not in ni:
            problems.append(f"input {name!r} removed")
        elif ni[name] != t:
            problems.append(f"input {name!r} changed type {t} -> {ni[name]}")
    for name in ni.keys() - oi.keys():
        problems.append(f"new required input {name!r}")
    for name, t in oo.items():
        if name not in no:
            problems.append(f"output {name!r} removed")
        elif no[name] != t:
            problems.append(f"output {name!r} changed type {t} -> {no[name]}")
    if set(old.labels) != set(new.labels):
        problems.append(f"label set changed {sorted(set(old.labels) ^ set(new.labels))}")
    return problems


def deployment_for(old: Contract, new: Contract, endpoint: str, old_version: str, new_version: str) -> dict[str, str]:
    """Same contract: the new version goes behind the same endpoint. Changed contract: a new model on a new endpoint."""
    problems = breaking_changes(old, new)
    if not problems:
        return {"endpoint": endpoint, "version": new_version, "action": "new version on the same endpoint"}
    return {"endpoint": f"{endpoint}-{new_version}", "version": new_version, "action": "new model, new endpoint: " + "; ".join(problems)}
