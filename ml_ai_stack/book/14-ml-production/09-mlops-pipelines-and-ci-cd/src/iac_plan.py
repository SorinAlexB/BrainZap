"""Infrastructure as code in miniature: declare, plan, apply, detect drift. Chapter 14.9.

The desired state is YAML (a list of named resources); the "cloud" is a dict. `plan`
compares the two and lists create / update / delete actions, `apply` executes them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import yaml

State = dict[str, dict]


def content_digest(blob: bytes) -> str:
    """The address of a model file in a content store: sha256 of its bytes."""
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def parse_desired(text: str, store: dict[str, bytes] | None = None) -> State:
    """Parse YAML `resources:` into {name: properties}; check references.

    Every resource needs a unique `name` and a `type`. A `model` resource names its
    artifact by `digest`, and when a `store` is given the digest must exist in it. A
    resource's `model` and `depends_on` entries must name other resources.
    """
    doc = yaml.safe_load(text)
    out: State = {}
    for res in doc["resources"]:
        res = dict(res)
        name = res.pop("name")
        if name in out:
            raise ValueError(f"duplicate resource name: {name}")
        if "type" not in res:
            raise ValueError(f"{name}: missing type")
        out[name] = res
    for name, res in out.items():
        refs = list(res.get("depends_on", []))
        if "model" in res:
            refs.append(res["model"])
        for ref in refs:
            if ref not in out:
                raise ValueError(f"{name}: unknown reference {ref!r}")
        if res["type"] == "model" and store is not None and res["digest"] not in store:
            raise ValueError(f"{name}: digest {res['digest'][:19]}... not in the artifact store")
    return out


@dataclass
class Action:
    op: str                      # "create" | "update" | "delete"
    name: str
    changes: dict = field(default_factory=dict)    # field -> (old, new); old/new None when absent

    def __str__(self) -> str:
        sign = {"create": "+", "update": "~", "delete": "-"}[self.op]
        if self.op == "create":
            detail = ", ".join(f"{k}={_short(v)}" for k, (_, v) in sorted(self.changes.items()))
        else:
            detail = ", ".join(f"{k}: {_short(a)} -> {_short(b)}" for k, (a, b) in sorted(self.changes.items()))
        return f"{sign} {self.op} {self.name}" + (f" ({detail})" if detail else "")


def _short(value: object) -> str:
    """Show long strings (digests) as their first 19 characters."""
    text = repr(value)
    return text if len(text) <= 24 else text[:20] + "...'"


def _deps(res: dict) -> list[str]:
    return list(res.get("depends_on", [])) + ([res["model"]] if "model" in res else [])


def _order(state: State) -> list[str]:
    """Names so that every resource comes after the resources it refers to."""
    done: list[str] = []

    def visit(name: str, path: tuple[str, ...] = ()) -> None:
        if name in done:
            return
        if name in path:
            raise ValueError("dependency cycle: " + " -> ".join(path + (name,)))
        for dep in _deps(state[name]):
            if dep in state:
                visit(dep, path + (name,))
        done.append(name)

    for name in sorted(state):
        visit(name)
    return done


def plan(desired: State, current: State) -> list[Action]:
    """Actions that turn `current` into `desired`.

    Creates and updates come first, in dependency order; deletes come last, in reverse
    order of the current state's dependencies, so nothing is removed while something
    still points at it.
    """
    actions: list[Action] = []
    for name in _order(desired):
        want = desired[name]
        if name not in current:
            actions.append(Action("create", name, {k: (None, v) for k, v in sorted(want.items())}))
            continue
        have = current[name]
        changes = {k: (have.get(k), want.get(k)) for k in sorted(set(have) | set(want))
                   if have.get(k) != want.get(k)}
        if changes:
            actions.append(Action("update", name, changes))
    gone = [n for n in reversed(_order(current)) if n not in desired]
    actions.extend(Action("delete", n) for n in gone)
    return actions


def apply(actions: list[Action], desired: State, current: State) -> int:
    """Execute the actions against `current` (the stand-in for the cloud); return how many ran."""
    for a in actions:
        if a.op == "delete":
            del current[a.name]
        else:
            current[a.name] = {k: v for k, v in desired[a.name].items()}
    return len(actions)
