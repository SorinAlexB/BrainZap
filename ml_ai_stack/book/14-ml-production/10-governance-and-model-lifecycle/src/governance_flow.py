"""Helpers that wire the governed registry to the demo model (chapter 14.10)."""
from __future__ import annotations

from typing import Any

from audit_chain import AuditLog
from governance_demo_data import make_card
from governed_registry import GovernedRegistry, Policy

ROLES = {"alice": {"developer"}, "dan": {"developer"}, "rita": {"reviewer"},
         "bob": {"approver"}, "carol": {"approver"}, "erin": {"approver", "developer"}}
GATES = {"accuracy": (">=", 0.95), "worst_group_recall_malignant": (">=", 0.8)}
MODEL = "cancer-clf"


class Clock:
    """Deterministic clock: 1.0, 2.0, 3.0, ... so printed audit logs are stable."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def make_registry(today: str = "2026-03-10") -> GovernedRegistry:
    policy = Policy(metric_gates=dict(GATES))
    return GovernedRegistry(policy, {k: set(v) for k, v in ROLES.items()}, AuditLog(clock=Clock()),
                            today=lambda: today)


def register_version(reg: GovernedRegistry, digest: str, ev: dict[str, Any], C: float = 1.0,
                     actor: str = "alice", parent: int | None = None) -> int:
    lineage: dict[str, Any] = {"code_commit": "abc123", "data_digest": digest, "params": {"C": C}, "seed": 0}
    if parent is not None:
        lineage["parent"] = parent
    n = len(reg.models.get(MODEL, [])) + 1
    card = make_card(MODEL, n, actor, ev, digest, C)
    return reg.register(MODEL, actor, "sha256:artifact", lineage, ev["overall"], card)


def promote(reg: GovernedRegistry, version: int, to: str, requester: str, approvers: list[str],
            reason: str = "routine") -> str:
    rid = reg.request(MODEL, version, to, requester, reason)
    status = "open"
    for a in approvers:
        status = reg.approve(rid, a)
    return status


def to_production(reg: GovernedRegistry, version: int) -> str:
    promote(reg, version, "staging", "alice", ["rita"])
    for c in ("fairness_review", "security_scan"):
        reg.record_check(MODEL, version, "rita", c, True, "ok")
    return promote(reg, version, "production", "alice", ["bob", "carol"], "release")
