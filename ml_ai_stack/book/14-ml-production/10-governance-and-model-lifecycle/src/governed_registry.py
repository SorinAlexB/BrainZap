"""A model registry with governance: roles, approvals, policy gates, audit chain and retirement (chapter 14.10).

Stages: registered -> staging -> production -> archived -> deprecated -> retired.
Every state change goes through a request that must be approved under the policy, and every
request, approval, denial and transition is written to a hash-chained audit log.
"""
from __future__ import annotations

import copy
import datetime
import json
import operator
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from audit_chain import AuditLog
from modelcard_tools import card_matches_metrics, validate_card

STAGES = ("registered", "staging", "production", "archived", "deprecated", "retired")
ALLOWED = {
    "registered": {"staging", "retired"},
    "staging": {"production", "archived", "retired"},
    "production": {"archived"},
    "archived": {"production", "deprecated", "retired"},     # archived -> production is a rollback
    "deprecated": {"retired"},
    "retired": set(),
}
LINEAGE_FIELDS = ("code_commit", "data_digest", "params", "seed")
OPS = {">=": operator.ge, "<=": operator.le}


class PolicyError(Exception):
    """An action was refused. The message lists every reason."""


@dataclass
class Policy:
    metric_gates: dict[str, tuple[str, float]] = field(default_factory=dict)   # name -> (op, threshold)
    required_checks: tuple[str, ...] = ("fairness_review", "security_scan")
    approvals: dict[str, int] = field(default_factory=lambda: {
        "staging": 1, "production": 2, "archived": 1, "deprecated": 1, "retired": 1})
    roles_for: dict[str, str] = field(default_factory=lambda: {
        "staging": "reviewer", "production": "approver", "archived": "approver",
        "deprecated": "approver", "retired": "approver"})


class GovernedRegistry:
    def __init__(self, policy: Policy, roles: dict[str, set[str]], audit: AuditLog,
                 today: Callable[[], str] = lambda: datetime.date.today().isoformat()):
        self.policy, self.roles, self.audit, self.today = policy, roles, audit, today
        self.models: dict[str, list[dict[str, Any]]] = {}
        self.requests: dict[int, dict[str, Any]] = {}

    # ---- helpers -------------------------------------------------------------------------

    def _has(self, user: str, role: str) -> bool:
        return role in self.roles.get(user, set())

    def get(self, name: str, version: int) -> dict[str, Any]:
        return self.models[name][version - 1]

    def _deny(self, actor: str, action: str, subject: str, reasons: list[str]) -> None:
        self.audit.append(actor, f"{action}.denied", subject, reasons=reasons)
        raise PolicyError("; ".join(reasons))

    # ---- registration and evidence -------------------------------------------------------

    def register(self, name: str, actor: str, artifact_digest: str, lineage: dict[str, Any],
                 metrics: dict[str, float], card: dict[str, Any]) -> int:
        if not self._has(actor, "developer"):
            self._deny(actor, "register", name, [f"{actor} lacks role developer"])
        missing = [f for f in LINEAGE_FIELDS if f not in lineage]
        if missing:
            self._deny(actor, "register", name, [f"lineage missing {missing}"])
        versions = self.models.setdefault(name, [])
        v = len(versions) + 1
        versions.append({"version": v, "artifact": artifact_digest, "created_by": actor,
                         "lineage": copy.deepcopy(lineage), "metrics": dict(metrics),
                         "card": copy.deepcopy(card), "stage": "registered", "checks": {},
                         "consumers": [], "retire_after": None})
        self.audit.append(actor, "register", f"{name}:{v}", artifact=artifact_digest,
                          data_digest=lineage["data_digest"], code_commit=lineage["code_commit"])
        return v

    def update_card(self, name: str, version: int, actor: str, card: dict[str, Any]) -> None:
        """Cards may be corrected before promotion; each change is logged. Metrics are not editable."""
        rec = self.get(name, version)
        if rec["stage"] not in ("registered", "staging"):
            self._deny(actor, "update_card", f"{name}:{version}", [f"card is frozen in stage {rec['stage']}"])
        rec["card"] = copy.deepcopy(card)
        self.audit.append(actor, "update_card", f"{name}:{version}")

    def record_check(self, name: str, version: int, actor: str, check: str, passed: bool, evidence: str) -> None:
        if not self._has(actor, "reviewer"):
            self._deny(actor, "record_check", f"{name}:{version}", [f"{actor} lacks role reviewer"])
        self.get(name, version)["checks"][check] = {"passed": passed, "by": actor, "evidence": evidence}
        self.audit.append(actor, "record_check", f"{name}:{version}", check=check, passed=passed, evidence=evidence)

    def add_consumer(self, name: str, version: int, consumer: str, actor: str) -> None:
        rec = self.get(name, version)
        if rec["stage"] in ("deprecated", "retired"):
            self._deny(actor, "add_consumer", f"{name}:{version}", [f"no new consumers in stage {rec['stage']}"])
        rec["consumers"].append(consumer)
        self.audit.append(actor, "add_consumer", f"{name}:{version}", consumer=consumer)

    # ---- the approval workflow -----------------------------------------------------------

    def _gate_problems(self, rec: dict[str, Any], to: str) -> list[str]:
        """Conditions on the model version itself, independent of who approves."""
        problems: list[str] = []
        if to == "staging":
            problems += validate_card(rec["card"])
            problems += card_matches_metrics(rec["card"], rec["metrics"])
            for m, (op, thr) in self.policy.metric_gates.items():
                if m not in rec["metrics"]:
                    problems.append(f"gate metric {m} not recorded")
                elif not OPS[op](rec["metrics"][m], thr):
                    problems.append(f"gate failed: {m} = {rec['metrics'][m]} is not {op} {thr}")
        if to == "production":
            for c in self.policy.required_checks:
                if not rec["checks"].get(c, {}).get("passed"):
                    problems.append(f"required check not passed: {c}")
        if to == "deprecated" and not rec["retire_after"]:
            problems.append("announce a retirement date and replacement first")
        if to == "retired":
            if rec["consumers"]:
                problems.append(f"still used by {sorted(set(rec['consumers']))}")
            if rec["stage"] == "deprecated" and self.today() < rec["retire_after"]:
                problems.append(f"retirement date {rec['retire_after']} has not arrived")
        return problems

    def request(self, name: str, version: int, to: str, actor: str, reason: str, emergency: bool = False) -> int:
        rec = self.get(name, version)
        subject = f"{name}:{version}"
        if to not in ALLOWED[rec["stage"]]:
            self._deny(actor, "request", subject, [f"transition {rec['stage']} -> {to} is not allowed"])
        if not reason.strip():
            self._deny(actor, "request", subject, ["a reason is required"])
        if not (self._has(actor, "developer") or self._has(actor, "reviewer") or self._has(actor, "approver")):
            self._deny(actor, "request", subject, [f"{actor} has no role"])
        if emergency and not (rec["stage"] == "archived" and to == "production"):
            self._deny(actor, "request", subject, ["emergency path exists only for rollback to production"])
        problems = self._gate_problems(rec, to) if not emergency else []
        if problems:
            self._deny(actor, "request", subject, problems)
        rid = len(self.requests) + 1
        self.requests[rid] = {"id": rid, "name": name, "version": version, "to": to, "by": actor,
                              "reason": reason, "emergency": emergency, "approvals": [], "status": "open"}
        self.audit.append(actor, "request", subject, to=to, reason=reason, emergency=emergency, request=rid)
        return rid

    def approve(self, rid: int, actor: str) -> str:
        """Add an approval; when enough are collected, apply the transition. Returns the new status."""
        req = self.requests[rid]
        rec = self.get(req["name"], req["version"])
        subject = f"{req['name']}:{req['version']}"
        role = self.policy.roles_for[req["to"]]
        reasons = []
        if req["status"] != "open":
            reasons.append(f"request is {req['status']}")
        if not self._has(actor, role):
            reasons.append(f"{actor} lacks role {role}")
        if actor == rec["created_by"]:
            reasons.append("the author cannot approve their own model")
        if actor == req["by"]:
            reasons.append("the requester cannot approve their own request")
        if actor in req["approvals"]:
            reasons.append(f"{actor} already approved")
        if reasons:
            self._deny(actor, "approve", subject, reasons)
        req["approvals"].append(actor)
        self.audit.append(actor, "approve", subject, request=rid, to=req["to"])
        needed = 1 if req["emergency"] else self.policy.approvals[req["to"]]
        if len(req["approvals"]) < needed:
            return "open"
        # Re-check the gates now: the world may have changed since the request.
        if not req["emergency"]:
            problems = self._gate_problems(rec, req["to"])
            if problems:
                req["status"] = "blocked"
                self._deny(actor, "apply", subject, problems)
        self._apply(req, rec)
        return "applied"

    def reject(self, rid: int, actor: str, reason: str) -> None:
        req = self.requests[rid]
        req["status"] = "rejected"
        self.audit.append(actor, "reject", f"{req['name']}:{req['version']}", request=rid, reason=reason)

    def _apply(self, req: dict[str, Any], rec: dict[str, Any]) -> None:
        name, to = req["name"], req["to"]
        if to == "production":
            for other in self.models[name]:
                if other["stage"] == "production" and other is not rec:
                    other["stage"] = "archived"
                    self.audit.append("system", "supersede", f"{name}:{other['version']}", by=rec["version"])
        old = rec["stage"]
        rec["stage"] = to
        req["status"] = "applied"
        self.audit.append("system", "transition", f"{name}:{rec['version']}", from_=old, to=to,
                          request=req["id"], approvals=req["approvals"], emergency=req["emergency"])

    def set_retire_after(self, name: str, version: int, actor: str, date: str, replacement: int) -> None:
        """Announce a retirement date (ISO yyyy-mm-dd) and the version consumers should move to.

        Must be done before deprecating, and the replacement must be serving in production.
        """
        rec = self.get(name, version)
        if not self._has(actor, "approver"):
            self._deny(actor, "announce_retirement", f"{name}:{version}", [f"{actor} lacks role approver"])
        if self.get(name, replacement)["stage"] != "production":
            self._deny(actor, "announce_retirement", f"{name}:{version}", ["replacement is not in production"])
        rec["retire_after"], rec["replaced_by"] = date, replacement
        self.audit.append(actor, "announce_retirement", f"{name}:{version}", retire_after=date, replaced_by=replacement)

    def remove_consumer(self, name: str, version: int, consumer: str, actor: str) -> None:
        self.get(name, version)["consumers"].remove(consumer)
        self.audit.append(actor, "remove_consumer", f"{name}:{version}", consumer=consumer)

    # ---- queries -------------------------------------------------------------------------

    def production(self, name: str) -> dict[str, Any] | None:
        return next((r for r in self.models.get(name, []) if r["stage"] == "production"), None)

    def can_serve(self, name: str, version: int) -> bool:
        return self.get(name, version)["stage"] in ("production", "deprecated")

    def trained_on(self, data_digest: str) -> list[tuple[str, int, str]]:
        """Every model version trained on a dataset digest: what to review if that data is recalled."""
        return [(n, r["version"], r["stage"]) for n, vs in self.models.items() for r in vs
                if r["lineage"]["data_digest"] == data_digest]

    def lineage_chain(self, name: str, version: int) -> list[int]:
        """Follow `parent` links in the lineage back to the first version."""
        chain = [version]
        while (p := self.get(name, chain[-1])["lineage"].get("parent")) is not None:
            chain.append(p)
        return chain

    # ---- persistence ---------------------------------------------------------------------

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps({"models": self.models, "requests": self.requests}, indent=1, sort_keys=True))

    @classmethod
    def load(cls, path: str | os.PathLike, policy: Policy, roles: dict[str, set[str]], audit: AuditLog,
             today: Callable[[], str] | None = None) -> "GovernedRegistry":
        data = json.loads(Path(path).read_text())
        reg = cls(policy, roles, audit, today) if today else cls(policy, roles, audit)
        reg.models = data["models"]
        reg.requests = {int(k): v for k, v in data["requests"].items()}
        return reg
