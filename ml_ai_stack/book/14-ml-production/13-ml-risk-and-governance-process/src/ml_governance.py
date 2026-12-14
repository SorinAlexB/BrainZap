"""Risk registers, tiers, policy matrices, RACI checks and governance KPIs (chapter 14.13).

Everything here is plain Python and plain dicts. Model records have the shape used by the registry in
chapter 14.10 ("lineage", "metrics", "card", "checks", "stage"); the event log has the same fields as
its audit log ("seq", "time", "actor", "action", "subject", "details").
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

DAY = 86400.0

# ---- risk register ---------------------------------------------------------------------------

RISK_KINDS = ("unavailable", "bad_prediction", "decay", "skills_loss")

RISK_SOURCES = (
    "bug in design, training or evaluation (including data preparation)",
    "bug in the runtime, in conversion or in the fit between model and runtime",
    "low quality training data",
    "production data differs from training data",
    "ordinary error rate, but the failures cost more than expected",
    "misuse of the model or misreading of its output",
    "adversarial attack",
    "legal risk (copyright, liability for what the model outputs)",
    "reputational risk (bias, unethical use)",
)
RISK_AMPLIFIERS = ("broad use", "fast-changing world", "interaction with other models")

TIERS = ("light", "standard", "strict")


def tier_from_severity(severity: int) -> str:
    """Severity is probability x impact, 1..25. Up to 6 is light, 7..14 standard, 15 and above strict."""
    if not 1 <= severity <= 25:
        raise ValueError("severity must be between 1 and 25")
    return "light" if severity <= 6 else "standard" if severity <= 14 else "strict"


def amplified(impact: int, active_amplifiers: int) -> int:
    """This chapter's convention: each active amplifier raises the impact score by one, capped at 5."""
    return min(5, impact + active_amplifiers)


@dataclass
class RiskRegister:
    """Per model and risk kind: probability (1-5) and impact (1-5). The worst kind sets the tier."""
    rows: dict[str, dict[str, tuple[int, int, str]]] = field(default_factory=dict)

    def add(self, model: str, kind: str, probability: int, impact: int, note: str = "") -> None:
        if kind not in RISK_KINDS:
            raise ValueError(f"unknown risk kind {kind!r}; use one of {RISK_KINDS}")
        for name, v in (("probability", probability), ("impact", impact)):
            if not isinstance(v, int) or not 1 <= v <= 5:
                raise ValueError(f"{name} must be an integer from 1 to 5")
        self.rows.setdefault(model, {})[kind] = (probability, impact, note)

    def severity(self, model: str, kind: str | None = None) -> int:
        entries = self.rows[model]
        if kind is not None:
            p, i, _ = entries[kind]
            return p * i
        return max(p * i for p, i, _ in entries.values())

    def tier(self, model: str) -> str:
        return tier_from_severity(self.severity(model))

    def unassessed(self, model: str) -> list[str]:
        """Risk kinds nobody has scored yet for this model."""
        return [k for k in RISK_KINDS if k not in self.rows[model]]


# ---- classification and the policy matrix ----------------------------------------------------

@dataclass
class UseCase:
    name: str
    regulated: bool
    audience: str                  # "self", "internal" or "public"
    decides_about_people: bool
    availability: str              # "adhoc", "batch" or "realtime"
    lifetime_months: int           # how long the model and the effects of its decisions last
    decay: str                     # expected quality decay: "slow", "medium" or "fast"
    explainability_need: str       # "low" or "high"


def classify(uc: UseCase) -> tuple[str, int]:
    """Return (tier, score). Each answer adds points; the weights are a starting point to argue about."""
    audience = {"self": 0, "internal": 1, "public": 2}
    availability = {"adhoc": 0, "batch": 0, "realtime": 1}
    decay = {"slow": 0, "medium": 0, "fast": 1}
    if uc.audience not in audience or uc.availability not in availability or uc.decay not in decay:
        raise ValueError("unknown audience, availability or decay value")
    score = (2 * uc.regulated + audience[uc.audience] + 2 * uc.decides_about_people
             + availability[uc.availability] + (uc.lifetime_months >= 12) + decay[uc.decay]
             + (uc.explainability_need == "high"))
    tier = "light" if score <= 2 else "standard" if score <= 5 else "strict"
    return tier, int(score)


# A measure is (description, requirement). A requirement is machine-checkable:
#   ("lineage",) / ("card",) / ("metrics",)   the record has these filled in
#   ("approvals", n)                          at least n distinct approvers in record["approvals"]
#   ("check", name)                           record["checks"][name]["passed"] is true
#   None                                      judged by people, listed but not checked by code
Measure = tuple[str, tuple | None]

CONSIDERATIONS = ("reproducibility", "documentation", "sign-off", "pre-production verification",
                  "explainability", "bias and harm testing", "deployment mode", "monitoring",
                  "data quality and compliance")

POLICY: dict[str, dict[str, Measure]] = {
    "light": {
        "reproducibility": ("record the data digest and the seed", ("lineage",)),
        "documentation": ("a short card: purpose and known limits", ("card",)),
        "sign-off": ("the owner's manager signs off once", ("approvals", 1)),
        "pre-production verification": ("holdout metrics are recorded", ("metrics",)),
        "explainability": ("none required", None),
        "bias and harm testing": ("none required, but confirm nobody is decided about", None),
        "deployment mode": ("a script or a single server is fine", None),
        "monitoring": ("none required; the owner looks at results by hand", None),
        "data quality and compliance": ("confirm the data contains no personal data", None),
    },
    "standard": {
        "reproducibility": ("record the data digest, seed and code commit; retraining must be possible", ("lineage",)),
        "documentation": ("a full card, generated from the evaluation", ("card",)),
        "sign-off": ("one independent approver", ("approvals", 1)),
        "pre-production verification": ("automated tests in a production-like environment", ("check", "preproduction_tests")),
        "explainability": ("feature importance reported to the business owner", None),
        "bias and harm testing": ("automated metrics on the main subgroups", None),
        "deployment mode": ("a managed service with a rollback path", None),
        "monitoring": ("weekly drift report and a named person who reads it", ("check", "monitoring_plan")),
        "data quality and compliance": ("automated data checks and a documented data source", ("check", "data_review")),
    },
    "strict": {
        "reproducibility": ("record data digest, seed, code commit and environment; retrain from scratch in review", ("lineage",)),
        "documentation": ("a full card plus the decision history, reviewed by a second person", ("card",)),
        "sign-off": ("two distinct approvers, neither the author", ("approvals", 2)),
        "pre-production verification": ("an independent team re-implements or re-evaluates the model", ("check", "independent_validation")),
        "explainability": ("per-decision explanations that a reviewer has tested", ("check", "explanation_review")),
        "bias and harm testing": ("subgroup metrics plus adversarial manual testing", ("check", "fairness_review")),
        "deployment mode": ("load and failure tests before release; staged rollout", ("check", "load_test")),
        "monitoring": ("real-time alerts, a degraded mode and a named on-call owner", ("check", "monitoring_plan")),
        "data quality and compliance": ("column-level lineage and a privacy review", ("check", "data_review")),
    },
}


def required_measures(tier: str) -> list[tuple[str, str]]:
    """(consideration, measure) pairs for a tier, in the order of CONSIDERATIONS."""
    if tier not in POLICY:
        raise ValueError(f"unknown tier {tier!r}")
    return [(c, POLICY[tier][c][0]) for c in CONSIDERATIONS]


def check_evidence(record: dict[str, Any], tier: str) -> list[str]:
    """Missing evidence for a model record under the tier's policy. Empty list means complete.

    Measures with no machine-checkable requirement are not reported: people judge those.
    """
    missing: list[str] = []
    for consideration in CONSIDERATIONS:
        desc, req = POLICY[tier][consideration]
        if req is None:
            continue
        kind = req[0]
        if kind in ("lineage", "card", "metrics"):
            if not record.get(kind):
                missing.append(f"{consideration}: {kind} is missing")
        elif kind == "approvals":
            have = len(set(record.get("approvals", [])) - {record.get("author")})
            if have < req[1]:
                missing.append(f"{consideration}: {have} independent approvals, need {req[1]}")
        elif kind == "check":
            if not record.get("checks", {}).get(req[1], {}).get("passed"):
                missing.append(f"{consideration}: check {req[1]} not passed")
    return missing


# ---- roles and RACI --------------------------------------------------------------------------

ROLES: dict[str, tuple[str, str]] = {
    "sme": ("poses the business question and judges results in business terms",
            "model performance in business terms; a channel to flag results that look wrong"),
    "data_scientist": ("builds and tests models that answer the question",
                       "one place showing every deployed and tested model; drill-down into any model's pipeline, whoever built it; automatic packaging"),
    "data_engineer": ("keeps the data flowing and the pipelines healthy",
                      "performance of all deployed models; the full detail of each data pipeline"),
    "software_engineer": ("integrates models into applications",
                          "versioned models and automatic tests; the ability to work in parallel"),
    "devops": ("runs the systems and tests security, speed and availability",
               "model deployment that plugs into the existing CI/CD pipelines"),
    "risk_manager": ("limits the company's exposure to model failures and checks compliance before release",
                     "automatic reports on every model that is or ever was in production, with data lineage"),
    "ml_architect": ("designs the environment models are built and served in",
                     "a fleet-wide view of resources used per model; drill-down into pipelines to size infrastructure"),
}

ACTIVITIES = ("frame the business question", "build the model", "validate the model",
              "approve for production", "deploy", "monitor in production", "retire the model")


def validate_raci(matrix: dict[str, dict[str, str]],
                  separate: tuple[tuple[str, str], ...] = (("validate the model", "build the model"),
                                                          ("approve for production", "build the model"))) -> list[str]:
    """Return the problems in a RACI matrix {activity: {role: cell}}; an empty list means it is valid.

    A cell is a string made of the letters R, A, C, I (for example "AR"). Rules: exactly one A per
    activity, at least one R, and for each pair (checking, building) in `separate` no role may be
    accountable or responsible for the checking activity while responsible for the building one.
    """
    problems: list[str] = []
    for activity, cells in matrix.items():
        for role, cell in cells.items():
            if set(cell) - set("RACI"):
                problems.append(f"{activity}: bad cell {cell!r} for {role}")
        accountable = [r for r, c in cells.items() if "A" in c]
        responsible = [r for r, c in cells.items() if "R" in c]
        if len(accountable) != 1:
            problems.append(f"{activity}: needs exactly one A, found {len(accountable)}")
        if not responsible:
            problems.append(f"{activity}: nobody is R")
    for checking, building in separate:
        if checking not in matrix or building not in matrix:
            continue
        builders = {r for r, c in matrix[building].items() if "R" in c}
        for role, cell in matrix[checking].items():
            if ("A" in cell or "R" in cell) and role in builders:
                problems.append(f"{checking}: {role} also builds the model (separation of duties)")
    return problems


# ---- governance KPIs -------------------------------------------------------------------------

def median_days_to_approval(log: list[dict[str, Any]]) -> float | None:
    """Median days from a request to the transition that applied it (matched on details['rid'])."""
    start = {e["details"]["rid"]: e["time"] for e in log if e["action"] == "request"}
    waits = [(e["time"] - start[e["details"]["rid"]]) / DAY for e in log
             if e["action"] == "transition" and e["details"].get("rid") in start]
    return statistics.median(waits) if waits else None


def first_pass_rate(log: list[dict[str, Any]]) -> float | None:
    """Share of (model version, target stage) pairs whose first attempt was applied without being refused or rejected."""
    first: dict[tuple[str, str], dict[str, Any]] = {}
    for e in sorted(log, key=lambda e: e["seq"]):
        if e["action"] in ("request", "request.denied"):
            first.setdefault((e["subject"], e["details"]["to"]), e)
    if not first:
        return None
    applied = {e["details"]["rid"] for e in log if e["action"] == "transition"}
    ok = sum(1 for e in first.values() if e["action"] == "request" and e["details"]["rid"] in applied)
    return ok / len(first)


def card_currency(inventory: list[dict[str, Any]]) -> float | None:
    """Share of models whose card describes their current version."""
    return (sum(m["card_version"] == m["version"] for m in inventory) / len(inventory)) if inventory else None


def monitored_share(inventory: list[dict[str, Any]]) -> float | None:
    """Share of production models with live monitoring."""
    prod = [m for m in inventory if m["stage"] == "production"]
    return (sum(bool(m["monitoring_live"]) for m in prod) / len(prod)) if prod else None


def overdue_reviews(inventory: list[dict[str, Any]], today_day: float) -> list[str]:
    """Names of production models whose periodic review was due before today (days since the epoch of the log)."""
    return [m["model"] for m in inventory if m["stage"] == "production" and m["review_due_day"] < today_day]


def bypassed(inventory: list[dict[str, Any]], log: list[dict[str, Any]]) -> list[str]:
    """Production models with no applied transition to production in the log: they got there some other way."""
    approved = {e["subject"] for e in log if e["action"] == "transition" and e["details"].get("to") == "production"}
    return [f"{m['model']}:{m['version']}" for m in inventory
            if m["stage"] == "production" and f"{m['model']}:{m['version']}" not in approved]
