"""Hand-made data for chapter 14.13: three use cases, a RACI matrix, an event log and a model inventory."""
from __future__ import annotations

from typing import Any

from ml_governance import DAY, UseCase

USE_CASES = [
    UseCase("meal-mix what-if", regulated=False, audience="self", decides_about_people=False,
            availability="adhoc", lifetime_months=1, decay="slow", explainability_need="low"),
    UseCase("public price model", regulated=False, audience="public", decides_about_people=True,
            availability="realtime", lifetime_months=6, decay="fast", explainability_need="low"),
    UseCase("clinic triage score", regulated=True, audience="internal", decides_about_people=True,
            availability="realtime", lifetime_months=36, decay="medium", explainability_need="high"),
]

# {activity: {role: cell}}; a valid matrix first
RACI_OK = {
    "frame the business question": {"sme": "AR", "data_scientist": "C", "risk_manager": "I"},
    "build the model": {"data_scientist": "AR", "data_engineer": "R", "sme": "C", "ml_architect": "C"},
    "validate the model": {"risk_manager": "AR", "data_scientist": "C", "sme": "I"},
    "approve for production": {"risk_manager": "R", "ml_architect": "A", "sme": "C", "devops": "I"},
    "deploy": {"devops": "AR", "software_engineer": "R", "data_scientist": "C"},
    "monitor in production": {"devops": "R", "data_scientist": "A", "data_engineer": "R", "sme": "I"},
    "retire the model": {"ml_architect": "AR", "sme": "C", "software_engineer": "R"},
}


def _ev(seq: int, day: float, actor: str, action: str, subject: str, **details: Any) -> dict[str, Any]:
    return {"seq": seq, "time": day * DAY, "actor": actor, "action": action, "subject": subject, "details": details}


def demo_log() -> list[dict[str, Any]]:
    rows = [
        (2, "alice", "request", "churn:3", dict(rid=1, to="production")),
        (5, "bob", "transition", "churn:3", dict(rid=1, to="production")),
        (8, "dan", "request.denied", "pricing:5", dict(to="production")),
        (10, "dan", "request", "pricing:5", dict(rid=2, to="production")),
        (17, "carol", "transition", "pricing:5", dict(rid=2, to="production")),
        (20, "alice", "request", "triage:2", dict(rid=3, to="production")),
        (21, "bob", "transition", "triage:2", dict(rid=3, to="production")),
        (30, "dan", "request", "reco:4", dict(rid=4, to="staging")),
        (32, "rita", "transition", "reco:4", dict(rid=4, to="staging")),
        (40, "dan", "request", "reco:4", dict(rid=5, to="production")),
        (44, "bob", "reject", "reco:4", dict(rid=5)),
    ]
    return [_ev(i, day, actor, action, subject, **d) for i, (day, actor, action, subject, d) in enumerate(rows, start=1)]


def demo_inventory() -> list[dict[str, Any]]:
    return [
        {"model": "churn", "version": 3, "stage": "production", "card_version": 3, "monitoring_live": True, "review_due_day": 100},
        {"model": "pricing", "version": 5, "stage": "production", "card_version": 4, "monitoring_live": False, "review_due_day": 200},
        {"model": "triage", "version": 2, "stage": "production", "card_version": 2, "monitoring_live": True, "review_due_day": 90},
        {"model": "forecast", "version": 1, "stage": "production", "card_version": 0, "monitoring_live": False, "review_due_day": 150},
        {"model": "reco", "version": 4, "stage": "staging", "card_version": 4, "monitoring_live": False, "review_due_day": 999},
    ]
