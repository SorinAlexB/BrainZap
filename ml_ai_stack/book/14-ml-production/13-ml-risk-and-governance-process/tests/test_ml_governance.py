import copy

import pytest

from ml_governance import (ACTIVITIES, CONSIDERATIONS, POLICY, RISK_KINDS, ROLES, RiskRegister, UseCase,
                           amplified, bypassed, card_currency, check_evidence, classify, first_pass_rate,
                           median_days_to_approval, monitored_share, overdue_reviews, required_measures,
                           tier_from_severity, validate_raci)
from ml_governance_demo import RACI_OK, USE_CASES, demo_inventory, demo_log


def test_tier_thresholds():
    assert [tier_from_severity(s) for s in (1, 6, 7, 14, 15, 25)] == ["light", "light", "standard", "standard", "strict", "strict"]
    with pytest.raises(ValueError):
        tier_from_severity(0)


def test_severity_is_product_and_monotone():
    reg = RiskRegister()
    for p in range(1, 6):
        for i in range(1, 6):
            reg.add("m", "decay", p, i)
            assert reg.severity("m") == p * i
    order = ["light", "standard", "strict"]
    for i in range(1, 6):
        tiers = []
        for p in range(1, 6):
            reg.add("m", "decay", p, i)
            tiers.append(order.index(reg.tier("m")))
        assert tiers == sorted(tiers)          # more probable never lowers the tier
    for p in range(1, 6):
        tiers = []
        for i in range(1, 6):
            reg.add("m", "decay", p, i)
            tiers.append(order.index(reg.tier("m")))
        assert tiers == sorted(tiers)


def test_worst_kind_sets_the_tier_and_validation():
    reg = RiskRegister()
    reg.add("m", "unavailable", 1, 2)
    reg.add("m", "bad_prediction", 4, 4)
    assert reg.severity("m") == 16 and reg.severity("m", "unavailable") == 2 and reg.tier("m") == "strict"
    assert set(reg.unassessed("m")) == {"decay", "skills_loss"}
    with pytest.raises(ValueError):
        reg.add("m", "typo", 1, 1)
    with pytest.raises(ValueError):
        reg.add("m", "decay", 6, 1)
    assert amplified(4, 2) == 5 and amplified(2, 1) == 3


def test_classify_demo_cases_and_inputs():
    assert [classify(u)[0] for u in USE_CASES] == ["light", "strict", "strict"]
    mid = UseCase("x", False, "internal", True, "batch", 24, "slow", "low")
    assert classify(mid) == ("standard", 4)
    with pytest.raises(ValueError):
        classify(UseCase("x", False, "world", False, "batch", 1, "slow", "low"))


def test_policy_covers_every_consideration_and_grows_with_tier():
    for tier in POLICY:
        assert list(POLICY[tier]) == list(CONSIDERATIONS)
        assert len(required_measures(tier)) == len(CONSIDERATIONS)
    checked = [sum(req is not None for _, req in POLICY[t].values()) for t in ("light", "standard", "strict")]
    assert checked == sorted(checked) and checked[0] < checked[2]


def record(**kw):
    base = {"author": "alice", "lineage": {"data_digest": "x"}, "metrics": {"accuracy": 0.9},
            "card": {"purpose": "p"}, "checks": {}, "approvals": ["bob"]}
    base.update(kw)
    return base


def test_light_model_passes_with_little_evidence():
    assert check_evidence(record(), "light") == []
    assert check_evidence(record(approvals=[]), "light") == ["sign-off: 0 independent approvals, need 1"]


def test_standard_and_strict_report_missing_evidence():
    assert len(check_evidence(record(), "standard")) == 3
    rec = record()
    for c in ("preproduction_tests", "monitoring_plan", "data_review"):
        rec["checks"][c] = {"passed": True}
    assert check_evidence(rec, "standard") == []
    strict_missing = check_evidence(rec, "strict")
    assert any("fairness_review" in m for m in strict_missing) and any("load_test" in m for m in strict_missing)
    assert any("2" in m and "approvals" in m for m in strict_missing)
    rec["approvals"] = ["bob", "carol"]
    for c in ("independent_validation", "explanation_review", "fairness_review", "load_test"):
        rec["checks"][c] = {"passed": True}
    assert check_evidence(rec, "strict") == []


def test_author_and_duplicates_do_not_count_as_approvals():
    rec = record(approvals=["alice", "bob", "bob"])
    assert check_evidence(rec, "light") == []
    rec = record(approvals=["alice", "bob", "bob"], checks={c: {"passed": True} for c in (
        "independent_validation", "explanation_review", "fairness_review", "load_test", "monitoring_plan", "data_review")})
    assert check_evidence(rec, "strict") == ["sign-off: 1 independent approvals, need 2"]
    rec["checks"]["load_test"]["passed"] = False
    assert any("load_test" in m for m in check_evidence(rec, "strict"))


def test_roles_cover_the_raci_roles():
    assert set(ROLES) >= {r for cells in RACI_OK.values() for r in cells}
    assert set(RACI_OK) == set(ACTIVITIES)


def test_valid_raci():
    assert validate_raci(RACI_OK) == []


def test_raci_two_accountable_and_no_responsible():
    bad = copy.deepcopy(RACI_OK)
    bad["deploy"]["software_engineer"] = "AR"
    bad["retire the model"] = {"ml_architect": "A", "sme": "C"}
    problems = validate_raci(bad)
    assert "deploy: needs exactly one A, found 2" in problems
    assert "retire the model: nobody is R" in problems and len(problems) == 2


def test_raci_separation_of_duties_and_bad_cell():
    bad = copy.deepcopy(RACI_OK)
    bad["validate the model"] = {"data_scientist": "AR", "risk_manager": "C"}
    assert validate_raci(bad) == ["validate the model: data_scientist also builds the model (separation of duties)"]
    bad["deploy"]["devops"] = "AX"
    assert any("bad cell" in p for p in validate_raci(bad))


def test_kpis_on_the_hand_made_log():
    log, inv = demo_log(), demo_inventory()
    assert median_days_to_approval(log) == 2.5
    assert first_pass_rate(log) == pytest.approx(3 / 5)
    assert card_currency(inv) == pytest.approx(3 / 5)
    assert monitored_share(inv) == pytest.approx(2 / 4)
    assert overdue_reviews(inv, 120) == ["churn", "triage"] and overdue_reviews(inv, 50) == []
    assert bypassed(inv, log) == ["forecast:1"]


def test_kpis_on_empty_inputs():
    assert median_days_to_approval([]) is None and first_pass_rate([]) is None
    assert card_currency([]) is None and monitored_share([]) is None
