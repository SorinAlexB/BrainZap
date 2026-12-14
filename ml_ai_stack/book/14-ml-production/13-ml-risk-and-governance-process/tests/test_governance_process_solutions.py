import pytest
import yaml

from governance_process_solutions import (GIVEN_RACI, KindRegister, load_policy, repeated_refusals,
                                          violating_activities)
from ml_governance import POLICY, RISK_KINDS, validate_raci


def test_kind_register_adds_a_kind_and_raises_the_tier():
    reg = KindRegister(RISK_KINDS + ("legal",))
    for k in RISK_KINDS:
        reg.add("m", k, 1, 1)
    assert reg.tier("m") == "light" and reg.unassessed("m") == ["legal"]
    reg.add("m", "legal", 5, 5)
    assert reg.tier("m") == "strict" and reg.unassessed("m") == []
    with pytest.raises(ValueError):
        reg.add("m", "weather", 1, 1)


def dump(policy):
    return yaml.safe_dump({t: {c: {"measure": m[0], "needs": list(m[1]) if m[1] else None} for c, m in cells.items()}
                           for t, cells in policy.items()})


def test_load_policy_round_trip():
    assert load_policy(dump(POLICY)) == {t: {c: (m[0], tuple(m[1]) if m[1] else None) for c, m in cells.items()}
                                          for t, cells in POLICY.items()}


def test_load_policy_lists_every_problem():
    raw = yaml.safe_load(dump(POLICY))
    del raw["strict"]
    del raw["light"]["monitoring"]
    raw["standard"]["sign-off"]["needs"] = ["signature", 1]
    with pytest.raises(ValueError) as e:
        load_policy(yaml.safe_dump(raw))
    msg = str(e.value)
    assert "tier strict missing" in msg and "light: consideration 'monitoring' missing" in msg and "signature" in msg


def test_given_raci_has_one_bad_activity():
    assert violating_activities(GIVEN_RACI) == {"validate the model"}
    assert validate_raci(GIVEN_RACI) == ["validate the model: data_engineer also builds the model (separation of duties)"]
    fixed = {**GIVEN_RACI, "validate the model": {"risk_manager": "AR", "sme": "I"}}
    assert violating_activities(fixed) == set()


def test_repeated_refusals():
    log = [{"actor": a, "action": act} for a, act in [("dan", "request.denied")] * 4 + [("eve", "approve.denied")] * 2
           + [("dan", "request"), ("bob", "transition"), ("eve", "register.denied")]]
    assert repeated_refusals(log, 3) == [("dan", 4), ("eve", 3)]
    assert repeated_refusals(log, 4) == [("dan", 4)] and repeated_refusals([], 1) == []
