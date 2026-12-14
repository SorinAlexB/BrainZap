import copy

import pytest

from audit_chain import AuditLog
from governance_solutions import (card_completeness, dataset_recall_report, find_tampering,
                                  separation_of_duties_violations, truncate_and_check)
from modelcard_tools import REQUIRED_SECTIONS
from governance_demo_data import data, data_digest, evaluate, train_model
from governance_flow import make_registry, register_version, to_production
from governance_demo_data import make_card


@pytest.fixture(scope="module")
def v1_assets():
    Xtr, _, ytr, _ = data()
    return data_digest(Xtr, ytr), evaluate(train_model(1.0))


def register(reg, assets, C=1.0, actor="alice", digest=None):
    d, ev = assets
    return register_version(reg, digest or d, ev, C, actor)


def test_card_completeness(v1_assets):
    d, ev = v1_assets
    card = make_card("m", 1, "alice", ev, d, 1.0)
    assert card_completeness(card) == 1.0
    n = sum(len(f) for f in REQUIRED_SECTIONS.values())
    del card["caveats"]
    assert card_completeness(card) == pytest.approx((n - 2) / n)
    assert card_completeness({}) == 0.0


def make_log(n=4):
    log = AuditLog()
    for i in range(n):
        log.append("u", "a", "s", i=i)
    return log


def test_find_tampering_reasons():
    log = make_log()
    assert find_tampering(log.entries) is None
    e = copy.deepcopy(log.entries)
    e[2]["details"]["i"] = 99
    assert find_tampering(e) == (3, "hash mismatch")
    e = copy.deepcopy(log.entries)
    del e[1]
    assert find_tampering(e) == (2, "sequence gap")
    e = copy.deepcopy(log.entries)
    e[1]["prev"] = "x" * 64
    from audit_chain import entry_hash
    e[1]["hash"] = entry_hash(e[1])
    assert find_tampering(e) == (2, "chain break")
    assert find_tampering([]) is None


def test_dataset_recall_report(v1_assets):
    reg = make_registry()
    v1 = register(reg, v1_assets)
    to_production(reg, v1)
    reg.add_consumer("cancer-clf", v1, "triage-app", "alice")
    v2 = register(reg, v1_assets, C=100.0, actor="dan")
    v3 = register(reg, v1_assets, digest="other")
    rep = dataset_recall_report(reg, v1_assets[0])
    assert rep["pull_or_retrain"] == [f"cancer-clf:{v1}"]
    assert rep["block"] == [f"cancer-clf:{v2}"]
    assert rep["notify_consumers"] == [f"triage-app (uses cancer-clf:{v1})"]
    assert dataset_recall_report(reg, "nothing") == {"pull_or_retrain": [], "block": [], "document": [], "notify_consumers": []}


def test_truncation_needs_anchor():
    log = make_log(5)
    anchor = log.head
    plain, anchored = truncate_and_check(log, 2, anchor)
    assert plain is True and anchored is False
    plain0, anchored0 = truncate_and_check(make_log(3), 0, make_log(3).head)
    assert plain0 is True


def test_separation_of_duties_scan():
    entries = [
        {"actor": "alice", "action": "register", "subject": "m:1", "details": {}},
        {"actor": "bob", "action": "approve", "subject": "m:1", "details": {}},
        {"actor": "alice", "action": "approve.denied", "subject": "m:1", "details": {}},
        {"actor": "alice", "action": "approve", "subject": "m:1", "details": {}},
    ]
    assert separation_of_duties_violations(entries) == [("alice", "m:1")]
    assert separation_of_duties_violations(entries[:2]) == []
