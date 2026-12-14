import copy

import pytest

from audit_chain import GENESIS, AuditLog, entry_hash
from governance_demo_data import data, data_digest, evaluate, make_card, train_model
from governed_registry import GovernedRegistry, PolicyError
from modelcard_tools import card_matches_metrics, render_card, validate_card


from governance_flow import Clock, MODEL, make_registry, promote, register_version, to_production


@pytest.fixture(scope="module")
def v1_assets():
    Xtr, _, ytr, _ = data()
    return data_digest(Xtr, ytr), evaluate(train_model(1.0))


def register(reg, assets, C=1.0, actor="alice", parent=None, digest=None):
    d, ev = assets
    return register_version(reg, digest or d, ev, C, actor, parent)


# ---- audit chain ----

def test_audit_chain_verifies_and_detects_changes():
    log = AuditLog(clock=Clock())
    for i in range(4):
        log.append("u", "act", f"s{i}", n=i)
    assert log.verify() is None and log.entries[0]["prev"] == GENESIS
    log.entries[1]["details"]["n"] = 99
    assert log.verify() == 2
    log.entries[1]["details"]["n"] = 1
    assert log.verify() is None
    del log.entries[1]
    assert log.verify() == 2


def test_audit_chain_rewriting_with_recomputed_hashes_needs_anchor():
    log = AuditLog(clock=Clock())
    for i in range(3):
        log.append("u", "a", "s", n=i)
    anchor = log.head
    log.entries[0]["details"]["n"] = 7
    prev = GENESIS
    for e in log.entries:          # attacker recomputes the whole chain
        e["prev"] = prev
        e["hash"] = entry_hash(e)
        prev = e["hash"]
    assert log.verify() is None
    assert log.verify(expected_head=anchor) is not None


def test_audit_persistence_roundtrip(tmp_path):
    p = tmp_path / "audit.jsonl"
    log = AuditLog(p, clock=Clock())
    log.append("a", "x", "s", k=1)
    log.append("b", "y", "s", k=2)
    again = AuditLog(p)
    assert again.entries == log.entries and again.verify() is None
    again.append("c", "z", "s")
    assert AuditLog(p).verify() is None and len(AuditLog(p).entries) == 3
    assert len(log.query(actor="a")) == 1 and len(log.query(subject="s")) == 2


# ---- cards ----

def test_card_validation_and_consistency(v1_assets):
    d, ev = v1_assets
    card = make_card("m", 1, "alice", ev, d, 1.0)
    assert validate_card(card) == []
    assert card_matches_metrics(card, ev["overall"]) == []
    broken = copy.deepcopy(card)
    del broken["ethical_considerations"]
    broken["intended_use"]["out_of_scope"] = []
    assert set(validate_card(broken)) == {"missing section: ethical_considerations",
                                          "empty field: intended_use.out_of_scope"}
    broken["quantitative_analyses"]["overall"]["accuracy"] = 0.99
    assert any("accuracy" in p for p in card_matches_metrics(broken, ev["overall"]))
    assert "# Model card: m v1" in render_card(card)


# ---- registry ----

def test_registration_requires_role_and_lineage(v1_assets):
    reg = make_registry()
    with pytest.raises(PolicyError, match="lacks role developer"):
        register(reg, v1_assets, actor="bob")
    with pytest.raises(PolicyError, match="lineage missing"):
        reg.register("m", "alice", "x", {"code_commit": "c"}, {}, {})
    assert reg.audit.query(action="register.denied") and reg.audit.verify() is None


def test_full_happy_path_and_supersede(v1_assets):
    reg = make_registry()
    v1 = register(reg, v1_assets)
    assert promote(reg, v1, "staging", "alice", ["rita"]) == "applied"
    assert reg.get(MODEL, v1)["stage"] == "staging"
    for c in ("fairness_review", "security_scan"):
        reg.record_check(MODEL, v1, "rita", c, True, "ok")
    rid = reg.request(MODEL, v1, "production", "alice", "go live")
    assert reg.approve(rid, "bob") == "open"          # one approval of two
    assert reg.approve(rid, "carol") == "applied"
    assert reg.production(MODEL)["version"] == v1
    v2 = register(reg, v1_assets, C=100.0, actor="dan", parent=v1)
    to_production(reg, v2)
    assert reg.get(MODEL, v1)["stage"] == "archived"
    assert reg.production(MODEL)["version"] == v2
    assert reg.lineage_chain(MODEL, v2) == [2, 1]
    assert reg.audit.verify() is None


def test_gate_failure_blocks_request(v1_assets):
    reg = make_registry()
    d, _ = v1_assets
    bad = evaluate(train_model(0.0005))
    v = register(reg, (d, bad), C=0.0005)
    with pytest.raises(PolicyError, match="gate failed: accuracy"):
        reg.request(MODEL, v, "staging", "alice", "try")
    assert reg.get(MODEL, v)["stage"] == "registered"
    assert reg.audit.query(action="request.denied")


def test_incomplete_card_blocks_staging(v1_assets):
    reg = make_registry()
    v = register(reg, v1_assets)
    card = copy.deepcopy(reg.get(MODEL, v)["card"])
    card["intended_use"]["out_of_scope"] = []
    reg.update_card(MODEL, v, "alice", card)
    with pytest.raises(PolicyError, match="empty field: intended_use.out_of_scope"):
        reg.request(MODEL, v, "staging", "alice", "go")
    card["intended_use"]["out_of_scope"] = ["clinical use"]
    reg.update_card(MODEL, v, "alice", card)
    reg.request(MODEL, v, "staging", "alice", "go")


def test_card_with_wrong_numbers_blocked(v1_assets):
    reg = make_registry()
    v = register(reg, v1_assets)
    card = copy.deepcopy(reg.get(MODEL, v)["card"])
    card["quantitative_analyses"]["overall"]["accuracy"] = 0.999
    reg.update_card(MODEL, v, "alice", card)
    with pytest.raises(PolicyError, match="card says 0.999"):
        reg.request(MODEL, v, "staging", "alice", "go")


def test_separation_of_duties(v1_assets):
    reg = make_registry()
    v = register(reg, v1_assets, actor="erin")          # erin is developer and approver
    promote(reg, v, "staging", "erin", ["rita"])
    for c in ("fairness_review", "security_scan"):
        reg.record_check(MODEL, v, "rita", c, True, "ok")
    rid = reg.request(MODEL, v, "production", "erin", "go")
    with pytest.raises(PolicyError, match="author cannot approve"):
        reg.approve(rid, "erin")
    assert reg.approve(rid, "bob") == "open"
    with pytest.raises(PolicyError, match="already approved"):
        reg.approve(rid, "bob")
    with pytest.raises(PolicyError, match="lacks role approver"):
        reg.approve(rid, "rita")
    assert reg.approve(rid, "carol") == "applied"


def test_requester_cannot_approve_own_request(v1_assets):
    reg = make_registry()
    v = register(reg, v1_assets)
    promote(reg, v, "staging", "alice", ["rita"])
    for c in ("fairness_review", "security_scan"):
        reg.record_check(MODEL, v, "rita", c, True, "ok")
    rid = reg.request(MODEL, v, "production", "bob", "go")
    with pytest.raises(PolicyError, match="requester cannot approve"):
        reg.approve(rid, "bob")


def test_required_checks_for_production(v1_assets):
    reg = make_registry()
    v = register(reg, v1_assets)
    promote(reg, v, "staging", "alice", ["rita"])
    reg.record_check(MODEL, v, "rita", "fairness_review", True, "ok")
    with pytest.raises(PolicyError, match="security_scan"):
        reg.request(MODEL, v, "production", "alice", "go")
    reg.record_check(MODEL, v, "rita", "security_scan", False, "critical finding")
    with pytest.raises(PolicyError, match="security_scan"):
        reg.request(MODEL, v, "production", "alice", "go")
    with pytest.raises(PolicyError, match="lacks role reviewer"):
        reg.record_check(MODEL, v, "alice", "security_scan", True, "self-check")


def test_illegal_transitions_and_empty_reason(v1_assets):
    reg = make_registry()
    v = register(reg, v1_assets)
    with pytest.raises(PolicyError, match="not allowed"):
        reg.request(MODEL, v, "production", "alice", "skip staging")
    with pytest.raises(PolicyError, match="reason is required"):
        reg.request(MODEL, v, "staging", "alice", "  ")


def test_emergency_rollback_needs_one_approval_and_is_logged(v1_assets):
    reg = make_registry()
    v1 = register(reg, v1_assets)
    to_production(reg, v1)
    v2 = register(reg, v1_assets, C=100.0, actor="dan")
    to_production(reg, v2)
    rid = reg.request(MODEL, v1, "production", "alice", "v2 misbehaves in production", emergency=True)
    assert reg.approve(rid, "bob") == "applied"
    assert reg.production(MODEL)["version"] == v1
    assert reg.get(MODEL, v2)["stage"] == "archived"
    t = [e for e in reg.audit.query(action="transition") if e["details"]["emergency"]]
    assert len(t) == 1
    with pytest.raises(PolicyError, match="only for rollback"):
        reg.request(MODEL, v2, "retired", "alice", "x", emergency=True)


def test_deprecation_and_retirement_flow(v1_assets):
    reg = make_registry(today="2026-03-10")
    v1 = register(reg, v1_assets)
    to_production(reg, v1)
    reg.add_consumer(MODEL, v1, "triage-app", "alice")
    v2 = register(reg, v1_assets, C=100.0, actor="dan")
    to_production(reg, v2)                              # v1 archived
    with pytest.raises(PolicyError, match="announce a retirement date"):
        reg.request(MODEL, v1, "deprecated", "alice", "old")
    with pytest.raises(PolicyError, match="lacks role approver"):
        reg.set_retire_after(MODEL, v1, "alice", "2026-04-01", v2)
    reg.set_retire_after(MODEL, v1, "bob", "2026-04-01", v2)
    rid = reg.request(MODEL, v1, "deprecated", "alice", "superseded by v2")
    assert reg.approve(rid, "bob") == "applied"
    assert reg.can_serve(MODEL, v1)
    with pytest.raises(PolicyError, match="no new consumers"):
        reg.add_consumer(MODEL, v1, "new-app", "alice")
    with pytest.raises(PolicyError, match="still used by"):
        reg.request(MODEL, v1, "retired", "alice", "time")
    reg.remove_consumer(MODEL, v1, "triage-app", "alice")
    with pytest.raises(PolicyError, match="has not arrived"):
        reg.request(MODEL, v1, "retired", "alice", "time")
    reg.today = lambda: "2026-04-02"
    rid = reg.request(MODEL, v1, "retired", "alice", "retirement date passed")
    assert reg.approve(rid, "carol") == "applied"
    assert not reg.can_serve(MODEL, v1)
    with pytest.raises(PolicyError, match="not allowed"):
        reg.request(MODEL, v1, "production", "alice", "revive")
    assert reg.audit.verify() is None


def test_trained_on_and_persistence(v1_assets, tmp_path):
    reg = make_registry()
    d, _ = v1_assets
    v1 = register(reg, v1_assets)
    v2 = register(reg, v1_assets, digest="otherdata")
    assert reg.trained_on(d) == [(MODEL, v1, "registered")]
    assert reg.trained_on("otherdata")[0][1] == v2
    reg.save(tmp_path / "reg.json")
    again = GovernedRegistry.load(tmp_path / "reg.json", reg.policy, reg.roles, reg.audit)
    assert again.get(MODEL, v2)["lineage"]["data_digest"] == "otherdata"


def test_rejection_closes_request(v1_assets):
    reg = make_registry()
    v = register(reg, v1_assets)
    rid = reg.request(MODEL, v, "staging", "alice", "go")
    reg.reject(rid, "rita", "needs more evidence")
    with pytest.raises(PolicyError, match="request is rejected"):
        reg.approve(rid, "rita")
