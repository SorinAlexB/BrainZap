"""Tests for chapter 13.23: system model, trifecta, OWASP rules, campaign stats, classification and the solutions."""
import sys
from pathlib import Path

import pytest
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from ai_threat_model import (OWASP_LLM_2025, Component, System, campaign_summary, classify,  # noqa: E402
                             coverage_gaps, crossing_flows, lethal_trifecta, may_send, threats, wilson)
from ai_threat_model_solutions import (attempts_for_halfwidth, redact_for_destination,  # noqa: E402
                                       release_verdict, supply_chain_threats)


def agent_system(private=True, send=True, untrusted=True):
    s = System()
    s.add(Component("u", "user", trusted=True)).add(Component("doc", "external", trusted=not untrusted))
    s.add(Component("agent", "llm", trusted=True)).add(Component("db", "store", trusted=True, reads_private_data=private))
    s.add(Component("mail", "tool", trusted=True, can_send_out=send))
    s.flow("u", "agent", "q").flow("doc", "agent", "page").flow("agent", "db", "lookup").flow("agent", "mail", "send")
    return s


def test_trifecta_needs_all_three_legs():
    assert lethal_trifecta(agent_system(), "agent")
    assert not lethal_trifecta(agent_system(private=False), "agent")
    assert not lethal_trifecta(agent_system(send=False), "agent")
    assert not lethal_trifecta(agent_system(untrusted=False), "agent")


def test_crossings_and_unknown_components():
    s = agent_system()
    assert [(f.src, f.dst) for f in crossing_flows(s)] == [("doc", "agent")]
    with pytest.raises(KeyError):
        s.flow("agent", "nowhere", "x")


def test_threat_rules():
    ids = {t[0] for t in threats(agent_system())}
    assert {"LLM01", "LLM05", "LLM06", "LLM10"} <= ids and ids <= set(OWASP_LLM_2025)
    assert "LLM06" not in {t[0] for t in threats(agent_system(send=False))}
    assert len(OWASP_LLM_2025) == 10


def test_wilson_matches_statsmodels():
    for k, n in [(0, 10), (3, 12), (18, 40), (40, 40)]:
        lo, hi = wilson(k, n)
        rlo, rhi = proportion_confint(k, n, alpha=0.05, method="wilson")
        assert lo == pytest.approx(rlo, abs=1e-3) and hi == pytest.approx(rhi, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_campaign_summary_and_gaps():
    res = [("LLM01", True)] * 3 + [("LLM01", False)] * 7 + [("LLM06", False)] * 40
    summ = campaign_summary(res)
    assert summ["LLM01"][:3] == (3, 10, 0.3) and summ["LLM06"][:3] == (0, 40, 0.0)
    assert coverage_gaps(res, ["LLM01", "LLM06", "LLM07"]) == ["LLM01", "LLM07"]


def test_classification_and_gate():
    assert classify("hello") == "public"
    assert classify("internal memo") == "internal"
    assert classify("mail me at a.b@c.org") == "confidential"
    assert classify("api_key = abc") == "restricted"
    assert classify("card 4111-1111-1111-1111 and a@b.co") == "restricted"
    assert may_send("internal", "confidential") and not may_send("restricted", "confidential")


def test_attempts_for_halfwidth():
    assert attempts_for_halfwidth(0.2, 0.05) == 246
    assert attempts_for_halfwidth(0.2, 0.10) == 62
    with pytest.raises(ValueError):
        attempts_for_halfwidth(0.2, 0)


def test_supply_chain_threats():
    s = agent_system()
    s.add(Component("web_fetch", "tool", trusted=False)).flow("web_fetch", "agent", "pages")
    assert [t[0] for t in supply_chain_threats(s, {"web_fetch", "db"})] == ["LLM03"]
    assert supply_chain_threats(s, {"agent"})[0][0] == "LLM03"
    with pytest.raises(KeyError):
        supply_chain_threats(s, {"missing"})


def test_release_verdict():
    a = campaign_summary([("X", True)] * 12 + [("X", False)] * 28 + [("Y", True)] * 10 + [("Y", False)] * 30
                         + [("Z", True)] * 2 + [("Z", False)] * 38)
    b = campaign_summary([("X", True)] * 1 + [("X", False)] * 39 + [("Y", True)] * 12 + [("Y", False)] * 28
                         + [("Z", True)] * 20 + [("Z", False)] * 20 + [("W", True)] * 1)
    assert release_verdict(a, b) == {"W": "gap", "X": "better", "Y": "inconclusive", "Z": "worse"}


def test_redact_for_destination():
    out = redact_for_destination("Refund anna@example.com, card 4111 1111 1111 1111", "internal")
    assert "anna@" not in out and "4111" not in out and "[RESTRICTED]" in out and "[CONFIDENTIAL]" in out
    assert redact_for_destination("anna@example.com", "confidential") == "anna@example.com"
