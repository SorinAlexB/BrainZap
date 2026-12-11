"""Tests for chapter 13.15: tools, scoring, the stand-in agent, the eval suite and the solutions."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import bootstrap
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

import rag_agent as ra  # noqa: E402
import rag_agent_solutions as sol  # noqa: E402
from agent_loop import run_agent  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    retriever = ra.TfidfRetriever(ra.load_corpus())
    items = ra.load_evalset()
    return retriever, items, {it["id"]: it for it in items}


@pytest.fixture(scope="module")
def agent_rows(setup):
    retriever, items, _ = setup
    return [ra.run_agent_system(it, retriever) for it in items]


def test_data_files_are_small_and_consistent(setup):
    retriever, items, _ = setup
    assert sum(p.stat().st_size for p in (HERE / "data").iterdir()) < 100_000
    doc_ids = {c.doc_id for c in retriever.chunks}
    assert len(items) == 36 and len({it["id"] for it in items}) == 36
    for it in items:
        assert set(it["docs"]) <= doc_ids
        assert (it["kind"] == "unanswerable") == (it["docs"] == [])
        assert (it["answer"] is None) == (it["kind"] != "fact")
        assert (it["value"] is not None) == (it["kind"] == "calc")
    assert {it["split"] for it in items} == {"dev", "test"}
    assert len(ra.load_evalset(split="dev")) == 12


def test_gold_facts_are_in_the_gold_documents(setup):
    retriever, items, _ = setup
    text = {}
    for c in retriever.chunks:
        text[c.doc_id] = text.get(c.doc_id, "") + " " + c.text
    for it in items:
        if it["kind"] == "fact":
            assert any(ra.normalize(it["answer"]) in ra.normalize(text[d]) for d in it["docs"]), it["id"]


def test_gold_calc_values_follow_from_the_corpus():
    # price x seats (x 12 x (1 - discount)) with the prices and discounts stated in the handbook
    assert 10 * 9 == 90 and abs(10 * 9 * 12 * 0.8 - 864) < 1e-9 and abs(20 * 4 * 12 * 0.8 - 768) < 1e-9
    assert abs(4 * 0.6 - 2.4) < 1e-9 and abs(4 * 9 * 12 * 0.8 - 345.6) < 1e-9
    values = {it["value"] for it in ra.load_evalset() if it["kind"] == "calc"}
    assert values == {90.0, 20.0, 864.0, 768.0, 2.4, 800.0, 240.0, 345.6}


def test_search_tool_format_and_calculator(setup):
    retriever, _, _ = setup
    tools = {t.name: t for t in ra.make_tools(retriever, k=2)}
    lines = tools["search_docs"].fn(query="refund first payment").splitlines()
    assert len(lines) == 2 and lines[0].startswith("[billing] ")
    assert tools["calculate"].fn(expression="10 * 9") == "90"


@pytest.mark.parametrize("item, answer, expected", [
    ({"kind": "fact", "answer": "30 days"}, "They stay for 30 days. [export]", True),
    ({"kind": "fact", "answer": "30 days"}, ra.ABSTAIN, False),
    ({"kind": "fact", "answer": "30 days"}, None, False),
    ({"kind": "calc", "value": 864.0}, "$864.00. [plans] [billing]", True),
    ({"kind": "calc", "value": 864.0}, "$1,728.00.", False),
    ({"kind": "calc", "value": 1000.0}, "$1,000.00.", True),
    ({"kind": "calc", "value": 800.0}, "800 GB. [storage]", True),
    ({"kind": "unanswerable"}, ra.ABSTAIN, True),
    ({"kind": "unanswerable"}, "I don't know based on the provided sources.", True),
    ({"kind": "unanswerable"}, "It costs $3 [plans]", False),
    ({"kind": "unanswerable"}, None, True),
])
def test_answer_correct(item, answer, expected):
    assert ra.answer_correct(item, answer) is expected


def test_calc_question_uses_search_then_calculate(setup):
    retriever, _, by_id = setup
    item = next(it for it in by_id.values() if it["q"].startswith("What do 10 seats on the Team plan cost for a year"))
    res = run_agent(ra.FakeRagAgentModel(), item["q"], ra.make_tools(retriever), max_observation_chars=1200)
    tools = [s["tool"] for s in res.trace if s["kind"] == "tool"]
    assert tools == ["search_docs", "search_docs", "calculate"] and res.stop_reason == "final_answer"
    assert "$864.00" in res.answer and "[plans]" in res.answer and "[billing]" in res.answer


def test_unanswerable_question_abstains_after_one_search(setup):
    retriever, _, _ = setup
    res = run_agent(ra.FakeRagAgentModel(), "Who is the CEO of Quillpad?", ra.make_tools(retriever))
    assert ra.abstained(res.answer) and len(res.trace) == 2


def test_agent_beats_one_shot_and_numbers_are_stable(setup, agent_rows):
    retriever, items, _ = setup
    shot = [ra.run_one_shot_system(it, retriever) for it in items]
    a, s = ra.summarize(agent_rows), ra.summarize(shot)
    assert a["accuracy"][0] == pytest.approx(34 / 36) and s["accuracy"][0] == pytest.approx(26 / 36)
    assert ra.by_kind(shot)["calc"] == 0.0 and ra.by_kind(agent_rows)["calc"] == 1.0
    assert a["retrieval_recall"][0] >= 0.98 and all(ra.cited_ok(r) for r in agent_rows)
    assert 0 <= a["accuracy"][1] <= a["accuracy"][0] <= a["accuracy"][2] <= 1


def test_single_query_recall_grows_with_k(setup):
    retriever, items, _ = setup
    r1, r3, r5 = (ra.single_query_recall(retriever, items, k) for k in (1, 3, 5))
    for kind in ("fact", "calc"):
        assert r1[kind] <= r3[kind] <= r5[kind] <= 1.0
    assert r5["calc"] == 1.0 and r1["calc"] < 1.0


def test_small_chunks_regression_is_blocked(setup, agent_rows):
    from rag_pipeline import chunk_by_words, load_handbook
    retriever, items, _ = setup
    small = ra.TfidfRetriever([c for d in load_handbook(ra.DATA / "handbook.md") for c in chunk_by_words(d, 12)])
    rows = [ra.run_agent_system(it, small) for it in items]
    gate = ra.compare(rows, agent_rows)
    assert not gate.passed and len(gate.regressions) > 5
    assert ra.compare(agent_rows, agent_rows).passed


def test_our_bootstrap_matches_scipy(agent_rows):
    correct = np.array([r["correct"] for r in agent_rows], dtype=float)
    _, lo, hi = ra.summarize(agent_rows)["accuracy"]
    res = bootstrap((correct,), np.mean, n_resamples=5000, method="percentile", random_state=0)
    assert abs(lo - res.confidence_interval.low) < 0.03 and abs(hi - res.confidence_interval.high) < 0.03


def test_the_run_is_deterministic(setup):
    retriever, items, _ = setup
    a = [ra.run_agent_system(it, retriever)["answer"] for it in items[:8]]
    b = [ra.run_agent_system(it, retriever)["answer"] for it in items[:8]]
    assert a == b


# ---- exercise solutions -------------------------------------------------------

def test_tag_failure(setup, agent_rows):
    _, items, _ = setup
    tags = [sol.tag_failure(it, r) for it, r in zip(items, agent_rows)]
    assert tags.count("ok") == 34 and sorted(t for t in tags if t != "ok") == ["false_abstain", "reading"]
    unans = {"kind": "unanswerable"}
    assert sol.tag_failure(unans, {"correct": False, "recall": None, "answer": "x"}) == "hallucination"
    assert sol.tag_failure({"kind": "calc"}, {"correct": False, "recall": 0.5, "answer": "x"}) == "retrieval"


def test_wilson_interval_matches_statsmodels():
    for k, n in [(34, 36), (36, 36), (0, 10), (5, 20)]:
        lo, hi = sol.wilson_interval(k, n)
        ref = proportion_confint(k, n, alpha=0.05, method="wilson")
        assert lo == pytest.approx(ref[0], abs=1e-4) and hi == pytest.approx(ref[1], abs=1e-4)
    assert sol.wilson_interval(36, 36)[0] < 1.0


def test_routing_keeps_accuracy_and_saves_calls(setup):
    retriever, items, _ = setup
    rows, cheap = sol.routed_rows(items, retriever)
    assert ra.summarize(rows)["accuracy"][0] == pytest.approx(34 / 36)
    assert cheap == pytest.approx(28 / 36)
    assert sol.is_calc_question("What do 5 seats on the Plus plan cost per month?")
    assert not sol.is_calc_question("How much does the Plus plan cost per seat per month?")


def test_overlap_tradeoff(setup):
    retriever, items, _ = setup
    t = sol.overlap_tradeoff(items, retriever)
    assert t[1]["unanswerable"] < t[2]["unanswerable"] == 1.0
    assert t[3]["fact"] < t[2]["fact"]


def test_budget_sweep(setup):
    retriever, items, _ = setup
    s = sol.budget_sweep(items, retriever)
    vals = [s[b] for b in sorted(s)]
    assert vals == sorted(vals) and s[1] < s[2] < s[4] < s[5] == s[6]
