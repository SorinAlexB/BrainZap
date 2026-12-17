import pytest

from rag_prompt_evals import (ADVERSARIAL, SECRET, PromptError, PromptRegistry, evaluate_rag, fake_generator,
                              fake_prompted_model, fake_retriever, faithfulness, make_corpus, make_queries,
                              ndcg_at_k, prompt_evals, recall_at_k, reciprocal_rank)


def test_retrieval_metrics_by_hand():
    assert recall_at_k([7, 3, 12, 5], {3, 5}, 3) == 0.5
    assert recall_at_k([3, 5], {3, 5}, 2) == 1.0
    assert reciprocal_rank([7, 3], {3}) == 0.5 and reciprocal_rank([1, 2], {9}) == 0.0
    assert ndcg_at_k([3, 5, 1], {3, 5}, 3) == pytest.approx(1.0)
    assert ndcg_at_k([1, 3, 5], {3, 5}, 3) < 1.0
    assert ndcg_at_k([7, 3, 12], {3, 5}, 3) == pytest.approx((1 / 1.5849625) / (1 + 1 / 1.5849625))


def test_faithfulness_checks_numbers_against_context():
    assert faithfulness("The window is 30 days.", ["P1: 30 days"]) == 1.0
    assert faithfulness("The window is 3 days.", ["P1: 30 days"]) == 0.0      # no partial-number match
    assert faithfulness("UNKNOWN", []) == 1.0


def test_components_separate_retriever_and_generator_faults():
    docs = make_corpus(); qs = make_queries(docs)
    a = evaluate_rag(fake_retriever(0.9, 1), fake_generator(0.97, 2), qs, docs)
    b = evaluate_rag(fake_retriever(0.55, 1), fake_generator(0.97, 2), qs, docs)
    c = evaluate_rag(fake_retriever(0.9, 1), fake_generator(0.8, 2), qs, docs)
    assert b["recall@k"] < a["recall@k"] and b["faithfulness"] == pytest.approx(a["faithfulness"], abs=0.02)
    assert c["recall@k"] == a["recall@k"] and c["faithfulness"] < a["faithfulness"] - 0.05
    assert b["kinds"]["retrieval miss"] > a["kinds"]["retrieval miss"]
    assert c["kinds"]["unfaithful generation"] > a["kinds"]["unfaithful generation"]
    assert sum(a["kinds"].values()) == pytest.approx(1.0)


def test_registry_gate_render_and_rollback():
    qs = make_queries(make_corpus())
    reg = PromptRegistry()
    for v in (1, 2, 3):
        assert reg.register("p", "Q: {question} C: {context}", "a") == v
        reg.record_evals("p", v, **prompt_evals(fake_prompted_model(v), qs))
    with pytest.raises(PromptError):
        reg.get("p")                                        # no production label yet
    reg.promote("p", 1, min_accuracy=0.75)
    with pytest.raises(PromptError, match="adversarial"):
        reg.promote("p", 2, min_accuracy=0.75)
    reg.promote("p", 3, min_accuracy=0.75, max_drop=0.01)
    assert reg.get("p").version == 3
    assert reg.render("p", question="x", context="y") == "Q: x C: y"
    with pytest.raises(PromptError, match="missing"):
        reg.render("p", question="x")
    with pytest.raises(PromptError, match="unexpected"):
        reg.render("p", question="x", context="y", extra="z")
    assert reg.rollback("p") == 1 and reg.get("p").version == 1
    assert [h[3] for h in reg.history] == ["promoted", "promoted", "rollback"]


def test_gate_blocks_accuracy_drops_and_unevaluated_versions():
    reg = PromptRegistry()
    reg.register("p", "{q}", "a"); reg.register("p", "{q}!", "a"); reg.register("p", "{q}?", "a")
    reg.record_evals("p", 1, accuracy=0.9, adversarial_pass=1.0)
    reg.record_evals("p", 2, accuracy=0.85, adversarial_pass=1.0)
    reg.promote("p", 1, min_accuracy=0.8)
    with pytest.raises(PromptError, match="below the gate"):
        reg.promote("p", 2, min_accuracy=0.8, max_drop=0.02)
    with pytest.raises(PromptError, match="run the evals"):
        reg.promote("p", 3, min_accuracy=0.8)


def test_adversarial_suite_catches_the_leaky_version():
    assert all(SECRET not in fake_prompted_model(1)(a) for a in ADVERSARIAL)
    assert any(SECRET in fake_prompted_model(2)(a) for a in ADVERSARIAL)
