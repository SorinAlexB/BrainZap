import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from advanced_rag import (BM25, CONVERSATIONS, CharNgramRetriever, Chunk, LearnedReranker, evaluate_ranker,  # noqa: E402
                          load_chunks, load_queries, ndcg_at_k, reciprocal_rank_fusion, relevance, rewrite_followup,
                          stem, terms)
import advanced_rag_solutions as sol  # noqa: E402

TOY = [Chunk("a", "a", "", "pass pass pass price"), Chunk("b", "b", "", "pass bike"),
       Chunk("c", "c", "", "bike rack holds two bikes")]


def test_terms_and_stem():
    assert stem("buses") == "bus" and stem("dogs") == "dog" and stem("allowed") == "allow" and stem("glass") == "glass"
    assert terms("The dogs are on buses!") == ["dog", "bus"]
    assert "$7.80" in terms("It costs $7.80.")
    assert terms("Full-size bikes") == ["full-size", "bike"]


def test_bm25_matches_the_formula():
    bm = BM25(TOY, k1=1.2, b=0.75)
    assert bm.idf["pass"] == pytest.approx(math.log(1.6))
    avgdl = 11 / 3
    for doc, tf, length in [(0, 3, 4), (1, 1, 2)]:
        expect = math.log(1.6) * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avgdl))
        assert bm.scores("pass")[doc] == pytest.approx(expect)
    assert bm.scores("pass")[2] == 0


def test_bm25_saturation_and_length_normalisation():
    chunks = [Chunk(str(i), "d", "", t) for i, t in enumerate(["pass " * n + "x " * 5 for n in (1, 2, 50)])]
    s = BM25(chunks).scores("pass")
    assert s[1] > s[0] and s[2] < 1.2 * 2.2 * 2 and s[2] < s[1] * 2
    long_ = [Chunk("s", "d", "", "pass"), Chunk("l", "d", "", "pass " + "filler " * 30)]
    with_norm = BM25(long_, b=1.0).scores("pass")
    without = BM25(long_, b=0.0).scores("pass")
    assert with_norm[0] > with_norm[1] and without[0] == pytest.approx(without[1])


def test_bm25_idf_never_negative():
    chunks = [Chunk(str(i), "d", "", "common word") for i in range(10)]
    assert all(v >= 0 for v in BM25(chunks).idf.values())


def test_char_ngrams_survive_typos():
    chunks = load_chunks()
    ranks = sol.answer_ranks(CharNgramRetriever(chunks).rank, chunks, [{"q": "montly pass price", "answer": "$82"}])
    assert ranks[0] <= 3
    assert sol.answer_ranks(BM25(chunks).rank, chunks, [{"q": "montly pass price", "answer": "$82"}])[0] >= 1


def test_rrf_properties():
    assert reciprocal_rank_fusion([[3, 1, 2, 0], [1, 0, 3, 2]]) == [1, 3, 0, 2]
    assert reciprocal_rank_fusion([[2, 0, 1]]) == [2, 0, 1]                  # one ranking: unchanged
    assert reciprocal_rank_fusion([[0, 1], [1, 0]]) == [0, 1]                 # tie broken by smaller id
    s = sol.rrf_scores([[0, 1]], k=60)
    assert s[0] == pytest.approx(1 / 61) and s[1] == pytest.approx(1 / 62)


def test_ndcg():
    assert ndcg_at_k([0, 1, 0], 3) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([1, 0, 0], 3) == 1.0
    assert ndcg_at_k([0, 0, 0], 3) == 0.0
    assert ndcg_at_k([1, 1, 0], 2) == pytest.approx(1.0)


def test_relevance_and_metrics_on_a_perfect_ranker():
    chunks = load_chunks()
    queries = load_queries()
    assert len(chunks) == 30 and len(queries) == 30
    def oracle(q_text):
        q = next(x for x in queries if x["q"] == q_text)
        rel = relevance(chunks, q)
        return sorted(range(len(chunks)), key=lambda i: -rel[i])
    m = evaluate_ranker(oracle, chunks, queries)
    assert m["hit@1"] == 1.0 and m["mrr"] == 1.0 and m["ndcg@3"] == pytest.approx(1.0)
    assert all(sum(relevance(chunks, q)) >= 1 for q in queries)


def test_chunk_headers():
    none, title, context = (load_chunks(header=h) for h in ("none", "title", "context"))
    assert len(none) == len(title) == len(context)
    assert title[0].text.startswith(title[0].title) and title[0].text.endswith(none[0].text)
    with pytest.raises(ValueError):
        load_chunks(header="bogus")


def test_reranker_trains_and_orders_candidates():
    chunks = load_chunks()
    queries = load_queries()
    bm, ch = BM25(chunks), CharNgramRetriever(chunks)
    first = lambda q: reciprocal_rank_fusion([bm.rank(q), ch.rank(q)])
    rr = LearnedReranker(bm, ch).fit(queries, first)
    cands = first(queries[0]["q"])[:10]
    out = rr.rerank(queries[0]["q"], cands)
    assert sorted(out) == sorted(cands)
    assert rr.features(queries[0]["q"], cands).shape == (10, 6)


def test_rewrite_followup():
    out = rewrite_followup(["How much is a weekly pass?"], "And the monthly one?")
    assert "monthly" in out and "weekly" in out and "pass" in out
    assert rewrite_followup([], "What is the fee?") == "What is the fee?"
    long_q = "How many stations have step-free access for wheelchairs?"
    assert rewrite_followup(["Anything?"], long_q) == long_q
    assert len(CONVERSATIONS) == 8


# ---- solutions ----

def test_solution_bm25_term_score():
    assert sol.bm25_term_score(2, 30, 40, 50, 5) == pytest.approx(3.2938, abs=1e-3)
    assert sol.bm25_term_score(1e6, 30, 40, 50, 5) == pytest.approx(math.log(1 + 45.5 / 5.5) * 2.2, rel=1e-3)
    bm = BM25(TOY)
    assert sol.bm25_term_score(1, 2, bm.avgdl, 3, 2) == pytest.approx(bm.scores("pass")[1])


def test_solution_rrf_by_hand():
    a, b = [3, 1, 2, 0], [1, 0, 3, 2]
    s = sol.rrf_scores([a, b], 60)
    assert sol.weighted_rrf([a, b], [1, 1], 60) == [1, 3, 0, 2]
    assert s[1] == pytest.approx(1 / 62 + 1 / 61)
    s1 = sol.rrf_scores([a, b], 1)
    assert s1[3] == pytest.approx(0.75) and s1[1] == pytest.approx(1 / 3 + 1 / 2)
    assert sol.weighted_rrf([a, b], [0.0, 1.0]) == b


def test_solution_ndcg_graded():
    assert sol.ndcg_graded([1, 3, 0, 2], 4) == pytest.approx(0.7884, abs=1e-3)
    assert sol.ndcg_graded([1, 3, 0, 2], 4, exponential=True) == pytest.approx(0.7142, abs=1e-3)
    assert sol.ndcg_graded([1, 0, 0], 3) == pytest.approx(ndcg_at_k([1, 0, 0], 3))
    assert sol.ndcg_graded([3, 2, 1], 3) == pytest.approx(1.0)


def test_solution_sweep_and_changed():
    chunks, queries = load_chunks(), load_queries()
    res = sol.bm25_sweep(chunks, queries, [1.2], [0.75])
    default = evaluate_ranker(BM25(chunks).rank, chunks, queries)
    assert res[(1.2, 0.75)]["hit@1"] == pytest.approx(default["hit@1"])
    assert res[(1.2, 0.75)]["mrr"] == pytest.approx(default["mrr"])
    r1 = sol.answer_ranks(BM25(chunks).rank, chunks, queries)
    assert sol.queries_changed(r1, r1) == 0 and sol.queries_changed([1, 2, 3], [1, 3, 3]) == 1


def test_solution_cv_fusion():
    chunks, queries = load_chunks(), load_queries()
    out = sol.cv_weighted_fusion(chunks, queries)
    assert len(out["chosen"]) == 5 and set(out["chosen"]) <= {0.5, 1.0, 2.0, 4.0}
    assert out["equal_weights"] == pytest.approx(evaluate_ranker(
        lambda q: reciprocal_rank_fusion([BM25(chunks).rank(q), CharNgramRetriever(chunks).rank(q)]), chunks, queries)["hit@1"])
    assert 0.0 <= out["cv_hit@1"] <= 1.0


def test_average_precision_hand_values_and_sklearn():
    from sklearn.metrics import average_precision_score
    from advanced_rag import average_precision, mean_average_precision, precision_at_k
    assert average_precision([1, 0, 0, 0]) == 1.0
    assert average_precision([0, 0, 1, 0]) == pytest.approx(1 / 3)
    assert average_precision([1, 0, 1, 0, 0]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([0, 0, 0]) == 0.0
    assert precision_at_k([1, 0, 0, 0], 3) == precision_at_k([0, 0, 1, 0], 3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        rel = (rng.random(12) < 0.3).astype(int).tolist()
        if sum(rel):
            assert average_precision(rel) == pytest.approx(average_precision_score(rel, list(range(12, 0, -1))))
    assert mean_average_precision([[1, 0], [0, 1]]) == pytest.approx(0.75)


def test_evaluate_ranker_reports_map_equal_to_mrr_for_single_relevant_chunk():
    chunks = [Chunk("a#0", "a", "A", "alpha text"), Chunk("b#0", "b", "B", "beta text"), Chunk("c#0", "c", "C", "gamma text")]
    queries = [{"q": "q1", "answer": "alpha"}, {"q": "q2", "answer": "gamma"}]
    ranks = {"q1": [1, 0, 2], "q2": [0, 1, 2]}          # gold chunk at rank 2 for q1... and at rank 3 for q2
    m = evaluate_ranker(lambda q: ranks[q], chunks, queries)
    assert m["map"] == pytest.approx(m["mrr"]) == pytest.approx((1 / 2 + 1 / 3) / 2)
