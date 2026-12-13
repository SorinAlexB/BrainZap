import numpy as np
import pytest

from advanced_rag import BM25, load_chunks
from rag_multistep import (COMPOUND, ROUTE_QUESTIONS, KeywordRouter, answer_recall, decompose, extract_entities,
                           make_station_corpus, multi_hop_retrieve, multi_query_retrieve, route_chunks,
                           route_needs_retrieval)

CHUNKS = load_chunks(header="title")
BM = BM25(CHUNKS)


def test_decomposer_returns_expected_sub_queries():
    assert decompose("How much is a weekly pass and a monthly pass?") == ["How much is a weekly pass?", "How much is a monthly pass?"]
    assert decompose("What discount do students get and when do riders aged 65 and over travel free?") == [
        "What discount do students get?", "When do riders aged 65 and over travel free?"]
    assert decompose("How often do night buses run on Friday nights and on other nights?") == [
        "How often do night buses run on Friday nights?", "How often do night buses run on other nights?"]
    assert decompose("How much is a day pass?") == ["How much is a day pass?"]


def test_chitchat_and_arithmetic_skip_retrieval():
    assert not route_needs_retrieval("Hello there")
    assert not route_needs_retrieval("What is 12 * 7?")
    assert route_needs_retrieval("How much is a weekly pass?")
    assert multi_query_retrieve(BM, "thanks!") == []


def test_multi_query_beats_single_shot_at_a_two_chunk_budget():
    single = np.mean([answer_recall(CHUNKS, BM.rank(q)[:2], g) for q, g in COMPOUND])
    multi = np.mean([answer_recall(CHUNKS, multi_query_retrieve(BM, q, budget=2, per_query=2), g) for q, g in COMPOUND])
    assert multi > single


def test_multi_hop_issues_one_query_per_listed_station_and_beats_single_shot():
    chunks, questions = make_station_corpus()
    bm = BM25(chunks)
    ids, calls = multi_hop_retrieve(bm, chunks, questions[0]["q"])
    assert calls == 1 + 3 and len(ids) == 4
    assert extract_entities("The Harbour line serves Dockside, Marlow and Quay Street.") == ["Dockside", "Marlow", "Quay Street"]
    multi = np.mean([answer_recall(chunks, multi_hop_retrieve(bm, chunks, q["q"])[0], q["gold"]) for q in questions])
    single = np.mean([answer_recall(chunks, bm.rank(q["q"])[:4], q["gold"]) for q in questions])
    assert multi == 1.0 and single < 0.5


def test_station_documents_do_not_name_their_line():
    chunks, questions = make_station_corpus()
    stations = [c for c in chunks if "station has" in c.text]
    assert len(stations) == 18 and not any("line" in c.text for c in stations)


def test_router_accuracy_and_purity_effect():
    chunks, corpus = route_chunks()
    router = KeywordRouter(chunks, corpus)
    acc = np.mean([router.route(q) == c for q, c, _ in ROUTE_QUESTIONS])
    assert acc == pytest.approx(1.0)
    bm = BM25(chunks)
    merged = np.mean([np.mean([corpus[i] == c for i in bm.rank(q)[:2]]) for q, c, _ in ROUTE_QUESTIONS])
    routed = np.mean([np.mean([corpus[i] == c for i in [j for j in bm.rank(q) if corpus[j] == router.route(q)][:2]])
                      for q, c, _ in ROUTE_QUESTIONS])
    assert routed == 1.0 and merged < routed
