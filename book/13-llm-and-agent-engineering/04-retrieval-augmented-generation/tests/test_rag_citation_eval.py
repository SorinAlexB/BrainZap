import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_citation_eval import (answer_relevance, citation_scores, faithfulness, fake_question_generator, statements,
                               supports)
from rag_pipeline import IDK, FakeReader, TfidfRetriever, build_messages, chunk_by_paragraph, load_handbook, load_questions

DOCS = load_handbook()
CHUNKS = [c for d in DOCS for c in chunk_by_paragraph(d)]
RETRIEVER = TfidfRetriever(CHUNKS)
Q = "How much is a single adult fare?"
MESSAGES = build_messages(Q, RETRIEVER.retrieve(Q, 3))      # source [1] fares, [2] discounts, [3] refunds
VEC = TfidfVectorizer(sublinear_tf=True).fit([c.text for c in CHUNKS] + [q["q"] for q in load_questions()])


def test_statements_handle_citations_before_and_after_the_full_stop():
    assert statements("A costs $2. [1] B is free [2][3].") == [("A costs $2", [1]), ("B is free", [2, 3])]


def test_supports_threshold():
    assert supports("single adult ride costs $2.40", ["A single adult ride on any bus costs $2.40."])
    assert not supports("night buses run every ten minutes", ["A single adult ride costs $2.40."])
    assert not supports("anything", [])


@pytest.mark.parametrize("answer, recall, precision, faith", [
    ("A single adult ride costs $2.40 [1]. Free transfers last 90 minutes after the first tap [1].", 1.0, 1.0, 1.0),
    ("A single adult ride costs $2.40 [1]. Night buses run every ten minutes [1].", 0.5, 0.5, 0.5),
    ("A single adult ride costs $2.40 [1]. Children under six travel free [1][2].", 1.0, 2 / 3, 1.0),
    ("A single adult ride costs $2.40 [2].", 0.0, 0.0, 1.0),      # right, but cites the wrong source
    ("A single adult ride costs $2.40.", 0.0, 0.0, 1.0),          # right, but no citation at all
])
def test_scores_equal_hand_values(answer, recall, precision, faith):
    s = citation_scores(answer, MESSAGES)
    assert s["citation_recall"] == pytest.approx(recall)
    assert s["citation_precision"] == pytest.approx(precision)
    assert faithfulness(answer, MESSAGES) == pytest.approx(faith)


def test_abstention_has_no_claims():
    assert citation_scores(IDK, MESSAGES) == {"citation_recall": 1.0, "citation_precision": 1.0}
    assert faithfulness(IDK, MESSAGES) == 1.0 and answer_relevance(Q, IDK, VEC) == 0.0


def test_two_sources_can_support_a_statement_together():
    msgs = [{"role": "user", "content": "Sources:\n[1] Alpha beta gamma.\n[2] Delta epsilon zeta.\n\nQuestion: q"}]
    s = citation_scores("Alpha beta gamma delta epsilon zeta [1][2].", msgs, threshold=0.99)
    assert s == {"citation_recall": 1.0, "citation_precision": 1.0}      # each is needed: neither supports alone
    s = citation_scores("Alpha beta gamma [1][2].", msgs, threshold=0.99)
    assert s["citation_precision"] == 0.5


def test_answer_relevance_prefers_the_answer_to_the_question():
    on_topic = "A single adult ride costs $2.40 [1]."
    off_topic = "A day pass is valid for 24 hours [1]."
    assert fake_question_generator(on_topic)[0].startswith("What about")
    assert answer_relevance(Q, on_topic, VEC) > answer_relevance(Q, off_topic, VEC)


def test_pipeline_answers_are_cited_and_faithful():
    reader = FakeReader()
    msgs = build_messages(Q, RETRIEVER.retrieve(Q, 3))
    s = citation_scores(reader(msgs), msgs)
    assert s["citation_recall"] == 1.0 and s["citation_precision"] == 1.0
