import pytest

from rag_pipeline import (IDK, Chunk, Doc, FakeReader, TfidfRetriever, answer_metrics,
                          build_messages, chunk_by_paragraph, chunk_by_words, content_words,
                          is_faithful, is_relevant, load_handbook, load_questions,
                          retrieval_metrics, split_sentences)
from rag_pipeline_solutions import (StemmedTfidfRetriever, check_citations, chunk_by_sentences,
                                    k_curve, light_stem, rank_metrics)

DOCS = load_handbook()
QUESTIONS = load_questions()
CHUNKS = [c for d in DOCS for c in chunk_by_paragraph(d)]


def test_data_loads_and_answers_exist_in_their_doc():
    assert len(DOCS) == 10 and len(QUESTIONS) == 24
    by_id = {d.id: d for d in DOCS}
    for q in QUESTIONS:
        if q["answer"] is not None:
            assert q["answer"].lower() in by_id[q["doc"]].text.lower(), q


def test_chunk_by_words_covers_every_word_in_order():
    d = Doc("x", "X", " ".join(f"w{i}" for i in range(97)))
    for size, overlap in [(40, 0), (40, 15), (10, 9), (200, 0)]:
        chunks = chunk_by_words(d, size, overlap)
        seen = []
        for c in chunks:
            seen.extend(c.text.split())
        assert sorted(set(seen), key=lambda w: int(w[1:])) == d.text.split()
        assert all(len(c.text.split()) <= size for c in chunks)
    assert len(chunk_by_words(d, 40, 15)) == 4
    with pytest.raises(ValueError):
        chunk_by_words(d, 10, 10)


def test_sentence_splitting_and_content_words():
    assert split_sentences("It costs $2.40 today. Then 5 p.m. ends. Ok?") == [
        "It costs $2.40 today.", "Then 5 p.m. ends.", "Ok?"]
    assert content_words("Dogs on buses cost $5.") == {"dog", "bus", "cost", "$5"}


def test_retrieval_metrics_values():
    m = retrieval_metrics(TfidfRetriever(CHUNKS), QUESTIONS)
    assert m["hit@1"] == 0.95 and m["mrr"] == pytest.approx((19 + 1 / 8) / 20)


def test_rank_metrics_by_hand():
    out = rank_metrics([False, True, False, True, False], 3)
    assert out == {"recall": 0.5, "hit": 1.0, "rr": 0.5}
    assert rank_metrics([False, True, False, True, False], 1)["recall"] == 0.0
    assert rank_metrics([False, False], 2) == {"recall": 0.0, "hit": 0.0, "rr": 0.0}


def test_prompt_budget_and_numbering():
    hits = TfidfRetriever(CHUNKS).retrieve("monthly pass", 5)
    msgs = build_messages("monthly pass?", hits, max_context_words=60)
    body = msgs[1]["content"]
    assert "[1]" in body and "[2]" in body and "[3]" not in body
    assert "(no sources)" in build_messages("q", [])[1]["content"]


def test_reader_abstains_and_guesser_is_caught():
    hits = TfidfRetriever(CHUNKS).retrieve("Is there wifi on the trains?", 3)
    msgs = build_messages("Is there wifi on the trains?", hits)
    assert FakeReader()(msgs) == IDK and is_faithful(IDK, msgs)
    guess = FakeReader(guess_when_unsure=True)(msgs)
    assert guess != IDK and not is_faithful(guess, msgs)
    assert not is_faithful("A monthly pass costs $82.", msgs)        # no citation


def test_end_to_end_metrics():
    r = TfidfRetriever(CHUNKS)
    a = answer_metrics(FakeReader(), r, QUESTIONS, k=3)
    assert a["accuracy"] == 0.9 and a["abstain_rate_unanswerable"] == 1.0 and a["faithfulness"] == 1.0
    g = answer_metrics(FakeReader(guess_when_unsure=True), r, QUESTIONS, k=3)
    assert g["abstain_rate_unanswerable"] == 0.0 and g["faithfulness"] == pytest.approx(19 / 24)
    assert answer_metrics(FakeReader(), None, QUESTIONS, k=0)["accuracy"] == 0.0


def test_is_relevant():
    c = Chunk("a#0", "a", "A", "The fee is $5 per item.")
    assert is_relevant(c, {"answer": "$5"}) and not is_relevant(c, {"answer": None})


def test_k_curve_rescues_dog_question_at_large_k():
    rows = k_curve(FakeReader(), TfidfRetriever(CHUNKS), QUESTIONS, [1, 3, 10])
    assert [r[1] for r in rows] == [0.9, 0.9, 0.95]
    assert rows[0][2] < rows[1][2] < rows[2][2]


def test_chunk_by_sentences_keeps_sentences_whole():
    for d in DOCS:
        sents = [s for p in d.text.split("\n\n") for s in split_sentences(p)]
        chunks = chunk_by_sentences(d, 2, 1)
        for c in chunks:
            assert all(s in sents for s in split_sentences(c.text))
        assert {s for c in chunks for s in split_sentences(c.text)} == set(sents)


def test_check_citations():
    hits = TfidfRetriever(CHUNKS).retrieve("How much does a monthly pass cost?", 3)
    msgs = build_messages("How much does a monthly pass cost?", hits)
    out = check_citations("It costs $82 [1] [7].", msgs, {"answer": "$82"})
    assert out == {"invalid": ["7"], "precision": 1.0}
    assert check_citations(IDK, msgs, {"answer": None})["precision"] is None


def test_stemmed_retriever_fixes_dog_question():
    assert [light_stem(w) for w in ["buses", "dogs", "class", "allowed", "stories"]] == [
        "bus", "dog", "class", "allow", "story"]
    m = retrieval_metrics(StemmedTfidfRetriever(CHUNKS), QUESTIONS)
    assert m["hit@1"] == 1.0 and m["recall@1"] < m["hit@1"]
    assert answer_metrics(FakeReader(), StemmedTfidfRetriever(CHUNKS), QUESTIONS)["accuracy"] == 0.95
