import numpy as np

from rag_doc_index import DocIndex, doc_level_metrics
from rag_pipeline import Chunk, Doc, chunk_by_paragraph, load_handbook, load_questions

DOCS = load_handbook()
CHUNKS = [c for d in DOCS for c in chunk_by_paragraph(d)]
QUESTIONS = load_questions()


def test_mean_of_chunks_vector_has_unit_norm():
    index = DocIndex(DOCS, CHUNKS, "mean")
    norms = np.sqrt(index.matrix.multiply(index.matrix).sum(axis=1)).A1
    assert np.allclose(norms, 1.0)


def test_all_modes_return_ranked_documents():
    for mode in DocIndex.MODES:
        hits = DocIndex(DOCS, CHUNKS, mode).retrieve("How much is a single adult fare?", 3)
        assert len(hits) == 3 and hits[0][1] >= hits[1][1] >= hits[2][1]
        assert mode != "maxchunk" or hits[0][0].id == "fares"


def test_lead_only_cannot_find_a_fact_that_appears_only_late():
    filler = " ".join(f"word{i}" for i in range(40))
    docs = [Doc("a", "Alpha", f"{filler} The zebra password is quokka42."), Doc("b", "Beta", f"{filler} Nothing else here.")]
    chunks = [Chunk("a#0", "a", "Alpha", docs[0].text), Chunk("b#0", "b", "Beta", docs[1].text)]
    question = "What is the zebra password?"
    assert DocIndex(docs, chunks, "lead", lead_words=10).scores(question).max() == 0.0
    assert DocIndex(docs, chunks, "whole").retrieve(question, 1)[0][0].id == "a"
    assert DocIndex(docs, chunks, "mean").retrieve(question, 1)[0][0].id == "a"


def test_metrics_values_on_the_handbook():
    m = {mode: doc_level_metrics(DocIndex(DOCS, CHUNKS, mode), QUESTIONS) for mode in DocIndex.MODES}
    assert m["maxchunk"]["hit@1"] == 1.0
    assert m["lead"]["hit@1"] < m["whole"]["hit@1"] <= m["maxchunk"]["hit@1"]
    assert all(0 <= v <= 1 for r in m.values() for v in r.values())
