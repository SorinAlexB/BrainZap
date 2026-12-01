import sqlite3

import pytest

from advanced_rag import BM25, load_chunks
from inverted_index import InvertedIndex, dense_matches_inverted
from text_to_sql import (BANK, QUESTIONS, SCHEMA_DOCS, WRITE_QUESTION, FakeSQLModel, answer_from_rows, evaluate_text_to_sql,
                         is_read_only, make_database, render_prompt, run_sql, same_result, schema_chunks, select_schema)

CHUNKS = load_chunks()
BM = BM25(CHUNKS)
INDEX = InvertedIndex(CHUNKS)


@pytest.mark.parametrize("q", ["monthly pass price", "lost property", "night bus Friday", "zzzz unknownterm", "the"])
def test_inverted_index_equals_dense_bm25(q):
    assert dense_matches_inverted(BM, INDEX, q)


def test_inverted_index_touches_only_chunks_with_a_query_term():
    top, touched, read = INDEX.search("lost property", k=3)
    assert len(touched) < len(CHUNKS) and read == sum(len(INDEX.postings.get(t, [])) for t in {"lost", "properti", "property"} if t in INDEX.postings)
    assert top == [int(i) for i in BM.rank("lost property")[:3]]


def test_unknown_terms_read_nothing():
    assert INDEX.search("qqqq zzzz", k=3) == ([], {}, 0)


def test_postings_are_ordered_by_chunk_and_count_matches_text():
    for t, plist in INDEX.postings.items():
        ids = [i for i, _ in plist]
        assert ids == sorted(ids) and all(f >= 1 for _, f in plist)


def test_guard_allows_selects_and_blocks_everything_else():
    assert is_read_only("SELECT 1") and is_read_only("select * from fines;") and is_read_only("WITH a AS (SELECT 1) SELECT * FROM a")
    for bad in ["DELETE FROM fines", "SELECT 1; DROP TABLE fines", "UPDATE fines SET paid = 1", "PRAGMA writable_schema = 1", "insert into fines values (1,1,1,1)", ""]:
        assert not is_read_only(bad)


def test_blocked_write_leaves_data_and_query_only_mode_stops_a_missed_write():
    con = make_database()
    n = con.execute("SELECT COUNT(*) FROM fines").fetchone()[0]
    assert run_sql(con, "DELETE FROM fines")[0] == "blocked"
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM fines")
    assert con.execute("SELECT COUNT(*) FROM fines").fetchone()[0] == n


def test_reference_queries_run_and_execution_accuracy_ignores_row_order_and_spelling():
    con = make_database()
    for q in QUESTIONS:
        assert run_sql(con, BANK[q][1])[0] == "ok"
    assert same_result([(1, "a"), (2, "b")], [(2, "b"), (1, "a")])
    assert not same_result([(1,)], [(2,)])
    a = run_sql(con, "SELECT COUNT(*) FROM fines WHERE paid = 0")
    b = run_sql(con, "SELECT COUNT(1) FROM fines WHERE paid < 1")
    assert same_result(a[1], b[1])


def test_wrong_but_running_queries_lower_execution_accuracy_not_run_rate():
    con = make_database()
    ok = evaluate_text_to_sql(con, FakeSQLModel(0.0), lambda q: list(SCHEMA_DOCS))
    bad = evaluate_text_to_sql(con, FakeSQLModel(1.0), lambda q: list(SCHEMA_DOCS))
    assert ok["execution_accuracy"] == 1.0 and ok["string_match"] < 1.0
    assert bad["runs"] > bad["execution_accuracy"]


def test_missing_table_in_the_prompt_breaks_the_query():
    con = make_database()
    q = "Names of riders with an unpaid fine"
    sql = FakeSQLModel(0.0)(render_prompt(q, ["riders"]))
    assert "fines_log" in sql and run_sql(con, sql)[0] == "error"


def test_schema_selection_finds_obvious_tables_and_write_question_is_blocked():
    r = BM25(schema_chunks())
    assert "fines" in select_schema("How many fines are unpaid?", r, k=1)
    assert "trips" in select_schema("How many train trips were taken?", r, k=1)
    con = make_database()
    assert run_sql(con, FakeSQLModel()(render_prompt(WRITE_QUESTION, list(SCHEMA_DOCS))))[0] == "blocked"
    assert answer_from_rows("q", []) == "No matching rows." and answer_from_rows("q", [(15,)]) == "15"
