import numpy as np
import pytest

from data_models import (LOCATIONS, PEOPLE, build_documents, build_graph, build_sqlite, doc_emigrants,
                         doc_friends_of_friends, doc_people_in, graph_emigrants, graph_friends_of_friends,
                         graph_hops, graph_people_in, imperative_people_in, location_path, make_population,
                         query_plan, read_name, rename_place_in_documents, sql_emigrants,
                         sql_friends_of_friends, sql_hops, sql_people_in)
from data_models_solutions import (doc_colleagues, doc_jobs_per_employer, graph_recommend,
                                   graph_shortest_chain, sql_ancestors, sql_colleagues,
                                   sql_jobs_per_employer, sql_recommend)


@pytest.fixture(scope="module")
def models():
    return build_sqlite(), build_documents(), build_graph()


@pytest.mark.parametrize("place", ["Europe", "North America", "United Kingdom", "London", "Idaho", "Paris"])
def test_three_models_agree_on_people_in(models, place):
    conn, docs, g = models
    expected = imperative_people_in(LOCATIONS, PEOPLE, place)
    assert sql_people_in(conn, place) == doc_people_in(docs, place) == graph_people_in(g, place) == expected


def test_born_in_column(models):
    conn, docs, g = models
    assert sql_people_in(conn, "Idaho", "born_in") == doc_people_in(docs, "Idaho", "born_path") == ["Emre", "Lucy"]
    assert graph_people_in(g, "Idaho", "BORN_IN") == ["Emre", "Lucy"]
    with pytest.raises(ValueError):
        sql_people_in(conn, "Idaho", "name; DROP TABLE person")


def test_emigrants_agree(models):
    conn, docs, g = models
    args = ("United States", "Europe")
    assert sql_emigrants(conn, *args) == doc_emigrants(docs, *args) == graph_emigrants(g, *args) == ["Dana", "Lucy"]
    assert sql_emigrants(conn, "Europe", "United States") == ["Bob"]


def test_friends_of_friends_agree(models):
    conn, docs, g = models
    for name in ["Lucy", "Alice", "Chen"]:
        sql = sql_friends_of_friends(conn, name)
        assert sql == doc_friends_of_friends(docs, name)[0] == graph_friends_of_friends(g, name)
    assert sql_friends_of_friends(conn, "Lucy") == ["Bob", "Dana", "Emre"]


def test_document_fetch_count_is_application_side_join(models):
    _, docs, _ = models
    names, fetches = doc_friends_of_friends(docs, "Lucy")
    assert names == ["Bob", "Dana", "Emre"] and fetches == 5  # 2 friends + 3 friends-of-friends fetched


def test_hops_agree_and_respect_cutoff(models):
    conn, _, g = models
    assert sql_hops(conn, "Lucy", 3) == graph_hops(g, "Lucy", 3)
    assert sql_hops(conn, "Lucy", 1) == graph_hops(g, "Lucy", 1) == {"Lucy": 0, "Alice": 1, "Fay": 1}
    assert graph_hops(g, "Lucy", 3)["Chen"] == 3


def test_unknown_place_is_empty(models):
    conn, docs, g = models
    assert sql_people_in(conn, "Atlantis") == doc_people_in(docs, "Atlantis") == []
    with pytest.raises(StopIteration):
        graph_people_in(g, "Atlantis")


def test_location_path():
    assert location_path(LOCATIONS, 12) == ["London", "England", "United Kingdom", "Europe"]
    assert location_path(LOCATIONS, 2) == ["Europe"]


def test_rename_touches_many_documents_but_one_row():
    pop = make_population(2000, seed=1)
    docs = build_documents(LOCATIONS, pop, [], [])
    conn = build_sqlite(LOCATIONS, pop, [], [])
    before = sql_people_in(conn, "United Kingdom")
    changed = rename_place_in_documents(docs, "United Kingdom", "UK")
    cur = conn.execute("UPDATE location SET name = 'UK' WHERE name = 'United Kingdom'")
    assert cur.rowcount == 1
    assert changed > 400  # roughly 1 - (5/6)^2 = 31% of people mention a UK city by birth or residence
    assert sql_people_in(conn, "UK") == doc_people_in(docs, "UK") == before


def test_index_changes_plan_not_answer():
    conn = build_sqlite(LOCATIONS, make_population(500, seed=2), [], [])
    q = "SELECT name FROM person WHERE lives_in = ? ORDER BY name"
    before_rows = conn.execute(q, (12,)).fetchall()
    assert query_plan(conn, q, (12,))[0].startswith("SCAN")
    conn.execute("CREATE INDEX person_lives ON person(lives_in)")
    assert any(s.startswith("SEARCH") for s in query_plan(conn, q, (12,)))
    assert conn.execute(q, (12,)).fetchall() == before_rows


def test_schema_on_read():
    assert read_name({"name": "Lucy Ng"}) == ("Lucy", "Ng")
    assert read_name({"first": "Lucy", "last": "Ng"}) == ("Lucy", "Ng")
    assert read_name({"name": "Cher"}) == ("Cher", "")


def test_population_is_deterministic():
    assert make_population(10, 3) == make_population(10, 3)
    assert make_population(10, 3) != make_population(10, 4)


# ---- exercise solutions
def test_sql_ancestors(models):
    conn, _, _ = models
    assert sql_ancestors(conn, "London") == location_path(LOCATIONS, 12)
    assert sql_ancestors(conn, "Europe") == ["Europe"]
    assert sql_ancestors(conn, "Atlantis") == []


def test_jobs_per_employer(models):
    conn, docs, _ = models
    assert sql_jobs_per_employer(conn) == doc_jobs_per_employer(docs) == {"Acme": 2, "Globex": 1, "Initech": 1}


def test_colleagues(models):
    conn, docs, _ = models
    assert sql_colleagues(conn, "Lucy") == doc_colleagues(docs, "Lucy") == ["Chen"]
    assert sql_colleagues(conn, "Bob") == doc_colleagues(docs, "Bob") == []


def test_shortest_chain(models):
    conn, _, g = models
    chain = graph_shortest_chain(g, "Lucy", "Chen")
    assert chain[0] == "Lucy" and chain[-1] == "Chen" and len(chain) == 4
    assert len(chain) - 1 == sql_hops(conn, "Lucy", 5)["Chen"]


def test_recommend_agree(models):
    conn, _, g = models
    assert sql_recommend(conn, "Lucy", 2) == graph_recommend(g, "Lucy", 2) == [("Bob", 1), ("Dana", 1)]
    for name in ["Alice", "Chen", "Emre"]:
        assert sql_recommend(conn, name, 5) == graph_recommend(g, name, 5)
    assert sql_recommend(conn, "Alice", 5)[0][1] >= 1


def test_sql_name_migration_matches_read_name():
    names = ["Lucy Ng", "Alice Ito", "Cher", "Mary Ann Lee"]
    conn = build_sqlite(people=[(i, n, 7, 12) for i, n in enumerate(names, start=1)])
    conn.execute("ALTER TABLE person ADD COLUMN first TEXT")
    conn.execute("ALTER TABLE person ADD COLUMN last TEXT")
    conn.execute("""UPDATE person SET first = substr(name, 1, instr(name || ' ', ' ') - 1),
                                      last = trim(substr(name, instr(name || ' ', ' ')))""")
    rows = conn.execute("SELECT first, last FROM person ORDER BY id").fetchall()
    assert rows == [read_name({"name": n}) for n in names]
