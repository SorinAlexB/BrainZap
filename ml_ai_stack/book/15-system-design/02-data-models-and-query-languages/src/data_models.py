"""The same questions asked of a relational, a document and a graph model,
from chapter 15.2. Relational uses sqlite3, documents are plain dicts, the
graph is a networkx property graph."""
from __future__ import annotations

import sqlite3

import networkx as nx
import numpy as np

# (id, name, kind, within_id): a place hierarchy, the many-to-one relationship
LOCATIONS = [
    (1, "North America", "continent", None), (2, "Europe", "continent", None),
    (3, "United States", "country", 1), (4, "Idaho", "state", 3),
    (5, "Washington", "state", 3), (6, "California", "state", 3),
    (7, "Boise", "city", 4), (8, "Seattle", "city", 5), (9, "San Francisco", "city", 6),
    (10, "United Kingdom", "country", 2), (11, "England", "region", 10),
    (12, "London", "city", 11), (13, "France", "country", 2), (14, "Paris", "city", 13),
    (15, "Germany", "country", 2), (16, "Berlin", "city", 15),
]
# (id, name, born_in_id, lives_in_id)
PEOPLE = [
    (1, "Lucy", 7, 12), (2, "Alice", 8, 8), (3, "Bob", 14, 9), (4, "Chen", 16, 14),
    (5, "Dana", 9, 16), (6, "Emre", 7, 7), (7, "Fay", 12, 12),
]
# undirected friendships (a, b) by person id
FRIENDS = [(1, 2), (2, 3), (3, 4), (1, 7), (7, 5), (5, 4), (6, 2)]
# (person_id, employer, title, start_year): the one-to-many relationship
JOBS = [(1, "Acme", "Analyst", 2015), (1, "Globex", "ML engineer", 2019),
        (2, "Initech", "Designer", 2018), (4, "Acme", "Data scientist", 2020)]

SCHEMA = """
CREATE TABLE location (id INTEGER PRIMARY KEY, name TEXT, kind TEXT, within_id INTEGER);
CREATE TABLE person (id INTEGER PRIMARY KEY, name TEXT, born_in INTEGER, lives_in INTEGER);
CREATE TABLE friend (a INTEGER, b INTEGER, PRIMARY KEY (a, b));
CREATE TABLE job (person_id INTEGER, employer TEXT, title TEXT, start_year INTEGER);
"""


# ------------------------------------------------------------- relational

def build_sqlite(locations=LOCATIONS, people=PEOPLE, friends=FRIENDS, jobs=JOBS) -> sqlite3.Connection:
    """An in-memory database with the four tables filled. Friendships are
    stored in both directions so a query can follow them one way."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO location VALUES (?,?,?,?)", locations)
    conn.executemany("INSERT INTO person VALUES (?,?,?,?)", people)
    conn.executemany("INSERT INTO friend VALUES (?,?)", [(a, b) for a, b in friends] + [(b, a) for a, b in friends])
    conn.executemany("INSERT INTO job VALUES (?,?,?,?)", jobs)
    conn.commit()
    return conn


_INSIDE = """WITH RECURSIVE inside(id) AS (
    SELECT id FROM location WHERE name = :place
    UNION
    SELECT l.id FROM location l JOIN inside i ON l.within_id = i.id)"""


def sql_people_in(conn: sqlite3.Connection, place: str, column: str = "lives_in") -> list[str]:
    """Names of people whose `lives_in` (or `born_in`) is anywhere inside `place`."""
    if column not in ("lives_in", "born_in"):
        raise ValueError("column must be lives_in or born_in")
    rows = conn.execute(f"{_INSIDE} SELECT p.name FROM person p WHERE p.{column} IN (SELECT id FROM inside) "
                        "ORDER BY p.name", {"place": place}).fetchall()
    return [r[0] for r in rows]


def sql_emigrants(conn: sqlite3.Connection, born_in: str, lives_in: str) -> list[str]:
    """People born inside `born_in` who now live inside `lives_in`."""
    return sorted(set(sql_people_in(conn, born_in, "born_in")) & set(sql_people_in(conn, lives_in, "lives_in")))


def sql_friends_of_friends(conn: sqlite3.Connection, name: str) -> list[str]:
    """People exactly two friendship steps away (not the person, not a direct friend)."""
    rows = conn.execute("""
        SELECT DISTINCT c.name FROM person a
        JOIN friend f1 ON f1.a = a.id JOIN friend f2 ON f2.a = f1.b
        JOIN person c ON c.id = f2.b
        WHERE a.name = ? AND c.id != a.id
          AND c.id NOT IN (SELECT b FROM friend WHERE a = a.id)
        ORDER BY c.name""", (name,)).fetchall()
    return [r[0] for r in rows]


def sql_hops(conn: sqlite3.Connection, name: str, max_hops: int) -> dict[str, int]:
    """Fewest friendship steps from `name` to everyone within `max_hops`."""
    rows = conn.execute("""
        WITH RECURSIVE walk(id, hops) AS (
            SELECT id, 0 FROM person WHERE name = ?
            UNION ALL
            SELECT f.b, w.hops + 1 FROM walk w JOIN friend f ON f.a = w.id WHERE w.hops < ?)
        SELECT p.name, MIN(w.hops) FROM walk w JOIN person p ON p.id = w.id GROUP BY p.name
        """, (name, max_hops)).fetchall()
    return dict(rows)


def query_plan(conn: sqlite3.Connection, sql: str, params=()) -> list[str]:
    """SQLite's chosen plan, one line per step (text may differ between versions)."""
    return [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]


def imperative_people_in(locations, people, place: str, column: int = 3) -> list[str]:
    """The same question as `sql_people_in`, written as explicit loops. We say
    how to compute it; SQL only says what we want."""
    parent = {i: w for i, _, _, w in locations}
    name_to_id = {n: i for i, n, _, _ in locations}
    target = name_to_id[place]
    found = []
    for person in people:
        loc = person[column]
        while loc is not None:
            if loc == target:
                found.append(person[1])
                break
            loc = parent[loc]
    return sorted(found)


# --------------------------------------------------------------- document

def location_path(locations, loc_id: int) -> list[str]:
    """Names from a place up to its continent, e.g. ['London', 'England', 'United Kingdom', 'Europe']."""
    by_id = {i: (n, w) for i, n, _, w in locations}
    path = []
    while loc_id is not None:
        name, loc_id = by_id[loc_id]
        path.append(name)
    return path


def build_documents(locations=LOCATIONS, people=PEOPLE, friends=FRIENDS, jobs=JOBS) -> dict[int, dict]:
    """One self-contained JSON-like document per person. Jobs are embedded
    (one-to-many); places are stored as the full path of names (denormalised);
    friends are a list of ids (many-to-many needs references)."""
    docs: dict[int, dict] = {}
    for pid, name, born, lives in people:
        docs[pid] = {"id": pid, "name": name,
                     "born_path": location_path(locations, born),
                     "lives_path": location_path(locations, lives),
                     "jobs": [{"employer": e, "title": t, "start_year": y} for p, e, t, y in jobs if p == pid],
                     "friends": sorted([b for a, b in friends if a == pid] + [a for a, b in friends if b == pid])}
    return docs


def doc_people_in(docs: dict[int, dict], place: str, field: str = "lives_path") -> list[str]:
    """Names of people whose stored path contains `place`: a scan, no joins."""
    return sorted(d["name"] for d in docs.values() if place in d[field])


def doc_emigrants(docs: dict[int, dict], born_in: str, lives_in: str) -> list[str]:
    return sorted(d["name"] for d in docs.values() if born_in in d["born_path"] and lives_in in d["lives_path"])


def doc_friends_of_friends(docs: dict[int, dict], name: str) -> tuple[list[str], int]:
    """Friends of friends by following id references. Returns (names, number of
    document fetches): the application is doing the join."""
    fetches = 0

    def fetch(pid: int) -> dict:
        nonlocal fetches
        fetches += 1
        return docs[pid]

    me = next(d for d in docs.values() if d["name"] == name)
    direct = set(me["friends"])
    result = set()
    for fid in me["friends"]:
        for gid in fetch(fid)["friends"]:
            if gid != me["id"] and gid not in direct:
                result.add(fetch(gid)["name"])
    return sorted(result), fetches


def rename_place_in_documents(docs: dict[int, dict], old: str, new: str) -> int:
    """Rewrite a place name everywhere it was copied. Returns documents changed."""
    changed = 0
    for d in docs.values():
        touched = False
        for field in ("born_path", "lives_path"):
            if old in d[field]:
                d[field] = [new if x == old else x for x in d[field]]
                touched = True
        changed += touched
    return changed


def read_name(doc: dict) -> tuple[str, str]:
    """Schema-on-read: old documents have one `name`, new ones `first` and `last`.
    The reading code handles both."""
    if "first" in doc:
        return doc["first"], doc.get("last", "")
    first, _, last = doc["name"].partition(" ")
    return first, last


# ------------------------------------------------------------------ graph

def build_graph(locations=LOCATIONS, people=PEOPLE, friends=FRIENDS) -> nx.MultiDiGraph:
    """A property graph: every vertex has a `kind` and `name`; every edge a
    `label` (WITHIN, BORN_IN, LIVES_IN, FRIEND). Friendships go both ways."""
    g = nx.MultiDiGraph()
    for i, name, kind, within in locations:
        g.add_node(("loc", i), kind=kind, name=name)
    for i, name, kind, within in locations:
        if within is not None:
            g.add_edge(("loc", i), ("loc", within), label="WITHIN")
    for pid, name, born, lives in people:
        g.add_node(("person", pid), kind="person", name=name)
        g.add_edge(("person", pid), ("loc", born), label="BORN_IN")
        g.add_edge(("person", pid), ("loc", lives), label="LIVES_IN")
    for a, b in friends:
        g.add_edge(("person", a), ("person", b), label="FRIEND")
        g.add_edge(("person", b), ("person", a), label="FRIEND")
    return g


def edges_with_label(g: nx.MultiDiGraph, label: str) -> nx.DiGraph:
    """The sub-graph that keeps only edges carrying `label`."""
    sub = nx.DiGraph()
    sub.add_nodes_from(g.nodes(data=True))
    sub.add_edges_from((u, v) for u, v, d in g.edges(data=True) if d["label"] == label)
    return sub


def graph_people_in(g: nx.MultiDiGraph, place: str, label: str = "LIVES_IN") -> list[str]:
    """Walk WITHIN edges downwards from `place`, then take everyone with an edge
    `label` into any of those places."""
    place_v = next(v for v, d in g.nodes(data=True) if d["name"] == place and d["kind"] != "person")
    inside = nx.ancestors(edges_with_label(g, "WITHIN"), place_v) | {place_v}
    people = {u for u, v, d in g.edges(data=True) if d["label"] == label and v in inside}
    return sorted(g.nodes[p]["name"] for p in people)


def graph_emigrants(g: nx.MultiDiGraph, born_in: str, lives_in: str) -> list[str]:
    return sorted(set(graph_people_in(g, born_in, "BORN_IN")) & set(graph_people_in(g, lives_in, "LIVES_IN")))


def graph_hops(g: nx.MultiDiGraph, name: str, max_hops: int) -> dict[str, int]:
    """Fewest FRIEND steps from `name` to everyone within `max_hops`."""
    start = next(v for v, d in g.nodes(data=True) if d["name"] == name and d["kind"] == "person")
    dist = nx.single_source_shortest_path_length(edges_with_label(g, "FRIEND"), start, cutoff=max_hops)
    return {g.nodes[v]["name"]: h for v, h in dist.items()}


def graph_friends_of_friends(g: nx.MultiDiGraph, name: str) -> list[str]:
    return sorted(n for n, h in graph_hops(g, name, 2).items() if h == 2)


# --------------------------------------------------------- synthetic scale

def make_population(n: int, seed: int = 0) -> list[tuple[int, str, int, int]]:
    """`n` people with random cities as birth and residence (city ids from LOCATIONS)."""
    rng = np.random.default_rng(seed)
    cities = [i for i, _, kind, _ in LOCATIONS if kind == "city"]
    return [(k, f"person{k}", int(rng.choice(cities)), int(rng.choice(cities))) for k in range(1, n + 1)]
