"""Reference solutions for the chapter 15.2 exercises.

Exercise 1 (written part). The path up the hierarchy is a recursive query
because the number of levels is not fixed: a city may sit under a region, a
country and a continent, or directly under a country.

Exercise 2 (written part). The embedded jobs make "jobs per employer" a plain
loop over documents; in SQL it is a GROUP BY. Both are one pass over the data.

Exercise 5 (written part). Counting mutual friends is a join of the friend
table with itself, grouped by the candidate. In the graph it is the number of
distinct two-step paths that end at the candidate.
"""
from __future__ import annotations

import sqlite3
from collections import Counter

import networkx as nx

from data_models_beyond import RULES, datalog_eval
from data_models import edges_with_label


def sql_ancestors(conn: sqlite3.Connection, place: str) -> list[str]:
    """Names from `place` up to its top-level place, found with a recursive CTE."""
    rows = conn.execute("""
        WITH RECURSIVE up(id, name, within_id, depth) AS (
            SELECT id, name, within_id, 0 FROM location WHERE name = ?
            UNION ALL
            SELECT l.id, l.name, l.within_id, u.depth + 1 FROM location l JOIN up u ON l.id = u.within_id)
        SELECT name FROM up ORDER BY depth""", (place,)).fetchall()
    return [r[0] for r in rows]


def sql_jobs_per_employer(conn: sqlite3.Connection) -> dict[str, int]:
    return dict(conn.execute("SELECT employer, COUNT(*) FROM job GROUP BY employer").fetchall())


def doc_jobs_per_employer(docs: dict[int, dict]) -> dict[str, int]:
    return dict(Counter(j["employer"] for d in docs.values() for j in d["jobs"]))


def sql_colleagues(conn: sqlite3.Connection, name: str) -> list[str]:
    """Other people who worked at any employer `name` worked at."""
    rows = conn.execute("""
        SELECT DISTINCT q.name FROM person p
        JOIN job j1 ON j1.person_id = p.id JOIN job j2 ON j2.employer = j1.employer AND j2.person_id != p.id
        JOIN person q ON q.id = j2.person_id WHERE p.name = ? ORDER BY q.name""", (name,)).fetchall()
    return [r[0] for r in rows]


def doc_colleagues(docs: dict[int, dict], name: str) -> list[str]:
    me = next(d for d in docs.values() if d["name"] == name)
    mine = {j["employer"] for j in me["jobs"]}
    return sorted(d["name"] for d in docs.values()
                  if d["id"] != me["id"] and mine & {j["employer"] for j in d["jobs"]})


def graph_shortest_chain(g: nx.MultiDiGraph, a: str, b: str) -> list[str]:
    """Names along one shortest friendship chain from `a` to `b` (ties broken by
    networkx's search order, so only the length is guaranteed)."""
    by_name = {d["name"]: v for v, d in g.nodes(data=True) if d["kind"] == "person"}
    path = nx.shortest_path(edges_with_label(g, "FRIEND"), by_name[a], by_name[b])
    return [g.nodes[v]["name"] for v in path]


def sql_recommend(conn: sqlite3.Connection, name: str, k: int) -> list[tuple[str, int]]:
    """Up to k non-friends ranked by number of mutual friends (ties by name)."""
    rows = conn.execute("""
        SELECT c.name, COUNT(*) AS mutual FROM person a
        JOIN friend f1 ON f1.a = a.id JOIN friend f2 ON f2.a = f1.b JOIN person c ON c.id = f2.b
        WHERE a.name = ? AND c.id != a.id AND c.id NOT IN (SELECT b FROM friend WHERE a = a.id)
        GROUP BY c.name ORDER BY mutual DESC, c.name LIMIT ?""", (name, k)).fetchall()
    return [(r[0], r[1]) for r in rows]


def graph_recommend(g: nx.MultiDiGraph, name: str, k: int) -> list[tuple[str, int]]:
    friend = edges_with_label(g, "FRIEND")
    me = next(v for v, d in g.nodes(data=True) if d["kind"] == "person" and d["name"] == name)
    direct = set(friend.successors(me))
    counts: Counter = Counter()
    for f in direct:
        for c in friend.successors(f):
            if c != me and c not in direct:
                counts[g.nodes[c]["name"]] += 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


# Exercise 6 (written part). `same_country` needs the country of a place, which is the place
# itself when it is a country and otherwise the country above it in `within_recursive`. The new
# rules reuse the recursive one, which is the point of Datalog: rules build on rules.
SAME_COUNTRY_RULES = RULES[:2] + [
    (("country_of", "?L", "?L"), [("kind", "?L", "country")]),
    (("country_of", "?L", "?C"), [("within_recursive", "?L", "?C"), ("kind", "?C", "country")]),
    (("same_country", "?Name", "?C"),
     [("name", "?Id", "?Name"), ("born_in", "?Id", "?B"), ("country_of", "?B", "?C"),
      ("lives_in", "?Id", "?L"), ("country_of", "?L", "?C")]),
]


def same_country(facts: dict) -> list[str]:
    """Names of people born and living in the same country, via Datalog rules."""
    known, _ = datalog_eval(SAME_COUNTRY_RULES, facts)
    return sorted(n for n, _c in known["same_country"])
