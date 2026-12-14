"""More ways to ask the chapter 15.2 questions: SQL over JSON text, MapReduce
and pipeline queries over documents, a Cypher-style path matcher, a triple
store with a pattern matcher, and a Datalog evaluator (naive and semi-naive)."""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from typing import Callable, Iterable

import networkx as nx
import numpy as np

from data_models import LOCATIONS, PEOPLE, build_sqlite

# ----------------------------------------------------- relational + JSON text


def build_json_sqlite(docs: dict[int, dict], conn: sqlite3.Connection | None = None) -> sqlite3.Connection:
    """Store each document as JSON text in a `profile(id, doc)` table. If `conn`
    already has the relational tables, the documents live beside them."""
    conn = conn or build_sqlite()
    conn.execute("CREATE TABLE IF NOT EXISTS profile (id INTEGER PRIMARY KEY, doc TEXT)")
    conn.executemany("INSERT INTO profile VALUES (?, ?)", [(i, json.dumps(d)) for i, d in docs.items()])
    return conn


def json_people_in(conn: sqlite3.Connection, place: str, field: str = "lives_path") -> list[str]:
    """Document-style question: whose stored path list contains `place`?"""
    if field not in ("lives_path", "born_path"):
        raise ValueError("field must be lives_path or born_path")
    rows = conn.execute(
        f"""SELECT json_extract(doc, '$.name') FROM profile
            WHERE EXISTS (SELECT 1 FROM json_each(profile.doc, '$.{field}') WHERE value = ?)
            ORDER BY 1""", (place,)).fetchall()
    return [r[0] for r in rows]


def json_jobs_per_employer(conn: sqlite3.Connection) -> dict[str, int]:
    """Unnest the embedded job lists with `json_each` and group them."""
    rows = conn.execute(
        """SELECT json_extract(j.value, '$.employer'), COUNT(*)
           FROM profile p, json_each(p.doc, '$.jobs') j GROUP BY 1 ORDER BY 1""").fetchall()
    return dict(rows)


def json_employer_cities(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """One query that mixes both worlds: employer (inside the JSON) joined to
    the city a person lives in (relational tables)."""
    return conn.execute(
        """SELECT DISTINCT json_extract(j.value, '$.employer'), l.name
           FROM profile p, json_each(p.doc, '$.jobs') j
           JOIN person pr ON pr.id = p.id JOIN location l ON l.id = pr.lives_in
           ORDER BY 1, 2""").fetchall()


# ---------------------------------------------------------- MapReduce queries

def make_jobs(people, seed: int = 0, employers=("Acme", "Globex", "Initech", "Umbrella")) -> list[tuple]:
    """Synthetic (person_id, employer, title, start_year) rows: 0 to 3 jobs each."""
    rng = np.random.default_rng(seed)
    out = []
    for pid, *_ in people:
        for _ in range(int(rng.integers(0, 4))):
            out.append((pid, str(rng.choice(employers)), "engineer", int(rng.integers(1998, 2025))))
    return out


def doc_mapreduce(docs: dict[int, dict], map_fn: Callable[[dict], Iterable[tuple]],
                  reduce_fn: Callable[[object, list], object]) -> dict:
    """`map_fn(doc)` yields (key, value) pairs; `reduce_fn(key, values)` folds
    all values of one key. Both must be pure: no reading other documents, no
    side effects, which is what lets a framework run them anywhere."""
    groups: dict[object, list] = defaultdict(list)
    for doc in docs.values():
        for key, value in map_fn(doc):
            groups[key].append(value)
    return {k: reduce_fn(k, groups[k]) for k in sorted(groups)}


def jobs_by_employer_decade_map(doc: dict):
    for job in doc["jobs"]:
        yield (job["employer"], job["start_year"] // 10 * 10), 1


def _get(row: dict, path: str):
    for part in path.split("."):
        row = row[part]
    return row


def _matches(row: dict, conditions: dict) -> bool:
    for path, want in conditions.items():
        have = _get(row, path)
        if not (want in have if isinstance(have, list) else have == want):
            return False
    return True


def run_pipeline(docs: dict[int, dict], stages: list[dict]) -> tuple[dict, int]:
    """Interpret a list of stage dicts. Returns (result, rows touched). Stages:
    {"match": {path: value}}, {"unwind": field} (one row per list item, stored
    under the singular name `job` for `jobs`), {"bucket": {"field", "width", "as"}}
    and, last, {"group": {"by": [paths]}} which counts rows per key."""
    rows = [dict(d) for d in docs.values()]
    touched = 0
    result: dict = {}
    for stage in stages:
        (op, arg), = stage.items()
        touched += len(rows)
        if op == "match":
            rows = [r for r in rows if _matches(r, arg)]
        elif op == "unwind":
            alias = arg[:-1] if arg.endswith("s") else arg
            rows = [{**{k: v for k, v in r.items() if k != arg}, alias: item} for r in rows for item in r[arg]]
        elif op == "bucket":
            for r in rows:
                r[arg["as"]] = _get(r, arg["field"]) // arg["width"] * arg["width"]
        elif op == "group":
            counts: dict[tuple, int] = defaultdict(int)
            for r in rows:
                counts[tuple(_get(r, p) for p in arg["by"])] += 1
            result = dict(sorted(counts.items()))
        else:
            raise ValueError(f"unknown stage {op}")
    return result, touched


def optimise_pipeline(stages: list[dict]) -> list[dict]:
    """Move every `match` that only looks at fields untouched by the preceding
    `unwind` in front of it, so fewer rows are expanded. The pipeline says what
    to compute, so this rewrite cannot change the answer."""
    out = list(stages)
    for i, st in enumerate(out):
        if "match" in st and i > 0 and "unwind" in out[i - 1]:
            alias = out[i - 1]["unwind"][:-1]
            if all(not p.startswith(alias + ".") for p in st["match"]):
                out[i - 1], out[i] = out[i], out[i - 1]
    return out


# --------------------------------------------------------- Cypher-style paths

def match_path(g: nx.MultiDiGraph, start, edge_label: str, min_hops: int = 0, max_hops: int | None = None) -> set:
    """Vertices reachable from `start` by following `edge_label` edges for
    between `min_hops` and `max_hops` hops (None means no upper limit).
    This is the pattern -[:LABEL*min..max]-> of Cypher."""
    # Layer by layer: `layer` holds every vertex reachable in exactly `hops` hops.
    limit = max_hops if max_hops is not None else len(g) + min_hops  # a cycle cannot add anything later
    layer = {start}
    reached = set(layer) if min_hops == 0 else set()
    for hops in range(1, limit + 1):
        layer = {v for u in layer for _, v, d in g.out_edges(u, data=True) if d["label"] == edge_label}
        if not layer:
            break
        if hops >= min_hops:
            reached |= layer
    return reached


def match_chain(g: nx.MultiDiGraph, start, steps: list[tuple[str, int, int | None]]) -> set:
    """Follow a sequence of (label, min_hops, max_hops) steps, like
    (a)-[:BORN_IN]->()-[:WITHIN*0..]->(b)."""
    frontier = {start}
    for label, lo, hi in steps:
        frontier = {w for v in frontier for w in match_path(g, v, label, lo, hi)}
    return frontier


def cypher_style_people(g: nx.MultiDiGraph, born_in: str | None, lives_in: str) -> list[str]:
    """MATCH (p)-[:LIVES_IN]->()-[:WITHIN*0..]->({name: lives_in}) [and the BORN_IN twin] RETURN p.name."""
    def vertex(name):
        return next(v for v, d in g.nodes(data=True) if d["name"] == name and d["kind"] != "person")
    target_live = vertex(lives_in)
    target_born = vertex(born_in) if born_in else None
    out = []
    for v, d in g.nodes(data=True):
        if d["kind"] != "person":
            continue
        ok = target_live in match_chain(g, v, [("LIVES_IN", 1, 1), ("WITHIN", 0, None)])
        if target_born is not None:
            ok = ok and target_born in match_chain(g, v, [("BORN_IN", 1, 1), ("WITHIN", 0, None)])
        if ok:
            out.append(d["name"])
    return sorted(out)


# ---------------------------------------------------------------- triples

def to_triples(locations=LOCATIONS, people=PEOPLE) -> list[tuple[str, str, str]]:
    """(subject, predicate, object). Subjects and entity objects look like
    'loc:12' or 'person:1'; any other object is a literal value."""
    t = []
    for i, name, kind, within in locations:
        s = f"loc:{i}"
        t += [(s, "type", "Location"), (s, "name", name), (s, "kind", kind)]
        if within is not None:
            t.append((s, "within", f"loc:{within}"))
    for pid, name, born, lives in people:
        s = f"person:{pid}"
        t += [(s, "type", "Person"), (s, "name", name), (s, "bornIn", f"loc:{born}"), (s, "livesIn", f"loc:{lives}")]
    return t


def to_turtle(triples: list[tuple[str, str, str]]) -> list[str]:
    """Turtle-like lines: entity references bare, literals quoted."""
    def term(x):
        return x if x.startswith(("loc:", "person:")) or x in ("Person", "Location") else json.dumps(x)
    return [f"{s} {p} {term(o)} ." for s, p, o in triples]


def _is_var(x) -> bool:
    return isinstance(x, str) and x.startswith("?")


def _reach(triples, start: str, pred: str) -> set:
    seen, frontier = {start}, [start]
    while frontier:
        s = frontier.pop()
        for a, p, b in triples:
            if a == s and p == pred and b not in seen:
                seen.add(b)
                frontier.append(b)
    return seen


def query(triples: list[tuple[str, str, str]], patterns: list[tuple[str, str, str]]) -> list[dict]:
    """Answer a list of (s, p, o) patterns; strings starting with '?' are
    variables. Patterns are joined left to right: each binding found so far is
    extended by every triple that fits. A predicate ending in '*' (as in
    SPARQL's `:within*`) means zero or more hops."""
    bindings: list[dict] = [{}]
    nodes = {x for s, _, o in triples for x in (s, o)}
    for s, p, o in patterns:
        nxt = []
        for b in bindings:
            sv, ov = b.get(s, s), b.get(o, o)
            if p.endswith("*"):
                starts = [sv] if not _is_var(sv) else sorted(nodes)
                cands = [(a, c) for a in starts for c in _reach(triples, a, p[:-1])]
            else:
                pv = b.get(p, p)
                cands = [(a, c) for a, q, c in triples if _is_var(pv) or q == pv]
                preds = [q for a, q, c in triples if _is_var(pv) or q == pv]
            for k, (a, c) in enumerate(cands):
                if (_is_var(sv) or sv == a) and (_is_var(ov) or ov == c):
                    nb = dict(b)
                    if not p.endswith("*") and _is_var(p):
                        nb[p] = preds[k]
                    if _is_var(sv):
                        nb[sv] = a
                    if _is_var(ov):
                        if nb.get(ov, c) != c:
                            continue
                        nb[ov] = c
                    nxt.append(nb)
        bindings = nxt
    return bindings


# ---------------------------------------------------------------- Datalog

Atom = tuple          # ("within", "?L", "?P")
Rule = tuple          # (head_atom, [body_atoms])


def location_facts(locations=LOCATIONS, people=PEOPLE) -> dict[str, set]:
    """Relations as sets of tuples; locations are named by their (unique) names."""
    by_id = {i: n for i, n, _, _ in locations}
    f: dict[str, set] = defaultdict(set)
    for i, n, kind, within in locations:
        f["kind"].add((n, kind))
        if within is not None:
            f["within"].add((n, by_id[within]))
    for pid, n, born, lives in people:
        f["name"].add((f"p{pid}", n))
        f["born_in"].add((f"p{pid}", by_id[born]))
        f["lives_in"].add((f"p{pid}", by_id[lives]))
    return dict(f)


RULES: list[Rule] = [
    (("within_recursive", "?L", "?P"), [("within", "?L", "?P")]),
    (("within_recursive", "?L", "?P"), [("within", "?L", "?X"), ("within_recursive", "?X", "?P")]),
    (("migrated", "?Name", "?Born", "?Lives"),
     [("name", "?Id", "?Name"), ("born_in", "?Id", "?B"), ("within_recursive", "?B", "?Born"),
      ("lives_in", "?Id", "?L"), ("within_recursive", "?L", "?Lives")]),
]


def _join(body: list[Atom], sources: list[set], binding: dict | None = None, i: int = 0):
    """Yield every binding that satisfies body[i:] against its own source set."""
    binding = binding or {}
    if i == len(body):
        yield binding
        return
    atom = body[i]
    for tup in sources[i]:
        if len(tup) != len(atom) - 1:
            continue
        b = dict(binding)
        for term, val in zip(atom[1:], tup):
            if _is_var(term):
                if b.setdefault(term, val) != val:
                    break
            elif term != val:
                break
        else:
            yield from _join(body, sources, b, i + 1)


def _head(rule: Rule, b: dict) -> tuple:
    return tuple(b[t] if _is_var(t) else t for t in rule[0][1:])


def datalog_eval(rules: list[Rule], facts: dict[str, set], semi_naive: bool = True) -> tuple[dict, dict]:
    """Bottom-up evaluation to a fixpoint. Returns (all facts, stats) with
    stats['derived'] = new facts per round and stats['firings'] = how many
    complete rule bodies matched in total (a measure of work).

    Naive: every round re-joins everything. Semi-naive: after round 1, a rule
    must use at least one fact derived in the previous round, so old
    combinations are never recomputed."""
    known = {p: set(t) for p, t in facts.items()}
    idb = {r[0][0] for r in rules}
    delta: dict[str, set] = {}
    derived, firings = [], 0
    first = True
    while True:
        new: dict[str, set] = defaultdict(set)
        for rule in rules:
            body = rule[1]
            variants = [[known.get(a[0], set()) for a in body]]
            if semi_naive and not first:
                variants = []
                for i, a in enumerate(body):
                    if a[0] in idb:
                        src = [known.get(x[0], set()) for x in body]
                        src[i] = delta.get(a[0], set())
                        variants.append(src)
            for src in variants:
                for b in _join(body, src):
                    firings += 1
                    t = _head(rule, b)
                    if t not in known.get(rule[0][0], set()):
                        new[rule[0][0]].add(t)
        count = sum(len(v) for v in new.values())
        derived.append(count)
        if not count:
            break
        for p, ts in new.items():
            known.setdefault(p, set()).update(ts)
        delta, first = dict(new), False
    return known, {"derived": derived, "rounds": len(derived), "firings": firings}
