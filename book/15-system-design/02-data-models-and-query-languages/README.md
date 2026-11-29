# 15.2 Data models and query languages

> Track: **Deep** · Time: ~80 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [1.8 SQL and relational databases](../../01-cs-foundations/08-sql-and-databases/README.md)
>
> You will be able to: choose between the relational, document and graph models for a given set of relationships, write the same question as a recursive SQL query, a document scan and a graph traversal and show that they agree, measure what denormalising a document costs when shared data changes, and explain what "declarative" buys you with a query plan.

This chapter accompanies chapter 2 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Data Models and Query Languages". Text is paraphrased; the data set, code and measurements are our own.

**Origin.** The relational model was proposed by Codd in 1970 ([Codd 1970](#references)): data as relations (tables of tuples) that a query language addresses by content, not by following stored pointers. The older hierarchical and network (CODASYL) models made the programmer navigate those pointers, which Bachman described in his 1973 Turing Award lecture as "the programmer as navigator" ([Bachman 1973](#references)). Document databases and graph databases revisit that trade-off with modern tools.

## Why this matters

An ML team stores user profiles as JSON blobs in a document store, then needs "all users who live in Europe and were born in the US" for a fairness audit. The location was stored as free text on every profile, so "Europe" matches nothing and the country names are spelled three ways. Another team keeps a knowledge graph of products, brands and categories in a relational database and finds that "everything under Electronics, at any depth" needs a query nobody on the team has written before. Feature stores, knowledge graphs for retrieval, event logs and labelling tools each pick a data model, and the model decides which questions are one line and which are a rewrite. Choosing it after the fact is expensive, so this chapter makes the trade-offs concrete with one small data set and the same questions in three models.

## Intuition

Most applications are built by layering one data model on another. The model you choose decides what is easy to say.

```mermaid
flowchart LR
  subgraph Relational
    P[person row] -->|born_in, lives_in| L[location row]
    L -->|within_id| L2[location row]
  end
  subgraph Document
    D["one JSON document: name, jobs [...], lives_path [...]"]
  end
  subgraph Graph
    V1((person)) -- LIVES_IN --> V2((London))
    V2 -- WITHIN --> V3((England))
    V1 -- FRIEND --> V4((person))
  end
```

- **Relational:** data is split into tables of rows. Relationships are values (foreign keys) joined at query time. Good for many-to-one and many-to-many relationships and for questions you did not plan for.
- **Document:** a record is one self-contained, usually nested, JSON-like document. Good when you load a whole record at once and its parts belong to it (a profile with its list of jobs). Weak at joins.
- **Graph:** vertices and edges, both with properties. Good when anything may relate to anything and queries follow chains of unknown length (friends of friends, parts of parts).

We use one running data set: seven people, a place hierarchy (city, region, country, continent), jobs, and friendships. It is small on purpose so you can check every answer by eye.

## The idea, precisely

### Relational model

A **relation** is a set of tuples; a table with rows. A **foreign key** is a column that holds the key of a row in another table. Our tables are `location(id, name, kind, within_id)`, `person(id, name, born_in, lives_in)`, `friend(a, b)` and `job(person_id, employer, title, start_year)`. The place hierarchy is stored once, in `location`, and people point to a city by id. This is **normalisation**: each fact lives in one place, so changing a name is one update.

### Document model

A **document** holds a record and the records that belong to it, typically as JSON. The jobs of a person are a **one-to-many** relationship: one person, several jobs, and the jobs make no sense without the person. A nested list in the document represents that naturally, and loading the profile is one read. This is **locality**: the data you need together is stored together. The cost is that you load the whole document even if you need one field, and updates that grow a document may rewrite it.

Documents are called **schema-on-read**: the database does not enforce a structure, but the code that reads the data assumes one. Relational databases are **schema-on-write**: the structure is enforced when data is written and changing it needs a migration. Neither is "schemaless"; the difference is when the check happens, much like dynamic and static type checking. Schema-on-read is convenient when records are heterogeneous or controlled by an external system.

The mismatch between objects in application code and rows in tables (the **impedance mismatch**) is the usual argument for documents: a profile with embedded jobs maps one-to-one to an object. The argument stops at **many-to-one** and **many-to-many** relationships. Many people live in the same city; if each document stores the city as text, a rename must rewrite every copy. If it stores a city id instead, the application must look the id up itself, which is a join done in application code. Documents have weak or no support for joins, so a data set that grows more interconnected drifts back toward relational or graph structures.

### Query languages: declarative versus imperative

SQL is **declarative**: you state the pattern of the result (which rows, how combined, how sorted) and the database chooses how to compute it. Code that loops over records is **imperative**: you specify the steps. Declarative languages are shorter, hide the engine's internals, and leave the engine free to add an index, reorder joins or run in parallel without any change to your query. The imperative version is tied to one access method.

### Graph model

A **property graph** has vertices and edges. Each vertex has an id, properties and edges in and out. Each edge has a tail vertex, a head vertex, a label and properties. Any vertex can connect to any other, and a query can follow edges for a number of steps that is not fixed in advance. Two consequences: "within" hierarchies of any depth are natural (a city is within a region within a country), and the same graph can hold different kinds of things (people, places, products) without a fixed schema. Query languages for graphs include Cypher (declarative pattern matching), SPARQL for RDF triple stores, and Datalog (rules that derive facts, with recursion); a graph also fits in a relational database, and SQL can follow paths of unknown length with a **recursive common table expression** (`WITH RECURSIVE`), which is what we use below. Cypher expresses the same traversal as a short pattern; SQL needs a recursive query.

## Build it

The code is in [`src/data_models.py`](src/data_models.py).

### Step 1: one data set in three models

```python
from data_models import (LOCATIONS, PEOPLE, FRIENDS, JOBS, build_documents, build_graph, build_sqlite,
                         location_path)

conn = build_sqlite()
docs = build_documents()
g = build_graph()

print("relational:", {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                      for t in ["location", "person", "friend", "job"]})
print("document, Lucy:")
for key, value in docs[1].items():
    print(f"  {key}: {value}")
print("graph:", g.number_of_nodes(), "vertices,", g.number_of_edges(), "edges")
```

```text
relational: {'location': 16, 'person': 7, 'friend': 14, 'job': 4}
document, Lucy:
  id: 1
  name: Lucy
  born_path: ['Boise', 'Idaho', 'United States', 'North America']
  lives_path: ['London', 'England', 'United Kingdom', 'Europe']
  jobs: [{'employer': 'Acme', 'title': 'Analyst', 'start_year': 2015}, {'employer': 'Globex', 'title': 'ML engineer', 'start_year': 2019}]
  friends: [2, 7]
graph: 23 vertices, 42 edges
```

The `friend` table stores each friendship in both directions (7 friendships, 14 rows) so queries can follow it one way. The document keeps Lucy's place as a list of names from her city up to her continent (a **denormalised** copy of the hierarchy), her jobs embedded, and her friends as ids. The graph has one vertex per place and per person, with edges labelled `WITHIN`, `BORN_IN`, `LIVES_IN` and `FRIEND`.

### Step 2: the same question in three languages

"Who lives in Europe?" requires walking a hierarchy of unknown depth: London is in England, in the United Kingdom, in Europe, while Paris is in France, in Europe. In SQL that is a recursive query; in the document model the path was precomputed so it is a scan; in the graph it is a traversal.

```python
from data_models import (doc_emigrants, doc_people_in, graph_emigrants, graph_people_in, sql_emigrants,
                         sql_people_in)

print("SQL   :", sql_people_in(conn, "Europe"))
print("doc   :", doc_people_in(docs, "Europe"))
print("graph :", graph_people_in(g, "Europe"))
print()
print("born in the US, live in Europe")
print("SQL   :", sql_emigrants(conn, "United States", "Europe"))
print("doc   :", doc_emigrants(docs, "United States", "Europe"))
print("graph :", graph_emigrants(g, "United States", "Europe"))
```

```text
SQL   : ['Chen', 'Dana', 'Fay', 'Lucy']
doc   : ['Chen', 'Dana', 'Fay', 'Lucy']
graph : ['Chen', 'Dana', 'Fay', 'Lucy']

born in the US, live in Europe
SQL   : ['Dana', 'Lucy']
doc   : ['Dana', 'Lucy']
graph : ['Dana', 'Lucy']
```

All three agree. The SQL behind `sql_people_in` is the recursive part: start from the row named Europe, then repeatedly add every location whose `within_id` is already in the set.

```sql
WITH RECURSIVE inside(id) AS (
    SELECT id FROM location WHERE name = :place
    UNION
    SELECT l.id FROM location l JOIN inside i ON l.within_id = i.id)
SELECT p.name FROM person p WHERE p.lives_in IN (SELECT id FROM inside)
```

The graph version takes the sub-graph of `WITHIN` edges and asks for every vertex that can reach "Europe" through them (`networkx.ancestors`), then collects the people with a `LIVES_IN` edge into that set.

### Step 3: many-to-many and paths of unknown length

Friendship is many-to-many. "Friends of friends" is a two-step walk; "how far is everyone from Lucy" follows friendships for as many steps as it takes.

```python
from data_models import doc_friends_of_friends, graph_friends_of_friends, graph_hops, sql_friends_of_friends, sql_hops

print("friends of friends of Lucy")
print("SQL   :", sql_friends_of_friends(conn, "Lucy"))
names, fetches = doc_friends_of_friends(docs, "Lucy")
print("doc   :", names, f"(application fetched {fetches} documents by id)")
print("graph :", graph_friends_of_friends(g, "Lucy"))
print()
print("steps from Lucy, SQL  :", dict(sorted(sql_hops(conn, "Lucy", 3).items())))
print("steps from Lucy, graph:", dict(sorted(graph_hops(g, "Lucy", 3).items())))
```

```text
friends of friends of Lucy
SQL   : ['Bob', 'Dana', 'Emre']
doc   : ['Bob', 'Dana', 'Emre'] (application fetched 5 documents by id)
graph : ['Bob', 'Dana', 'Emre']

steps from Lucy, SQL  : {'Alice': 1, 'Bob': 2, 'Chen': 3, 'Dana': 2, 'Emre': 2, 'Fay': 1, 'Lucy': 0}
steps from Lucy, graph: {'Alice': 1, 'Bob': 2, 'Chen': 3, 'Dana': 2, 'Emre': 2, 'Fay': 1, 'Lucy': 0}
```

Lucy's friends are Alice and Fay. Alice's other friends are Bob and Emre; Fay's other friend is Dana, so the answer is Bob, Dana and Emre. The document model gives the right answer only because the application followed the friend ids itself, fetching 5 documents: that is a join done in application code, one lookup per hop and per friend. The SQL version uses `WITH RECURSIVE` and the graph version a breadth-first search. In the graph the number of steps is a parameter (`cutoff`); in the SQL it is the `hops < ?` condition, and the recursion carries a counter so it stops.

### Step 4: locality, and what a join costs

A profile with its jobs is one read in the document model. In the relational model the jobs live in another table. We count database round trips for "show Lucy's profile".

```python
def profile_relational(conn, name):
    """Two statements: the person row, then their jobs."""
    statements = 0
    pid, = conn.execute("SELECT id FROM person WHERE name = ?", (name,)).fetchone()
    statements += 1
    jobs = conn.execute("SELECT employer, title, start_year FROM job WHERE person_id = ? ORDER BY start_year",
                        (pid,)).fetchall()
    statements += 1
    return {"name": name, "jobs": jobs}, statements


def profile_document(docs, name):
    """One lookup returns everything."""
    doc = next(d for d in docs.values() if d["name"] == name)
    return {"name": name, "jobs": [(j["employer"], j["title"], j["start_year"]) for j in doc["jobs"]]}, 1


rel, n_rel = profile_relational(conn, "Lucy")
doc, n_doc = profile_document(docs, "Lucy")
print("relational:", rel, "statements:", n_rel)
print("document  :", doc, "statements:", n_doc)
print("same profile:", rel == doc)
```

```text
relational: {'name': 'Lucy', 'jobs': [('Acme', 'Analyst', 2015), ('Globex', 'ML engineer', 2019)]} statements: 2
document  : {'name': 'Lucy', 'jobs': [('Acme', 'Analyst', 2015), ('Globex', 'ML engineer', 2019)]} statements: 1
same profile: True
```

A single join (`person JOIN job`) would also fetch both in one statement, so the real saving of the document model is not fewer statements but fewer places to read from and no join to plan. It pays only when you read the whole record together. If most queries ask "which people worked at Acme" across all documents, the locality advantage disappears and you scan every document.

### Step 5: the cost of copying data

The document stored each person's place as a path of names. If the United Kingdom is renamed, every document that mentions it must be rewritten; in the relational model one row changes. Measure it on 2,000 synthetic people.

```python
from data_models import make_population, rename_place_in_documents

population = make_population(2000, seed=1)
big_docs = build_documents(LOCATIONS, population, [], [])
big_conn = build_sqlite(LOCATIONS, population, [], [])

before = sql_people_in(big_conn, "United Kingdom")
docs_rewritten = rename_place_in_documents(big_docs, "United Kingdom", "UK")
rows_updated = big_conn.execute("UPDATE location SET name = 'UK' WHERE name = 'United Kingdom'").rowcount
print("documents rewritten:", docs_rewritten, "| rows updated:", rows_updated)
print("answers agree after rename:", sql_people_in(big_conn, "UK") == doc_people_in(big_docs, "UK") == before,
      "| people:", len(before))
```

```text
documents rewritten: 604 | rows updated: 1
answers agree after rename: True | people: 338
```

About 30% of the people (604 of 2,000: anyone born or living in London, one city of six; London is the only UK city in the data) had the name copied into their document. In a real system the rewrite also has to be atomic and safe against concurrent updates, which most document stores only guarantee per document. This is the standard trade: **denormalisation** makes reads faster and simpler and makes writes slower and riskier. It is a good choice for data that rarely changes and a bad one for data many records share and that does change.

### Step 6: declarative queries and the query plan

`imperative_people_in` answers the same question as `sql_people_in` with explicit loops that climb parent pointers. They agree, but only the SQL gives the database a choice of how to run it. Ask SQLite for its plan to find who lives in London (city id 12), before and after creating an index.

```python
from data_models import imperative_people_in, query_plan

print("loops == SQL:", imperative_people_in(LOCATIONS, PEOPLE, "Europe") == sql_people_in(conn, "Europe"))

q = "SELECT name FROM person WHERE lives_in = ?"
rows_before = big_conn.execute(q + " ORDER BY name", (12,)).fetchall()
print("plan without index:", query_plan(big_conn, q, (12,)))
big_conn.execute("CREATE INDEX person_lives_in ON person(lives_in)")
print("plan with index   :", query_plan(big_conn, q, (12,)))
print("same answer:", big_conn.execute(q + " ORDER BY name", (12,)).fetchall() == rows_before)
```

```text
loops == SQL: True
plan without index: ['SCAN person']
plan with index   : ['SEARCH person USING INDEX person_lives_in (lives_in=?)']
same answer: True
```

The query text did not change. Adding an index made the engine switch from reading every row (`SCAN`) to looking up by the index (`SEARCH ... USING INDEX`). Plan wording differs between SQLite versions. A loop written against a list of people would need rewriting to benefit from a new access path.

### Step 7: schema on read and schema on write

Suppose the profile's `name` field must become `first` and `last`. In the document model old and new documents coexist and the reading code copes. In the relational model a migration changes every row first.

```python
from data_models import read_name

mixed = [{"name": "Lucy Ng"}, {"first": "Alice", "last": "Ito"}, {"name": "Cher"}]
print("schema-on-read:", [read_name(d) for d in mixed])

names = ["Lucy Ng", "Alice Ito", "Cher"]
migr = build_sqlite(people=[(i, n, 7, 12) for i, n in enumerate(names, start=1)])
print("before:", migr.execute("SELECT id, name FROM person ORDER BY id").fetchall())
migr.execute("ALTER TABLE person ADD COLUMN first TEXT")
migr.execute("ALTER TABLE person ADD COLUMN last TEXT")
migr.execute("""UPDATE person SET first = substr(name, 1, instr(name || ' ', ' ') - 1),
                                  last = trim(substr(name, instr(name || ' ', ' ')))""")
print("after :", migr.execute("SELECT id, name, first, last FROM person ORDER BY id").fetchall())
migrated = migr.execute("SELECT first, last FROM person ORDER BY id").fetchall()
print("same split as read_name:", migrated == [read_name({"name": n}) for n in names])
```

```text
schema-on-read: [('Lucy', 'Ng'), ('Alice', 'Ito'), ('Cher', '')]
before: [(1, 'Lucy Ng'), (2, 'Alice Ito'), (3, 'Cher')]
after : [(1, 'Lucy Ng', 'Lucy', 'Ng'), (2, 'Alice Ito', 'Alice', 'Ito'), (3, 'Cher', 'Cher', '')]
same split as read_name: True
```

The document reader pays a small cost forever (an `if` for each old format); the relational migration pays once: the `UPDATE` rewrites every row, and afterwards every row has the same shape (the old `name` column can be dropped once nothing reads it). For a large table `ALTER TABLE` and the backfill can be slow or lock the table, which is why live migrations are planned carefully.

## Use it

DuckDB is an in-process analytical SQL engine ([DuckDB documentation](#references)). It accepts the same recursive SQL on the same tables, and it can query JSON documents directly, which is useful for logs and feature snapshots. We load the relational tables and the documents into it and ask the Europe question both ways.

```python
import json
import os
import tempfile

import duckdb

duck = duckdb.connect()
duck.execute("CREATE TABLE location(id INTEGER, name VARCHAR, kind VARCHAR, within_id INTEGER)")
duck.executemany("INSERT INTO location VALUES (?,?,?,?)", LOCATIONS)
duck.execute("CREATE TABLE person(id INTEGER, name VARCHAR, born_in INTEGER, lives_in INTEGER)")
duck.executemany("INSERT INTO person VALUES (?,?,?,?)", PEOPLE)

relational = [r[0] for r in duck.execute("""
    WITH RECURSIVE inside(id) AS (
        SELECT id FROM location WHERE name = 'Europe'
        UNION
        SELECT l.id FROM location l JOIN inside i ON l.within_id = i.id)
    SELECT name FROM person WHERE lives_in IN (SELECT id FROM inside) ORDER BY name""").fetchall()]

path = os.path.join(tempfile.mkdtemp(), "people.json")
with open(path, "w") as f:
    json.dump(list(docs.values()), f)
document = [r[0] for r in duck.execute(
    f"SELECT name FROM read_json_auto('{path}') WHERE list_contains(lives_path, 'Europe') ORDER BY name").fetchall()]
jobs = duck.execute(f"""SELECT j.employer, COUNT(*) FROM (SELECT unnest(jobs) AS j FROM read_json_auto('{path}'))
                        GROUP BY 1 ORDER BY 1""").fetchall()

print("DuckDB relational:", relational)
print("DuckDB over JSON  :", document)
print("matches our code  :", relational == document == sql_people_in(conn, "Europe"))
print("jobs per employer from the nested documents:", jobs)
```

```text
DuckDB relational: ['Chen', 'Dana', 'Fay', 'Lucy']
DuckDB over JSON  : ['Chen', 'Dana', 'Fay', 'Lucy']
matches our code  : True
jobs per employer from the nested documents: [('Acme', 2), ('Globex', 1), ('Initech', 1)]
```

The same declarative query runs in a second engine without change, and the engine reads nested JSON as if it were a table, flattening the embedded jobs with `unnest`. Real graph databases (Neo4j, with Cypher) add storage built for traversals; for graphs that fit in memory, `networkx` is enough to learn the ideas, but it is not a database.

## Common mistakes

- **Choosing a document store for interconnected data.** If you find yourself fetching documents by id in a loop, you are writing a join in application code, without the optimiser. Count the fetches (Step 3).
- **Copying shared data into every record without a plan to update it.** Denormalised copies drift. Decide where the single source of truth is and how copies are refreshed.
- **Calling a document store "schemaless".** The structure still exists, in the code that reads it. Old and new shapes must both be handled until every document is rewritten.
- **Writing recursive queries without a stopping rule.** A recursive CTE over a graph with cycles (friendships go both ways) runs forever unless it uses `UNION` (which drops duplicate rows) or a depth counter. Our `sql_hops` stops by counting hops.
- **Believing a graph database is needed for every relationship.** A fixed-depth foreign key chain is a join. Graphs pay off when depth is unknown or the model keeps changing.
- **Passing user input into SQL text.** Values go in parameters (`?`); identifiers cannot be parameters, so `sql_people_in` checks the column name against an allow-list.

## Summary

- Relational: tables and joins; strong for many-to-one and many-to-many and for ad hoc questions. Document: nested self-contained records with locality; weak joins; schema-on-read. Graph: vertices and edges for data where anything relates to anything and path lengths vary.
- Embedding fits one-to-many relationships that you load together. Many-to-one and many-to-many relationships need references, and then someone does a join: the database, or your code.
- Denormalising speeds reads and costs writes: a rename rewrote about 30% of the documents but one relational row (Step 5).
- Declarative queries (SQL, Cypher) say what, not how, so the engine can change the plan (add an index) without changing the query.
- Recursive SQL (`WITH RECURSIVE`) and graph traversal answer the same questions about hierarchies and paths; the three models gave identical answers on every question here.
- ML link: user profiles and event logs are often documents, feature definitions and lineage are relational, knowledge graphs for retrieval are graphs. The question you must answer later should drive the choice now.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 2, "Data Models and Query Languages".
- Codd, E. F. (1970). A relational model of data for large shared data banks. *Communications of the ACM*, 13(6), 377-387. https://doi.org/10.1145/362384.362685
- Bachman, C. W. (1973). The programmer as navigator. *Communications of the ACM*, 16(11), 653-658. https://doi.org/10.1145/355611.362534
- SQLite documentation. WITH clause (recursive common table expressions) and EXPLAIN QUERY PLAN. https://www.sqlite.org/lang_with.html
- DuckDB documentation. https://duckdb.org/docs/
- NetworkX documentation. https://networkx.org/documentation/stable/
