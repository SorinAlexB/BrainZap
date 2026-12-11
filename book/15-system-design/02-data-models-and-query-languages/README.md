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

### The birth of NoSQL, and polyglot persistence

"NoSQL" is a catch-all label, not a definition. DDIA lists four drivers behind the wave of non-relational stores: the need to scale past one machine (very large data sets or very high write rates), a preference for free and open-source software, query operations that a relational engine does not support well, and frustration with how restrictive a fixed relational schema feels. Most of today's systems are a mix, so the useful habit is **polyglot persistence**: use several stores side by side, each for what it does well (a relational database for orders, a search index for text, a key-value cache for sessions), and keep them in step by a log of changes. That keeping-in-step problem is the subject of [15.10](../10-stream-processing/README.md) and of "unbundling the database" in [15.12](../12-architecture-styles/README.md).

### Repeating history

The argument about how to structure data is old. IBM's IMS, from the late 1960s, used the **hierarchical model**: every record has one parent, so the data is a tree. That suits one-to-many relationships and is awkward for many-to-many ones: you either duplicate a record under several parents or store references that the program must chase. The **network model** (CODASYL) lifted the one-parent rule: a record could have several parents, and you reached a record by an **access path**, a chain of links you followed by hand. A query was therefore code that walked those links, and it broke whenever the layout changed. The **relational model** replaced access paths with a rule: lay the data out in tables, say what you want, and the query optimiser decides the path. Adding an index changes the path and no query (Step 6 shows exactly that). Document databases return to the hierarchical idea for nested one-to-many data, but use references (document ids, like foreign keys) for many-to-one and many-to-many relationships, which is the relational answer.

### Convergence

The camps are merging. Several relational databases store and query JSON values (SQLite, PostgreSQL, MySQL and others), and several document stores can join across collections or run SQL-like queries. A hybrid lets one engine answer both kinds of question, so the choice becomes where most of your data and queries sit, not a religion. Step 8 does this with SQLite.

### Relational model

A **relation** is a set of tuples; a table with rows. A **foreign key** is a column that holds the key of a row in another table. Our tables are `location(id, name, kind, within_id)`, `person(id, name, born_in, lives_in)`, `friend(a, b)` and `job(person_id, employer, title, start_year)`. The place hierarchy is stored once, in `location`, and people point to a city by id. This is **normalisation**: each fact lives in one place, so changing a name is one update.

### Document model

A **document** holds a record and the records that belong to it, typically as JSON. The jobs of a person are a **one-to-many** relationship: one person, several jobs, and the jobs make no sense without the person. A nested list in the document represents that naturally, and loading the profile is one read. This is **locality**: the data you need together is stored together. The cost is that you load the whole document even if you need one field, and updates that grow a document may rewrite it.

Documents are called **schema-on-read**: the database does not enforce a structure, but the code that reads the data assumes one. Relational databases are **schema-on-write**: the structure is enforced when data is written and changing it needs a migration. Neither is "schemaless"; the difference is when the check happens, much like dynamic and static type checking. Schema-on-read is convenient when records are heterogeneous or controlled by an external system.

The mismatch between objects in application code and rows in tables (the **impedance mismatch**) is the usual argument for documents: a profile with embedded jobs maps one-to-one to an object. The argument stops at **many-to-one** and **many-to-many** relationships. Many people live in the same city; if each document stores the city as text, a rename must rewrite every copy. If it stores a city id instead, the application must look the id up itself, which is a join done in application code. Documents have weak or no support for joins, so a data set that grows more interconnected drifts back toward relational or graph structures.

### Query languages: declarative versus imperative

SQL is **declarative**: you state the pattern of the result (which rows, how combined, how sorted) and the database chooses how to compute it. Code that loops over records is **imperative**: you specify the steps. Declarative languages are shorter, hide the engine's internals, and leave the engine free to add an index, reorder joins or run in parallel without any change to your query. The imperative version is tied to one access method.

### MapReduce querying

Between a declarative query and a loop sits **MapReduce**, a model for processing large data over many machines (full treatment in [15.9](../09-batch-processing/README.md)). Applied to documents: a `map` function is called once per document and emits key-value pairs; a `reduce` function is called once per key with all its values. Both must be **pure** (no side effects, no reads outside their arguments) so the framework may run them anywhere and rerun them after a crash. MapReduce is a middle road: more flexible than a fixed query language, but you write two functions where SQL needs one line, and the engine cannot look inside them to optimise. Some document stores therefore added a declarative **aggregation pipeline**, a list of stages (`match`, `unwind`, `group`, ...) written as data. MongoDB's is the best-known. Because stages are data, a program can reorder them: Step 9 moves a filter ahead of an expansion and gets the same answer with less work.

### Graph model

A **property graph** has vertices and edges. Each vertex has an id, properties and edges in and out. Each edge has a tail vertex, a head vertex, a label and properties. Any vertex can connect to any other, and a query can follow edges for a number of steps that is not fixed in advance. Two consequences: "within" hierarchies of any depth are natural (a city is within a region within a country), and the same graph can hold different kinds of things (people, places, products) without a fixed schema. Query languages for graphs include Cypher (declarative pattern matching), SPARQL for RDF triple stores, and Datalog (rules that derive facts, with recursion); a graph also fits in a relational database, and SQL can follow paths of unknown length with a **recursive common table expression** (`WITH RECURSIVE`), which is what we use below. Cypher expresses the same traversal as a short pattern; SQL needs a recursive query.

### Cypher, triple stores and Datalog

**Cypher** is the declarative graph language of Neo4j. A pattern such as `(person)-[:LIVES_IN]->()-[:WITHIN*0..]->(place)` reads as "a person with a LIVES_IN edge to something that is within place after zero or more WITHIN hops", and the engine decides how to find matches. In SQL the same idea needs a recursive query whose depth you control by hand.

A **triple store** keeps everything as three-part statements (**subject**, **predicate**, **object**): `(lucy, livesIn, london)`. When the object is a plain value, the predicate acts as a property (`(lucy, name, "Lucy")`); when it is another entity, the predicate is an edge. This is the same information as a property graph, with properties flattened into edges. **RDF** is the standard form of triples: subjects, predicates and objects are named by URIs, which are global, so two data sets published by different people can be merged without name clashes, and **SPARQL** is its query language. RDF was designed for the Semantic Web, the idea of publishing data on the web in a form programs can read and combine; the format is useful in its own right as a way to merge data from several sources. A SPARQL query is a set of triple patterns with variables, joined on shared variables, and a path pattern such as `:within*` plays the role of Cypher's `*0..`.

**Datalog** is older than both and the foundation of several later query languages. Data is **facts** (`within(london, england)`) and logic is **rules** of the form `head :- body`, read "head holds if every atom of the body holds". A rule may use its own head in its body, which gives recursion:

```text
within_recursive(L, P) :- within(L, P).
within_recursive(L, P) :- within(L, X), within_recursive(X, P).
```

Rules build on rules, so a complicated query is assembled from named pieces. Evaluation is **bottom-up**: start from the facts, apply every rule to derive new facts, repeat until a round derives nothing (a **fixpoint**). It is the forward chaining of [4.6](../../04-roots-of-ai/06-logic-and-knowledge-representation/README.md) lifted from ground statements to relations with variables.

## Build it

The code is in [`src/data_models.py`](src/data_models.py) (Steps 1 to 7) and [`src/data_models_beyond.py`](src/data_models_beyond.py) (Steps 8 to 12).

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

### Step 8: relational databases speak JSON

SQLite can keep each profile document in an ordinary `TEXT` column and query inside it with its JSON functions: `json_extract` reads a path, `json_each` turns a JSON array into rows. (They are built in from SQLite 3.38; DuckDB, used in "Use it", has equivalent functions.) The documents now sit in the same database as the relational tables, so one engine answers a document-style question, a relational one, and one that mixes both.

```python
import sqlite3

from data_models_beyond import (build_json_sqlite, json_employer_cities, json_jobs_per_employer,
                                json_people_in)

hybrid = build_json_sqlite(docs, build_sqlite())
print("SQLite", sqlite3.sqlite_version)
print("document-style:", json_people_in(hybrid, "Europe"))
print("relational    :", sql_people_in(hybrid, "Europe"))
print("same answer   :", json_people_in(hybrid, "Europe") == sql_people_in(hybrid, "Europe") == doc_people_in(docs, "Europe"))
print("jobs per employer (inside the JSON):", json_jobs_per_employer(hybrid))
print("employer and the city its people live in (JSON joined to tables):")
for employer, city in json_employer_cities(hybrid):
    print(f"  {employer:<8} {city}")
```

Expected output (the SQLite version varies):

```text
SQLite 3.53.1
document-style: ['Chen', 'Dana', 'Fay', 'Lucy']
relational    : ['Chen', 'Dana', 'Fay', 'Lucy']
same answer   : True
jobs per employer (inside the JSON): {'Acme': 2, 'Globex': 1, 'Initech': 1}
employer and the city its people live in (JSON joined to tables):
  Acme     London
  Acme     Paris
  Globex   London
  Initech  Seattle
```

The last query reads the employer from inside the JSON text and the city from the relational `person` and `location` tables. A pure document store would need application code for that join.

### Step 9: MapReduce over documents, and a pipeline

Count jobs per employer per start decade over 2,000 synthetic people. First as `map` and `reduce` functions, then as a pipeline of stage dicts, then as a pandas `groupby` to check both.

```python
import pandas as pd

from data_models_beyond import (doc_mapreduce, jobs_by_employer_decade_map, make_jobs, optimise_pipeline,
                                run_pipeline)

pop = make_population(2000, seed=1)
jobs = make_jobs(pop, seed=1)
many = build_documents(LOCATIONS, pop, [], jobs)

mr = doc_mapreduce(many, jobs_by_employer_decade_map, lambda key, values: sum(values))

pipeline = [{"unwind": "jobs"},
            {"match": {"lives_path": "Europe"}},
            {"bucket": {"field": "job.start_year", "width": 10, "as": "decade"}},
            {"group": {"by": ["job.employer", "decade"]}}]
naive_result, naive_work = run_pipeline(many, pipeline)
better = optimise_pipeline(pipeline)
better_result, better_work = run_pipeline(many, better)

frame = pd.DataFrame(jobs, columns=["person", "employer", "title", "year"])
frame["decade"] = frame.year // 10 * 10
check = frame.groupby(["employer", "decade"]).size()
print("MapReduce, all people, first 3:", list(mr.items())[:3])
print("equals pandas groupby:", {k: int(v) for k, v in check.items()} == mr)
print("pipeline (Europe only) groups:", len(naive_result), "| same after reordering:", naive_result == better_result)
print("rows touched, as written:", naive_work, "| after moving the match first:", better_work)
print("stage order after optimising:", [list(s)[0] for s in better])
```

Expected output:

```text
MapReduce, all people, first 3: [(('Acme', 1990), 50), (('Acme', 2000), 265), (('Acme', 2010), 289)]
equals pandas groupby: True
pipeline (Europe only) groups: 16 | same after reordering: True
rows touched, as written: 7989 | after moving the match first: 6044
stage order after optimising: ['match', 'unwind', 'bucket', 'group']
```

MapReduce and the pandas groupby agree exactly (the pipeline runs on the Europe-only subset, so its counts are smaller by design). Notice who did the optimising: for the map and reduce functions the engine sees two opaque pieces of code and can do nothing but run them. For the pipeline, which is data, a short function can see that the `match` on `lives_path` does not depend on the unwound jobs and move it first, so the unwind and the stages after it run on only the Europe-based half of the documents. That room for an optimiser is the case for declarative forms.

### Step 10: a Cypher pattern, executed

The Cypher query for "born in the United States, living in Europe" is shown below as text (it is not run: Cypher needs a graph database). `match_chain` runs the same pattern on our networkx graph: follow a list of `(label, min hops, max hops)` steps.

```python
# no-run
# Cypher (Neo4j), shown for comparison only:
#   MATCH (person)-[:BORN_IN]->()-[:WITHIN*0..]->(:Location {name: 'United States'}),
#         (person)-[:LIVES_IN]->()-[:WITHIN*0..]->(:Location {name: 'Europe'})
#   RETURN person.name
```

```python
from data_models_beyond import cypher_style_people, match_chain, match_path

lucy = next(v for v, d in g.nodes(data=True) if d["name"] == "Lucy" and d["kind"] == "person")
names = lambda vs: sorted(g.nodes[v]["name"] for v in vs)
print("LIVES_IN*1..1 then WITHIN*0.. :", names(match_chain(g, lucy, [("LIVES_IN", 1, 1), ("WITHIN", 0, None)])))
london = next(v for v, d in g.nodes(data=True) if d["name"] == "London")
print("London -[:WITHIN*1..2]-> :", names(match_path(g, london, "WITHIN", 1, 2)))
print("London -[:WITHIN*0..0]-> :", names(match_path(g, london, "WITHIN", 0, 0)))
print("pattern result:", cypher_style_people(g, "United States", "Europe"))
print("equals graph_emigrants:", cypher_style_people(g, "United States", "Europe") == graph_emigrants(g, "United States", "Europe"))
print("lives in Europe:", cypher_style_people(g, None, "Europe") == graph_people_in(g, "Europe"))
```

Expected output:

```text
LIVES_IN*1..1 then WITHIN*0.. : ['England', 'Europe', 'London', 'United Kingdom']
London -[:WITHIN*1..2]-> : ['England', 'United Kingdom']
London -[:WITHIN*0..0]-> : ['London']
pattern result: ['Dana', 'Lucy']
equals graph_emigrants: True
lives in Europe: True
```

`*0..` includes the start itself (zero hops), which is why a person living directly in "Europe" would match too, and `*1..2` means one or two hops. An unbounded `*` is a reachability query; the recursive SQL of Step 2 needs the whole `WITH RECURSIVE` block for the same idea.

### Step 11: the same data as triples

```python
from data_models_beyond import query, to_triples, to_turtle

triples = to_triples()
print(len(triples), "triples; the first lines, in a Turtle-like notation:")
print("\n".join(to_turtle(triples)[:3] + to_turtle(triples)[-3:]))

# "who lives (at any depth) within Europe?" as a join of four patterns
patterns = [("?p", "livesIn", "?city"), ("?city", "within*", "?place"),
            ("?place", "name", "Europe"), ("?p", "name", "?who")]
answer = sorted(b["?who"] for b in query(triples, patterns))
print(answer, "| equals SQL:", answer == sql_people_in(conn, "Europe"))

everything = query(triples, [("person:1", "?predicate", "?object")])
print("an unbound predicate returns all facts about person:1:", [(b["?predicate"], b["?object"]) for b in everything])
```

Expected output:

```text
90 triples; the first lines, in a Turtle-like notation:
loc:1 type Location .
loc:1 name "North America" .
loc:1 kind "continent" .
person:7 name "Fay" .
person:7 bornIn loc:12 .
person:7 livesIn loc:12 .
['Chen', 'Dana', 'Fay', 'Lucy'] | equals SQL: True
an unbound predicate returns all facts about person:1: [('type', 'Person'), ('name', 'Lucy'), ('bornIn', 'loc:7'), ('livesIn', 'loc:12')]
```

```python
# no-run
# SPARQL (a triple store), shown for comparison only:
#   SELECT ?who WHERE {
#     ?p :livesIn/:within* ?place .
#     ?place :name "Europe" .
#     ?p :name ?who .
#   }
```

`query` is a nested-loop join over bindings: start with one empty binding, and for each pattern extend every binding by every triple that fits, keeping consistent values for repeated variables. A pattern whose terms are all variables returns every triple. The predicate `within*` is evaluated by repeatedly following `within` edges, which is the recursive helper. Notice that names such as "Europe" are just object values: to find the place you ask for the subject whose `name` is "Europe".

### Step 12: Datalog, evaluated to a fixpoint

Facts are tuples grouped by relation, rules are `(head, body)` pairs of atoms, and a term starting with `?` is a variable. `datalog_eval` repeats until a round derives no new fact. It has two modes. **Naive**: every round joins all facts again, so every old combination is recomputed every round. **Semi-naive**: after the first round a rule must use at least one fact that was new in the previous round, since a combination of only old facts has already been tried.

```python
from data_models_beyond import RULES, datalog_eval, location_facts

facts = location_facts()
semi, s_stats = datalog_eval(RULES, facts, semi_naive=True)
naive, n_stats = datalog_eval(RULES, facts, semi_naive=False)
print("facts derived per round (last round finds nothing):", s_stats["derived"])
print("fixpoint reached after", s_stats["rounds"], "rounds")
print("naive and semi-naive give the same facts:", semi == naive)
print("rule firings, naive:", n_stats["firings"], "| semi-naive:", s_stats["firings"])

import networkx as nx

hierarchy = nx.DiGraph(sorted(facts["within"]))
closure = {(a, b) for a in hierarchy for b in nx.descendants(hierarchy, a)}
print("within_recursive == transitive closure:", semi["within_recursive"] == closure, f"({len(closure)} pairs)")
print("migrated from the United States to Europe:",
      sorted(n for n, born, lives in semi["migrated"] if (born, lives) == ("United States", "Europe")))
```

Expected output:

```text
facts derived per round (last round finds nothing): [14, 17, 25, 24, 0]
fixpoint reached after 5 rounds
naive and semi-naive give the same facts: True
rule firings, naive: 261 | semi-naive: 98
within_recursive == transitive closure: True (28 pairs)
migrated from the United States to Europe: ['Dana', 'Lucy']
```

The place hierarchy has at most four levels, so `within_recursive` grows by 14, 10 and 4 facts in rounds one to three and then stops growing; `migrated` facts appear as soon as the `within_recursive` facts they need exist (7 in round two, 21 in round three, 24 in round four) and the fifth round finds nothing, which is the fixpoint. Semi-naive evaluation did well under half the firings here, and the gap widens with the depth of the chain, because naive evaluation redoes the whole closure each round. The answer matches the transitive closure computed by networkx and the results of the SQL, document, graph and triple versions: five ways to ask one question. The link to [4.6](../../04-roots-of-ai/06-logic-and-knowledge-representation/README.md) is direct: its forward chaining applies rules to ground facts until nothing new follows, and this is the same loop with variables and relations.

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
- **Writing a map or reduce function that reads outside its inputs.** A pure function can be rerun after a failure and moved to another machine; one that consults a global or writes a side effect gives different answers on a rerun.
- **Passing user input into SQL text.** Values go in parameters (`?`); identifiers cannot be parameters, so `sql_people_in` checks the column name against an allow-list.

## Summary

- Relational: tables and joins; strong for many-to-one and many-to-many and for ad hoc questions. Document: nested self-contained records with locality; weak joins; schema-on-read. Graph: vertices and edges for data where anything relates to anything and path lengths vary.
- Embedding fits one-to-many relationships that you load together. Many-to-one and many-to-many relationships need references, and then someone does a join: the database, or your code.
- Denormalising speeds reads and costs writes: a rename rewrote about 30% of the documents but one relational row (Step 5).
- Declarative queries (SQL, Cypher) say what, not how, so the engine can change the plan (add an index) without changing the query.
- Recursive SQL (`WITH RECURSIVE`) and graph traversal answer the same questions about hierarchies and paths; the three models gave identical answers on every question here.
- Many-to-many data pushed the field from the hierarchical and network models (queries as code walking access paths) to the relational model (the optimiser picks the path); documents keep the hierarchy for nested data and use references for the rest, and SQL engines now store JSON, so the models converge.
- Other query styles: MapReduce (two pure functions, opaque to the engine), pipelines (stages as data, reorderable), Cypher patterns (`-[:WITHIN*0..]->`), SPARQL over subject-predicate-object triples, and Datalog rules evaluated bottom-up to a fixpoint; all agreed on every question here.
- ML link: user profiles and event logs are often documents, feature definitions and lineage are relational, knowledge graphs for retrieval are graphs. The question you must answer later should drive the choice now.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 2, "Data Models and Query Languages".
- Codd, E. F. (1970). A relational model of data for large shared data banks. *Communications of the ACM*, 13(6), 377-387. https://doi.org/10.1145/362384.362685
- Bachman, C. W. (1973). The programmer as navigator. *Communications of the ACM*, 16(11), 653-658. https://doi.org/10.1145/355611.362534
- SQLite documentation. WITH clause (recursive common table expressions) and EXPLAIN QUERY PLAN. https://www.sqlite.org/lang_with.html
- DuckDB documentation. https://duckdb.org/docs/
- SQLite documentation. JSON functions and operators. https://www.sqlite.org/json1.html
- Dean, J. and Ghemawat, S. (2004). MapReduce: simplified data processing on large clusters. *OSDI*, 137-150.
- Francis, N. et al. (2018). Cypher: an evolving query language for property graphs. *Proceedings of the 2018 International Conference on Management of Data (SIGMOD)*, 1433-1445.
- W3C (2014). RDF 1.1 Concepts and Abstract Syntax; W3C (2013). SPARQL 1.1 Query Language. https://www.w3.org/TR/rdf11-concepts/ and https://www.w3.org/TR/sparql11-query/
- Ceri, S., Gottlob, G. and Tanca, L. (1989). What you always wanted to know about Datalog (and never dared to ask). *IEEE Transactions on Knowledge and Data Engineering* 1(1), 146-166.
- NetworkX documentation. https://networkx.org/documentation/stable/
