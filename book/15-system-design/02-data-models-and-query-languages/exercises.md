# Exercises: 15.2 Data models and query languages

Solutions are in [`solutions/data_models_solutions.py`](solutions/data_models_solutions.py) and are checked by the tests. Try each one before you look. All use the data set from the chapter (`build_sqlite()`, `build_documents()`, `build_graph()`).

1. **Easy: climbing the hierarchy.** Write `sql_ancestors(conn, place)` that returns the names from `place` up to its top-level place, using a recursive CTE (London gives London, England, United Kingdom, Europe). Why can this not be a fixed number of joins?
2. **Easy: one question, two models.** Write `sql_jobs_per_employer(conn)` (a `GROUP BY`) and `doc_jobs_per_employer(docs)` (a loop over embedded jobs) returning `{employer: number of jobs}`. How many jobs does Acme have?
3. **Medium: colleagues.** Write `sql_colleagues(conn, name)` (a self-join of `job` on employer) and `doc_colleagues(docs, name)`: the other people who worked at an employer the person worked at. Who are Lucy's colleagues, and why does Bob have none?
4. **Medium: a shortest chain.** Write `graph_shortest_chain(g, a, b)` returning the names along one shortest friendship chain from `a` to `b`. How long is the chain from Lucy to Chen, and does it match `sql_hops`? Is the chain unique?
5. **Hard: friend recommendations.** Write `sql_recommend(conn, name, k)` and `graph_recommend(g, name, k)`: up to k people who are not yet friends, ranked by number of mutual friends (ties by name). The two must agree for every person in the data set. Explain in two sentences why the document model makes this the hardest of the three to write.
