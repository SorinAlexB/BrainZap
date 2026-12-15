# 4.7 Full-text search

> Track: **Deep** · Time: ~20 min · Prerequisites: [4.2 PostgreSQL in production](../02-postgres-in-production/README.md), [4.4 Choosing a datastore](../04-choosing-a-datastore/README.md)
>
> You will be able to: explain how inverted indexes and relevance scoring work, add good-enough search inside PostgreSQL, decide when a dedicated engine (OpenSearch, Elasticsearch, Meilisearch, Typesense) is worth it, keep an index in sync with the source of truth, and combine keyword and vector search.

## Why this matters

Users judge a product by whether search finds what they mean. `WHERE name LIKE '%term%'` scans every row, ignores word forms and typos, and cannot rank results. Real search needs text analysis, an index built for it, and relevance tuning, and it adds a second copy of your data that must stay in sync. Knowing how far the database can take you saves running a cluster you do not need; knowing when to stop saves a slow, poor search.

## The essentials

### How search engines work

1. **Analysis.** Text is split into tokens, lower-cased, stripped of accents, stemmed or lemmatised ("running" to "run"), and stop words may be removed. The same analysis runs on queries.
2. **Inverted index.** For each term, a sorted list of documents (and positions) that contain it. Finding documents with "refund" and "invoice" is an intersection of two lists, fast at any size.
3. **Scoring.** BM25, the default in Lucene-based engines, ranks documents higher when query terms are rare across the corpus and frequent in the document, adjusted for document length.
4. **Extras.** Fuzzy matching for typos, prefix and n-gram analysis for search-as-you-type, synonyms, facets (counts per category), highlighting, and boosts by field or freshness.

### Option 1: search inside PostgreSQL

PostgreSQL has built-in full-text search: `tsvector` documents, `tsquery` queries, language-aware stemming, ranking with `ts_rank`, and GIN indexes. Add `pg_trgm` for fuzzy and substring matching, and `pgvector` for semantic similarity. For many products (search within a tenant's tickets, orders or documents, up to millions of rows) this is enough, and it keeps transactions, permissions and freshness for free.

### Option 2: a dedicated search engine

Move to OpenSearch or Elasticsearch (distributed, very capable, heavier to run), or Meilisearch or Typesense (simpler, fast, typo-tolerant, smaller scale) when you need: relevance tuning beyond what `ts_rank` offers, heavy faceting and aggregations, search across very large corpora, many languages, log or event search, or a search team iterating on ranking.

### Keep the index in sync

```mermaid
flowchart LR
  API[Write API]:::service -->|"transaction: row + outbox"| DB[(PostgreSQL<br/>source of truth)]:::data
  DB -->|"CDC or outbox relay"| Q[[Event stream]]:::infra
  Q -->|"ProductChanged id=42 v=7"| IX[Indexer]:::service
  IX -->|"load current row,<br/>build document"| DB
  IX -->|"upsert if version is newer"| SE[(Search engine)]:::data
  U[User]:::client -->|"search query"| S[Search API]:::service
  S -->|"query with tenant and<br/>permission filters"| SE
  S -->|"optional: hydrate ids"| DB
  RB[Full reindex job:<br/>new index, then swap alias]:::note -->|"rebuild"| SE
  IX -.->|"failure: retry, DLQ,<br/>alert on lag"| Lag[Indexing lag alert]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The database stays the source of truth; an indexer applies changes from events idempotently, and a full rebuild into a new index followed by an alias swap fixes drift and mapping changes.*

- Never dual-write from the request ("save to DB, then to search"): a crash between the two leaves them inconsistent. Use an outbox or CDC ([4.8](../08-schema-evolution-and-cdc/README.md), [7.7](../../07-architecture/07-data-consistency-across-services/README.md)).
- Make indexing idempotent and versioned, so replays and out-of-order events are safe.
- Changing analysers or mappings needs a reindex: build a new index in the background and switch an alias atomically.
- Measure indexing lag and tell users when results may be a few seconds behind.

### Security and multi-tenancy

Search results must respect the same permissions as the rest of the product. Store tenant and access attributes in each document and add them as filters on every query, built server-side ([13.1](../../13-saas/01-multi-tenancy/README.md)). Never expose the search engine directly to browsers with an admin key; scoped, read-only keys or a server-side search API only.

### Relevance is a product feature

Keep a set of real queries with the results users expect (a judgement list), measure it (precision at k, NDCG, click-through, "zero results" rate), and change ranking only when the numbers improve. Log zero-result queries: they are a free list of missing synonyms, content and typo handling.

### Keyword plus vectors: hybrid search

Embeddings find results by meaning ("cancel my plan" matches "subscription termination"), keyword search finds exact names, codes and rare terms. Hybrid search runs both and merges rankings, commonly with reciprocal rank fusion, often followed by a reranker model. Modern engines and pgvector support this ([ML/AI book 13.5](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/13-llm-and-agent-engineering/05-advanced-rag)).

## In practice

Good-enough search in PostgreSQL with a generated column, a GIN index and trigram fallback:

```sql
CREATE EXTENSION IF NOT EXISTS pg_trgm;

ALTER TABLE products ADD COLUMN search tsvector
  GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(name, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(description, '')), 'B')
  ) STORED;

CREATE INDEX products_search_idx ON products USING gin (search);
CREATE INDEX products_name_trgm  ON products USING gin (name gin_trgm_ops);

-- ranked results within one tenant
SELECT id, name, ts_rank(search, q) AS rank
FROM products, websearch_to_tsquery('english', $1) AS q
WHERE tenant_id = $2 AND search @@ q
ORDER BY rank DESC
LIMIT 20;

-- typo fallback when the query above returns nothing
SELECT id, name FROM products
WHERE tenant_id = $2 AND name % $1
ORDER BY similarity(name, $1) DESC LIMIT 20;
```

`websearch_to_tsquery` accepts user-style input such as `"exact phrase" -excluded`.

## Production checklist

- [ ] The search option matches the need; PostgreSQL search is tried before a new cluster.
- [ ] The index is fed by an outbox or CDC, with idempotent, versioned upserts.
- [ ] Reindexing uses a new index and an alias swap; it is scripted and tested.
- [ ] Tenant and permission filters are applied server-side on every query.
- [ ] A judgement list and zero-result tracking measure relevance before ranking changes.
- [ ] Indexing lag, query latency and cluster health are monitored.

## Common mistakes

- **`LIKE '%term%'` on a big table.** Full scans, no ranking, no stemming.
- **Dual writes.** The database and the index drift apart after the first crash.
- **The search engine as the source of truth.** It is a derived, rebuildable copy.
- **Forgetting permissions.** Search becomes the fastest way to read other users' data.
- **Tuning relevance by anecdote.** One complaint fixed, three queries broken.

## Summary

- Search engines analyse text into terms, build inverted indexes and rank with BM25.
- PostgreSQL full-text search with GIN and pg_trgm covers many products; dedicated engines add relevance tooling and scale.
- Feed indexes from events, idempotently, and rebuild through alias swaps.
- Filter by tenant and permission on every query; measure relevance with real queries.
- Hybrid keyword and vector search handles both exact terms and meaning.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Doug Turnbull and John Berryman, *Relevant Search* (Manning, 2016).
- Trey Grainger, Doug Turnbull and Max Irwin, *AI-Powered Search* (Manning, 2025).
- Christopher Manning, Prabhakar Raghavan and Hinrich Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/) (Cambridge University Press, 2008, free online).

### Watch

- Trey Grainger, "Relevance in the Age of Generative Search" (Haystack US 2023 keynote), on YouTube.

### Reference

- PostgreSQL, [Full text search](https://www.postgresql.org/docs/current/textsearch.html) and [pg_trgm](https://www.postgresql.org/docs/current/pgtrgm.html).
- [OpenSearch documentation](https://docs.opensearch.org/), [Meilisearch](https://www.meilisearch.com/docs), [Typesense](https://typesense.org/docs/).
