# Exercises: 4.7 Full-text search

1. **Easy: PostgreSQL search.** Add weighted full-text search and a trigram fallback to the orders SaaS product catalogue, filtered by tenant.
2. **Medium: judgement list.** Write 25 real queries with expected top results, measure precision at 5, and improve it with weights or synonyms.
3. **Medium: sync an engine.** Index products into Meilisearch or OpenSearch from outbox events, with versioned upserts, and prove a replayed event does not overwrite newer data.
4. **Hard: hybrid.** Add pgvector embeddings for product descriptions and merge keyword and vector results with reciprocal rank fusion. Compare against your judgement list.
