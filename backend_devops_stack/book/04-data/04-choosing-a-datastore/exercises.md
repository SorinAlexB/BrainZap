# Exercises: 4.4 Choosing a datastore: key-value, document, wide-column

1. **Easy: classify.** For each workload, pick a datastore family and one reason: shopping carts, product catalogue search, payment ledger, IoT temperature readings every second, user avatars, API rate-limit counters.
2. **Medium: design by access pattern.** List five queries of the orders service (by ID, by customer newest first, by status for an admin queue, daily totals, by external payment ID). Design a single-table key-value layout with partition and sort keys and any secondary indexes that serve all five.
3. **Medium: hot key.** A flash sale sends 50,000 writes per second to the stock counter of one product. Your store allows about 1,000 writes per second per partition. Design a sharded counter and explain how to prevent overselling.
4. **Hard: derived search index.** Run PostgreSQL and OpenSearch locally. Build a small process that reads changes (logical replication or a polling outbox) and keeps an index of orders searchable by customer name. Delete the index and rebuild it from scratch.
