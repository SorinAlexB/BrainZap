# Exercises: 4.6 Transactions, isolation and consistency

1. **Easy: see an anomaly.** Open two `psql` sessions and reproduce a lost update under read committed by hand. Then repeat at repeatable read and note what PostgreSQL does.
2. **Medium: double booking.** Write a test that fires 50 concurrent requests to book the same seat. Show it double-books with check-then-insert, then fix it with a unique constraint and a 409 response.
3. **Medium: optimistic locking.** Add a `version` column to products and make `PUT /products/{id}` require `If-Match` with the version (ETag). Show that the second of two concurrent edits gets 412 or 409.
4. **Hard: write skew.** Implement the on-call rule ("at least one doctor on call") and break it with two concurrent transactions at repeatable read. Fix it two ways: serializable with a retry loop, and an explicit lock. Compare throughput under contention.
