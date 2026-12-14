# Exercises: 2.4 Relational databases in production

1. **Easy: read a plan.** Load 1 million orders across 10,000 customers. Run `EXPLAIN ANALYZE` on "the 20 newest orders of customer X" before and after adding the right composite index. Record both plans and times.
2. **Medium: the lost update.** Write a script that runs 50 concurrent "decrement stock" requests using read-then-write. Show the wrong final value, then fix it with an atomic update and again with `SELECT ... FOR UPDATE`.
3. **Medium: a safe migration.** Plan, as a list of deploys and migrations, how to split `orders.address` (one text column) into `street`, `city` and `postcode` without downtime. Implement the expand and backfill steps with batches of 1,000 rows.
4. **Hard: lock queue.** In one session, start a long transaction that reads `orders`. In a second, run `ALTER TABLE orders ADD COLUMN note text`. In a third, run a simple SELECT. Observe the blocking with `pg_stat_activity` and `pg_locks`, then repeat with `SET lock_timeout = '2s'` in the migration.
