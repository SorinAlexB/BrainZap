# Exercises: 4.5 Replication, partitioning and scaling databases

1. **Easy: the ladder.** For a database you know, write which steps of the scaling ladder have been taken, and what measurement would justify the next one.
2. **Medium: replica lag.** Run a PostgreSQL leader and an asynchronous replica in Docker Compose. Add artificial network delay to the replica, write on the leader and read on the replica in a loop, and measure how often you read stale data.
3. **Medium: read-your-writes.** In the orders service, route reads of a user's own orders to the leader for 5 seconds after that user writes. Show the stale-read test from exercise 2 now passes.
4. **Hard: partition a live table.** Convert a non-partitioned `events` table with 10 million rows to monthly partitions with minimal downtime, and automate creating next month's partition and dropping partitions older than a year.
